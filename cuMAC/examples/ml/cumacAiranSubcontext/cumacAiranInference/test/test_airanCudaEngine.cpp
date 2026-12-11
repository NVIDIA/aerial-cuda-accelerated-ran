/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// The direct CUDA engine on its own: the fused and the per-layer kernels against the CPU reference and each other, and
// the choice between them. Needs a GPU of compute capability 8.0 or newer.

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <cuda.h>
#include <cuda_fp16.h>
#include <unistd.h>

#include <gtest/gtest.h>

#include "airanEngine.h"
#include "airanMlp.h"
#include "airanUtil.h"

namespace cumac_ml::airan {
namespace {

/// Whether device 0 has compute capability 8.0 or newer. Only a CUDA without devices counts as "no": a CUDA that cannot
/// be queried fails the calling test.
bool haveSm80()
{
    CUresult result = cuInit(0);
    int      count  = 0;
    if (result == CUDA_SUCCESS) {
        result = cuDeviceGetCount(&count);
    }
    if (result == CUDA_ERROR_NO_DEVICE || (result == CUDA_SUCCESS && count == 0)) {
        return false;
    }
    CUdevice device{};
    int      major = 0;
    if (result == CUDA_SUCCESS) {
        result = cuDeviceGet(&device, 0);
    }
    if (result == CUDA_SUCCESS) {
        result = cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device);
    }
    EXPECT_EQ(result, CUDA_SUCCESS) << "CUDA cannot be queried: " << cuResultName(result);
    return result == CUDA_SUCCESS && major >= 8;
}

/// A device allocation, freed on every exit.
struct DeviceBuffer {
    CUdeviceptr ptr = 0;

    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&)            = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer()
    {
        if (ptr != 0) {
            (void)cuMemFree(ptr);
        }
    }
};

/// A non-blocking stream, destroyed on every exit.
struct Stream {
    CUstream handle = nullptr;

    Stream() = default;
    Stream(const Stream&)            = delete;
    Stream& operator=(const Stream&) = delete;
    ~Stream()
    {
        if (handle != nullptr) {
            (void)cuStreamDestroy(handle);
        }
    }
};

/// Drains a stream on every exit: declared after an engine, it runs before the engine releases its memory.
struct Drain {
    CUstream stream = nullptr;

    explicit Drain(CUstream s) : stream(s) {}
    Drain(const Drain&)            = delete;
    Drain& operator=(const Drain&) = delete;
    ~Drain() { (void)cuStreamSynchronize(stream); }
};

std::filesystem::path testDir()
{
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / ("airan_cuda_engine_test_" + std::to_string(::getpid()));
    std::filesystem::create_directories(dir);
    return dir;
}

class TestDirCleanup final : public ::testing::Environment {
public:
    void TearDown() override
    {
        std::error_code ec;
        std::filesystem::remove_all(testDir(), ec);
    }
};

[[maybe_unused]] ::testing::Environment* const g_cleanup = ::testing::AddGlobalTestEnvironment(new TestDirCleanup);

struct EngineRun {
    Status             status = Status::INVALID_STATE;
    std::string        variant;
    std::vector<float> output;  ///< [rows, outputWidth]
};

/// Runs `model` once on the CUDA engine with `path` and returns its output tensor as floats. A failed preparation step
/// records a test failure and returns at once with a non-OK status.
EngineRun runEngine(const MlpModel& model, const std::string& name, CudaKernelPath path, uint32_t rows,
                    ScalarType inType, ScalarType outType, const std::vector<float>& input)
{
    EngineRun  run;
    const auto failed = [&run](CUresult result, const char* what) {
        if (result == CUDA_SUCCESS) {
            return false;
        }
        ADD_FAILURE() << what << " failed: " << cuResultName(result);
        run.status = Status::CUDA_ERROR;
        return true;
    };
    const std::filesystem::path file = testDir() / (name + ".mlp");
    if (writeMlpFile(file.string(), model) != Status::OK) {
        ADD_FAILURE() << "cannot write " << file;
        run.status = Status::IO_ERROR;
        return run;
    }
    ModelSpec spec;
    spec.backend   = Backend::CudaKernel;
    spec.modelPath = file.string();
    spec.inputs    = {TensorSpec{"x", inType, model.inputWidth()}};
    spec.outputs   = {TensorSpec{"y", outType, model.outputWidth()}};
    spec.cudaPath  = path;

    const std::size_t inCount  = static_cast<std::size_t>(rows) * model.inputWidth();
    const std::size_t outCount = static_cast<std::size_t>(rows) * model.outputWidth();
    std::vector<uint8_t> inBytes(inCount * scalarBytes(inType));
    for (std::size_t i = 0; i < inCount; ++i) {
        if (inType == ScalarType::F16) {
            const __half h = __float2half_rn(input[i]);
            std::memcpy(inBytes.data() + i * 2U, &h, 2U);
        } else {
            std::memcpy(inBytes.data() + i * 4U, &input[i], 4U);
        }
    }
    const std::size_t outSize = outCount * scalarBytes(outType);
    Stream            stream;
    DeviceBuffer      in;
    DeviceBuffer      out;
    if (failed(cuStreamCreate(&stream.handle, CU_STREAM_NON_BLOCKING), "cuStreamCreate") ||
        failed(cuMemAlloc(&in.ptr, inBytes.size()), "cuMemAlloc(input)") ||
        failed(cuMemAlloc(&out.ptr, outSize), "cuMemAlloc(output)") ||
        failed(cuMemcpyHtoDAsync(in.ptr, inBytes.data(), inBytes.size(), stream.handle), "copying the input") ||
        failed(cuMemsetD8Async(out.ptr, 0, outSize, stream.handle), "zeroing the output") ||
        failed(cuStreamSynchronize(stream.handle), "cuStreamSynchronize(prepare)")) {
        return run;
    }

    std::unique_ptr<InferenceEngine> engine = makeEngine(Backend::CudaKernel);
    const Drain                      drain{stream.handle};
    EngineTensors                    tensors;
    tensors.inputs[0]  = reinterpret_cast<const void*>(in.ptr);
    tensors.outputs[0] = reinterpret_cast<void*>(out.ptr);
    run.status         = engine->load(spec, rows, {tensors}, stream.handle);
    run.variant        = engine->variantName();
    if (run.status == Status::OK) {
        std::vector<uint8_t> outBytes(outSize);
        if (failed(engine->enqueue(0, stream.handle), "enqueue") ||
            failed(cuStreamSynchronize(stream.handle), "cuStreamSynchronize(run)") ||
            failed(cuMemcpyDtoH(outBytes.data(), out.ptr, outBytes.size()), "reading the output")) {
            return run;
        }
        run.output.resize(outCount);
        for (std::size_t i = 0; i < outCount; ++i) {
            if (outType == ScalarType::F16) {
                __half h;
                std::memcpy(&h, outBytes.data() + i * 2U, 2U);
                run.output[i] = __half2float(h);
            } else {
                std::memcpy(&run.output[i], outBytes.data() + i * 4U, 4U);
            }
        }
    }
    return run;
}

std::vector<float> randomInput(uint32_t rows, uint32_t width, uint32_t seed)
{
    std::mt19937                    rng(seed);
    std::normal_distribution<float> dist(0.0F, 1.0F);
    std::vector<float>              v(static_cast<std::size_t>(rows) * width);
    for (float& x : v) {
        x = __half2float(__float2half_rn(dist(rng)));  // exact in both input types
    }
    return v;
}

void expectNearReference(const MlpModel& model, const std::vector<float>& input, uint32_t rows,
                         const std::vector<float>& got)
{
    const std::vector<float> ref = mlpForward(model, input.data(), rows, true);
    ASSERT_EQ(got.size(), ref.size());
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double want = static_cast<double>(ref[i]);
        ASSERT_NEAR(static_cast<double>(got[i]), want, 0.03 + 0.02 * std::fabs(want)) << "value " << i;
    }
}

class AiranCudaEngine : public ::testing::Test {
protected:
    void SetUp() override
    {
        if (!haveSm80()) {
            GTEST_SKIP() << "no CUDA device of compute capability 8.0 or newer";
        }
        ASSERT_EQ(makeDeviceCurrent(0), Status::OK);
    }
};

TEST_F(AiranCudaEngine, FusedAndPerLayerAgreeBitForBitWithoutLayerNorm)
{
    const MlpModel           model = makeSyntheticMlp(40, {72, 48, 10}, Activation::Relu, 3);
    const uint32_t           rows  = 37;
    const std::vector<float> input = randomInput(rows, 40, 1);
    const EngineRun fused    = runEngine(model, "nolayernorm", CudaKernelPath::Fused, rows, ScalarType::F16, ScalarType::F32, input);
    const EngineRun perLayer = runEngine(model, "nolayernorm", CudaKernelPath::PerLayer, rows, ScalarType::F16, ScalarType::F32,
                                   input);
    ASSERT_EQ(fused.status, Status::OK);
    ASSERT_EQ(perLayer.status, Status::OK);
    EXPECT_EQ(fused.variant, "fused kernel");
    EXPECT_EQ(perLayer.variant, "per-layer kernels");
    EXPECT_EQ(fused.output, perLayer.output);  // the same FP16 operands, the same accumulation order
    expectNearReference(model, input, rows, fused.output);
}

TEST_F(AiranCudaEngine, LayerNormMatchesTheReferenceOnBothPaths)
{
    // LayerNorm in the first and in the last layer (the output after a LayerNorm).
    const MlpModel model = makeSyntheticMlp(50, {96, 64, 12}, Activation::Silu, 5, 0b101U);
    for (const uint32_t rows : {1U, 16U, 45U}) {
        const std::vector<float> input = randomInput(rows, 50, rows);
        for (const auto& [inType, outType] : {std::pair{ScalarType::F16, ScalarType::F32},
                                              std::pair{ScalarType::F32, ScalarType::F16}}) {
            for (const CudaKernelPath path : {CudaKernelPath::Fused, CudaKernelPath::PerLayer}) {
                SCOPED_TRACE(std::string(cudaKernelPathName(path)) + " rows " + std::to_string(rows) + " " +
                             scalarTypeName(inType) + " -> " + scalarTypeName(outType));
                const EngineRun run = runEngine(model, "layernorm", path, rows, inType, outType, input);
                ASSERT_EQ(run.status, Status::OK);
                expectNearReference(model, input, rows, run.output);
            }
        }
    }
}

TEST_F(AiranCudaEngine, AutoUsesTheFusedKernelOnlyWhenTheModelFits)
{
    const std::vector<float> small = randomInput(16, 32, 2);
    const EngineRun fits = runEngine(makeSyntheticMlp(32, {64, 8}, Activation::Relu, 1), "fits", CudaKernelPath::Auto, 16,
                               ScalarType::F16, ScalarType::F32, small);
    ASSERT_EQ(fits.status, Status::OK);
    EXPECT_EQ(fits.variant, "fused kernel");

    // A layer wider than the fused kernel's 1024 columns.
    const MlpModel wide     = makeSyntheticMlp(32, {1040, 8}, Activation::Relu, 1);
    const EngineRun      wideAuto = runEngine(wide, "wide", CudaKernelPath::Auto, 16, ScalarType::F16, ScalarType::F32, small);
    ASSERT_EQ(wideAuto.status, Status::OK);
    EXPECT_EQ(wideAuto.variant, "per-layer kernels");
    expectNearReference(wide, small, 16, wideAuto.output);
    EXPECT_EQ(runEngine(wide, "wide", CudaKernelPath::Fused, 16, ScalarType::F16, ScalarType::F32, small).status,
              Status::UNSUPPORTED_PROFILE);

    // Weights far beyond the shared memory of a block (4 MB).
    const std::vector<float> wideInput = randomInput(16, 1024, 3);
    const MlpModel           big       = makeSyntheticMlp(1024, {1024, 1024, 8}, Activation::Relu, 1);
    const EngineRun bigAuto = runEngine(big, "big", CudaKernelPath::Auto, 16, ScalarType::F16, ScalarType::F32, wideInput);
    ASSERT_EQ(bigAuto.status, Status::OK);
    EXPECT_EQ(bigAuto.variant, "per-layer kernels");
    EXPECT_EQ(runEngine(big, "big", CudaKernelPath::Fused, 16, ScalarType::F16, ScalarType::F32, wideInput).status,
              Status::UNSUPPORTED_PROFILE);
}

TEST_F(AiranCudaEngine, FusedRunsSixteenLayers)
{
    const MlpModel model =
        makeSyntheticMlp(24, std::vector<uint32_t>(MLP_MAX_LAYERS, 24U), Activation::Silu, 9, 0b0100000000100000U);
    const std::vector<float> input = randomInput(33, 24, 4);
    const EngineRun run = runEngine(model, "sixteen", CudaKernelPath::Fused, 33, ScalarType::F32, ScalarType::F32, input);
    ASSERT_EQ(run.status, Status::OK);
    expectNearReference(model, input, 33, run.output);
}

TEST_F(AiranCudaEngine, FusedRunsEveryKernelInstantiation)
{
    // A warp holds 1, 2, 4 and 8 pairs of column tiles (128, 256, 512 and 1024 columns), with a LayerNorm over them.
    for (const uint32_t width : {128U, 256U, 512U, 1024U}) {
        SCOPED_TRACE("width " + std::to_string(width));
        const MlpModel           model = makeSyntheticMlp(16, {width, 8}, Activation::Relu, width, 0b01U);
        const std::vector<float> input = randomInput(20, 16, width);
        const EngineRun run = runEngine(model, "width" + std::to_string(width), CudaKernelPath::Fused, 20, ScalarType::F16,
                                        ScalarType::F32, input);
        if (run.status == Status::UNSUPPORTED_PROFILE) {
            std::printf("[ SKIPPED  ] width %u: the shared memory of a block on this GPU is too small\n", width);
            continue;
        }
        ASSERT_EQ(run.status, Status::OK);
        expectNearReference(model, input, 20, run.output);
    }
}

}  // namespace
}  // namespace cumac_ml::airan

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

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <NvInfer.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <unistd.h>

#include <gtest/gtest.h>

#include "airanArena.h"
#include "airanMlp.h"
#include "airanSession.h"
#include "airanUtil.h"

namespace cumac_ml::airan {
namespace {

constexpr uint32_t ROWS   = 32;
constexpr uint32_t IN_W   = 24;
constexpr uint32_t OUT_W  = 10;
constexpr uint32_t USED   = 20;  // rows of the test slot
constexpr uint32_t INACTIVE_ROW = 5;
constexpr uint32_t NAN_ROW      = 7;

/// Whether a CUDA device exists. Only a CUDA without devices counts as "no": a CUDA that cannot be queried fails the
/// calling test.
bool haveGpu()
{
    CUresult result = cuInit(0);
    int      count  = 0;
    if (result == CUDA_SUCCESS) {
        result = cuDeviceGetCount(&count);
    }
    if (result == CUDA_ERROR_NO_DEVICE) {
        return false;
    }
    EXPECT_EQ(result, CUDA_SUCCESS) << "CUDA cannot be queried: " << cuResultName(result);
    return result == CUDA_SUCCESS && count > 0;
}

/// Whether GDRCopy can run here: its library loads and its kernel driver is present.
bool gdrCopyAvailable()
{
    std::error_code ec;
    return realGdrApi() != nullptr && std::filesystem::exists("/dev/gdrdrv", ec);
}

std::filesystem::path testDir()
{
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / ("airan_session_test_" + std::to_string(::getpid()));
    std::filesystem::create_directories(dir);
    return dir;
}

/// Removes the model files and engine caches of the run.
class TestDirCleanup final : public ::testing::Environment {
public:
    void TearDown() override
    {
        std::error_code ec;
        std::filesystem::remove_all(testDir(), ec);
    }
};

[[maybe_unused]] ::testing::Environment* const g_cleanup = ::testing::AddGlobalTestEnvironment(new TestDirCleanup);

struct SessionCase {
    Backend        backend;
    IoMode         io;
    ScalarType     in;
    ScalarType     out;
    CudaKernelPath path = CudaKernelPath::Auto;
};

class AiranSession : public ::testing::TestWithParam<SessionCase> {
protected:
    void SetUp() override
    {
        if (!haveGpu()) {
            GTEST_SKIP() << "no CUDA device";
        }
        if (GetParam().io == IoMode::GdrCopy && !gdrCopyAvailable()) {
            GTEST_SKIP() << "GDRCopy is not available here: " << realGdrApiError();
        }
        model_ = makeSyntheticMlp(IN_W, {64, 48, OUT_W}, Activation::Relu, 11, 0b010U);  // a LayerNorm in layer 1
        const std::filesystem::path path = testDir() / "mlp.bin";
        ASSERT_EQ(writeMlpFile(path.string(), model_), Status::OK);
        spec_.backend        = GetParam().backend;
        spec_.modelPath      = path.string();
        spec_.inputs         = {TensorSpec{"x", GetParam().in, IN_W}};
        spec_.outputs        = {TensorSpec{"y", GetParam().out, OUT_W}};
        spec_.argmaxOutput   = 0;
        spec_.fp16           = true;
        spec_.engineCacheDir = testDir().string();
        spec_.cudaPath       = GetParam().path;
        cfg_.cudaDeviceOrdinal = 0;
        cfg_.rowCapacity       = ROWS;
        cfg_.ringDepth         = 3;
        cfg_.ioMode            = GetParam().io;
        ASSERT_EQ(session_.initialize(cfg_, spec_), Status::OK);
    }

    [[nodiscard]] float output(const HostResultView& result, std::size_t i) const
    {
        return GetParam().out == ScalarType::F16 ? __half2float(static_cast<const __half*>(result.outputs[0])[i])
                                                 : static_cast<const float*>(result.outputs[0])[i];
    }

    void TearDown() override { EXPECT_EQ(session_.close(), Status::OK); }

    /// Fills a slot: USED rows, row INACTIVE_ROW inactive, row NAN_ROW with a NaN input. False (with a test failure)
    /// when no slot could be leased.
    [[nodiscard]] bool fillSlot(uint64_t slotId, std::vector<float>* input, Lease* lease)
    {
        HostSlotView view;
        const Status acquired = session_.acquire(slotId, &view);
        if (acquired != Status::OK) {
            ADD_FAILURE() << "acquire(" << slotId << "): " << statusName(acquired);
            return false;
        }
        view.header->numRows = USED;
        for (uint32_t r = 0; r < USED; ++r) {
            view.rows[r] = RowRecord{100 + r, 1, r / 8, r == INACTIVE_ROW ? 0U : ROW_FLAG_ACTIVE};
        }
        view.tensors[0].extent[0] = USED;
        std::mt19937                    rng(static_cast<uint32_t>(slotId));
        std::normal_distribution<float> dist(0.0F, 1.0F);
        input->assign(static_cast<std::size_t>(USED) * IN_W, 0.0F);
        for (float& v : *input) {
            v = __half2float(__float2half_rn(dist(rng)));  // FP16 values, exact in both input types
        }
        std::vector<float> withNan = *input;
        withNan[NAN_ROW * IN_W + 3] = std::numeric_limits<float>::quiet_NaN();
        if (GetParam().in == ScalarType::F16) {
            std::vector<__half> bits(withNan.size());
            for (std::size_t i = 0; i < bits.size(); ++i) {
                bits[i] = __float2half_rn(withNan[i]);
            }
            EXPECT_EQ(session_.writeInput(view.lease, view.inputs[0], bits.data(), bits.size() * sizeof(__half)),
                      Status::OK);
        } else {
            EXPECT_EQ(session_.writeInput(view.lease, view.inputs[0], withNan.data(), withNan.size() * sizeof(float)),
                      Status::OK);
        }
        *lease = view.lease;
        return true;
    }

    CollectResult waitFor(const Ticket& ticket, HostResultView* view)
    {
        CollectResult c{};
        for (int i = 0; i < 200000; ++i) {
            c = session_.collect(ticket, view);
            if (c.kind != CollectKind::NOT_READY) {
                break;
            }
        }
        return c;
    }

    MlpModel         model_;
    ModelSpec        spec_;
    SessionConfig    cfg_;
    InferenceSession session_;
};

TEST_P(AiranSession, RunsASlotAndValidatesTheResult)
{
    std::vector<float> input;
    Lease              lease;
    ASSERT_TRUE(fillSlot(9, &input, &lease));
    ASSERT_EQ(session_.setup(lease), Status::OK);
    const SubmitResult submitted = session_.run(lease);
    ASSERT_EQ(submitted.kind, SubmitKind::Accepted);
    HostResultView     result;
    const CollectResult c = waitFor(submitted.ticket, &result);
    ASSERT_EQ(c.kind, CollectKind::READY) << statusName(c.reason);
    ASSERT_NE(result.header, nullptr);
    EXPECT_EQ(result.header->rowCount, USED);
    EXPECT_EQ(result.header->slotId, 9U);
    EXPECT_EQ(result.header->modelVersion, session_.modelVersion());

    const std::vector<float> ref = mlpForward(model_, input.data(), USED, true);
    for (uint32_t r = 0; r < USED; ++r) {
        const RowResult& row = result.rows[r];
        EXPECT_EQ(row.contextId, 100 + r);
        EXPECT_EQ(row.groupId, r / 8);
        if (r == INACTIVE_ROW) {
            EXPECT_EQ(row.status, static_cast<uint16_t>(RowStatus::Inactive));
            EXPECT_EQ(row.argmax, NO_ARGMAX);
            continue;
        }
        if (r == NAN_ROW) {
            EXPECT_EQ(row.status, static_cast<uint16_t>(RowStatus::NonFiniteInput));
            EXPECT_EQ(row.argmax, NO_ARGMAX);
            continue;
        }
        ASSERT_EQ(row.status, static_cast<uint16_t>(RowStatus::Ok)) << "row " << r;
        uint32_t best = 0;
        for (uint32_t k = 0; k < OUT_W; ++k) {
            const double want = static_cast<double>(ref[r * OUT_W + k]);
            EXPECT_NEAR(static_cast<double>(output(result, r * OUT_W + k)), want, 0.03 + 0.02 * std::fabs(want))
                << "row " << r << " col " << k;
            best = ref[r * OUT_W + k] > ref[r * OUT_W + best] ? k : best;
        }
        const auto got = static_cast<uint32_t>(row.argmax);
        // A different argmax is accepted only on a near tie.
        EXPECT_LE(std::fabs(ref[r * OUT_W + got] - ref[r * OUT_W + best]), 0.05F) << "row " << r;
    }
    ASSERT_EQ(session_.release(submitted.ticket), Status::OK);
    const SessionStats stats = session_.getStats();
    EXPECT_EQ(stats.accepted, 1U);
    EXPECT_EQ(stats.ready, 1U);
    EXPECT_EQ(stats.rows[static_cast<std::size_t>(RowStatus::Ok)], USED - 2U);
    EXPECT_EQ(stats.rows[static_cast<std::size_t>(RowStatus::Inactive)], 1U);
    EXPECT_EQ(stats.rows[static_cast<std::size_t>(RowStatus::NonFiniteInput)], 1U);
    const SessionMemoryInfo memory = session_.getMemoryInfo();
    EXPECT_TRUE(memory.initialized);
    EXPECT_GT(memory.engineDeviceBytes, 0U);
    EXPECT_FALSE(memoryInfoToText(memory).empty());
}

TEST_P(AiranSession, RingFullThenReusable)
{
    std::vector<Lease> leases;
    for (uint64_t i = 0; i < cfg_.ringDepth; ++i) {
        HostSlotView view;
        ASSERT_EQ(session_.acquire(i, &view), Status::OK);
        leases.push_back(view.lease);
    }
    HostSlotView view;
    EXPECT_EQ(session_.acquire(99, &view), Status::BUSY);
    for (const Lease& lease : leases) {
        EXPECT_EQ(session_.cancel(lease), Status::OK);
    }
    EXPECT_EQ(session_.acquire(99, &view), Status::OK);
    EXPECT_EQ(session_.cancel(view.lease), Status::OK);
    EXPECT_EQ(session_.getStats().busy, 1U);
}

TEST_P(AiranSession, SetupRejectsAlteredMetadataAndRunRejectsLateSlots)
{
    std::vector<float> input;
    HostSlotView       view;
    ASSERT_EQ(session_.acquire(5, &view), Status::OK);
    view.header->numRows        = 4;
    view.tensors[0].extent[0]   = 4;
    view.header->rowCapacity    = ROWS + 1;
    EXPECT_EQ(session_.setup(view.lease), Status::INVALID_INPUT);
    view.header->rowCapacity    = ROWS;
    const uint64_t rowStride    = view.tensors[0].strideBytes[0];
    view.tensors[0].strideBytes[0] = 4;
    EXPECT_EQ(session_.setup(view.lease), Status::INVALID_INPUT);
    view.tensors[0].strideBytes[0] = rowStride;
    view.header->abiVersion     = ABI_VERSION + 1;
    EXPECT_EQ(session_.setup(view.lease), Status::INVALID_ABI);
    view.header->abiVersion     = ABI_VERSION;
    view.header->deadlineMonoNs = 1;  // long past
    ASSERT_EQ(session_.setup(view.lease), Status::OK);
    const SubmitResult late = session_.run(view.lease);
    EXPECT_EQ(late.kind, SubmitKind::Rejected);
    EXPECT_EQ(late.status, Status::INVALID_INPUT);
    EXPECT_EQ(session_.cancel(view.lease), Status::OK);
    EXPECT_EQ(session_.writeInput(view.lease, view.inputs[0], input.data(), 2), Status::INVALID_STATE);
}

TEST_P(AiranSession, ExpiredTicketsFreeTheirEntry)
{
    for (uint64_t slot = 0; slot < 2U * cfg_.ringDepth; ++slot) {
        std::vector<float> input;
        Lease              lease;
        ASSERT_TRUE(fillSlot(slot, &input, &lease));
        ASSERT_EQ(session_.setup(lease), Status::OK);
        const SubmitResult submitted = session_.run(lease);
        ASSERT_EQ(submitted.kind, SubmitKind::Accepted);
        ASSERT_EQ(session_.expire(submitted.ticket), Status::OK);
        HostResultView result;
        EXPECT_EQ(session_.collect(submitted.ticket, &result).kind, CollectKind::EXPIRED);
        ASSERT_EQ(cuStreamSynchronize(session_.stream()), CUDA_SUCCESS);
    }
    EXPECT_EQ(session_.getStats().expired, 2U * cfg_.ringDepth);
}

INSTANTIATE_TEST_SUITE_P(
    Cases, AiranSession,
    ::testing::Values(
        SessionCase{Backend::TensorRt, IoMode::Device, ScalarType::F16, ScalarType::F32},
        SessionCase{Backend::TensorRt, IoMode::PinnedHost, ScalarType::F16, ScalarType::F32},
        SessionCase{Backend::TensorRt, IoMode::GdrCopy, ScalarType::F16, ScalarType::F32},
        SessionCase{Backend::TensorRt, IoMode::Device, ScalarType::F32, ScalarType::F16},
        SessionCase{Backend::CudaKernel, IoMode::Device, ScalarType::F16, ScalarType::F32, CudaKernelPath::Fused},
        SessionCase{Backend::CudaKernel, IoMode::PinnedHost, ScalarType::F16, ScalarType::F32, CudaKernelPath::Fused},
        SessionCase{Backend::CudaKernel, IoMode::GdrCopy, ScalarType::F16, ScalarType::F32, CudaKernelPath::Fused},
        SessionCase{Backend::CudaKernel, IoMode::Device, ScalarType::F32, ScalarType::F16, CudaKernelPath::Fused},
        SessionCase{Backend::CudaKernel, IoMode::Device, ScalarType::F16, ScalarType::F32, CudaKernelPath::PerLayer},
        SessionCase{Backend::CudaKernel, IoMode::PinnedHost, ScalarType::F16, ScalarType::F32, CudaKernelPath::PerLayer},
        SessionCase{Backend::CudaKernel, IoMode::GdrCopy, ScalarType::F16, ScalarType::F32, CudaKernelPath::PerLayer},
        SessionCase{Backend::CudaKernel, IoMode::Device, ScalarType::F32, ScalarType::F16, CudaKernelPath::PerLayer}),
    [](const ::testing::TestParamInfo<SessionCase>& c) {
        std::string name = backendName(c.param.backend);
        if (c.param.backend == Backend::CudaKernel) {
            name += c.param.path == CudaKernelPath::Fused ? "_fused" : "_perlayer";
        }
        return name + "_" + ioModeName(c.param.io) + "_" + scalarTypeName(c.param.in) + "_" + scalarTypeName(c.param.out);
    });

TEST(AiranSessionConfig, RejectsBadConfigurations)
{
    InferenceSession session;
    SessionConfig    cfg;
    ModelSpec        spec;
    spec.modelPath = "/nonexistent.bin";
    spec.inputs    = {TensorSpec{"x", ScalarType::F16, 4}};
    spec.outputs   = {TensorSpec{"y", ScalarType::F32, 4}};
    EXPECT_EQ(session.initialize(cfg, spec), Status::INVALID_INPUT);  // no device ordinal
    cfg.cudaDeviceOrdinal = 0;
    cfg.rowCapacity       = 0;
    cfg.ringDepth         = 1;
    EXPECT_EQ(session.initialize(cfg, spec), Status::INVALID_INPUT);
    cfg.rowCapacity = 16;
    cfg.streamMode  = StreamMode::CallerOwned;  // without a stream
    EXPECT_EQ(session.initialize(cfg, spec), Status::INVALID_INPUT);
    cfg.streamMode    = StreamMode::ModuleOwned;
    spec.argmaxOutput = 3;
    EXPECT_EQ(session.initialize(cfg, spec), Status::INVALID_INPUT);
    HostSlotView view;
    EXPECT_EQ(session.acquire(1, &view), Status::INVALID_STATE);
    EXPECT_EQ(session.close(), Status::OK);
}

/// A session of `rows` x F16[inWidth] -> F32[outWidth] on a fresh synthetic MLP.
Status openSmallSession(InferenceSession* session, Backend backend, IoMode io, uint32_t rows, uint32_t inWidth,
                        uint32_t outWidth, MlpModel* model)
{
    *model = makeSyntheticMlp(inWidth, {16, outWidth}, Activation::Relu, 5);
    const std::filesystem::path path =
        testDir() / ("small_" + std::to_string(inWidth) + "x" + std::to_string(outWidth) + ".mlp");
    if (writeMlpFile(path.string(), *model) != Status::OK) {
        return Status::IO_ERROR;
    }
    ModelSpec spec;
    spec.backend        = backend;
    spec.modelPath      = path.string();
    spec.inputs         = {TensorSpec{"x", ScalarType::F16, inWidth}};
    spec.outputs        = {TensorSpec{"y", ScalarType::F32, outWidth}};
    spec.argmaxOutput   = 0;
    spec.fp16           = true;
    spec.engineCacheDir = testDir().string();
    SessionConfig cfg;
    cfg.cudaDeviceOrdinal = 0;
    cfg.rowCapacity       = rows;
    cfg.ringDepth         = 2;
    cfg.ioMode            = io;
    return session->initialize(cfg, spec);
}

/// Leases a slot of one active row; the view's header is null when the lease failed.
HostSlotView oneRowSlot(InferenceSession* session, uint64_t deadlineMonoNs)
{
    HostSlotView view;
    if (session->acquire(1, &view) == Status::OK) {
        view.header->numRows        = 1;
        view.header->deadlineMonoNs = deadlineMonoNs;
        view.rows[0]                = RowRecord{7, 1, 0, ROW_FLAG_ACTIVE};
        view.tensors[0].extent[0]   = 1;
    }
    return view;
}

// An odd number of F16 input values ends on 2 bytes; the PinnedHost copy kernel moves whole words.
TEST(AiranSessionPinnedHost, RunsAnOddSizedF16Input)
{
    if (!haveGpu()) {
        GTEST_SKIP() << "no CUDA device";
    }
    for (const Backend backend : {Backend::CudaKernel, Backend::TensorRt}) {
        SCOPED_TRACE(backendName(backend));
        InferenceSession session;
        MlpModel         model;
        ASSERT_EQ(openSmallSession(&session, backend, IoMode::PinnedHost, 1, 3, 2, &model), Status::OK);
        const HostSlotView view = oneRowSlot(&session, 0);
        ASSERT_NE(view.header, nullptr);
        const std::vector<float>  input = {0.5F, -1.25F, 2.0F};
        const std::vector<__half> bits  = {__float2half_rn(input[0]), __float2half_rn(input[1]),
                                           __float2half_rn(input[2])};
        ASSERT_EQ(session.writeInput(view.lease, view.inputs[0], bits.data(), bits.size() * sizeof(__half)), Status::OK);
        ASSERT_EQ(session.setup(view.lease), Status::OK);
        const SubmitResult submitted = session.run(view.lease);
        ASSERT_EQ(submitted.kind, SubmitKind::Accepted);
        ASSERT_EQ(cuStreamSynchronize(session.stream()), CUDA_SUCCESS);
        HostResultView result;
        ASSERT_EQ(session.collect(submitted.ticket, &result).kind, CollectKind::READY);
        const std::vector<float> ref = mlpForward(model, input.data(), 1, true);
        for (uint32_t k = 0; k < 2; ++k) {
            const double want = static_cast<double>(ref[k]);
            EXPECT_NEAR(static_cast<double>(static_cast<const float*>(result.outputs[0])[k]), want,
                        0.03 + 0.02 * std::fabs(want));
        }
        EXPECT_EQ(session.release(submitted.ticket), Status::OK);
        EXPECT_EQ(session.close(), Status::OK);
    }
}

// Fake CLOCK_MONOTONIC: constant until armed; the armed read jumps one second, past every deadline of the test.
uint64_t g_fakeNowNs       = 1'000'000'000'000ULL;
int      g_readsBeforeJump = -1;  ///< clock reads before the jump; -1 = never

uint64_t fakeMonotonicNs() noexcept
{
    if (g_readsBeforeJump >= 0 && g_readsBeforeJump-- == 0) {
        g_fakeNowNs += 1'000'000'000ULL;
    }
    return g_fakeNowNs;
}

// A result whose deadline passes while collect() reads and validates it is expired, not accepted.
TEST(AiranSessionDeadline, ExpiresAResultThatTurnsLateWhileCollected)
{
    if (!haveGpu()) {
        GTEST_SKIP() << "no CUDA device";
    }
    InferenceSession session;
    SessionPlatform  platform;
    platform.monotonicNs = fakeMonotonicNs;
    session.setPlatformForTesting(platform);
    MlpModel model;
    ASSERT_EQ(openSmallSession(&session, Backend::CudaKernel, IoMode::Device, 1, 8, 4, &model), Status::OK);
    const HostSlotView view = oneRowSlot(&session, g_fakeNowNs + 1'000'000U);  // due in 1 ms
    ASSERT_NE(view.header, nullptr);
    ASSERT_EQ(session.setup(view.lease), Status::OK);
    const SubmitResult submitted = session.run(view.lease);
    ASSERT_EQ(submitted.kind, SubmitKind::Accepted);
    ASSERT_EQ(cuStreamSynchronize(session.stream()), CUDA_SUCCESS);
    g_readsBeforeJump = 1;  // collect()'s first deadline check is on time, its check before accepting is late
    HostResultView result;
    EXPECT_EQ(session.collect(submitted.ticket, &result).kind, CollectKind::EXPIRED);
    g_readsBeforeJump = -1;
    EXPECT_EQ(result.header, nullptr);
    EXPECT_EQ(session.getStats().expired, 1U);
    EXPECT_EQ(session.getStats().ready, 0U);
    EXPECT_EQ(session.close(), Status::OK);
}

/// TensorRT errors of the test's engine build.
class TrtTestLogger final : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override
    {
        if (severity <= Severity::kERROR) {
            std::fprintf(stderr, "TensorRT: %s\n", msg);
        }
    }
};

/// Writes a serialized engine of y = relu(x), x and y F32 [rows, width] with dynamic rows (1 to 16), to `path`.
bool writeDynamicRowsEngine(const std::filesystem::path& path, int32_t width)
{
    TrtTestLogger                             logger;
    const std::unique_ptr<nvinfer1::IBuilder> builder(nvinfer1::createInferBuilder(logger));
    if (builder == nullptr) {
        return false;
    }
    const std::unique_ptr<nvinfer1::INetworkDefinition> network(builder->createNetworkV2(0U));
    const std::unique_ptr<nvinfer1::IBuilderConfig>     config(builder->createBuilderConfig());
    if (network == nullptr || config == nullptr) {
        return false;
    }
    nvinfer1::ITensor* x = network->addInput("x", nvinfer1::DataType::kFLOAT, nvinfer1::Dims2(-1, width));
    nvinfer1::IActivationLayer* relu =
        x != nullptr ? network->addActivation(*x, nvinfer1::ActivationType::kRELU) : nullptr;
    if (relu == nullptr) {
        return false;
    }
    relu->getOutput(0)->setName("y");
    network->markOutput(*relu->getOutput(0));
    nvinfer1::IOptimizationProfile* profile = builder->createOptimizationProfile();
    if (profile == nullptr ||
        !profile->setDimensions("x", nvinfer1::OptProfileSelector::kMIN, nvinfer1::Dims2(1, width)) ||
        !profile->setDimensions("x", nvinfer1::OptProfileSelector::kOPT, nvinfer1::Dims2(4, width)) ||
        !profile->setDimensions("x", nvinfer1::OptProfileSelector::kMAX, nvinfer1::Dims2(16, width)) ||
        config->addOptimizationProfile(profile) < 0) {
        return false;
    }
    const std::unique_ptr<nvinfer1::IHostMemory> plan(builder->buildSerializedNetwork(*network, *config));
    if (plan == nullptr) {
        return false;
    }
    std::ofstream out(path, std::ios::binary);
    out.write(static_cast<const char*>(plan->data()), static_cast<std::streamsize>(plan->size()));
    out.close();
    return !out.fail();
}

// A serialized engine whose rows are dynamic: the session gives the input its row count and the engine runs on it.
TEST(AiranSessionTensorRt, RunsAnEngineWithDynamicRows)
{
    if (!haveGpu()) {
        GTEST_SKIP() << "no CUDA device";
    }
    ASSERT_EQ(makeDeviceCurrent(0), Status::OK);  // the engine is built for device 0
    constexpr int32_t           WIDTH     = 8;
    constexpr uint32_t          SLOT_ROWS = 4;
    const std::filesystem::path path      = testDir() / "dynamic_rows.engine";
    ASSERT_TRUE(writeDynamicRowsEngine(path, WIDTH));

    ModelSpec spec;
    spec.backend   = Backend::TensorRt;
    spec.modelPath = path.string();
    spec.inputs    = {TensorSpec{"x", ScalarType::F32, WIDTH}};
    spec.outputs   = {TensorSpec{"y", ScalarType::F32, WIDTH}};
    SessionConfig cfg;
    cfg.cudaDeviceOrdinal = 0;
    cfg.rowCapacity       = SLOT_ROWS;
    cfg.ringDepth         = 2;
    InferenceSession session;
    ASSERT_EQ(session.initialize(cfg, spec), Status::OK);

    HostSlotView view;
    ASSERT_EQ(session.acquire(1, &view), Status::OK);
    view.header->numRows = SLOT_ROWS;
    for (uint32_t r = 0; r < SLOT_ROWS; ++r) {
        view.rows[r] = RowRecord{r, 1, 0, ROW_FLAG_ACTIVE};
    }
    view.tensors[0].extent[0] = SLOT_ROWS;
    std::vector<float> input(static_cast<std::size_t>(SLOT_ROWS) * WIDTH);
    for (std::size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<float>(i) / 8.0F;  // non-negative: y = x
    }
    ASSERT_EQ(session.writeInput(view.lease, view.inputs[0], input.data(), input.size() * sizeof(float)), Status::OK);
    ASSERT_EQ(session.setup(view.lease), Status::OK);
    const SubmitResult submitted = session.run(view.lease);
    ASSERT_EQ(submitted.kind, SubmitKind::Accepted);
    ASSERT_EQ(cuStreamSynchronize(session.stream()), CUDA_SUCCESS);
    HostResultView result;
    ASSERT_EQ(session.collect(submitted.ticket, &result).kind, CollectKind::READY);
    const auto* y = static_cast<const float*>(result.outputs[0]);
    for (std::size_t i = 0; i < input.size(); ++i) {
        EXPECT_EQ(y[i], input[i]) << "value " << i;
    }
    EXPECT_EQ(session.release(submitted.ticket), Status::OK);
    EXPECT_EQ(session.close(), Status::OK);
}

}  // namespace
}  // namespace cumac_ml::airan

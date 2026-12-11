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

#include "ml_bfw_model.h"
#include "ml_bfw_body.h"
#include "device_policy_cuda.h"

#include <cuda_fp16.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iterator>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

TEST(MlBfwBodyArithmeticPolicy, RejectsNullHandle)
{
    EXPECT_FALSE(ml_bfw::body::setArithmeticPolicy(nullptr, 137, true));
    EXPECT_FALSE(ml_bfw::body::setArithmeticPolicy(nullptr, 0, true));
}

#if (ML_BFW_MODEL_MAX_RANK >= 2U && ML_BFW_MODEL_MAX_UES >= 8U && ML_BFW_MODEL_MAX_STREAMS >= 16U) \
    || (ML_BFW_MODEL_MAX_RANK >= 4U && ML_BFW_MODEL_MAX_UES >= 4U && ML_BFW_MODEL_MAX_STREAMS >= 16U)

constexpr std::size_t kAntennas = ML_BFW_MODEL_GNB_ANT;
constexpr std::size_t kPackedLayerBytes = 1 + kAntennas * 2 * 9 / 8;
constexpr std::array<const char*, 4> kFusionControls{
    "ML_LOCAL_BODY_MEGA_ALL", "ML_BFW_HEMB_INV",
    "ML_BFW_INPUT_FUSE", "ML_BFW_PHYS_PACK_FUSED"};
// The input SNR rescale runs the separate input producers, so the runtime never
// dispatches the fused input kernel while it is on.
#ifndef ML_BFW_INPUT_SNR_SCALE
#define ML_BFW_INPUT_SNR_SCALE 1
#endif
constexpr bool kInputFusionAvailable = ML_BFW_INPUT_SNR_SCALE == 0;
constexpr std::array<std::string_view, 4> kFusionKernels{
    "k_mqa_attention_body_all", "k_conv_h_embed_inv",
    "adaptSrsFrobGramCanvasKernel", "wmmse_phys_wood_kernel_w2_pack_mixed"};

enum class Fusion { body, embedding, input, packing, all };
enum class FusionArm { reference, enabled };
enum class ParityComparison { fusion, sampleSchedule };

// Environment controls are read at construction. Each arm restores them before
// another test runs; model instances and graph storage never cross arms.
class ScopedEnvironment final
{
public:
    ScopedEnvironment(const char* const name, const char* const value) : name_{name}
    {
        if(const char* previous = std::getenv(name))
        {
            previous_ = previous;
        }
        const int status = value != nullptr ? setenv(name, value, 1) : unsetenv(name);
        if(status != 0)
        {
            throw std::runtime_error("setenv failed for " + name_);
        }
    }
    ~ScopedEnvironment()
    {
        if(previous_)
        {
            static_cast<void>(setenv(name_.c_str(), previous_->c_str(), 1));
        }
        else
        {
            static_cast<void>(unsetenv(name_.c_str()));
        }
    }
    ScopedEnvironment(const ScopedEnvironment&) = delete;
    ScopedEnvironment& operator=(const ScopedEnvironment&) = delete;
    ScopedEnvironment(ScopedEnvironment&&) = delete;
    ScopedEnvironment& operator=(ScopedEnvironment&&) = delete;

private:
    std::string name_;
    std::optional<std::string> previous_;
};

void checkCuda(const CUresult status)
{
    if(status != CUDA_SUCCESS)
    {
        const char* name = nullptr;
        static_cast<void>(cuGetErrorName(status, &name));
        throw std::runtime_error(name != nullptr ? name : "CUDA call failed");
    }
}

struct ParityCase final
{
    uint32_t capacity{};
    uint8_t canvasUes{};
    uint8_t rank{};
    bool masked{};
    Fusion fusion{Fusion::all};
    const char* splitMap{};
    std::array<bool, 4> qualifiedDispatch{};
    ParityComparison comparison{ParityComparison::fusion};
    std::array<unsigned int, 3> splitPhysicsGrid{};
    int16_t beamIdBase{-1};
};

[[nodiscard]] std::vector<ParityCase> parityCases()
{
    std::vector<ParityCase> cases;
    // Literal dispatch contract for the fixed SM120 / 82-SM windows below.
    // SDK N4/411 and K32/822 retain legacy subset arithmetic, so full Body and
    // invariant embedding deliberately stay unfused there. Packing is canvas-only.
    static constexpr ParityCase windows[]{
            {.capacity = 136,
             .canvasUes = 8,
             .rank = 2,
             .masked = false,
             .fusion = Fusion::all,
             .splitMap = "",
             .qualifiedDispatch = {true, true, true, false}},
            {.capacity = 408,
             .canvasUes = 8,
             .rank = 2,
             .masked = false,
             .fusion = Fusion::all,
             .splitMap = "",
             .qualifiedDispatch = {true, true, true, false}},
            {.capacity = 812,
             .canvasUes = 8,
             .rank = 2,
             .masked = false,
             .fusion = Fusion::all,
             .splitMap = "",
             .qualifiedDispatch = {true, true, true, false}},
            {.capacity = 137,
             .canvasUes = 8,
             .rank = 2,
             .masked = true,
             .fusion = Fusion::all,
             .splitMap = "",
             .qualifiedDispatch = {true, true, true, true}},
            {.capacity = 411,
             .canvasUes = 8,
             .rank = 2,
             .masked = true,
             .fusion = Fusion::all,
             .splitMap = "",
             .qualifiedDispatch = {true, true, true, true}},
            {.capacity = 822,
             .canvasUes = 8,
             .rank = 2,
             .masked = true,
             .fusion = Fusion::all,
             .splitMap = "",
             .qualifiedDispatch = {true, true, true, true}},
            {.capacity = 136,
             .canvasUes = 16,
             .rank = 2,
             .masked = false,
             .fusion = Fusion::all,
             .splitMap = "",
             .qualifiedDispatch = {true, true, true, false}},
            {.capacity = 408,
             .canvasUes = 16,
             .rank = 2,
             .masked = false,
             .fusion = Fusion::all,
             .splitMap = "",
             .qualifiedDispatch = {true, true, true, false}},
            {.capacity = 812,
             .canvasUes = 16,
             .rank = 2,
             .masked = false,
             .fusion = Fusion::all,
             .splitMap = "",
             .qualifiedDispatch = {true, true, true, false}},
            {.capacity = 137,
             .canvasUes = 16,
             .rank = 2,
             .masked = true,
             .fusion = Fusion::all,
             .splitMap = "",
             .qualifiedDispatch = {true, true, true, true}},
            {.capacity = 411,
             .canvasUes = 16,
             .rank = 2,
             .masked = true,
             .fusion = Fusion::all,
             .splitMap = "",
             .qualifiedDispatch = {true, true, true, true}},
            {.capacity = 822,
             .canvasUes = 16,
             .rank = 2,
             .masked = true,
             .fusion = Fusion::all,
             .splitMap = "",
             .qualifiedDispatch = {false, false, true, true}},
            {.capacity = 136,
             .canvasUes = 4,
             .rank = 4,
             .masked = false,
             .fusion = Fusion::all,
             .splitMap = "",
             .qualifiedDispatch = {true, true, true, false}},
            {.capacity = 408,
             .canvasUes = 4,
             .rank = 4,
             .masked = false,
             .fusion = Fusion::all,
             .splitMap = "",
             .qualifiedDispatch = {true, true, true, false}},
            {.capacity = 812,
             .canvasUes = 4,
             .rank = 4,
             .masked = false,
             .fusion = Fusion::all,
             .splitMap = "",
             .qualifiedDispatch = {true, true, true, false}},
            {.capacity = 137,
             .canvasUes = 4,
             .rank = 4,
             .masked = true,
             .fusion = Fusion::all,
             .splitMap = "",
             .qualifiedDispatch = {true, true, true, true}},
            {.capacity = 411,
             .canvasUes = 4,
             .rank = 4,
             .masked = true,
             .fusion = Fusion::all,
             .splitMap = "",
             .qualifiedDispatch = {false, false, true, true}},
            {.capacity = 822,
             .canvasUes = 4,
             .rank = 4,
             .masked = true,
             .fusion = Fusion::all,
             .splitMap = "",
             .qualifiedDispatch = {false, false, true, true}},
            {.capacity = 136,
             .canvasUes = 8,
             .rank = 4,
             .masked = false,
             .fusion = Fusion::all,
             .splitMap = "",
             .qualifiedDispatch = {true, true, true, false}},
            {.capacity = 408,
             .canvasUes = 8,
             .rank = 4,
             .masked = false,
             .fusion = Fusion::all,
             .splitMap = "",
             .qualifiedDispatch = {true, true, true, false}},
            {.capacity = 812,
             .canvasUes = 8,
             .rank = 4,
             .masked = false,
             .fusion = Fusion::all,
             .splitMap = "",
             .qualifiedDispatch = {true, true, true, false}},
            {.capacity = 137,
             .canvasUes = 8,
             .rank = 4,
             .masked = true,
             .fusion = Fusion::all,
             .splitMap = "",
             .qualifiedDispatch = {true, true, true, true}},
            {.capacity = 411,
             .canvasUes = 8,
             .rank = 4,
             .masked = true,
             .fusion = Fusion::all,
             .splitMap = "",
             .qualifiedDispatch = {true, true, true, true}},
            {.capacity = 822,
             .canvasUes = 8,
             .rank = 4,
             .masked = true,
             .fusion = Fusion::all,
             .splitMap = "",
             .qualifiedDispatch = {false, false, true, true}},
    };
    for(const auto& window : windows)
    {
        if(window.rank > ML_BFW_MODEL_MAX_RANK || window.canvasUes > ML_BFW_MODEL_MAX_UES
           || window.canvasUes * window.rank > ML_BFW_MODEL_MAX_STREAMS)
        {
            continue;
        }
        cases.push_back(window);
    }
    if(ML_BFW_MODEL_MAX_RANK >= 2U && ML_BFW_MODEL_MAX_UES >= 16U
       && ML_BFW_MODEL_MAX_STREAMS >= 32U)
    {
        for(const auto fusion : {Fusion::body, Fusion::embedding, Fusion::input, Fusion::packing})
        {
            cases.push_back({.capacity = 137, .canvasUes = 16, .rank = 2,
                             .masked = true, .fusion = fusion, .splitMap = "",
                             .qualifiedDispatch = {true, true, true, true}});
        }
        cases.push_back({.capacity = 411, .canvasUes = 16, .rank = 2, .masked = true,
                         .fusion = Fusion::all, .splitMap = "16x2:411=pair-balanced@rzf",
                         .qualifiedDispatch = {true, true, true, true}});
        cases.push_back({.capacity = 822, .canvasUes = 16, .rank = 2, .masked = true,
                         .fusion = Fusion::all, .splitMap = "16x2:822=triple-256@gram",
                         .qualifiedDispatch = {false, false, true, true}});
    }
    static constexpr ParityCase schedules[]{
        {.capacity = 411, .canvasUes = 16, .rank = 2, .masked = true,
         .splitMap = "16x2:411=pair-balanced@rzf", .comparison = ParityComparison::sampleSchedule,
         .splitPhysicsGrid = {103, 103, 0}},
        {.capacity = 822, .canvasUes = 16, .rank = 2, .masked = true,
         .splitMap = "16x2:822=triple-256@gram", .comparison = ParityComparison::sampleSchedule,
         .splitPhysicsGrid = {128, 142, 142}},
        {.capacity = 411, .canvasUes = 4, .rank = 4, .masked = true,
         .splitMap = "4x4:411=pair-247@gram", .comparison = ParityComparison::sampleSchedule,
         .splitPhysicsGrid = {124, 82, 0}},
        {.capacity = 822, .canvasUes = 4, .rank = 4, .masked = true,
         .splitMap = "4x4:822=triple-256@gram", .comparison = ParityComparison::sampleSchedule,
         .splitPhysicsGrid = {128, 142, 142}},
        {.capacity = 411, .canvasUes = 8, .rank = 4, .masked = true,
         .splitMap = "8x4:411=pair-247@gram", .comparison = ParityComparison::sampleSchedule,
         .splitPhysicsGrid = {124, 82, 0}},
        {.capacity = 822, .canvasUes = 8, .rank = 4, .masked = true,
         .splitMap = "8x4:822=pair-330@gram", .comparison = ParityComparison::sampleSchedule,
         .splitPhysicsGrid = {165, 246, 0}},
    };
    std::ranges::copy_if(schedules, std::back_inserter(cases), [](const auto& test)
    {
        return ML_BFW_MODEL_MAX_UES >= 8U
            && test.rank <= ML_BFW_MODEL_MAX_RANK && test.canvasUes <= ML_BFW_MODEL_MAX_UES
            && test.canvasUes * test.rank <= ML_BFW_MODEL_MAX_STREAMS;
    });
    for(const int16_t beamId : {int16_t{0x1234}, int16_t{0x7FF8}})
    {
        if(ML_BFW_MODEL_MAX_UES < 8U || ML_BFW_MODEL_MAX_RANK < 2U)
        {
            continue;
        }
        cases.push_back({.capacity = 137, .canvasUes = 8, .rank = 2, .masked = true,
                         .splitMap = "", .qualifiedDispatch = {true, true, true, true},
                         .beamIdBase = beamId});
        if(ML_BFW_MODEL_MAX_RANK >= 4U && ML_BFW_MODEL_MAX_STREAMS >= 32U)
        {
            cases.push_back({.capacity = 411, .canvasUes = 8, .rank = 4, .masked = true,
                             .splitMap = "8x4:411=pair-247@gram",
                             .qualifiedDispatch = {true, true, true, true}, .beamIdBase = beamId});
        }
    }
    return cases;
}

struct Output final
{
    std::vector<cuComplex> weights;
    std::vector<uint8_t> packed;
    std::array<bool, 4> dispatched{};
    std::vector<unsigned int> physicsGrid;
};

class MlBfwFusionParity : public ::testing::TestWithParam<ParityCase>
{
protected:
    void SetUp() override
    {
        ASSERT_EQ(cuInit(0), CUDA_SUCCESS) << "This GPU regression requires a CUDA driver";
        checkCuda(cuCtxGetCurrent(&previousContext_));
        checkCuda(cuDeviceGet(&device_, 0));
        checkCuda(cuDevicePrimaryCtxRetain(&context_, device_));
        checkCuda(cuCtxSetCurrent(context_));
        int major = 0;
        int minor = 0;
        int sms = 0;
        checkCuda(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device_));
        checkCuda(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device_));
        checkCuda(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device_));
        if(major != 12 || minor != 0 || sms != 82)
        {
            GTEST_SKIP() << "Fusion qualification requires SM120 / 82 SMs; got "
                         << major << '.' << minor << " / " << sms;
        }
        checkCuda(cuStreamCreate(&stream_, CU_STREAM_NON_BLOCKING));
        CUstreamAttrValue attributes{};
        attributes.syncPolicy = CU_SYNC_POLICY_SPIN;
        checkCuda(cuStreamSetAttribute(stream_, CU_STREAM_ATTRIBUTE_SYNCHRONIZATION_POLICY, &attributes));
    }

    void TearDown() override
    {
        releaseArm();
        if(stream_ != nullptr)
        {
            static_cast<void>(cuStreamDestroy(stream_));
        }
        if(context_ != nullptr)
        {
            static_cast<void>(cuDevicePrimaryCtxRelease(device_));
            static_cast<void>(cuCtxSetCurrent(previousContext_));
        }
    }

    [[nodiscard]] Output run(const FusionArm arm)
    {
        const auto& test = GetParam();
        const auto enabled = [&](const int index)
        {
            if(test.comparison == ParityComparison::sampleSchedule)
            {
                return false;
            }
            // Invariant embedding requires the Body request in both arms.
            return (index == 0 && test.fusion == Fusion::embedding)
                || (arm == FusionArm::enabled
                    && (test.fusion == Fusion::all || static_cast<int>(test.fusion) == index));
        };
        const ScopedEnvironment body{kFusionControls[0], enabled(0) ? "1" : "0"};
        const ScopedEnvironment embedding{kFusionControls[1], enabled(1) ? "1" : "0"};
        const ScopedEnvironment input{kFusionControls[2], enabled(2) ? "1" : "0"};
        const ScopedEnvironment packing{kFusionControls[3], enabled(3) ? "1" : "0"};
        const ScopedEnvironment plan{"ML_BFW_SAMPLE_SPLIT_PLAN", "off"};
        const ScopedEnvironment map{"ML_BFW_SAMPLE_SPLIT_MAP",
            test.splitMap[0] == '\0' || (test.comparison == ParityComparison::sampleSchedule
                                         && arm == FusionArm::reference)
                ? nullptr : test.splitMap};
        const ScopedEnvironment canvas{"ML_BFW_SAMPLE_SPLIT_CANVAS", nullptr};
        const ScopedEnvironment stagger{"ML_BFW_SAMPLE_SPLIT_STAGGER", nullptr};
        const ScopedEnvironment collapse{"ML_BFW_COLLAPSE_FLOOR", "0"};

        model_.reset(ml_bfw::createModel());
        if(model_ == nullptr)
        {
            throw std::runtime_error("createModel failed");
        }
        const mlBfwStaticConfig config{
            .struct_size = sizeof(mlBfwStaticConfig), .max_samples_capacity = test.capacity,
            .n_ues = test.comparison == ParityComparison::sampleSchedule ? 8U : test.canvasUes,
            .rank = test.comparison == ParityComparison::sampleSchedule ? 2U : test.rank};
        checkModel(model_->configure(config));
        checkModel(model_->initialize());

        const uint16_t ues = test.masked ? static_cast<uint16_t>(test.canvasUes - 1) : test.canvasUes;
        const uint16_t rank = test.masked && test.rank == 4 ? 3 : test.rank;
        const uint32_t streams = ues * rank;
        const uint32_t bucket = test.canvasUes * test.rank;
        const std::size_t elements = static_cast<std::size_t>(test.capacity) * kAntennas * streams;
        std::vector<__half2> channels(elements);
        std::mt19937 generator{6483};
        for(auto& channel : channels)
        {
            // Fixed, dense, sample-dependent data shared bit-for-bit by both arms.
            const float real = static_cast<float>(generator() & 0xFFFFU) / 65536.0F - 0.5F;
            const float imaginary = static_cast<float>(generator() & 0xFFFFU) / 65536.0F - 0.5F;
            channel = __floats2half2_rn(real, imaginary);
        }
        checkCuda(cuMemAlloc(&srs_, elements * sizeof(__half2)));
        checkCuda(cuMemcpyHtoD(srs_, channels.data(), elements * sizeof(__half2)));
        const std::size_t layerBytes{kPackedLayerBytes + (test.beamIdBase >= 0 ? 2U : 0U)};
        const std::size_t packedBytes = static_cast<std::size_t>(test.capacity) * streams * layerBytes;
        checkCuda(cuMemAlloc(&packed_, packedBytes));
        checkCuda(cuMemsetD8(packed_, 0xA5, packedBytes));
        std::vector<mlBfwSrsLayerInput> layers(streams);
        for(uint32_t index = 0; index < streams; ++index)
        {
            auto& layer = layers[index];
            layer.channel = reinterpret_cast<const __half2*>(srs_) + index;
            layer.strides[0] = static_cast<int32_t>(kAntennas * streams);
            layer.strides[1] = static_cast<int32_t>(streams);
            layer.strides[2] = 1;
            layer.element_size_bytes = ML_BFW_SRS_COMPLEX_FP16_BYTES;
            layer.prb_group_stride = 1;
            layer.n_valid_prg = static_cast<uint16_t>(test.capacity);
        }
        std::vector<float> snr(ues);
        for(std::size_t ue = 0; ue < snr.size(); ++ue)
        {
            snr[ue] = -10.0F + static_cast<float>(ue % 11) * 5.0F;
        }
        mlBfwGroupInput group{};
        group.layers = layers.data();
        group.ue_snr_db = snr.data();
        group.bfw_comp_coef = reinterpret_cast<uint8_t*>(packed_);
        group.streams = streams;
        group.rank = rank;
        group.n_ues = ues;
        group.n_prb_groups = test.capacity;
        group.beam_id_offset = test.beamIdBase;
        mlBfwBinding binding{};
        binding.struct_size = sizeof(binding);
        binding.groups = &group;
        binding.group_count = 1;
        binding.compression_bitwidth = 9;
        binding.beta = 16384.0F;
        binding.expect_n_ues = test.canvasUes;
        binding.expect_rank = test.rank;
        binding.expect_collapsed = test.masked ? 1 : 0;
        uint32_t active = 0;
        checkModel(model_->bind(binding, active));
        if(active != test.capacity)
        {
            throw std::runtime_error("binding did not activate the complete test window");
        }
        checkModel(model_->enqueue(stream_, test.capacity));
        checkCuda(cuStreamSynchronize(stream_));
        checkCuda(cuStreamBeginCapture(stream_, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
        const auto enqueueStatus = model_->enqueue(stream_, test.capacity);
        const auto captureStatus = cuStreamEndCapture(stream_, &graph_);
        checkModel(enqueueStatus);
        checkCuda(captureStatus);

        Output output;
        collectDispatch(graph_, output);
        checkCuda(cuGraphInstantiate(&executable_, graph_, 0));
        checkCuda(cuGraphUpload(executable_, stream_));
        checkCuda(cuStreamSynchronize(stream_));
        checkCuda(cuMemsetD8Async(packed_, 0xA5, packedBytes, stream_));
        checkCuda(cuGraphLaunch(executable_, stream_));
        checkCuda(cuStreamSynchronize(stream_));
        cuComplex* channel = nullptr;
        cuComplex* weights = nullptr;
        float* conditioning = nullptr;
        uint32_t* flags = nullptr;
        checkModel(model_->getBuffers(&channel, &conditioning, &weights, &flags));
        output.weights.resize(static_cast<std::size_t>(test.capacity) * kAntennas * bucket);
        output.packed.resize(packedBytes);
        checkCuda(cuMemcpyDtoH(output.weights.data(), reinterpret_cast<CUdeviceptr>(weights),
                              output.weights.size() * sizeof(cuComplex)));
        checkCuda(cuMemcpyDtoH(output.packed.data(), packed_, packedBytes));
        releaseArm();
        return output;
    }

private:
    void checkModel(const ml_bfw::ModelStatus status) const
    {
        if(status != ml_bfw::ModelStatus::kSuccess)
        {
            throw std::runtime_error(model_->getLastError());
        }
    }

    static void collectDispatch(const CUgraph graph, Output& output)
    {
        std::size_t count = 0;
        checkCuda(cuGraphGetNodes(graph, nullptr, &count));
        std::vector<CUgraphNode> nodes(count);
        checkCuda(cuGraphGetNodes(graph, nodes.data(), &count));
        for(const auto node : nodes)
        {
            CUgraphNodeType type{};
            checkCuda(cuGraphNodeGetType(node, &type));
            if(type == CU_GRAPH_NODE_TYPE_GRAPH)
            {
                CUgraph child = nullptr;
                checkCuda(cuGraphChildGraphNodeGetGraph(node, &child));
                collectDispatch(child, output);
            }
            else if(type == CU_GRAPH_NODE_TYPE_KERNEL)
            {
                CUDA_KERNEL_NODE_PARAMS parameters{};
                checkCuda(cuGraphKernelNodeGetParams(node, &parameters));
                const char* name = nullptr;
                checkCuda(cuFuncGetName(&name, parameters.func));
                for(std::size_t index = 0; index < kFusionKernels.size(); ++index)
                {
                    output.dispatched[index] = output.dispatched[index]
                        || std::string_view{name}.find(kFusionKernels[index]) != std::string_view::npos;
                }
                if(std::string_view{name}.find("wmmse_phys_wood_kernel_w2") != std::string_view::npos)
                {
                    output.physicsGrid.push_back(parameters.gridDimX);
                }
            }
        }
    }

    void releaseArm() noexcept
    {
        if(stream_ != nullptr)
        {
            static_cast<void>(cuStreamSynchronize(stream_));
        }
        if(executable_ != nullptr)
        {
            static_cast<void>(cuGraphExecDestroy(executable_));
            executable_ = nullptr;
        }
        if(graph_ != nullptr)
        {
            static_cast<void>(cuGraphDestroy(graph_));
            graph_ = nullptr;
        }
        model_.reset();
        if(srs_ != 0)
        {
            static_cast<void>(cuMemFree(srs_));
            srs_ = 0;
        }
        if(packed_ != 0)
        {
            static_cast<void>(cuMemFree(packed_));
            packed_ = 0;
        }
    }

    CUdevice device_{};
    CUcontext previousContext_{};
    CUcontext context_{};
    CUstream stream_{};
    CUgraph graph_{};
    CUgraphExec executable_{};
    CUdeviceptr srs_{};
    CUdeviceptr packed_{};
    std::unique_ptr<ml_bfw::IModel, decltype(&ml_bfw::destroyModel)> model_{nullptr, ml_bfw::destroyModel};
};

// This fixture reuses CUDA ownership only; the wiring check needs no parity parameter.
class MlBfwBodyArithmeticWiring : public MlBfwFusionParity {};

TEST_F(MlBfwBodyArithmeticWiring, AppliesAcceptedPolicyToMaskedBody)
{
    if(ML_BFW_MODEL_MAX_UES < 16U || ML_BFW_MODEL_MAX_RANK < 2U)
    {
        GTEST_SKIP() << "Arithmetic override wiring requires the 16-UE packed-rank-two Body";
    }
    const ScopedEnvironment bodyFusion{"ML_LOCAL_BODY_MEGA_ALL", "0"};
    CUdevice device{};
    ASSERT_EQ(cuCtxGetDevice(&device), CUDA_SUCCESS);
    ml_bfw::device_policy::Policy devicePolicy{};
    ASSERT_EQ(ml_bfw::device_policy::query(device, devicePolicy), CUDA_SUCCESS);
    const std::unique_ptr<ml_bfw::body::Handle, decltype(&ml_bfw::body::destroy)> body{
        ml_bfw::body::create(16, true, 1, 2, devicePolicy), ml_bfw::body::destroy};
    ASSERT_NE(body, nullptr);
    ml_bfw::body::setModelCapacity(body.get(), 137);
    EXPECT_TRUE(ml_bfw::body::setArithmeticPolicy(body.get(), 137, true));
    EXPECT_TRUE(ml_bfw::body::setPoint(body.get(), 1, 32, 2, 2, true));
    EXPECT_FALSE(ml_bfw::body::setArithmeticPolicy(body.get(), 411, false));
    EXPECT_TRUE(ml_bfw::body::setPoint(body.get(), 1, 32, 2, 2, true));
    EXPECT_TRUE(ml_bfw::body::setArithmeticPolicy(body.get(), 0, false));
    EXPECT_TRUE(ml_bfw::body::setPoint(body.get(), 1, 32, 2, 2, true));
}

TEST_P(MlBfwFusionParity, CapturedDispatchPreservesNativeAndPackedOutput)
{
    const auto reference = run(FusionArm::reference);
    const auto fused = run(FusionArm::enabled);
    const auto& test = GetParam();
    for(std::size_t index = 0; index < kFusionControls.size(); ++index)
    {
        const auto selectedFusion{static_cast<Fusion>(index)};
        const bool referenceRequested{test.comparison == ParityComparison::fusion
                                      && index == 0 && test.fusion == Fusion::embedding};
        const bool fusedRequested{test.comparison == ParityComparison::fusion
                                  && (referenceRequested || test.fusion == Fusion::all
                                      || test.fusion == selectedFusion)};
        const bool qualified{test.qualifiedDispatch[index]
                             && (selectedFusion != Fusion::input || kInputFusionAvailable)};
        EXPECT_EQ(reference.dispatched[index], referenceRequested && qualified)
            << kFusionControls[index] << " reference dispatch";
        EXPECT_EQ(fused.dispatched[index], fusedRequested && qualified)
            << kFusionControls[index] << " enabled dispatch";
    }
    if(test.comparison == ParityComparison::sampleSchedule)
    {
        // Two WMMSE stages; each subset has a paired-sample Physics launch.
        const std::vector<unsigned int> unsplit{(test.capacity + 1) / 2, (test.capacity + 1) / 2};
        std::vector<unsigned int> expected;
        for(const auto grid : test.splitPhysicsGrid)
        {
            if(grid != 0)
            {
                expected.insert(expected.end(), 2, grid);
            }
        }
        auto actual{fused.physicsGrid};
        std::ranges::sort(expected);
        std::ranges::sort(actual);
        EXPECT_EQ(reference.physicsGrid, unsplit);
        EXPECT_EQ(actual, expected) << "The explicit schedule must execute the requested subsets";
    }
    ASSERT_EQ(reference.weights.size(), fused.weights.size());
    double energy = 0.0;
    double error = 0.0;
    double maximumComponentError = 0.0;
    std::size_t differentWeights = 0;
    for(std::size_t index = 0; index < reference.weights.size(); ++index)
    {
        const auto a = reference.weights[index];
        const auto b = fused.weights[index];
        ASSERT_TRUE(std::isfinite(a.x) && std::isfinite(a.y)
                    && std::isfinite(b.x) && std::isfinite(b.y)) << "index=" << index;
        const double referenceReal = a.x;
        const double referenceImaginary = a.y;
        const double real = referenceReal - static_cast<double>(b.x);
        const double imaginary = referenceImaginary - static_cast<double>(b.y);
        energy += referenceReal * referenceReal + referenceImaginary * referenceImaginary;
        error += real * real + imaginary * imaginary;
        maximumComponentError = std::max(maximumComponentError,
                                         std::max(std::abs(real), std::abs(imaginary)));
        differentWeights += a.x != b.x || a.y != b.y;
    }
    ASSERT_GT(energy, 0.0) << "A zero reference would make the comparison degenerate";
    if(test.comparison == ParityComparison::fusion && test.fusion == Fusion::packing)
    {
        EXPECT_EQ(differentWeights, 0U)
            << "Packing-only fusion changes native weights; maximum_component_error="
            << maximumComponentError;
    }
    // Native model qualification permits 2% relative RMSE. Packing still must
    // preserve exact bytes for these fixed-input, arithmetic-preserving fusions.
    EXPECT_LE(std::sqrt(error / energy), 0.02);
    EXPECT_EQ(reference.packed, fused.packed)
        << "relative_rmse=" << std::sqrt(error / energy)
        << " different_weights=" << differentWeights
        << " maximum_component_error=" << maximumComponentError;
    if(test.beamIdBase >= 0)
    {
        struct HeaderProbe final
        {
            std::size_t prg{};
            std::array<uint8_t, 2> firstLayer{};
            std::array<uint8_t, 2> secondLayer{};
        };
        // Big-endian beam IDs, independently enumerated at the wrap into bit 15
        // and at the 247-entry follower's nonzero group-local origin.
        static constexpr HeaderProbe low[]{
            {.prg = 0, .firstLayer = {0x12, 0x34}, .secondLayer = {0x12, 0xBD}},
            {.prg = 9, .firstLayer = {0x12, 0x3D}, .secondLayer = {0x12, 0xC6}},
            {.prg = 247, .firstLayer = {0x13, 0x2B}, .secondLayer = {0x13, 0xB4}}};
        static constexpr HeaderProbe high[]{
            {.prg = 0, .firstLayer = {0x7F, 0xF8}, .secondLayer = {0x80, 0x81}},
            {.prg = 9, .firstLayer = {0x80, 0x01}, .secondLayer = {0x80, 0x8A}},
            {.prg = 247, .firstLayer = {0x80, 0xEF}, .secondLayer = {0x81, 0x78}}};
        const auto& probes{test.beamIdBase == 0x1234 ? low : high};
        constexpr std::size_t layerBytes{kPackedLayerBytes + 2};
        for(const auto& probe : probes)
        {
            if(probe.prg >= test.capacity)
            {
                continue;
            }
            for(std::size_t byte = 0; byte < 2; ++byte)
            {
                EXPECT_EQ(fused.packed[probe.prg * layerBytes + 1 + byte], probe.firstLayer[byte]);
                EXPECT_EQ(fused.packed[(test.capacity + probe.prg) * layerBytes + 1 + byte],
                          probe.secondLayer[byte]);
            }
        }
    }
    EXPECT_TRUE(std::any_of(fused.packed.begin(), fused.packed.end(),
                           [](const uint8_t byte) { return byte != 0xA5; }));
    EXPECT_TRUE(std::any_of(fused.packed.begin(), fused.packed.end(),
                           [](const uint8_t byte) { return byte != 0; }));
}

INSTANTIATE_TEST_SUITE_P(QualifiedWindows, MlBfwFusionParity,
                        ::testing::ValuesIn(parityCases()),
                        [](const ::testing::TestParamInfo<ParityCase>& caseInfo)
                        {
                            const auto& test = caseInfo.param;
                            return "C" + std::to_string(test.capacity) + "U"
                                + std::to_string(test.canvasUes) + "R" + std::to_string(test.rank)
                                + (test.masked ? "Masked" : "Uniform")
                                + (test.fusion == Fusion::all ? "All"
                                   : "Fusion" + std::to_string(static_cast<int>(test.fusion)))
                                + (test.splitMap[0] == '\0' ? "Default" : "Split")
                                + (test.comparison == ParityComparison::sampleSchedule ? "VsUnsplit" : "")
                                + (test.beamIdBase < 0 ? "" : "Beam" + std::to_string(test.beamIdBase));
                        });

#else

TEST(MlBfwFusionParity, NoQualifiedFusionMatrix)
{
    GTEST_SKIP() << "This model build has no qualified rank-two/four fusion canvas";
}

#endif

} // namespace

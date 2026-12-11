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

#include "ml_chest_runtime.h"
#include "ml_chest_dgl_test_kernel.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <memory>
#include <optional>
#include <type_traits>
#include <vector>

#include <cuda.h>
#include <gtest/gtest.h>
#include <stdlib.h>

namespace {

constexpr uint32_t kCapacity = 4;
constexpr uint32_t kFullBandPlan = MLBASED_MODEL_PLAN_COUNT - 1;
constexpr unsigned char kOutputSentinel = 0xa5;
constexpr uint16_t kHalfPointFive = 0x3800;
constexpr uint16_t kHalfQuietNan = 0x7e00;

class ScopedParamsEnvironment final {
public:
    ScopedParamsEnvironment()
    {
        if (const char* value = std::getenv("ML_CHEST_PARAMS")) {
            original_ = value;
        }
    }

    ~ScopedParamsEnvironment()
    {
        const int status = original_ ? ::setenv("ML_CHEST_PARAMS", original_->c_str(), 1)
                                     : ::unsetenv("ML_CHEST_PARAMS");
        EXPECT_EQ(0, status);
    }

    ScopedParamsEnvironment(const ScopedParamsEnvironment&) = delete;
    ScopedParamsEnvironment& operator=(const ScopedParamsEnvironment&) = delete;
    ScopedParamsEnvironment(ScopedParamsEnvironment&&) = delete;
    ScopedParamsEnvironment& operator=(ScopedParamsEnvironment&&) = delete;

private:
    std::optional<std::string> original_{};
};

class ScopedParamsDirectory final {
public:
    ScopedParamsDirectory() : created_{::mkdtemp(path_) != nullptr} {}

    ~ScopedParamsDirectory()
    {
        if (created_) {
            std::error_code error;
            std::filesystem::remove_all(path_, error);
            EXPECT_FALSE(error) << error.message();
        }
    }

    ScopedParamsDirectory(const ScopedParamsDirectory&) = delete;
    ScopedParamsDirectory& operator=(const ScopedParamsDirectory&) = delete;
    ScopedParamsDirectory(ScopedParamsDirectory&&) = delete;
    ScopedParamsDirectory& operator=(ScopedParamsDirectory&&) = delete;

    [[nodiscard]] const char* path() const noexcept { return created_ ? path_ : nullptr; }

private:
    char path_[sizeof("/tmp/mlchest_mode_test.XXXXXX")]{"/tmp/mlchest_mode_test.XXXXXX"};
    bool created_{};
};

[[nodiscard]] cudaStream_t runtimeStream(const CUstream stream) noexcept
{
    return reinterpret_cast<cudaStream_t>(stream);
}

class MlBasedModelInactiveTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        ASSERT_EQ(CUDA_SUCCESS, cuInit(0));
        int deviceCount = 0;
        if (cuDeviceGetCount(&deviceCount) != CUDA_SUCCESS || deviceCount == 0) {
            GTEST_SKIP() << "ML-based ChEst model test requires a CUDA device";
        }

        ASSERT_EQ(CUDA_SUCCESS, cuDeviceGet(&device_, 0));
        ASSERT_EQ(CUDA_SUCCESS, cuDevicePrimaryCtxSetFlags(device_, CU_CTX_SCHED_SPIN));
        CUcontext context{};
        ASSERT_EQ(CUDA_SUCCESS, cuDevicePrimaryCtxRetain(&context, device_));
        contextRetained_ = true;
        ASSERT_EQ(CUDA_SUCCESS, cuCtxSetCurrent(context));
        ASSERT_EQ(CUDA_SUCCESS, cuStreamCreate(&stream_, CU_STREAM_NON_BLOCKING));
        ASSERT_EQ(MLBASED_STATUS_SUCCESS, mlbasedCreate(&handle_));

        const mlbasedStaticConfig config{sizeof(mlbasedStaticConfig), MLBASED_MUX_CDM, kCapacity};
        ASSERT_EQ(MLBASED_STATUS_SUCCESS, mlbasedConfigure(handle_, &config));
        CUstreamAttrValue initialPolicy{};
        ASSERT_EQ(CUDA_SUCCESS,
                  cuStreamGetAttribute(stream_, CU_STREAM_ATTRIBUTE_SYNCHRONIZATION_POLICY, &initialPolicy));
        ASSERT_EQ(MLBASED_STATUS_SUCCESS, mlbasedLoad(handle_, runtimeStream(stream_)))
            << mlbasedGetLastError(handle_);
        CUstreamAttrValue restoredPolicy{};
        ASSERT_EQ(CUDA_SUCCESS,
                  cuStreamGetAttribute(stream_, CU_STREAM_ATTRIBUTE_SYNCHRONIZATION_POLICY, &restoredPolicy));
        EXPECT_EQ(initialPolicy.syncPolicy, restoredPolicy.syncPolicy);
        ASSERT_EQ(MLBASED_STATUS_SUCCESS, mlbasedGetModelInfo(handle_, &info_));
        ASSERT_EQ(kCapacity, info_.batch_capacity);
        selectPlan(kFullBandPlan);
    }

    void uploadToDevice(void* destination, const void* source, const std::size_t bytes)
    {
        // Pageable synchronous H2D copies may return before DMA completes.
        // Order uploads with the nonblocking model stream and finish before
        // callers can reuse their vectors or stack-resident flag arrays.
        ASSERT_EQ(cudaSuccess,
                  cudaMemcpyAsync(destination, source, bytes, cudaMemcpyHostToDevice,
                                  runtimeStream(stream_)));
        ASSERT_EQ(CUDA_SUCCESS, cuStreamSynchronize(stream_));
    }

    void selectPlan(const uint32_t plan)
    {
        ASSERT_LT(plan, MLBASED_MODEL_PLAN_COUNT);
        ASSERT_EQ(MLBASED_STATUS_SUCCESS,
                  mlbasedGetBuffers(handle_, plan, &input_, &output_, &entryFlags_));

        inputRowElements_ = static_cast<std::size_t>(info_.plans[plan].frequency_extent)
            * MLBASED_MODEL_N_SYMS * MLBASED_MODEL_INPUT_CHANNELS;
        outputRowElements_ = static_cast<std::size_t>(info_.plans[plan].frequency_extent)
            * MLBASED_MODEL_N_SYMS * MLBASED_MODEL_SIGNAL_CHANNELS;
        inputHost_.assign(kCapacity * inputRowElements_, kHalfPointFive);
        uploadToDevice(input_, inputHost_.data(), inputBytes());
    }

    void TearDown() override
    {
        if (stream_) {
            static_cast<void>(cuStreamSynchronize(stream_));
        }
        mlbasedDestroy(handle_);
        if (stream_) {
            static_cast<void>(cuStreamDestroy(stream_));
        }
        if (contextRetained_) {
            static_cast<void>(cuCtxSetCurrent(nullptr));
            static_cast<void>(cuDevicePrimaryCtxRelease(device_));
        }
    }

    [[nodiscard]] std::size_t inputRowBytes() const
    {
        return inputRowElements_ * sizeof(inputHost_[0]);
    }
    [[nodiscard]] std::size_t outputRowBytes() const
    {
        return outputRowElements_ * sizeof(uint16_t);
    }
    [[nodiscard]] std::size_t inputBytes() const { return kCapacity * inputRowBytes(); }
    [[nodiscard]] std::size_t outputBytes() const { return kCapacity * outputRowBytes(); }

    void setFlags(const std::array<uint32_t, kCapacity>& flags)
    {
        uploadToDevice(entryFlags_, flags.data(), flags.size() * sizeof(flags[0]));
    }

    void fillOutputSentinel()
    {
        ASSERT_EQ(CUDA_SUCCESS,
                  cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(output_),
                                  kOutputSentinel,
                                  outputBytes(),
                                  stream_));
    }

    [[nodiscard]] std::vector<unsigned char> readOutput()
    {
        std::vector<unsigned char> bytes(outputBytes());
        EXPECT_EQ(CUDA_SUCCESS, cuStreamSynchronize(stream_));
        EXPECT_EQ(CUDA_SUCCESS,
                  cuMemcpyDtoH(bytes.data(),
                               reinterpret_cast<CUdeviceptr>(output_),
                               bytes.size()));
        return bytes;
    }

    /**
     * Compare alternating-input stream and graph replays for selected plans.
     * @param[in] iterations Replay pairs to execute per plan.
     * @param[in] plans Frequency-plan indices to exercise.
     */
    void checkRingReuse(unsigned iterations, const std::vector<uint32_t>& plans);

    mlbasedHandle handle_{};
    mlbasedModelInfo info_{};
    CUdevice device_{};
    CUstream stream_{};
    bool contextRetained_{};
    void* input_{};
    void* output_{};
    uint32_t* entryFlags_{};
    std::size_t inputRowElements_{};
    std::size_t outputRowElements_{};
    std::vector<uint16_t> inputHost_;
};

TEST_F(MlBasedModelInactiveTest, RepeatedPeerDestructionPreservesEveryPlan)
{
    const std::array<uint32_t, kCapacity> allActive{
        MLBASED_ENTRY_ACTIVE, MLBASED_ENTRY_ACTIVE, MLBASED_ENTRY_ACTIVE, MLBASED_ENTRY_ACTIVE};
    std::array<std::vector<unsigned char>, MLBASED_MODEL_PLAN_COUNT> baseline;
    for (uint32_t plan = 0; plan < MLBASED_MODEL_PLAN_COUNT; ++plan) {
        selectPlan(plan);
        setFlags(allActive);
        ASSERT_EQ(MLBASED_STATUS_SUCCESS,
                  mlbasedRun(handle_, runtimeStream(stream_), plan, kCapacity));
        baseline[plan] = readOutput();
    }

    for (unsigned iteration = 0; iteration < 3U; ++iteration) {
        mlbasedHandle peerHandle{};
        ASSERT_EQ(MLBASED_STATUS_SUCCESS, mlbasedCreate(&peerHandle));
        std::unique_ptr<mlbasedHandle_t, decltype(&mlbasedDestroy)> peer(peerHandle, mlbasedDestroy);
        const mlbasedStaticConfig config{sizeof(mlbasedStaticConfig), MLBASED_MUX_CDM, kCapacity};
        ASSERT_EQ(MLBASED_STATUS_SUCCESS, mlbasedConfigure(peer.get(), &config));
        ASSERT_EQ(MLBASED_STATUS_SUCCESS, mlbasedLoad(peer.get(), runtimeStream(stream_)))
            << mlbasedGetLastError(peer.get());
        peer.reset();

        // A peer owns its weights, not this handle's shared-across-plans parameters.
        for (uint32_t plan = 0; plan < MLBASED_MODEL_PLAN_COUNT; ++plan) {
            selectPlan(plan);
            setFlags(allActive);
            ASSERT_EQ(MLBASED_STATUS_SUCCESS,
                      mlbasedRun(handle_, runtimeStream(stream_), plan, kCapacity));
            EXPECT_EQ(baseline[plan], readOutput())
                << "iteration " << iteration << ", frequency plan " << plan;
        }
    }
}

TEST(MlBasedModelParamsMode, RejectsNonShippedClampRecipeAtLoad)
{
    // Renaming the shipped smooth enc0 guards must fail canonical-schema validation
    // at load, before the unsupported clamp recipe reaches parameter packing.
    ASSERT_EQ(CUDA_SUCCESS, cuInit(0));
    int deviceCount = 0;
    if (cuDeviceGetCount(&deviceCount) != CUDA_SUCCESS || deviceCount == 0) {
        GTEST_SKIP() << "ML-based ChEst model test requires a CUDA device";
    }
    CUdevice device{};
    ASSERT_EQ(CUDA_SUCCESS, cuDeviceGet(&device, 0));
    CUcontext context{};
    const CUresult retainStatus = cuDevicePrimaryCtxRetain(&context, device);
    const auto releaseContext = [device](CUcontext) {
        EXPECT_EQ(CUDA_SUCCESS, cuCtxSetCurrent(nullptr));
        EXPECT_EQ(CUDA_SUCCESS, cuDevicePrimaryCtxRelease(device));
    };
    std::unique_ptr<CUctx_st, decltype(releaseContext)> contextOwner(context, releaseContext);
    ASSERT_EQ(CUDA_SUCCESS, retainStatus);
    ASSERT_EQ(CUDA_SUCCESS, cuCtxSetCurrent(context));

    const std::string source = ML_CHEST_TEST_WEIGHTS_DIR;
    const ScopedParamsDirectory directory;
    ASSERT_NE(nullptr, directory.path());
    const std::string dir = directory.path();
    const auto copyFile = [](const std::string& from, const std::string& to) {
        std::ifstream in(from, std::ios::binary);
        std::ofstream out(to, std::ios::binary);
        out << in.rdbuf();
        return in.good() && out.good();
    };
    ASSERT_TRUE(copyFile(source + "/params.bin", dir + "/params.bin"));
    ASSERT_TRUE(copyFile(source + "/hc_numerics.json", dir + "/hc_numerics.json"));
    {
        std::ifstream in(source + "/params.idx");
        std::ofstream out(dir + "/params.idx");
        const std::string smooth = "enc_stages.0.swin.block.sm_";
        std::string line;
        int renamed = 0;
        while (std::getline(in, line)) {
            if (line.rfind(smooth, 0) == 0) {
                line.replace(0, smooth.size(), "enc_stages.0.swin.block.xx_");
                ++renamed;
            }
            out << line << '\n';
        }
        ASSERT_EQ(8, renamed);
    }

    const ScopedParamsEnvironment environment;
    ASSERT_EQ(0, ::setenv("ML_CHEST_PARAMS", dir.c_str(), 1));
    CUstream stream{};
    const CUresult streamStatus = cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING);
    std::unique_ptr<CUstream_st, decltype(&cuStreamDestroy)> streamOwner(stream, cuStreamDestroy);
    ASSERT_EQ(CUDA_SUCCESS, streamStatus);
    mlbasedHandle handle{};
    const mlbasedStatus_t createStatus = mlbasedCreate(&handle);
    std::unique_ptr<mlbasedHandle_t, decltype(&mlbasedDestroy)> handleOwner(handle, mlbasedDestroy);
    ASSERT_EQ(MLBASED_STATUS_SUCCESS, createStatus);
    const mlbasedStaticConfig config{sizeof(mlbasedStaticConfig), MLBASED_MUX_CDM, kCapacity};
    ASSERT_EQ(MLBASED_STATUS_SUCCESS, mlbasedConfigure(handle, &config));
    EXPECT_EQ(MLBASED_STATUS_MODEL_DATA_ERROR, mlbasedLoad(handle, runtimeStream(stream)));
    const std::string error = mlbasedGetLastError(handle);
    EXPECT_NE(std::string::npos,
              error.find("missing required tensor: enc_stages.0.swin.block.sm_")) << error;
}

class MlBasedModelInactivePlanTest : public MlBasedModelInactiveTest,
                                     public ::testing::WithParamInterface<uint32_t> {
protected:
    void SetUp() override
    {
        MlBasedModelInactiveTest::SetUp();
        if (HasFatalFailure() || IsSkipped()) return;
        selectPlan(GetParam());
    }
};

TEST_P(MlBasedModelInactivePlanTest, InactiveInputsDoNotAffectActiveEntriesDuringGraphReplay)
{
    const std::array<uint32_t, kCapacity> allActive{
        MLBASED_ENTRY_ACTIVE, MLBASED_ENTRY_ACTIVE, MLBASED_ENTRY_ACTIVE, MLBASED_ENTRY_ACTIVE};
    setFlags(allActive);
    ASSERT_EQ(MLBASED_STATUS_SUCCESS,
              mlbasedRun(handle_, runtimeStream(stream_), GetParam(), kCapacity))
        << mlbasedGetLastError(handle_);
    const std::vector<unsigned char> baseline = readOutput();

    std::fill(inputHost_.data() + 2U * inputRowElements_,
              inputHost_.data() + inputHost_.size(),
              kHalfQuietNan);
    uploadToDevice(input_, inputHost_.data(), inputBytes());

    const std::array<uint32_t, kCapacity> mixed{
        MLBASED_ENTRY_ACTIVE, MLBASED_ENTRY_ACTIVE, MLBASED_ENTRY_INACTIVE, MLBASED_ENTRY_INACTIVE};
    setFlags(mixed);
    fillOutputSentinel();
    ASSERT_EQ(MLBASED_STATUS_SUCCESS,
              mlbasedRun(handle_, runtimeStream(stream_), GetParam(), kCapacity))
        << mlbasedGetLastError(handle_);
    const std::vector<unsigned char> mixedOutput = readOutput();

    for (const std::size_t entry : {0U, 1U}) {
        EXPECT_EQ(0,
                  std::memcmp(mixedOutput.data() + entry * outputRowBytes(),
                              baseline.data() + entry * outputRowBytes(),
                              outputRowBytes()));
    }
    // Inactive output rows are unspecified by the one-symbol contract.

    CUgraph graph = nullptr;
    CUgraphExec graphExec = nullptr;
    ASSERT_EQ(CUDA_SUCCESS, cuStreamBeginCapture(stream_, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
    const mlbasedStatus_t captureStatus = mlbasedRun(handle_, runtimeStream(stream_), GetParam(), kCapacity);
    const CUresult endStatus = cuStreamEndCapture(stream_, &graph);
    std::unique_ptr<CUgraph_st, decltype(&cuGraphDestroy)> graphOwner(graph, cuGraphDestroy);
    ASSERT_EQ(MLBASED_STATUS_SUCCESS, captureStatus) << mlbasedGetLastError(handle_);
    ASSERT_EQ(CUDA_SUCCESS, endStatus);
    ASSERT_NE(nullptr, graph);
    const CUresult instantiateStatus = cuGraphInstantiate(&graphExec, graph, 0);
    std::unique_ptr<CUgraphExec_st, decltype(&cuGraphExecDestroy)> execOwner(graphExec, cuGraphExecDestroy);
    ASSERT_EQ(CUDA_SUCCESS, instantiateStatus);

    // Capture does not execute: replay the mixed batch while inactive inputs remain poisoned.
    fillOutputSentinel();
    ASSERT_EQ(CUDA_SUCCESS, cuGraphLaunch(graphExec, stream_));
    const auto graphMixedOutput = readOutput();
    for (const std::size_t entry : {0U, 1U}) {
        EXPECT_EQ(0,
                  std::memcmp(graphMixedOutput.data() + entry * outputRowBytes(),
                              baseline.data() + entry * outputRowBytes(),
                              outputRowBytes()));
    }
    // Inactive output rows remain unspecified during graph replay too.

    const std::array<uint32_t, kCapacity> allInactive{};
    setFlags(allInactive);
    fillOutputSentinel();
    ASSERT_EQ(CUDA_SUCCESS, cuGraphLaunch(graphExec, stream_));
    static_cast<void>(readOutput());
    // Re-activation must not inherit NaNs or completion state from an empty batch.
    std::fill(inputHost_.begin(), inputHost_.end(), kHalfPointFive);
    uploadToDevice(input_, inputHost_.data(), inputBytes());
    setFlags(allActive);
    ASSERT_EQ(CUDA_SUCCESS, cuGraphLaunch(graphExec, stream_));
    EXPECT_EQ(baseline, readOutput());
}

INSTANTIATE_TEST_SUITE_P(AllPlans, MlBasedModelInactivePlanTest,
                        ::testing::Range(0U, MLBASED_MODEL_PLAN_COUNT));

TEST_F(MlBasedModelInactiveTest, ExecutesEveryFrequencyPlanWithActiveEntries)
{
    const std::array<uint32_t, kCapacity> allActive{
        MLBASED_ENTRY_ACTIVE, MLBASED_ENTRY_ACTIVE, MLBASED_ENTRY_ACTIVE, MLBASED_ENTRY_ACTIVE};
    setFlags(allActive);

    for (uint32_t plan = 0; plan < MLBASED_MODEL_PLAN_COUNT; ++plan) {
        selectPlan(plan);
        setFlags(allActive);
        fillOutputSentinel();
        ASSERT_EQ(MLBASED_STATUS_SUCCESS,
                  mlbasedRun(handle_, runtimeStream(stream_), plan, kCapacity))
            << mlbasedGetLastError(handle_);
        ASSERT_EQ(CUDA_SUCCESS, cuStreamSynchronize(stream_)) << "frequency plan " << plan;
    }
}

TEST_F(MlBasedModelInactiveTest, OneEntryFullBandPreservesStaticG2AndDynamicG12Clusters)
{
    selectPlan(kFullBandPlan);
    ASSERT_EQ(info_.plans[kFullBandPlan].frequency_extent, 1664U);
    setFlags({MLBASED_ENTRY_ACTIVE, MLBASED_ENTRY_INACTIVE,
              MLBASED_ENTRY_INACTIVE, MLBASED_ENTRY_INACTIVE});
    CUgraph graph{};
    ASSERT_EQ(CUDA_SUCCESS, cuStreamBeginCapture(stream_, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
    const auto captureStatus = mlbasedRun(handle_, runtimeStream(stream_), kFullBandPlan, 1);
    const auto endStatus = cuStreamEndCapture(stream_, &graph);
    std::unique_ptr<CUgraph_st, decltype(&cuGraphDestroy)> graphOwner(graph, cuGraphDestroy);
    ASSERT_EQ(captureStatus, MLBASED_STATUS_SUCCESS) << mlbasedGetLastError(handle_);
    ASSERT_EQ(endStatus, CUDA_SUCCESS);
    ASSERT_NE(graph, nullptr);
    std::size_t count{};
    ASSERT_EQ(CUDA_SUCCESS, cuGraphGetNodes(graph, nullptr, &count));
    ASSERT_EQ(count, 4U); // Model-only G12 -> G2 -> K78 -> G4, without wrapper kernels.
    ASSERT_EQ(CUDA_SUCCESS, cuGraphGetRootNodes(graph, nullptr, &count));
    ASSERT_EQ(count, 1U);
    CUgraphNode g12{};
    ASSERT_EQ(CUDA_SUCCESS, cuGraphGetRootNodes(graph, &g12, &count));
    CUgraphNodeType type{};
    ASSERT_EQ(CUDA_SUCCESS, cuGraphNodeGetType(g12, &type));
    ASSERT_EQ(type, CU_GRAPH_NODE_TYPE_KERNEL);
    CUlaunchAttributeValue cluster{};
    ASSERT_EQ(CUDA_SUCCESS, cuGraphKernelNodeGetAttribute(g12, CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION, &cluster));
    EXPECT_EQ(cluster.clusterDim.x, 2U); // G12 has no __cluster_dims__; this launch attribute is required.
    EXPECT_EQ(cluster.clusterDim.y, 1U);
    EXPECT_EQ(cluster.clusterDim.z, 1U);

    CUgraphNode g2{};
    count = 1;
#if CUDA_VERSION >= 12030
    // Captured PDL edges have non-default metadata; omitting it is a lossy query.
    CUgraphEdgeData edge{};
    ASSERT_EQ(CUDA_SUCCESS, cuGraphNodeGetDependentNodes_v2(g12, &g2, &edge, &count));
    EXPECT_EQ(edge.type, CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC);
#else
    ASSERT_EQ(CUDA_SUCCESS, cuGraphNodeGetDependentNodes(g12, &g2, &count));
#endif
    ASSERT_EQ(count, 1U);
    ASSERT_NE(g2, nullptr);
    ASSERT_EQ(CUDA_SUCCESS, cuGraphNodeGetType(g2, &type));
    ASSERT_EQ(type, CU_GRAPH_NODE_TYPE_KERNEL);
    CUDA_KERNEL_NODE_PARAMS parameters{};
    ASSERT_EQ(CUDA_SUCCESS, cuGraphKernelNodeGetParams(g2, &parameters));
    EXPECT_EQ(parameters.gridDimX, 2U); // H=1664, B=1 selects one split-mode cluster.
    int width{}, height{}, depth{};
    ASSERT_EQ(CUDA_SUCCESS, cuFuncGetAttribute(&width, CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH, parameters.func));
    ASSERT_EQ(CUDA_SUCCESS, cuFuncGetAttribute(&height, CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_HEIGHT, parameters.func));
    ASSERT_EQ(CUDA_SUCCESS, cuFuncGetAttribute(&depth, CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_DEPTH, parameters.func));
    EXPECT_EQ(width, 2); // Verify the compiled __cluster_dims__, not a host geometry constant.
    EXPECT_EQ(height, 1);
    EXPECT_EQ(depth, 1);
    ASSERT_EQ(CUDA_SUCCESS, cuGraphKernelNodeGetAttribute(g2, CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION, &cluster));
    if (cluster.clusterDim.x * cluster.clusterDim.y * cluster.clusterDim.z > 1) {
        EXPECT_EQ(cluster.clusterDim.x, 2U);
        EXPECT_EQ(cluster.clusterDim.y, 1U);
        EXPECT_EQ(cluster.clusterDim.z, 1U);
    }
    CUgraphExec exec{};
    const auto instantiateStatus = cuGraphInstantiate(&exec, graph, 0);
    std::unique_ptr<CUgraphExec_st, decltype(&cuGraphExecDestroy)> execOwner(exec, cuGraphExecDestroy);
    ASSERT_EQ(instantiateStatus, CUDA_SUCCESS);
    ASSERT_EQ(CUDA_SUCCESS, cuGraphLaunch(exec, stream_));
    EXPECT_EQ(CUDA_SUCCESS, cuStreamSynchronize(stream_));
}

void MlBasedModelInactiveTest::checkRingReuse(const unsigned iterations,
                                           const std::vector<uint32_t>& plans)
{
    const std::array<uint32_t, kCapacity> allActive{
        MLBASED_ENTRY_ACTIVE, MLBASED_ENTRY_ACTIVE, MLBASED_ENTRY_ACTIVE, MLBASED_ENTRY_ACTIVE};

    for (const uint32_t plan : plans) {
        SCOPED_TRACE(plan);
        std::cout << "Model ring: plan " << plan << ", " << iterations << " replay iterations" << std::endl;
        selectPlan(plan);
        setFlags(allActive);
        std::array<std::vector<uint16_t>, 2> inputs;
        std::array<std::vector<unsigned char>, 2> expected;
        for (std::size_t pattern = 0; pattern < inputs.size(); ++pattern) {
            inputs[pattern].resize(inputHost_.size());
            for (std::size_t element = 0; element < inputs[pattern].size(); ++element) {
                const uint16_t magnitude = static_cast<uint16_t>(0x3400U + (element * 17U + pattern * 251U) % 1024U);
                const uint16_t sign = ((element + pattern) % 3U == 0U) ? 0x8000U : 0U;
                inputs[pattern][element] = static_cast<uint16_t>(magnitude | sign);
            }
            uploadToDevice(input_, inputs[pattern].data(), inputBytes());
            fillOutputSentinel();
            ASSERT_EQ(MLBASED_STATUS_SUCCESS,
                      mlbasedRun(handle_, runtimeStream(stream_), plan, kCapacity))
                << mlbasedGetLastError(handle_);
            expected[pattern] = readOutput();
        }
        ASSERT_NE(expected[0], expected[1]);

        CUgraph graph = nullptr;
        ASSERT_EQ(CUDA_SUCCESS, cuStreamBeginCapture(stream_, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
        const mlbasedStatus_t captureStatus = mlbasedRun(handle_, runtimeStream(stream_), plan, kCapacity);
        const CUresult endStatus = cuStreamEndCapture(stream_, &graph);
        std::unique_ptr<CUgraph_st, decltype(&cuGraphDestroy)> graphOwner(graph, cuGraphDestroy);
        ASSERT_EQ(MLBASED_STATUS_SUCCESS, captureStatus) << mlbasedGetLastError(handle_);
        ASSERT_EQ(CUDA_SUCCESS, endStatus);
        CUgraphExec graphExec = nullptr;
        ASSERT_EQ(CUDA_SUCCESS, cuGraphInstantiate(&graphExec, graph, 0));
        std::unique_ptr<CUgraphExec_st, decltype(&cuGraphExecDestroy)> execOwner(graphExec, cuGraphExecDestroy);

        // Vary input between launches, not just the output sentinel: stale ring data must change the result.
        for (unsigned iteration = 0; iteration < iterations; ++iteration) {
            SCOPED_TRACE(iteration);
            const std::size_t pattern = iteration % inputs.size();
            uploadToDevice(input_, inputs[pattern].data(), inputBytes());
            fillOutputSentinel();
            ASSERT_EQ(CUDA_SUCCESS, cuGraphLaunch(graphExec, stream_));
            EXPECT_EQ(expected[pattern], readOutput());

            fillOutputSentinel();
            ASSERT_EQ(MLBASED_STATUS_SUCCESS,
                      mlbasedRun(handle_, runtimeStream(stream_), plan, kCapacity))
                << mlbasedGetLastError(handle_);
            EXPECT_EQ(expected[pattern], readOutput());
        }
        std::cout << "Model ring: plan " << plan << " completed" << std::endl;
    }
}

TEST_F(MlBasedModelInactiveTest, CompactRingReuseMatchesStreamDuringGraphReplay)
{
    // P0 uses paired L16; P1 covers the intermediate width; P2 exercises unpaired L32 (KC=12).
    checkRingReuse(12U, {0U, 1U, 2U});
}

TEST_F(MlBasedModelInactiveTest, CompactRingSanitizerMatchesStreamDuringGraphReplay)
{
    // Both inputs and all compact plans still execute in stream and graph mode.
    checkRingReuse(3U, {0U, 1U, 2U});
}

TEST_F(MlBasedModelInactiveTest, SplitRingReuseMatchesStreamDuringGraphReplay)
{
    // P3 selects the two-CTA split kernel at this capacity. Its separate ring
    // implementation must also protect input and weight reads on every reuse.
    checkRingReuse(3U, {kFullBandPlan});
}

TEST_F(MlBasedModelInactiveTest, PublishesIndependentPlanWindows)
{
    std::array<void*, MLBASED_MODEL_PLAN_COUNT> inputs{};
    std::array<void*, MLBASED_MODEL_PLAN_COUNT> outputs{};
    std::array<uint32_t*, MLBASED_MODEL_PLAN_COUNT> flags{};
    for (uint32_t plan = 0; plan < MLBASED_MODEL_PLAN_COUNT; ++plan) {
        ASSERT_EQ(MLBASED_STATUS_SUCCESS,
                  mlbasedGetBuffers(handle_, plan, &inputs[plan], &outputs[plan], &flags[plan]));
        const std::size_t inputAllocationBytes = static_cast<std::size_t>(kCapacity)
            * info_.plans[plan].frequency_extent * MLBASED_MODEL_N_SYMS
            * MLBASED_MODEL_INPUT_CHANNELS * sizeof(uint16_t);
        const std::size_t outputAllocationBytes = static_cast<std::size_t>(kCapacity)
            * info_.plans[plan].frequency_extent * MLBASED_MODEL_N_SYMS
            * MLBASED_MODEL_SIGNAL_CHANNELS * sizeof(uint16_t);
        CUdeviceptr allocationBase{};
        std::size_t allocationBytes{};
        ASSERT_EQ(CUDA_SUCCESS, cuMemGetAddressRange(&allocationBase, &allocationBytes,
            reinterpret_cast<CUdeviceptr>(inputs[plan])));
        EXPECT_EQ(allocationBase, reinterpret_cast<CUdeviceptr>(inputs[plan]));
        EXPECT_GE(allocationBytes, inputAllocationBytes);
        ASSERT_EQ(CUDA_SUCCESS, cuMemGetAddressRange(&allocationBase, &allocationBytes,
            reinterpret_cast<CUdeviceptr>(outputs[plan])));
        EXPECT_EQ(allocationBase, reinterpret_cast<CUdeviceptr>(outputs[plan]));
        EXPECT_GE(allocationBytes, outputAllocationBytes);
        std::array<uint32_t, kCapacity> initialFlags{};
        ASSERT_EQ(CUDA_SUCCESS, cuMemcpyDtoH(initialFlags.data(),
            reinterpret_cast<CUdeviceptr>(flags[plan]), sizeof(initialFlags)));
        EXPECT_TRUE(std::all_of(initialFlags.begin(), initialFlags.end(),
            [](const uint32_t flag) { return flag == MLBASED_ENTRY_INACTIVE; }));
        for (uint32_t previous = 0; previous < plan; ++previous) {
            EXPECT_NE(inputs[previous], inputs[plan]);
            EXPECT_NE(outputs[previous], outputs[plan]);
            EXPECT_NE(flags[previous], flags[plan]);
        }
    }
}

TEST_F(MlBasedModelInactiveTest, ActiveFrequencyPlanSiblingsRunThroughDeviceGraphLaunch)
{
    const std::array<uint32_t, kCapacity> allActive{
        MLBASED_ENTRY_ACTIVE, MLBASED_ENTRY_ACTIVE, MLBASED_ENTRY_ACTIVE, MLBASED_ENTRY_ACTIVE};

    for (uint32_t plan = 0; plan < MLBASED_MODEL_PLAN_COUNT; ++plan) {
        selectPlan(plan);
        setFlags(allActive);
        ASSERT_EQ(MLBASED_STATUS_SUCCESS,
                  mlbasedRun(handle_, runtimeStream(stream_), plan, kCapacity))
            << mlbasedGetLastError(handle_);
    }
    ASSERT_EQ(CUDA_SUCCESS, cuStreamSynchronize(stream_));

    std::array<CUgraph, MLBASED_MODEL_PLAN_COUNT> planGraphs{};
    for (uint32_t plan = 0; plan < MLBASED_MODEL_PLAN_COUNT; ++plan) {
        selectPlan(plan);
        setFlags(allActive);
        ASSERT_EQ(CUDA_SUCCESS, cuStreamBeginCapture(stream_, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
        ASSERT_EQ(MLBASED_STATUS_SUCCESS,
                  mlbasedRun(handle_, runtimeStream(stream_), plan, kCapacity))
            << mlbasedGetLastError(handle_);
        ASSERT_EQ(CUDA_SUCCESS, cuStreamEndCapture(stream_, &planGraphs[plan]));
        ASSERT_NE(nullptr, planGraphs[plan]);
    }

    CUgraph parentGraph = nullptr;
    std::array<CUgraphNode, MLBASED_MODEL_PLAN_COUNT> childNodes{};
    CUgraphExec parentExec = nullptr;
    CUgraph launcherGraph = nullptr;
    CUgraphNode launcherNode = nullptr;
    CUgraphExec launcherExec = nullptr;
    ASSERT_EQ(CUDA_SUCCESS, cuGraphCreate(&parentGraph, 0));
    for (uint32_t plan = 0; plan < MLBASED_MODEL_PLAN_COUNT; ++plan) {
        ASSERT_EQ(CUDA_SUCCESS,
                  cuGraphAddChildGraphNode(
                      &childNodes[plan], parentGraph, nullptr, 0, planGraphs[plan]));
    }
    ASSERT_EQ(CUDA_SUCCESS,
              cuGraphInstantiate(
                  &parentExec, parentGraph, CUDA_GRAPH_INSTANTIATE_FLAG_DEVICE_LAUNCH));

    for (uint32_t plan = 0; plan < MLBASED_MODEL_PLAN_COUNT; ++plan) {
        EXPECT_EQ(CUDA_SUCCESS,
                  cuGraphExecChildGraphNodeSetParams(
                      parentExec, childNodes[plan], planGraphs[plan]));
    }

    for (uint32_t plan = 0; plan < MLBASED_MODEL_PLAN_COUNT; ++plan) {
        selectPlan(plan);
        setFlags(allActive);
        fillOutputSentinel();
    }
    ASSERT_EQ(CUDA_SUCCESS, cuStreamSynchronize(stream_));

    CUfunction dglFunction{};
    ASSERT_EQ(cudaSuccess, mlbasedGetDglTestKernel(&dglFunction));
    void* dglArguments[] = {&parentExec};
    CUDA_KERNEL_NODE_PARAMS dglParams{};
    dglParams.func = dglFunction;
    dglParams.gridDimX = 1;
    dglParams.gridDimY = 1;
    dglParams.gridDimZ = 1;
    dglParams.blockDimX = 32;
    dglParams.blockDimY = 1;
    dglParams.blockDimZ = 1;
    dglParams.kernelParams = dglArguments;

    ASSERT_EQ(CUDA_SUCCESS, cuGraphCreate(&launcherGraph, 0));
    ASSERT_EQ(CUDA_SUCCESS,
              cuGraphAddKernelNode(&launcherNode, launcherGraph, nullptr, 0, &dglParams));
    ASSERT_EQ(CUDA_SUCCESS, cuGraphInstantiate(&launcherExec, launcherGraph, 0));
    ASSERT_EQ(CUDA_SUCCESS, cuGraphUpload(parentExec, stream_));
    ASSERT_EQ(CUDA_SUCCESS, cuGraphUpload(launcherExec, stream_));
    ASSERT_EQ(CUDA_SUCCESS, cuGraphLaunch(launcherExec, stream_));
    ASSERT_EQ(CUDA_SUCCESS, cuCtxSynchronize());

    std::array<std::vector<unsigned char>, MLBASED_MODEL_PLAN_COUNT> baseline;
    for (uint32_t plan = 0; plan < MLBASED_MODEL_PLAN_COUNT; ++plan) {
        selectPlan(plan);
        const std::vector<unsigned char> output = readOutput();
        baseline[plan] = output;
        EXPECT_TRUE(std::any_of(output.begin(), output.end(), [](const unsigned char value) {
            return value != kOutputSentinel;
        })) << "device-launched frequency plan " << plan << " produced no output";
    }

    const std::array<uint32_t, kCapacity> allInactive{};
    const std::array<uint32_t, kCapacity> mixed{
        MLBASED_ENTRY_ACTIVE, MLBASED_ENTRY_ACTIVE, MLBASED_ENTRY_INACTIVE, MLBASED_ENTRY_INACTIVE};
    for (unsigned slot = 0; slot < 3; ++slot) {
        for (uint32_t plan = 0; plan < MLBASED_MODEL_PLAN_COUNT; ++plan) {
            selectPlan(plan);
            auto flags = allInactive;
            if (slot == 2) flags = allActive;
            else if (slot == 1 && plan % 2 == 0) flags = mixed;
            setFlags(flags);
            fillOutputSentinel();
        }
        // Replay the same uploaded DGL parent: only device entry flags changed.
        ASSERT_EQ(CUDA_SUCCESS, cuGraphLaunch(launcherExec, stream_));
        ASSERT_EQ(CUDA_SUCCESS, cuCtxSynchronize());
        for (uint32_t plan = 0; plan < MLBASED_MODEL_PLAN_COUNT; ++plan) {
            selectPlan(plan);
            const auto output = readOutput();
            for (uint32_t sample = 0; sample < kCapacity; ++sample) {
                const bool active = slot == 2 || (slot == 1 && plan % 2 == 0 && sample < 2);
                const auto* first = output.data() + sample * outputRowBytes();
                if (active) {
                    EXPECT_EQ(std::memcmp(first, baseline[plan].data() + sample * outputRowBytes(),
                                          outputRowBytes()), 0)
                        << "slot=" << slot << " plan=" << plan << " sample=" << sample;
                }
            }
        }
    }

    EXPECT_EQ(CUDA_SUCCESS, cuGraphExecDestroy(launcherExec));
    EXPECT_EQ(CUDA_SUCCESS, cuGraphDestroy(launcherGraph));
    EXPECT_EQ(CUDA_SUCCESS, cuGraphExecDestroy(parentExec));
    EXPECT_EQ(CUDA_SUCCESS, cuGraphDestroy(parentGraph));
    for (const CUgraph planGraph : planGraphs) {
        EXPECT_EQ(CUDA_SUCCESS, cuGraphDestroy(planGraph));
    }
}

// Batches above the G4 short-list bound short_max_b(k) = 65535 / (2k) (k = F / 64) switch every plan's chain to the wide G4 work
// list, planned by G2's planner warp. Each active row of such a batch must equal the same sample's row from a short batch
// (the chain is batch-invariant bit for bit); a missing wide planner left the rows unwritten while the run still succeeded.
// B = short_max_b(k) + 1 (a partial last G2 CTA) and a larger batch, all four plans, one handle sized for the largest batch.
TEST(MlBasedModelWideBatch, WideBatchesMatchShortBatchRowsAtEveryPlan)
{
    ASSERT_EQ(CUDA_SUCCESS, cuInit(0));
    int deviceCount = 0;
    if (cuDeviceGetCount(&deviceCount) != CUDA_SUCCESS || deviceCount == 0) {
        GTEST_SKIP() << "ML-based ChEst model test requires a CUDA device";
    }
    constexpr uint32_t kPatterns = 61;   // (prime: patterns do not repeat in step with 2 / 4 samples per CTA)
    const auto shortMax = [](const uint32_t extent) { return 65535U / (2U * (extent / 64U)); };
    const auto wideBatches = [&](const uint32_t extent, const uint32_t capacity) {
        return std::array<uint32_t, 2>{shortMax(extent) + 1U, std::min(capacity, 2U * shortMax(extent) + 3U)};
    };
    constexpr uint32_t kWideCapacity = 12000;   // > short_max_b(3) = 10922 (F 192)

    CUdevice device{};
    ASSERT_EQ(CUDA_SUCCESS, cuDeviceGet(&device, 0));
    CUcontext context{};
    ASSERT_EQ(CUDA_SUCCESS, cuDevicePrimaryCtxRetain(&context, device));
    const std::unique_ptr<CUdevice, void (*)(CUdevice*)> contextRelease{
        &device, [](CUdevice* retained) { static_cast<void>(cuDevicePrimaryCtxRelease(*retained)); }};
    ASSERT_EQ(CUDA_SUCCESS, cuCtxSetCurrent(context));
    CUstream stream{};
    ASSERT_EQ(CUDA_SUCCESS, cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
    const std::unique_ptr<CUstream_st, void (*)(CUstream)> streamRelease{
        stream, [](CUstream owned) { static_cast<void>(cuStreamSynchronize(owned)); static_cast<void>(cuStreamDestroy(owned)); }};
    mlbasedHandle rawHandle{};
    ASSERT_EQ(MLBASED_STATUS_SUCCESS, mlbasedCreate(&rawHandle));
    const std::unique_ptr<std::remove_pointer_t<mlbasedHandle>, void (*)(mlbasedHandle)> handle{rawHandle, mlbasedDestroy};
    const mlbasedStaticConfig config{sizeof(mlbasedStaticConfig), MLBASED_MUX_CDM, kWideCapacity};
    ASSERT_EQ(MLBASED_STATUS_SUCCESS, mlbasedConfigure(handle.get(), &config));
    ASSERT_EQ(MLBASED_STATUS_SUCCESS, mlbasedLoad(handle.get(), runtimeStream(stream))) << mlbasedGetLastError(handle.get());
    mlbasedModelInfo info{};
    ASSERT_EQ(MLBASED_STATUS_SUCCESS, mlbasedGetModelInfo(handle.get(), &info));

    const auto upload = [&](void* destination, const void* source, const std::size_t bytes) {
        ASSERT_EQ(CUDA_SUCCESS, cuMemcpyHtoDAsync(reinterpret_cast<CUdeviceptr>(destination), source, bytes, stream));
        ASSERT_EQ(CUDA_SUCCESS, cuStreamSynchronize(stream));
    };
    for (uint32_t plan = 0; plan < MLBASED_MODEL_PLAN_COUNT; ++plan) {
        const uint32_t extent = info.plans[plan].frequency_extent;
        void* input{};
        void* output{};
        uint32_t* flags{};
        ASSERT_EQ(MLBASED_STATUS_SUCCESS, mlbasedGetBuffers(handle.get(), plan, &input, &output, &flags));
        const std::size_t inRow = std::size_t{extent} * MLBASED_MODEL_N_SYMS * MLBASED_MODEL_INPUT_CHANNELS;
        const std::size_t outRowBytes = std::size_t{extent} * MLBASED_MODEL_N_SYMS * MLBASED_MODEL_SIGNAL_CHANNELS
            * sizeof(uint16_t);
        const auto batches = wideBatches(extent, kWideCapacity);
        const uint32_t largest = std::max(batches[0], batches[1]);
        ASSERT_GT(batches[0], kPatterns);
        ASSERT_LE(largest, kWideCapacity) << "plan " << plan;
        // fp16 inputs of magnitude 2^-3 .. 1 (both signs), one pattern per entry index modulo kPatterns
        std::vector<uint16_t> inputHost(std::size_t{largest} * inRow);
        for (uint32_t entry = 0; entry < largest; ++entry) {
            for (std::size_t element = 0; element < inRow; ++element) {
                uint32_t h = (entry % kPatterns) * 0x9e3779b9U ^ static_cast<uint32_t>(element) * 0x85ebca6bU;
                h ^= h >> 15; h *= 0x2c1b3c6dU; h ^= h >> 12;
                inputHost[std::size_t{entry} * inRow + element] =
                    static_cast<uint16_t>((h & 0x8000U) | ((12U + (h >> 20) % 3U) << 10) | (h & 0x3ffU));
            }
        }
        ASSERT_NO_FATAL_FAILURE(upload(input, inputHost.data(), inputHost.size() * sizeof(uint16_t)));
        const std::vector<uint32_t> active(largest, MLBASED_ENTRY_ACTIVE);
        ASSERT_NO_FATAL_FAILURE(upload(flags, active.data(), active.size() * sizeof(uint32_t)));
        const auto runAndRead = [&](const uint32_t batch, std::vector<unsigned char>& rows) {
            ASSERT_EQ(CUDA_SUCCESS, cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(output), kOutputSentinel,
                                                    std::size_t{batch} * outRowBytes, stream));
            ASSERT_EQ(MLBASED_STATUS_SUCCESS, mlbasedRun(handle.get(), runtimeStream(stream), plan, batch))
                << mlbasedGetLastError(handle.get());
            ASSERT_EQ(CUDA_SUCCESS, cuStreamSynchronize(stream));
            rows.resize(std::size_t{batch} * outRowBytes);
            ASSERT_EQ(CUDA_SUCCESS, cuMemcpyDtoH(rows.data(), reinterpret_cast<CUdeviceptr>(output), rows.size()));
        };
        std::vector<unsigned char> reference;
        ASSERT_NO_FATAL_FAILURE(runAndRead(kPatterns, reference));
        for (uint32_t entry = 0; entry < kPatterns; ++entry) {
            const auto* row = reference.data() + std::size_t{entry} * outRowBytes;
            ASSERT_FALSE(std::all_of(row, row + outRowBytes, [](const unsigned char b) { return b == kOutputSentinel; }))
                << "short reference row unwritten: plan " << plan << " entry " << entry;
        }
        for (const uint32_t batch : batches) {
            ASSERT_GT(batch, shortMax(extent));
            std::vector<unsigned char> rows;
            ASSERT_NO_FATAL_FAILURE(runAndRead(batch, rows));
            uint32_t mismatches = 0;
            uint32_t first = batch;
            for (uint32_t entry = 0; entry < batch; ++entry) {
                if (std::memcmp(rows.data() + std::size_t{entry} * outRowBytes,
                                reference.data() + std::size_t{entry % kPatterns} * outRowBytes, outRowBytes) != 0) {
                    ++mismatches;
                    first = std::min(first, entry);
                }
            }
            EXPECT_EQ(mismatches, 0U) << "plan " << plan << " (F " << extent << ") B " << batch << " (short_max_b "
                                      << shortMax(extent) << "): first differing entry " << first;
        }
    }
}

} // namespace

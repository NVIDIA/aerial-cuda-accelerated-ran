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

#include "ml_bfw_runtime.h"

#include <cstring>
#include <memory>
#include <new>

#include "gtest/gtest.h"

namespace {

struct FakeState {
    ml_bfw::ModelStatus configureStatus{ml_bfw::ModelStatus::kSuccess};
    ml_bfw::ModelStatus initializeStatus{ml_bfw::ModelStatus::kSuccess};
    ml_bfw::ModelStatus topologiesStatus{ml_bfw::ModelStatus::kSuccess};
    ml_bfw::ModelStatus buffersStatus{ml_bfw::ModelStatus::kSuccess};
    ml_bfw::ModelStatus bindStatus{ml_bfw::ModelStatus::kSuccess};
    ml_bfw::ModelStatus enqueueStatus{ml_bfw::ModelStatus::kSuccess};
    uint32_t abiVersion{ML_BFW_MODEL_CONTRACT_VERSION};
    uint32_t implementation{ML_BFW_IMPLEMENTATION_ID};
    uint32_t ioDataType{ML_BFW_MODEL_IO_DATA_TYPE};
    uint32_t maxStreams{ML_BFW_MODEL_MAX_STREAMS};
    uint32_t nGnbAnt{ML_BFW_MODEL_GNB_ANT};
    uint32_t layersPerUe{ML_BFW_MODEL_MAX_RANK};
    uint32_t maxUes{ML_BFW_MODEL_MAX_UES};
    uint32_t requestedCapacity{8};
    uint32_t reportedCapacity{8};
    uint32_t reportedStages{4};
    uint32_t configuredCapacity{};
    // The contract-v4 operating point, recorded on the way in and echoed on the
    // way out, so a test can tell whether the C wrapper forwarded it at all.
    uint32_t configuredUes{};
    uint32_t configuredRank{};
    int      bindCount{};
    int      enqueueCount{};
    bool     returnNullBuffers{};
};

FakeState state;

class FakeModel final : public ml_bfw::IModel {
public:
    ml_bfw::ModelStatus configure(const mlBfwStaticConfig& config) noexcept override
    {
        state.configuredCapacity = config.max_samples_capacity;
        state.configuredUes = config.n_ues;
        state.configuredRank = config.rank;
        return state.configureStatus;
    }

    ml_bfw::ModelStatus initialize() noexcept override { return state.initializeStatus; }

    ml_bfw::ModelStatus getModelInfo(mlBfwModelInfo& info) const noexcept override
    {
        info = mlBfwModelInfo{state.abiVersion,
                                 state.implementation,
                                 state.maxStreams,
                                 state.nGnbAnt,
                                 state.layersPerUe,
                                 state.reportedCapacity,
                                 state.reportedStages,
                                 state.ioDataType,
                                 state.maxUes,
                                 state.configuredUes * state.configuredRank,
                                 state.configuredUes,
                                 state.configuredRank};
        return ml_bfw::ModelStatus::kSuccess;
    }

    ml_bfw::ModelStatus getTopologies(mlBfwTopology* out,
                                      uint32_t capacity,
                                      uint32_t& count) const noexcept override
    {
        if(state.topologiesStatus != ml_bfw::ModelStatus::kSuccess)
            return state.topologiesStatus;
        count = 1;
        if(out == nullptr) return ml_bfw::ModelStatus::kSuccess;
        if(capacity < count) return ml_bfw::ModelStatus::kInvalidArgument;

        const uint32_t nUes = state.configuredUes == 0
                                  ? ML_BFW_MODEL_DEFAULT_UES
                                  : state.configuredUes;
        const uint32_t rank = state.configuredRank == 0
                                  ? ML_BFW_MODEL_DEFAULT_RANK
                                  : state.configuredRank;
        const uint32_t streams = nUes * rank;
        const uint32_t width = rank <= 2 ? rank : 4;
        out[0] = mlBfwTopology{static_cast<uint16_t>(nUes),
                               static_cast<uint16_t>(rank),
                               static_cast<uint16_t>(streams),
                               static_cast<uint16_t>(nUes * width <= 16 ? 16 : 32)};
        return ml_bfw::ModelStatus::kSuccess;
    }

    ml_bfw::ModelStatus getBuffers(cuComplex** channel,
                                      float**     snr,
                                      cuComplex** weights,
                                      uint32_t**  entryFlags) noexcept override
    {
        if(state.buffersStatus != ml_bfw::ModelStatus::kSuccess)
            return state.buffersStatus;
        if(state.returnNullBuffers)
        {
            *channel = nullptr;
            *snr = nullptr;
            *weights = nullptr;
            *entryFlags = nullptr;
            return ml_bfw::ModelStatus::kSuccess;
        }
        *channel = reinterpret_cast<cuComplex*>(0x1000);
        *snr = reinterpret_cast<float*>(0x2000);
        *weights = reinterpret_cast<cuComplex*>(0x3000);
        *entryFlags = reinterpret_cast<uint32_t*>(0x4000);
        return ml_bfw::ModelStatus::kSuccess;
    }

    ml_bfw::ModelStatus bind(const mlBfwBinding&, uint32_t& activeEntries) noexcept override
    {
        ++state.bindCount;
        activeEntries = 3;
        return state.bindStatus;
    }

    ml_bfw::ModelStatus enqueue(CUstream, uint32_t) noexcept override
    {
        ++state.enqueueCount;
        return state.enqueueStatus;
    }

    const char* getLastError() const noexcept override { return "fake mlbf model error"; }
};

mlBfwHandle createConfiguredHandle()
{
    mlBfwHandle handle = nullptr;
    EXPECT_EQ(ML_BFW_STATUS_SUCCESS, mlBfwCreate(&handle));
    mlBfwStaticConfig config{};
    config.struct_size = sizeof(mlBfwStaticConfig);
    config.max_samples_capacity = state.requestedCapacity;
    EXPECT_EQ(ML_BFW_STATUS_SUCCESS, mlBfwConfigure(handle, &config));
    return handle;
}

class MlBfwRuntimeContractTest : public ::testing::Test {
protected:
    void SetUp() override { state = FakeState{}; }
};

} // namespace

namespace ml_bfw {

IModel* createModel() noexcept { return new (std::nothrow) FakeModel{}; }

void destroyModel(IModel* model) noexcept { delete model; }

} // namespace ml_bfw

TEST_F(MlBfwRuntimeContractTest, RunsValidModelAndRejectsDefaultStreams)
{
    mlBfwHandle handle = createConfiguredHandle();
    ASSERT_NE(nullptr, handle);
    ASSERT_EQ(ML_BFW_STATUS_SUCCESS, mlBfwLoad(handle));
    EXPECT_EQ(state.requestedCapacity, state.configuredCapacity);

    mlBfwModelInfo info{};
    EXPECT_EQ(ML_BFW_STATUS_SUCCESS, mlBfwGetModelInfo(handle, &info));
    EXPECT_EQ(ML_BFW_MODEL_MAX_STREAMS, info.max_streams);
    EXPECT_EQ(ML_BFW_MODEL_MAX_UES, info.max_ues);
    EXPECT_EQ(ML_BFW_MODEL_MAX_RANK, info.layers_per_ue);
    // createConfiguredHandle() leaves both point fields at 0, which is contract
    // v4's "the build's default" -- so the wrapper must pass the zeros through
    // untouched rather than substituting the capacity for them. Getting that
    // wrong would pin every deployment to the widest point its library can hold.
    EXPECT_EQ(0u, state.configuredUes);
    EXPECT_EQ(0u, state.configuredRank);

    void* channel = nullptr;
    void* snr = nullptr;
    void* weights = nullptr;
    uint32_t* flags = nullptr;
    EXPECT_EQ(ML_BFW_STATUS_SUCCESS,
              mlBfwGetBuffers(handle, &channel, &snr, &weights, &flags));
    EXPECT_NE(nullptr, channel);
    EXPECT_NE(nullptr, snr);
    EXPECT_NE(nullptr, weights);
    EXPECT_NE(nullptr, flags);

    // CUDA-DET-1.3: intentional negative coverage for every default-stream spelling.
    EXPECT_EQ(ML_BFW_STATUS_INVALID_ARGUMENT, mlBfwRun(handle, nullptr, 1));
    EXPECT_EQ(ML_BFW_STATUS_INVALID_ARGUMENT, mlBfwRun(handle, CU_STREAM_LEGACY, 1));
    EXPECT_EQ(ML_BFW_STATUS_INVALID_ARGUMENT, mlBfwRun(handle, CU_STREAM_PER_THREAD, 1));
    EXPECT_EQ(0, state.enqueueCount);
    EXPECT_EQ(ML_BFW_STATUS_SUCCESS,
              mlBfwRun(handle, reinterpret_cast<CUstream>(0x4), state.requestedCapacity));
    EXPECT_EQ(1, state.enqueueCount);
    mlBfwDestroy(handle);
}

TEST_F(MlBfwRuntimeContractTest, PublishesDynamicSnrAndPaddingContract)
{
    EXPECT_FLOAT_EQ(-10.0F, ML_BFW_SNR_MIN_DB);
    EXPECT_FLOAT_EQ(15.0F, ML_BFW_PADDING_SNR_DB);
    EXPECT_FLOAT_EQ(40.0F, ML_BFW_SNR_MAX_DB);
    // Config-invariant, so the assertions survive a rebuild at a different
    // (streams, UEs, rank) point instead of pinning the 8UEx2L default.
    EXPECT_TRUE(ML_BFW_MODEL_MAX_STREAMS == 16U || ML_BFW_MODEL_MAX_STREAMS == 32U);
    EXPECT_GE(ML_BFW_MODEL_MAX_RANK, 1U);
    EXPECT_LE(ML_BFW_MODEL_MAX_RANK, 4U);
    EXPECT_LE(ML_BFW_MODEL_MAX_UES, 16U);
    // UE count and maximum rank are independent extents in the mixed contract.
    EXPECT_LE(ML_BFW_MODEL_MAX_STREAMS,
              ML_BFW_MODEL_MAX_UES * ML_BFW_MODEL_MAX_RANK);
}

TEST_F(MlBfwRuntimeContractTest, QueriesTopologiesAfterLoad)
{
    mlBfwHandle handle = createConfiguredHandle();
    ASSERT_NE(nullptr, handle);
    ASSERT_EQ(ML_BFW_STATUS_SUCCESS, mlBfwLoad(handle));
    uint32_t count = 0;
    ASSERT_EQ(ML_BFW_STATUS_SUCCESS, mlBfwGetTopologies(handle, nullptr, 0, &count));
    ASSERT_EQ(1u, count);
    mlBfwTopology topology{};
    EXPECT_EQ(ML_BFW_STATUS_INVALID_ARGUMENT,
              mlBfwGetTopologies(handle, &topology, 0, &count));
    EXPECT_EQ(ML_BFW_STATUS_SUCCESS, mlBfwGetTopologies(handle, &topology, 1, &count));
    EXPECT_EQ(ML_BFW_MODEL_DEFAULT_UES, topology.n_ues);
    EXPECT_EQ(ML_BFW_MODEL_DEFAULT_RANK, topology.rank);
    EXPECT_EQ(ML_BFW_MODEL_DEFAULT_UES * ML_BFW_MODEL_DEFAULT_RANK, topology.streams);
    const uint32_t width = ML_BFW_MODEL_DEFAULT_RANK <= 2U
        ? ML_BFW_MODEL_DEFAULT_RANK : 4U;
    EXPECT_EQ(ML_BFW_MODEL_DEFAULT_UES * width <= 16U ? 16U : 32U, topology.bucket);
    mlBfwDestroy(handle);
}

TEST_F(MlBfwRuntimeContractTest, QueriesPaddedRankThreeTopologyBeforeLoad)
{
    mlBfwHandle rawHandle = nullptr;
    ASSERT_EQ(ML_BFW_STATUS_SUCCESS, mlBfwCreate(&rawHandle));
    const std::unique_ptr<mlBfwHandle_t, decltype(&mlBfwDestroy)> handle{
        rawHandle, &mlBfwDestroy};
    ASSERT_NE(nullptr, handle.get());

    // The fake model supplies this topology independently of production rank
    // limits. Query before load to exercise the C ABI without a CUDA context.
    mlBfwStaticConfig config{};
    config.struct_size = sizeof(config);
    config.max_samples_capacity = state.requestedCapacity;
    config.n_ues = 5;
    config.rank = 3;
    ASSERT_EQ(ML_BFW_STATUS_SUCCESS, mlBfwConfigure(handle.get(), &config));

    mlBfwTopology topology{};
    uint32_t count = 0;
    ASSERT_EQ(ML_BFW_STATUS_SUCCESS,
              mlBfwGetTopologies(handle.get(), &topology, 1, &count));
    EXPECT_EQ(1U, count);
    EXPECT_EQ(5U, topology.n_ues);
    EXPECT_EQ(3U, topology.rank);
    // Five rank-3 UEs have 15 live streams but need 5 * 4 padded slots.
    EXPECT_EQ(15U, topology.streams);
    EXPECT_EQ(32U, topology.bucket);
}

TEST_F(MlBfwRuntimeContractTest, RejectsRepeatedLoadWithoutReplacingModelBuffers)
{
    mlBfwHandle handle = createConfiguredHandle();
    ASSERT_NE(nullptr, handle);
    ASSERT_EQ(ML_BFW_STATUS_SUCCESS, mlBfwLoad(handle));

    void* channel = nullptr;
    void* snr = nullptr;
    void* weights = nullptr;
    uint32_t* flags = nullptr;
    ASSERT_EQ(ML_BFW_STATUS_SUCCESS,
              mlBfwGetBuffers(handle, &channel, &snr, &weights, &flags));

    EXPECT_EQ(ML_BFW_STATUS_INVALID_ARGUMENT, mlBfwLoad(handle));
    EXPECT_NE(nullptr, std::strstr(mlBfwGetLastError(handle), "only be called once"));

    // The window pointers are baked into a captured graph, so a rejected reload
    // must not move them.
    void* currentChannel = nullptr;
    void* currentSnr = nullptr;
    void* currentWeights = nullptr;
    uint32_t* currentFlags = nullptr;
    EXPECT_EQ(ML_BFW_STATUS_SUCCESS,
              mlBfwGetBuffers(handle, &currentChannel, &currentSnr, &currentWeights,
                                 &currentFlags));
    EXPECT_EQ(channel, currentChannel);
    EXPECT_EQ(snr, currentSnr);
    EXPECT_EQ(weights, currentWeights);
    EXPECT_EQ(flags, currentFlags);
    mlBfwDestroy(handle);
}

TEST_F(MlBfwRuntimeContractTest, RejectsLoadRetryAfterFailedAttempt)
{
    state.configureStatus = ml_bfw::ModelStatus::kUnsupported;
    mlBfwHandle handle = createConfiguredHandle();
    ASSERT_NE(nullptr, handle);

    ASSERT_EQ(ML_BFW_STATUS_UNSUPPORTED, mlBfwLoad(handle));
    EXPECT_EQ(ML_BFW_STATUS_INVALID_ARGUMENT, mlBfwLoad(handle));
    EXPECT_NE(nullptr, std::strstr(mlBfwGetLastError(handle), "only be called once"));
    mlBfwDestroy(handle);
}

TEST_F(MlBfwRuntimeContractTest, RejectsUnsupportedIoTypeBeforePublishingModel)
{
    state.ioDataType = 0;
    mlBfwHandle handle = createConfiguredHandle();
    ASSERT_NE(nullptr, handle);
    EXPECT_EQ(ML_BFW_STATUS_UNSUPPORTED, mlBfwLoad(handle));
    EXPECT_NE(nullptr, std::strstr(mlBfwGetLastError(handle), "CUPHY_C_32F"));
    mlBfwDestroy(handle);
}

TEST_F(MlBfwRuntimeContractTest, RejectsWrongImplementationMetadata)
{
    state.implementation = ML_BFW_IMPLEMENTATION_ID + 1;
    mlBfwHandle handle = createConfiguredHandle();
    ASSERT_NE(nullptr, handle);
    EXPECT_EQ(ML_BFW_STATUS_RUNTIME_ERROR, mlBfwLoad(handle));
    EXPECT_NE(nullptr, std::strstr(mlBfwGetLastError(handle), "self-description"));
    mlBfwDestroy(handle);
}

TEST_F(MlBfwRuntimeContractTest, AcceptsDeploymentBatchCapacitiesWithoutModelRebuild)
{
    for(const uint32_t capacity : {136U, 408U, 816U})
    {
        state = FakeState{};
        state.requestedCapacity = capacity;
        state.reportedCapacity = capacity;
        mlBfwHandle handle = createConfiguredHandle();
        ASSERT_NE(nullptr, handle);
        EXPECT_EQ(ML_BFW_STATUS_SUCCESS, mlBfwLoad(handle));
        mlBfwModelInfo info{};
        EXPECT_EQ(ML_BFW_STATUS_SUCCESS, mlBfwGetModelInfo(handle, &info));
        EXPECT_EQ(capacity, info.batch_capacity);
        mlBfwDestroy(handle);
    }
}

TEST_F(MlBfwRuntimeContractTest, RejectsInconsistentBucketShape)
{
    // K must be a whole number of rank-D UEs.
    state.maxStreams = 31;
    mlBfwHandle handle = createConfiguredHandle();
    ASSERT_NE(nullptr, handle);
    EXPECT_EQ(ML_BFW_STATUS_RUNTIME_ERROR, mlBfwLoad(handle));
    EXPECT_NE(nullptr, std::strstr(mlBfwGetLastError(handle), "self-description"));
    mlBfwDestroy(handle);

    // A bucket cannot serve more streams than the array has antenna ports.
    state = FakeState{};
    state.maxStreams = state.nGnbAnt + 2;
    handle = createConfiguredHandle();
    ASSERT_NE(nullptr, handle);
    EXPECT_EQ(ML_BFW_STATUS_RUNTIME_ERROR, mlBfwLoad(handle));
    EXPECT_NE(nullptr, std::strstr(mlBfwGetLastError(handle), "self-description"));
    mlBfwDestroy(handle);

    // An unfolded model always runs at least one WMMSE stage.
    state = FakeState{};
    state.reportedStages = 0;
    handle = createConfiguredHandle();
    ASSERT_NE(nullptr, handle);
    EXPECT_EQ(ML_BFW_STATUS_RUNTIME_ERROR, mlBfwLoad(handle));
    EXPECT_NE(nullptr, std::strstr(mlBfwGetLastError(handle), "self-description"));
    mlBfwDestroy(handle);
}

TEST_F(MlBfwRuntimeContractTest, RejectsInvalidStaticConfiguration)
{
    mlBfwHandle handle = nullptr;
    ASSERT_EQ(ML_BFW_STATUS_SUCCESS, mlBfwCreate(&handle));

    mlBfwStaticConfig zeroCapacity{};
    zeroCapacity.struct_size = sizeof(mlBfwStaticConfig);
    EXPECT_EQ(ML_BFW_STATUS_INVALID_ARGUMENT, mlBfwConfigure(handle, &zeroCapacity));

    mlBfwStaticConfig staleStruct{};
    staleStruct.struct_size = 4;
    staleStruct.max_samples_capacity = 8;
    EXPECT_EQ(ML_BFW_STATUS_INVALID_ARGUMENT, mlBfwConfigure(handle, &staleStruct));

    EXPECT_EQ(ML_BFW_STATUS_INVALID_ARGUMENT, mlBfwLoad(handle));
    mlBfwDestroy(handle);
}

// Contract v4 moved the operating point out of the build constants and into
// mlBfwStaticConfig, which only helps if the C wrapper carries it across the
// dlopen boundary. It copies the struct wholesale today; this pins that, because
// the failure mode of a hand-copied field list is that a new field is dropped
// and every deployment silently falls back to the library's default point.
TEST_F(MlBfwRuntimeContractTest, ForwardsTheOperatingPointToTheModel)
{
    mlBfwHandle handle = nullptr;
    ASSERT_EQ(ML_BFW_STATUS_SUCCESS, mlBfwCreate(&handle));
    mlBfwStaticConfig config{};
    config.struct_size = sizeof(mlBfwStaticConfig);
    config.max_samples_capacity = state.requestedCapacity;
    config.n_ues = 16;
    config.rank = 1;
    ASSERT_EQ(ML_BFW_STATUS_SUCCESS, mlBfwConfigure(handle, &config));
    ASSERT_EQ(ML_BFW_STATUS_SUCCESS, mlBfwLoad(handle));
    EXPECT_EQ(16u, state.configuredUes);
    EXPECT_EQ(1u, state.configuredRank);

    // And back out again: the loader screens UE groups against these, so a point
    // the model accepted but did not report would leave the loader matching
    // groups against zeros.
    mlBfwModelInfo info{};
    ASSERT_EQ(ML_BFW_STATUS_SUCCESS, mlBfwGetModelInfo(handle, &info));
    EXPECT_EQ(16u, info.n_ues);
    EXPECT_EQ(1u, info.rank);
    EXPECT_EQ(16u, info.streams);
    mlBfwDestroy(handle);
}

TEST_F(MlBfwRuntimeContractTest, ForwardsFixedBindingWithoutAllocatingModelState)
{
    mlBfwHandle handle = createConfiguredHandle();
    ASSERT_EQ(ML_BFW_STATUS_SUCCESS, mlBfwLoad(handle));
    mlBfwBinding binding{};
    binding.struct_size = sizeof(mlBfwBinding);
    binding.normalization_selector = 1;
    binding.compression_bitwidth = 9;
    binding.beta = 16384.0F;
    uint32_t activeEntries = 0;
    EXPECT_EQ(ML_BFW_STATUS_SUCCESS, mlBfwBind(handle, &binding, &activeEntries));
    EXPECT_EQ(3U, activeEntries);
    EXPECT_EQ(1, state.bindCount);
    mlBfwDestroy(handle);
}

TEST_F(MlBfwRuntimeContractTest, MapsModelUnsupportedStatusAcrossCAbi)
{
    state.configureStatus = ml_bfw::ModelStatus::kUnsupported;
    mlBfwHandle handle = createConfiguredHandle();
    ASSERT_NE(nullptr, handle);
    EXPECT_EQ(ML_BFW_STATUS_UNSUPPORTED, mlBfwLoad(handle));
    EXPECT_STREQ("fake mlbf model error", mlBfwGetLastError(handle));
    mlBfwDestroy(handle);
}

TEST_F(MlBfwRuntimeContractTest, MapsInitializationFailureAcrossCAbi)
{
    state.initializeStatus = ml_bfw::ModelStatus::kCudaError;
    mlBfwHandle handle = createConfiguredHandle();
    ASSERT_NE(nullptr, handle);
    EXPECT_EQ(ML_BFW_STATUS_CUDA_ERROR, mlBfwLoad(handle));
    EXPECT_STREQ("fake mlbf model error", mlBfwGetLastError(handle));
    mlBfwDestroy(handle);
}

TEST_F(MlBfwRuntimeContractTest, MapsTopologyQueryFailureAndValidatesOutputs)
{
    mlBfwHandle handle = createConfiguredHandle();
    ASSERT_NE(nullptr, handle);
    EXPECT_EQ(ML_BFW_STATUS_INVALID_ARGUMENT,
              mlBfwGetTopologies(handle, nullptr, 0, nullptr));

    state.topologiesStatus = ml_bfw::ModelStatus::kRuntimeError;
    uint32_t count = 0;
    EXPECT_EQ(ML_BFW_STATUS_RUNTIME_ERROR,
              mlBfwGetTopologies(handle, nullptr, 0, &count));
    EXPECT_STREQ("fake mlbf model error", mlBfwGetLastError(handle));
    mlBfwDestroy(handle);
}

TEST_F(MlBfwRuntimeContractTest, MapsBufferFailureAndRejectsNullModelBuffers)
{
    mlBfwHandle handle = createConfiguredHandle();
    ASSERT_EQ(ML_BFW_STATUS_SUCCESS, mlBfwLoad(handle));
    void* channel = nullptr;
    void* snr = nullptr;
    void* weights = nullptr;
    uint32_t* flags = nullptr;

    state.buffersStatus = ml_bfw::ModelStatus::kModelDataError;
    EXPECT_EQ(ML_BFW_STATUS_MODEL_DATA_ERROR,
              mlBfwGetBuffers(handle, &channel, &snr, &weights, &flags));
    state.buffersStatus = ml_bfw::ModelStatus::kSuccess;
    state.returnNullBuffers = true;
    EXPECT_EQ(ML_BFW_STATUS_RUNTIME_ERROR,
              mlBfwGetBuffers(handle, &channel, &snr, &weights, &flags));
    EXPECT_EQ(ML_BFW_STATUS_INVALID_ARGUMENT,
              mlBfwGetBuffers(handle, nullptr, &snr, &weights, &flags));
    mlBfwDestroy(handle);
}

TEST_F(MlBfwRuntimeContractTest, MapsBindAndEnqueueFailuresWithoutRetry)
{
    mlBfwHandle handle = createConfiguredHandle();
    ASSERT_EQ(ML_BFW_STATUS_SUCCESS, mlBfwLoad(handle));
    mlBfwBinding binding{};
    binding.struct_size = sizeof(mlBfwBinding);
    uint32_t activeEntries = 0;

    state.bindStatus = ml_bfw::ModelStatus::kUnsupported;
    EXPECT_EQ(ML_BFW_STATUS_UNSUPPORTED,
              mlBfwBind(handle, &binding, &activeEntries));
    EXPECT_EQ(1, state.bindCount);

    state.enqueueStatus = ml_bfw::ModelStatus::kCudaError;
    EXPECT_EQ(ML_BFW_STATUS_CUDA_ERROR,
              mlBfwRun(handle, reinterpret_cast<CUstream>(0x4), 1));
    EXPECT_EQ(1, state.enqueueCount);
    mlBfwDestroy(handle);
}

TEST_F(MlBfwRuntimeContractTest, RejectsAbiMismatchAndBatchOverflow)
{
    state.abiVersion = ML_BFW_MODEL_CONTRACT_VERSION + 1;
    mlBfwHandle handle = createConfiguredHandle();
    ASSERT_NE(nullptr, handle);
    EXPECT_EQ(ML_BFW_STATUS_RUNTIME_ERROR, mlBfwLoad(handle));
    mlBfwDestroy(handle);

    state = FakeState{};
    handle = createConfiguredHandle();
    ASSERT_EQ(ML_BFW_STATUS_SUCCESS, mlBfwLoad(handle));
    EXPECT_EQ(ML_BFW_STATUS_INVALID_ARGUMENT,
              mlBfwRun(handle, reinterpret_cast<CUstream>(0x4),
                          state.requestedCapacity + 1));
    EXPECT_EQ(ML_BFW_STATUS_INVALID_ARGUMENT,
              mlBfwRun(handle, reinterpret_cast<CUstream>(0x4), 0));
    EXPECT_EQ(0, state.enqueueCount);
    mlBfwDestroy(handle);
}

TEST_F(MlBfwRuntimeContractTest, RejectsReportedCapacityDifferentFromRequestedCapacity)
{
    state.reportedCapacity = state.requestedCapacity - 1;
    mlBfwHandle handle = createConfiguredHandle();
    ASSERT_NE(nullptr, handle);
    EXPECT_EQ(ML_BFW_STATUS_RUNTIME_ERROR, mlBfwLoad(handle));
    EXPECT_NE(nullptr, std::strstr(mlBfwGetLastError(handle), "reported batch capacity"));
    mlBfwDestroy(handle);

    state = FakeState{};
    state.reportedCapacity = state.requestedCapacity + 1;
    handle = createConfiguredHandle();
    ASSERT_NE(nullptr, handle);
    EXPECT_EQ(ML_BFW_STATUS_RUNTIME_ERROR, mlBfwLoad(handle));
    EXPECT_NE(nullptr, std::strstr(mlBfwGetLastError(handle), "reported batch capacity"));
    mlBfwDestroy(handle);
}

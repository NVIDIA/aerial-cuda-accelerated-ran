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

#include <array>
#include <cstring>
#include <memory>
#include <new>

#include "gtest/gtest.h"

namespace {

struct FakeState final {
    mlbased::ModelStatus configureStatus{mlbased::ModelStatus::kSuccess};
    mlbased::ModelStatus initializeStatus{mlbased::ModelStatus::kSuccess};
    mlbased::ModelStatus enqueueStatus{mlbased::ModelStatus::kSuccess};
    mlbased::ModelStatus wrapperHintsStatus{mlbased::ModelStatus::kSuccess};
    bool useDefaultWrapperHints{true};
    uint32_t wrapperHintsCalls{};
    uint32_t wrapperHintsPlan{};
    uint32_t wrapperHintsStructSize{};
    std::array<int32_t, 2> keyMask{};
    uint32_t abiVersion{MLBASED_MODEL_CONTRACT_VERSION};
    uint32_t symbolCount{1};
    uint32_t ioDataType{MLBASED_MODEL_IO_DATA_TYPE};
    uint32_t frequencyExtent{192};
    uint32_t requestedCapacity{8};
    uint32_t reportedCapacity{8};
    uint32_t configuredCapacity{};
    cudaStream_t initializeStream{};
    int enqueueCount{};
    uint32_t lastPlan{};
};

FakeState state;

class FakeModel final : public mlbased::IModel {
public:
    mlbased::ModelStatus configure(const mlbasedStaticConfig& config) noexcept override
    {
        state.configuredCapacity = config.max_samples_capacity;
        return state.configureStatus;
    }

    mlbased::ModelStatus initialize(const cudaStream_t stream) noexcept override
    {
        state.initializeStream = stream;
        return state.initializeStatus;
    }

    mlbased::ModelStatus getModelInfo(mlbasedModelInfo& info) const noexcept override
    {
        info = mlbasedModelInfo{};
        info.abi_version = state.abiVersion;
        info.n_syms = state.symbolCount;
        info.max_prb = 273;
        info.frequency_extent = 1664;
        info.batch_capacity = state.reportedCapacity;
        info.io_data_type = state.ioDataType;
        info.plan_count = MLBASED_MODEL_PLAN_COUNT;
        info.plans[0] = mlbasedPlanInfo{32, state.frequencyExtent};
        info.plans[1] = mlbasedPlanInfo{64, 384};
        info.plans[2] = mlbasedPlanInfo{128, 768};
        info.plans[3] = mlbasedPlanInfo{273, 1664};
        return mlbased::ModelStatus::kSuccess;
    }

    mlbased::ModelStatus getBuffers(uint32_t plan, __half** input, __half** output,
                                 uint32_t** entryFlags) noexcept override
    {
        if (plan >= MLBASED_MODEL_PLAN_COUNT) return mlbased::ModelStatus::kInvalidArgument;
        *input = reinterpret_cast<__half*>(0x1000 + plan * 0x100);
        *output = reinterpret_cast<__half*>(0x2000 + plan * 0x100);
        *entryFlags = reinterpret_cast<uint32_t*>(0x3000 + plan * 0x100);
        return mlbased::ModelStatus::kSuccess;
    }

    mlbased::ModelStatus enqueue(cudaStream_t, uint32_t plan, uint32_t) noexcept override
    {
        state.lastPlan = plan;
        ++state.enqueueCount;
        return state.enqueueStatus;
    }

    [[nodiscard]] mlbased::ModelStatus getWrapperHints(
        const uint32_t plan, mlbasedWrapperHints& hints) noexcept override
    {
        ++state.wrapperHintsCalls;
        state.wrapperHintsPlan = plan;
        state.wrapperHintsStructSize = hints.struct_size;
        if (state.wrapperHintsStatus != mlbased::ModelStatus::kSuccess) {
            return state.wrapperHintsStatus;
        }
        if (state.useDefaultWrapperHints) {
            return IModel::getWrapperHints(plan, hints);
        }
        hints = {.struct_size = sizeof(mlbasedWrapperHints),
                 .norm_over_window = 1,
                 .band_only_output = 1,
                 .key_mask = state.keyMask.data()};
        return mlbased::ModelStatus::kSuccess;
    }

    const char* getLastError() const noexcept override { return "fake model error"; }
};

mlbasedHandle createConfiguredHandle()
{
    mlbasedHandle handle = nullptr;
    EXPECT_EQ(MLBASED_STATUS_SUCCESS, mlbasedCreate(&handle));
    const mlbasedStaticConfig config{sizeof(mlbasedStaticConfig), MLBASED_MUX_CDM, state.requestedCapacity};
    EXPECT_EQ(MLBASED_STATUS_SUCCESS, mlbasedConfigure(handle, &config));
    return handle;
}

[[nodiscard]] cudaStream_t testStream() noexcept
{
    return reinterpret_cast<cudaStream_t>(0x4);
}

class MlBasedRuntimeContractTest : public ::testing::Test {
protected:
    void SetUp() override { state = FakeState{}; }
};

} // namespace

namespace mlbased {

IModel* createModel() noexcept { return new (std::nothrow) FakeModel{}; }

void destroyModel(IModel* model) noexcept { delete model; }

} // namespace mlbased

TEST_F(MlBasedRuntimeContractTest, RunsValidFp16ModelAndRejectsDefaultStreams)
{
    mlbasedHandle handle = createConfiguredHandle();
    ASSERT_NE(nullptr, handle);
    // CUDA-DET-1.3: intentional negative coverage for every default-stream spelling.
    EXPECT_EQ(MLBASED_STATUS_INVALID_ARGUMENT, mlbasedLoad(handle, nullptr));
    EXPECT_EQ(MLBASED_STATUS_INVALID_ARGUMENT, mlbasedLoad(handle, cudaStreamLegacy));
    EXPECT_EQ(MLBASED_STATUS_INVALID_ARGUMENT, mlbasedLoad(handle, cudaStreamPerThread));
    ASSERT_EQ(MLBASED_STATUS_SUCCESS, mlbasedLoad(handle, testStream()));
    EXPECT_EQ(state.requestedCapacity, state.configuredCapacity);
    EXPECT_EQ(testStream(), state.initializeStream);

    mlbasedModelInfo info{};
    EXPECT_EQ(MLBASED_STATUS_SUCCESS, mlbasedGetModelInfo(handle, &info));
    EXPECT_EQ(273U, info.max_prb);
    EXPECT_EQ(MLBASED_MODEL_PLAN_COUNT, info.plan_count);

    void* input = nullptr;
    void* output = nullptr;
    uint32_t* flags = nullptr;
    EXPECT_EQ(MLBASED_STATUS_SUCCESS, mlbasedGetBuffers(handle, 2, &input, &output, &flags));
    EXPECT_NE(nullptr, input);
    EXPECT_NE(nullptr, output);
    EXPECT_NE(nullptr, flags);
    EXPECT_EQ(MLBASED_STATUS_INVALID_ARGUMENT,
              mlbasedGetBuffers(handle, MLBASED_MODEL_PLAN_COUNT, &input, &output, &flags));

    // CUDA-DET-1.3: intentional negative coverage for every default-stream spelling.
    EXPECT_EQ(MLBASED_STATUS_INVALID_ARGUMENT, mlbasedRun(handle, nullptr, 0, 1));
    EXPECT_EQ(MLBASED_STATUS_INVALID_ARGUMENT, mlbasedRun(handle, cudaStreamLegacy, 0, 1));
    EXPECT_EQ(MLBASED_STATUS_INVALID_ARGUMENT, mlbasedRun(handle, cudaStreamPerThread, 0, 1));
    EXPECT_EQ(0, state.enqueueCount);
    EXPECT_EQ(MLBASED_STATUS_SUCCESS,
              mlbasedRun(handle, reinterpret_cast<cudaStream_t>(0x4), 2, state.requestedCapacity));
    EXPECT_EQ(1, state.enqueueCount);
    EXPECT_EQ(2U, state.lastPlan);
    EXPECT_EQ(MLBASED_STATUS_INVALID_ARGUMENT,
              mlbasedRun(handle,
                      reinterpret_cast<cudaStream_t>(0x4),
                      MLBASED_MODEL_PLAN_COUNT,
                      state.requestedCapacity));
    mlbasedDestroy(handle);
}

TEST_F(MlBasedRuntimeContractTest, RejectsWrapperHintsBeforeLoadAndInvalidArguments)
{
    std::unique_ptr<mlbasedHandle_t, decltype(&mlbasedDestroy)> handle(
        createConfiguredHandle(), mlbasedDestroy);
    ASSERT_NE(nullptr, handle);
    mlbasedWrapperHints hints{.struct_size = sizeof(mlbasedWrapperHints),
                              .norm_over_window = 0,
                              .band_only_output = 0,
                              .key_mask = nullptr};
    EXPECT_EQ(MLBASED_STATUS_INVALID_ARGUMENT, mlbasedGetWrapperHints(nullptr, 0, &hints));
    EXPECT_EQ(MLBASED_STATUS_INVALID_ARGUMENT, mlbasedGetWrapperHints(handle.get(), 0, &hints));
    EXPECT_EQ(0U, state.wrapperHintsCalls);
    ASSERT_EQ(MLBASED_STATUS_SUCCESS, mlbasedLoad(handle.get(), testStream()));
    EXPECT_EQ(MLBASED_STATUS_INVALID_ARGUMENT, mlbasedGetWrapperHints(handle.get(), 0, nullptr));
    for (const uint32_t size : {0U, static_cast<uint32_t>(sizeof(mlbasedWrapperHints) - 1U)}) {
        hints.struct_size = size;
        EXPECT_EQ(MLBASED_STATUS_INVALID_ARGUMENT, mlbasedGetWrapperHints(handle.get(), 0, &hints));
    }
    hints.struct_size = sizeof(mlbasedWrapperHints);
    EXPECT_EQ(MLBASED_STATUS_INVALID_ARGUMENT,
              mlbasedGetWrapperHints(handle.get(), MLBASED_MODEL_PLAN_COUNT, &hints));
    EXPECT_EQ(0U, state.wrapperHintsCalls);
}

TEST_F(MlBasedRuntimeContractTest, PublishesPlainWrapperHintsByDefault)
{
    std::unique_ptr<mlbasedHandle_t, decltype(&mlbasedDestroy)> handle(
        createConfiguredHandle(), mlbasedDestroy);
    ASSERT_NE(nullptr, handle);
    ASSERT_EQ(MLBASED_STATUS_SUCCESS, mlbasedLoad(handle.get(), testStream()));
    for (uint32_t plan = 0; plan < MLBASED_MODEL_PLAN_COUNT; ++plan) {
        mlbasedWrapperHints hints{.struct_size = sizeof(mlbasedWrapperHints),
                                  .norm_over_window = 1,
                                  .band_only_output = 1,
                                  .key_mask = state.keyMask.data()};
        EXPECT_EQ(MLBASED_STATUS_SUCCESS, mlbasedGetWrapperHints(handle.get(), plan, &hints));
        EXPECT_EQ(sizeof(mlbasedWrapperHints), hints.struct_size);
        EXPECT_EQ(0U, hints.norm_over_window);
        EXPECT_EQ(0U, hints.band_only_output);
        EXPECT_EQ(nullptr, hints.key_mask);
        EXPECT_EQ(plan, state.wrapperHintsPlan);
        EXPECT_EQ(sizeof(mlbasedWrapperHints), state.wrapperHintsStructSize);
    }
    EXPECT_EQ(MLBASED_MODEL_PLAN_COUNT, state.wrapperHintsCalls);
}

TEST_F(MlBasedRuntimeContractTest, PropagatesWrapperHintErrorsAndClearsErrorOnSuccess)
{
    struct ErrorCase final {
        mlbased::ModelStatus model{};
        mlbasedStatus_t runtime{};
    };
    static constexpr std::array<ErrorCase, 5> errors{{
        {.model = mlbased::ModelStatus::kInvalidArgument, .runtime = MLBASED_STATUS_INVALID_ARGUMENT},
        {.model = mlbased::ModelStatus::kCudaError, .runtime = MLBASED_STATUS_CUDA_ERROR},
        {.model = mlbased::ModelStatus::kRuntimeError, .runtime = MLBASED_STATUS_RUNTIME_ERROR},
        {.model = mlbased::ModelStatus::kModelDataError, .runtime = MLBASED_STATUS_MODEL_DATA_ERROR},
        {.model = mlbased::ModelStatus::kUnsupported, .runtime = MLBASED_STATUS_UNSUPPORTED}}};
    std::unique_ptr<mlbasedHandle_t, decltype(&mlbasedDestroy)> handle(
        createConfiguredHandle(), mlbasedDestroy);
    ASSERT_NE(nullptr, handle);
    ASSERT_EQ(MLBASED_STATUS_SUCCESS, mlbasedLoad(handle.get(), testStream()));
    state.useDefaultWrapperHints = false;
    for (const auto& error : errors) {
        SCOPED_TRACE(static_cast<uint32_t>(error.model));
        state.wrapperHintsStatus = error.model;
        mlbasedWrapperHints hints{.struct_size = sizeof(mlbasedWrapperHints),
                                  .norm_over_window = 0,
                                  .band_only_output = 0,
                                  .key_mask = nullptr};
        EXPECT_EQ(error.runtime, mlbasedGetWrapperHints(handle.get(), 0, &hints));
        EXPECT_STREQ("fake model error", mlbasedGetLastError(handle.get()));
        EXPECT_EQ(0U, hints.norm_over_window);
        EXPECT_EQ(0U, hints.band_only_output);
        EXPECT_EQ(nullptr, hints.key_mask);

        state.wrapperHintsStatus = mlbased::ModelStatus::kSuccess;
        for (uint32_t plan = 0; plan < MLBASED_MODEL_PLAN_COUNT; ++plan) {
            EXPECT_EQ(MLBASED_STATUS_SUCCESS, mlbasedGetWrapperHints(handle.get(), plan, &hints));
            EXPECT_EQ(sizeof(mlbasedWrapperHints), hints.struct_size);
            EXPECT_EQ(1U, hints.norm_over_window);
            EXPECT_EQ(1U, hints.band_only_output);
            EXPECT_EQ(state.keyMask.data(), hints.key_mask);
            EXPECT_EQ(plan, state.wrapperHintsPlan);
            EXPECT_EQ(sizeof(mlbasedWrapperHints), state.wrapperHintsStructSize);
            EXPECT_STREQ("", mlbasedGetLastError(handle.get()));
        }
    }
}

TEST_F(MlBasedRuntimeContractTest, RejectsRepeatedLoadWithoutReplacingModelBuffers)
{
    mlbasedHandle handle = createConfiguredHandle();
    ASSERT_NE(nullptr, handle);
    ASSERT_EQ(MLBASED_STATUS_SUCCESS, mlbasedLoad(handle, testStream()));

    void* input = nullptr;
    void* output = nullptr;
    uint32_t* flags = nullptr;
    ASSERT_EQ(MLBASED_STATUS_SUCCESS, mlbasedGetBuffers(handle, 2, &input, &output, &flags));

    EXPECT_EQ(MLBASED_STATUS_INVALID_ARGUMENT, mlbasedLoad(handle, testStream()));
    EXPECT_NE(nullptr, std::strstr(mlbasedGetLastError(handle), "only be called once"));

    void* currentInput = nullptr;
    void* currentOutput = nullptr;
    uint32_t* currentFlags = nullptr;
    EXPECT_EQ(MLBASED_STATUS_SUCCESS,
              mlbasedGetBuffers(handle, 2, &currentInput, &currentOutput, &currentFlags));
    EXPECT_EQ(input, currentInput);
    EXPECT_EQ(output, currentOutput);
    EXPECT_EQ(flags, currentFlags);
    mlbasedDestroy(handle);
}

TEST_F(MlBasedRuntimeContractTest, PublishesDistinctStableBuffersForEveryPlan)
{
    mlbasedHandle handle = createConfiguredHandle();
    ASSERT_NE(nullptr, handle);
    ASSERT_EQ(MLBASED_STATUS_SUCCESS, mlbasedLoad(handle, testStream()));

    std::array<void*, MLBASED_MODEL_PLAN_COUNT> inputs{};
    std::array<void*, MLBASED_MODEL_PLAN_COUNT> outputs{};
    std::array<uint32_t*, MLBASED_MODEL_PLAN_COUNT> flags{};
    for (uint32_t plan = 0; plan < MLBASED_MODEL_PLAN_COUNT; ++plan) {
        ASSERT_EQ(MLBASED_STATUS_SUCCESS,
                  mlbasedGetBuffers(handle, plan, &inputs[plan], &outputs[plan], &flags[plan]));
        for (uint32_t previous = 0; previous < plan; ++previous) {
            EXPECT_NE(inputs[previous], inputs[plan]);
            EXPECT_NE(outputs[previous], outputs[plan]);
            EXPECT_NE(flags[previous], flags[plan]);
        }
    }
    mlbasedDestroy(handle);
}

TEST_F(MlBasedRuntimeContractTest, RejectsLoadRetryAfterFailedAttempt)
{
    state.configureStatus = mlbased::ModelStatus::kUnsupported;
    mlbasedHandle handle = createConfiguredHandle();
    ASSERT_NE(nullptr, handle);

    ASSERT_EQ(MLBASED_STATUS_UNSUPPORTED, mlbasedLoad(handle, testStream()));
    EXPECT_EQ(MLBASED_STATUS_INVALID_ARGUMENT, mlbasedLoad(handle, testStream()));
    EXPECT_NE(nullptr, std::strstr(mlbasedGetLastError(handle), "only be called once"));
    mlbasedDestroy(handle);
}

TEST_F(MlBasedRuntimeContractTest, RejectsUnsupportedIoTypeBeforePublishingModel)
{
    state.ioDataType = 0;
    mlbasedHandle handle = createConfiguredHandle();
    ASSERT_NE(nullptr, handle);
    EXPECT_EQ(MLBASED_STATUS_UNSUPPORTED, mlbasedLoad(handle, testStream()));
    EXPECT_NE(nullptr, std::strstr(mlbasedGetLastError(handle), "CUPHY_R_16F"));
    mlbasedDestroy(handle);
}

TEST_F(MlBasedRuntimeContractTest, RejectsWrongSymbolExtent)
{
    state.symbolCount = 2;
    mlbasedHandle handle = createConfiguredHandle();
    ASSERT_NE(nullptr, handle);
    EXPECT_EQ(MLBASED_STATUS_RUNTIME_ERROR, mlbasedLoad(handle, testStream()));
    EXPECT_NE(nullptr, std::strstr(mlbasedGetLastError(handle), "contract"));
    mlbasedDestroy(handle);
}

TEST_F(MlBasedRuntimeContractTest, RejectsInvalidNativeFrequencyExtent)
{
    state.frequencyExtent = 191;
    mlbasedHandle handle = createConfiguredHandle();
    ASSERT_NE(nullptr, handle);
    EXPECT_EQ(MLBASED_STATUS_RUNTIME_ERROR, mlbasedLoad(handle, testStream()));
    EXPECT_NE(nullptr, std::strstr(mlbasedGetLastError(handle), "self-description"));
    mlbasedDestroy(handle);

    state = FakeState{};
    state.frequencyExtent = 193;
    handle = createConfiguredHandle();
    ASSERT_NE(nullptr, handle);
    EXPECT_EQ(MLBASED_STATUS_RUNTIME_ERROR, mlbasedLoad(handle, testStream()));
    EXPECT_NE(nullptr, std::strstr(mlbasedGetLastError(handle), "self-description"));
    mlbasedDestroy(handle);
}

TEST_F(MlBasedRuntimeContractTest, MapsModelUnsupportedStatusAcrossCAbi)
{
    state.configureStatus = mlbased::ModelStatus::kUnsupported;
    mlbasedHandle handle = createConfiguredHandle();
    ASSERT_NE(nullptr, handle);
    EXPECT_EQ(MLBASED_STATUS_UNSUPPORTED, mlbasedLoad(handle, testStream()));
    EXPECT_STREQ("fake model error", mlbasedGetLastError(handle));
    mlbasedDestroy(handle);
}

TEST_F(MlBasedRuntimeContractTest, RejectsAbiMismatchAndBatchOverflow)
{
    state.abiVersion = MLBASED_MODEL_CONTRACT_VERSION + 1;
    mlbasedHandle handle = createConfiguredHandle();
    ASSERT_NE(nullptr, handle);
    EXPECT_EQ(MLBASED_STATUS_RUNTIME_ERROR, mlbasedLoad(handle, testStream()));
    mlbasedDestroy(handle);

    state = FakeState{};
    handle = createConfiguredHandle();
    ASSERT_EQ(MLBASED_STATUS_SUCCESS, mlbasedLoad(handle, testStream()));
    EXPECT_EQ(MLBASED_STATUS_INVALID_ARGUMENT,
              mlbasedRun(handle,
                      reinterpret_cast<cudaStream_t>(0x4),
                      0,
                      state.requestedCapacity + 1));
    mlbasedDestroy(handle);
}

TEST_F(MlBasedRuntimeContractTest, RejectsReportedCapacityDifferentFromRequestedCapacity)
{
    state.reportedCapacity = state.requestedCapacity - 1;
    mlbasedHandle handle = createConfiguredHandle();
    ASSERT_NE(nullptr, handle);
    EXPECT_EQ(MLBASED_STATUS_RUNTIME_ERROR, mlbasedLoad(handle, testStream()));
    EXPECT_NE(nullptr, std::strstr(mlbasedGetLastError(handle), "reported batch capacity"));
    mlbasedDestroy(handle);

    state = FakeState{};
    state.reportedCapacity = state.requestedCapacity + 1;
    handle = createConfiguredHandle();
    ASSERT_NE(nullptr, handle);
    EXPECT_EQ(MLBASED_STATUS_RUNTIME_ERROR, mlbasedLoad(handle, testStream()));
    EXPECT_NE(nullptr, std::strstr(mlbasedGetLastError(handle), "reported batch capacity"));
    mlbasedDestroy(handle);
}

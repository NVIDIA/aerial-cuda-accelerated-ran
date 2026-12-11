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
#include <climits>
#include <cstdio>
#include <new>
#include <utility>

#include <cuda.h>

namespace {

constexpr std::size_t kErrorCapacity = 512;

[[nodiscard]] bool isDefaultCudaStream(const cudaStream_t stream) noexcept
{
    return stream == nullptr || stream == cudaStreamLegacy || stream == cudaStreamPerThread;
}

} // namespace

struct mlbasedHandle_t {
    mlbasedModelInfo info{};
    mlbasedStaticConfig config{};
    mlbased::IModel* model{};
    std::array<char, kErrorCapacity> lastError{};
    bool configured{};
    bool loadAttempted{};
    bool loaded{};

    ~mlbasedHandle_t()
    {
        mlbased::destroyModel(model);
    }
};

namespace {

void setError(mlbasedHandle handle, const char* message)
{
    if (handle) {
        std::snprintf(handle->lastError.data(), handle->lastError.size(), "%s",
                      message ? message : "unknown ML-based ChEst error");
    }
}

void clearError(mlbasedHandle handle) noexcept
{
    if (handle) {
        handle->lastError[0] = '\0';
    }
}

void setModelError(mlbasedHandle handle, const char* fallback)
{
    if (!handle || !handle->model) {
        setError(handle, fallback);
        return;
    }
    const char* detail = handle->model->getLastError();
    setError(handle, detail && detail[0] != '\0' ? detail : fallback);
}

mlbasedStatus_t toRuntimeStatus(const mlbased::ModelStatus status)
{
    switch (status) {
        case mlbased::ModelStatus::kSuccess:
            return MLBASED_STATUS_SUCCESS;
        case mlbased::ModelStatus::kInvalidArgument:
            return MLBASED_STATUS_INVALID_ARGUMENT;
        case mlbased::ModelStatus::kCudaError:
            return MLBASED_STATUS_CUDA_ERROR;
        case mlbased::ModelStatus::kRuntimeError:
            return MLBASED_STATUS_RUNTIME_ERROR;
        case mlbased::ModelStatus::kModelDataError:
            return MLBASED_STATUS_MODEL_DATA_ERROR;
        case mlbased::ModelStatus::kUnsupported:
            return MLBASED_STATUS_UNSUPPORTED;
    }
    return MLBASED_STATUS_RUNTIME_ERROR;
}

template <typename Function>
mlbasedStatus_t guardApi(mlbasedHandle handle, Function&& function) noexcept
{
    try {
        return std::forward<Function>(function)();
    } catch (const std::bad_alloc&) {
        setError(handle, "host allocation failed in ML-based ChEst runtime");
    } catch (...) {
        setError(handle, "unexpected exception in ML-based ChEst runtime");
    }
    return MLBASED_STATUS_RUNTIME_ERROR;
}

// Shim-level sanity of the model's self-declared plan table.
[[nodiscard]] bool windowShapeIsSane(const mlbasedModelInfo& info)
{
    if (info.n_syms != MLBASED_MODEL_N_SYMS
        || info.plan_count != MLBASED_MODEL_PLAN_COUNT || info.batch_capacity == 0) return false;
    uint32_t previousMaxPrb = 0;
    for (uint32_t plan = 0; plan < info.plan_count; ++plan) {
        const auto& candidate = info.plans[plan];
        const uint32_t denseFrequency = candidate.max_prb * 6U;
        if (candidate.max_prb <= previousMaxPrb
            || candidate.max_prb > 273
            || candidate.frequency_extent < denseFrequency
            || candidate.frequency_extent > static_cast<uint32_t>(INT_MAX)
            || (candidate.frequency_extent - denseFrequency) % 2U != 0) {
            return false;
        }
        previousMaxPrb = candidate.max_prb;
    }
    const auto& largest = info.plans[info.plan_count - 1];
    return info.max_prb == largest.max_prb
        && info.frequency_extent == largest.frequency_extent;
}

} // namespace

extern "C" mlbasedStatus_t mlbasedCreate(mlbasedHandle* handle)
{
    return guardApi(nullptr, [handle]() {
        if (!handle) {
            return MLBASED_STATUS_INVALID_ARGUMENT;
        }
        *handle = nullptr;
        *handle = new (std::nothrow) mlbasedHandle_t{};
        return *handle ? MLBASED_STATUS_SUCCESS : MLBASED_STATUS_RUNTIME_ERROR;
    });
}

extern "C" mlbasedStatus_t mlbasedConfigure(mlbasedHandle handle,
                                      const mlbasedStaticConfig* config)
{
    return guardApi(handle, [handle, config]() {
        if (!handle
            || !config
            || config->struct_size < sizeof(mlbasedStaticConfig)
            || (config->multiplexing_mode != MLBASED_MUX_CDM
                && config->multiplexing_mode != MLBASED_MUX_FDM)
            || config->max_samples_capacity == 0) {
            setError(handle, "invalid ML-based ChEst static configuration");
            return MLBASED_STATUS_INVALID_ARGUMENT;
        }
        if (handle->loaded) {
            setError(handle, "ML-based ChEst static configuration must be applied before load");
            return MLBASED_STATUS_INVALID_ARGUMENT;
        }
        handle->config = *config;
        handle->config.struct_size = sizeof(mlbasedStaticConfig);
        handle->configured = true;
        clearError(handle);
        return MLBASED_STATUS_SUCCESS;
    });
}

extern "C" mlbasedStatus_t mlbasedLoad(mlbasedHandle handle, const cudaStream_t stream)
{
    return guardApi(handle, [handle, stream]() {
        if (!handle || isDefaultCudaStream(stream)) {
            setError(handle, "mlbasedLoad() requires an explicit non-default CUDA stream");
            return MLBASED_STATUS_INVALID_ARGUMENT;
        }
        if (handle->loaded) {
            setError(handle, "mlbasedLoad() may only be called once per handle");
            return MLBASED_STATUS_INVALID_ARGUMENT;
        }
        if (handle->loadAttempted) {
            setError(handle, "mlbasedLoad() may only be called once per handle");
            return MLBASED_STATUS_INVALID_ARGUMENT;
        }
        handle->loadAttempted = true;
        if (!handle->configured) {
            setError(handle, "mlbasedConfigure() is required before mlbasedLoad()");
            return MLBASED_STATUS_INVALID_ARGUMENT;
        }

        handle->loaded = false;
        mlbased::destroyModel(handle->model);
        handle->model = mlbased::createModel();
        if (!handle->model) {
            setError(handle, "failed to create ML-based ChEst model");
            return MLBASED_STATUS_RUNTIME_ERROR;
        }

        auto failModel = [handle](const mlbased::ModelStatus status, const char* fallback) {
            setModelError(handle, fallback);
            mlbased::destroyModel(handle->model);
            handle->model = nullptr;
            return toRuntimeStatus(status);
        };
        auto failContract = [handle](const mlbasedStatus_t status, const char* message) {
            setError(handle, message);
            mlbased::destroyModel(handle->model);
            handle->model = nullptr;
            return status;
        };

        auto modelStatus = handle->model->configure(handle->config);
        if (modelStatus != mlbased::ModelStatus::kSuccess) {
            return failModel(modelStatus, "failed to configure ML-based ChEst model");
        }
        modelStatus = handle->model->initialize(stream);
        if (modelStatus != mlbased::ModelStatus::kSuccess) {
            return failModel(modelStatus, "failed to initialize ML-based ChEst model");
        }
        modelStatus = handle->model->getModelInfo(handle->info);
        if (modelStatus != mlbased::ModelStatus::kSuccess) {
            return failModel(modelStatus, "failed to query ML-based ChEst model info");
        }

        if (handle->info.abi_version != MLBASED_MODEL_CONTRACT_VERSION
            || !windowShapeIsSane(handle->info)) {
            return failContract(MLBASED_STATUS_RUNTIME_ERROR,
                                "ML-based ChEst model self-description violates the contract");
        }
        if (handle->info.batch_capacity != handle->config.max_samples_capacity) {
            char message[160]{};
            std::snprintf(message,
                          sizeof(message),
                          "ML-based ChEst model reported batch capacity %u, but Aerial requested %u",
                          handle->info.batch_capacity,
                          handle->config.max_samples_capacity);
            return failContract(MLBASED_STATUS_RUNTIME_ERROR, message);
        }
        if (handle->info.io_data_type != MLBASED_MODEL_IO_DATA_TYPE) {
            return failContract(MLBASED_STATUS_UNSUPPORTED,
                                "ML-based ChEst model I/O type is not CUPHY_R_16F");
        }

        handle->loaded = true;
        clearError(handle);
        return MLBASED_STATUS_SUCCESS;
    });
}

extern "C" mlbasedStatus_t mlbasedGetModelInfo(mlbasedHandle handle,
                                         mlbasedModelInfo* info)
{
    return guardApi(handle, [handle, info]() {
        if (!handle || !handle->loaded || !info) {
            setError(handle, "invalid ML-based ChEst model-info arguments");
            return MLBASED_STATUS_INVALID_ARGUMENT;
        }
        *info = handle->info;
        clearError(handle);
        return MLBASED_STATUS_SUCCESS;
    });
}

extern "C" mlbasedStatus_t mlbasedGetWrapperHints(mlbasedHandle handle,
                                             const uint32_t plan_index,
                                             mlbasedWrapperHints* hints)
{
    return guardApi(handle, [handle, plan_index, hints]() {
        if (!handle || !handle->loaded || !handle->model || !hints || hints->struct_size < sizeof(*hints)
            || plan_index >= MLBASED_MODEL_PLAN_COUNT) {
            setError(handle, "invalid ML-based ChEst wrapper-hint arguments");
            return MLBASED_STATUS_INVALID_ARGUMENT;
        }
        mlbasedWrapperHints modelHints{};
        modelHints.struct_size = sizeof(modelHints);
        const auto modelStatus = handle->model->getWrapperHints(plan_index, modelHints);
        if (modelStatus != mlbased::ModelStatus::kSuccess) {
            setModelError(handle, "ML-based ChEst wrapper-hint query failed");
            return toRuntimeStatus(modelStatus);
        }
        *hints = modelHints;
        clearError(handle);
        return MLBASED_STATUS_SUCCESS;
    });
}

extern "C" mlbasedStatus_t mlbasedGetBuffers(mlbasedHandle handle,
                                       const uint32_t plan_index,
                                       void** input,
                                       void** output,
                                       uint32_t** entry_flags)
{
    return guardApi(handle, [handle, plan_index, input, output, entry_flags]() {
        if (!handle
            || !handle->loaded
            || !handle->model
            || !input
            || !output
            || !entry_flags) {
            setError(handle, "invalid ML-based ChEst window-buffer arguments");
            return MLBASED_STATUS_INVALID_ARGUMENT;
        }

        __half* modelInput = nullptr;
        __half* modelOutput = nullptr;
        uint32_t* modelEntryFlags = nullptr;
        const auto modelStatus =
            handle->model->getBuffers(plan_index, &modelInput, &modelOutput, &modelEntryFlags);
        if (modelStatus != mlbased::ModelStatus::kSuccess) {
            setModelError(handle, "ML-based ChEst window-buffer query failed");
            return toRuntimeStatus(modelStatus);
        }
        if (!modelInput || !modelOutput || !modelEntryFlags) {
            setError(handle, "ML-based ChEst model returned null window buffers");
            return MLBASED_STATUS_RUNTIME_ERROR;
        }
        *input = modelInput;
        *output = modelOutput;
        *entry_flags = modelEntryFlags;
        clearError(handle);
        return MLBASED_STATUS_SUCCESS;
    });
}

extern "C" mlbasedStatus_t mlbasedRun(mlbasedHandle handle,
                                cudaStream_t stream,
                                uint32_t plan_index,
                                uint32_t batch_size)
{
    return guardApi(handle, [handle, stream, plan_index, batch_size]() {
        if (!handle || !handle->loaded || !handle->model) {
            setError(handle, "ML-based ChEst runtime is not loaded");
            return MLBASED_STATUS_INVALID_ARGUMENT;
        }
        if (isDefaultCudaStream(stream)) {
            setError(handle, "ML-based ChEst requires an explicit non-default CUDA stream");
            return MLBASED_STATUS_INVALID_ARGUMENT;
        }
        if (batch_size == 0 || batch_size > handle->info.batch_capacity) {
            setError(handle, "ML-based ChEst batch size out of range");
            return MLBASED_STATUS_INVALID_ARGUMENT;
        }
        if (plan_index >= handle->info.plan_count) {
            setError(handle, "ML-based ChEst plan index out of range");
            return MLBASED_STATUS_INVALID_ARGUMENT;
        }

        const auto modelStatus = handle->model->enqueue(stream, plan_index, batch_size);
        if (modelStatus != mlbased::ModelStatus::kSuccess) {
            setModelError(handle, "ML-based ChEst model enqueue failed");
            return toRuntimeStatus(modelStatus);
        }
        clearError(handle);
        return MLBASED_STATUS_SUCCESS;
    });
}

extern "C" const char* mlbasedGetLastError(mlbasedHandle handle)
{
    if (!handle) {
        return "invalid ML-based ChEst handle";
    }
    return handle->lastError.data();
}

extern "C" void mlbasedDestroy(mlbasedHandle handle)
{
    try {
        if (handle && handle->loaded) {
            static_cast<void>(cuCtxSynchronize());
        }
        delete handle;
    } catch (...) {
    }
}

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

#include <array>
#include <cstdio>
#include <new>
#include <utility>

#include <cuda.h>

namespace {

constexpr std::size_t kErrorCapacity = 512;

[[nodiscard]] bool isDefaultCudaStream(const CUstream stream) noexcept
{
    return stream == nullptr || stream == CU_STREAM_LEGACY || stream == CU_STREAM_PER_THREAD;
}

} // namespace

struct mlBfwHandle_t {
    mlBfwModelInfo info{};
    mlBfwStaticConfig config{};
    ml_bfw::IModel* model{};
    CUcontext ownerContext{};
    std::array<char, kErrorCapacity> lastError{};
    bool configured{};
    bool loadAttempted{};
    bool loaded{};

    ~mlBfwHandle_t()
    {
        ml_bfw::destroyModel(model);
    }
};

namespace {

void setError(mlBfwHandle handle, const char* message)
{
    if (handle) {
        std::snprintf(handle->lastError.data(), handle->lastError.size(), "%s",
                      message ? message : "unknown ML-BFW error");
    }
}

void clearError(mlBfwHandle handle) noexcept
{
    if (handle) {
        handle->lastError[0] = '\0';
    }
}

void setModelError(mlBfwHandle handle, const char* fallback)
{
    if (!handle || !handle->model) {
        setError(handle, fallback);
        return;
    }
    const char* detail = handle->model->getLastError();
    setError(handle, detail && detail[0] != '\0' ? detail : fallback);
}

mlBfwStatus_t toRuntimeStatus(const ml_bfw::ModelStatus status)
{
    switch (status) {
        case ml_bfw::ModelStatus::kSuccess:
            return ML_BFW_STATUS_SUCCESS;
        case ml_bfw::ModelStatus::kInvalidArgument:
            return ML_BFW_STATUS_INVALID_ARGUMENT;
        case ml_bfw::ModelStatus::kCudaError:
            return ML_BFW_STATUS_CUDA_ERROR;
        case ml_bfw::ModelStatus::kRuntimeError:
            return ML_BFW_STATUS_RUNTIME_ERROR;
        case ml_bfw::ModelStatus::kModelDataError:
            return ML_BFW_STATUS_MODEL_DATA_ERROR;
        case ml_bfw::ModelStatus::kUnsupported:
            return ML_BFW_STATUS_UNSUPPORTED;
    }
    return ML_BFW_STATUS_RUNTIME_ERROR;
}

template <typename Function>
mlBfwStatus_t guardApi(mlBfwHandle handle, Function&& function) noexcept
{
    try {
        if (handle && handle->ownerContext) {
            CUcontext current = nullptr;
            if (cuCtxGetCurrent(&current) != CUDA_SUCCESS
                || current != handle->ownerContext) {
                setError(handle, "ML-BFW API called from a CUDA context other than its owner");
                return ML_BFW_STATUS_CUDA_ERROR;
            }
        }
        return std::forward<Function>(function)();
    } catch (const std::bad_alloc&) {
        setError(handle, "host allocation failed in ML-BFW runtime");
    } catch (...) {
        setError(handle, "unexpected exception in ML-BFW runtime");
    }
    return ML_BFW_STATUS_RUNTIME_ERROR;
}

[[nodiscard]] bool modelContractIsCompatible(const mlBfwModelInfo& info)
{
    return info.implementation == ML_BFW_IMPLEMENTATION_ID
        && info.max_streams == ML_BFW_MODEL_MAX_STREAMS
        && info.n_gnb_ant == ML_BFW_MODEL_GNB_ANT
        && info.layers_per_ue == ML_BFW_MODEL_MAX_RANK
        && info.max_ues == ML_BFW_MODEL_MAX_UES
        && info.wmmse_stages >= 1
        && info.batch_capacity > 0;
}

} // namespace

extern "C" mlBfwStatus_t mlBfwCreate(mlBfwHandle* handle)
{
    return guardApi(nullptr, [handle]() {
        if (!handle) {
            return ML_BFW_STATUS_INVALID_ARGUMENT;
        }
        *handle = nullptr;
        *handle = new (std::nothrow) mlBfwHandle_t{};
        return *handle ? ML_BFW_STATUS_SUCCESS : ML_BFW_STATUS_RUNTIME_ERROR;
    });
}

extern "C" mlBfwStatus_t mlBfwConfigure(mlBfwHandle handle,
                                              const mlBfwStaticConfig* config)
{
    return guardApi(handle, [handle, config]() {
        if (!handle
            || !config
            || config->struct_size != sizeof(mlBfwStaticConfig)
            || config->max_samples_capacity == 0) {
            setError(handle, "invalid ML-BFW static configuration");
            return ML_BFW_STATUS_INVALID_ARGUMENT;
        }
        if (handle->loaded) {
            setError(handle, "ML-BFW static configuration must be applied before load");
            return ML_BFW_STATUS_INVALID_ARGUMENT;
        }
        handle->config = *config;
        handle->config.struct_size = sizeof(mlBfwStaticConfig);
        ml_bfw::destroyModel(handle->model);
        handle->model = nullptr;
        handle->configured = true;
        clearError(handle);
        return ML_BFW_STATUS_SUCCESS;
    });
}

extern "C" mlBfwStatus_t mlBfwLoad(mlBfwHandle handle)
{
    return guardApi(handle, [handle]() {
        if (!handle) {
            return ML_BFW_STATUS_INVALID_ARGUMENT;
        }
        if (handle->loaded || handle->loadAttempted) {
            setError(handle, "mlBfwLoad() may only be called once per handle");
            return ML_BFW_STATUS_INVALID_ARGUMENT;
        }
        handle->loadAttempted = true;
        if (!handle->configured) {
            setError(handle, "mlBfwConfigure() is required before mlBfwLoad()");
            return ML_BFW_STATUS_INVALID_ARGUMENT;
        }

        handle->loaded = false;
        ml_bfw::destroyModel(handle->model);
        handle->model = ml_bfw::createModel();
        if (!handle->model) {
            setError(handle, "failed to create ML-BFW model");
            return ML_BFW_STATUS_RUNTIME_ERROR;
        }

        auto failModel = [handle](const ml_bfw::ModelStatus status, const char* fallback) {
            setModelError(handle, fallback);
            ml_bfw::destroyModel(handle->model);
            handle->model = nullptr;
            return toRuntimeStatus(status);
        };
        auto failContract = [handle](const mlBfwStatus_t status, const char* message) {
            setError(handle, message);
            ml_bfw::destroyModel(handle->model);
            handle->model = nullptr;
            return status;
        };

        auto modelStatus = handle->model->configure(handle->config);
        if (modelStatus != ml_bfw::ModelStatus::kSuccess) {
            return failModel(modelStatus, "failed to configure ML-BFW model");
        }
        modelStatus = handle->model->initialize();
        if (modelStatus != ml_bfw::ModelStatus::kSuccess) {
            return failModel(modelStatus, "failed to initialize ML-BFW model");
        }
        CUcontext current = nullptr;
        const CUresult contextStatus = cuCtxGetCurrent(&current);
        if (contextStatus != CUDA_SUCCESS && contextStatus != CUDA_ERROR_NOT_INITIALIZED) {
            return failContract(ML_BFW_STATUS_CUDA_ERROR,
                                "failed to query the ML-BFW owner CUDA context");
        }
        // Asset-free contract tests use a fake model and need no CUDA context.
        // A production model that initialized CUDA resources always has one.
        handle->ownerContext = current;
        modelStatus = handle->model->getModelInfo(handle->info);
        if (modelStatus != ml_bfw::ModelStatus::kSuccess) {
            return failModel(modelStatus, "failed to query ML-BFW model info");
        }

        if (handle->info.abi_version != ML_BFW_MODEL_CONTRACT_VERSION
            || !modelContractIsCompatible(handle->info)) {
            return failContract(ML_BFW_STATUS_RUNTIME_ERROR,
                                "ML-BFW model self-description violates the contract");
        }
        if (handle->info.batch_capacity != handle->config.max_samples_capacity) {
            char message[160]{};
            std::snprintf(message,
                          sizeof(message),
                          "ML-BFW model reported batch capacity %u, but Aerial requested %u",
                          handle->info.batch_capacity,
                          handle->config.max_samples_capacity);
            return failContract(ML_BFW_STATUS_RUNTIME_ERROR, message);
        }
        if (handle->info.io_data_type != ML_BFW_MODEL_IO_DATA_TYPE) {
            return failContract(ML_BFW_STATUS_UNSUPPORTED,
                                "ML-BFW model I/O type is not CUPHY_C_32F");
        }

        handle->loaded = true;
        clearError(handle);
        return ML_BFW_STATUS_SUCCESS;
    });
}

extern "C" mlBfwStatus_t mlBfwGetModelInfo(mlBfwHandle handle,
                                                 mlBfwModelInfo* info)
{
    return guardApi(handle, [handle, info]() {
        if (!handle || !handle->loaded || !info) {
            setError(handle, "invalid ML-BFW model-info arguments");
            return ML_BFW_STATUS_INVALID_ARGUMENT;
        }
        *info = handle->info;
        clearError(handle);
        return ML_BFW_STATUS_SUCCESS;
    });
}

extern "C" mlBfwStatus_t mlBfwGetTopologies(mlBfwHandle handle,
                                                  mlBfwTopology* out,
                                                  uint32_t capacity,
                                                  uint32_t* count)
{
    return guardApi(handle, [handle, out, capacity, count]() {
        // Deliberately gated on `configured` and not on `loaded`, unlike
        // mlBfwGetModelInfo: the whole point of the query is to let a loader
        // decide which cells this handle can serve BEFORE it commits device
        // memory, and mlBfwLoad() is where that memory is committed.
        if (!handle || !handle->configured || !count) {
            setError(handle, "invalid ML-BFW topology-query arguments");
            return ML_BFW_STATUS_INVALID_ARGUMENT;
        }
        if (!handle->model) {
            handle->model = ml_bfw::createModel();
            if (!handle->model) {
                setError(handle, "failed to create ML-BFW model for topology query");
                return ML_BFW_STATUS_RUNTIME_ERROR;
            }
            const ml_bfw::ModelStatus configureStatus =
                handle->model->configure(handle->config);
            if (configureStatus != ml_bfw::ModelStatus::kSuccess) {
                setModelError(handle, "failed to configure ML-BFW topology query");
                ml_bfw::destroyModel(handle->model);
                handle->model = nullptr;
                return toRuntimeStatus(configureStatus);
            }
        }
        uint32_t reported = 0;
        const ml_bfw::ModelStatus status =
            handle->model->getTopologies(out, capacity, reported);
        *count = reported;
        if (status != ml_bfw::ModelStatus::kSuccess) {
            setModelError(handle, "ML-BFW topology query failed");
            return toRuntimeStatus(status);
        }
        clearError(handle);
        return ML_BFW_STATUS_SUCCESS;
    });
}

extern "C" mlBfwStatus_t mlBfwGetBuffers(mlBfwHandle handle,
                                               void** channel,
                                               void** snr,
                                               void** weights,
                                               uint32_t** entry_flags)
{
    return guardApi(handle, [handle, channel, snr, weights, entry_flags]() {
        if (!handle
            || !handle->loaded
            || !handle->model
            || !channel
            || !snr
            || !weights
            || !entry_flags) {
            setError(handle, "invalid ML-BFW window-buffer arguments");
            return ML_BFW_STATUS_INVALID_ARGUMENT;
        }

        cuComplex* modelChannel = nullptr;
        float* modelSnr = nullptr;
        cuComplex* modelWeights = nullptr;
        uint32_t* modelEntryFlags = nullptr;
        const auto modelStatus =
            handle->model->getBuffers(&modelChannel, &modelSnr, &modelWeights, &modelEntryFlags);
        if (modelStatus != ml_bfw::ModelStatus::kSuccess) {
            setModelError(handle, "ML-BFW window-buffer query failed");
            return toRuntimeStatus(modelStatus);
        }
        if (!modelChannel || !modelSnr || !modelWeights || !modelEntryFlags) {
            setError(handle, "ML-BFW model returned null window buffers");
            return ML_BFW_STATUS_RUNTIME_ERROR;
        }
        *channel = modelChannel;
        *snr = modelSnr;
        *weights = modelWeights;
        *entry_flags = modelEntryFlags;
        clearError(handle);
        return ML_BFW_STATUS_SUCCESS;
    });
}

extern "C" mlBfwStatus_t mlBfwBind(mlBfwHandle handle,
                                          const mlBfwBinding* binding,
                                          uint32_t* active_entries)
{
    return guardApi(handle, [handle, binding, active_entries]() {
        if (!handle || !handle->loaded || !handle->model || !binding || !active_entries
            || binding->struct_size != sizeof(mlBfwBinding)) {
            setError(handle, "invalid ML-BFW binding arguments");
            return ML_BFW_STATUS_INVALID_ARGUMENT;
        }
        const auto modelStatus = handle->model->bind(*binding, *active_entries);
        if (modelStatus != ml_bfw::ModelStatus::kSuccess) {
            setModelError(handle, "ML-BFW binding failed");
            return toRuntimeStatus(modelStatus);
        }
        clearError(handle);
        return ML_BFW_STATUS_SUCCESS;
    });
}

extern "C" mlBfwStatus_t mlBfwRun(mlBfwHandle handle,
                                        CUstream stream,
                                        uint32_t batch_size)
{
    return guardApi(handle, [handle, stream, batch_size]() {
        if (!handle || !handle->loaded || !handle->model) {
            setError(handle, "ML-BFW runtime is not loaded");
            return ML_BFW_STATUS_INVALID_ARGUMENT;
        }
        if (isDefaultCudaStream(stream)) {
            setError(handle, "ML-BFW requires an explicit non-default CUDA stream");
            return ML_BFW_STATUS_INVALID_ARGUMENT;
        }
        if (batch_size == 0 || batch_size > handle->info.batch_capacity) {
            setError(handle, "ML-BFW batch size out of range");
            return ML_BFW_STATUS_INVALID_ARGUMENT;
        }

        const auto modelStatus = handle->model->enqueue(stream, batch_size);
        if (modelStatus != ml_bfw::ModelStatus::kSuccess) {
            setModelError(handle, "ML-BFW model enqueue failed");
            return toRuntimeStatus(modelStatus);
        }
        clearError(handle);
        return ML_BFW_STATUS_SUCCESS;
    });
}

extern "C" const char* mlBfwGetLastError(mlBfwHandle handle)
{
    if (!handle) {
        return "invalid ML-BFW handle";
    }
    return handle->lastError.data();
}

extern "C" void mlBfwDestroy(mlBfwHandle handle)
{
    try {
        bool contextPushed = false;
        if (handle && handle->ownerContext) {
            if (cuCtxPushCurrent(handle->ownerContext) != CUDA_SUCCESS) {
                return;
            }
            contextPushed = true;
        }
        if (handle && handle->loaded) {
            static_cast<void>(cuCtxSynchronize());
        }
        delete handle;
        if (contextPushed) {
            CUcontext popped = nullptr;
            static_cast<void>(cuCtxPopCurrent(&popped));
        }
    } catch (...) {
    }
}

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

#ifndef ML_BFW_RUNTIME_H_INCLUDED_
#define ML_BFW_RUNTIME_H_INCLUDED_

#include <stdint.h>

#include <cuda.h>

#include "ml_bfw_model.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mlBfwHandle_t* mlBfwHandle;

typedef enum {
    ML_BFW_STATUS_SUCCESS = 0,
    ML_BFW_STATUS_INVALID_ARGUMENT = 1,
    ML_BFW_STATUS_CUDA_ERROR = 2,
    ML_BFW_STATUS_RUNTIME_ERROR = 3,
    ML_BFW_STATUS_MODEL_DATA_ERROR = 4,
    ML_BFW_STATUS_UNSUPPORTED = 5
} mlBfwStatus_t;

/**
 * Create an unloaded ML-BFW runtime handle.
 * @param[out] handle Receives the owned handle on success.
 * @return SUCCESS, INVALID_ARGUMENT, or RUNTIME_ERROR.
 */
mlBfwStatus_t mlBfwCreate(mlBfwHandle* handle);
/**
 * Apply static deployment configuration before loading.
 * @param[in,out] handle Runtime handle.
 * @param[in] config Static configuration to copy.
 * @return SUCCESS, INVALID_ARGUMENT, or RUNTIME_ERROR.
 */
mlBfwStatus_t mlBfwConfigure(mlBfwHandle handle,
                                   const mlBfwStaticConfig* config);
/**
 * Allocate and initialize the configured model.
 * @param[in,out] handle Configured runtime handle.
 * @return A mlBfwStatus_t describing success or the load failure.
 */
mlBfwStatus_t mlBfwLoad(mlBfwHandle handle);
/**
 * Query model metadata.
 * @param[in] handle Runtime handle.
 * @param[out] info Receives metadata.
 * @return SUCCESS, INVALID_ARGUMENT, or RUNTIME_ERROR.
 */
mlBfwStatus_t mlBfwGetModelInfo(mlBfwHandle handle,
                                      mlBfwModelInfo* info);

/**
 * Every topology this handle will route, after mlBfwConfigure().
 *
 * Pass `out` null to learn `*count`, then call again with room for it. This is
 * the v5 replacement for screening groups against mlBfwModelInfo's single
 * (n_ues, rank): those three fields still report the CONFIGURED point, which is
 * what a v4 caller screens against and therefore has to keep meaning what it
 * meant, but they no longer bound what mlBfwBind() accepts.
 *
 * Available before mlBfwLoad(), because a loader has to decide which cells it
 * can offer this handle before committing device memory to it.
 *
 * @param[in,out] handle Configured runtime handle.
 * @param[out] out Optional topology destination; null performs a size query.
 * @param[in] capacity Number of entries available at out.
 * @param[out] count Receives the required or written topology count.
 * @return A mlBfwStatus_t describing success or the query failure.
 */
mlBfwStatus_t mlBfwGetTopologies(mlBfwHandle handle,
                                       mlBfwTopology* out,
                                       uint32_t capacity,
                                       uint32_t* count);

/**
 * Return native model buffers for contract and numerical validation.
 * @param[in] handle Loaded runtime handle.
 * @param[out] channel Receives the channel buffer.
 * @param[out] snr Receives the SNR buffer.
 * @param[out] weights Receives the weight buffer.
 * @param[out] entry_flags Receives active-entry flags.
 * @return A mlBfwStatus_t describing success or the query failure.
 */
mlBfwStatus_t mlBfwGetBuffers(mlBfwHandle handle,
                                    void** channel,
                                    void** snr,
                                    void** weights,
                                    uint32_t** entry_flags);

/**
 * Bind the current slot to fixed model-owned descriptor storage.
 * No allocation, file I/O, synchronization, graph construction or CUDA work
 * occurs here. All active SNR values are validated as finite by the runtime.
 * @param[in,out] handle Loaded runtime handle.
 * @param[in] binding Per-slot descriptors borrowed for this invocation.
 * @param[out] active_entries Receives the active batch-entry count.
 * @return A mlBfwStatus_t describing success or the bind failure.
 */
mlBfwStatus_t mlBfwBind(mlBfwHandle handle,
                              const mlBfwBinding* binding,
                              uint32_t* active_entries);

/**
 * Enqueue input adaptation, the FP32 core, and BFP9 output adaptation.
 * @param[in,out] handle Bound runtime handle.
 * @param[in] stream Caller-owned explicit CUDA stream.
 * @param[in] batch_size Fixed model batch size.
 * @return A mlBfwStatus_t describing success or the enqueue failure.
 */
mlBfwStatus_t mlBfwRun(mlBfwHandle handle,
                             CUstream stream,
                             uint32_t batch_size);

/**
 * Return the latest handle-local diagnostic.
 * @param[in] handle Runtime handle, or null.
 * @return Null-terminated diagnostic text with handle-lifetime storage.
 */
const char* mlBfwGetLastError(mlBfwHandle handle);
/**
 * Destroy a runtime handle and its owned model resources.
 * @param[in,out] handle Handle to destroy; null is accepted.
 */
void mlBfwDestroy(mlBfwHandle handle);

#ifdef __cplusplus
}
#endif

#endif // ML_BFW_RUNTIME_H_INCLUDED_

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

#ifndef MLBASED_RUNTIME_H
#define MLBASED_RUNTIME_H

#include <stdint.h>

#include <cuda_runtime_api.h>

#include "ml_chest_model.h"

/* dlsym names of the runtime C ABI (stringified suffix). */
#define MLBASED_RUNTIME_SYMBOL(suffix) "mlbased" #suffix

#ifdef __cplusplus
extern "C" {
#endif

/** Opaque handle owned by the ML-based ChEst runtime. */
typedef struct mlbasedHandle_t* mlbasedHandle;

/**
 * Status values returned by the runtime ABI consumed by Aerial SDK.
 *
 * The model implements mlbased::IModel from ml_chest_model.h behind a shared library
 * exporting the C functions below. Aerial loads the YAML-selected library at
 * runtime; C++ model types must not cross this ABI boundary.
 */
typedef enum {
    MLBASED_STATUS_SUCCESS = 0,          ///< Operation completed successfully.
    MLBASED_STATUS_INVALID_ARGUMENT = 1, ///< A required argument or state is invalid.
    MLBASED_STATUS_MODEL_DATA_ERROR = 2, ///< Compiled model data could not be initialized.
    MLBASED_STATUS_CUDA_ERROR = 3,       ///< A CUDA operation failed.
    MLBASED_STATUS_RUNTIME_ERROR = 4,    ///< Model initialization or execution failed.
    MLBASED_STATUS_UNSUPPORTED = 5       ///< The requested shape or configuration is unsupported.
} mlbasedStatus_t;

/* mlbasedModelInfo, mlbasedStaticConfig, and the native window buffer layout are
 * defined by the model contract in ml_chest_model.h; this header only adds the C
 * entry points that carry them across the dlopen boundary. One library owns
 * one model, one shared weight set, and four independent plan workspaces. */

/**
 * Create an unloaded runtime handle.
 * @param handle receives a new runtime-owned handle
 * @return MLBASED_STATUS_SUCCESS, MLBASED_STATUS_INVALID_ARGUMENT, or MLBASED_STATUS_RUNTIME_ERROR
 */
mlbasedStatus_t mlbasedCreate(mlbasedHandle* handle);

/**
 * Apply the static model configuration. REQUIRED before mlbasedLoad().
 *
 * Multiplexing metadata stays within the cuPHY integration; the model has no
 * multiplexing one-hot channels. The pre-release static field is reserved and
 * must contain a valid enum value. Calling mlbasedLoad() on
 * an unconfigured handle returns MLBASED_STATUS_INVALID_ARGUMENT.
 * @param handle handle returned by mlbasedCreate()
 * @param config static configuration; struct_size must be
 * >= sizeof(mlbasedStaticConfig), multiplexing_mode a mlbasedMultiplexingMode_t,
 * and max_samples_capacity the caller's non-zero slot capacity
 * @return MLBASED_STATUS_SUCCESS, MLBASED_STATUS_INVALID_ARGUMENT, or
 * MLBASED_STATUS_RUNTIME_ERROR
 */
mlbasedStatus_t mlbasedConfigure(mlbasedHandle handle,
                           const mlbasedStaticConfig* config);

/**
 * Initialize the compiled model, its window buffers, and model-owned
 * execution resources.
 *
 * The in-tree model embeds params.bin, params.idx and hc_numerics.json at build
 * time. Loading performs file I/O: it stages and reads the pack in a private
 * directory under /dev/shm, trying /tmp if directory creation fails. The chosen
 * location must be writable with space for the pack; staged files are removed
 * when initialization returns. No external pack is required by default.
 * The developer override ML_CHEST_PARAMS reads an existing parameter directory
 * instead (the shipped index schema and clamp recipe are required). Weight-file
 * I/O is initialization-only, not part of mlbasedRun(). This function may be
 * called only once per handle. A failed call consumes that handle's load attempt;
 * create a new handle to retry.
 * @param handle configured handle (see mlbasedConfigure())
 * @param stream caller-owned, explicit non-default stream used for model
 * initialization and subsequent execution/graph capture
 * @return MLBASED_STATUS_SUCCESS, MLBASED_STATUS_INVALID_ARGUMENT,
 * MLBASED_STATUS_MODEL_DATA_ERROR, MLBASED_STATUS_CUDA_ERROR,
 * MLBASED_STATUS_RUNTIME_ERROR, or MLBASED_STATUS_UNSUPPORTED
 */
mlbasedStatus_t mlbasedLoad(mlbasedHandle handle, cudaStream_t stream);

/**
 * Query the loaded runtime contract: version, ordered frequency plans, maximum
 * window shape, allocated batch capacity, and I/O element type.
 * @param handle loaded runtime handle
 * @param info receives a copy of the runtime metadata
 * @return MLBASED_STATUS_SUCCESS or MLBASED_STATUS_INVALID_ARGUMENT
 */
mlbasedStatus_t mlbasedGetModelInfo(mlbasedHandle handle,
                              mlbasedModelInfo* info);

/**
 * Expose one plan's native FP16 window buffers (model-owned device memory;
 * pointers fixed for the handle's lifetime — CUDA-graph capture bakes them
 * into the recorded window). Layouts are specified in ml_chest_model.h.
 * @param handle loaded runtime handle
 * @param plan_index index in mlbasedModelInfo::plans
 * @param input receives the native FP16 input buffer
 * @param output receives the native FP16 output buffer (pilot resolution)
 * @param entry_flags receives the window's per-entry flag array (MLBASED_ENTRY_*)
 * @return MLBASED_STATUS_SUCCESS, MLBASED_STATUS_INVALID_ARGUMENT,
 * MLBASED_STATUS_CUDA_ERROR, MLBASED_STATUS_RUNTIME_ERROR,
 * MLBASED_STATUS_MODEL_DATA_ERROR, or MLBASED_STATUS_UNSUPPORTED
 */
mlbasedStatus_t mlbasedGetBuffers(mlbasedHandle handle,
                            uint32_t plan_index,
                            void** input,
                            void** output,
                            uint32_t** entry_flags);

/**
 * Optional: query one plan's wrapper hints (see mlbasedWrapperHints in ml_chest_model.h). A runtime
 * that does not export this symbol, or a model that does not override the hints, uses the plain contract.
 * @param[in] handle Loaded runtime handle.
 * @param[in] plan_index Index in mlbasedModelInfo::plans.
 * @param[in,out] hints Receives the hints; hints->struct_size must be >= sizeof(mlbasedWrapperHints).
 * @return MLBASED_STATUS_SUCCESS, MLBASED_STATUS_INVALID_ARGUMENT,
 * MLBASED_STATUS_CUDA_ERROR, MLBASED_STATUS_RUNTIME_ERROR,
 * MLBASED_STATUS_MODEL_DATA_ERROR, or MLBASED_STATUS_UNSUPPORTED.
 */
mlbasedStatus_t mlbasedGetWrapperHints(mlbasedHandle handle,
                                 uint32_t plan_index,
                                 mlbasedWrapperHints* hints);

/**
 * Enqueue one window of inference.
 *
 * The model reads the window's native input buffer and entry flags and writes
 * the plan's native output buffer (all exposed via mlbasedGetBuffers()); all
 * work is enqueued on stream with no host synchronization.
 *
 * CUDA-graph capture rules: Aerial captures one mlbasedRun() for each plan at
 * batch_size == batch_capacity, then inserts the captures as independent
 * graph branches. Per-slot sample variation reaches each plan through the
 * buffer/flag contents the integration wrapper wrote. Entries
 * flagged MLBASED_ENTRY_INACTIVE are never scattered by the wrapper, and their
 * outputs are unspecified. The in-tree model skips wholly inactive work groups
 * and excludes inactive bands from its G4 worklist; mixed packed groups can
 * still share computation. Empty graph branches retain launch, flag-check and
 * planning overhead rather than replaying at zero cost.
 *
 * @param handle loaded runtime handle
 * @param stream caller-owned explicit CUDA stream used for all model work;
 * NULL, cudaStreamLegacy, and cudaStreamPerThread are rejected
 * @param plan_index index in mlbasedModelInfo::plans
 * @param batch_size entries in this invocation, in [1, batch_capacity];
 * Aerial passes the true active count in stream mode and batch_capacity when
 * capturing CUDA graphs
 * @return MLBASED_STATUS_SUCCESS, MLBASED_STATUS_INVALID_ARGUMENT,
 * MLBASED_STATUS_CUDA_ERROR, MLBASED_STATUS_RUNTIME_ERROR,
 * MLBASED_STATUS_MODEL_DATA_ERROR, or MLBASED_STATUS_UNSUPPORTED
 */
mlbasedStatus_t mlbasedRun(mlbasedHandle handle,
                     cudaStream_t stream,
                     uint32_t plan_index,
                     uint32_t batch_size);

/**
 * Return the most recent handle-specific error message.
 * @param handle runtime handle, or NULL
 * @return Runtime-owned null-terminated message valid until the next call on the handle
 */
const char* mlbasedGetLastError(mlbasedHandle handle);

/**
 * Release the runtime handle and all model-owned resources. If the handle is
 * loaded, this synchronizes the current CUDA context before freeing device
 * allocations; the handle's owning context must be current on the calling thread.
 * @param handle runtime handle; NULL is permitted
 */
void mlbasedDestroy(mlbasedHandle handle);

#ifdef __cplusplus
}
#endif


#endif // MLBASED_RUNTIME_H

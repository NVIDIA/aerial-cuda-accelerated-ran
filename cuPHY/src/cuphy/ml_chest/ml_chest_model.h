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

#ifndef MLBASED_MODEL_H
#define MLBASED_MODEL_H

#include <stdint.h>

#include <cuda_runtime_api.h>

/*
 * One-symbol ML-based ChEst contract. Each sample is one UE-group layer at one
 * DMRS occasion. Native input and output are FP16 [B][F][8], with planar
 * Re(ant0..3), Im(ant0..3) channels and no multiplexing one-hot channels.
 * Four frequency plans share weights and own independent mutable buffers.
 * The wrapper handles normalization, padding, interpolation and cuPHY tensors.
 * Early HARQ consumes only the ready first-occasion samples.
 */

// Pre-release generic ABI v5 replaces the retired two-symbol ABI v4.
#define MLBASED_MODEL_CONTRACT_VERSION 5
#define MLBASED_MODEL_PLAN_COUNT       4u

#define MLBASED_MODEL_N_SYMS          1u  /**< DMRS-symbol planes in model input/output. */
#define MLBASED_MODEL_SIGNAL_CHANNELS 8u  /**< Planar Re(ant0..3), Im(ant0..3). */
#define MLBASED_MODEL_INPUT_CHANNELS  8u  /**< Signal channels only; no one-hot channels. */
#define MLBASED_MODEL_IO_DATA_TYPE    2u  /**< CUPHY_R_16F / CUDA_R_16F numeric value. */

/** Per-entry flags: activity only (multiplexing mode is not conveyed to the model). */
#define MLBASED_ENTRY_INACTIVE 0u /**< No sample; output row unspecified; input row must not leak into ACTIVE entries. */
#define MLBASED_ENTRY_ACTIVE   1u /**< Active sample. */

/** Integration-side pilot-padding mode; not encoded in the model input. */
typedef enum {
    MLBASED_MUX_CDM = 0,
    MLBASED_MUX_FDM = 1
} mlbasedMultiplexingMode_t;

typedef struct {
    uint32_t struct_size;          /**< sizeof(mlbasedStaticConfig). */
    uint32_t multiplexing_mode;    /**< Reserved, ignored (no one-hot input). */
    uint32_t max_samples_capacity; /**< Execution capacity B in single-symbol samples. */
} mlbasedStaticConfig;

typedef struct {
    uint32_t max_prb;          /**< Largest allocation covered by this plan. */
    uint32_t frequency_extent; /**< Native frequency rows F of this plan. */
} mlbasedPlanInfo;

typedef struct {
    uint32_t abi_version;      /**< MLBASED_MODEL_CONTRACT_VERSION. */
    uint32_t n_syms;           /**< Time extent T; must equal MLBASED_MODEL_N_SYMS (1). */
    uint32_t max_prb;          /**< Largest PRB allocation (final plan). */
    uint32_t frequency_extent; /**< Native rows F of the final plan; >= max_prb*6, even difference. */
    uint32_t batch_capacity;   /**< Allocated B; equals max_samples_capacity. */
    uint32_t io_data_type;     /**< MLBASED_MODEL_IO_DATA_TYPE. */
    uint32_t plan_count;       /**< MLBASED_MODEL_PLAN_COUNT. */
    mlbasedPlanInfo plans[MLBASED_MODEL_PLAN_COUNT]; /**< Ascending plans. */
} mlbasedModelInfo;

/**
 * Optional per-plan wrapper hints (mlbasedGetWrapperHints). A model that needs more than the plain
 * [B][F][8] window from the wrapper describes it here; the default (all zero / NULL) is the plain contract.
 */
typedef struct {
    uint32_t struct_size;      //!< sizeof(mlbasedWrapperHints).
    uint32_t norm_over_window; /*!< 1: RMS normalization covers all F rows, including the selected CDM edge-pair or
                                    FDM/SIMO single-edge replication, instead of the real pilot rows only. */
    uint32_t band_only_output; /*!< 1: the model writes only the band rows [start, start + n_pilot_sc) of the output of ACTIVE
                                    entries (other rows unspecified); the wrapper then clamps its x2 interpolation stencil at
                                    the band ends instead of reading the pad rows. */
    void*    key_mask;         /*!< Device int2 [B] = {vlo, vhi} (first / last valid key row of the plan window, window
                                    rows) the wrapper writes for every ACTIVE entry; NULL = the model has no key mask.
                                    vlo = start + 1, vhi = start + n_pilot_sc - 2; a 6-pilot sample has the empty
                                    mask {F, -1}. */
} mlbasedWrapperHints;

/*
 * NATIVE WINDOW BUFFERS (model-owned, one set per plan, fixed for the model's lifetime):
 *   input  : FP16 [B][F][8]   normalized signal channels; INACTIVE rows unspecified
 *   output : FP16 [B][F][8]   pilot-resolution estimate at the same sample offset
 *   flags  : uint32 [B]       MLBASED_ENTRY_*
 * Element (b, f, c) of input is at ((size_t)b * F + f) * 8 + c; of output at
 * the same offset formula (both are 8 channels wide).
 * Sample placement is PRB-aligned and may have unequal left/right padding.
 * With band_only_output, only active sample-band rows are initialized; pad rows
 * are unspecified and wrapper-out clamps interpolation to the sample band.
 * Output base pointers MUST be aligned to at least 16 bytes: wrapper-out uses
 * aligned 16-byte vector loads for each FP16 [8] token. Every row and entry
 * preserves this alignment because its byte stride is a multiple of 16.
 * The adapter rejects nonconforming runtime output buffers before warmup.
 *
 * CUDA-GRAPH RULES: enqueue() only enqueues on the given stream; no host sync/copy/alloc/
 * branching on device data; captured at batchSize == batch_capacity.
 *
 * INACTIVE ENTRIES: the wrapper packs active entries into the lowest indices
 * and never reads the output rows of INACTIVE entries. A model MAY skip INACTIVE entries (the
 * dummy does) but is not required to: a model that computes every entry below batchSize (the
 * mx2c chain) leaves their output rows unspecified. Requirements for every model: (a) the
 * input rows of INACTIVE entries are unspecified (possibly NaN/Inf) and must not affect the
 * output of any ACTIVE entry, i.e. entries are independent; (b) ACTIVE entries are never
 * written other than by their own result. In stream mode batchSize is the active count, so
 * compute scales with it; in graph mode it is batch_capacity.
 */

#ifdef __cplusplus

#include <cuda_fp16.h>

namespace mlbased {

enum class ModelStatus : uint32_t {
    kSuccess = 0,
    kInvalidArgument = 1,
    kCudaError = 2,
    kRuntimeError = 3,
    kModelDataError = 4,
    kUnsupported = 5
};

/** One-symbol model implementation contract. */
class IModel {
public:
    IModel() = default;
    virtual ~IModel() = default;
    IModel(const IModel&) = delete;
    IModel& operator=(const IModel&) = delete;
    IModel(IModel&&) = delete;
    IModel& operator=(IModel&&) = delete;

    /** Apply static config; called once before initialize(). */
    [[nodiscard]] virtual ModelStatus configure(const mlbasedStaticConfig& config) noexcept = 0;
    /** Allocate window buffers/weights; stream is explicit, non-default. */
    [[nodiscard]] virtual ModelStatus initialize(cudaStream_t stream) noexcept = 0;
    /** Self-describe; valid after initialize(). */
    [[nodiscard]] virtual ModelStatus getModelInfo(mlbasedModelInfo& info) const noexcept = 0;
    /** Expose plan buffers (device pointers, fixed for the lifetime). */
    [[nodiscard]] virtual ModelStatus getBuffers(uint32_t planIndex,
                                                 __half** input,
                                                 __half** output,
                                                 uint32_t** entryFlags) noexcept = 0;
    /** Enqueue one window of inference on stream; batchSize in [1, batch_capacity]. */
    [[nodiscard]] virtual ModelStatus enqueue(cudaStream_t stream,
                                              uint32_t planIndex,
                                              uint32_t batchSize) noexcept = 0;
    /**
     * Query optional wrapper hints of one plan after initialize().
     * The default implementation returns the plain contract (zero hints).
     * @param[in] planIndex Plan index in mlbasedModelInfo::plans.
     * @param[out] hints Receives the wrapper hints, including struct_size.
     * @return kSuccess on success. Overrides may return kInvalidArgument, kCudaError,
     * kRuntimeError, kModelDataError, or kUnsupported when the query cannot be fulfilled.
     */
    [[nodiscard]] virtual ModelStatus getWrapperHints(uint32_t planIndex, mlbasedWrapperHints& hints) noexcept
    {
        static_cast<void>(planIndex);
        hints = {};
        hints.struct_size = sizeof(hints);
        return ModelStatus::kSuccess;
    }
    [[nodiscard]] virtual const char* getLastError() const noexcept = 0;
};

[[nodiscard]] IModel* createModel() noexcept;
void destroyModel(IModel* model) noexcept;

} // namespace mlbased

#endif // __cplusplus

#endif // MLBASED_MODEL_H

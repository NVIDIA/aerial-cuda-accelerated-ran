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

#ifndef ML_BFW_BODY_H
#define ML_BFW_BODY_H

/*
 * The M3 conv_h transformer body, wrapped for the deployed runtime.
 *
 * This is cuPHY's replacement for the checkpoint's pg_body_m3.cu, not a copy of
 * it. The two differ in exactly the places a dlopen'd gNB library cannot follow
 * a benchmark harness:
 *
 *   weights   the harness reads one .bin per tensor from a directory; this one
 *             binds the embedded blob, because the runtime performs no file I/O.
 *   failure   the harness aborts on an unsupported bucket or a failed alloc;
 *             this one returns nullptr, because killing the cuPHY process is
 *             not an acceptable way to report a load error.
 *   tuning    the harness calls M3BodyPipeline::read_env(), which lets ~50
 *             ML_* environment variables re-select kernels; this one never
 *             does, so a cell's numerics cannot depend on the environment of
 *             whoever started the process. The configuration below is fixed at
 *             the one the Gate-1 L2 parity and Gate-2 KPI were measured at.
 *
 * Everything else -- the kernels, the flags, the packing -- is the champion's.
 */

#include "device_policy.h"

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>

namespace ml_bfw { class WeightPack; }

namespace ml_bfw::body {

/**
 * Tokens the body's canvas spends per UE, identical at every config point.
 *
 * Exposed because the model has to size an active token count from a UE count
 * without including the body's template headers. ml_bfw_body.cu static_asserts
 * it against every compiled config's kTPerUe, so this is a checked restatement
 * rather than a second source of truth.
 */
constexpr int kTokensPerUe = 2;

/** Opaque body instance. Owns its intermediates and its weights. */
struct Handle;

/**
 * Create a body for one compiled config point and one fill variant, with
 * intermediates sized for `batch` samples.
 *
 * `nUePoint` is the config point, and it is the point the body RUNS -- never
 * something derived from a UE count. The reason is that something outside the
 * body fixes the per-UE stride of the buffers they share: the S0/T0 pad and the
 * SNR array are strided by the point's compile-time UE count, and the physics
 * kernels read that same pad at the UE count they resolve from (K, rank), which
 * cannot bend. So a 12-UE topology runs the 16-UE point with four slots masked;
 * running the 12-UE point instead would be correct for sample 0 and wrong for
 * every sample after, with no error anywhere.
 *
 * nUePoint must therefore be bucket / rank, which makes 4, 8 and 16 the only
 * reachable points -- bucket is 16 or 32 and rank is 1, 2 or 4, and rank 1 never
 * leaves bucket 16 because nUe <= 16 caps K there.
 *
 * `masked` picks the variant, and the variant is the thing that has to be fixed
 * at construction while the topology does not. A masked body moves onto the
 * padded canvas for allocation, while the active token count remains a runtime
 * input. One masked instance serves every sub-bucket UE count on its config
 * point, and setPoint() selects the fused attention/mu path when its dispatch
 * conditions permit. Other launches retain the unfused masked fallback.
 *
 * Pass masked = false for a topology that fills its canvas exactly; that
 * instance keeps the fully fused codegen and is the one every shipped point
 * runs on.
 *
 * `featurePacking` is the compile-time PD specialization selected for this
 * handle. A rank-4-capable library keeps PD=2 handles for rank 1/2 beside PD=4
 * handles for rank 3/4, so widening the served rank does not regress the
 * already-qualified packed rank-2 body.
 *
 * @param[in] nUePoint Compiled UE-count point selected for this body.
 * @param[in] masked Whether to construct the runtime-masked body variant.
 * @param[in] batch Maximum sample capacity used to size intermediates.
 * @param[in] featurePacking Per-UE feature packing width compiled into the body.
 * @param[in] devicePolicy Device policy queried by the model before allocation.
 * @return nullptr when nUePoint is not one of the compiled points 4, 8, 16,
 *         featurePacking is not compiled by this build, batch is not positive,
 *         or the body's device allocations fail. Never throws, never aborts.
 */
[[nodiscard]] Handle* create(int nUePoint, bool masked, int batch,
                             int featurePacking, const device_policy::Policy& devicePolicy) noexcept;

/**
 * Point the body at one topology. Call before each launch sequence.
 *
 * Everything here is per-launch because a body is shared across every topology
 * that lands on its (config point, variant) pair, and those differ in all four:
 * 1x1 and 15x1 and 9x2 all run the masked 16-UE point, at three different K and
 * two different ranks.
 *
 * `k` is the channel's stream count, which is the point's BUCKET rather than its
 * true K -- the channel is padded up to the bucket and the body reads the
 * padding as zero columns.
 *
 * `nAct` is the active token count, `nUe * kTokensPerUe`, or 0 when the topology
 * fills the canvas. It must be 0 on an unmasked body and in (0, kNActive) on a
 * masked one, which is exactly the split create() latched the flags for.
 *
 * `rank` is the layout rank this launch will run, which is NOT the
 * build's feature packing PD. PD is compile-time and bounds the rank; the rank
 * decides whether the aux epilogue emits the packed (S, T) layout that arms the
 * aux-feats fold, and only rank 2 on a PD-2 build does. A PD-2 build asked for
 * rank 1 has to leave that fold off, and only this argument can tell it so.
 * `mixedOffsets` also leaves the fold off: mixed aux is DMAX4 and its 64-value
 * feature row cannot be written into a PD-2 body's 29-column packed row.
 *
 * `nActPerSample` makes the count vary WITHIN the launch, read as
 * `nActPerSample[sample * nActStride]` bytes into the array, and null keeps the
 * uniform `nAct` for every sample. It is what lets one region of the window hold
 * several UE counts: the count reaches only a comparison bound in the two masked
 * kernels, so it can differ per sample, while everything shaped by the topology
 * -- the canvas, the buffers, the kernel set -- is shared and must not. `nAct`
 * remains the WIDEST count the array holds, because that is what selects the
 * variant and bounds the canvas.
 *
 * The byte stride exists so the array can be a field of a per-sample record the
 * caller already stages, rather than a second buffer carrying the same facts.
 *
 * @param[in,out] handle Body whose runtime point is selected.
 * @param[in] batch Active sample count.
 * @param[in] k Stream-bucket width.
 * @param[in] nAct Widest active token count.
 * @param[in] rank Layout rank selected for this launch.
 * @param[in] mixedOffsets Whether the launch uses per-sample mixed-rank offsets.
 * @param[in] nActPerSample Optional per-sample active token counts.
 * @param[in] nActStride Byte stride between per-sample active token counts.
 * @return false when rank is outside this handle's compile-time PD, when batch
 *         exceeds the allocated capacity, when nAct contradicts the variant,
 *         or when a per-sample array is given to an unmasked body or with a
 *         non-positive stride. The body is left untouched, so a refused call
 *         cannot half-apply.
 */
[[nodiscard]] bool setPoint(Handle* handle, int batch, int k, int nAct, int rank,
                            bool mixedOffsets,
                            const uint8_t* nActPerSample = nullptr,
                            int nActStride = 0) noexcept;

/// Selected Body/embedding paths for the current point; queried only for capture diagnostics.
struct FusionStatus final
{
    int bodySignature{}; //!< Selected full-body fusion signature; zero means staged execution.
    bool embedding{}; //!< Whether embedding also produces invariant features.
    const char* bodyReason{}; //!< Diagnostic reason for Body fusion eligibility or fallback.
};

/** @return Actual dispatch eligibility after setting the point, inputs and arithmetic policy. */
[[nodiscard]] FusionStatus fusionStatus(const Handle* handle) noexcept;

/** Replace the zero-initialized weights with the embedded pack's FP16 tensors. */
[[nodiscard]] bool loadWeights(Handle* handle,
                               const WeightPack& pack,
                               CUstream stream,
                               std::string& missingName) noexcept;

/**
 * Point the body at its slice of the shared H_n / S0 / T0 / SNR / offset buffers.
 *
 * `offStride` is the row stride into `offsets`, in ints: 0 when a single
 * [nUe+1] rank layout describes every entry, nUe+1 when `offsets` is a per-entry
 * [batch][nUe+1] table and the batch may mix rank layouts.
 * Optional rawRanks/stride enable the output-projection dead-lane epilogue.
 * Call maskDeadLanes with the same descriptor afterward; it remains the fallback
 * for launch shapes where that epilogue cannot be selected.
 *
 * @param[in,out] handle Body whose inputs are updated.
 * @param[in] channelNorm Normalized channel buffer.
 * @param[in] s0 Initial S tensor.
 * @param[in] t0 Initial T tensor.
 * @param[in] snr Per-UE SNR tensor.
 * @param[in] offsets Per-UE stream offsets.
 * @param[in] offStride Offset-row stride in integers.
 * @param[in] rawRanks Optional per-sample UE ranks for output S/T masking.
 * @param[in] rawRankStride Byte stride between raw rank descriptor rows.
 */
void setInputs(Handle* handle,
               const float* channelNorm,
               const float* s0,
               const float* t0,
               const float* snr,
               const int* offsets,
               int offStride = 0,
               const uint8_t* rawRanks = nullptr,
               int rawRankStride = 0) noexcept;

/** Largest batch this body's intermediates were allocated for. */
[[nodiscard]] int capacity(const Handle* handle) noexcept;

/**
 * Declare whether this body's decode tail sits on an exposed critical path.
 *
 * A body that owns the whole window is exposed: nothing else runs while its
 * output and mu heads do, so folding them into the attention epilogue removes a
 * real bubble. A body that owns one subset of a split is not: its decode already
 * overlaps a sibling subset's physics, and folding there only lengthens that
 * subset's own critical path. Default is exposed, so this is called only for
 * split subsets.
 */
void setExposed(Handle* handle, bool exposed) noexcept;
/**
 * Declare immutable owner capacity before graph capture.
 * @param[in,out] handle Valid body handle.
 * @param[in] capacity Whole-model sample capacity, independent of subset allocation.
 */
void setModelCapacity(Handle* handle, int capacity) noexcept;
/**
 * Pin whole-window numerical policy without changing subset storage/extents.
 * Call before setPoint() and graph capture.
 * @param[in,out] handle Valid body handle.
 * @param[in] referenceBatch Zero resets the policy; otherwise must match the declared
 * owner capacity (137, 411 or 822) and cover the allocated subset.
 * @param[in] referenceExposed Whether the reference tail is exposed; ignored on reset.
 * @return True on reset or an accepted masked-canvas override; false leaves the
 * existing policy unchanged for unsupported canvases or inconsistent extents.
 */
[[nodiscard]] bool setArithmeticPolicy(Handle* handle, int referenceBatch,
                                       bool referenceExposed) noexcept;

/** Stage-invariant channel embedding H_emb. Once per inference, before the stages. */
void hembed(Handle* handle, cudaStream_t stream) noexcept;

/** Stage-invariant le0 column partial. After hembed, on the same branch. */
void le0Inv(Handle* handle, cudaStream_t stream) noexcept;

/** One WMMSE stage. `stage` selects FiLM produce (0) versus cache-consume (>0). */
void run(Handle* handle, cudaStream_t stream, int stage) noexcept;

/**
 * Zero the body's S/T perturbation on the stream slots inside each UE's block
 * that carry no stream. Call after run() and before the physics that reads it.
 *
 * Needed only where the layout rank exceeds some UE's own -- rank 3 on the
 * 4-wide block, or any non-uniform group.
 *
 * The live rank is read PER UE and per sample, out of `ueRanks` at
 * `ueRanks[sample * strideBytes + ue]`, because the ranks inside one group need
 * not agree and two groups sharing a region need not have the same pattern. The
 * stride is in bytes so the caller can point this straight at a field of its own
 * per-sample descriptors instead of packing a copy. Every slot the body has a UE
 * for must be readable, including the ones above the group's UE count; give
 * those the block width and they are left alone.
 *
 * The body emits a perturbation for every slot it has a token for, including
 * ones that carry nothing, and for a WHOLLY padded UE that is harmless: T is
 * block diagonal, so the padded block's V column contracts against that same
 * block's channel columns, which are all zero. A partially live block does not
 * get that for free -- three of its four channel columns are real -- so the
 * perturbation on the dead lane reaches V, and from there the Frobenius norm
 * that scales every live stream and the next stage's R, which sums over all K
 * columns. Zeroing it here restores the structural discard exactly: aux already
 * returns a block-diagonal S/T with a zero dead lane, so with the perturbation
 * gone the dead column of T is zero and the dead column of V_un is zero with it.
 *
 * @return false when `ueRanks` is null or the stride is not positive, which is a
 *         caller error rather than a shape this can absorb.
 */
[[nodiscard]] bool maskDeadLanes(Handle* handle, const uint8_t* ueRanks, int strideBytes,
                                 cudaStream_t stream) noexcept;

/** Body output: the S/T perturbation, [batch, nUe, kNPerUeOut]. */
[[nodiscard]] const __half* raw(const Handle* handle) noexcept;
/** Body output: the relative mu, [batch, 1]. */
[[nodiscard]] const __half* mu(const Handle* handle) noexcept;

/**
 * Destination for the le0 variant-feature fusion, or nullptr when the body
 * extracts those features itself. Passed to pg::aux_pad, which already holds
 * each UE's D x D (S,T) and can write it straight into the body's buffer.
 */
[[nodiscard]] __half* auxFeats(const Handle* handle) noexcept;
/** Per-UE row stride pg::aux_pad must use when writing auxFeats(). */
[[nodiscard]] int auxFeatStride(const Handle* handle) noexcept;

/**
 * Destroy a persistent model body.
 * @param[in,out] handle Body to destroy; nullptr is accepted.
 */
void destroy(Handle* handle) noexcept;

} // namespace ml_bfw::body

#endif // ML_BFW_BODY_H

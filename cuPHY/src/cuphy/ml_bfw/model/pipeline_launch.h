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

// Shared launch decls for the physics-pipeline CUDA-graph probe.
//
// Each pg::* launcher wraps ONE production physics kernel (rZF / WMMSE aux /
// Woodbury V-solve) at its production default config (K16/K32, staged/no-stage,
// wpb/spb) so the probe replays the real per-kernel duration + launch pattern.
// Every launcher lives in its OWN translation unit (pg_rzf.cu / pg_aux.cu /
// pg_phys.cu) because the three physics headers each define the same
// ml_bfw_1::layers complex helpers -> combining them in one TU would redefine them.
// The probe main (pipeline_graph.cu) sees only these decls (no kernel headers).
#ifndef CUPHY_ML_BFW_MODEL_PIPELINE_LAUNCH_H_INCLUDED_
#define CUPHY_ML_BFW_MODEL_PIPELINE_LAUNCH_H_INCLUDED_
#include "common.hpp"
#include "device_policy.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ml_bfw { struct AdaptEntry; }

namespace pg {

/// Select reconstruction tuning only after the caller qualifies the full window.
enum class ReconstructionPolicy { General, QualifiedSingleCell };

/**
 * Preload mixed AUX canvases and compiled rank-four variants before bind/run.
 * @param[in] maxBucket Largest supported stream bucket, either 16 or 32.
 * @return True when all required function handles are resolved and loaded.
 * Requires the caller's current CUDA context; does not consume buffers or streams.
 */
[[nodiscard]] bool preload_aux(int maxBucket) noexcept;

/**
 * Preload single-cell scalar and wide rank-two Physics in the current context.
 * Includes the K32 mixed N16 variant reachable by rank-two collapsed canvases.
 * Does not allocate buffers, create streams or enqueue work.
 * @param[in] maxBucket Largest supported stream bucket, 16 or 32.
 * @return True when all required function handles are resolved and loaded.
 */
[[nodiscard]] bool preload_phys_single_cell(int maxBucket) noexcept;

/**
 * Preload paired scalar Physics and mixed-layout BFP9 epilogues.
 * @param[in] maxBucket Largest supported stream bucket, 16 or 32.
 * @return True when every required function has been resolved and loaded.
 * Requires the caller's current CUDA context; borrows no buffers or streams
 * and enqueues no GPU work. Call before bind/capture/run.
 */
[[nodiscard]] bool preload_phys_scalar(int maxBucket) noexcept;

/** Channel Gram: Q[b,a,c] = sum_n H[b,n,a] conj(H[b,n,c])  (K x K Hermitian, per
// sample). This is the H-only outer product that rZF's A-build and every
// Woodbury Q-build form INTERNALLY and IDENTICALLY (H is written once at init and
// read-only thereafter). Computing it ONCE in a dedicated grid-filling pass -- one
// thread per output element, so the whole grid is saturated and the O(N) global-
// load latency is hidden by occupancy -- lets the low-occupancy solvers (Woodbury
// ~19%, rZF ~44%) consume it with a cheap coalesced K*K read instead of each
// rebuilding it with an O(N*K^2) latency-bound reduction they cannot hide. This is
// within-inference common-subexpression elimination: every timed iteration still
// forms the Gram once for its own H, so it removes redundant recompute, not
// required compute. Bit-exact (same c_mul_conjb, same n=0..N-1 order as the
// in-kernel builds). Grid-filling launcher lives in pg_rzf.cu.
 * @param[in] K Stream count.
 * @param[in] H FP32 complex channel input.
 * @param[out] Q Hermitian Gram output.
 * @param[in] batch Number of samples.
 * @param[in] st Caller-owned CUDA stream.
 * @param[in] arithmeticBatch Reference sample count for specialization selection;
 * zero uses batch. Execution bounds remain batch.
 */
// arithmeticBatch pins the reference specialization while batch bounds the subset.
// Zero retains the existing count-driven dispatch. No device arithmetic changes.
void gram(int K, const float2* H, float2* Q, int batch, cudaStream_t st,
          int arithmeticBatch = 0);
/**
 * Compute the channel Gram from FP16 complex input.
 * @param[in] K Stream count.
 * @param[in] H FP16 complex channel input.
 * @param[out] Q Hermitian FP32 Gram output.
 * @param[in] batch Number of samples.
 * @param[in] st Caller-owned CUDA stream.
 */
void gram(int K, const __half2* H, float2* Q, int batch, cudaStream_t st);

// rZF precoding init: 1 CTA/sample. K <= 16 -> K16 bucket / 128 threads, 17..32 ->
// K32 bucket / 256 (prod default). K is the sample's ACTUAL stream count (the sum of
// per-UE ranks), not a config selector: rZF is rank-agnostic, so these two tuning
// buckets serve every (nUe, rank) combination with K <= 32. A K below the bucket
// extent is served exactly by zero-padding -- CALLER CONTRACT: H (and Q, when used)
// must be laid out on the BUCKET stride (16 or 32 columns) with columns [K, bucket)
// zeroed. See rzf_forward_chol in rzf_chol.h for why that is exact.
// Q (optional): precomputed channel Gram from pg::gram; when non-null the A-build
// reads it instead of rebuilding the H^H H reduction (rZF only adds its scalar lam
// on the diagonal). nullptr -> original self-rebuilding path (probe / standalone).
//
// bucket (optional): the stride H and Q are ACTUALLY laid out on, when that is not
// the one K would select. 0 means "K selects it", which is the rule above and what
// every caller wanted while the bucket was a function of K alone. It stopped being
// one once a UE could occupy more stream slots than it fills: 5 UEs of rank 3 carry
// K=15 in 20 slots, so their buffers are on the 32 stride while K asks for the 16.
// Deriving it there reads every column at half the true stride and returns garbage,
// which is why this is a parameter rather than a comment.
//
// kPerSample / kStride (optional): a PER-SAMPLE stream count, read as one byte
// every kStride bytes starting at kPerSample. It overrides K for each sample and
// exists so that one launch can serve a region whose samples disagree -- which is
// what a CUDA graph needs, since a node set that follows the binding cannot be
// replayed against a different one. K reaches only lam and the power scale, so
// this is a load rather than a shape. Null keeps the uniform path untouched.
/**
 * Enqueue the FP32-output rZF initialization kernel.
 * @param[in] K Active stream count.
 * @param[in] H Channel matrix.
 * @param[out] V Initial beamforming weights.
 * @param[in] batch Sample count.
 * @param[in] st Caller-owned CUDA stream.
 * @param[in] Q Optional precomputed channel Gram.
 * @param[in] force_narrow Force the narrow tuning path.
 * @param[in] bucket Explicit padded stream bucket, or zero to derive it.
 * @param[in] kPerSample Optional per-sample stream counts.
 * @param[in] kStride Byte stride between per-sample counts.
 * @param[in] arithmeticBatch Reference sample count for specialization selection;
 * zero uses batch. Execution bounds remain batch.
 */
void rzf(int K, const float2* H, float2* V, int batch, cudaStream_t st,
         const float2* Q = nullptr, bool force_narrow = false, int bucket = 0,
         const uint8_t* kPerSample = nullptr, int kStride = 0, int arithmeticBatch = 0);
// fp16 V-output overload (m3 pipeline): V_init is consumed only by WMMSE-aux, which
// stages V into fp16 planes -- storing it __half2 is bit-identical and halves its
// DRAM footprint on that DRAM-bound read.
/** Enqueue the FP16-output rZF initialization kernel; parameters match the FP32 overload. */
void rzf(int K, const float2* H, __half2* V, int batch, cudaStream_t st,
         const float2* Q = nullptr, bool force_narrow = false, int bucket = 0,
         const uint8_t* kPerSample = nullptr, int kStride = 0, int arithmeticBatch = 0);

// WMMSE aux (S,T update): warp/sample, wpb=1 (prod default, grid=batch), staged.
// K is the BUCKET-padded stream count and nUe the UE-slot count; the uniform per-UE
// rank is derived as D = K/nUe and must satisfy nUe == bucket/D (bucket = 16 for
// K <= 16, else 32). An unsupported pair throws instead of falling back silently.
// nUe = 0 keeps the legacy call shape, where rank 2 was implied by K alone.
// Only D=2 is tuned; D=1 and D=4 run a single correctness path at 8 warps.
// The UE blocks must tile the selected 16- or 32-stream bucket exactly, so
// nUe * D == bucket. Uniform rank 3 therefore uses the mixed-rank/block-width
// path rather than this uniform launcher; admitting a partial top block here
// would leave orphan stream slots that the physics stage can read out of bounds.
// CALLER CONTRACT: H and V must be zero in the padded columns -- R sums over all K
// columns of HV, so a dirty padded column corrupts every ACTIVE UE's R, not just
// the padded ones. With zeros a padded UE yields S_out = T_out = 0.
/** Enqueue the uniform-rank WMMSE auxiliary update. */
void aux(int K, const float2* H, const float2* V, float noise, float2* Sout, float2* Tout,
         int batch, cudaStream_t st, int nUe = 0);

// Direct-write aux for the unified m3 pipeline: same compute as pg::aux but the
// per-UE D x D (S,T) result lands straight in the body's dMax x dMax zero-padded
// S0/T0 slot (S0pad/T0pad = float2 view of dS0pad/dT0pad), removing the separate
// op_pad (k_pad_st) format-conversion pass from the serial chain. Off-block slot
// positions must be pre-zeroed once (pgm3::zero_pad); this writes only the D x D
// corner, reproducing k_pad_st's output bit-for-bit.
// (K, nUe) resolve to the compile-time (bucket, D) as described on pg::aux above:
// nUe is the UE-slot count of S0pad/T0pad and D = K/nUe the uniform rank. nUe is
// load-bearing now -- it used to be ignored, which is why a rank-1 problem could
// silently pick the 8-UE/2x2-block config. Unsupported pairs throw.
/** Enqueue the FP32 direct-write auxiliary update. */
void aux_pad(int K, const float2* H, const float2* V, float noise, float2* S0pad, float2* T0pad,
             int nUe, int dMax, int batch, cudaStream_t st);
// fp16-V overload (m3 pipeline): reads V (V_init / V_1, stored __half2 by its writer)
// at half the DRAM bytes on this DRAM-bound kernel, loading the fp16 WMMA planes with
// no conversion. Bit-identical to the fp32 path (which rounded V to fp16 on load).
// feats_var (default null): opt into the le0 variant-feature fusion -- aux packs each
// UE's D x D (S,T) straight into the body's feats_var (le0 variant input), so the body
// drops its per-stage k_feats_var extraction. Null keeps the pre-fusion behaviour.
// featStride (default 0): 0 = dense feats_var[ue_rows,16] (le0Cache split base);
// >0 = full-width single-GEMM base (aux writes the 16-value (S,T) block into feats_h
// at row stride featStride=kDFeatP; feats_var carries the H_emb column offset).
// The fusion packs KVAR = 4*D*D halfs per UE, which only lines up with the body's
// feature packing at D=2, so a non-null feats_var at D != 2 throws rather than
// writing a mislaid feature row (generalizing that packing is separate work).
/** Enqueue the FP16 direct-write auxiliary update. */
void aux_pad(int K, const float2* H, const __half2* V, float noise, float2* S0pad, float2* T0pad,
             int nUe, int dMax, int batch, cudaStream_t st, __half* feats_var = nullptr,
             int featStride = 0);
/** Enqueue the all-FP16-input direct-write auxiliary update. */
void aux_pad(int K, const __half2* H, const __half2* V, float noise, float2* S0pad, float2* T0pad,
             int nUe, int dMax, int batch, cudaStream_t st, __half* feats_var = nullptr,
             int featStride = 0);
/** Enqueue the mixed-rank FP32-channel direct-write auxiliary update. */
void aux_pad_mixed(int K, const float2* H, const __half2* V, float noise,
                   float2* S0pad, float2* T0pad, int nUe, int dMax, int batch,
                   cudaStream_t st, __half* feats_var, int featStride,
                   const int* offsets, int offsetStride);
/** Enqueue the mixed-rank FP16-channel direct-write auxiliary update. */
void aux_pad_mixed(int K, const __half2* H, const __half2* V, float noise,
                   float2* S0pad, float2* T0pad, int nUe, int dMax, int batch,
                   cudaStream_t st, __half* feats_var, int featStride,
                   const int* offsets, int offsetStride);

// Woodbury V-solve (w2, 2 warp/sample), spb auto (K32->1, K16->2), no-stage (prod default).
// Q (optional): precomputed channel Gram from pg::gram; when non-null the kernel's
// Q-build (its single largest sub-phase, ~33% of the critical path) is replaced by
// a coalesced K*K load. nullptr -> original self-rebuilding path (probe).
// (K, nUe) resolve to the compile-time (bucket, D) exactly as on pg::aux, with two
// phys-specific caveats. First, D is a real specialization here -- block-diagonal T
// stride, Sinv_sh/Tblk_sh footprint, in-kernel S^-1 decode -- and D must DIVIDE the
// bucket, because the T contraction reads the whole block [base, base+D) unclamped.
// So D in {1, 2, 4} is served and D == 3 throws: 3 divides neither 16 nor 32, which
// puts the top stream slot in a partial block. Second, a sub-bucket problem must pad
// Sinv's padded diagonal with IDENTITY rather than zero, or M = S^-1 + Q/mu is
// singular on the padded streams. nUe == 0 keeps the legacy shape (rank 2 implied).
/** Enqueue the Woodbury beamforming-weight solve. */
void phys(int K, const float2* H, const float2* Sinv, const float2* T, const float* mu,
          float2* V, int batch, cudaStream_t st, const float2* Q = nullptr, int nUe = 0);

// Fused-decode Woodbury for the unified m3 pipeline: same solve as pg::phys but the
// standalone op_decode (k_decode) glue node is folded into the kernel prologue. Each
// block rebuilds its sample's per-UE D x D Sinv/Tblk and mu_e = mu_rel*Hen+1 from the
// raw body output + padded baseline (S0pad/T0pad) in-kernel, keeping only the compact
// block-diagonal blocks in shared -- so Sinv/T/mu never round-trip through global and
// one serial graph node leaves the body->decode->phys critical path. Q is the
// precomputed channel Gram from pg::gram (required). Bit-exact vs pg::phys + k_decode.
// Vh (optional): when non-null, the normalized V is written __half2 to Vh (for the next
// WMMSE-aux call) instead of fp32 to V. The m3 pipeline passes Vh for intermediate
// stages and nullptr for the final stage (host reads fp32 V). Vre/Vim remain the
/**
 * Enqueue the fused Body decode and Woodbury solve for a uniform canvas.
 * @param[in] K Padded stream bucket.
 * @param[in] H FP32 complex channel.
 * @param[in] Q Required precomputed channel Gram.
 * @param[in] raw Packed Body output.
 * @param[in] S0pad Padded auxiliary S baseline.
 * @param[in] T0pad Padded auxiliary T baseline.
 * @param[in] mu_rel Relative Body regularization output.
 * @param[in] Hen Channel energy per sample.
 * @param[in] dMax Auxiliary per-UE matrix extent.
 * @param[in,out] V Required FP32 solve scratch; also the normalized output when Vh is null.
 * @param[out] Vh Optional normalized FP16 destination; V remains required solve scratch.
 * @param[in] batch Execution sample count.
 * @param[in] st Caller-owned explicit CUDA stream.
 * @param[out] Vre Optional planar real output for supported specializations.
 * @param[out] Vim Optional planar imaginary output paired with Vre.
 * @param[in] tf32 Request eligible TF32 arithmetic.
 * @param[in] co_scheduled Whether this solve overlaps a sibling subset.
 * @param[in] H16 Optional FP16 channel for supported specializations.
 * @param[in] nUe UE extent; zero retains the legacy rank-2 shape.
 * @param[in] devicePolicy Device policy supplied by the caller at initialization; never queried here.
 * @param[in] arithmeticBatch Reference count for tuning decisions; zero uses batch.
 * @param[in] reconstructionPolicy QualifiedSingleCell requires qualified hardware and a complete 136-sample window
 * in a model whose configured capacity is exactly 136; subset count alone is insufficient.
 * @throws std::invalid_argument If the requested shape has no supported specialization.
 */
void phys_fused(const ml_bfw::device_policy::Policy& devicePolicy, int K, const float2* H, const float2* Q, const __half* raw, const float2* S0pad,
                const float2* T0pad, const __half* mu_rel, const float* Hen, int dMax, float2* V,
                __half2* Vh, int batch, cudaStream_t st, float* Vre = nullptr, float* Vim = nullptr,
                bool tf32 = true, bool co_scheduled = false, const __half2* H16 = nullptr,
                int nUe = 0, int arithmeticBatch = 0,
                ReconstructionPolicy reconstructionPolicy = ReconstructionPolicy::General);
/**
 * Enqueue fused decode/solve with per-sample mixed-rank offsets.
 * @param[in] K Padded stream bucket, 16 or 32.
 * @param[in] H FP32 complex channel.
 * @param[in] Q Required channel Gram.
 * @param[in] raw Packed Body output.
 * @param[in] S0pad Padded auxiliary S baseline.
 * @param[in] T0pad Padded auxiliary T baseline.
 * @param[in] mu_rel Relative regularization from Body.
 * @param[in] Hen Channel energy per sample.
 * @param[in] dMax Auxiliary per-UE matrix extent (4 for the mixed path).
 * @param[in,out] V Required FP32 solve scratch; also the normalized output when Vh is null.
 * @param[out] Vh Optional normalized FP16 destination; V remains required solve scratch.
 * @param[in] batch Execution sample count.
 * @param[in] st Caller-owned explicit stream.
 * @param[in] offsets UE stream boundaries, relative to this subset.
 * @param[in] offsetStride Row stride in ints; zero shares one offset row.
 * @param[in] nUe Canvas UE extent.
 * @param[in] reconstructionPolicy QualifiedSingleCell requires qualified hardware and a complete
 * 136-sample window with configured model capacity 136; General preserves the two-sample launch.
 * @throws std::invalid_argument If the mixed canvas is unsupported.
 */
void phys_fused_mixed(int K, const float2* H, const float2* Q, const __half* raw,
                      const float2* S0pad, const float2* T0pad, const __half* mu_rel,
                      const float* Hen, int dMax, float2* V, __half2* Vh, int batch,
                      cudaStream_t st, const int* offsets, int offsetStride, int nUe,
                      ReconstructionPolicy reconstructionPolicy = ReconstructionPolicy::General);
/**
 * Enqueue final mixed-rank decode/solve, inactive masking and BFP9 packing.
 * @param[in] K Padded stream bucket, 16 or 32.
 * @param[in] H FP32 complex channel, relative to this subset.
 * @param[in] Q Required channel Gram.
 * @param[in] raw Packed Body output.
 * @param[in] S0pad Padded auxiliary S baseline.
 * @param[in] T0pad Padded auxiliary T baseline.
 * @param[in] mu_rel Relative regularization from Body.
 * @param[in] Hen Channel energy per sample.
 * @param[in] dMax Auxiliary per-UE matrix extent, required to be 4.
 * @param[out] V Normalized FP32 weights; inactive entries are cleared.
 * @param[in] Vh Must be null: packing consumes the FP32 V output.
 * @param[in] batch Execution sample count, including any inactive entries.
 * @param[in] st Caller-owned explicit stream.
 * @param[in] offsets Required UE stream boundaries, relative to this subset.
 * @param[in] offsetStride Row stride in ints; zero shares one offset row.
 * @param[in] nUe Canvas UE extent: (K,nUe) must be (16,4), (16,8), (32,8) or (32,16).
 * @param[in] entries Device descriptors indexed by local sample; their destination
 * buffers receive BFP9 payloads. Inactive destinations remain untouched.
 * @pre Buffers and descriptor destinations remain valid until the stream completes;
 * output storage must not alias read-only inputs. Launches use 128 threads and two
 * samples per block, including guarded odd tails.
 * @throws std::invalid_argument If the mixed canvas is unsupported.
 */
void phys_fused_mixed_pack(int K, const float2* H, const float2* Q, const __half* raw,
                      const float2* S0pad, const float2* T0pad, const __half* mu_rel,
                      const float* Hen, int dMax, float2* V, __half2* Vh, int batch,
                      cudaStream_t st, const int* offsets, int offsetStride, int nUe,
                      const ml_bfw::AdaptEntry* entries);

}  // namespace pg

#endif // CUPHY_ML_BFW_MODEL_PIPELINE_LAUNCH_H_INCLUDED_

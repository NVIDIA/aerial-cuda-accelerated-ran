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

#ifndef CUPHY_ML_BFW_MODEL_RZF_CHOL_H_INCLUDED_
#define CUPHY_ML_BFW_MODEL_RZF_CHOL_H_INCLUDED_

// rZF solver: complex Hermitian Cholesky (direct, no CG, no real-embedding).
//
// A = H^T conj(H) + lam I is Hermitian positive-definite (K x K complex). It is
// factored in place as A = L L^H (L lower-triangular, real positive diagonal),
// then each of the N rhs columns is solved by forward/back substitution:
//   Y = A^-1 h_n,  V[n,k] = conj(Y[k]).
//
// vs the real-embedded 2K x 2K variant this halves both the sequential
// factorization length (K vs 2K steps -> half the __syncthreads on the critical
// path) and the L footprint (8 KB vs 16 KB), the dominant cost in this
// sync/latency-bound kernel. One CTA per batch sample, blockDim = N threads.

#include "block_reduce.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <limits>

namespace ml_bfw_1 {
namespace layers {

#ifndef RZF_STAGE0_GRP
#define RZF_STAGE0_GRP 4
#endif
#ifndef RZF_STAGE0_GRP_K16
#define RZF_STAGE0_GRP_K16 8
#endif
#ifndef RZF_STAGE1_GRP
#define RZF_STAGE1_GRP 2        // STAGE=true (B136) factorization columns per CTA barrier (GRP=2 sweet spot)
#endif

#ifndef RZF_FACT_UNROLL
#define RZF_FACT_UNROLL 8       // STAGE=true (B136) trailing-update + forward reductions
#endif
#ifndef RZF_FACT_UNROLL_S0
#define RZF_FACT_UNROLL_S0 4    // STAGE=false (register-capped) bounded trailing/forward
#endif
#ifndef RZF_BACK_GRP_S0
#define RZF_BACK_GRP_S0 8       // K32 STAGE=false back-solve register-block width (swept 2/4/8/16: 8 peak)
#endif
#ifndef RZF_BACK_GRP_K16
#define RZF_BACK_GRP_K16 4      // K16 STAGE=false back-solve register-block width (swept 2/4/8: 4 peak)
#endif
#ifndef RZF_STAGE0_FACT_CTJ
#define RZF_STAGE0_FACT_CTJ 1
#endif
#define ML_RZF_DO_PRAGMA(x) _Pragma(#x)
#define ML_RZF_UNROLL(n)    ML_RZF_DO_PRAGMA(unroll n)

// Solve-scratch (Zs) element type. Zs is K*N complex = 16 KB at K32 and is the
// dominant shared-memory buffer; on 100 KB/SM Blackwell it -- not registers --
// is what caps the K32/STAGE=false path at 4 CTA/SM (5*21.4KB > the ~97KB usable
// smem). Storing Zs as __half2 halves it to 8 KB, dropping total smem under the
// ~19.0KB/CTA threshold so a 5th (register-permitting) CTA fits and the serial
// Cholesky->solve->colnorm barrier stall is hidden by more resident warps.
// Compute stays FP32: values are converted on load/store, so only a single
// round-to-nearest per store is introduced. The rZF solve is regularized
// (A = H^H H + lam I, lam floors the Cholesky diagonal), so it is well
// conditioned and the induced final-V error is ~1e-3 (measured L2 << 2% gate,
// KPI << 0.5 dB) -- unlike the unregularized Woodbury solve where fp16 scratch
// fails parity. FP32 elsewhere (K16, STAGE=true) keeps those paths bit-exact.
// ML_BFW_RZF_ZS_FP16=0 keeps Zs FP32 on the K32/STAGE=false path too (Lc stays packed).
#ifndef ML_BFW_RZF_ZS_FP16
#define ML_BFW_RZF_ZS_FP16 1
#endif
// Orthogonal to the Gram-CSE USE_QEXT A-build (which only changes how Lc is
// filled, never Zs), so the two compose cleanly.
template <bool HALF> struct zs_store_t { using type = float2; };
template <> struct zs_store_t<true> { using type = __half2; };
template <bool HALF> using zs_elem_t = typename zs_store_t<HALF>::type;

/**
 * Load one complex scratch element.
 * @param[in] Z Scratch buffer.
 * @param[in] i Element index.
 * @return The selected element converted to float2; callers must use the value.
 */
template <bool HALF>
__device__ __forceinline__ float2 zs_ld(const zs_elem_t<HALF>* Z, int i) {
    if constexpr (HALF) return __half22float2(Z[i]);
    else return Z[i];
}
/**
 * Store one complex scratch element.
 * @param[out] Z Scratch buffer.
 * @param[in] i Element index.
 * @param[in] v Value to store.
 */
template <bool HALF>
__device__ __forceinline__ void zs_st(zs_elem_t<HALF>* Z, int i, float2 v) {
    if constexpr (HALF) Z[i] = __float22half2_rn(v);
    else Z[i] = v;
}

/**
 * Store one terminal V element in FP32.
 *
 * VOUT=float2 (the default) keeps the standalone rzf / rzf16 binaries writing
 * fp32, so their Gate-1 parity is untouched.
 * @param[out] p Output V.
 * @param[in] i Element index.
 * @param[in] v Value to store.
 */
__device__ __forceinline__ void v_store_out(float2* p, int i, float2 v) { p[i] = v; }
/**
 * Store one terminal V element as __half2 (pipeline path).
 *
 * The pipeline consumes rZF's V_init ONLY through the WMMSE-aux HV projection,
 * whose _mw kernel stages V into fp16 WMMA planes (Vre/Vim = __float2half_rn(V))
 * at load time -- so writing V as __half2 here just moves that already-occurring
 * round-to-nearest from aux load-time to this store, bit-identically, while
 * halving V_init's DRAM footprint on the DRAM-bound aux read.
 * @param[out] p Output V.
 * @param[in] i Element index.
 * @param[in] v Value to store, rounded to nearest.
 */
__device__ __forceinline__ void v_store_out(__half2* p, int i, float2 v) {
    p[i] = __float22half2_rn(v);
}

/**
 * Complex sum a + b (float2 = re, im).
 * @param[in] a Augend.
 * @param[in] b Addend.
 * @return a + b.
 */
__device__ __forceinline__ float2 c_add(float2 a, float2 b) {
    return make_float2(a.x + b.x, a.y + b.y);
}
/**
 * Complex difference a - b (float2 = re, im).
 * @param[in] a Minuend.
 * @param[in] b Subtrahend.
 * @return a - b.
 */
__device__ __forceinline__ float2 c_sub(float2 a, float2 b) {
    return make_float2(a.x - b.x, a.y - b.y);
}
/**
 * Complex product a * b (float2 = re, im).
 * @param[in] a Left factor.
 * @param[in] b Right factor.
 * @return a * b.
 */
__device__ __forceinline__ float2 c_mul(float2 a, float2 b) {
    return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
/**
 * Complex product a * conj(b) (float2 = re, im).
 * @param[in] a Left factor.
 * @param[in] b Right factor, conjugated.
 * @return a * conj(b).
 */
__device__ __forceinline__ float2 c_mul_conjb(float2 a, float2 b) {
    return make_float2(a.x * b.x + a.y * b.y, a.y * b.x - a.x * b.y);
}
/**
 * Complex product conj(a) * b (float2 = re, im).
 * @param[in] a Left factor, conjugated.
 * @param[in] b Right factor.
 * @return conj(a) * b.
 */
__device__ __forceinline__ float2 c_mul_conja(float2 a, float2 b) {
    return make_float2(a.x * b.x + a.y * b.y, a.x * b.y - a.y * b.x);
}

/**
 * Row offset of lower-triangular element (r,c), r>=c, in packed row-major storage.
 *
 * Row r holds its r+1 lower-triangle slots but is PADDED to an even count, so every
 * row base is even -> the float2 element address (tri_off(r)+c)*8 B is 16-byte
 * aligned whenever c is even. That even-base alignment is what lets warp-0's
 * exposed serial Cholesky trailing-update read two contiguous complex per LDS.128
 * (halving the issued shared loads on this kernel's LSU-bound critical path -- the
 * transaction-width lever). The pad costs only ~K/2 float2 (K32: 544 vs 528 slots,
 * +128 B/CTA -> no CTA/SM change: this path's occupancy is register-, not shared-,
 * limited). Still nearly halves Lc's footprint vs square K*K and halves A-build work.
 * Only used when PACK (K32 STAGE=false); every read touches cols 0..r exclusively so
 * the (odd-r) trailing pad slot is never read. Bit-exact vs the old r(r+1)/2 packing:
 * same values, only their shared addresses shift. constexpr for shared-memory sizing.
 * @param[in] r Row index.
 * @return Even-padded start of row r, in float2 elements.
 */
constexpr int tri_pad_off(int r) {
    const int h = r >> 1;
    return 2 * (h * (h - 1) + ((r & 1) ? h : 0) + r);
}
/**
 * Device-side alias of tri_pad_off for the packed Cholesky factor.
 * @param[in] r Row index.
 * @return Even-padded start of row r, in float2 elements.
 */
__device__ __forceinline__ int tri_off(int r) { return tri_pad_off(r); }

/**
 * STAGE=true stages H (N*K) into shared once (steps 1/2/4 read H 3x). BUT at K=32
 * that buffer is 16KB -> shared caps occupancy at 2 CTA/SM (16% achieved) while DRAM
 * sits at only ~7% -> pure latency-bound. STAGE=false drops the Hsh buffer and reads
 * H straight from global; shared falls ~40% so more CTAs/SM resident (K32 2->4,
 * K16 5->9) to hide the latency, and the 3x H refetch is cheap (huge DRAM headroom).
 * Exact (same math, H just read from global). Env ML_RZF_STAGE toggles it.
 * USE_QEXT: when a precomputed channel Gram Qext (= sum_n H[n,i] conj(H[n,j]),
 * from pg::gram) is supplied, step 2's A-build reads it instead of rebuilding the
 * O(N*K^2) reduction -- rZF then only adds its scalar lam on the diagonal. Bit-
 * exact: Qext was built with the SAME c_mul_conjb and n=0..N-1 order the in-kernel
 * build uses (and Hb==H value-wise whether staged or not), so A is identical.
 * USE_QEXT=false (the default) keeps the original self-rebuilding Gram build
 * bit-for-bit, so the standalone rzf / rzf16 binaries (which never pass Qext) build
 * A as before. Solve-scratch precision is controlled separately by
 * ML_BFW_RZF_ZS_FP16 (FP16 Zs at K32 with STAGE=false by default).
 * kTrue: the sample's ACTUAL stream count, <= Cfg::kK. Cfg::kK is a tuning bucket
 * (see rzf_shared.h), not a config descriptor: a problem with kTrue < Cfg::kK is
 * served by zero-padding H's columns [kTrue, kK) and leaving Cfg::kK as the row
 * stride. That is exact, not an approximation -- A = H^H H + lam I then has
 * A[i][j] = 0 for i != j whenever i or j is a padded column, and A[i][i] = lam on the
 * padded diagonal, so A is block diagonal with a
 * lam*I padded block; the padded RHS is zero, so the solve decouples and yields
 * z = 0 there exactly, and step 5's power normalization divides out the padded
 * extent on its own (padded columns contribute 0 to pcse, so pcse = kTrue/kK and
 * sf absorbs the kK, leaving sqrt(P/kTrue) -- the PyTorch sqrt(K) factor).
 *
 * lam is the ONE quantity that does not self-correct: it scales with the stream
 * count, so it must use kTrue, not the bucket extent. ||H||_F^2 needs no fix (the
 * padded columns are zero and add nothing to the sum).
 *
 * @tparam Cfg Tuning bucket (kNAnt, kK).
 * @tparam STAGE Stage H in shared memory.
 * @tparam USE_QEXT Read the Gram from Qext instead of rebuilding it.
 * @tparam VOUT Output element type (float2, or __half2 for the next stage).
 * @param[in] H Channel, (kNAnt*kK) [n][k]; columns [kTrue, kK) zero-padded.
 * @param[out] V Normalized rZF precoder, (kNAnt*kK) [n][k].
 * @param[in] Qext Per-sample (kK*kK) channel Gram from pg::gram (USE_QEXT only).
 * @param[in] kTrue Actual stream count, <= kK; sets lam and the padded extent.
 */
template <class Cfg, bool STAGE = true, bool USE_QEXT = false, class VOUT = float2>
__device__ void rzf_forward_chol(const float2* __restrict__ H,  // (kNAnt*kK) [n][k]
                                 VOUT* __restrict__ V,            // (kNAnt*kK) [n][k]; float2 or __half2
                                 const float2* __restrict__ Qext = nullptr,  // (kK*kK) Gram, per-sample
                                 int kTrue = Cfg::kK) {           // actual streams; <= kK (rest zero-padded)
    constexpr int N = Cfg::kNAnt;
    constexpr int K = Cfg::kK;   // tuning-bucket extent: loop bounds, shared sizing, strides
    const int t = threadIdx.x;
    const int nt = blockDim.x;

    // Only the LOWER triangle of the Hermitian A / factor L is ever read (both the
    // Cholesky and the fwd/back solve touch row>=col exclusively). PACK stores just
    // that triangle so Lc shrinks K*K -> K(K+1)/2; at K32/STAGE=false this lifts the
    // shared-mem occupancy cap 3 -> 4 CTA/SM (the point that has enough waves to use
    // it). At K16 (already ~8 CTA/SM) and the STAGE=true Hsh-capped path the packing
    // only adds index arithmetic without lifting the cap, so it stays square there.
    // The A-build upper-triangle skip below is a win for BOTH layouts and is applied
    // unconditionally.
    constexpr bool PACK = (K == 32 && !STAGE);
    // Zs storage precision is independent of the Lc packing: see ML_BFW_RZF_ZS_FP16.
    constexpr bool ZHALF = PACK && (ML_BFW_RZF_ZS_FP16 != 0);
    constexpr int LLD = STAGE ? (K + 1) : K;
    constexpr int ZLD = N + 1;
    __shared__ float2 Lc[PACK ? tri_pad_off(K) : K * LLD];  // holds A, factored into L (complex); PACK: even-padded triangular; LLD pads leading dim (STAGE=true)
    __shared__ zs_elem_t<ZHALF> Zs[K * ZLD];        // solve vectors [k][n] (padded stride ZLD); __half2 storage when ZHALF
    __shared__ float cn[K];
    // red[] must hold one partial per thread; blockDim may exceed N (we launch
    // extra warps purely to raise occupancy / hide memory latency). Sized 256 so the
    // launch can sweep blockDim up to 256 (env ML_RZF_THREADS) without overflow.
    __shared__ float red[N > 256 ? N : 256];
    __shared__ float invd[K];                        // 1 / L[i][i]; multiply, not divide
    // With an external Gram, the norm/RHS loop is H's only consumer: the
    // forward solve already reads its RHS from Zs. Keep STAGE's arithmetic and
    // factor layout, but avoid a redundant H copy and its publication barrier.
    constexpr bool StageChannel = STAGE && !USE_QEXT;
    __shared__ float2 Hsh[StageChannel ? N * K : 1];

    // 0) stage H into shared (coalesced); steps 1/2/4 then hit L1 shared, not
    // global, removing the repeat H fetches on the sync/latency-bound path.
    // no-stage: read H directly from global (frees shared -> more CTA/SM).
    const float2* Hb = H;
    if constexpr (StageChannel) {
        for (int i = t; i < N * K; i += nt) Hsh[i] = H[i];
        __syncthreads();
        Hb = Hsh;
    }

    // 1) lam = 0.5 kTrue / (||H||_F^2 + eps)   -- kTrue, not the bucket extent K
    //    (or c * kTrue when ML_BFW_RZF_LAMBDA_C is defined, see below)
    float loc = 0.0f;
    for (int i = t; i < N * K; i += nt) {
        float2 h = Hb[i];
        loc += h.x * h.x + h.y * h.y;
        // RHS pre-stage now UNCONDITIONAL. STAGE=false folds the coalesced global H read
        // into Zs. STAGE=true additionally kills the forward solve's 32-way SHARED conflict:
        // its RHS load was Hsh[a*K+i] (a varies per solver lane, i fixed -> every lane hits
        // bank (2i)%32); pre-staging into ZLD-padded Zs[i][a] makes that read conflict-free.
        // Added store is cheap PARALLEL norm-sweep work, not warp-0 serial critical path.
        // BIT-EXACT for STAGE=true (PACK=false there so Zs is float2, no half rounding):
        // Zs[i][a] holds h_i until forward step i -- the sole writer of that slot -- reads it
        // as RHS then overwrites with z_i (hazard-free, per-column __syncthreads orders it).
        zs_st<ZHALF>(Zs, (i % K) * ZLD + (i / K), h);
    }
    // ML_BFW_RZF_LAMBDA_C selects the fixed MMSE-form lam = c * kTrue
    // (noise = P = 1 in this runtime); the build defines it from
    // ACAR_ML_BFW_RZF_LAMBDA_C, 0.3f by default (ml_bfw_weight_set.cmake).
    // Without it the adaptive lam = 0.5 kTrue / ||H||_F^2 follows the channel
    // power, so it shrinks as the SNR carried by H grows. The reduction runs in
    // both forms so the block's barrier sequence (and the staged Zs it orders)
    // is unchanged.
    [[maybe_unused]] const float fro_sq = block_reduce_sum(red, loc);
#if defined(ML_BFW_RZF_LAMBDA_C)
    constexpr float lambdaFactor = static_cast<float>(ML_BFW_RZF_LAMBDA_C);
    constexpr float maxLambdaFactor = std::numeric_limits<float>::max() / static_cast<float>(K);
    static_assert(lambdaFactor > 0.0f && lambdaFactor <= maxLambdaFactor,
                  "ML_BFW_RZF_LAMBDA_C must be positive and keep c * K finite in FP32");
    const float lam = lambdaFactor * static_cast<float>(kTrue);
#else
    const float lam = 0.5f * static_cast<float>(kTrue) / (fro_sq + Cfg::kFroEps);
#endif

    // 2) build Hermitian A[i][j] = sum_n H[n,i] conj(H[n,j]) (+lam on diagonal).
    // Only the lower triangle (i>=j) is stored/read (Cholesky+solve touch row>=col
    // only), so the strided e-loop keeps all threads busy but simply skips the upper
    // triangle -- halving the O(N*K^2) sums for BOTH layouts (the square path just
    // leaves its upper triangle, which is never read, uninitialized).
    for (int e = t; e < K * K; e += nt) {
        const int i = e / K, j = e % K;
        if (i < j) continue;                        // A is Hermitian: lower triangle only
        float2 a;
        if constexpr (USE_QEXT) {
            a = Qext[i * K + j];                     // precomputed Gram (per-sample offset by caller)
        } else {
            a = make_float2(0.0f, 0.0f);
            for (int n = 0; n < N; ++n)
                a = c_add(a, c_mul_conjb(Hb[n * K + i], Hb[n * K + j]));
        }
        if (i == j) a.x += lam;
        Lc[(PACK ? tri_off(i) : i * LLD) + j] = a;
    }
    __syncthreads();

    // 3) in-place complex Cholesky  A = L L^H  (lower triangle, real diagonal).
    // Warp-synchronous: the K sequential columns are the critical path, so the
    // whole factorization runs on a SINGLE warp (K<=32 -> one lane per column /
    // sub-row) using __syncwarp() instead of __syncthreads(). This collapses the
    // 2*K block barriers (which stall all warps in the CTA) to 2*K cheap warp
    // syncs + ONE block barrier afterwards to publish L to the other warps.
    static_assert(K <= 32, "warp-synchronous Cholesky requires K <= warpSize (32)");
    if constexpr (STAGE) {
        const int lane = t;                             // warp-0 lane (used only when t < 32)
        const int sn = t - 32;                          // this solver thread's first antenna
        float dacc = 0.0f;                              // row `lane`'s running diagonal sum (warp 0)
        if constexpr (K == 32) {
            // GRP-grouped factorization, K32-ONLY (compile-time rank gate). Warp 0 factorizes
            // GRP columns per group with cheap __syncwarp between them while the solver warps
            // forward-solve the PREVIOUS group, so each group publishes under ONE __syncthreads
            // instead of one-per-column -- cutting the CTA barriers on rZF's exposed serial-
            // Cholesky critical path from K to K/GRP. rZF is pure latency-bound here (serial
            // L32/B136: occ 43.8%, SM 37%), so removing block barriers directly shortens the
            // stage (measured rZF 29.4->27.9 us, -5%). K16 STAGE=true keeps the per-column path
            // in the `else` branch below: at its co-scheduled split subsets (L16/B408) rZF is
            // not the bottleneck and the grouped path's residency pressure regressed that point
            // (+1.3%), so gating on rank recovers the K32 win while leaving K16 byte-identical.
            // Each antenna's forward-solve still runs its strict ascending i=0..K-1 recurrence
            // (only the trailing distance grows from 1 column to GRP) and warp 0's columns keep
            // their order, so the reductions are byte-identical to the per-column form -- pure
            // barrier scheduling. GRP=2 is the sweet spot (GRP=4 flat, GRP=8 regressed). The
            // back-solve stays SEPARATE below (fusing it into the forward tail spills registers).
            constexpr int GRP = RZF_STAGE1_GRP;         // Cholesky columns per CTA barrier
            #pragma unroll
            for (int g = 0; g < K; g += GRP) {
                if (t < 32) {                           // warp 0: factorize columns [g, g+GRP)
                    #pragma unroll
                    for (int j = g; j < g + GRP && j < K; ++j) {
                        const int tj = PACK ? tri_off(j) : j * LLD;
                        const float xj_ = fmaxf(Lc[tj + j].x - dacc, Cfg::kDiagEps);
                        const float rljj_own = rsqrtf(xj_);                                  // 1/sqrt(x): single MUFU.RSQ
                        const float rljj = __shfl_sync(0xffffffffu, rljj_own, j);            // broadcast the reciprocal itself
                        __syncwarp(); // Finish diagonal reads before its owner overwrites shared L.
                        if (lane == j) {
                            Lc[tj + j] = make_float2(xj_ * rljj_own, 0.0f);                  // ljj = x/sqrt(x) = sqrt(x)
                            invd[j] = rljj;
                        }
                        if (lane > j && lane < K) {      // lane l>j owns row l: compute L[l][j], fold its square
                            const int ti = PACK ? tri_off(lane) : lane * LLD;
                            float2 s = Lc[ti + j];
                            ML_RZF_UNROLL(RZF_FACT_UNROLL)
                            for (int p = 0; p < j; ++p)
                                s = c_sub(s, c_mul_conjb(Lc[ti + p], Lc[tj + p]));
                            const float lx = s.x * rljj, ly = s.y * rljj;
                            Lc[ti + j] = make_float2(lx, ly);
                            dacc += lx * lx + ly * ly;   // reaches column `lane` holding Sum_{p<lane}|L[lane][p]|^2
                        }
                        __syncwarp();                    // order warp-0's columns within the group
                    }
                } else if (g >= GRP) {                   // solver warps: forward-solve PREVIOUS group [g-GRP, g)
                    for (int a = sn; a < N; a += (nt - 32)) {
                        for (int i = g - GRP; i < g; ++i) {
                            const int ti = PACK ? tri_off(i) : i * LLD;
                            float2 s = zs_ld<ZHALF>(Zs, i * ZLD + a);   // RHS h_a from pre-staged Zs
                            ML_RZF_UNROLL(RZF_FACT_UNROLL)
                            for (int p = 0; p < i; ++p) s = c_sub(s, c_mul(Lc[ti + p], zs_ld<ZHALF>(Zs, p * ZLD + a)));
                            const float ri = invd[i];
                            zs_st<ZHALF>(Zs, i * ZLD + a, make_float2(s.x * ri, s.y * ri));
                        }
                    }
                }
                __syncthreads();                        // publish group [g,g+GRP) L AND previous group's forward z
            }
            if (t >= 32) {                              // forward tail: the final group [gtail, K)
                constexpr int gtail = ((K - 1) / GRP) * GRP;
                for (int a = sn; a < N; a += (nt - 32)) {
                    for (int i = gtail; i < K; ++i) {
                        const int ti = PACK ? tri_off(i) : i * LLD;
                        float2 s = zs_ld<ZHALF>(Zs, i * ZLD + a);
                        ML_RZF_UNROLL(RZF_FACT_UNROLL)
                        for (int p = 0; p < i; ++p) s = c_sub(s, c_mul(Lc[ti + p], zs_ld<ZHALF>(Zs, p * ZLD + a)));
                        const float ri = invd[i];
                        zs_st<ZHALF>(Zs, i * ZLD + a, make_float2(s.x * ri, s.y * ri));
                    }
                }
            }
        } else {
            // K16 STAGE=true: original per-column factorization (byte-identical to base).
            constexpr int J_UNROLL = K;                 // full unroll (K16=16): j -> compile-time
            #pragma unroll (J_UNROLL)
            for (int j = 0; j < K; ++j) {
                if (t < 32) {                           // warp 0: finalize L column j (fold diagonal)
                    const int tj = PACK ? tri_off(j) : j * LLD;
                    // Diagonal special-function chain collapse. The base broadcasts L[j][j]=sqrtf(x)
                    // and then EVERY lane computes 1.0f/ljj -- and because ljj arrives via __shfl (not
                    // syntactically sqrtf(x)), --use_fast_math cannot fold it, so each lane pays a
                    // MUFU.RCP AFTER the shfl, on warp-0's exposed serial-Cholesky critical path.
                    // rsqrtf(x) yields 1/sqrt(x) in one MUFU.RSQ, so the shfl broadcasts the finished
                    // reciprocal and the post-shfl RCP disappears (verified in SASS). ljj is recovered
                    // as x*rljj (=sqrt(x)) on lane j only for the diagonal store; no downstream rZF
                    // solve reads that slot (all divide by invd[]). Only invd[j] and the stored L
                    // diagonal change, ~2 ULP -- accuracy-gated by Gate-1 (2%) and Gate-2 (0.5 dB).
                    const float xj_ = fmaxf(Lc[tj + j].x - dacc, Cfg::kDiagEps);
                    const float rljj_own = rsqrtf(xj_);                                      // 1/sqrt(x): single MUFU.RSQ
                    const float rljj = __shfl_sync(0xffffffffu, rljj_own, j);                // broadcast the reciprocal itself
                    __syncwarp(); // Finish diagonal reads before its owner overwrites shared L.
                    if (lane == j) {
                        Lc[tj + j] = make_float2(xj_ * rljj_own, 0.0f);                      // ljj = x/sqrt(x) = sqrt(x)
                        invd[j] = rljj;
                    }
                    if (lane > j && lane < K) {          // lane l>j owns row l: compute L[l][j], fold its square
                        const int ti = PACK ? tri_off(lane) : lane * LLD;
                        float2 s = Lc[ti + j];
                        ML_RZF_UNROLL(RZF_FACT_UNROLL)
                        for (int p = 0; p < j; ++p)
                            s = c_sub(s, c_mul_conjb(Lc[ti + p], Lc[tj + p]));
                        const float lx = s.x * rljj, ly = s.y * rljj;
                        Lc[ti + j] = make_float2(lx, ly);
                        dacc += lx * lx + ly * ly;       // reaches column `lane` holding Sum_{p<lane}|L[lane][p]|^2
                    }
                } else if (j >= 1) {                     // solver warps: forward step i = j-1 (trails by 1)
                    const int i = j - 1;
                    const int ti = PACK ? tri_off(i) : i * LLD;
                    for (int a = sn; a < N; a += (nt - 32)) {
                        float2 s = zs_ld<ZHALF>(Zs, i * ZLD + a);   // RHS h_a from pre-staged, ZLD-padded Zs (conflict-free vs Hsh[a*K+i])
                        ML_RZF_UNROLL(RZF_FACT_UNROLL)
                        for (int p = 0; p < i; ++p) s = c_sub(s, c_mul(Lc[ti + p], zs_ld<ZHALF>(Zs, p * ZLD + a)));
                        const float ri = invd[i];
                        zs_st<ZHALF>(Zs, i * ZLD + a, make_float2(s.x * ri, s.y * ri));
                    }
                }
                __syncthreads();                        // publish L column j AND forward z[j-1]
            }
            if (t >= 32) {                              // forward tail: final step i = K-1
                const int i = K - 1;
                const int ti = PACK ? tri_off(i) : i * LLD;
                for (int a = sn; a < N; a += (nt - 32)) {
                    float2 s = zs_ld<ZHALF>(Zs, i * ZLD + a);   // RHS h_a from pre-staged, ZLD-padded Zs (conflict-free vs Hsh[a*K+i])
                    ML_RZF_UNROLL(RZF_FACT_UNROLL)
                    for (int p = 0; p < i; ++p) s = c_sub(s, c_mul(Lc[ti + p], zs_ld<ZHALF>(Zs, p * ZLD + a)));
                    const float ri = invd[i];
                    zs_st<ZHALF>(Zs, i * ZLD + a, make_float2(s.x * ri, s.y * ri));
                }
            }
        }
        __syncthreads();                                // full forward z published before back substitution
        if (t < N) {                                    // back: L^H y = z (bit-identical to the two-phase back solve)
            const int n = t;
            #pragma unroll
            for (int i = K - 1; i >= 0; --i) {
                float2 s = zs_ld<ZHALF>(Zs, i * ZLD + n);
                if constexpr (PACK) {
                    int tp = tri_off(i + 1);
                    for (int p = i + 1; p < K; ++p) {
                        s = c_sub(s, c_mul_conja(Lc[tp + i], zs_ld<ZHALF>(Zs, p * ZLD + n)));
                        tp += p + 1;
                    }
                } else {
                    #pragma unroll
                    for (int p = i + 1; p < K; ++p) s = c_sub(s, c_mul_conja(Lc[p * LLD + i], zs_ld<ZHALF>(Zs, p * ZLD + n)));
                }
                const float ri = invd[i];
                zs_st<ZHALF>(Zs, i * ZLD + n, make_float2(s.x * ri, s.y * ri));
            }
        }
        __syncthreads();
    } else if constexpr (K >= 32) {
        constexpr int GRP = RZF_STAGE0_GRP;          // columns of Cholesky per CTA barrier
        const int lane = t;                          // warp-0 lane (used only when t < 32)
        const int sn = t - 32;                       // this solver thread's first antenna
        float dacc = 0.0f;                           // row `lane`'s running diagonal sum (warp 0)
#if RZF_STAGE0_FACT_CTJ
        #pragma unroll
#endif
        for (int g = 0; g < K; g += GRP) {
            if (t < 32) {                            // warp 0: factorize columns [g, g+GRP) (fold diagonal)
#if RZF_STAGE0_FACT_CTJ
                #pragma unroll
#endif
                for (int j = g; j < g + GRP && j < K; ++j) {
                    const int tj = PACK ? tri_off(j) : j * K;
                    // Diagonal special-function chain collapse (see the STAGE=true site above):
                    // broadcast rsqrtf(x)=1/L[j][j] directly, dropping the per-lane post-shfl
                    // MUFU.RCP off warp-0's serial-Cholesky critical path. invd[j] and the stored
                    // L diagonal shift ~2 ULP; accuracy-gated by Gate-1/Gate-2.
                    const float xj_ = fmaxf(Lc[tj + j].x - dacc, Cfg::kDiagEps);
                    const float rljj_own = rsqrtf(xj_);
                    const float rljj = __shfl_sync(0xffffffffu, rljj_own, j);
                    __syncwarp(); // Finish diagonal reads before its owner overwrites shared L.
                    if (lane == j) {
                        Lc[tj + j] = make_float2(xj_ * rljj_own, 0.0f);
                        invd[j] = rljj;
                    }
                    if (lane > j) {                  // lane l>j owns row l: compute L[l][j], fold its square
                        const int ti = PACK ? tri_off(lane) : lane * K;
                        float2 s = Lc[ti + j];
                        if constexpr (PACK) {
                            // Even-padded rows -> ti,tj even -> the two contiguous complex at p,p+1
                            // are a 16-byte-aligned pair: fetch each row's pair in ONE LDS.128,
                            // halving the issued shared loads on warp-0's exposed serial Cholesky
                            // critical path (this kernel's top stall is the load/store pipe, LSU-
                            // bound not FADD-bound). Summation stays strictly p-ascending, so this
                            // is bit-exact -- only the load transaction WIDTH changes.
                            int p = 0;
                            ML_RZF_UNROLL(RZF_FACT_UNROLL_S0)
                            for (; p + 1 < j; p += 2) {
                                const float4 li = *reinterpret_cast<const float4*>(&Lc[ti + p]);
                                const float4 lj = *reinterpret_cast<const float4*>(&Lc[tj + p]);
                                s = c_sub(s, c_mul_conjb(make_float2(li.x, li.y), make_float2(lj.x, lj.y)));
                                s = c_sub(s, c_mul_conjb(make_float2(li.z, li.w), make_float2(lj.z, lj.w)));
                            }
                            if (p < j) s = c_sub(s, c_mul_conjb(Lc[ti + p], Lc[tj + p]));
                        } else {
                            ML_RZF_UNROLL(RZF_FACT_UNROLL_S0)
                            for (int p = 0; p < j; ++p)
                                s = c_sub(s, c_mul_conjb(Lc[ti + p], Lc[tj + p]));
                        }
                        const float lx = s.x * rljj, ly = s.y * rljj;
                        Lc[ti + j] = make_float2(lx, ly);
                        dacc += lx * lx + ly * ly;   // reaches column `lane` holding Sum_{p<lane}|L[lane][p]|^2
                    }
                    __syncwarp();                    // order warp-0's columns within the group
                }
            } else if (g >= GRP) {                   // solver warps: forward-solve the PREVIOUS group [g-GRP, g)
                for (int a = sn; a < N; a += (nt - 32)) {
                    for (int i = g - GRP; i < g; ++i) {
                        const int ti = PACK ? tri_off(i) : i * K;
                        float2 s = zs_ld<ZHALF>(Zs, i * ZLD + a);   // RHS h_n from pre-staged Zs (coalesced)
                        ML_RZF_UNROLL(RZF_FACT_UNROLL_S0)
                        for (int p = 0; p < i; ++p) s = c_sub(s, c_mul(Lc[ti + p], zs_ld<ZHALF>(Zs, p * ZLD + a)));
                        const float ri = invd[i];
                        zs_st<ZHALF>(Zs, i * ZLD + a, make_float2(s.x * ri, s.y * ri));
                    }
                }
            }
            __syncthreads();                         // publish group m's L columns AND group m-1's forward z
        }
        if (t >= 32) {
            const int gtail = ((K - 1) / GRP) * GRP; // start column of the final group
            for (int n = sn; n < N; n += (nt - 32)) {
                for (int i = gtail; i < K; ++i) {    // forward TAIL for antenna n
                    const int ti = PACK ? tri_off(i) : i * K;
                    float2 s = zs_ld<ZHALF>(Zs, i * ZLD + n);   // RHS h_n from pre-staged Zs (coalesced)
                    ML_RZF_UNROLL(RZF_FACT_UNROLL_S0)
                    for (int p = 0; p < i; ++p) s = c_sub(s, c_mul(Lc[ti + p], zs_ld<ZHALF>(Zs, p * ZLD + n)));
                    const float ri = invd[i];
                    zs_st<ZHALF>(Zs, i * ZLD + n, make_float2(s.x * ri, s.y * ri));
                }
                constexpr int BGRP = RZF_BACK_GRP_S0;
                if constexpr (K % BGRP == 0) {
                    for (int b = K - BGRP; b >= 0; b -= BGRP) {  // blocks top-down
                        float2 svt[BGRP];
                        #pragma unroll
                        for (int jj = 0; jj < BGRP; ++jj) svt[jj] = zs_ld<ZHALF>(Zs, (b + jj) * ZLD + n);
                        ML_RZF_UNROLL(RZF_FACT_UNROLL_S0)
                        for (int p = b + BGRP; p < K; ++p) {
                            const float2 zp = zs_ld<ZHALF>(Zs, p * ZLD + n);
                            const int tp0 = PACK ? tri_off(p) : p * K;
                            // The jj-loop is fully unrolled with compile-time indices, so once the
                            // even-padded rows make tp0+b+jj provably even, ptxas ALREADY fuses the
                            // adjacent Lc[tp0+b+jj] pairs into LDS.128 (verified in SASS) -- an
                            // explicit float4 here is a no-op. Left scalar so the source stays clear.
                            #pragma unroll
                            for (int jj = 0; jj < BGRP; ++jj)
                                svt[jj] = c_sub(svt[jj], c_mul_conja(Lc[tp0 + (b + jj)], zp));
                        }
                        #pragma unroll
                        for (int m = BGRP - 1; m >= 0; --m) {
                            const int im = b + m;
                            const float ri = invd[im];
                            const float2 ym = make_float2(svt[m].x * ri, svt[m].y * ri);
                            zs_st<ZHALF>(Zs, im * ZLD + n, ym);
                            const int tpm = PACK ? tri_off(im) : im * K;
                            #pragma unroll
                            for (int jj = 0; jj < m; ++jj)
                                svt[jj] = c_sub(svt[jj], c_mul_conja(Lc[tpm + (b + jj)], ym));
                        }
                    }
                } else {                             // K not divisible by BGRP: scalar recurrence fallback
                    #pragma unroll 8
                    for (int i = K - 1; i >= 0; --i) {
                        float2 s = zs_ld<ZHALF>(Zs, i * ZLD + n);
                        if constexpr (PACK) {
                            int tp = tri_off(i + 1);
                            for (int p = i + 1; p < K; ++p) { s = c_sub(s, c_mul_conja(Lc[tp + i], zs_ld<ZHALF>(Zs, p * ZLD + n))); tp += p + 1; }
                        } else {
                            for (int p = i + 1; p < K; ++p) s = c_sub(s, c_mul_conja(Lc[p * K + i], zs_ld<ZHALF>(Zs, p * ZLD + n)));
                        }
                        const float ri = invd[i];
                        zs_st<ZHALF>(Zs, i * ZLD + n, make_float2(s.x * ri, s.y * ri));
                    }
                }
            }
        }
        __syncthreads();
    } else {
        constexpr int GRP = RZF_STAGE0_GRP_K16;      // columns of Cholesky per CTA barrier (K16-tuned)
        const int lane = t;                          // warp-0 lane (used only when t < 32)
        const int sn = t - 32;                       // this solver thread's first antenna
        float dacc = 0.0f;                           // row `lane`'s running diagonal sum (warp 0)
#if RZF_STAGE0_FACT_CTJ
        #pragma unroll
#endif
        for (int g = 0; g < K; g += GRP) {
            if (t < 32) {                            // warp 0: factorize columns [g, g+GRP) (fold diagonal)
#if RZF_STAGE0_FACT_CTJ
                #pragma unroll
#endif
                for (int j = g; j < g + GRP && j < K; ++j) {
                    const int tj = PACK ? tri_off(j) : j * K;
                    // Diagonal special-function chain collapse (K16; see STAGE=true site above):
                    // broadcast rsqrtf(x)=1/L[j][j] directly, dropping the per-lane post-shfl
                    // MUFU.RCP off warp-0's serial-Cholesky critical path. invd[j] and the stored
                    // L diagonal shift ~2 ULP; accuracy-gated by Gate-1/Gate-2.
                    const float xj_ = fmaxf(Lc[tj + j].x - dacc, Cfg::kDiagEps);
                    const float rljj_own = rsqrtf(xj_);
                    const float rljj = __shfl_sync(0xffffffffu, rljj_own, j);   // broadcast the reciprocal itself
                    __syncwarp(); // Finish diagonal reads before its owner overwrites shared L.
                    if (lane == j) {
                        Lc[tj + j] = make_float2(xj_ * rljj_own, 0.0f);
                        invd[j] = rljj;
                    }
                    if (lane > j && lane < K) {      // lane l>j owns row l (K16: lanes >=K own no row)
                        const int ti = PACK ? tri_off(lane) : lane * K;
                        float2 s = Lc[ti + j];
                        ML_RZF_UNROLL(RZF_FACT_UNROLL_S0)
                        for (int p = 0; p < j; ++p)
                            s = c_sub(s, c_mul_conjb(Lc[ti + p], Lc[tj + p]));
                        const float lx = s.x * rljj, ly = s.y * rljj;
                        Lc[ti + j] = make_float2(lx, ly);
                        dacc += lx * lx + ly * ly;   // reaches column `lane` holding Sum_{p<lane}|L[lane][p]|^2
                    }
                    __syncwarp();                    // order warp-0's columns within the group
                }
            } else if (g >= GRP) {                   // solver warps: forward-solve the PREVIOUS group [g-GRP, g)
                for (int a = sn; a < N; a += (nt - 32)) {
                    for (int i = g - GRP; i < g; ++i) {
                        const int ti = PACK ? tri_off(i) : i * K;
                        float2 s = zs_ld<ZHALF>(Zs, i * ZLD + a);   // RHS h_n from pre-staged Zs (coalesced)
                        ML_RZF_UNROLL(RZF_FACT_UNROLL_S0)
                        for (int p = 0; p < i; ++p) s = c_sub(s, c_mul(Lc[ti + p], zs_ld<ZHALF>(Zs, p * ZLD + a)));
                        const float ri = invd[i];
                        zs_st<ZHALF>(Zs, i * ZLD + a, make_float2(s.x * ri, s.y * ri));
                    }
                }
            }
            __syncthreads();                         // publish group m's L columns AND group m-1's forward z
        }
        if (t >= 32) {
            const int gtail = ((K - 1) / GRP) * GRP; // start column of the final group
            for (int n = sn; n < N; n += (nt - 32)) {
                for (int i = gtail; i < K; ++i) {    // forward TAIL for antenna n
                    const int ti = PACK ? tri_off(i) : i * K;
                    float2 s = zs_ld<ZHALF>(Zs, i * ZLD + n);   // RHS h_n from pre-staged Zs (coalesced)
                    ML_RZF_UNROLL(RZF_FACT_UNROLL_S0)
                    for (int p = 0; p < i; ++p) s = c_sub(s, c_mul(Lc[ti + p], zs_ld<ZHALF>(Zs, p * ZLD + n)));
                    const float ri = invd[i];
                    zs_st<ZHALF>(Zs, i * ZLD + n, make_float2(s.x * ri, s.y * ri));
                }
                constexpr int BGRP = RZF_BACK_GRP_K16;
                if constexpr (K % BGRP == 0) {
                    for (int b = K - BGRP; b >= 0; b -= BGRP) {  // blocks top-down
                        float2 svt[BGRP];
                        #pragma unroll
                        for (int jj = 0; jj < BGRP; ++jj) svt[jj] = zs_ld<ZHALF>(Zs, (b + jj) * ZLD + n);
                        ML_RZF_UNROLL(RZF_FACT_UNROLL_S0)
                        for (int p = b + BGRP; p < K; ++p) {
                            const float2 zp = zs_ld<ZHALF>(Zs, p * ZLD + n);
                            const int tp0 = PACK ? tri_off(p) : p * K;
                            // The jj-loop is fully unrolled with compile-time indices, so once the
                            // even-padded rows make tp0+b+jj provably even, ptxas ALREADY fuses the
                            // adjacent Lc[tp0+b+jj] pairs into LDS.128 (verified in SASS) -- an
                            // explicit float4 here is a no-op. Left scalar so the source stays clear.
                            #pragma unroll
                            for (int jj = 0; jj < BGRP; ++jj)
                                svt[jj] = c_sub(svt[jj], c_mul_conja(Lc[tp0 + (b + jj)], zp));
                        }
                        #pragma unroll
                        for (int m = BGRP - 1; m >= 0; --m) {
                            const int im = b + m;
                            const float ri = invd[im];
                            const float2 ym = make_float2(svt[m].x * ri, svt[m].y * ri);
                            zs_st<ZHALF>(Zs, im * ZLD + n, ym);
                            const int tpm = PACK ? tri_off(im) : im * K;
                            #pragma unroll
                            for (int jj = 0; jj < m; ++jj)
                                svt[jj] = c_sub(svt[jj], c_mul_conja(Lc[tpm + (b + jj)], ym));
                        }
                    }
                } else {                             // K not divisible by BGRP: scalar recurrence fallback
                    for (int i = K - 1; i >= 0; --i) {   // back: L^H y = z  (same thread -> no barrier vs forward)
                        float2 s = zs_ld<ZHALF>(Zs, i * ZLD + n);
                        if constexpr (PACK) {
                            int tp = tri_off(i + 1);
                            for (int p = i + 1; p < K; ++p) {
                                s = c_sub(s, c_mul_conja(Lc[tp + i], zs_ld<ZHALF>(Zs, p * ZLD + n)));
                                tp += p + 1;
                            }
                        } else {
                            for (int p = i + 1; p < K; ++p) s = c_sub(s, c_mul_conja(Lc[p * K + i], zs_ld<ZHALF>(Zs, p * ZLD + n)));
                        }
                        const float ri = invd[i];
                        zs_st<ZHALF>(Zs, i * ZLD + n, make_float2(s.x * ri, s.y * ri));
                    }
                }
            }
        }
        __syncthreads();
    }  // end else (K16 factorization<->forward-solve overlap; K32 overlap above; both bit-exact, STAGE=false)

    // 5) column (per-stream) norm + total-power normalization; V[n,k] = conj(Y[k]).
    const float inv_sqrtK = rsqrtf(static_cast<float>(K));
    const int warp   = t >> 5;
    const int lane   = t & 31;
    const int nWarps = nt >> 5;
    float pcse = 0.0f;                          // STAGE=true: total power via the colnorm CSE below
    for (int k = warp; k < K; k += nWarps) {   // one warp per column (k uniform over the warp)
        float acc = 0.0f;
        #pragma unroll
        for (int n = lane; n < N; n += 32) {   // consecutive lanes -> consecutive banks (conflict-free)
            float2 z = zs_ld<ZHALF>(Zs, k * ZLD + n);
            acc += z.x * z.x + z.y * z.y;
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        if (lane == 0) {
            const float scale = inv_sqrtK * rsqrtf(acc + Cfg::kNormEps);
            cn[k] = scale;                     // column scale
            pcse += scale * scale * acc;
        }
    }
    __syncthreads();
    const float sf = sqrtf(Cfg::kPTotal / (block_reduce_sum(red, pcse) + Cfg::kNormEps));
    #pragma unroll 4
    for (int e = t; e < N * K; e += nt) {           // e = n*K + k -> coalesced V write
        const int n = e / K, k = e % K;
        float2 z = zs_ld<ZHALF>(Zs, k * ZLD + n);    // RAW solve vector, padded stride ZLD (conflict-reduced)
        const float s = cn[k] * sf;                 // fused per-column norm * total-power scale
        // (__half2*, the pipeline's V-traffic lever) by the terminal buffer's dtype.
        v_store_out(V, e, make_float2(z.x * s, -z.y * s));
    }
}

}  // namespace layers
}  // namespace ml_bfw_1

#endif // CUPHY_ML_BFW_MODEL_RZF_CHOL_H_INCLUDED_

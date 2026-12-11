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

// pg::aux — WMMSE aux (S,T) launcher for the pipeline-graph probe.
// wmmse_aux_kernel below is copied verbatim from samples/cuda/wmmse_aux.cu (STAGE
// template), launched at wpb=1 + staged as that sample does. The default path is
// wmmse_aux_kernel_mw (WARPS warps cooperating on one sample); the standalone sample
// carries the same kernel behind --warps (default 8), so `wmmse_aux` and this stage
// stay comparable -- keep the two copies in sync when either changes.
// See 26-7-2026-profiling.md section (6).
#include "include/physics/wmmse_aux_shared.h"
#include "wmmse_aux.h"

#include "pipeline_launch.h"
#include "ml_bfw_model.h"

#include <cuda_fp16.h>

#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace {

__device__ __forceinline__ float2 h_ld(const float2* __restrict__ H, size_t i) { return H[i]; }
__device__ __forceinline__ float2 h_ld(const __half2* __restrict__ H, size_t i) {
    return __half22float2(H[i]);
}

// verbatim copy of wmmse_aux_kernel (see samples/cuda/wmmse_aux/wmmse_aux.cu).
// PADDED=true writes each UE's D x D result straight into the body's dMax x dMax
// zero-padded S0/T0 slot (stride dMax) instead of the compact flat block, so the
// unified pipeline drops the separate op_pad conversion (see pg::aux_pad).
template <class Cfg, int WPB, bool STAGE = true, bool PADDED = false>
__global__ void wmmse_aux_kernel(const float2* __restrict__ H, const float2* __restrict__ V,
                                 float noise, float2* __restrict__ Sout, float2* __restrict__ Tout,
                                 int nbatch, int dMax = 0) {
    constexpr int N = Cfg::kNAnt;
    constexpr int K = Cfg::kK;
    __shared__ float2 HVsh[WPB * K * K];

    constexpr size_t kBaseSmem = sizeof(HVsh);
    constexpr size_t kStageSmem = 2u * static_cast<size_t>(WPB) * N * K * sizeof(float2);
    constexpr bool kStage = STAGE && ((kBaseSmem + kStageSmem) <= (90u * 1024u));
    __shared__ float2 Hs[kStage ? WPB * N * K : 1];
    __shared__ float2 Vs[kStage ? WPB * N * K : 1];

    const int w = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * WPB + w;
    if (b >= nbatch) return;

    const size_t hoff = static_cast<size_t>(b) * N * K;
    // Padded output blocks are dMax x dMax per UE (only the D x D corner written);
    // flat output blocks are D x D. Compile-time fold when PADDED=false.
    const int oBlk = PADDED ? dMax * dMax : Cfg::kDStreams * Cfg::kDStreams;
    const size_t ooff = static_cast<size_t>(b) * Cfg::kNUe * oBlk;
    const float2* Hin = H + hoff;
    const float2* Vin = V + hoff;
    if constexpr (kStage) {
        float2* hs = Hs + w * N * K;
        float2* vs = Vs + w * N * K;
        for (int e = lane; e < N * K; e += 32) {
            hs[e] = H[hoff + e];
            vs[e] = V[hoff + e];
        }
        __syncwarp();
        Hin = hs;
        Vin = vs;
    }
    // ROUND16: round the float2 operands through fp16 so this warp-per-sample path
    // stays bit-exact with the fp16-staged multi-warp kernel (Gate-1 criterion 2).
    ml_bfw_1::layers::wmmse_aux_warp<Cfg, float2, true, PADDED>(Hin, Vin, noise, Sout + ooff,
                                                             Tout + ooff, HVsh + w * K * K, lane,
                                                             dMax);
}

// Load one V element into the fp16 WMMA re/im planes. Overloaded on the global V
// dtype: float2 (exact fp32, rounded here exactly as the kernel always did) or
// __half2 (V already stored fp16 by the writer -- rZF / Woodbury -- so the value is
// bit-identical to __float2half_rn(fp32 V), just read at HALF the DRAM bytes on this
// DRAM-bound kernel). The __half2 path is the m3 pipeline's V-traffic lever.
__device__ __forceinline__ void aux_v_planes(const float2* __restrict__ V, size_t i, __half* Vre,
                                             __half* Vim, int e) {
    const float2 v = V[i];
    Vre[e] = __float2half_rn(v.x);
    Vim[e] = __float2half_rn(v.y);
}
__device__ __forceinline__ void aux_v_planes(const __half2* __restrict__ V, size_t i, __half* Vre,
                                             __half* Vim, int e) {
    const __half2 v = V[i];
    Vre[e] = __low2half(v);
    Vim[e] = __high2half(v);
}

[[maybe_unused]] __device__ __forceinline__ float2 h_val(float2 h) { return h; }
__device__ __forceinline__ float2 h_val(__half2 h) { return __half22float2(h); }
[[maybe_unused]] __device__ __forceinline__ void aux_v_planes_val(float2 v, __half* Vre, __half* Vim, int e) {
    Vre[e] = __float2half_rn(v.x);
    Vim[e] = __float2half_rn(v.y);
}
__device__ __forceinline__ void aux_v_planes_val(__half2 v, __half* Vre, __half* Vim, int e) {
    Vre[e] = __low2half(v);
    Vim[e] = __high2half(v);
}

template <class Cfg, int WARPS, class HIN, class VIN>
__device__ __forceinline__ void wmmse_aux_hv_wmma_pipe(
    const HIN* __restrict__ H, const VIN* __restrict__ V, size_t hoff,
    __half* __restrict__ Hre, __half* __restrict__ Him, __half* __restrict__ Vre,
    __half* __restrict__ Vim, float2* __restrict__ HVsh, float* __restrict__ scratch, int tid) {
    using namespace nvcuda::wmma;
    constexpr int N = Cfg::kNAnt;
    constexpr int K = Cfg::kK;
    constexpr int LDS = ml_bfw_1::layers::aux_plane_ld<K>();
    constexpr int MT = K / 16;               // 16x16 output tiles per dim (1 or 2)
    constexpr int NTILES = MT * MT;
    constexpr int NK = N / 16;               // antenna slabs / contraction steps (4)
    constexpr int NT = WARPS * 32;
    constexpr int TPW = (NTILES + WARPS - 1) / WARPS;
    constexpr int SLAB = 16 * K;             // plane elements in one antenna-slab
    constexpr int EPT = (SLAB + NT - 1) / NT;  // slab elements staged per thread
    const int warp = tid >> 5;

    HIN hb[EPT];
    VIN vb[EPT];
    auto prefetch = [&](int s) {
        TIN_UNROLL
        for (int q = 0; q < EPT; ++q) {
            const int e = tid + q * NT;
            if (EPT * NT == SLAB || e < SLAB) {
                const size_t ge = hoff + static_cast<size_t>(s) * SLAB + e;
                hb[q] = H[ge];
                vb[q] = V[ge];
            }
        }
    };
    auto publish = [&](int s) {
        TIN_UNROLL
        for (int q = 0; q < EPT; ++q) {
            const int e = tid + q * NT;
            if (EPT * NT == SLAB || e < SLAB) {
                const int la = e / K;            // local antenna 0..15 within slab
                const int a = e - la * K;        // column 0..K-1
                const int pe = (s * 16 + la) * LDS + a;
                const float2 h = h_val(hb[q]);
                Hre[pe] = __float2half_rn(h.x);
                Him[pe] = __float2half_rn(h.y);
                aux_v_planes_val(vb[q], Vre, Vim, pe);
            }
        }
    };

    prefetch(0);
    publish(0);
    __syncthreads();

    fragment<accumulator, 16, 16, 16, float> accRR[TPW], accII[TPW], accRI[TPW], accIR[TPW];
    TIN_UNROLL
    for (int j = 0; j < TPW; ++j) {
        fill_fragment(accRR[j], 0.0f);
        fill_fragment(accII[j], 0.0f);
        fill_fragment(accRI[j], 0.0f);
        fill_fragment(accIR[j], 0.0f);
    }

    TIN_UNROLL
    for (int nt = 0; nt < NK; ++nt) {
        if (nt + 1 < NK) prefetch(nt + 1);   // issue slab nt+1's cold load NOW (in flight)
        TIN_UNROLL
        for (int j = 0; j < TPW; ++j) {       // MMA slab nt for every tile this warp owns
            const int t = warp + j * WARPS;
            if (t >= NTILES) break;
            const int atile = t / MT, ktile = t % MT;
            const int ho = nt * 16 * LDS + atile * 16;
            const int vo = nt * 16 * LDS + ktile * 16;
            fragment<matrix_a, 16, 16, 16, __half, col_major> hRe, hIm;
            fragment<matrix_b, 16, 16, 16, __half, row_major> vRe, vIm;
            load_matrix_sync(hRe, Hre + ho, LDS);
            load_matrix_sync(hIm, Him + ho, LDS);
            load_matrix_sync(vRe, Vre + vo, LDS);
            load_matrix_sync(vIm, Vim + vo, LDS);
            mma_sync(accRR[j], hRe, vRe, accRR[j]);
            mma_sync(accII[j], hIm, vIm, accII[j]);
            mma_sync(accRI[j], hRe, vIm, accRI[j]);
            mma_sync(accIR[j], hIm, vRe, accIR[j]);
        }
        if (nt + 1 < NK) publish(nt + 1);
        __syncthreads();   // slab nt+1 visible before its MMA; slab-nt reads retired
    }

    float* __restrict__ HVre = scratch;
    float* __restrict__ HVim = scratch + K * K;
    TIN_UNROLL
    for (int j = 0; j < TPW; ++j) {
        const int t = warp + j * WARPS;
        if (t >= NTILES) break;
        const int atile = t / MT, ktile = t % MT;
        TIN_UNROLL
        for (int i = 0; i < accRR[j].num_elements; ++i) {
            accRR[j].x[i] -= accII[j].x[i];   // Re
            accRI[j].x[i] += accIR[j].x[i];   // Im
        }
        store_matrix_sync(HVre + atile * 16 * K + ktile * 16, accRR[j], K, mem_row_major);
        store_matrix_sync(HVim + atile * 16 * K + ktile * 16, accRI[j], K, mem_row_major);
    }
    __syncthreads();  // all tiles stored to HVre/HVim
    constexpr int HVLD = ml_bfw_1::layers::aux_hv_ld<K>();
    for (int e = tid; e < K * K; e += NT) {
        const int r = e / K, c = e - r * K;
        HVsh[r * HVLD + c] = make_float2(HVre[e], HVim[e]);
    }
}

// Multi-warp variant: WARPS warps cooperate on ONE sample, sharing a single
// staged copy of H/V. The staging buffers are what caps occupancy; sharing them
// across WARPS warps buys parallelism at no extra smem (gen0: 40 KB -> 2 CTA/SM).
// The per-UE d x d solves stay on warp 0 (~6% of the work, NU <= 32 fits a warp).
//
// The big HV GEMM (~90% of the layer FLOPs) is retired on the fp16 TENSOR CORES
// (wmmse_aux_hv_wmma) rather than the scalar-FMA CUDA-core chain that ncu flags
// as the kernel's latency bound. H/V are staged de-interleaved into four fp16
// planes (Hre/Him/Vre/Vim) so a WMMA fragment loads a contiguous tile; a single
// shared `pool` (float2[N*LDS], LDS=K+8 padded to kill the ldmatrix bank conflict)
// backs the four planes and, after the HV barrier, is reused as the K*K re/im
// output scratch AND the interleaved HVsh, so the footprint DROPS to ~20 KB/CTA
// at K32 (no separate HVsh) while staying at the 4 CTA/SM register cap.
// fp16 inputs, fp32 accumulate: same numeric envelope as the prior fp16-staged
// GEMM, gated by Gate-1 L2. Mirrors samples/cuda/wmmse_aux/wmmse_aux.cu.
template <class Cfg, int WARPS, bool PADDED = false, class VIN = float2, bool FEATS = false,
          class HIN = float2, bool PIPE = false, bool MIXED = false>
__global__ __launch_bounds__(WARPS * 32) void wmmse_aux_kernel_mw(
    const HIN* __restrict__ H, const VIN* __restrict__ V, float noise,
    float2* __restrict__ Sout, float2* __restrict__ Tout, int nbatch, int dMax = 0,
    __half* __restrict__ feats_var = nullptr, int featStride = 0,
    const int* __restrict__ offsets = nullptr, int offsetStride = 0) {
    constexpr int N = Cfg::kNAnt;
    constexpr int K = Cfg::kK;
    constexpr int LDS = ml_bfw_1::layers::aux_plane_ld<K>();  // padded plane stride
    // One pool backs the four PADDED fp16 planes (4*N*LDS halfs); after the HV
    // barrier it is reused as the K*K re/im float scratch (HVre/HVim, first 2*K*K
    // floats) PLUS the interleaved HVsh float2 output (next K*K float2), so HVsh
    // needs no separate allocation. Net shared 24.6 -> 20 KB at K32 while the +8
    // padding kills the ldmatrix bank conflict: 4 CTA/SM (register cap) unchanged.
    __shared__ __align__(16) float2 pool[N * LDS];
    __half* Hre = reinterpret_cast<__half*>(pool);
    __half* Him = Hre + N * LDS;
    __half* Vre = Him + N * LDS;
    __half* Vim = Vre + N * LDS;
    float2* HVsh = pool + K * K;  // interleaved HV output in the pool tail (post-barrier)

    const int b = blockIdx.x;
    if (b >= nbatch) return;
    const int tid = threadIdx.x;
    constexpr int NT = WARPS * 32;

    const size_t hoff = static_cast<size_t>(b) * N * K;
    // dMax x dMax padded blocks (PADDED, only D x D corner written) or D x D flat.
    const int oBlk = PADDED ? dMax * dMax : Cfg::kDStreams * Cfg::kDStreams;
    const size_t ooff = static_cast<size_t>(b) * Cfg::kNUe * oBlk;
    if constexpr (PIPE) {
        wmmse_aux_hv_wmma_pipe<Cfg, WARPS, HIN, VIN>(H, V, hoff, Hre, Him, Vre, Vim, HVsh,
                                                     reinterpret_cast<float*>(pool), tid);
        __syncthreads();
    } else {
        for (int e = tid; e < N * K; e += NT) {
            const int n = e / K, a = e - n * K;
            const int pe = n * LDS + a;   // padded plane offset; global read stays coalesced
            const float2 h = h_ld(H, hoff + e);
            Hre[pe] = __float2half_rn(h.x);
            Him[pe] = __float2half_rn(h.y);
            aux_v_planes(V, hoff + e, Vre, Vim, pe);   // fp32 (round here) or fp16 (read half the bytes)
        }
        __syncthreads();

        ml_bfw_1::layers::wmmse_aux_hv_wmma<Cfg, WARPS>(Hre, Him, Vre, Vim, HVsh,
                                                      reinterpret_cast<float*>(pool), tid);
        __syncthreads();
    }

    constexpr int KVAR = 4 * Cfg::kDStreams * Cfg::kDStreams;
    __half* Fsh = reinterpret_cast<__half*>(pool);  // nUe*KVAR halfs in the freed pool head
    const int* sampleOffsets = nullptr;
    if constexpr (MIXED) sampleOffsets = offsets + static_cast<size_t>(b) * offsetStride;
    if constexpr (FEATS && MIXED) {
        for (int e = tid; e < Cfg::kNUe * KVAR; e += NT) Fsh[e] = __float2half(0.0f);
        __syncthreads();
    }
    // Rank-1/2 canvases keep the single-warp solve: their small closed forms
    // do not amortize rank dispatch, which regressed large partial workloads.
    if constexpr (MIXED && K == 4 * Cfg::kNUe) {
        static_assert(WARPS >= 4, "Mixed AUX assigns one warp per rank");
        const int warp = tid / 32, lane = tid % 32;
        // Keep the canvas rank on warp zero without another dependent global
        // load. Other ranks run independently; rank-one workers also clear absent
        // UE slots. This is a permutation of four warps for every supported canvas.
        constexpr int firstRank = K / Cfg::kNUe;
#define MLBF_AUX_RANK(R) \
        if (warp == ((R) == firstRank ? 0 : ((R) < firstRank ? (R) : (R) - 1))) \
        { \
            ml_bfw_1::layers::wmmse_aux_per_ue_mixed< \
                Cfg, PADDED, FEATS, ml_bfw_1::layers::aux_hv_ld<K>(), R>( \
                HVsh, noise, Sout + ooff, Tout + ooff, lane, sampleOffsets, dMax, \
                FEATS ? Fsh : nullptr, 0); \
        }
        MLBF_AUX_RANK(1);
        MLBF_AUX_RANK(2);
        MLBF_AUX_RANK(3);
        MLBF_AUX_RANK(4);
#undef MLBF_AUX_RANK
    } else if (tid < 32) {
        if constexpr (MIXED)
            ml_bfw_1::layers::wmmse_aux_per_ue_mixed<
                Cfg, PADDED, FEATS, ml_bfw_1::layers::aux_hv_ld<K>()>(
                HVsh, noise, Sout + ooff, Tout + ooff, tid, sampleOffsets, dMax,
                FEATS ? Fsh : nullptr, 0);
        else
            ml_bfw_1::layers::wmmse_aux_per_ue<
                Cfg, PADDED, FEATS, ml_bfw_1::layers::aux_hv_ld<K>()>(
                HVsh, noise, Sout + ooff, Tout + ooff, tid, dMax,
                FEATS ? Fsh : nullptr, 0);
    }
    if constexpr (FEATS) {
        __syncthreads();  // Fsh fully packed before the block-wide coalesced copy
        const int fstride = (featStride > 0) ? featStride : KVAR;
        __half* g = feats_var + static_cast<size_t>(b) * Cfg::kNUe * fstride;
        for (int e = tid; e < Cfg::kNUe * KVAR; e += NT) {
            const int u = e / KVAR, c = e - u * KVAR;
            g[static_cast<size_t>(u) * fstride + c] = Fsh[e];  // consecutive c -> consecutive g
        }
    }
}

/** Rank-four AUX keeps two cooperating warps to reduce per-CTA registers.
 * Other generic ranks retain eight; rank-two overrides use their own ladder.
 */
template <class Cfg>
inline constexpr int kAuxGenericWarps = Cfg::kDStreams == 4 ? 2 : 8;

/** Mixed rank-four canvases need one warp per rank; other K16 layouts keep eight. */
template <class Cfg>
inline constexpr int kAuxMixedWarps = Cfg::kK == 32 || Cfg::kK == 4 * Cfg::kNUe ? 4 : 8;

/** Load one host-linked AUX specialization in the caller's current context. */
template <auto Kernel>
[[nodiscard]] bool preload_aux_kernel() {
    const auto function = ml_bfw_1::kernel_function<Kernel>();
    return function != nullptr
        && cuFuncLoad(reinterpret_cast<CUfunction>(function)) == CUDA_SUCCESS;
}

/** Resolve the same generic variants used by the four public AUX overloads. */
template <class Cfg>
[[nodiscard]] bool preload_aux_rank4() {
    constexpr int Warps = kAuxGenericWarps<Cfg>;
    const bool flat = preload_aux_kernel<wmmse_aux_kernel_mw<Cfg, Warps>>();
    const bool padded = preload_aux_kernel<wmmse_aux_kernel_mw<Cfg, Warps, true>>();
    const bool halfV = preload_aux_kernel<
        wmmse_aux_kernel_mw<Cfg, Warps, true, __half2, false>>();
    const bool halfHV = preload_aux_kernel<
        wmmse_aux_kernel_mw<Cfg, Warps, true, __half2, false, __half2, true>>();
    return flat && padded && halfV && halfHV;
}

/** Load both feature-output choices and both channel types for a mixed canvas. */
template <class Cfg>
[[nodiscard]] bool preload_aux_mixed() {
    constexpr int Warps = kAuxMixedWarps<Cfg>;
    const bool floatH = preload_aux_kernel<
        wmmse_aux_kernel_mw<Cfg, Warps, true, __half2, false, float2, false, true>>();
    const bool floatHFeatures = preload_aux_kernel<
        wmmse_aux_kernel_mw<Cfg, Warps, true, __half2, true, float2, false, true>>();
    const bool halfH = preload_aux_kernel<
        wmmse_aux_kernel_mw<Cfg, Warps, true, __half2, false, __half2, true, true>>();
    const bool halfHFeatures = preload_aux_kernel<
        wmmse_aux_kernel_mw<Cfg, Warps, true, __half2, true, __half2, true, true>>();
    return floatH && floatHFeatures && halfH && halfHFeatures;
}

// ── (K, nUe) -> compile-time (bucket, D) resolution ───────────────────────────
// The caller describes the problem AS LAID OUT: K total streams over nUe UE slots,
// uniform per-UE rank D = K/nUe. The kernel is templated on (bucket, D) instead
// (see AuxCfg), with the UE count derived as bucket/D -- so resolution must agree
// with that derivation, or the kernel would write a different number of UE slots
// than the caller allocated in S0pad/T0pad.
//
// Consequence worth stating: a problem SMALLER than a bucket must be presented
// zero-padded UP to the bucket, both in K and in nUe. 4 UEs x 2 streams is passed
// as K=16, nUe=8 with UEs 4..7 zeroed -- not as K=8, nUe=4 -- because the output
// buffer really does have 8 slots. This mirrors pg::rzf's bucket-stride contract.
// (Unlike rZF, aux needs no separate "true K": it has no K-dependent normalization,
// so zero columns contribute exactly zero and there is nothing to rescale.)
struct AuxSel {
    int bucket;   // 16 or 32: AuxCfg's BUCKET_K
    int d;        // 1..4: uniform per-UE rank
};

bool aux_resolve(int K, int nUe, AuxSel& sel, const char*& why) {
    if (K <= 0 || nUe <= 0) { why = "K and nUe must be positive";                      return false; }
    if (K > 32)             { why = "K exceeds 32, the largest bucket";                return false; }
    if (K % nUe != 0)       { why = "K is not a multiple of nUe (mixed rank is P3)";   return false; }
    sel.d = K / nUe;
    if (sel.d > 4)          { why = "per-UE rank exceeds 4";                           return false; }
    sel.bucket = (K <= 16) ? 16 : 32;
    // EXACT, not bucket/D == nUe. That form is a truncating divide on both sides
    // and two truncations can agree while the configuration is unservable: at
    // K=16, nUe=5 it computes D = 16/5 = 3 and then 16/3 = 5, which matches nUe
    // and admits a rank-3 problem whose UE slots cover 15 of the bucket's 16
    // streams. AuxCfg then derives kNUe = 5 and the kernel writes 5 UE blocks
    // while the caller's S0pad/T0pad are strided by the bucket, leaving stream 15
    // an ORPHAN -- owned by no UE, written by nothing, and read by the physics as
    // whatever the buffer held.
    //
    // pg::phys has the same expression and is saved from it only by the separate
    // kPhysRankSupported guard, which is why it rejected rank 3 while aux
    // accepted it. Requiring nUe * D to land on the bucket exactly makes the two
    // resolvers agree, and makes the reason the true one: not "no
    // instantiation", but "these UE slots do not tile the bucket". For every D
    // that does divide the bucket -- 1, 2 and 4, i.e. everything served -- the
    // two forms are identical, so nothing that works changes.
    if (nUe * sel.d != sel.bucket) {
        why = "nUe * D does not tile the bucket exactly; present the problem "
              "zero-padded up to the bucket (rank 3 lands here: it leaves 1 "
              "orphan stream on the 16 bucket and 2 on the 32)";
        return false;
    }
    return true;
}

// Hard stop instead of the silent fallback this dispatch used to have. The old
// `K == 16 ? L16 : L32` test keyed on the total alone, so a rank-1 problem (16x1,
// K=16) picked the 8-UE/2x2-block L16 config and returned a STRUCTURALLY WRONG
// answer with no diagnostic. Unsupported topology is rejected before enqueue;
// immediate CUDA failures from the supported launch path are recorded by the
// common launch chain and returned by the model runtime.
[[noreturn]] void aux_unsupported(const char* fn, int K, int nUe, const char* why) {
    char msg[320];
    std::snprintf(msg, sizeof(msg),
                  "%s: unsupported aux config K=%d nUe=%d (%s). Supported: D=K/nUe in "
                  "{1, 2, 4} and nUe * D == bucket, where bucket = 16 for K<=16 else 32.",
                  fn, K, nUe, why);
    throw std::invalid_argument(msg);
}

// Expand LAUNCH over the four generic (bucket, D) points. D=2 is deliberately NOT
// here: it keeps its own fully-specialized ladder (warp-count sweep, fp16 operand
// variants, feature fusion) so the tuned 8x2 / 16x2 paths are untouched. The
// generic points use a fixed warp count and no feature fusion.
//
// D=3 had a case here and no longer does. It was only ever reachable because
// aux_resolve's bucket/D test truncated in its favour; the resolver is exact now
// and AuxCfg asserts the divisibility, so there is nothing left to dispatch to.
// The `default: break;` arms are what a resolver-dispatch disagreement lands on,
// and the callers below treat a launch that did not happen as unsupported.
#define TIN_AUX_GENERIC(SEL, LAUNCH)                     \
    do {                                                 \
        using namespace ml_bfw_1::samples::wmmse_aux;      \
        if ((SEL).bucket == 16) {                        \
            switch ((SEL).d) {                           \
                case 1: LAUNCH(AuxCfg16D1); break;       \
                case 4: LAUNCH(AuxCfg16D4); break;       \
                default: break;                          \
            }                                            \
        } else {                                         \
            switch ((SEL).d) {                           \
                case 1: LAUNCH(AuxCfg32D1); break;       \
                case 4: LAUNCH(AuxCfg32D4); break;       \
                default: break;                          \
            }                                            \
        }                                                \
    } while (0)

// The le0 variant-feature fusion packs KVAR = 4*D*D halfs per UE, which only lines
// up with the body's kFeaturePacking at D=2. Generalizing that is P5 (feature
// packing for rank > 2), so refuse it here rather than write a mislaid feature row.
void aux_reject_feats(const char* fn, int d) {
    char msg[224];
    std::snprintf(msg, sizeof(msg),
                  "%s: feats_var fusion is only available at D=2 (got D=%d); the body's "
                  "feature packing for rank != 2 is not implemented yet.", fn, d);
    throw std::invalid_argument(msg);
}

}  // namespace

namespace pg {

bool preload_aux(int maxBucket) noexcept {
    if (maxBucket != 16 && maxBucket != 32)
    {
        return false;
    }
    try {
        using namespace ml_bfw_1::samples::wmmse_aux;
        bool ready = preload_aux_mixed<AuxMixed16N8>();
        ready = preload_aux_mixed<AuxMixed16N16>() && ready;
        if constexpr(ML_BFW_MODEL_MAX_RANK >= 4)
        {
            ready = preload_aux_rank4<AuxCfg16D4>() && ready;
            ready = preload_aux_mixed<AuxMixed16N4>() && ready;
            if(maxBucket == 32)
            {
                ready = preload_aux_rank4<AuxCfg32D4>() && ready;
            }
        }
        if(maxBucket == 32)
        {
            ready = preload_aux_mixed<AuxMixed32N8>() && ready;
            ready = preload_aux_mixed<AuxMixed32N16>() && ready;
        }
        return ready;
    } catch (...) {
        return false;
    }
}

void aux(int K, const float2* H, const float2* V, float noise, float2* Sout, float2* Tout,
         int batch, cudaStream_t st, int nUe) {
    using L16 = ml_bfw_1::samples::wmmse_aux::AuxConfig16;
    using L32 = ml_bfw_1::samples::wmmse_aux::AuxConfig;
    // nUe == 0 keeps the legacy two-argument call shape, where rank 2 was implied.
    const int nUeEff = (nUe > 0) ? nUe : K / 2;
    AuxSel sel{};
    const char* why = "";
    if (!aux_resolve(K, nUeEff, sel, why)) aux_unsupported("pg::aux", K, nUeEff, why);
    // STAGE stays on at every batch. The single-warp block spends 40 KB of smem on
    // the H/V staging (K32), which caps achieved occupancy at 4.1% (ncu @B816), but
    // unstaging measures *worse* at all six points (+11..+109 us): the K-fold reuse
    // of each H/V element is worth far more than the extra CTAs/SM. Knob kept for
    // re-measuring; the real lever here was ILP inside the HV loop, not occupancy.
    static const int kStageEnv = [] {
        const char* e = std::getenv("TIN_AUX_STAGE");
        return e ? std::atoi(e) : 1;
    }();
    // Warps cooperating per sample. 1 = the original warp-per-sample kernel.
    // 8 measured best at all six points (L32/B816 -8.1%, L32/B408 -10%, and still
    // -1.8% at L16/B136); 16 gives nothing back and regresses L16/B408+.
    static const int kWarpsEnv = [] {
        const char* e = std::getenv("TIN_AUX_WARPS");
        return e ? std::atoi(e) : 8;
    }();
    const bool stage = kStageEnv != 0;

    // Generic rank: one path with the statically selected warp count. The env knobs
    // and the warp-per-sample kernel below stay exclusive to the tuned D=2 points.
    if (sel.d != 2) {
#define TIN_AUX_GEN(CFG) \
    (void)ml_bfw_1::launch_kernel<wmmse_aux_kernel_mw<CFG, kAuxGenericWarps<CFG>>>( \
        dim3(batch), dim3(kAuxGenericWarps<CFG> * 32), 0, st, H, V, noise, Sout, Tout, batch, 0, \
        static_cast<__half*>(nullptr), 0, static_cast<const int*>(nullptr), 0)
        TIN_AUX_GENERIC(sel, TIN_AUX_GEN);
#undef TIN_AUX_GEN
        return;
    }

    if (kWarpsEnv > 1 && stage) {
        const int w = kWarpsEnv;
#define TIN_AUX_MW(CFG, W) \
    (void)ml_bfw_1::launch_kernel<wmmse_aux_kernel_mw<CFG, W>>( \
        dim3(batch), dim3((W) * 32), 0, st, H, V, noise, Sout, Tout, batch, 0, \
        static_cast<__half*>(nullptr), 0, static_cast<const int*>(nullptr), 0)
        if (sel.bucket == 16) {
            if (w >= 16)     TIN_AUX_MW(L16, 16);
            else if (w >= 8) TIN_AUX_MW(L16, 8);
            else if (w >= 4) TIN_AUX_MW(L16, 4);
            else             TIN_AUX_MW(L16, 2);
        } else {
            if (w >= 16)     TIN_AUX_MW(L32, 16);
            else if (w >= 8) TIN_AUX_MW(L32, 8);
            else if (w >= 4) TIN_AUX_MW(L32, 4);
            else             TIN_AUX_MW(L32, 2);
        }
#undef TIN_AUX_MW
        return;
    }

    if (sel.bucket == 16) {
        if (stage) (void)ml_bfw_1::launch_kernel<wmmse_aux_kernel<L16, 1, true>>(
            dim3(batch), dim3(32), 0, st, H, V, noise, Sout, Tout, batch, 0);
        else (void)ml_bfw_1::launch_kernel<wmmse_aux_kernel<L16, 1, false>>(
            dim3(batch), dim3(32), 0, st, H, V, noise, Sout, Tout, batch, 0);
    } else {
        if (stage) (void)ml_bfw_1::launch_kernel<wmmse_aux_kernel<L32, 1, true>>(
            dim3(batch), dim3(32), 0, st, H, V, noise, Sout, Tout, batch, 0);
        else (void)ml_bfw_1::launch_kernel<wmmse_aux_kernel<L32, 1, false>>(
            dim3(batch), dim3(32), 0, st, H, V, noise, Sout, Tout, batch, 0);
    }
}

// Direct-write aux for the unified m3 pipeline: identical compute to pg::aux, but
// each UE's D x D (S,T) result is written straight into the body's dMax x dMax
// zero-padded S0/T0 slot (S0pad/T0pad are the float2 view of dS0pad/dT0pad). The
// off-block positions of every slot are pre-zeroed ONCE outside the graph
// (pgm3::zero_pad) and never touched here, so the padded buffers are bit-for-bit
// what the removed op_pad (k_pad_st) would have produced -- op_pad drops off the
// serial critical path entirely. Config dispatch / env knobs mirror pg::aux so the
// two stay in lockstep; only PADDED and the dMax stride argument differ.
void aux_pad(int K, const float2* H, const float2* V, float noise, float2* S0pad, float2* T0pad,
             int nUe, int dMax, int batch, cudaStream_t st) {
    using L16 = ml_bfw_1::samples::wmmse_aux::AuxConfig16;
    using L32 = ml_bfw_1::samples::wmmse_aux::AuxConfig;
    AuxSel sel{};
    const char* why = "";
    if (!aux_resolve(K, nUe, sel, why)) aux_unsupported("pg::aux_pad", K, nUe, why);
    static const int kStageEnv = [] {
        const char* e = std::getenv("TIN_AUX_STAGE");
        return e ? std::atoi(e) : 1;
    }();
    static const int kWarpsEnv = [] {
        const char* e = std::getenv("TIN_AUX_WARPS");
        return e ? std::atoi(e) : 8;
    }();
    const bool stage = kStageEnv != 0;

    if (sel.d != 2) {
#define TIN_AUX_GENP(CFG) \
    (void)ml_bfw_1::launch_kernel<wmmse_aux_kernel_mw<CFG, kAuxGenericWarps<CFG>, true>>( \
        dim3(batch), dim3(kAuxGenericWarps<CFG> * 32), 0, st, H, V, noise, S0pad, T0pad, batch, dMax, \
        static_cast<__half*>(nullptr), 0, static_cast<const int*>(nullptr), 0)
        TIN_AUX_GENERIC(sel, TIN_AUX_GENP);
#undef TIN_AUX_GENP
        return;
    }

    if (kWarpsEnv > 1 && stage) {
        const int w = kWarpsEnv;
#define TIN_AUX_MWP(CFG, W) \
    (void)ml_bfw_1::launch_kernel<wmmse_aux_kernel_mw<CFG, W, true>>( \
        dim3(batch), dim3((W) * 32), 0, st, H, V, noise, S0pad, T0pad, batch, dMax, \
        static_cast<__half*>(nullptr), 0, static_cast<const int*>(nullptr), 0)
        if (sel.bucket == 16) {
            if (w >= 16)     TIN_AUX_MWP(L16, 16);
            else if (w >= 8) TIN_AUX_MWP(L16, 8);
            else if (w >= 4) TIN_AUX_MWP(L16, 4);
            else             TIN_AUX_MWP(L16, 2);
        } else {
            if (w >= 16)     TIN_AUX_MWP(L32, 16);
            else if (w >= 8) TIN_AUX_MWP(L32, 8);
            else if (w >= 4) TIN_AUX_MWP(L32, 4);
            else             TIN_AUX_MWP(L32, 2);
        }
#undef TIN_AUX_MWP
        return;
    }

    if (sel.bucket == 16) {
        if (stage) (void)ml_bfw_1::launch_kernel<wmmse_aux_kernel<L16, 1, true, true>>(
            dim3(batch), dim3(32), 0, st, H, V, noise, S0pad, T0pad, batch, dMax);
        else (void)ml_bfw_1::launch_kernel<wmmse_aux_kernel<L16, 1, false, true>>(
            dim3(batch), dim3(32), 0, st, H, V, noise, S0pad, T0pad, batch, dMax);
    } else {
        if (stage) (void)ml_bfw_1::launch_kernel<wmmse_aux_kernel<L32, 1, true, true>>(
            dim3(batch), dim3(32), 0, st, H, V, noise, S0pad, T0pad, batch, dMax);
        else (void)ml_bfw_1::launch_kernel<wmmse_aux_kernel<L32, 1, false, true>>(
            dim3(batch), dim3(32), 0, st, H, V, noise, S0pad, T0pad, batch, dMax);
    }
}

// fp16-V overload for the unified m3 pipeline: V (V_init from rZF, V_1 from Woodbury)
// is stored __half2 by its writer, so this reads HALF the V DRAM bytes on the
// DRAM-bound aux kernel and loads the fp16 planes with NO conversion (bit-identical
// to the fp32 path, which rounded V to fp16 at load time anyway). fp16 V routes
// ONLY through the _mw tensor-core kernel (what the pipeline uses at the default 8
// warps); a stray TIN_AUX_WARPS<2 is clamped up so the fp16 buffer never falls into
// the fp32 warp-per-sample path. TIN_AUX_STAGE is irrelevant (mw always stages).
// feats_var (default null) opts into the le0 variant-feature fusion: aux writes each
// UE's D x D (S,T) straight into the body's feats_var, so the per-stage k_feats_var
// extraction node is dropped. Null -> byte-identical to before (FEATS=false kernel).
void aux_pad(int K, const float2* H, const __half2* V, float noise, float2* S0pad, float2* T0pad,
             int nUe, int dMax, int batch, cudaStream_t st, __half* feats_var, int featStride) {
    using L16 = ml_bfw_1::samples::wmmse_aux::AuxConfig16;
    using L32 = ml_bfw_1::samples::wmmse_aux::AuxConfig;
    AuxSel sel{};
    const char* why = "";
    if (!aux_resolve(K, nUe, sel, why)) aux_unsupported("pg::aux_pad", K, nUe, why);
    static const int kWarpsEnv = [] {
        const char* e = std::getenv("TIN_AUX_WARPS");
        return e ? std::atoi(e) : 8;
    }();
    const int w = kWarpsEnv < 2 ? 8 : kWarpsEnv;   // fp16 path is mw-only
    if (sel.d != 2) {
        if (feats_var) aux_reject_feats("pg::aux_pad", sel.d);
#define TIN_AUX_GENPH(CFG) \
    (void)ml_bfw_1::launch_kernel<wmmse_aux_kernel_mw<CFG, kAuxGenericWarps<CFG>, true, __half2, false>>( \
        dim3(batch), dim3(kAuxGenericWarps<CFG> * 32), 0, st, H, V, noise, S0pad, T0pad, batch, dMax, \
        static_cast<__half*>(nullptr), 0, static_cast<const int*>(nullptr), 0)
        TIN_AUX_GENERIC(sel, TIN_AUX_GENPH);
#undef TIN_AUX_GENPH
        return;
    }
    // featStride>0 selects the full-width single-GEMM feats base (aux writes each UE's
    // 16-value (S,T) block into feats_h at row stride kDFeatP); 0 keeps the dense
    // feats_var[16] le0Cache-split layout. feats_var already carries the column offset.
#define TIN_AUX_MWPH(CFG, W)                                                                          \
    do {                                                                                             \
        if (feats_var)                                                                               \
            (void)ml_bfw_1::launch_kernel<                                                          \
                wmmse_aux_kernel_mw<CFG, W, true, __half2, true>>(                                  \
                dim3(batch), dim3((W) * 32), 0, st, H, V, noise, S0pad, T0pad, batch, dMax,          \
                feats_var, featStride, static_cast<const int*>(nullptr), 0);                         \
        else                                                                                         \
            (void)ml_bfw_1::launch_kernel<                                                          \
                wmmse_aux_kernel_mw<CFG, W, true, __half2, false>>(                                 \
                dim3(batch), dim3((W) * 32), 0, st, H, V, noise, S0pad, T0pad, batch, dMax,          \
                static_cast<__half*>(nullptr), 0, static_cast<const int*>(nullptr), 0);              \
    } while (0)
    if (sel.bucket == 16) {
        if (w >= 16)     TIN_AUX_MWPH(L16, 16);
        else if (w >= 8) TIN_AUX_MWPH(L16, 8);
        else if (w >= 4) TIN_AUX_MWPH(L16, 4);
        else             TIN_AUX_MWPH(L16, 2);
    } else {
        if (w >= 16)     TIN_AUX_MWPH(L32, 16);
        else if (w >= 8) TIN_AUX_MWPH(L32, 8);
        else if (w >= 4) TIN_AUX_MWPH(L32, 4);
        else             TIN_AUX_MWPH(L32, 2);
    }
#undef TIN_AUX_MWPH
}

void aux_pad(int K, const __half2* H, const __half2* V, float noise, float2* S0pad, float2* T0pad,
             int nUe, int dMax, int batch, cudaStream_t st, __half* feats_var, int featStride) {
    using L16 = ml_bfw_1::samples::wmmse_aux::AuxConfig16;
    using L32 = ml_bfw_1::samples::wmmse_aux::AuxConfig;
    AuxSel sel{};
    const char* why = "";
    if (!aux_resolve(K, nUe, sel, why)) aux_unsupported("pg::aux_pad", K, nUe, why);
    static const int kWarpsEnv = [] {
        const char* e = std::getenv("TIN_AUX_WARPS");
        return e ? std::atoi(e) : 8;
    }();
    const int w = kWarpsEnv < 2 ? 8 : kWarpsEnv;   // fp16 path is mw-only
    static const int kPipeEnv = [] {
        const char* e = std::getenv("TIN_AUX_PIPE");
        return e ? std::atoi(e) : 1;
    }();
    const bool pipe = kPipeEnv != 0;
    if (sel.d != 2) {
        if (feats_var) aux_reject_feats("pg::aux_pad", sel.d);
        // PIPE=true only: the generic points carry no tuning, and the non-pipelined
        // staging variant exists purely as a re-measuring knob for D=2.
#define TIN_AUX_GENPHH(CFG) \
    (void)ml_bfw_1::launch_kernel< \
        wmmse_aux_kernel_mw<CFG, kAuxGenericWarps<CFG>, true, __half2, false, __half2, true>>( \
        dim3(batch), dim3(kAuxGenericWarps<CFG> * 32), 0, st, H, V, noise, S0pad, T0pad, batch, dMax, \
        static_cast<__half*>(nullptr), 0, static_cast<const int*>(nullptr), 0)
        TIN_AUX_GENERIC(sel, TIN_AUX_GENPHH);
#undef TIN_AUX_GENPHH
        return;
    }
#define TIN_AUX_MWPHH_P(CFG, W, P)                                                                    \
    do {                                                                                             \
        if (feats_var)                                                                               \
            (void)ml_bfw_1::launch_kernel<                                                          \
                wmmse_aux_kernel_mw<CFG, W, true, __half2, true, __half2, P>>(                       \
                dim3(batch), dim3((W) * 32), 0, st, H, V, noise, S0pad, T0pad, batch, dMax,          \
                feats_var, featStride, static_cast<const int*>(nullptr), 0);                         \
        else                                                                                         \
            (void)ml_bfw_1::launch_kernel<                                                          \
                wmmse_aux_kernel_mw<CFG, W, true, __half2, false, __half2, P>>(                      \
                dim3(batch), dim3((W) * 32), 0, st, H, V, noise, S0pad, T0pad, batch, dMax,          \
                static_cast<__half*>(nullptr), 0, static_cast<const int*>(nullptr), 0);              \
    } while (0)
#define TIN_AUX_MWPHH(CFG, W)                                                                         \
    do {                                                                                             \
        if (pipe) TIN_AUX_MWPHH_P(CFG, W, true);                                                     \
        else      TIN_AUX_MWPHH_P(CFG, W, false);                                                    \
    } while (0)
    if (sel.bucket == 16) {
        if (w >= 16)     TIN_AUX_MWPHH(L16, 16);
        else if (w >= 8) TIN_AUX_MWPHH(L16, 8);
        else if (w >= 4) TIN_AUX_MWPHH(L16, 4);
        else             TIN_AUX_MWPHH(L16, 2);
    } else {
        if (w >= 16)     TIN_AUX_MWPHH(L32, 16);
        else if (w >= 8) TIN_AUX_MWPHH(L32, 8);
        else if (w >= 4) TIN_AUX_MWPHH(L32, 4);
        else             TIN_AUX_MWPHH(L32, 2);
    }
#undef TIN_AUX_MWPHH
#undef TIN_AUX_MWPHH_P
}

template <class HIN, bool PIPE>
void aux_pad_mixed_impl(int K, const HIN* H, const __half2* V, float noise,
                        float2* S0pad, float2* T0pad, int nUe, int dMax, int batch,
                        cudaStream_t st, __half* feats_var, int featStride,
                        const int* offsets, int offsetStride) {
    using namespace ml_bfw_1::samples::wmmse_aux;
    // Rank-four canvases retain one solver warp per rank; the rank-one/two
    // K16 layouts keep their existing eight-warp launch.
#define MLBF_AUX_MIXED(CFG, HAS_FEATS)                                                   \
    do {                                                                                \
        constexpr int warps = kAuxMixedWarps<CFG>;                                       \
        (void)ml_bfw_1::launch_kernel<                                               \
            wmmse_aux_kernel_mw<CFG, warps, true, __half2, HAS_FEATS, HIN, PIPE, true>>( \
            dim3(batch), dim3(warps * 32), 0, st, H, V, noise, S0pad, T0pad, batch,     \
            dMax, HAS_FEATS ? feats_var : nullptr, featStride, offsets, offsetStride); \
    } while (0)
#define MLBF_AUX_MIXED_CFG(CFG)                                                          \
    do {                                                                                 \
        if (feats_var) MLBF_AUX_MIXED(CFG, true);                                        \
        else           MLBF_AUX_MIXED(CFG, false);                                       \
        return;                                                                          \
    } while (0)
    if (K == 16) {
        if (nUe == 4)  MLBF_AUX_MIXED_CFG(AuxMixed16N4);
        if (nUe == 8)  MLBF_AUX_MIXED_CFG(AuxMixed16N8);
        if (nUe == 16) MLBF_AUX_MIXED_CFG(AuxMixed16N16);
    } else if (K == 32) {
        if (nUe == 8)  MLBF_AUX_MIXED_CFG(AuxMixed32N8);
        if (nUe == 16) MLBF_AUX_MIXED_CFG(AuxMixed32N16);
    }
#undef MLBF_AUX_MIXED_CFG
#undef MLBF_AUX_MIXED
    aux_unsupported("pg::aux_pad_mixed", K, nUe, "no DMAX4 mixed canvas instantiation");
}

void aux_pad_mixed(int K, const float2* H, const __half2* V, float noise,
                   float2* S0pad, float2* T0pad, int nUe, int dMax, int batch,
                   cudaStream_t st, __half* feats_var, int featStride,
                   const int* offsets, int offsetStride) {
    aux_pad_mixed_impl<float2, false>(K, H, V, noise, S0pad, T0pad, nUe, dMax,
                                      batch, st, feats_var, featStride, offsets,
                                      offsetStride);
}

void aux_pad_mixed(int K, const __half2* H, const __half2* V, float noise,
                   float2* S0pad, float2* T0pad, int nUe, int dMax, int batch,
                   cudaStream_t st, __half* feats_var, int featStride,
                   const int* offsets, int offsetStride) {
    aux_pad_mixed_impl<__half2, true>(K, H, V, noise, S0pad, T0pad, nUe, dMax,
                                      batch, st, feats_var, featStride, offsets,
                                      offsetStride);
}

}  // namespace pg

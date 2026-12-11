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

// pg::phys — Woodbury V-solve (w2, 2 warp/sample) launcher for the pipeline-graph
// probe. Kernel copied verbatim from samples/cuda/wmmse_phys_wood.cu so the
// duration matches production; launched at spb auto (K32->1, K16->2) + no-stage
// (prod defaults). Env unused here (fixed to prod defaults for the probe).
#include "include/physics/spd_inverse.h"
#include "include/physics/wmmse_phys_shared.h"
#include "rzf_chol.h"
#include "ml_bfw_pack_internal.cuh"

#include "pipeline_launch.h"
#include "recon_split.cuh"

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_pipeline.h>   // cp.async staging of the Woodbury prologue Gram load
#include <mma.h>

#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace {

template <int K>
__device__ __forceinline__ int cm_colbase(int c) {
    return c * K - ((c * (c - 1)) >> 1);
}
// Column-pair-interleaved tiled base for the packed lower-triangular factor. Column-pair
// c = {col 2c, col 2c+1} owns a contiguous rectangle of rows [2c, K), 2 float2 per row
// (the two columns of the pair adjacent in memory). So L[i][2c] and L[i][2c+1] sit at
// adjacent float2 slots -> a single 16-byte LDS.128 (float4) reads both, widening the
// O(K^3) Cholesky trailing update / solve reads that the plain column-major packing
// (cm_colbase, per-thread strided in the p direction) forced to two LDS.64. cm_tilebase(c)
// = 2*sum_{c'<c}(K-2c') = 2c(K-c+1) is always even -> &q[cm_tilebase(c)+(i-2c)*2] is
// 16-byte aligned (with Q __align__(16)). Total K/2 pairs -> K(K+2)/2 float2 (vs the packed
// K(K+1)/2): +K/2 float2 of upper-triangle pad within each pair's first row, never read.
template <int K>
__device__ __forceinline__ int cm_tilebase(int c) {
    return 2 * c * (K - c + 1);
}
template <int K, bool PACK, bool PADSQ = false>
__device__ __forceinline__ int qoff(int row, int col) {
    if constexpr (PADSQ)     return row * (K + 1) + col;
    else if constexpr (PACK) {                     // column-pair-interleaved tiled (see cm_tilebase)
        const int c = col >> 1;                     // owning column-pair
        return cm_tilebase<K>(c) + ((row - (c << 1)) << 1) + (col & 1);
    }
    else                     return row * K + col;
}

template <int K, bool PACK, bool PADSQ, int TU = K>
__device__ __forceinline__ void chol_col(float2* __restrict__ q, float* __restrict__ id,
                                         int j, int lane, float& dacc, unsigned FULL,
                                         float diagEps) {
    float rljj = 0.0f;
    if (lane == j) {
        const int djj = qoff<K, PACK, PADSQ>(j, j);
        const float ljj = sqrtf(fmaxf(q[djj].x - dacc, diagEps));
        rljj = 1.0f / ljj;
        q[djj] = make_float2(ljj, 0.0f);
        id[j] = rljj;
    }
    rljj = __shfl_sync(FULL, rljj, j);           // broadcast 1/L[j][j] from lane j
    if (lane > j && lane < K) {
        const int i = lane;                       // lane l factors row l (fixed mapping)
        const int dij = qoff<K, PACK, PADSQ>(i, j);
        float2 sv = q[dij];
        if constexpr (PACK && !PADSQ) {
            // Column-pair-interleaved tiled read: the trailing update subtracts
            // L[i][p]*conj(L[j][p]) for p=0..j-1. With the pair-tiled layout L[i][p] and
            // L[i][p+1] (p even) are one 16-byte float4 (LDS.128), likewise L[j][p]/L[j][p+1]
            // -> the two older-term reads collapse from four LDS.64 to two LDS.128 per pair,
            // halving this O(K^3) dominant shared-load traffic. Both float4 addresses
            // cm_tilebase(p/2)+(i-p)*2 and +(j-p)*2 are even (Q __align__(16)). The subtraction
            // order (p ascending, real then imag) is UNCHANGED -> bit-identical sv, hence L.
            int p = 0;
            #pragma unroll (TU)
            for (; p + 1 < j; p += 2) {
                const int tb = cm_tilebase<K>(p >> 1);      // 2c == p
                const float4 qi4 = *reinterpret_cast<const float4*>(&q[tb + ((i - p) << 1)]);
                const float4 qj4 = *reinterpret_cast<const float4*>(&q[tb + ((j - p) << 1)]);
                sv = ml_bfw_1::layers::c_sub(sv, ml_bfw_1::layers::c_mul_conjb(
                         make_float2(qi4.x, qi4.y), make_float2(qj4.x, qj4.y)));
                sv = ml_bfw_1::layers::c_sub(sv, ml_bfw_1::layers::c_mul_conjb(
                         make_float2(qi4.z, qi4.w), make_float2(qj4.z, qj4.w)));
            }
            if (p < j)                                       // odd-j leftover (single term p=j-1)
                sv = ml_bfw_1::layers::c_sub(sv, ml_bfw_1::layers::c_mul_conjb(
                         q[qoff<K, PACK, PADSQ>(i, p)], q[qoff<K, PACK, PADSQ>(j, p)]));
        } else {
            constexpr int LD = PADSQ ? (K + 1) : K;
            const int ti = i * LD, tj = j * LD;
            if constexpr (TU >= K) {
                #pragma unroll
                for (int p = 0; p < K; ++p)
                    if (p < j)
                        sv = ml_bfw_1::layers::c_sub(sv, ml_bfw_1::layers::c_mul_conjb(q[ti + p], q[tj + p]));
            } else {
                #pragma unroll (TU)
                for (int p = 0; p < j; ++p)
                    sv = ml_bfw_1::layers::c_sub(sv, ml_bfw_1::layers::c_mul_conjb(q[ti + p], q[tj + p]));
            }
        }
        const float2 Lij = make_float2(sv.x * rljj, sv.y * rljj);
        q[dij] = Lij;
        dacc = __fmaf_rn(Lij.y, Lij.y, __fmaf_rn(Lij.x, Lij.x, dacc));
    }
}

/**
 * bf16 tensor-core V_un reconstruction: V[n][k] = sum_a conj(H[n,a]) z[a,k], then
 * power-normalise. Retires the assigned target -- the K-deep serial scalar-complex
 * FMA chain that ncu flags on this latency-bound kernel's per-block critical path --
 * onto the m16n16k16 tensor cores (bf16 in, fp32 accumulate), mirroring the aux HV
 * WMMA win. The complex contraction is 4 real MMAs: with conj(H)=Hr-iHi and z=Zr+iZi,
 *   Vr = Hr@Zr + Hi@Zi,   Vi = Hr@Zi - Hi@Zr.
 * The de-interleaved bf16 operand planes: the Zr/Zi planes are built in place over the
 * DEAD Cholesky scratch (qreg). The Hr/Hi planes reuse the just-consumed inner matrix
 * (z region) at K32 -- ZERO added shared -- but at K16 (N=64 > 2K=32) 2*N*K bf16 does
 * not fit in the K*K-float2 z region, so K16 gets a dedicated Hscratch buffer instead;
 * the kernel is register-capped (not shared-capped) and L16 has ~90 KB of shared
 * headroom, so that ~8 KB/CTA does not drop L16's 5 CTA/SM residency. The fp32 tile
 * results are written de-interleaved to a per-inference GLOBAL scratch (Vre/Vim) via
 * store_matrix_sync (coalesced, no shared store buffer); the normalise pass reads them
 * back scaled into the interleaved output V. bf16 (not fp16): the un-normalised inner
 * matrix z can be large/ill-scaled, and bf16's fp32 exponent range cannot overflow
 * (fp16 would risk a Gate-1 finiteness failure -- the documented fp16-Woodbury-scratch
 * dead end). Reached at K16/K32 !STAGE with global scratch supplied; both K have N and
 * K multiples of 16. SPB samples per block each drive their own 64-thread cooperative
 * recon; the block-wide barriers stay unconditional (all threads call this) while the
 * GLOBAL stores are `active`-guarded so padding samples (odd batch) never write OOB.
 * @tparam Cfg Problem configuration (kNAnt, kK).
 * @param[in] hb This sample's channel H (kNAnt x kK).
 * @param[in,out] z Inner matrix (K x K); consumed, then reused for the K32 H planes.
 * @param[in,out] qreg Dead Cholesky scratch reused for the Zr/Zi planes.
 * @param[out] Vre_b,Vim_b Unnormalized FP32 V planes (global scratch).
 * @param[out] Vout_b Normalized FP32 V when Vh_b is null.
 * @param[out] Vh_b Normalized FP16 V for the next stage, or null.
 * @param[in,out] pw2 Per-warp power partials.
 * @param[in] t,w2,lane Thread index within the 64-thread group, warp (0/1) and lane.
 * @param[in] active False for padding samples, whose global stores are skipped.
 * @param[in,out] Hscratch Dedicated bf16 H scratch planes at K16 (2*N*K); unused at K32.
 */
template <class Cfg>
__device__ __forceinline__ void wood_recon_wmma(const float2* __restrict__ hb,
                                                float2* __restrict__ z,
                                                float2* __restrict__ qreg,
                                                float* __restrict__ Vre_b,
                                                float* __restrict__ Vim_b,
                                                float2* __restrict__ Vout_b,
                                                __half2* __restrict__ Vh_b,
                                                float* __restrict__ pw2, int t, int w2,
                                                int lane, bool active,
                                                __nv_bfloat16* __restrict__ Hscratch) {
    using namespace nvcuda::wmma;
    constexpr int N = Cfg::kNAnt;
    constexpr int K = Cfg::kK;
    const unsigned FULL = 0xffffffffu;
    // Phase A: inner matrix z -> bf16 planes Zr/Zi in the dead Cholesky scratch qreg.
    __nv_bfloat16* Zr = reinterpret_cast<__nv_bfloat16*>(qreg);
    __nv_bfloat16* Zi = Zr + K * K;
    for (int e = t; e < K * K; e += 64) {
        float2 v = z[e];
        Zr[e] = __float2bfloat16(v.x);
        Zi[e] = __float2bfloat16(v.y);
    }
    __syncthreads();  // all z reads retired before Phase B overwrites the z region
    // Phase B: channel H -> bf16 planes Hr/Hi. K32 reuses the now-consumed z region in
    // place; K16 (2*N*K bf16 exceeds z's K*K float2) uses the dedicated Hscratch buffer.
    __nv_bfloat16* Hr;
    if constexpr (K == 16) Hr = Hscratch;
    else                   Hr = reinterpret_cast<__nv_bfloat16*>(z);
    __nv_bfloat16* Hi = Hr + N * K;
    for (int e = t; e < N * K; e += 64) {
        float2 v = hb[e];
        Hr[e] = __float2bfloat16(v.x);
        Hi[e] = __float2bfloat16(v.y);
    }
    __syncthreads();  // all bf16 planes populated before the MMA loads
    // Phase C: 4-MMA complex GEMM. Output tiles (MT_M x MT_N) split across the 2 warps.
    constexpr int MT_M = N / 16;  // 4 (N=64)
    constexpr int MT_N = K / 16;  // K32: 2, K16: 1
    constexpr int MT_K = K / 16;  // K32: 2, K16: 1
    fragment<matrix_a, 16, 16, 16, __nv_bfloat16, row_major> fHr, fHi;
    fragment<matrix_b, 16, 16, 16, __nv_bfloat16, row_major> fZr, fZi;
    float ploc = 0.0f;
    for (int tile = w2; tile < MT_M * MT_N; tile += 2) {
        const int mt = tile / MT_N, nt = tile % MT_N;
        fragment<accumulator, 16, 16, 16, float> aRR, aII, aRI, aIR;
        fill_fragment(aRR, 0.0f);
        fill_fragment(aII, 0.0f);
        fill_fragment(aRI, 0.0f);
        fill_fragment(aIR, 0.0f);
        #pragma unroll
        for (int kt = 0; kt < MT_K; ++kt) {
            load_matrix_sync(fHr, Hr + mt * 16 * K + kt * 16, K);
            load_matrix_sync(fHi, Hi + mt * 16 * K + kt * 16, K);
            load_matrix_sync(fZr, Zr + kt * 16 * K + nt * 16, K);
            load_matrix_sync(fZi, Zi + kt * 16 * K + nt * 16, K);
            mma_sync(aRR, fHr, fZr, aRR);
            mma_sync(aII, fHi, fZi, aII);
            mma_sync(aRI, fHr, fZi, aRI);
            mma_sync(aIR, fHi, fZr, aIR);
        }
        fragment<accumulator, 16, 16, 16, float> Vr, Vi;
        #pragma unroll
        for (int i = 0; i < aRR.num_elements; ++i) {
            Vr.x[i] = aRR.x[i] + aII.x[i];
            Vi.x[i] = aRI.x[i] - aIR.x[i];
            ploc += Vr.x[i] * Vr.x[i] + Vi.x[i] * Vi.x[i];
        }
        if (active) {  // padding samples (odd batch, SPB>1) never store OOB
            store_matrix_sync(Vre_b + mt * 16 * K + nt * 16, Vr, K, mem_row_major);
            store_matrix_sync(Vim_b + mt * 16 * K + nt * 16, Vi, K, mem_row_major);
        }
    }
    // Power reduce (each warp -> pw2[w2]); combine both warps for the norm scale.
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ploc += __shfl_down_sync(FULL, ploc, o);
    if (lane == 0) pw2[w2] = ploc;
    __syncthreads();  // both warps' pw2 written AND all global V_un stores visible
    const float sf = 1.0f / sqrtf(pw2[0] + pw2[1] + Cfg::kNormEps);
    // Terminal normalized-V store. Vh_b != nullptr (intermediate stage) writes V_1 as
    // __half2 for the next WMMSE-aux call (which stages V into fp16 planes anyway ->
    // bit-identical to the fp32->aux-round path, at half the V DRAM bytes on that
    // DRAM-bound read; V_1 has no fp32 consumer so its fp32 write is simply dropped).
    // Vh_b == nullptr (final stage) writes fp32 V for the host / KPI read-back. The
    // fp32 tile results (Vre_b/Vim_b) and sf are identical either way -- only the
    // destination dtype changes, so vn is bit-for-bit the value aux would have seen.
    // The Vh_b/Vout_b choice is loop-invariant, so it is HOISTED out of the store
    // loop: a runtime branch INSIDE this (compile-time-trip-count) loop defeated the
    // auto-unroll gen61's fp32-only loop got, dropping ILP on this terminal,
    // CTA-completion-gating phase (measured: w2 100->93 regs, phys +10us/call). With
    // the branch hoisted each body is branchless -- the Vout_b path is byte-identical
    // to gen61, and the Vh_b path is an equally unrollable fp16 store.
    if (active) {
        if (Vh_b) {
            for (int e = t; e < N * K; e += 64)
                Vh_b[e] = __float22half2_rn(make_float2(Vre_b[e] * sf, Vim_b[e] * sf));
        } else {
            for (int e = t; e < N * K; e += 64)
                Vout_b[e] = make_float2(Vre_b[e] * sf, Vim_b[e] * sf);
        }
    }
}

// Split-precision reconstruction helpers (recon_split.cuh).
using ml_bfw_1::recon::kReconSplitTf32;
using ml_bfw_1::recon::recon_cmma_fp16;
using ml_bfw_1::recon::recon_cmma_tf32;
using ml_bfw_1::recon::recon_inner_tf32;
using ml_bfw_1::recon::recon_split_fp16;

/**
 * Rank-two Physics reconstruction V = H^H * inner on TF32 tensor cores, two warps
 * (64 threads) per sample, followed by the per-sample power normalization.
 *
 * The K x K inner matrix is built from z (folding mu*T on the block diagonal when
 * FUSE_FOLD) and staged in FP32 when kReconSplitTf32<K> holds, so recon_cmma_tf32
 * can split it into hi/lo TF32 terms (2xTF32); otherwise it is staged rounded to TF32.
 * @tparam Cfg Problem configuration (kNAnt, kK, kDStreams).
 * @tparam FUSE_FOLD Fold mu*T into the inner matrix while staging it.
 * @tparam HPRESTAGE Read H from the CTA-wide pre-staged TF32 planes Hpre and stage
 *         the inner planes in zpre.
 * @tparam RECONPAD Pad the in-place inner planes to break shared-memory bank conflicts.
 * @tparam PREZ The inner planes are already staged by the caller.
 * @param[in] hb This sample's channel H (kNAnt x kK).
 * @param[in,out] z Inner-matrix scratch; reused for the staged planes.
 * @param[in,out] qreg Dead Cholesky scratch reused for reconstruction staging.
 * @param[in,out] hstage Warp-private H staging planes when H is not pre-staged.
 * @param[in] Hpre Pre-staged TF32 H planes (HPRESTAGE only).
 * @param[in,out] zpre Inner planes (HPRESTAGE only): written here when PREZ is false,
 *                read as already staged by the caller when PREZ is true.
 * @param[out] Vre_b,Vim_b Unnormalized FP32 V planes.
 * @param[out] Vout_b Normalized FP32 V (final stage, Vh_b null).
 * @param[out] Vh_b Normalized FP16 V for the next stage, or null.
 * @param[in,out] pw2 Per-warp power partials.
 * @param[in] t,w2,lane Thread index within the 64-thread group, warp (0/1) and lane.
 * @param[in] active False for padding samples, whose global stores are skipped.
 * @param[in] muv,tblk mu and the per-UE T blocks for FUSE_FOLD.
 * @pre All 64 threads of the sample call this; barriers are unconditional.
 */
template <class Cfg, bool FUSE_FOLD, bool HPRESTAGE = false, bool RECONPAD = false, bool PREZ = false>
__device__ __forceinline__ void wood_recon_wmma_tf32(const float2* __restrict__ hb,
                                                     float2* __restrict__ z,
                                                     float2* __restrict__ qreg,
                                                     float* __restrict__ hstage,
                                                     const float* __restrict__ Hpre,
                                                     float* __restrict__ zpre,
                                                     float* __restrict__ Vre_b,
                                                     float* __restrict__ Vim_b,
                                                     float2* __restrict__ Vout_b,
                                                     __half2* __restrict__ Vh_b,
                                                     float* __restrict__ pw2, int t, int w2,
                                                     int lane, bool active, float muv,
                                                     const float2* __restrict__ tblk) {
    using namespace nvcuda::wmma;
    constexpr int N = Cfg::kNAnt;
    constexpr int K = Cfg::kK;
    constexpr int D = Cfg::kDStreams;   // streams per UE (rank); block-diag T structure
    constexpr bool Split = kReconSplitTf32<K>;
    const unsigned FULL = 0xffffffffu;
    constexpr int RPAD = HPRESTAGE ? 4 : (RECONPAD ? 4 : 0);
    constexpr int RLD = K + RPAD;

    float* zf = reinterpret_cast<float*>(z);
    float* Zr; float* Zi;
    if constexpr (HPRESTAGE)     { Zr = zpre; Zi = zpre + K * RLD; }
    else if constexpr (RECONPAD) { Zr = zf;   Zi = zf + K * RLD; }   // padded in-place over grown z
    else                         { Zr = zf;   Zi = zf + K * K; }
    if constexpr (!PREZ) {
    {
        constexpr int PER = (K * K + 63) / 64;   // <= 16
        float2 buf[PER];
        int c = 0;
        if constexpr (FUSE_FOLD) {
            for (int e = t; e < K * K; e += 64) {
                const float2 y = z[e];
                const int a = e / K, kk = e % K;
                float2 inner = make_float2(-y.x, -y.y);
                if (a / D == kk / D) {                       // on the block diagonal
                    const int u = a / D, i = a % D, j = kk % D;
                    const float2 tt = tblk[u * D * D + i * D + j];
                    inner.x += muv * tt.x;
                    inner.y += muv * tt.y;
                }
                buf[c++] = inner;
            }
        } else {
            for (int e = t; e < K * K; e += 64) buf[c++] = z[e];
        }
        __syncthreads();
        c = 0;
        if constexpr (HPRESTAGE) {
            for (int e = t; e < K * K; e += 64) {
                const int a = e / K, kk = e % K;         // padded-row store (ldm = RLD)
                Zr[a * RLD + kk] = recon_inner_tf32<Split>(buf[c].x);
                Zi[a * RLD + kk] = recon_inner_tf32<Split>(buf[c].y);
                ++c;
            }
        } else if constexpr (RECONPAD) {
            for (int e = t; e < K * K; e += 64) {
                const int a = e / K, kk = e % K;         // padded-row store into grown z (ldm = RLD = K+4)
                Zr[a * RLD + kk] = recon_inner_tf32<Split>(buf[c].x);
                Zi[a * RLD + kk] = recon_inner_tf32<Split>(buf[c].y);
                ++c;
            }
        } else {
            for (int e = t; e < K * K; e += 64) {
                zf[e] = recon_inner_tf32<Split>(buf[c].x);
                zf[K * K + e] = recon_inner_tf32<Split>(buf[c].y);
                ++c;
            }
        }
    }
    __syncthreads();                             // Zr|Zi fully materialised before the loads
    }  // if constexpr (!PREZ)

    constexpr int MT_M = N / 16;                 // 4  (N=64)
    constexpr int MT_N = K / 16;                 // K32: 2, K16: 1
    constexpr int MT_K = K / 8;                  // K32: 4, K16: 2
    fragment<matrix_a, 16, 16, 8, precision::tf32, row_major> fHr, fHi;
    fragment<matrix_b, 16, 16, 8, precision::tf32, row_major> fZr, fZi;
    float ploc = 0.0f;
    if constexpr (K == 16) {
        if constexpr (HPRESTAGE) {
            const float* Hr = Hpre;
            const float* Hi = Hpre + N * RLD;
            for (int mt = w2; mt < MT_M; mt += 2) {
                fragment<accumulator, 16, 16, 8, float> aRR, aII, aRI, aIR;
                fill_fragment(aRR, 0.0f);
                fill_fragment(aII, 0.0f);
                fill_fragment(aRI, 0.0f);
                fill_fragment(aIR, 0.0f);
                #pragma unroll
                for (int kt = 0; kt < MT_K; ++kt) {
                    load_matrix_sync(fHr, Hr + mt * 16 * RLD + kt * 8, RLD);
                    load_matrix_sync(fHi, Hi + mt * 16 * RLD + kt * 8, RLD);
                    load_matrix_sync(fZr, Zr + kt * 8 * RLD, RLD);
                    load_matrix_sync(fZi, Zi + kt * 8 * RLD, RLD);
                    recon_cmma_tf32<Split>(aRR, aII, aRI, aIR, fHr, fHi, fZr, fZi);
                }
                fragment<accumulator, 16, 16, 8, float> Vr, Vi;
                #pragma unroll
                for (int i = 0; i < aRR.num_elements; ++i) {
                    Vr.x[i] = aRR.x[i] + aII.x[i];
                    Vi.x[i] = aRI.x[i] - aIR.x[i];
                    ploc += Vr.x[i] * Vr.x[i] + Vi.x[i] * Vi.x[i];
                }
                if (active) {
                    store_matrix_sync(Vre_b + mt * 16 * K, Vr, K, mem_row_major);
                    store_matrix_sync(Vim_b + mt * 16 * K, Vi, K, mem_row_major);
                }
            }
        } else {
        float* Hr = hstage + w2 * (2 * 16 * K);  // warp-private Hr|Hi plane
        float* Hi = Hr + 16 * K;
        for (int mt = w2; mt < MT_M; mt += 2) {
            for (int e = lane; e < 16 * K; e += 32) {
                const float2 h = hb[(mt * 16 + e / K) * K + (e % K)];
                Hr[e] = __float_to_tf32(h.x);
                Hi[e] = __float_to_tf32(h.y);
            }
            __syncwarp();                        // this warp's Hr|Hi ready for its own MMA
            fragment<accumulator, 16, 16, 8, float> aRR, aII, aRI, aIR;
            fill_fragment(aRR, 0.0f);
            fill_fragment(aII, 0.0f);
            fill_fragment(aRI, 0.0f);
            fill_fragment(aIR, 0.0f);
            #pragma unroll
            for (int kt = 0; kt < MT_K; ++kt) {
                load_matrix_sync(fHr, Hr + kt * 8, K);
                load_matrix_sync(fHi, Hi + kt * 8, K);
                load_matrix_sync(fZr, Zr + kt * 8 * K, K);
                load_matrix_sync(fZi, Zi + kt * 8 * K, K);
                recon_cmma_tf32<Split>(aRR, aII, aRI, aIR, fHr, fHi, fZr, fZi);
            }
            fragment<accumulator, 16, 16, 8, float> Vr, Vi;
            #pragma unroll
            for (int i = 0; i < aRR.num_elements; ++i) {
                Vr.x[i] = aRR.x[i] + aII.x[i];
                Vi.x[i] = aRI.x[i] - aIR.x[i];
                ploc += Vr.x[i] * Vr.x[i] + Vi.x[i] * Vi.x[i];
            }
            if (active) {
                store_matrix_sync(Vre_b + mt * 16 * K, Vr, K, mem_row_major);
                store_matrix_sync(Vim_b + mt * 16 * K, Vi, K, mem_row_major);
            }
            __syncwarp();                        // done reading Hr|Hi before this warp restages
        }
        }
    } else {
        if constexpr (HPRESTAGE) {
            const float* Hr = Hpre;
            const float* Hi = Hpre + N * RLD;
            for (int mt = 0; mt < MT_M; ++mt) {
                for (int nt = 0; nt < MT_N; ++nt) {
                    if (((mt * MT_N + nt) & 1) != w2) continue;
                    fragment<accumulator, 16, 16, 8, float> aRR, aII, aRI, aIR;
                    fill_fragment(aRR, 0.0f);
                    fill_fragment(aII, 0.0f);
                    fill_fragment(aRI, 0.0f);
                    fill_fragment(aIR, 0.0f);
                    #pragma unroll
                    for (int kt = 0; kt < MT_K; ++kt) {
                        load_matrix_sync(fHr, Hr + mt * 16 * RLD + kt * 8, RLD);
                        load_matrix_sync(fHi, Hi + mt * 16 * RLD + kt * 8, RLD);
                        load_matrix_sync(fZr, Zr + kt * 8 * RLD + nt * 16, RLD);
                        load_matrix_sync(fZi, Zi + kt * 8 * RLD + nt * 16, RLD);
                        recon_cmma_tf32<Split>(aRR, aII, aRI, aIR, fHr, fHi, fZr, fZi);
                    }
                    fragment<accumulator, 16, 16, 8, float> Vr, Vi;
                    #pragma unroll
                    for (int i = 0; i < aRR.num_elements; ++i) {
                        Vr.x[i] = aRR.x[i] + aII.x[i];
                        Vi.x[i] = aRI.x[i] - aIR.x[i];
                        ploc += Vr.x[i] * Vr.x[i] + Vi.x[i] * Vi.x[i];
                    }
                    if (active) {
                        store_matrix_sync(Vre_b + mt * 16 * K + nt * 16, Vr, K, mem_row_major);
                        store_matrix_sync(Vim_b + mt * 16 * K + nt * 16, Vi, K, mem_row_major);
                    }
                }
            }
        } else {
        float* qf = reinterpret_cast<float*>(qreg);
        float* Hr = qf;
        float* Hi = qf + 16 * RLD;               // RLD==K unless RECONPAD (SPB=2): then K+4, padded
        for (int mt = 0; mt < MT_M; ++mt) {
            for (int e = t; e < 16 * K; e += 64) {
                const int r = e / K, col = e % K;
                const float2 h = hb[(mt * 16 + r) * K + col];
                Hr[r * RLD + col] = __float_to_tf32(h.x);
                Hi[r * RLD + col] = __float_to_tf32(h.y);
            }
            __syncthreads();                     // H[mt] slab ready for both warps
            for (int nt = 0; nt < MT_N; ++nt) {
                if (((mt * MT_N + nt) & 1) != w2) continue;
                fragment<accumulator, 16, 16, 8, float> aRR, aII, aRI, aIR;
                fill_fragment(aRR, 0.0f);
                fill_fragment(aII, 0.0f);
                fill_fragment(aRI, 0.0f);
                fill_fragment(aIR, 0.0f);
                #pragma unroll
                for (int kt = 0; kt < MT_K; ++kt) {
                    load_matrix_sync(fHr, Hr + kt * 8, RLD);
                    load_matrix_sync(fHi, Hi + kt * 8, RLD);
                    load_matrix_sync(fZr, Zr + kt * 8 * RLD + nt * 16, RLD);
                    load_matrix_sync(fZi, Zi + kt * 8 * RLD + nt * 16, RLD);
                    recon_cmma_tf32<Split>(aRR, aII, aRI, aIR, fHr, fHi, fZr, fZi);
                }
                fragment<accumulator, 16, 16, 8, float> Vr, Vi;
                #pragma unroll
                for (int i = 0; i < aRR.num_elements; ++i) {
                    Vr.x[i] = aRR.x[i] + aII.x[i];
                    Vi.x[i] = aRI.x[i] - aIR.x[i];
                    ploc += Vr.x[i] * Vr.x[i] + Vi.x[i] * Vi.x[i];
                }
                if (active) {
                    store_matrix_sync(Vre_b + mt * 16 * K + nt * 16, Vr, K, mem_row_major);
                    store_matrix_sync(Vim_b + mt * 16 * K + nt * 16, Vi, K, mem_row_major);
                }
            }
            __syncthreads();                     // all warps done reading H[mt] before restage
        }
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ploc += __shfl_down_sync(FULL, ploc, o);
    if (lane == 0) pw2[w2] = ploc;
    __syncthreads();                             // both warps' pw2 + all global stores visible
    const float sf = 1.0f / sqrtf(pw2[0] + pw2[1] + Cfg::kNormEps);
    if (active) {
        if (Vh_b) {
            for (int e = t; e < N * K; e += 64)
                Vh_b[e] = __float22half2_rn(make_float2(Vre_b[e] * sf, Vim_b[e] * sf));
        } else {
            for (int e = t; e < N * K; e += 64)
                Vout_b[e] = make_float2(Vre_b[e] * sf, Vim_b[e] * sf);
        }
    }
}

/**
 * Reconstruct one rank-two sample with four warps and the original power order.
 * @param[in] channel,inner Channel preconverted to TF32; inner preconverted to TF32,
 *            or raw FP32 when kReconSplitTf32<K> (split in registers). Leading dimension K+4.
 * @param[out] real,imag Disjoint FP32 reconstruction planes [64,K].
 * @param[out] output,halfOutput FP32 final destination or optional FP16 intermediate.
 * @param[in,out] power Two shared floats owned by the original normalization warps.
 * @pre Exactly 128 threads participate; all input planes are ready and their
 * bases are aligned to at least 32 bytes for WMMA loads. Outputs do
 * not alias inputs, each other or scratch. All storage remains caller-owned.
 * Accumulator store/reload identity must be qualified for the compiled target.
 */
template <class Cfg>
__device__ __forceinline__ void wood_recon_tf32_four_warps(
    const float* channel, const float* inner, float* real, float* imag,
    float2* output, __half2* halfOutput, float* power) {
    using namespace nvcuda::wmma;
    constexpr int N = Cfg::kNAnt, K = Cfg::kK, LD = K + 4;
    static_assert(N == 64 && (K == 16 || K == 32) && Cfg::kDStreams == 2);
    constexpr int ColumnTiles = K / 16, Tiles = (N / 16) * ColumnTiles;
    const int thread = threadIdx.x, warp = thread / 32, lane = thread % 32;
    const float* channelImag = channel + N * LD;
    const float* innerImag = inner + K * LD;
    using Accumulator = fragment<accumulator, 16, 16, 8, float>;
    for(int tile = warp; tile < Tiles; tile += 4) {
        const int row = tile / ColumnTiles, column = tile % ColumnTiles;
        Accumulator rr, ii, ri, ir;
        fill_fragment(rr, 0.0f); fill_fragment(ii, 0.0f);
        fill_fragment(ri, 0.0f); fill_fragment(ir, 0.0f);
        fragment<matrix_a, 16, 16, 8, precision::tf32, row_major> hr, hi;
        fragment<matrix_b, 16, 16, 8, precision::tf32, row_major> zr, zi;
#pragma unroll
        for(int kt = 0; kt < K / 8; ++kt) {
            load_matrix_sync(hr, channel + row * 16 * LD + kt * 8, LD);
            load_matrix_sync(hi, channelImag + row * 16 * LD + kt * 8, LD);
            load_matrix_sync(zr, inner + kt * 8 * LD + column * 16, LD);
            load_matrix_sync(zi, innerImag + kt * 8 * LD + column * 16, LD);
            recon_cmma_tf32<kReconSplitTf32<K>>(rr, ii, ri, ir, hr, hi, zr, zi);
        }
        Accumulator vr, vi;
#pragma unroll
        for(int i = 0; i < rr.num_elements; ++i) {
            vr.x[i] = rr.x[i] + ii.x[i];
            vi.x[i] = ri.x[i] - ir.x[i];
        }
        const int offset = row * 16 * K + column * 16;
        store_matrix_sync(real + offset, vr, K, mem_row_major);
        store_matrix_sync(imag + offset, vi, K, mem_row_major);
    }
    __syncthreads(); // All four reconstruction warps publish before power replay.
    if(warp < 2) {
        float localPower = 0.0f;
        // Preserve the original two-warp tile sequence and fragment-element
        // order. Summing partial powers from four warps would change rounding.
        for(int tile = warp; tile < Tiles; tile += 2) {
            const int offset = (tile / ColumnTiles) * 16 * K + (tile % ColumnTiles) * 16;
            Accumulator vr, vi;
            load_matrix_sync(vr, real + offset, K, mem_row_major);
            load_matrix_sync(vi, imag + offset, K, mem_row_major);
#pragma unroll
            for(int i = 0; i < vr.num_elements; ++i) {
                // Match the reference's FMUL(real) -> FFMA(imag) -> FADD.
                // Reloading fragments can reverse the compiler's contraction
                // choice for an unqualified real*real + imag*imag expression.
                const float realSquared = __fmul_rn(vr.x[i], vr.x[i]);
                const float term = __fmaf_rn(vi.x[i], vi.x[i], realSquared);
                localPower = __fadd_rn(localPower, term);
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            localPower += __shfl_down_sync(0xffffffffu, localPower, offset);
        }
        if (lane == 0)
        {
            power[warp] = localPower;
        }
    }
    __syncthreads(); // Both original power sums are ready for every scaling lane.
    const float scale = 1.0f / sqrtf(power[0] + power[1] + Cfg::kNormEps);
    if(halfOutput) {
        for (int e = thread; e < N * K; e += 128)
        {
            halfOutput[e] = __float22half2_rn(make_float2(real[e] * scale, imag[e] * scale));
        }
    } else {
        for (int e = thread; e < N * K; e += 128)
        {
            output[e] = make_float2(real[e] * scale, imag[e] * scale);
        }
    }
}

/** Join the unchanged 64-thread solver inside a wider reconstruction CTA. */
template <bool Wide>
__device__ __forceinline__ void wood_solver_barrier() {
    if constexpr (Wide)
    {
        asm volatile("barrier.cta.sync 1, 64;" : : : "memory");
    }
    else
    {
        __syncthreads();
    }
}

__device__ __forceinline__ float2 recon_h_val(float2 h) { return h; }
__device__ __forceinline__ float2 recon_h_val(__half2 h) { return __half22float2(h); }

/**
 * Rank-two Physics reconstruction V = H^H * inner on FP16 tensor cores (the
 * large-batch route), two warps per sample, followed by power normalization.
 *
 * The inner matrix is block-scaled to FP16. At K32 it is split into hi/lo planes
 * with recon_split_fp16 and both products accumulate in FP32 (2xFP16,
 * recon_cmma_fp16); the planes reuse the dead z and q scratch, so shared memory
 * is unchanged.
 * @tparam Cfg Problem configuration (kNAnt, kK, kDStreams).
 * @tparam FUSE_FOLD Fold mu*T into the inner matrix while staging it.
 * @tparam HIN Channel element type (float2, or __half2 on the H16 path).
 * @tparam FUSE_BS Grid-starved subset: prefetch the first H tile at K32.
 * @param[in] hb This sample's channel H (kNAnt x kK).
 * @param[in,out] z Inner-matrix scratch; reused for the FP16 planes.
 * @param[in,out] qreg Dead Cholesky scratch reused for the H planes.
 * @param[out] Vre_b,Vim_b Unnormalized FP32 V planes.
 * @param[out] Vout_b Normalized FP32 V (final stage, Vh_b null).
 * @param[out] Vh_b Normalized FP16 V for the next stage, or null.
 * @param[in,out] pw2 Per-warp power partials.
 * @param[in] t,w2,lane Thread index within the 64-thread group, warp (0/1) and lane.
 * @param[in] active False for padding samples, whose global stores are skipped.
 * @param[in] muv,tblk mu and the per-UE T blocks for FUSE_FOLD.
 * @param[in] hpre Optional pre-staged channel operand.
 * @pre All 64 threads of the sample call this; barriers are unconditional.
 */
template <class Cfg, bool FUSE_FOLD, class HIN = float2, bool FUSE_BS = false>
__device__ __forceinline__ void wood_recon_wmma_fp16(const HIN* __restrict__ hb,
                                                     float2* __restrict__ z,
                                                     float2* __restrict__ qreg,
                                                     float* __restrict__ Vre_b,
                                                     float* __restrict__ Vim_b,
                                                     float2* __restrict__ Vout_b,
                                                     __half2* __restrict__ Vh_b,
                                                     float* __restrict__ pw2, int t, int w2,
                                                     int lane, bool active, float muv,
                                                     const float2* __restrict__ tblk,
                                                     const HIN* __restrict__ hpre = nullptr) {
    using namespace nvcuda::wmma;
    constexpr int N = Cfg::kNAnt;                 // 64
    constexpr int K = Cfg::kK;                    // 32
    constexpr int D = Cfg::kDStreams;             // streams per UE (rank); block-diag T
    const unsigned FULL = 0xffffffffu;
    // 2xFP16 (K32 only): hi and lo planes must both fit the dead z scratch (K*K float2 =
    // 4 half planes of K*K), so the planes are unpadded (ldm = K; measured no bank
    // penalty) and BOTH warps' Hr|Hi move into the dead q scratch (4*16*K halves <= QSZ).
    // No extra shared memory: a separate lo buffer dropped residency 3 -> 2 CTA/SM.
    constexpr bool SPLIT = (K == 32);
    constexpr int RPAD = SPLIT ? 0 : 8;           // fp16 WMMA ldm must be a multiple of 8
    constexpr int RLD  = K + RPAD;                // 40 breaks the K=32 mod-32 bank collapse
    __half* Zr = reinterpret_cast<__half*>(z);    // over the consumed inner-matrix z scratch
    __half* Zi = Zr + K * RLD;
    __half* Zlr = SPLIT ? Zr + 2 * K * RLD : nullptr;   // residual (lo) planes, z tail
    __half* Zli = SPLIT ? Zr + 3 * K * RLD : nullptr;

    constexpr int PER = (K * K + 63) / 64;        // 16 @K32
    float2 buf[PER];
    float lmax = 0.0f;
    // --- Prologue prefetch of the FIRST M-tile's channel operand (tile mt=w2) ---
    // The tile-to-tile scheme in the M-tile loop below hides tile w2+2's cold H fetch
    // behind tile w2's stage+MMA, but tile w2's own fetch sits exposed at the loop's first
    // iteration with no prior tile to overlap it -- and at the grid-starved reconstruction
    // subsets (FUSE_BS: ~0.83 residency wave) there is no co-resident CTA to hide that
    // latency either. Issue it here, ahead of the z-plane build (buf load + frexpf scale +
    // Zr|Zi store + 2 syncthreads), so its global latency overlaps that ~O(K*K) staging
    // work instead of stalling the first MMA on the single-CTA critical path. Held as raw
    // HIN (__half2 on the H16 path: EPL regs), drained through recon_h_val only on use ->
    // the stored fp16 values (hence the MMA result) are bit-identical to the cold-load
    // path. hcur's live range ends at the ti==0 stage, so it does not overlap the MMA-loop
    // register peak. Residency-gated (FUSE_BS): the near-full large-batch subsets keep the
    // cold-load path byte-identical.
    // Fire the prologue only at K32 (its proven L32/B408 win point). At K16 the M-tile
    // reconstruction is smaller and gen186-0747 measured it FLAT, so keep K16 on the
    // byte-identical cold-load path -- that holds all K16 points as un-touched controls.
    constexpr bool RECON_PRO = FUSE_BS && (K == 32);
    constexpr int EPL_PRO = (16 * K) / 32;            // 16 @K32
    HIN hcur[RECON_PRO ? EPL_PRO : 1];
    if constexpr (RECON_PRO) {
        // The tile-w2 operand is prefetched even earlier when the caller supplies `hpre`:
        // the main kernel issues these SAME loads in its factorization idle window (warp-0's
        // exposed serial Cholesky chain + the forward/back-solve), hiding the cold global
        // latency behind far more work than the recon-entry z-plane build alone. Same hb
        // address, same __half2 values -> bit-identical MMA. hpre is a register array inlined
        // from the caller (register-only). When hpre==nullptr (compile-time at the callsite
        // after inlining) the byte-identical recon-entry cold load is kept.
        #pragma unroll
        for (int i = 0; i < EPL_PRO; ++i) {
            if (hpre != nullptr) {
                hcur[i] = hpre[i];
            } else {
                const int e = lane + 32 * i;
                hcur[i] = hb[(w2 * 16 + e / K) * K + (e % K)];
            }
        }
    }
    {
        // Reconstruction operand de-interleave (assigned target): read the inner-matrix
        // operand z (row-major float2 in shared, contiguous) two complex elements at a
        // time as ONE float4 (LDS.128) instead of two LDS.64, halving the issued shared
        // loads on this exposed de-interleave. e0 = 2t+128g is even; with K even, kk is
        // even so e0+1 stays in row a (adjacent column), and &z[e0] is 16 B-aligned
        // (Z is __align__(16), s*ZF2 even). Bit-exact: same float2 values, the block-
        // diagonal mu*T fold is computed per element so it holds for any D. Scalar
        // fallback keeps any K with (K*K)%128 != 0 correct (fp16 recon is K16/K32 only).
        if constexpr ((K * K) % 128 == 0) {
            constexpr int NF4 = (K * K) / 128;         // float4 groups per thread (8 @K32, 2 @K16)
            #pragma unroll
            for (int g = 0; g < NF4; ++g) {
                const int e0 = 2 * t + 128 * g;
                const float4 z4 = *reinterpret_cast<const float4*>(&z[e0]);
                float2 v0 = make_float2(z4.x, z4.y);
                float2 v1 = make_float2(z4.z, z4.w);
                if constexpr (FUSE_FOLD) {
                    const int a = e0 / K, kk = e0 % K;   // kk even -> kk+1 in the same row a
                    float2 in0 = make_float2(-v0.x, -v0.y);
                    float2 in1 = make_float2(-v1.x, -v1.y);
                    if (a / D == kk / D) {               // e0 on the block diagonal
                        const float2 tt = tblk[(a / D) * D * D + (a % D) * D + (kk % D)];
                        in0.x += muv * tt.x; in0.y += muv * tt.y;
                    }
                    if (a / D == (kk + 1) / D) {         // e0+1 on the block diagonal
                        const float2 tt = tblk[(a / D) * D * D + (a % D) * D + ((kk + 1) % D)];
                        in1.x += muv * tt.x; in1.y += muv * tt.y;
                    }
                    buf[2 * g]     = in0;
                    buf[2 * g + 1] = in1;
                    lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(in0.x), fabsf(in0.y)),
                                             fmaxf(fabsf(in1.x), fabsf(in1.y))));
                } else {
                    buf[2 * g]     = v0;
                    buf[2 * g + 1] = v1;
                    lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)),
                                             fmaxf(fabsf(v1.x), fabsf(v1.y))));
                }
            }
        } else {
            int c = 0;
            if constexpr (FUSE_FOLD) {
                for (int e = t; e < K * K; e += 64) {
                    const float2 y = z[e];
                    const int a = e / K, kk = e % K;
                    float2 inner = make_float2(-y.x, -y.y);
                    if (a / D == kk / D) {            // on the block diagonal
                        const int u = a / D, i = a % D, j = kk % D;
                        const float2 tt = tblk[u * D * D + i * D + j];
                        inner.x += muv * tt.x;
                        inner.y += muv * tt.y;
                    }
                    buf[c++] = inner;
                    lmax = fmaxf(lmax, fmaxf(fabsf(inner.x), fabsf(inner.y)));
                }
            } else {
                for (int e = t; e < K * K; e += 64) {
                    const float2 v = z[e];
                    buf[c++] = v;
                    lmax = fmaxf(lmax, fmaxf(fabsf(v.x), fabsf(v.y)));
                }
            }
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) lmax = fmaxf(lmax, __shfl_down_sync(FULL, lmax, o));
    if (lane == 0) pw2[w2] = lmax;
    __syncthreads();                              // all z reads retired + both warps' lmax posted
    const float zmax = fmaxf(pw2[0], pw2[1]);
    int zex = 0;
    frexpf(zmax, &zex);                           // zmax in [2^(zex-1), 2^zex); zmax==0 -> zex=0
    const float zscale   = (zmax > 0.0f) ? ldexpf(1.0f, 13 - zex) : 1.0f;   // 2^-p
    const float zunscale = (zmax > 0.0f) ? ldexpf(1.0f, zex - 13) : 1.0f;   // 2^+p (exact)
    {
        // De-interleave store, paired to the float4 load above: write the two adjacent
        // columns (kk, kk+1) of Zr / Zi as ONE __half2 (STS.32) instead of two STS.16.
        // a*RLD+kk is even (RLD even, kk even) so &Zr[..] is 4 B-aligned; per-lane RN
        // conversion matches __float2half_rn -> bit-exact.
        if constexpr ((K * K) % 128 == 0) {
            constexpr int NF4 = (K * K) / 128;
            #pragma unroll
            for (int g = 0; g < NF4; ++g) {
                const int e0 = 2 * t + 128 * g;
                const int a = e0 / K, kk = e0 % K;
                const float xr0 = buf[2 * g].x * zscale, xr1 = buf[2 * g + 1].x * zscale;
                const float xi0 = buf[2 * g].y * zscale, xi1 = buf[2 * g + 1].y * zscale;
                __half2 hr2, hi2, lr2, li2;
                recon_split_fp16(xr0, xr1, hr2, lr2);
                recon_split_fp16(xi0, xi1, hi2, li2);
                *reinterpret_cast<__half2*>(&Zr[a * RLD + kk]) = hr2;
                *reinterpret_cast<__half2*>(&Zi[a * RLD + kk]) = hi2;
                if constexpr (SPLIT) {
                    *reinterpret_cast<__half2*>(&Zlr[a * RLD + kk]) = lr2;
                    *reinterpret_cast<__half2*>(&Zli[a * RLD + kk]) = li2;
                }
            }
        } else {
            int c = 0;
            for (int e = t; e < K * K; e += 64) {
                const int a = e / K, kk = e % K;
                __half hr1, hi1, lr1, li1;
                recon_split_fp16(buf[c].x * zscale, hr1, lr1);
                recon_split_fp16(buf[c].y * zscale, hi1, li1);
                Zr[a * RLD + kk] = hr1;
                Zi[a * RLD + kk] = hi1;
                if constexpr (SPLIT) {
                    Zlr[a * RLD + kk] = lr1;
                    Zli[a * RLD + kk] = li1;
                }
                ++c;
            }
        }
    }
    __syncthreads();                              // Zr|Zi materialised before the MMA loads

    constexpr int MT_M = N / 16;                  // 4
    constexpr int MT_K = K / 16;                  // K32: 2, K16: 1  (fp16 m16n16k16)
    fragment<matrix_a, 16, 16, 16, __half, row_major> fHr, fHi;
    fragment<matrix_b, 16, 16, 16, __half, row_major> fZr, fZi;
    float ploc = 0.0f;
    if constexpr (K == 16) {
        __half* Hr = reinterpret_cast<__half*>(qreg) + w2 * (2 * 16 * K);
        __half* Hi = Hr + 16 * K;
        // The two M-tiles (mt = w2, w2+2) share this one Hr|Hi buffer, so tile w2+2's
        // stage otherwise waits on tile w2's MMA (buffer WAR, __syncwarp). Prefetch tile
        // w2+2's global H into registers up front so its loads overlap tile w2's stage +
        // MMA; the stored fp16 values (hence the MMA result) are bit-identical. MT_M==4.
        constexpr int EPL = (16 * K) / 32;         // 8 H elements per lane per M-tile
        HIN hnext[EPL];                             // raw operand type (__half2 on the H16 path): half the regs
        #pragma unroll
        for (int i = 0; i < EPL; ++i) {
            const int e = lane + 32 * i;
            hnext[i] = hb[((w2 + 2) * 16 + e / K) * K + (e % K)];
        }
        #pragma unroll
        for (int ti = 0; ti < MT_M / 2; ++ti) {
            const int mt = w2 + 2 * ti;
            if (ti == 0) {
                if constexpr (RECON_PRO) {           // K32-only: prologue-prefetched tile w2 (K16 = cold-load)
                    #pragma unroll
                    for (int i = 0; i < EPL; ++i) {
                        const int e = lane + 32 * i;
                        const float2 h = recon_h_val(hcur[i]);
                        Hr[e] = __float2half_rn(h.x);
                        Hi[e] = __float2half_rn(h.y);
                    }
                } else {                              // near-full: cold-load path, byte-identical
                    for (int e = lane; e < 16 * K; e += 32) {
                        const float2 h = recon_h_val(hb[(mt * 16 + e / K) * K + (e % K)]);
                        Hr[e] = __float2half_rn(h.x);
                        Hi[e] = __float2half_rn(h.y);
                    }
                }
            } else {
                #pragma unroll
                for (int i = 0; i < EPL; ++i) {
                    const int e = lane + 32 * i;
                    const float2 h = recon_h_val(hnext[i]);
                    Hr[e] = __float2half_rn(h.x);
                    Hi[e] = __float2half_rn(h.y);
                }
            }
            __syncwarp();                          // this warp's Hr|Hi ready for its own MMA
            fragment<accumulator, 16, 16, 16, float> aRR, aII, aRI, aIR;
            fill_fragment(aRR, 0.0f);
            fill_fragment(aII, 0.0f);
            fill_fragment(aRI, 0.0f);
            fill_fragment(aIR, 0.0f);
            #pragma unroll
            for (int kt = 0; kt < MT_K; ++kt) {    // MT_K==1
                load_matrix_sync(fHr, Hr + kt * 16, K);
                load_matrix_sync(fHi, Hi + kt * 16, K);
                load_matrix_sync(fZr, Zr + kt * 16 * RLD, RLD);
                load_matrix_sync(fZi, Zi + kt * 16 * RLD, RLD);
                recon_cmma_fp16(aRR, aII, aRI, aIR, fHr, fHi, fZr, fZi);
                if constexpr (SPLIT) {                 // 2xFP16: add the residual planes
                    load_matrix_sync(fZr, Zlr + kt * 16 * RLD, RLD);
                    load_matrix_sync(fZi, Zli + kt * 16 * RLD, RLD);
                    recon_cmma_fp16(aRR, aII, aRI, aIR, fHr, fHi, fZr, fZi);
                }
            }
            fragment<accumulator, 16, 16, 16, float> Vr, Vi;
            #pragma unroll
            for (int i = 0; i < aRR.num_elements; ++i) {
                Vr.x[i] = (aRR.x[i] + aII.x[i]) * zunscale;
                Vi.x[i] = (aRI.x[i] - aIR.x[i]) * zunscale;
                ploc += Vr.x[i] * Vr.x[i] + Vi.x[i] * Vi.x[i];
            }
            if (active) {
                store_matrix_sync(Vre_b + mt * 16 * K, Vr, K, mem_row_major);
                store_matrix_sync(Vim_b + mt * 16 * K, Vi, K, mem_row_major);
            }
            __syncwarp();                          // done reading Hr|Hi before this warp restages
        }
    } else {
        constexpr int MT_N = K / 16;                  // 2
        __half* Hr = (w2 == 0) ? reinterpret_cast<__half*>(qreg)                 // warp-0: dead q
                               : (SPLIT ? reinterpret_cast<__half*>(qreg) + 2 * 16 * RLD  // warp-1: dead q (2xFP16)
                                        : reinterpret_cast<__half*>(z) + 2 * K * RLD);   // warp-1: dead z tail
        __half* Hi = Hr + 16 * RLD;
        if constexpr (FUSE_BS) {
            // Grid-starved single-subset B408 (FUSE_BS true, ~0.83 residency wave): the two
            // M-tiles this warp drives (mt = w2, w2+2) share one Hr|Hi plane, so tile w2+2's
            // stage otherwise waits on tile w2's MMA (buffer WAR, __syncwarp), leaving its cold
            // channel-H global fetch fully exposed on the single-CTA critical path (no co-resident
            // CTA to hide it). Prefetch tile w2+2's global H into registers up front so its loads
            // overlap tile w2's stage+MMA; the stored fp16 values (hence the MMA result) are
            // bit-identical. Mirrors the rank-8 K16 recon prefetch above. Held as RAW HIN (__half2
            // on the H16 path): 16 regs, drained through recon_h_val only on use. MT_M==4.
            constexpr int EPL = (16 * K) / 32;         // 16 H elements per lane per M-tile @K32
            HIN hnext[EPL];
            #pragma unroll
            for (int i = 0; i < EPL; ++i) {
                const int e = lane + 32 * i;
                hnext[i] = hb[((w2 + 2) * 16 + e / K) * K + (e % K)];
            }
            #pragma unroll
            for (int ti = 0; ti < MT_M / 2; ++ti) {
                const int mt = w2 + 2 * ti;
                if (ti == 0) {                        // grid-starved: prologue-prefetched tile w2
                    #pragma unroll
                    for (int i = 0; i < EPL; ++i) {
                        const int e = lane + 32 * i;
                        const int r = e / K, col = e % K;
                        const float2 h = recon_h_val(hcur[i]);
                        Hr[r * RLD + col] = __float2half_rn(h.x);
                        Hi[r * RLD + col] = __float2half_rn(h.y);
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < EPL; ++i) {
                        const int e = lane + 32 * i;
                        const int r = e / K, col = e % K;
                        const float2 h = recon_h_val(hnext[i]);
                        Hr[r * RLD + col] = __float2half_rn(h.x);
                        Hi[r * RLD + col] = __float2half_rn(h.y);
                    }
                }
                __syncwarp();                         // this warp's H[mt] ready for its own MMA (RAW, intra-warp)
                for (int nt = 0; nt < MT_N; ++nt) {
                    fragment<accumulator, 16, 16, 16, float> aRR, aII, aRI, aIR;
                    fill_fragment(aRR, 0.0f);
                    fill_fragment(aII, 0.0f);
                    fill_fragment(aRI, 0.0f);
                    fill_fragment(aIR, 0.0f);
                    #pragma unroll
                    for (int kt = 0; kt < MT_K; ++kt) {
                        load_matrix_sync(fHr, Hr + kt * 16, RLD);
                        load_matrix_sync(fHi, Hi + kt * 16, RLD);
                        load_matrix_sync(fZr, Zr + kt * 16 * RLD + nt * 16, RLD);
                        load_matrix_sync(fZi, Zi + kt * 16 * RLD + nt * 16, RLD);
                        recon_cmma_fp16(aRR, aII, aRI, aIR, fHr, fHi, fZr, fZi);
                        if constexpr (SPLIT) {                 // 2xFP16: add the residual planes
                            load_matrix_sync(fZr, Zlr + kt * 16 * RLD + nt * 16, RLD);
                            load_matrix_sync(fZi, Zli + kt * 16 * RLD + nt * 16, RLD);
                            recon_cmma_fp16(aRR, aII, aRI, aIR, fHr, fHi, fZr, fZi);
                        }
                    }
                    fragment<accumulator, 16, 16, 16, float> Vr, Vi;
                    #pragma unroll
                    for (int i = 0; i < aRR.num_elements; ++i) {
                        Vr.x[i] = (aRR.x[i] + aII.x[i]) * zunscale;
                        Vi.x[i] = (aRI.x[i] - aIR.x[i]) * zunscale;
                        ploc += Vr.x[i] * Vr.x[i] + Vi.x[i] * Vi.x[i];
                    }
                    if (active) {
                        store_matrix_sync(Vre_b + mt * 16 * K + nt * 16, Vr, K, mem_row_major);
                        store_matrix_sync(Vim_b + mt * 16 * K + nt * 16, Vi, K, mem_row_major);
                    }
                }
                __syncwarp();                         // done reading H[mt] before this warp restages mt+2 (WAR, intra-warp)
            }
        } else {
        for (int mt = w2; mt < MT_M; mt += 2) {       // this warp's two M-tiles (w2, w2+2)
            for (int e = lane; e < 16 * K; e += 32) { // 32-thread private stage of this M-tile
                const int r = e / K, col = e % K;
                const float2 h = recon_h_val(hb[(mt * 16 + r) * K + col]);
                Hr[r * RLD + col] = __float2half_rn(h.x);
                Hi[r * RLD + col] = __float2half_rn(h.y);
            }
            __syncwarp();                             // this warp's H[mt] ready for its own MMA (RAW, intra-warp)
            for (int nt = 0; nt < MT_N; ++nt) {        // this warp does BOTH output tiles of its M-tile
                fragment<accumulator, 16, 16, 16, float> aRR, aII, aRI, aIR;
                fill_fragment(aRR, 0.0f);
                fill_fragment(aII, 0.0f);
                fill_fragment(aRI, 0.0f);
                fill_fragment(aIR, 0.0f);
                #pragma unroll
                for (int kt = 0; kt < MT_K; ++kt) {
                    load_matrix_sync(fHr, Hr + kt * 16, RLD);
                    load_matrix_sync(fHi, Hi + kt * 16, RLD);
                    load_matrix_sync(fZr, Zr + kt * 16 * RLD + nt * 16, RLD);
                    load_matrix_sync(fZi, Zi + kt * 16 * RLD + nt * 16, RLD);
                    recon_cmma_fp16(aRR, aII, aRI, aIR, fHr, fHi, fZr, fZi);
                    if constexpr (SPLIT) {                 // 2xFP16: add the residual planes
                        load_matrix_sync(fZr, Zlr + kt * 16 * RLD + nt * 16, RLD);
                        load_matrix_sync(fZi, Zli + kt * 16 * RLD + nt * 16, RLD);
                        recon_cmma_fp16(aRR, aII, aRI, aIR, fHr, fHi, fZr, fZi);
                    }
                }
                fragment<accumulator, 16, 16, 16, float> Vr, Vi;
                #pragma unroll
                for (int i = 0; i < aRR.num_elements; ++i) {
                    Vr.x[i] = (aRR.x[i] + aII.x[i]) * zunscale;
                    Vi.x[i] = (aRI.x[i] - aIR.x[i]) * zunscale;
                    ploc += Vr.x[i] * Vr.x[i] + Vi.x[i] * Vi.x[i];
                }
                if (active) {
                    store_matrix_sync(Vre_b + mt * 16 * K + nt * 16, Vr, K, mem_row_major);
                    store_matrix_sync(Vim_b + mt * 16 * K + nt * 16, Vi, K, mem_row_major);
                }
            }
            __syncwarp();                             // done reading H[mt] before this warp restages mt+2 (WAR, intra-warp)
        }
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ploc += __shfl_down_sync(FULL, ploc, o);
    if (lane == 0) pw2[w2] = ploc;
    __syncthreads();                              // both warps' pw2 + all global stores visible
    const float sf = 1.0f / sqrtf(pw2[0] + pw2[1] + Cfg::kNormEps);
    if (active) {
        if (Vh_b) {
            for (int e = t; e < N * K; e += 64)
                Vh_b[e] = __float22half2_rn(make_float2(Vre_b[e] * sf, Vim_b[e] * sf));
        } else {
            for (int e = t; e < N * K; e += 64)
                Vout_b[e] = make_float2(Vre_b[e] * sf, Vim_b[e] * sf);
        }
    }
}

/**
 * Reconstruct one rank-four K32 sample with four warps, then replay the
 * reference two-warp power reduction in its original output order.
 * @tparam Cfg Uniform K32 rank-four Physics layout.
 * @param[in] channel Borrowed FP32 complex channel [64,32].
 * @param[in,out] solved CTA-shared solved matrix [32,32], replaced by mu*T-Y.
 * @param[in] blocks CTA-shared compact T blocks [8,4,4].
 * @param[in] mu Effective scalar regularizer already computed by the solver.
 * @param[in,out] output Borrowed FP32 raw/final reconstruction [64,32].
 * @param[out] halfOutput Optional normalized half output, disjoint from output.
 * @param[in,out] power CTA-shared two-float reduction scratch.
 * @pre All 128 CTA threads participate; the original solver has completed.
 */
template <class Cfg>
__device__ __forceinline__ void wood_recon_scalar_four_warps(
    const float2* channel, float2* solved, const float2* blocks, float mu,
    float2* output, __half2* halfOutput, float* power) {
    using namespace ml_bfw_1::layers;
    constexpr int K = Cfg::kK, N = Cfg::kNAnt, D = Cfg::kDStreams;
    static_assert(K == 32 && N == 64 && D == 4, "qualified scalar reconstruction");
    const int thread = threadIdx.x;
    for (int e = thread; e < K * K; e += 128) {
        const float2 value = solved[e];
        solved[e] = make_float2(-value.x, -value.y);
    }
    __syncthreads();
    for (int c = thread; c < K * D; c += 128) {
        const int ue = c / (D * D), local = c % (D * D);
        const int index = (ue * D + local / D) * K + ue * D + local % D;
        const float2 block = blocks[c];
        float2 value = solved[index];
        value.x += mu * block.x;
        value.y += mu * block.y;
        solved[index] = value;
    }
    __syncthreads();
    // Independent outputs share a Z column; each complex dot still visits
    // a=0..31 in the same order and uses the reference complex primitive.
    constexpr int Outputs = 4;
    for (int first = thread; first < N * K; first += 128 * Outputs) {
        float2 accumulators[Outputs];
#pragma unroll
        for (int i = 0; i < Outputs; ++i)
        {
            accumulators[i] = make_float2(0.0f, 0.0f);
        }
        const int column = first % K;
        for (int a = 0; a < K; ++a) {
            const float2 value = solved[a * K + column];
#pragma unroll
            for (int i = 0; i < Outputs; ++i) {
                const int row = (first + i * 128) / K;
                accumulators[i] = c_add(accumulators[i], c_mul_conja(channel[row * K + a], value));
            }
        }
#pragma unroll
        for (int i = 0; i < Outputs; ++i)
        {
            output[first + i * 128] = accumulators[i];
        }
    }
    __syncthreads();
    if (thread < 64) {
        float localPower = 0.0f;
        for (int e = thread; e < N * K; e += 64) {
            const float2 value = output[e];
            // The locked scalar binary rounds imag^2 before fma(real,real,...).
            const float imagSquared = __fmul_rn(value.y, value.y);
            const float term = __fmaf_rn(value.x, value.x, imagSquared);
            localPower = __fadd_rn(localPower, term);
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            localPower += __shfl_down_sync(0xffffffffu, localPower, offset);
        }
        if (thread % 32 == 0)
        {
            power[thread / 32] = localPower;
        }
    }
    __syncthreads();
    const float scale = 1.0f / sqrtf(power[0] + power[1] + Cfg::kNormEps);
    if (halfOutput) {
        for (int e = thread; e < N * K; e += 128) {
            const float2 value = output[e];
            halfOutput[e] = __float22half2_rn(make_float2(value.x * scale, value.y * scale));
        }
    } else {
        for (int e = thread; e < N * K; e += 128) {
            const float2 value = output[e];
            output[e] = make_float2(value.x * scale, value.y * scale);
        }
    }
}

// verbatim copy of wmmse_phys_wood_kernel_w2 (see samples/cuda/wmmse_phys_wood.cu),
// plus a USE_QEXT path: when Qext (the precomputed per-inference channel Gram from
// pg::gram) is supplied, the kernel's own Q-build -- its single largest sub-phase
// (~33% of the ~314us critical path at L32/B816), an O(N*K^2) global-load-latency-
// bound reduction the 19%-occupancy kernel cannot hide -- is replaced by a coalesced
// K*K load. Everything downstream (G=Q@T, M=Sinv+(1/mu)Q, Cholesky, solve, V_un) is
// byte-for-byte unchanged; H is still read for V_un. USE_QEXT=false is the original
// self-rebuilding kernel bit-for-bit (probe / standalone parity path).
// FUSE (op_decode elimination): when true, the standalone k_decode glue node is
// folded into this kernel's prologue. Instead of reading the block-diagonal Sinv/T
// and the scalar mu that k_decode wrote to GLOBAL, each block reconstructs its
// sample's per-UE D x D Sp/Tp from the raw body output (raw), the padded baseline
// (S0pad/T0pad) and the residual add, inverts Sp (D x D Hermitian) and folds
// mu_e = mu_rel*Hen + 1 -- all in registers -- then stashes only the COMPACT
// nUe * D x D blocks in shared (Sinv_sh/Tblk_sh, ~1KB). The three block-diagonal
// consumers (G=Q@T, M=Sinv+(1/mu)Q, inner=mu*T-Y) read those shared blocks; the
// off-block structural zeros are folded away arithmetically (x + 0 == x, mu*0 == 0)
// with NO divergent global load -- the opposite of the gen10-0041 load-skip that
// de-coalesced a latency-bound read. So Sinv/T/mu never round-trip through global,
// and one serial graph node leaves the body->decode->phys critical path. Bit-exact
// vs the standalone-decode path (same inverse formula, same residual/order); FUSE
// defaults false so the probe (pg::phys) and Gate-1 standalone kernel are unchanged.
constexpr int wood_maxnreg(int K, int SPB, bool TF32, bool FUSE_BS) {
    // K32 SPB=2 back-solve width is residency-gated via FUSE_BS. The near-full co-scheduled
    // B816 subsets (FUSE_BS false) keep the measured U-bottom 100-reg optimum. The grid-starved
    // single-subset B408 (FUSE_BS true, ~0.5-0.8 residency wave -> occupancy is grid-limited, not
    // register-limited) instead takes the GRP_B=16 wide back-solve, whose 32-reg svt block needs
    // the 140 headroom; the extra footprint costs no real CTA/SM there (still <1 wave) but shortens
    // the single-CTA exposed back-solve critical path with 16-way (vs 8-way) cross-block ILP.
    if (K == 32 && TF32 && SPB == 2) return FUSE_BS ? 140 : 100;
    // K16 SPB=2 fused back-solve (grid-starved subset only): the 102 cap holds ~5 CTA/SM and
    // was measured (vs an uncapped 140) to be metric-neutral at the grid-starved B408 subsets
    // -- keep it as the proven config. UNFUSED K16 SPB=2 (the near-full B816 subsets, FUSE_BS
    // false) falls through to the TU-wide 140 = the recon-prefetch base, left unchanged.
    if (K == 16 && TF32 && SPB == 2 && FUSE_BS) return 102;
    return 140;                                    // everything else (incl. UNFUSED K16 SPB=2) keeps the 140 lock
}
/**
 * Fused Woodbury Physics kernel: SPB samples per CTA solve the WMMSE update and
 * reconstruct V, using the scalar, TF32 (2xTF32 for rank two) or FP16 (2xFP16 at
 * K32) reconstruction selected by the template flags. See the comment above
 * wood_maxnreg for the USE_QEXT and FUSE paths.
 * @param[in] H Channel, [nbatch][kNAnt][kK].
 * @param[in] Sinv,T,mu Decoded Physics inputs (unused when FUSE decodes raw).
 * @param[out] V Normalized precoder.
 * @param[in] nbatch Number of samples.
 * @param[in] Qext Optional precomputed channel Gram (USE_QEXT).
 * @param[in] raw,S0pad,T0pad,mu_rel,Hen,dMax Body output and baseline for FUSE.
 * @param[out] Vre,Vim Reconstruction scratch planes; null selects the scalar route.
 * @param[out] Vh Optional FP16 V for the next stage.
 * @param[in] H16 Optional FP16 channel (H16RECON).
 * @param[in] offsets,offsetStride UE stream boundaries for mixed ranks (MIXED).
 */
template <class Cfg, int SPB, bool STAGE = true, bool USE_QEXT = false, bool FUSE = false,
          bool TF32 = false, bool HPRESTAGE = false, bool H16RECON = false,
          bool FUSE_BS = false, bool MIXED = false, bool WideRecon = false,
          bool ScalarOnly = false, bool WideScalar = false>
__global__ void __maxnreg__((FUSE && !TF32 && SPB == 2 && Cfg::kK == 16 && Cfg::kNUe == 4
                           ? 128 : wood_maxnreg(Cfg::kK, SPB, TF32, FUSE_BS)))
wmmse_phys_wood_kernel_w2(const float2* __restrict__ H,
                                          const float2* __restrict__ Sinv,
                                          const float2* __restrict__ T,
                                          const float* __restrict__ mu, float2* __restrict__ V,
                                          int nbatch,
                                          const float2* __restrict__ Qext = nullptr,
                                          const __half* __restrict__ raw = nullptr,
                                          const float2* __restrict__ S0pad = nullptr,
                                          const float2* __restrict__ T0pad = nullptr,
                                          const __half* __restrict__ mu_rel = nullptr,
                                          const float* __restrict__ Hen = nullptr, int dMax = 0,
                                          float* __restrict__ Vre = nullptr,
                                          float* __restrict__ Vim = nullptr,
                                          __half2* __restrict__ Vh = nullptr,
                                          const __half2* __restrict__ H16 = nullptr,
                                          const int* __restrict__ offsets = nullptr,
                                          int offsetStride = 0) {
    using namespace ml_bfw_1::layers;
    constexpr int N = Cfg::kNAnt;
    constexpr int K = Cfg::kK;
    constexpr int D = Cfg::kDStreams;
    constexpr int NUE = MIXED ? Cfg::kNUe : (K / D);
    static_assert(!WideRecon || (SPB == 1 && D == 2 && (K == 16 || K == 32) &&
                  !STAGE && USE_QEXT && FUSE && TF32 && HPRESTAGE && !H16RECON && !MIXED),
                  "wide reconstruction requires one rank-two pre-staged TF32 sample");
    static_assert(!ScalarOnly || (FUSE && !TF32 && !WideRecon),
                  "scalar specialization retains the fused FP32 reconstruction");
    static_assert(!WideScalar || (SPB == 1 && K == 32 && D == 4 &&
                  !STAGE && USE_QEXT && FUSE && ScalarOnly && !MIXED && !WideRecon),
                  "wide scalar reconstruction requires one uniform rank-four sample");
    constexpr bool WideSolver = WideRecon || WideScalar;
    const unsigned FULL = 0xffffffffu;
    // PACK: store the Hermitian Gram / Cholesky-factor scratch Q in packed
    // lower-triangular layout (K*K -> K(K+1)/2). Q is Hermitian through the
    // Gram/M phases and lower-triangular as the factor L, so only its lower
    // triangle is ever needed; the one full-matrix consumer (G = Q@T) rebuilds
    // the upper half by conjugation on read. Halving Q's footprint cuts this
    // scored K32/STAGE=false path's per-CTA smem ~16.1KB -> ~12.3KB, lifting the
    // shared-memory occupancy cap (~5 -> ~8 CTA/SM) so the residual latency-bound
    // G=Q@T / M / Cholesky / solve / V_un phases -- what the Gram-CSE left after
    // removing the Q-build reduction -- get more resident warps to hide their
    // mandatory barriers. Entirely fp32: the only numerical departure from the
    // square kernel is the conj reconstruction of the upper Gram in G=Q@T, a
    // ~1-ULP reassociation (~0.07% L2 / <=0.006 dB, far inside Gate-1 2% and the
    constexpr bool PACK = !STAGE;
    // D4 sample packing must not change the grouped triangular solve or its
    // accumulation order. K32 keeps the packed factor even with one sample.
    constexpr bool GroupedD4 = FUSE && !TF32 && D == 4;
    constexpr bool PADSQ = PACK && (GroupedD4 ? K == 16
        : (SPB == 1 || (SPB == 2 && K == 16)));
    // PACK non-PADSQ uses the column-pair-interleaved tiled factor: K/2 pairs, each a
    // rows-[2c,K) x 2-column rectangle -> K(K+2)/2 float2 (vs the plain packed K(K+1)/2;
    // the +K/2 is per-pair upper-triangle pad in the first row, never read/written).
    constexpr int QSZ = PADSQ ? (K * (K + 1)) : (PACK ? (K * (K + 2) / 2) : (K * K));
    constexpr int RPAD = 4;
    constexpr int RLD = HPRESTAGE ? (K + RPAD) : K;
    constexpr bool RECONPAD = TF32 && !HPRESTAGE && !STAGE && (SPB == 2) && (K == 32);
    constexpr int  RRLD = RECONPAD ? (K + 4) : K;
    constexpr int  QF2 = RECONPAD ? (QSZ < 16 * RRLD ? 16 * RRLD : QSZ) : QSZ;  // q also hosts padded Hr|Hi
    constexpr int  ZF2 = RECONPAD ? (K * RRLD) : (K * K);                        // z also hosts padded Zr|Zi
    __shared__ float2 Hs[STAGE ? SPB * N * K : 1];
    __shared__ __align__(32) float2 Q[SPB * QF2];  // Reused WMMA planes and float4 factor reads.
    __shared__ __align__(32) float2 Z[SPB * ZF2];  // Reused WMMA planes and float4 reconstruction reads.
    __shared__ float invd[SPB * K];
    __shared__ float pw[SPB * 2];
    // The FP16 reconstruction route (K32 large batch) splits inner into hi+lo planes
    // inside the dead q/z scratch; both warps' Hr|Hi must fit q (halves vs float2).
    constexpr bool FP16RECON = TF32 && !STAGE && !ScalarOnly && !MIXED &&
        ((K == 32 && !HPRESTAGE) || (K == 16 && SPB == 2 && !kReconSplitTf32<K>));
    static_assert(!FP16RECON || K != 32 || 4 * 16 * K <= 4 * QF2,
                  "2xFP16: both warps' Hr|Hi planes must fit the dead q scratch");
    // Dedicated bf16 channel-plane scratch (Hr/Hi) for the K16 tensor-core V_un path.
    // At K16, N=64 > 2K=32, so 2*N*K bf16 will not fit in the z region reused at K32;
    // this buffer holds it per sample. Sized 1 (unused) at K32, which keeps the K32
    // path's in-place z reuse -- and its shared footprint -- bit-for-bit unchanged.
    // ~8 KB/CTA at K16 sits under the register-limited 5 CTA/SM residency (ncu: L16 w2
    // uses 9.36 KB static with ~90 KB of shared headroom), so occupancy is unaffected.
    __shared__ __align__(32) __nv_bfloat16 Hbf[
        (!STAGE && K == 16 && !ScalarOnly && !MIXED) ? SPB * 2 * N * K : 1];
    __shared__ __align__(32) float Hcc[(!STAGE && K == 16 && TF32 && !HPRESTAGE) ? SPB * 4 * 16 * K : 1];
    __shared__ __align__(32) float Hpre[HPRESTAGE ? SPB * 2 * N * RLD : 1];
    __shared__ __align__(32) float Zpre[HPRESTAGE ? SPB * 2 * K * RLD : 1];
    // FUSE: compact per-UE D x D block-diagonal Sinv / Tblk (produced in the
    // prologue from the raw body output). SPB*NUE*D*D float2 = SPB*K*D = 512 B
    // each at K32 -- ~1 KB total, keeping the shared-capped kernel at 7 CTA/SM.
    __shared__ float2 Sinv_sh[FUSE ? SPB * NUE * D * D : 1];
    __shared__ float2 Tblk_sh[FUSE ? SPB * NUE * D * D : 1];
    __shared__ int ueOf[MIXED ? SPB * K : 1];
    __shared__ int blkOf[MIXED ? SPB * K : 1];
    __shared__ int rkOf[MIXED ? SPB * K : 1];
    __shared__ int offSh[MIXED ? SPB * (NUE + 1) : 1];

    const int s = WideSolver ? 0 : threadIdx.x / 64;
    const int t = threadIdx.x % 64;
    const int w2 = t >> 5;
    const int lane = t & 31;
    const int b = blockIdx.x * SPB + s;
    const bool active = (b < nbatch);
    if constexpr(WideSolver) {
        if (!active)
        {
            return; // SPB1 makes this guard uniform over all four warps.
        }
    }
    int* const ueOfS = ueOf + s * K;
    int* const blkOfS = blkOf + s * K;
    int* const rkOfS = rkOf + s * K;
    int* const offS = offSh + s * (NUE + 1);

    if constexpr (MIXED) {
        const int* row = offsets + (active ? static_cast<size_t>(b) * offsetStride : 0);
        for (int k = t; k < K; k += 64) {
            ueOfS[k] = 0;
            blkOfS[k] = 0;
            rkOfS[k] = 0;
        }
        for (int u = t; u <= NUE; u += 64) offS[u] = active ? row[u] : 0;
        __syncthreads();
        for (int u = t; u < NUE; u += 64) {
            const int o = offS[u], rank = offS[u + 1] - o;
            for (int i = 0; i < rank; ++i) {
                ueOfS[o + i] = u;
                blkOfS[o + i] = o;
                rkOfS[o + i] = rank;
            }
        }
        __syncthreads();
    }

    float2* q = Q + s * QF2;
    float2* z = Z + s * ZF2;
    float* id = invd + s * K;
    const size_t hoff = static_cast<size_t>(b) * N * K;
    const size_t koff = static_cast<size_t>(b) * K * K;
    // mu_e = mu_rel * Hen + 1 folded in (was k_decode's ue==0 write to global dmu).
    float muv;
    if constexpr (FUSE)
        muv = active ? (__half2float(mu_rel[b]) * Hen[b] + 1.0f) : 1.0f;
    else
        muv = active ? mu[b] : 1.0f;
    const float inv_mu = 1.0f / muv;

    const float2* hb;
    if constexpr (STAGE) {
        float2* hs = Hs + s * N * K;
        if (active)
            for (int e = t; e < N * K; e += 64) hs[e] = H[hoff + e];
        __syncthreads();
        hb = hs;
    } else {
        hb = H + (active ? hoff : 0);
    }

    // gen188-0753: factorization-window prestage of the recon's first M-tile (tile w2) fp16
    // channel operand. Declared at kernel scope; loaded below just before the Cholesky so its
    // cold global fetch overlaps warp-0's exposed serial factorization + the forward/back-solve
    // (far more hiding than the recon-entry z-plane build), then consumed at the recon prologue
    // -- its live range ends before the recon MMA register peak. Fires only on the K32 H16RECON
    // FUSE_BS path (grid-starved single-subset L32/B408); byte-identical elsewhere.
    constexpr bool RECON_PRE = (K == 32) && H16RECON && FUSE_BS;
    __half2 hcur_pre[RECON_PRE ? 16 : 1];

    // The extra reconstruction warps prepare the channel while the original
    // pair runs the solver. They own disjoint Hpre planes until the final CTA
    // join; no solver step reads those planes before that join.
    if constexpr (WideRecon) {
        if (threadIdx.x >= 64) {
            for (int e = threadIdx.x - 64; e < N * K; e += 64) {
                const float2 h = hb[e];
                const int index = (e / K) * RLD + e % K;
                Hpre[index] = nvcuda::wmma::__float_to_tf32(h.x);
                Hpre[N * RLD + index] = nvcuda::wmma::__float_to_tf32(h.y);
            }
        }
    }
    // Only the original 64 threads enter the solver's named barriers below.
    if(!WideSolver || threadIdx.x < 64) {

    // Q[a,b] = sum_n H[n,a] conj(H[n,b]) -- the channel Gram. USE_QEXT reads the
    // once-per-inference precomputed Gram (pg::gram) with a coalesced K*K load
    // instead of rebuilding it here via an O(N*K^2) reduction that this 19%-occupancy
    // kernel cannot latency-hide. Bit-exact: Qext was built with the SAME c_mul_conjb
    // and n=0..N-1 order, so q[e] is identical either way. koff indexes this sample's
    // K*K tile; guarded by `active` so padding blocks never read past dQ's batch*K*K.
    if constexpr (USE_QEXT) {
        if constexpr (PACK) {
            // Load the LOWER triangle of the precomputed Gram into packed q. The
            // load is bit-identical to the reduction it replaces (Qext was built
            // with the same c_mul_conjb / n=0..N-1 order), so packed q here matches
            // the non-QEXT PACK build; the upper half is rebuilt by conj in step 2.
            for (int e = t; e < K * K; e += 64) {
                const int a = e / K, bb = e % K;
                if (bb > a) continue;                       // lower triangle only
                if (active)
                    __pipeline_memcpy_async(&q[qoff<K, PACK, PADSQ>(a, bb)], &Qext[koff + a * K + bb],
                                            sizeof(float2));
                else
                    q[qoff<K, PACK, PADSQ>(a, bb)] = make_float2(0.0f, 0.0f);
            }
            __pipeline_commit();                            // drained by wait_prior below
        } else {
            for (int e = t; e < K * K; e += 64) {
                if (active)
                    __pipeline_memcpy_async(&q[e], &Qext[koff + e], sizeof(float2));
                else
                    q[e] = make_float2(0.0f, 0.0f);
            }
            __pipeline_commit();                            // drained by wait_prior below
        }
    } else if constexpr (PADSQ) {
        for (int e = t; e < K * K; e += 64) {
            const int a = e / K, bb = e % K;
            if (bb > a) continue;                          // lower triangle only
            float2 acc = make_float2(0.0f, 0.0f);
            for (int n = 0; n < N; ++n) acc = c_add(acc, c_mul_conjb(hb[n * K + a], hb[n * K + bb]));
            q[a * (K + 1) + bb] = acc;
        }
    } else if constexpr (PACK) {
        // Non-QEXT self-build (probe / parity path): write the lower triangle at the
        // pair-tiled offset so it matches the tiled qoff every consumer reads. Iterating
        // the lower-triangle (a,bb) is the same value set as the old packed-index walk,
        // same c_mul_conjb / n-order -> bit-identical acc, only the storage offset changes.
        for (int e = t; e < K * K; e += 64) {
            const int a = e / K, bb = e % K;
            if (bb > a) continue;                          // lower triangle only
            float2 acc = make_float2(0.0f, 0.0f);
            for (int n = 0; n < N; ++n) acc = c_add(acc, c_mul_conjb(hb[n * K + a], hb[n * K + bb]));
            q[qoff<K, PACK, PADSQ>(a, bb)] = acc;
        }
    } else {
        for (int e = t; e < K * K; e += 64) {
            const int a = e / K, bb = e % K;
            float2 acc = make_float2(0.0f, 0.0f);
            for (int n = 0; n < N; ++n) acc = c_add(acc, c_mul_conjb(hb[n * K + a], hb[n * K + bb]));
            q[e] = acc;
        }
    }

    // FUSED DECODE PROLOGUE (op_decode folded in): one thread per (sample-in-block,
    // UE) rebuilds that UE's D x D Sp/Tp = baseline(S0pad/T0pad) + residual(raw),
    // inverts Sp (D x D Hermitian, closed form -- matches k_decode bit-for-bit) and
    // writes the compact blocks to shared. Runs concurrently with the Q-load above
    // (independent global reads -> more memory-level parallelism), covered by the
    // same barrier below. Each UE has one worker; mixed rank-four canvases
    // assign those workers to separate warps by rank below.
    if constexpr (FUSE) {
        // On rank-four mixed canvases, decode each rank on a separate warp.
        // The original packed worker row serializes the rank-1/2/3/4 inverses.
        // Keep the solver's sample mapping independent from decode's packed row.
        constexpr bool rankDecode = MIXED && SPB == 2 && K == 4 * NUE;
        static_assert(!rankDecode || (SPB == 2 && SPB * NUE <= 32),
                      "Rank decode uses four warps and one packed lane row");
        const int uidx = rankDecode ? static_cast<int>(threadIdx.x) % 32
                                    : static_cast<int>(threadIdx.x);
        bool decodeWorker = uidx < SPB * NUE;
        if constexpr (rankDecode) {
            const int ss = uidx / NUE, ue = uidx % NUE;
            const int rank = decodeWorker ? offSh[ss * (NUE + 1) + ue + 1]
                                               - offSh[ss * (NUE + 1) + ue] : 0;
            const int warpRank = threadIdx.x / 32 == 0 ? 4 : threadIdx.x / 32;
            decodeWorker = decodeWorker && (rank == warpRank || (rank == 0 && warpRank == 1));
        }
        if (decodeWorker) {
            const int ss = uidx / NUE;
            const int ue = uidx - ss * NUE;
            const int bpg = blockIdx.x * SPB + ss;
            float2* sinv_b = Sinv_sh + static_cast<size_t>(uidx) * (D * D);
            float2* tblk_b = Tblk_sh + static_cast<size_t>(uidx) * (D * D);
            if constexpr (MIXED) {
                #pragma unroll
                for (int e = 0; e < D * D; ++e) {
                    sinv_b[e] = make_float2(0.0f, 0.0f);
                    tblk_b[e] = make_float2(0.0f, 0.0f);
                }
            }
            // Decode packs SPB*NUE workers at the start of the CTA; its sample
            // index is ss, whereas offS follows the 64-thread solver group s.
            // Adjacent samples may carry different rank layouts.
            const int rank = MIXED ? offSh[ss * (NUE + 1) + ue + 1]
                                        - offSh[ss * (NUE + 1) + ue] : D;
            if (bpg < nbatch && rank > 0) {
                const int nS = dMax * dMax;
                const int nPerUeOut = 3 * nS;                    // s-head + 2*(t-head)
                const size_t rBase = (static_cast<size_t>(bpg) * NUE + ue) * nPerUeOut;
                const size_t pBase = (static_cast<size_t>(bpg) * NUE + ue) * nS;  // float2 corner
                float Sr[D][D], Si[D][D], Tr[D][D], Ti[D][D];
                #pragma unroll
                for (int i = 0; i < D; ++i)
                    #pragma unroll
                    for (int j = 0; j < D; ++j) {
                        if (MIXED && (i >= rank || j >= rank)) {
                            Sr[i][j] = 0.0f; Si[i][j] = 0.0f;
                            Tr[i][j] = 0.0f; Ti[i][j] = 0.0f;
                            continue;
                        }
                        const int e = i * dMax + j, eT = j * dMax + i;
                        const float sij = __half2float(raw[rBase + e]);
                        const float sji = __half2float(raw[rBase + eT]);
                        const float dSr = 0.5f * (sij + sji);    // Hermitian real
                        const float dSi = 0.5f * (sij - sji);    // Hermitian imag
                        const float dTr = __half2float(raw[rBase + nS + 2 * e]);
                        const float dTi = __half2float(raw[rBase + nS + 2 * e + 1]);
                        const float2 s0 = S0pad[pBase + e];
                        const float2 t0 = T0pad[pBase + e];
                        Sr[i][j] = s0.x + dSr;
                        Si[i][j] = s0.y + dSi;
                        Tr[i][j] = t0.x + dTr;
                        Ti[i][j] = t0.y + dTi;
                    }
                // Inverse of the D x D Hermitian block, projected onto the PD
                // cone first. This kernel's own Cholesky below consumes S^-1,
                // and the body residual added to s0 above does not guarantee
                // definiteness; 1/(det + eps) is not a guard because det is
                // signed. See samples/include/physics/spd_inverse.h.
                // d = 1 and d = 2 keep their closed forms verbatim: they are what the
                // 8x2 / 16x2 deployment points run, and k_decode is reproduced
                // bit-for-bit against them. d >= 3 has no closed form (the span{I, M}
                // identity spdInverse2 exploits is special to 2x2), so it diagonalizes
                // via spdInverseN. Selected with `if constexpr` so no instantiation
                // carries the other path's code.
                float Ir[D][D], Ii[D][D];
                #pragma unroll
                for (int i = 0; i < D; ++i)
                    #pragma unroll
                    for (int j = 0; j < D; ++j) { Ir[i][j] = 0.0f; Ii[i][j] = 0.0f; }
                if constexpr (D == 1) {
                    Ir[0][0] = ml_bfw_1::samples::spd::spdInverse1(Sr[0][0]);
                } else if constexpr (D == 2) {  // [[a, b],[conj b, d]], a,d real
                    float I2r[2][2], I2i[2][2];
                    ml_bfw_1::samples::spd::spdInverse2(Sr[0][0], Sr[1][1], Sr[0][1],
                                                      Si[0][1], I2r, I2i);
                    #pragma unroll
                    for (int i = 0; i < 2; ++i)
                        #pragma unroll
                        for (int j = 0; j < 2; ++j) { Ir[i][j] = I2r[i][j]; Ii[i][j] = I2i[i][j]; }
                } else if constexpr (MIXED) {
                    ml_bfw_1::samples::spd::spdInverseRank<D>(rank, Sr, Si, Ir, Ii);
                } else {
                    // Same PD projection, reached by Jacobi. Sr/Si are read again
                    // below to build Tblk, and spdInverseN copies its input, so the
                    // block survives the call.
                    ml_bfw_1::samples::spd::spdInverseN<D>(Sr, Si, Ir, Ii);
                }
                #pragma unroll
                for (int i = 0; i < D; ++i)
                    #pragma unroll
                    for (int j = 0; j < D; ++j) {
                        if (MIXED && (i >= rank || j >= rank)) continue;
                        sinv_b[i * D + j] = make_float2(Ir[i][j], Ii[i][j]);
                        tblk_b[i * D + j] = make_float2(Tr[i][j], Ti[i][j]);
                    }
            }
        }
    }
    if constexpr (USE_QEXT) __pipeline_wait_prior(0);
    wood_solver_barrier<WideSolver>();

    // 2) G = Q @ T -> Z. The one full-Hermitian consumer of Q. PACK reads Q[a][bb]
    // so the compiler fully unrolls it and the K shared loads pipeline; `a` is warp-
    // uniform so the lower/upper select is branch-uniform (no divergence). NOT bit-
    // exact vs the square path (the conj reconstruction rounds the imag FMA ~1 ULP
    // differently) but far inside Gate-1 2% / 0.5 dB MI. Order (bb=0..K-1) unchanged.
    // T (dTblk) is structurally block-diagonal: only the D x D diagonal block of
    // each UE is ever non-zero (zero_blockdiag memsets the K*K buffer to exact 0,
    // k_decode writes only rows/cols [u*D, u*D+D) per UE u; the standalone
    // verifier's build_block_diag zeros then fills the same D x D blocks). So for
    // output column k the only non-zero T[bb][k] are the D rows bb in k's own UE
    // block [base, base+D), base=(k/D)*D. The other K-D contraction terms multiply
    // an EXACT zero and add exactly nothing (finite + 0.0 == finite), so summing
    // only those D rows -- in the same increasing-bb order -- is BIT-EXACT while
    // cutting the per-element contraction (and its T global-read traffic) from K to
    // D. D=kDStreams is a compile-time constexpr; the K-D skipped iterations were
    // provably-zero work, not a dropped/partial output.
    // FUSE reads T from the compact shared block instead of global dTblk: for
    // column k the D non-zero rows are k's own UE block, so T[bb][k] (bb=base+i)
    // maps to Tblk_sh[ue=k/D][row i][col k-base] -- bit-identical to the global
    // read it replaces.
    if constexpr (PACK) {
        for (int e = t; e < K * K; e += 64) {
            const int a = e / K, k = e % K;
            const int base = MIXED ? blkOfS[k] : (k / D) * D;
            const int rank = MIXED ? rkOfS[k] : D;
            const int ue = MIXED ? ueOfS[k] : (k / D);
            float2 acc = make_float2(0.0f, 0.0f);
            #pragma unroll
            for (int i = 0; i < D; ++i) {
                if constexpr (MIXED) { if (i >= rank) break; }
                const int bb = base + i;
                const bool lo = (bb <= a);
                const float2 v = q[lo ? qoff<K, PACK, PADSQ>(a, bb) : qoff<K, PACK, PADSQ>(bb, a)];
                const float2 qab = lo ? v : make_float2(v.x, -v.y);  // Q[a][bb]=conj(Q[bb][a])
                float2 tval;
                if constexpr (FUSE)
                    tval = Tblk_sh[(s * NUE + ue) * (D * D) + i * D + (k - base)];
                else
                    tval = T[koff + bb * K + k];
                acc = c_add(acc, c_mul(qab, tval));
            }
            z[e] = acc;
        }
    } else {
        for (int e = t; e < K * K; e += 64) {
            const int a = e / K, k = e % K;
            const int base = MIXED ? blkOfS[k] : (k / D) * D;
            const int rank = MIXED ? rkOfS[k] : D;
            const int ue = MIXED ? ueOfS[k] : (k / D);
            float2 acc = make_float2(0.0f, 0.0f);
            #pragma unroll
            for (int i = 0; i < D; ++i) {
                if constexpr (MIXED) { if (i >= rank) break; }
                const int bb = base + i;
                float2 tval;
                if constexpr (FUSE)
                    tval = Tblk_sh[(s * NUE + ue) * (D * D) + i * D + (k - base)];
                else
                    tval = T[koff + bb * K + k];
                acc = c_add(acc, c_mul(q[a * K + bb], tval));
            }
            z[e] = acc;
        }
    }
    wood_solver_barrier<WideSolver>();

    // 3) M = S^{-1} + (1/mu) Q  (Hermitian). PACK writes the lower triangle only
    // (Cholesky/solve read row>=col); S^{-1} is read from its square global layout.
    // FUSE splits this into a uniform (1/mu)Q pass and a compact block-diagonal
    // S^{-1} add read from shared -- bit-exact (si.x + inv_mu*qq.x == inv_mu*qq.x +
    // si.x; +kMEps last, same as before), and it drops the K x K global S^{-1} read
    // WITHOUT the divergent branch a per-element load-skip needs (gen10-0041).
    if constexpr (FUSE) {
        if constexpr (PACK) {
            for (int e = t; e < K * K; e += 64) {
                const int a = e / K, bb = e % K;
                if (bb > a) continue;
                const int idx = qoff<K, PACK, PADSQ>(a, bb);
                float2 qq = q[idx];
                q[idx] = make_float2(inv_mu * qq.x, inv_mu * qq.y);
            }
        } else {
            for (int e = t; e < K * K; e += 64) {
                float2 qq = q[e];
                q[e] = make_float2(inv_mu * qq.x, inv_mu * qq.y);
            }
        }
        wood_solver_barrier<WideSolver>();
        float2* sinv_s = Sinv_sh + s * NUE * D * D;
        for (int c = t; c < NUE * D * D; c += 64) {
            const int u = c / (D * D), cc = c % (D * D), i = cc / D, j = cc % D;
            if constexpr (PACK) { if (j > i) continue; }   // PACK stores lower tri
            int a, bb;
            if constexpr (MIXED) {
                const int rank = offS[u + 1] - offS[u];
                if (i >= rank || j >= rank) continue;
                a = offS[u] + i;
                bb = offS[u] + j;
            } else {
                a = u * D + i;
                bb = u * D + j;
            }
            const int idx = qoff<K, PACK, PADSQ>(a, bb);
            const float2 si = sinv_s[c];
            float2 m = q[idx];
            m.x += si.x;
            m.y += si.y;
            if (i == j) m.x += Cfg::kMEps;
            q[idx] = m;
        }
        if constexpr (MIXED) {
            const int kReal = offS[NUE];
            for (int k = t + kReal; k < K; k += 64)
                q[qoff<K, PACK, PADSQ>(k, k)].x += Cfg::kMEps;
        }
    } else if constexpr (PACK) {
        for (int e = t; e < K * K; e += 64) {
            const int a = e / K, bb = e % K;
            if (bb > a) continue;
            const int idx = qoff<K, PACK, PADSQ>(a, bb);
            float2 qq = q[idx], si = Sinv[koff + e];
            float2 m = make_float2(si.x + inv_mu * qq.x, si.y + inv_mu * qq.y);
            if (a == bb) m.x += Cfg::kMEps;
            q[idx] = m;
        }
    } else {
        for (int e = t; e < K * K; e += 64) {
            float2 qq = q[e], si = Sinv[koff + e];
            float2 m = make_float2(si.x + inv_mu * qq.x, si.y + inv_mu * qq.y);
            if ((e / K) == (e % K)) m.x += Cfg::kMEps;
            q[e] = m;
        }
    }
    wood_solver_barrier<WideSolver>();

    constexpr bool TEMPORAL_OVL = HPRESTAGE;
    if constexpr (TEMPORAL_OVL) {
        constexpr int GRP = 2;
        // The full one-cell wide CTA can expose fixed column indices without
        // changing the ascending trailing-update or forward-substitution order.
        // Other execution windows retain the reference unroll policy.
        constexpr int TU_FACT = (K == 16) ? (K - 1) : (WideRecon ? K : 8);
        constexpr int JB_UNROLL = (K == 16 || WideRecon) ? (K / GRP) : 1;
        float dacc = 0.0f;                                 // running diagonal accumulator (warp-0, lane owns row lane)
        #pragma unroll (JB_UNROLL)
        for (int jb = 0; jb < K; jb += GRP) {
            if (w2 == 0) {                                 // warp-0: Cholesky columns [jb, jb+GRP)
                #pragma unroll
                for (int jj = 0; jj < GRP; ++jj) {
                    const int j = jb + jj;
                    if (j >= K) break;
                    chol_col<K, PACK, PADSQ, TU_FACT>(q, id, j, lane, dacc, FULL, Cfg::kDiagEps);
                    __syncwarp();                          // finalize column j before column j+1 reads it
                }
            } else if (lane < K) {                         // warp-1: forward steps [jb-GRP, jb) (prev group)
                #pragma unroll
                for (int jj = 0; jj < GRP; ++jj) {
                    const int i = jb - GRP + jj;
                    if (i < 0) continue;
                    const int k = lane;
                    float2 sv = z[i * K + k];
                    for (int p = 0; p < i; ++p) sv = c_sub(sv, c_mul(q[qoff<K, PACK, PADSQ>(i, p)], z[p * K + k]));
                    const float ri = id[i];
                    z[i * K + k] = make_float2(sv.x * ri, sv.y * ri);
                }
            }
            wood_solver_barrier<WideSolver>();                               // publish L cols [jb,jb+GRP) + forward z[jb-GRP,jb)
        }
        if (w2 == 1 && lane < K) {
            #pragma unroll
            for (int jj = 0; jj < GRP; ++jj) {
                const int i = K - GRP + jj;
                if (i < 0) continue;
                const int k = lane;
                float2 sv = z[i * K + k];
                #pragma unroll
                for (int p = 0; p < i; ++p) sv = c_sub(sv, c_mul(q[qoff<K, PACK, PADSQ>(i, p)], z[p * K + k]));
                const float ri = id[i];
                z[i * K + k] = make_float2(sv.x * ri, sv.y * ri);
            }
        }
        wood_solver_barrier<WideSolver>();                                   // full forward z published before back-solve

        if constexpr (K == 32) {
            constexpr int SR = 4;                          // exposed-tail rows [0,SR); [SR,K) hidden
            constexpr int LD = PADSQ ? (K + 1) : K;        // PADSQ always true under HPRESTAGE (SPB=1)
            float* Hr1 = Hpre + s * 2 * N * RLD;
            float* Hi1 = Hr1 + N * RLD;
            float* Zr1 = Zpre + s * 2 * K * RLD;
            float* Zi1 = Zr1 + K * RLD;
            const float2* tb = (FUSE) ? (Tblk_sh + s * NUE * D * D) : nullptr;
            if (w2 == 0 && lane < K) {
                const int k = lane;
                constexpr int GRP_B = 4;                       // (K-SR) % GRP_B == 0
                #pragma unroll
                for (int b = K - GRP_B; b >= SR; b -= GRP_B) {
                    float2 svt[GRP_B];
                    #pragma unroll
                    for (int jj = 0; jj < GRP_B; ++jj) svt[jj] = z[(b + jj) * K + k];
                    #pragma unroll 4
                    for (int p = b + GRP_B; p < K; ++p) {
                        const float2 zp = z[p * K + k];
                        #pragma unroll
                        for (int jj = 0; jj < GRP_B; ++jj)
                            svt[jj] = c_sub(svt[jj], c_mul_conja(q[p * LD + (b + jj)], zp));
                    }
                    #pragma unroll
                    for (int m2 = GRP_B - 1; m2 >= 0; --m2) {
                        const int col = b + m2;
                        const float rc = id[col];
                        const float2 yc = make_float2(svt[m2].x * rc, svt[m2].y * rc);
                        z[col * K + k] = yc;
                        #pragma unroll
                        for (int jj = 0; jj < m2; ++jj)
                            svt[jj] = c_sub(svt[jj], c_mul_conja(q[col * LD + (b + jj)], yc));
                    }
                }
            } else if (w2 == 1 && active && !WideRecon) {
                for (int e = lane; e < N * K; e += 32) {
                    const float2 h = hb[e];
                    const int r = e / K, c = e % K;        // padded-row store (ldm = RLD)
                    Hr1[r * RLD + c] = nvcuda::wmma::__float_to_tf32(h.x);
                    Hi1[r * RLD + c] = nvcuda::wmma::__float_to_tf32(h.y);
                }
            }
            wood_solver_barrier<WideSolver>();                               // Y rows [SR,K) published; WideRecon Hpre joins at the full CTA barrier.
            if (w2 == 0 && lane < K) {
                const int k = lane;
                constexpr int GRP_B = 4;                       // SR == GRP_B: single block [0,SR)
                #pragma unroll
                for (int b = SR - GRP_B; b >= 0; b -= GRP_B) {
                    float2 svt[GRP_B];
                    #pragma unroll
                    for (int jj = 0; jj < GRP_B; ++jj) svt[jj] = z[(b + jj) * K + k];
                    #pragma unroll 4
                    for (int p = b + GRP_B; p < K; ++p) {
                        const float2 zp = z[p * K + k];
                        #pragma unroll
                        for (int jj = 0; jj < GRP_B; ++jj)
                            svt[jj] = c_sub(svt[jj], c_mul_conja(q[p * LD + (b + jj)], zp));
                    }
                    #pragma unroll
                    for (int m2 = GRP_B - 1; m2 >= 0; --m2) {
                        const int col = b + m2;
                        const float rc = id[col];
                        const float2 yc = make_float2(svt[m2].x * rc, svt[m2].y * rc);
                        z[col * K + k] = yc;
                        #pragma unroll
                        for (int jj = 0; jj < m2; ++jj)
                            svt[jj] = c_sub(svt[jj], c_mul_conja(q[col * LD + (b + jj)], yc));
                    }
                }
            } else if (w2 == 1) {
                for (int e = SR * K + lane; e < K * K; e += 32) {
                    const int a = e / K, kk = e % K;
                    const float2 y = z[e];
                    float2 inner = make_float2(-y.x, -y.y);
                    if constexpr (FUSE) {
                        if (a / D == kk / D) {             // on the block diagonal: += mu*T
                            const int u = a / D, ii = a % D, jj = kk % D;
                            const float2 tt = tb[u * D * D + ii * D + jj];
                            inner.x += muv * tt.x;
                            inner.y += muv * tt.y;
                        }
                    }
                    Zr1[a * RLD + kk] = recon_inner_tf32<kReconSplitTf32<K>>(inner.x);
                    Zi1[a * RLD + kk] = recon_inner_tf32<kReconSplitTf32<K>>(inner.y);
                }
            }
            wood_solver_barrier<WideSolver>();                               // rows [0,SR) of Y + Zpre[SR,K) published
            for (int e = t; e < SR * K; e += 64) {
                const int a = e / K, kk = e % K;
                const float2 y = z[e];
                float2 inner = make_float2(-y.x, -y.y);
                if constexpr (FUSE) {
                    if (a / D == kk / D) {
                        const int u = a / D, ii = a % D, jj = kk % D;
                        const float2 tt = tb[u * D * D + ii * D + jj];
                        inner.x += muv * tt.x;
                        inner.y += muv * tt.y;
                    }
                }
                Zr1[a * RLD + kk] = recon_inner_tf32<kReconSplitTf32<K>>(inner.x);
                Zi1[a * RLD + kk] = recon_inner_tf32<kReconSplitTf32<K>>(inner.y);
            }
            wood_solver_barrier<WideSolver>();                               // Zpre/Y ready; WideRecon Hpre joins at the full CTA barrier.
        } else {
            constexpr int SR = 4;                          // exposed-tail rows [0,SR); [SR,K) de-interleaved in-shadow
            float* Hr1 = Hpre + s * 2 * N * RLD;
            float* Hi1 = Hr1 + N * RLD;
            float* Zr1 = Zpre + s * 2 * K * RLD;
            float* Zi1 = Zr1 + K * RLD;
            const float2* tb = (FUSE) ? (Tblk_sh + s * NUE * D * D) : nullptr;
            if (w2 == 0 && lane < K) {
                const int k = lane;
                constexpr int GRP_B = 4;
                #pragma unroll
                for (int b = K - GRP_B; b >= SR; b -= GRP_B) {
                    float2 svt[GRP_B];
                    #pragma unroll
                    for (int jj = 0; jj < GRP_B; ++jj) svt[jj] = z[(b + jj) * K + k];
                    #pragma unroll 4
                    for (int p = b + GRP_B; p < K; ++p) {
                        const float2 zp = z[p * K + k];
                        #pragma unroll
                        for (int jj = 0; jj < GRP_B; ++jj)
                            svt[jj] = c_sub(svt[jj], c_mul_conja(q[qoff<K, PACK, PADSQ>(p, b + jj)], zp));
                    }
                    #pragma unroll
                    for (int m2 = GRP_B - 1; m2 >= 0; --m2) {
                        const int col = b + m2;
                        const float rc = id[col];
                        const float2 yc = make_float2(svt[m2].x * rc, svt[m2].y * rc);
                        z[col * K + k] = yc;
                        #pragma unroll
                        for (int jj = 0; jj < m2; ++jj)
                            svt[jj] = c_sub(svt[jj], c_mul_conja(q[qoff<K, PACK, PADSQ>(col, b + jj)], yc));
                    }
                }
            } else if (w2 == 1 && active && !WideRecon) {
                for (int e = lane; e < N * K; e += 32) {
                    const float2 h = hb[e];
                    const int r = e / K, c = e % K;        // padded-row store (ldm = RLD)
                    Hr1[r * RLD + c] = nvcuda::wmma::__float_to_tf32(h.x);
                    Hi1[r * RLD + c] = nvcuda::wmma::__float_to_tf32(h.y);
                }
            }
            wood_solver_barrier<WideSolver>();                               // Y rows [SR,K) published; WideRecon Hpre joins at the full CTA barrier.
            if (w2 == 0 && lane < K) {
                const int k = lane;
                constexpr int GRP_B = 4;                       // SR == GRP_B: single block [0,SR)
                #pragma unroll
                for (int b = SR - GRP_B; b >= 0; b -= GRP_B) {
                    float2 svt[GRP_B];
                    #pragma unroll
                    for (int jj = 0; jj < GRP_B; ++jj) svt[jj] = z[(b + jj) * K + k];
                    #pragma unroll 4
                    for (int p = b + GRP_B; p < K; ++p) {
                        const float2 zp = z[p * K + k];
                        #pragma unroll
                        for (int jj = 0; jj < GRP_B; ++jj)
                            svt[jj] = c_sub(svt[jj], c_mul_conja(q[qoff<K, PACK, PADSQ>(p, b + jj)], zp));
                    }
                    #pragma unroll
                    for (int m2 = GRP_B - 1; m2 >= 0; --m2) {
                        const int col = b + m2;
                        const float rc = id[col];
                        const float2 yc = make_float2(svt[m2].x * rc, svt[m2].y * rc);
                        z[col * K + k] = yc;
                        #pragma unroll
                        for (int jj = 0; jj < m2; ++jj)
                            svt[jj] = c_sub(svt[jj], c_mul_conja(q[qoff<K, PACK, PADSQ>(col, b + jj)], yc));
                    }
                }
            } else if (w2 == 1) {
                for (int e = SR * K + lane; e < K * K; e += 32) {
                    const int a = e / K, kk = e % K;
                    const float2 y = z[e];
                    float2 inner = make_float2(-y.x, -y.y);
                    if constexpr (FUSE) {
                        if (a / D == kk / D) {             // on the block diagonal: += mu*T
                            const int u = a / D, ii = a % D, jj = kk % D;
                            const float2 tt = tb[u * D * D + ii * D + jj];
                            inner.x += muv * tt.x;
                            inner.y += muv * tt.y;
                        }
                    }
                    Zr1[a * RLD + kk] = recon_inner_tf32<kReconSplitTf32<K>>(inner.x);
                    Zi1[a * RLD + kk] = recon_inner_tf32<kReconSplitTf32<K>>(inner.y);
                }
            }
            wood_solver_barrier<WideSolver>();                               // rows [0,SR) of Y + Zpre[SR,K) published
            for (int e = t; e < SR * K; e += 64) {
                const int a = e / K, kk = e % K;
                const float2 y = z[e];
                float2 inner = make_float2(-y.x, -y.y);
                if constexpr (FUSE) {
                    if (a / D == kk / D) {
                        const int u = a / D, ii = a % D, jj = kk % D;
                        const float2 tt = tb[u * D * D + ii * D + jj];
                        inner.x += muv * tt.x;
                        inner.y += muv * tt.y;
                    }
                }
                Zr1[a * RLD + kk] = recon_inner_tf32<kReconSplitTf32<K>>(inner.x);
                Zi1[a * RLD + kk] = recon_inner_tf32<kReconSplitTf32<K>>(inner.y);
            }
            wood_solver_barrier<WideSolver>();                               // Zpre/Y ready; WideRecon Hpre joins at the full CTA barrier.
        }
    } else if constexpr ((SPB == 2 || GroupedD4) && PACK) { // K16 padded; K32 packed.
        if constexpr (RECON_PRE) {
            // Fire tile-w2's cold channel-H load now, ahead of the serial Cholesky, so its
            // global latency overlaps the exposed factorization + forward/back-solve instead
            // of stalling the first recon MMA. Same address/values as the recon-entry load it
            // replaces (consumed via `hpre`) -> bit-identical result.
            const __half2* hb16_pre = H16 + (active ? hoff : 0);
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int e = lane + 32 * i;
                hcur_pre[i] = hb16_pre[(w2 * 16 + e / K) * K + (e % K)];
            }
        }
        constexpr int GRP = 4;
        // K32 Cholesky trailing-update unroll width is residency-gated (FUSE_BS), mirroring the
        // back-solve GRP_B gate below. FUSE_BS=false (near-full co-scheduled B816) keeps the
        // measured TU=8 U-optimum that fits the 100-reg budget -- byte-identical to base. FUSE_BS=
        // true (grid-starved single-subset B408, ~0.5-0.8 residency wave) fully unrolls the
        // per-column trailing-update reduction (TU=K -> all columns j<=K-1<K fully unroll): with
        // few co-resident warps to hide the dependent shared-load latency of the older-term reads
        // q[i][p]/q[j][p], floating all of them into flight on warp-0's exposed serial Cholesky
        // chain shortens each column's critical path. Afforded by the 140-reg cap the same
        // FUSE_BS gate already raises in wood_maxnreg (base B408 kernel sits at 119/140). Pure
        // #pragma-unroll scheduling: the serial sv summation order (p ascending) is unchanged, so
        // this is bit-exact -- it only changes how many older-term loads are issued ahead.
        constexpr int TU_FACT   = (K == 16) ? (K - 1) : (FUSE_BS ? 16 : 8);
        constexpr int JB_UNROLL = K / GRP;   // K16: 16/4=4 (unchanged); K32: 32/4=8 (NEW: jb->compile-time)
        float dacc = 0.0f;                                 // running diagonal accumulator (warp-0, lane owns row lane)
        #pragma unroll (JB_UNROLL)
        for (int jb = 0; jb < K; jb += GRP) {
            if (w2 == 0) {                                 // warp-0: Cholesky columns [jb, jb+GRP)
                #pragma unroll
                for (int jj = 0; jj < GRP; ++jj) {
                    const int j = jb + jj;
                    if (j >= K) break;
                    chol_col<K, PACK, PADSQ, TU_FACT>(q, id, j, lane, dacc, FULL, Cfg::kDiagEps);
                    __syncwarp();
                }
            } else if (lane < K) {                         // warp-1: forward steps [jb-GRP, jb) (prev group)
                if constexpr (!PADSQ) {
                    const int k = lane;
                    const int i0 = jb - GRP;                // first column of the previous group
                    if (i0 >= 0) {
                        float2 sv[GRP];
                        #pragma unroll
                        for (int jj = 0; jj < GRP; ++jj) sv[jj] = z[(i0 + jj) * K + k];
                        #pragma unroll 4
                        for (int p = 0; p < i0; ++p) {
                            const float2 zp = z[p * K + k];
                            #pragma unroll
                            for (int jj = 0; jj < GRP; ++jj)
                                sv[jj] = c_sub(sv[jj], c_mul(q[qoff<K, PACK, PADSQ>(i0 + jj, p)], zp));
                        }
                        #pragma unroll
                        for (int m = 0; m < GRP; ++m) {
                            const int im = i0 + m;
                            const float rim = id[im];
                            const float2 zm = make_float2(sv[m].x * rim, sv[m].y * rim);
                            z[im * K + k] = zm;
                            #pragma unroll
                            for (int jj = m + 1; jj < GRP; ++jj)
                                sv[jj] = c_sub(sv[jj], c_mul(q[qoff<K, PACK, PADSQ>(i0 + jj, im)], zm));
                        }
                    }
                } else {
                    #pragma unroll
                    for (int jj = 0; jj < GRP; ++jj) {
                        const int i = jb - GRP + jj;
                        if (i < 0) continue;
                        const int k = lane;
                        float2 sv = z[i * K + k];
                        for (int p = 0; p < i; ++p) sv = c_sub(sv, c_mul(q[qoff<K, PACK, PADSQ>(i, p)], z[p * K + k]));
                        const float ri = id[i];
                        z[i * K + k] = make_float2(sv.x * ri, sv.y * ri);
                    }
                }
            }
            wood_solver_barrier<WideSolver>();
        }
        if constexpr (!PADSQ) {
            if (w2 == 0 && lane < K) {
                const int k = lane;
                constexpr int i0 = K - GRP;                    // first tail column (K32: 28)
                float2 svt[GRP];
                #pragma unroll
                for (int jj = 0; jj < GRP; ++jj) svt[jj] = z[(i0 + jj) * K + k];
                #pragma unroll 4
                for (int p = 0; p < i0; ++p) {
                    const float2 zp = z[p * K + k];
                    #pragma unroll
                    for (int jj = 0; jj < GRP; ++jj)
                        svt[jj] = c_sub(svt[jj], c_mul(q[qoff<K, PACK, PADSQ>(i0 + jj, p)], zp));
                }
                #pragma unroll
                for (int m = 0; m < GRP; ++m) {
                    const int im = i0 + m;
                    const float rim = id[im];
                    const float2 zm = make_float2(svt[m].x * rim, svt[m].y * rim);
                    z[im * K + k] = zm;
                    #pragma unroll
                    for (int jj = m + 1; jj < GRP; ++jj)
                        svt[jj] = c_sub(svt[jj], c_mul(q[qoff<K, PACK, PADSQ>(i0 + jj, im)], zm));
                }
                // K32 back-solve width is residency-gated (FUSE_BS, set only for the grid-starved
                // single-subset B408 where occupancy is grid-limited). FUSE_BS=false (near-full
                // co-scheduled B816) keeps the measured GRP_B=8 / 4-block ILP-saturation peak at
                // 100 regs. FUSE_BS=true takes GRP_B=16 / 2 descending blocks: half as many serial
                // block boundaries and 16-way (vs 8-way) cross-block fold ILP, at the cost of a
                // 32-reg svt block (afforded by the 140 cap gated in wood_maxnreg). The triangular
                // back-solve is unchanged; only the block grouping (and thus fp32 summation order,
                // ~1e-6 ULP) differs -- accuracy-gated by Gate-2, algebraically identical.
                constexpr int GRP_B = FUSE_BS ? 16 : 8;        // K32: descending blocks of GRP_B rows
                #pragma unroll
                for (int b = K - GRP_B; b >= 0; b -= GRP_B) {  // b compile-time (K/GRP_B blocks)
                    float2 svt[GRP_B];
                    #pragma unroll
                    for (int jj = 0; jj < GRP_B; ++jj) svt[jj] = z[(b + jj) * K + k];
                    #pragma unroll 4
                    for (int p = b + GRP_B; p < K; ++p) {
                        const float2 zp = z[p * K + k];
                        #pragma unroll
                        for (int jj = 0; jj < GRP_B; jj += 2) {  // cols b+jj,b+jj+1 adjacent in tiled -> one float4
                            const float4 q4 = *reinterpret_cast<const float4*>(&q[qoff<K, PACK, PADSQ>(p, b + jj)]);
                            svt[jj]     = c_sub(svt[jj],     c_mul_conja(make_float2(q4.x, q4.y), zp));
                            svt[jj + 1] = c_sub(svt[jj + 1], c_mul_conja(make_float2(q4.z, q4.w), zp));
                        }
                    }
                    #pragma unroll
                    for (int m2 = GRP_B - 1; m2 >= 0; --m2) {
                        const int col = b + m2;
                        const float rc = id[col];
                        const float2 yc = make_float2(svt[m2].x * rc, svt[m2].y * rc);
                        z[col * K + k] = yc;
                        int jj = 0;
                        #pragma unroll
                        for (; jj + 1 < m2; jj += 2) {           // cols b+jj,b+jj+1 adjacent -> one float4
                            const float4 q4 = *reinterpret_cast<const float4*>(&q[qoff<K, PACK, PADSQ>(col, b + jj)]);
                            svt[jj]     = c_sub(svt[jj],     c_mul_conja(make_float2(q4.x, q4.y), yc));
                            svt[jj + 1] = c_sub(svt[jj + 1], c_mul_conja(make_float2(q4.z, q4.w), yc));
                        }
                        if (jj < m2)                             // odd-count leftover (single column)
                            svt[jj] = c_sub(svt[jj], c_mul_conja(q[qoff<K, PACK, PADSQ>(col, b + jj)], yc));
                    }
                }
            }
        } else {
            if (w2 == 1 && lane < K) {                          // forward tail [K-GRP, K) on warp-1
                const int k = lane;
                if constexpr (FUSE_BS) {
                    // Grid-starved fused subset only: serve the most-recent term (p=i-1) from
                    // the register `prev` instead of a shared store->load RAW bubble. The
                    // summation order is unchanged (p=i-1 stays the last term) -> bit-exact.
                    // Gated to FUSE_BS via `if constexpr` (untaken branch is not compiled, so
                    // no register union): the occ-saturated unfused L16/B816 instantiation keeps
                    // the base non-prev form below, byte-identical to the champion, because the
                    // extra live `prev` there bumps registers and regressed those points.
                    float2 prev = make_float2(0.0f, 0.0f);
                    #pragma unroll
                    for (int jj = 0; jj < GRP; ++jj) {
                        const int i = K - GRP + jj;
                        if (i < 0) continue;
                        float2 sv = z[i * K + k];
                        const int plim = (jj == 0) ? i : (i - 1);
                        #pragma unroll
                        for (int p = 0; p < plim; ++p) sv = c_sub(sv, c_mul(q[qoff<K, PACK, PADSQ>(i, p)], z[p * K + k]));
                        if (jj > 0) sv = c_sub(sv, c_mul(q[qoff<K, PACK, PADSQ>(i, i - 1)], prev));
                        const float ri = id[i];
                        prev = make_float2(sv.x * ri, sv.y * ri);
                        z[i * K + k] = prev;
                    }
                } else {
                    #pragma unroll
                    for (int jj = 0; jj < GRP; ++jj) {
                        const int i = K - GRP + jj;
                        if (i < 0) continue;
                        float2 sv = z[i * K + k];
                        #pragma unroll
                        for (int p = 0; p < i; ++p) sv = c_sub(sv, c_mul(q[qoff<K, PACK, PADSQ>(i, p)], z[p * K + k]));
                        const float ri = id[i];
                        z[i * K + k] = make_float2(sv.x * ri, sv.y * ri);
                    }
                }
            }
            wood_solver_barrier<WideSolver>();                                   // full forward z published before back-solve
            if (w2 == 0 && lane < K) {
                const int k = lane;
                if constexpr (K == 16 && FUSE_BS) {
                    // Fused two-block back-substitution (K16 = exactly two 8-row blocks).
                    // FUSE_BS gate: enabled only for grid-starved split subsets (small cnt);
                    // large subsets fall to the register-cheaper GRP_B=8 base below, whose
                    // recon-prefetch cold-load latency is already hidden by co-resident CTAs.
                    // The champion GRP_B=8 form ran block-hi [8,16), *stored* y[8..15] to
                    // shared z, then block-lo [0,8) re-read them as its p-loop operands --
                    // a store->load RAW bubble plus 8 dependent shared loads on the exposed
                    // (warp-1 idle) back-solve critical path. Here block-hi's y[col] is
                    // folded into block-lo's accumulators (slo) directly from the register
                    // yc as it is produced, so block-lo's cross-block reduction overlaps the
                    // block-hi m2 recurrence and needs no shared round-trip. The slo p-fold
                    // now runs in descending col order (15..8) instead of the prior 8..15:
                    // a fp32 FMA-order reassociation (~1e-6 ULP), accuracy-gated by Gate-2.
                    constexpr int HB = 8;                          // block half-width (K/2)
                    float2 shi[HB], slo[HB];
                    #pragma unroll
                    for (int jj = 0; jj < HB; ++jj) shi[jj] = z[(HB + jj) * K + k];
                    #pragma unroll
                    for (int jj = 0; jj < HB; ++jj) slo[jj] = z[jj * K + k];
                    #pragma unroll
                    for (int m2 = HB - 1; m2 >= 0; --m2) {         // block-hi rows 15..8
                        const int col = HB + m2;
                        const float rc = id[col];
                        const float2 yc = make_float2(shi[m2].x * rc, shi[m2].y * rc);
                        z[col * K + k] = yc;
                        #pragma unroll
                        for (int jj = 0; jj < m2; ++jj)           // block-hi within-block fan-out
                            shi[jj] = c_sub(shi[jj], c_mul_conja(q[qoff<K, PACK, PADSQ>(col, HB + jj)], yc));
                        #pragma unroll
                        for (int jj = 0; jj < HB; ++jj)           // cross-block fold into block-lo (register-served)
                            slo[jj] = c_sub(slo[jj], c_mul_conja(q[qoff<K, PACK, PADSQ>(col, jj)], yc));
                    }
                    #pragma unroll
                    for (int m2 = HB - 1; m2 >= 0; --m2) {         // block-lo rows 7..0 (p-fold already applied)
                        const int col = m2;
                        const float rc = id[col];
                        const float2 yc = make_float2(slo[m2].x * rc, slo[m2].y * rc);
                        z[col * K + k] = yc;
                        #pragma unroll
                        for (int jj = 0; jj < m2; ++jj)
                            slo[jj] = c_sub(slo[jj], c_mul_conja(q[qoff<K, PACK, PADSQ>(col, jj)], yc));
                    }
                } else {
                    constexpr int GRP_B = 8;                       // K16: 2 descending blocks of 8 rows (ILP-saturation peak)
                    #pragma unroll
                    for (int b = K - GRP_B; b >= 0; b -= GRP_B) {  // b compile-time
                        float2 svt[GRP_B];
                        #pragma unroll
                        for (int jj = 0; jj < GRP_B; ++jj) svt[jj] = z[(b + jj) * K + k];
                        #pragma unroll 4
                        for (int p = b + GRP_B; p < K; ++p) {
                            const float2 zp = z[p * K + k];
                            #pragma unroll
                            for (int jj = 0; jj < GRP_B; ++jj)
                                svt[jj] = c_sub(svt[jj], c_mul_conja(q[qoff<K, PACK, PADSQ>(p, b + jj)], zp));
                        }
                        #pragma unroll
                        for (int m2 = GRP_B - 1; m2 >= 0; --m2) {
                            const int col = b + m2;
                            const float rc = id[col];
                            const float2 yc = make_float2(svt[m2].x * rc, svt[m2].y * rc);
                            z[col * K + k] = yc;
                            #pragma unroll
                            for (int jj = 0; jj < m2; ++jj)
                                svt[jj] = c_sub(svt[jj], c_mul_conja(q[qoff<K, PACK, PADSQ>(col, b + jj)], yc));
                        }
                    }
                }
            }
        }
        wood_solver_barrier<WideSolver>();
    } else {
    if constexpr (HPRESTAGE) {
        if (w2 == 1 && active) {
            float* Hr = Hpre + s * 2 * N * RLD;
            float* Hi = Hr + N * RLD;
            for (int e = lane; e < (N / 2) * K; e += 32) {
                const float2 h = hb[e];
                const int r = e / K, c = e % K;              // padded-row store (ldm = RLD)
                Hr[r * RLD + c] = nvcuda::wmma::__float_to_tf32(h.x);
                Hi[r * RLD + c] = nvcuda::wmma::__float_to_tf32(h.y);
            }
        }
    }

    if (w2 == 0) {
        float dacc = 0.0f;                                   // running diagonal accumulator (lane owns row lane)
        for (int j = 0; j < K; ++j) {
            chol_col<K, PACK, PADSQ, 8>(q, id, j, lane, dacc, FULL, Cfg::kDiagEps);
            __syncwarp();
        }
    }
    wood_solver_barrier<WideSolver>();

    if constexpr (HPRESTAGE) {
        if (w2 == 1 && active) {
            float* Hr = Hpre + s * 2 * N * RLD;
            float* Hi = Hr + N * RLD;
            for (int e = (N / 2) * K + lane; e < N * K; e += 32) {
                const float2 h = hb[e];
                const int r = e / K, c = e % K;              // padded-row store (ldm = RLD)
                Hr[r * RLD + c] = nvcuda::wmma::__float_to_tf32(h.x);
                Hi[r * RLD + c] = nvcuda::wmma::__float_to_tf32(h.y);
            }
        }
    }

    // solve M Y = G on warp 0 (lane k owns column k). A both-warps column split was
    // measured (+~1.2% standalone K32) but REGRESSED the scored pipeline, so reverted.
    if (w2 == 0 && lane < K) {
        const int k = lane;
        if constexpr (K == 16) {
            float2 prev = make_float2(0.0f, 0.0f);
            for (int i = 0; i < K; ++i) {              // forward: L z = g
                float2 sv = z[i * K + k];
                for (int p = 0; p < i - 1; ++p)        // older terms from shared (committed, MLP)
                    sv = c_sub(sv, c_mul(q[qoff<K, PACK, PADSQ>(i, p)], z[p * K + k]));
                if (i > 0)                             // most-recent term from register (breaks RAW)
                    sv = c_sub(sv, c_mul(q[qoff<K, PACK, PADSQ>(i, i - 1)], prev));
                const float ri = id[i];
                prev = make_float2(sv.x * ri, sv.y * ri);
                z[i * K + k] = prev;
            }
            prev = make_float2(0.0f, 0.0f);
            for (int i = K - 1; i >= 0; --i) {         // back: L^H y = z (reads rows p>i)
                float2 sv = z[i * K + k];
                if (i + 1 < K)                         // most-recent term (p=i+1, FIRST in order) from register
                    sv = c_sub(sv, c_mul_conja(q[qoff<K, PACK, PADSQ>(i + 1, i)], prev));
                for (int p = i + 2; p < K; ++p)        // older terms from shared, in original order
                    sv = c_sub(sv, c_mul_conja(q[qoff<K, PACK, PADSQ>(p, i)], z[p * K + k]));
                const float ri = id[i];
                prev = make_float2(sv.x * ri, sv.y * ri);
                z[i * K + k] = prev;
            }
        } else {
            for (int i = 0; i < K; ++i) {                  // forward: L z = g
                float2 sv = z[i * K + k];
                if constexpr (PACK && !PADSQ) {            // col-major: q[(row i,col p)] walk
                    int oip = i;                            // qoff(i,0)=i
                    for (int p = 0; p < i; ++p) {
                        sv = c_sub(sv, c_mul(q[oip], z[p * K + k]));
                        oip += K - 1 - p;                   // qoff(i,p)->qoff(i,p+1)
                    }
                } else {                                    // row-major square (LD=K) or PADSQ (LD=K+1)
                    constexpr int LD = PADSQ ? (K + 1) : K;
                    const int ti = i * LD;
                    for (int p = 0; p < i; ++p) sv = c_sub(sv, c_mul(q[ti + p], z[p * K + k]));
                }
                const float ri = id[i];
                z[i * K + k] = make_float2(sv.x * ri, sv.y * ri);
            }
            for (int i = K - 1; i >= 0; --i) {             // back: L^H y = z (reads column i = rows p>i)
                float2 sv = z[i * K + k];
                if constexpr (PACK && !PADSQ) {            // col-major: L[p][i] for p>i is CONTIGUOUS
                    int tp = cm_colbase<K>(i) + 1;          // qoff(i+1,i) = colbase(i)+1
                    for (int p = i + 1; p < K; ++p) {
                        sv = c_sub(sv, c_mul_conja(q[tp], z[p * K + k]));
                        ++tp;                               // qoff(p,i) -> qoff(p+1,i), stride 1
                    }
                } else {                                    // row-major square (LD=K) or PADSQ (LD=K+1)
                    constexpr int LD = PADSQ ? (K + 1) : K;
                    for (int p = i + 1; p < K; ++p) sv = c_sub(sv, c_mul_conja(q[p * LD + i], z[p * K + k]));
                }
                const float ri = id[i];
                z[i * K + k] = make_float2(sv.x * ri, sv.y * ri);
            }
        }
    }
    wood_solver_barrier<WideSolver>();
    }  // end if constexpr (TEMPORAL_OVL) { overlap } else { champion two-phase }

    } // 64-thread solver prefix (whole CTA for the original specialization).
    if constexpr(WideRecon) {
        __syncthreads(); // All solver writes, Hpre and folded Zpre are complete.
        wood_recon_tf32_four_warps<Cfg>(Hpre, Zpre, Vre + hoff, Vim + hoff,
                                      V + hoff, Vh ? Vh + hoff : nullptr, pw);
        return;
    }

    if constexpr(WideScalar) {
        __syncthreads(); // Both solver warps have completed the shared matrix.
        wood_recon_scalar_four_warps<Cfg>(hb, z, Tblk_sh, muv, V + hoff,
                                         Vh ? Vh + hoff : nullptr, pw);
        return;
    }

    bool fuse_step6_into_recon = false;
    if constexpr (TF32 && FUSE) fuse_step6_into_recon = (Vre != nullptr);
    if (!fuse_step6_into_recon) {
        if constexpr (FUSE) {
            for (int e = t; e < K * K; e += 64) {
                float2 y = z[e];
                z[e] = make_float2(-y.x, -y.y);
            }
            __syncthreads();
            float2* tblk_s = Tblk_sh + s * NUE * D * D;
            for (int c = t; c < NUE * D * D; c += 64) {
                const int u = c / (D * D), cc = c % (D * D), i = cc / D, j = cc % D;
                int a, kk;
                if constexpr (MIXED) {
                    const int rank = offS[u + 1] - offS[u];
                    if (i >= rank || j >= rank) continue;
                    a = offS[u] + i;
                    kk = offS[u] + j;
                } else {
                    a = u * D + i;
                    kk = u * D + j;
                }
                const int idx = a * K + kk;
                const float2 tt = tblk_s[c];
                float2 zz = z[idx];
                zz.x += muv * tt.x;
                zz.y += muv * tt.y;
                z[idx] = zz;
            }
        } else {
            for (int e = t; e < K * K; e += 64) {
                const int a = e / K, k = e % K;
                float2 tt = T[koff + a * K + k], y = z[e];
                z[e] = make_float2(muv * tt.x - y.x, muv * tt.y - y.y);
            }
        }
        __syncthreads();
    }

    // V_un reconstruction: V[n][k] = sum_a conj(H[n,a]) z[a,k], power-normalised. At
    // K16/K32 !STAGE with global scratch supplied, the K-deep serial scalar-complex FMA
    // chain is retired onto the tensor cores (wood_recon_wmma); each sample's 2 warps
    // cooperate. Otherwise the original scalar chain runs, bit-for-bit. K16 (N=64 > 2K)
    // needs a dedicated bf16 Hr/Hi buffer; K32 reuses z in place (Hsc unused, nullptr).
    bool wmma_done = false;
    // Mixed callers never provide WMMA reconstruction planes. The explicit
    // scalar specialization is selected only when uniform callers omit Vre.
    // Keep the WMMA fallback for uniform internal callers that supply scratch.
    if constexpr ((K == 16 || K == 32) && !STAGE && !ScalarOnly && !MIXED) {
        if (Vre != nullptr) {
            if constexpr (TF32) {
                float* hcc_s = nullptr;
                if constexpr (K == 16 && !HPRESTAGE) hcc_s = Hcc + s * 4 * 16 * K;
                const float* hpre_s = nullptr;
                if constexpr (HPRESTAGE) hpre_s = Hpre + s * 2 * N * RLD;   // padded ldm = RLD
                float* zpre_s = nullptr;
                if constexpr (HPRESTAGE) zpre_s = Zpre + s * 2 * K * RLD;
                const float2* tblk_r = nullptr;
                if constexpr (FUSE) tblk_r = Tblk_sh + s * NUE * D * D;
                // K16 with two samples per CTA used to take the block-scaled FP16
                // reconstruction (TF32-like precision). With kReconSplitTf32 it
                // stays on the 2xTF32 path so multi-cell batches get the same
                // accuracy as one cell.
                if constexpr ((K == 32 && !HPRESTAGE) || (K == 16 && SPB == 2 && !kReconSplitTf32<K>)) {
                    (void)hcc_s; (void)hpre_s; (void)zpre_s;
                    if constexpr (H16RECON) {
                        const __half2* hb16 = H16 + (active ? hoff : 0);
                        wood_recon_wmma_fp16<Cfg, FUSE, __half2, FUSE_BS>(hb16, z, q, Vre + hoff, Vim + hoff,
                                                  V + hoff, Vh ? Vh + hoff : nullptr, pw + s * 2, t,
                                                  w2, lane, active, muv, tblk_r,
                                                  RECON_PRE ? hcur_pre : nullptr);
                    } else {
                        wood_recon_wmma_fp16<Cfg, FUSE, float2, FUSE_BS>(hb, z, q, Vre + hoff, Vim + hoff,
                                                  V + hoff, Vh ? Vh + hoff : nullptr, pw + s * 2, t,
                                                  w2, lane, active, muv, tblk_r);
                    }
                } else {
                    wood_recon_wmma_tf32<Cfg, FUSE, HPRESTAGE, RECONPAD, HPRESTAGE>(hb, z, q, hcc_s, hpre_s, zpre_s, Vre + hoff, Vim + hoff, V + hoff,
                                              Vh ? Vh + hoff : nullptr, pw + s * 2, t,
                                              w2, lane, active, muv, tblk_r);
                }
            } else {
                __nv_bfloat16* Hsc = nullptr;
                if constexpr (K == 16) Hsc = Hbf + s * 2 * N * K;
                wood_recon_wmma<Cfg>(hb, z, q, Vre + hoff, Vim + hoff, V + hoff,
                                     Vh ? Vh + hoff : nullptr, pw + s * 2, t,
                                     w2, lane, active, Hsc);
            }
            wmma_done = true;
        }
    }
    if (!wmma_done) {
        float ploc = 0.0f;
        if (active) {
            if constexpr (!TF32 && FUSE) {
                // Outputs owned by this lane share the same Z column. Keep
                // each dot product's ascending K order, then add their powers in
                // the original e=t,t+64,... order before the unchanged reduction.
                constexpr int Outputs = K == 32 ? (SPB == 1 ? 8 : 4) : (NUE == 4 ? 2 : 4);
                static_assert(64 % K == 0 && (N * K) % (64 * Outputs) == 0);
                for (int first = t; first < N * K; first += 64 * Outputs) {
                    float2 accumulators[Outputs];
#pragma unroll
                    for (int output = 0; output < Outputs; ++output)
                    {
                        accumulators[output] = make_float2(0.0f, 0.0f);
                    }
                    const int k = first % K;
                    for (int a = 0; a < K; ++a) {
                        const float2 value = z[a * K + k];
#pragma unroll
                        for (int output = 0; output < Outputs; ++output) {
                            const int n = (first + output * 64) / K;
                            accumulators[output] = c_add(accumulators[output],
                                c_mul_conja(hb[n * K + a], value));
                        }
                    }
#pragma unroll
                    for (int output = 0; output < Outputs; ++output) {
                        const float2 acc = accumulators[output];
                        V[hoff + first + output * 64] = acc;
                        ploc += acc.x * acc.x + acc.y * acc.y;
                    }
                }
            } else {
                for (int e = t; e < N * K; e += 64) {
                    const int n = e / K, k = e % K;
                    float2 acc = make_float2(0.0f, 0.0f);
                    for (int a = 0; a < K; ++a)
                    {
                        acc = c_add(acc, c_mul_conja(hb[n * K + a], z[a * K + k]));
                    }
                    V[hoff + e] = acc;
                    ploc += acc.x * acc.x + acc.y * acc.y;
                }
            }
        }
        for (int o = 16; o > 0; o >>= 1) ploc += __shfl_down_sync(FULL, ploc, o);
        if (lane == 0) pw[s * 2 + w2] = ploc;
        __syncthreads();
        const float sf = 1.0f / sqrtf(pw[s * 2 + 0] + pw[s * 2 + 1] + Cfg::kNormEps);
        // Unnormalized acc above stays fp32 in V (read back here); only the FINAL
        // normalized store's destination differs. Vh != nullptr (intermediate stage)
        // writes V_1 as __half2 for the next WMMSE-aux call (bit-identical to the
        // fp32->aux-round path, half the V DRAM bytes; its fp32 write is dropped);
        // Vh == nullptr (final stage) writes fp32 V for the host / KPI read. Branch
        // hoisted out of the loop (loop-invariant) to preserve auto-unroll / ILP.
        if (active) {
            if (Vh) {
                for (int e = t; e < N * K; e += 64) {
                    const float2 v = V[hoff + e];
                    Vh[hoff + e] = __float22half2_rn(make_float2(v.x * sf, v.y * sf));
                }
            } else {
                for (int e = t; e < N * K; e += 64) {
                    const float2 v = V[hoff + e];
                    V[hoff + e] = make_float2(v.x * sf, v.y * sf);
                }
            }
        }
    }
}

#include "pg_phys_pack_impl.cuh"

template <class Cfg, int SPB, bool STAGE, bool USE_QEXT = false, bool FUSE = false,
          bool TF32 = false, bool HPRESTAGE = false, bool H16RECON = false,
          bool FUSE_BS = false, bool MIXED = false, bool WideRecon = false,
          bool ScalarOnly = false, bool WideScalar = false>
void launch_w2(const float2* H, const float2* Sinv, const float2* T, const float* mu, float2* V,
               int batch, cudaStream_t st, const float2* Qext = nullptr,
               const __half* raw = nullptr, const float2* S0pad = nullptr,
               const float2* T0pad = nullptr, const __half* mu_rel = nullptr,
               const float* Hen = nullptr, int dMax = 0, float* Vre = nullptr,
               float* Vim = nullptr, __half2* Vh = nullptr, const __half2* H16 = nullptr,
               const int* offsets = nullptr, int offsetStride = 0) {
    const int grid = (batch + SPB - 1) / SPB;
    (void)ml_bfw_1::launch_kernel<
        wmmse_phys_wood_kernel_w2<Cfg, SPB, STAGE, USE_QEXT, FUSE, TF32,
                                  HPRESTAGE, H16RECON, FUSE_BS, MIXED, WideRecon, ScalarOnly, WideScalar>>(
        dim3(grid), dim3((WideRecon || WideScalar) ? 128 : SPB * 64), 0, st, H, Sinv, T, mu, V, batch, Qext,
        raw, S0pad, T0pad, mu_rel, Hen, dMax, Vre, Vim, Vh, H16, offsets, offsetStride);
}

/**
 * Select scalar or scratch-backed reconstruction without changing sample packing.
 * All pointers are borrowed on the explicit caller-owned stream. Vre selects the
 * same arithmetic as the reference launcher: null uses scalar FP32; otherwise
 * Vre/Vim must name disjoint reconstruction planes sized batch*64*Cfg::kK.
 * Vh optionally receives the normalized half intermediate instead of final V.
 * No storage is allocated and no CUDA state is initialized here.
 * @tparam Cfg Uniform rank-four Physics layout.
 * @tparam Samples Independent samples per CTA, one or two.
 * @param[in] H Channel [batch,64,Cfg::kK].
 * @param[in] Q Channel Gram [batch,Cfg::kK,Cfg::kK].
 * @param[in] raw Body heads, with 48 half values per UE.
 * @param[in] S0pad,T0pad Padded AUX blocks [batch,Cfg::kNUe,dMax,dMax].
 * @param[in] mu,energy Per-sample relative mu and channel energy.
 * @param[in] dMax Padded AUX block dimension, at least Cfg::kDStreams.
 * @param[in,out] V FP32 reconstruction/final output [batch,64,Cfg::kK].
 * @param[out] Vh Optional half output with the same shape as V.
 * @param[in] batch Number of active samples; paired launches guard odd tails.
 * @param[in] stream Explicit caller-owned execution stream.
 * @param[in,out] Vre,Vim Optional WMMA scratch planes; see selection rule above.
 */
template <class Cfg, int Samples>
void launch_generic_fused(const float2* H, const float2* Q, const __half* raw,
                          const float2* S0pad, const float2* T0pad, const __half* mu,
                          const float* energy, int dMax, float2* V, __half2* Vh,
                          int batch, cudaStream_t stream, float* Vre, float* Vim) {
    if (Vre == nullptr)
    {
        launch_w2<Cfg, Samples, false, true, true, false, false, false,
                  false, false, false, true, Samples == 1 && Cfg::kK == 32>(
            H, nullptr, nullptr, nullptr, V, batch, stream, Q, raw, S0pad,
            T0pad, mu, energy, dMax, nullptr, Vim, Vh);
    }
    else
    {
        launch_w2<Cfg, Samples, false, true, true>(
            H, nullptr, nullptr, nullptr, V, batch, stream, Q, raw, S0pad,
            T0pad, mu, energy, dMax, Vre, Vim, Vh);
    }
}

// ------------------------------------------------------------- generic (D != 2)
// Rank-one and rank-four layouts dispatch before the rank-two specialization
// ladder in pg::phys / pg::phys_fused. Shared template edits can affect either
// family, so qualification uses the final linked binary for both.
//
// Generic points use scalar-FP32 reconstruction without staging or the TF32 /
// H-prestage / fp16-recon / fused-back-solve variants of the D=2 ladder.
// D4 fused launches normally pair samples; K32 additionally supports one sample
// per CTA for a complete native capacity-136 window. Both preserve the grouped
// solve and reconstruction arithmetic.
//
// The old square-Q layout made K32/SPB=2 exceed sm_80's 48 KB limit. The packed
// lower-triangle layout now keeps the D4 fused specialization below that limit;
// all configured architectures compile this instantiation in the full-rank gate.
// Rank 3 is absent on purpose: it does not divide either bucket, and PhysCfg's
// static_assert explains what that breaks. Adding it here would not compile.
#define ML_BFW_FOR_EACH_PHYS_GENERIC(X) \
    X(16, 1, PhysCfg16D1)                  \
    X(16, 4, PhysCfg16D4)                  \
    X(32, 1, PhysCfg32D1)                  \
    X(32, 4, PhysCfg32D4)

// Returns false if (bucket, d) has no generic point, which lets the caller fall
// through to phys_unsupported rather than launch something structurally wrong.
bool phys_generic(int bucket, int d, const float2* H, const float2* Sinv, const float2* T,
                  const float* mu, float2* V, int batch, cudaStream_t st, const float2* Qext) {
#define ML_BFW_PHYS_GENERIC_CASE(BK, DD, ALIAS)                                       \
    if (bucket == (BK) && d == (DD)) {                                                \
        using C = ml_bfw_1::samples::wmmse_phys::ALIAS;                                 \
        if (Qext) launch_w2<C, 1, false, /*USE_QEXT=*/true>(H, Sinv, T, mu, V, batch, \
                                                            st, Qext);                \
        else      launch_w2<C, 1, false, /*USE_QEXT=*/false>(H, Sinv, T, mu, V,       \
                                                             batch, st);              \
        return true;                                                                  \
    }
    ML_BFW_FOR_EACH_PHYS_GENERIC(ML_BFW_PHYS_GENERIC_CASE)
#undef ML_BFW_PHYS_GENERIC_CASE
    return false;
}

bool phys_fused_generic(int bucket, int d, const float2* H, const float2* Qext, const __half* raw,
                        const float2* S0pad, const float2* T0pad, const __half* mu_rel,
                        const float* Hen, int dMax, float2* V, __half2* Vh, int batch,
                        cudaStream_t st, float* Vre, float* Vim, const pg::ReconstructionPolicy reconstructionPolicy) {
#define ML_BFW_PHYS_GENERIC_CASE(BK, DD, ALIAS)                                                \
    if (bucket == (BK) && d == (DD)) {                                                         \
        using C = ml_bfw_1::samples::wmmse_phys::ALIAS;                                          \
        if constexpr ((BK) == 32 && (DD) == 4) {                                               \
            if (reconstructionPolicy == pg::ReconstructionPolicy::QualifiedSingleCell && batch == 136) { \
                launch_generic_fused<C, 1>(H, Qext, raw, S0pad, T0pad, mu_rel, Hen, dMax,      \
                    V, Vh, batch, st, Vre, Vim);                                                \
                return true;                                                                  \
            }                                                                                 \
        }                                                                                     \
        if constexpr ((DD) == 4) {                                                             \
            launch_generic_fused<C, 2>(H, Qext, raw, S0pad, T0pad, mu_rel, Hen, dMax,          \
                V, Vh, batch, st, Vre, Vim);                                                    \
        } else {                                                                               \
            launch_w2<C, 1, false, /*USE_QEXT=*/true, /*FUSE=*/true>(                          \
                H, nullptr, nullptr, nullptr, V, batch, st, Qext, raw, S0pad, T0pad, mu_rel,   \
                Hen, dMax, Vre, Vim, Vh);                                                      \
        }                                                                                      \
        return true;                                                                           \
    }
    ML_BFW_FOR_EACH_PHYS_GENERIC(ML_BFW_PHYS_GENERIC_CASE)
#undef ML_BFW_PHYS_GENERIC_CASE
    return false;
}

// (K, nUe) -> the compile-time (bucket, D) a PhysConfig covers, mirroring aux_resolve.
// The bucket is the K extent the kernel materializes (smem Q/Z, the K x K Cholesky,
// the WMMA tiles); D is the uniform per-UE rank.
//
// Two things differ from aux and are worth stating, because both are easy to get
// wrong from the outside:
//
//  - A problem smaller than its bucket must be presented zero-padded UP to the
//    bucket in K and nUe, as with pg::rzf / pg::aux -- EXCEPT that the padded
//    Sinv diagonal must be IDENTITY, not zero. M = S^-1 + Q/mu, and Q is zero on
//    the padded streams, so a zero-padded Sinv makes M singular there and the
//    Cholesky lands on kDiagEps. With an identity pad the padded M diagonal is 1,
//    G = Q T stays zero, hence Y = 0 and inner = mu T - Y = 0, so the padded V_un
//    columns are exactly zero and ||V_un||_F -- and thus the normalized V -- is
//    bit-identical to the unpadded solve.
//
//  - Unlike aux (whose only rank dependence is a block size), this kernel is
//    genuinely specialized on D: the block-diagonal T contraction indexes
//    base = (k/D)*D and the Sinv_sh/Tblk_sh footprints are NUE*D*D. So resolve
//    validates the general shape, but the dispatch below additionally rejects any
//    D this file has not instantiated -- see kPhysRankSupported. The in-kernel
//    S^-1 decode itself now covers d = 1..4 (spdInverse1/2 closed form, and
//    spdInverseN by diagonalization above that), so it is no longer the blocker.
struct PhysSel {
    int bucket;   // 16 or 32: the config's kK
    int d;        // 1..4: uniform per-UE rank
};

// Ranks with an instantiated config point. D=2 goes to the tuned ladder, D=1
// and D=4 to the single generic launch shape above.
//
// D=3 never reaches this test any more -- the tiling check above rejects it
// first, which is where it belongs, since the obstacle is that 5x3 and 10x3
// leave orphan streams rather than that an instantiation is missing. This stays
// as the guard for its literal meaning: a D that tiles the bucket but has no
// generic launch shape. Today there is none, so it is inert; it becomes load
// bearing the moment PhysCfg gains a bucket that admits a D this file does not
// instantiate.
constexpr bool kPhysRankSupported(int d) { return d == 1 || d == 2 || d == 4; }

bool phys_resolve(int K, int nUe, PhysSel& sel, const char*& why) {
    if (K <= 0 || nUe <= 0) { why = "K and nUe must be positive";                     return false; }
    if (K > 32)             { why = "K exceeds 32, the warp-per-sample Woodbury cap"; return false; }
    if (K % nUe != 0)       { why = "K is not a multiple of nUe (mixed rank is P6)";  return false; }
    sel.d = K / nUe;
    if (sel.d > 4)          { why = "per-UE rank exceeds 4";                          return false; }
    sel.bucket = (K <= 16) ? 16 : 32;
    // Exact rather than bucket/D == nUe, for the reason spelled out in
    // aux_resolve: the divide truncates on both sides, so K=16 nUe=5 used to
    // clear this test with D=3 and be stopped one line later by
    // kPhysRankSupported. That reported "no config point" when the real problem
    // is that 5 UEs x 3 streams tile 15 of 16 slots and leave an orphan. Saying
    // so here means the two resolvers refuse the same shapes for the same
    // reason, and kPhysRankSupported goes back to meaning only what its name
    // says.
    if (nUe * sel.d != sel.bucket) {
        why = "nUe * D does not tile the bucket exactly; present the problem "
              "zero-padded up to the bucket (rank 3 lands here: it leaves 1 "
              "orphan stream on the 16 bucket and 2 on the 32)";
        return false;
    }
    if (!kPhysRankSupported(sel.d)) {
        why = "no generic phys instantiation for this per-UE rank";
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
[[noreturn]] void phys_unsupported(const char* fn, int K, int nUe, const char* why) {
    char msg[320];
    std::snprintf(msg, sizeof(msg),
                          "%s: unsupported phys config K=%d nUe=%d (%s). Supported: D=K/nUe in "
                          "{1, 2, 4} and nUe * D == bucket, where bucket = 16 for K<=16 else 32.",
                  fn, K, nUe, why);
    throw std::invalid_argument(msg);
}

/**
 * Resolve/load one scalar Physics variant without allocating or consuming buffers.
 * @tparam Cfg Uniform rank-four or supported mixed layout.
 * @tparam Samples Independent samples per CTA, one or two.
 * @tparam Mixed Select dynamic rank offsets instead of uniform rank-four blocks.
 * @return Whether the function was resolved and loaded in the current context.
 */
template <class Cfg, int Samples, bool Mixed>
[[nodiscard]] bool preload_scalar_phys() {
    constexpr auto kernel = wmmse_phys_wood_kernel_w2<
        Cfg, Samples, false, true, true, false, false, false, false, Mixed, false, !Mixed,
        !Mixed && Samples == 1 && Cfg::kK == 32>;
    const auto function = ml_bfw_1::kernel_function<kernel>();
    return function != nullptr
        && cuFuncLoad(reinterpret_cast<CUfunction>(function)) == CUDA_SUCCESS;
}

/** Resolve/load the exact rank-two wide-reconstruction arithmetic variant. */
template <class Cfg, bool FuseBackSolve>
[[nodiscard]] bool preload_wide_single_cell_phys() {
    constexpr auto kernel = wmmse_phys_wood_kernel_w2<
        Cfg, 1, false, true, true, true, true, false, FuseBackSolve, false, true>;
    const auto function = ml_bfw_1::kernel_function<kernel>();
    return function != nullptr
        && cuFuncLoad(reinterpret_cast<CUfunction>(function)) == CUDA_SUCCESS;
}

/** Load the same paired mixed Physics/BFP9 specialization used by final output. */
template <class Cfg>
[[nodiscard]] bool preload_mixed_phys_pack()
{
    constexpr auto kernel = wmmse_phys_wood_kernel_w2_pack_mixed<
        Cfg, 2, false, true, true, false, false, false, false, true>;
    const auto function = ml_bfw_1::kernel_function<kernel>();
    return function != nullptr
        && cuFuncLoad(reinterpret_cast<CUfunction>(function)) == CUDA_SUCCESS;
}

}  // namespace

namespace pg {

bool preload_phys_scalar(int maxBucket) noexcept {
    try {
        using namespace ml_bfw_1::samples::wmmse_phys;
        if (maxBucket != 16 && maxBucket != 32)
        {
            return false;
        }
        bool ready = preload_scalar_phys<PhysCfg16D4, 2, false>();
        ready = preload_scalar_phys<PhysMixed16N4, 2, true>() && ready;
        ready = preload_scalar_phys<PhysMixed16N8, 2, true>() && ready;
        ready = preload_scalar_phys<PhysMixed16N16, 2, true>() && ready;
        ready = preload_mixed_phys_pack<PhysMixed16N4>() && ready;
        ready = preload_mixed_phys_pack<PhysMixed16N8>() && ready;
        if(maxBucket == 32) {
            ready = preload_scalar_phys<PhysCfg32D4, 2, false>() && ready;
            ready = preload_scalar_phys<PhysMixed32N8, 2, true>() && ready;
            ready = preload_scalar_phys<PhysMixed32N16, 2, true>() && ready;
            ready = preload_mixed_phys_pack<PhysMixed32N8>() && ready;
            ready = preload_mixed_phys_pack<PhysMixed32N16>() && ready;
        }
        return ready;
    } catch (...) {
        return false;
    }
}

bool preload_phys_single_cell(int maxBucket) noexcept {
    try {
        using namespace ml_bfw_1::samples::wmmse_phys;
        if (maxBucket != 16 && maxBucket != 32)
        {
            return false;
        }
        const bool rankTwo16 = preload_wide_single_cell_phys<PhysConfig16, true>();
        if (maxBucket == 16)
        {
            return rankTwo16;
        }
        const bool rankTwo32 = preload_wide_single_cell_phys<PhysConfig, false>();
        const bool uniform = preload_scalar_phys<PhysCfg32D4, 1, false>();
        const bool mixed8 = preload_scalar_phys<PhysMixed32N8, 1, true>();
        const bool mixed16 = preload_scalar_phys<PhysMixed32N16, 1, true>();
        return rankTwo16 && rankTwo32 && uniform && mixed8 && mixed16;
    } catch (...) {
        return false;
    }
}

void phys(int K, const float2* H, const float2* Sinv, const float2* T, const float* mu,
          float2* V, int batch, cudaStream_t st, const float2* Q, int nUe) {
    using L16 = ml_bfw_1::samples::wmmse_phys::PhysConfig16;
    using L32 = ml_bfw_1::samples::wmmse_phys::PhysConfig;
    // nUe == 0 keeps the legacy call shape, where rank 2 was implied.
    const int nUeEff = (nUe > 0) ? nUe : K / 2;
    PhysSel sel{};
    const char* why = "";
    if (!phys_resolve(K, nUeEff, sel, why)) phys_unsupported("pg::phys", K, nUeEff, why);
    // Ranks other than 2 leave here, before the tuned ladder below, so that ladder
    // stays exactly as it was for the two shipping configs.
    if (sel.d != 2) {
        if (!phys_generic(sel.bucket, sel.d, H, Sinv, T, mu, V, batch, st, Q))
            phys_unsupported("pg::phys", K, nUeEff, "no generic launch for this (bucket, D)");
        return;
    }
    // prod defaults: no-stage (STAGE=false); spb auto (K32->1 fills grid, K16->2).
    // Q != nullptr -> consume the precomputed channel Gram (USE_QEXT); nullptr ->
    // original self-rebuilding kernel (probe / bit-exact parity path).
    if (sel.bucket == 16) {
        if (Q) launch_w2<L16, 2, false, true>(H, Sinv, T, mu, V, batch, st, Q);
        else   launch_w2<L16, 2, false, false>(H, Sinv, T, mu, V, batch, st);
    } else {
        if (Q) launch_w2<L32, 1, false, true>(H, Sinv, T, mu, V, batch, st, Q);
        else   launch_w2<L32, 1, false, false>(H, Sinv, T, mu, V, batch, st);
    }
}

// Fused-decode Woodbury: the standalone op_decode (k_decode) node is folded into the
// kernel prologue, so the block-diagonal Sinv/T and the scalar mu_e are built in-kernel
// from the raw body output (raw / S0pad / T0pad / mu_rel / Hen) and never materialised
// in global memory. Always consumes the precomputed channel Gram (USE_QEXT); the m3
// pipeline runs pg::gram first. Sinv/T/mu args are nullptr (the FUSE path never reads
// them).
// Vre/Vim: per-inference GLOBAL scratch (each batch*N*K floats) for the tensor-core
// V_un reconstruction's de-interleaved fp32 tile stores; nullptr keeps the scalar path.
// Vh (optional): when non-null, the FINAL normalized V is written as __half2 to Vh
// instead of fp32 to V. The m3 pipeline passes Vh for INTERMEDIATE stages (whose V_1 is
// consumed only by the next WMMSE-aux call, which stages V into fp16 planes -- so this
// is bit-identical while halving V_1's DRAM footprint on the DRAM-bound aux read and
// dropping V_1's now-unused fp32 write) and nullptr for the FINAL stage (whose fp32 V
// is read back by the host / KPI harness). Orthogonal to Vre/Vim (the WMMA fp32 tile
// scratch is still used to reconstruct V_un; only its terminal store dtype changes).
void phys_fused(const ml_bfw::device_policy::Policy& devicePolicy, int K, const float2* H, const float2* Q, const __half* raw, const float2* S0pad,
                const float2* T0pad, const __half* mu_rel, const float* Hen, int dMax, float2* V,
                __half2* Vh, int batch, cudaStream_t st, float* Vre, float* Vim, bool tf32,
                bool co_scheduled, const __half2* H16, int nUe, int arithmeticBatch,
                const ReconstructionPolicy reconstructionPolicy) {
    const int referenceBatch = arithmeticBatch > 0 ? arithmeticBatch : batch;
    using L16 = ml_bfw_1::samples::wmmse_phys::PhysConfig16;
    using L32 = ml_bfw_1::samples::wmmse_phys::PhysConfig;
    // nUe == 0 keeps the legacy call shape, where rank 2 was implied.
    const int nUeEff = (nUe > 0) ? nUe : K / 2;
    PhysSel sel{};
    const char* why = "";
    if (!phys_resolve(K, nUeEff, sel, why)) phys_unsupported("pg::phys_fused", K, nUeEff, why);
    // As in pg::phys: rank != 2 takes the single generic shape and returns before the
    // batch-keyed, TF32/H16/FUSE_BS ladder, which remains D=2-only. The generic shape
    // ignores tf32 / co_scheduled / H16 -- they select tuning variants that do not
    // exist here, and silently honouring one of them would be a latency claim this
    // path cannot make.
    if (sel.d != 2) {
        if (!phys_fused_generic(sel.bucket, sel.d, H, Q, raw, S0pad, T0pad, mu_rel, Hen, dMax,
                                V, Vh, batch, st, Vre, Vim, reconstructionPolicy))
        {
            phys_unsupported("pg::phys_fused", K, nUeEff,
                             "no generic launch for this (bucket, D)");
        }
        return;
    }
    const int smCount = devicePolicy.device.smCount;
    static const int hpre_mode = [] {
        const char* e = std::getenv("ML_M3_HPRESTAGE");
        return (e && *e) ? std::atoi(e) : -1;   // unset/empty -> -1 (default ON where gated)
    }();
    const bool use_hpre = (hpre_mode != 0);
    const bool use_hpre_k32 = use_hpre && !co_scheduled;
    // Residency gate for the K16 back-substitution fusion (FUSE_BS). The fused two-block
    // back-solve folds block-hi into block-lo through registers, shortening the single-CTA
    // (warp-1-idle) back-solve critical path -- a win only when THIS split subset is
    // grid-starved. A subset with >= kFastFloor samples is a "large" subset: under the
    // pipeline's large-batch split it co-schedules with its siblings (e.g. the 3-way split
    // at B816: subsets 256/280/280 -> ~5 co-resident CTA/SM = a full residency wave), so its
    // cold-load latency is already hidden and the register-cheaper GRP_B=8 recon-prefetch
    // base is kept unchanged. Derived from this subset's OWN sample count -- phys_fused's
    // `batch` is the per-subset cnt under run_sub's split, never the whole benchmark batch --
    // so the mid-batch subsets (B408: 244/164) fuse while the large-batch subsets do not.
    // Pure perf tuning: both paths compute the identical V (unfused is even more accurate),
    // so it stays correct for every shape the kernel accepts.
    constexpr int kFastFloor = 256;                 // mirrors pipeline_m3.cu's large-batch split floor
    const bool fuse_bs = (referenceBatch < kFastFloor);
    // Preserve the original SPB1/HPRESTAGE/FUSE_BS choices. Only reconstruction
    // gains two warps, on the qualified native one-cell hardware/window.
    if(reconstructionPolicy == ReconstructionPolicy::QualifiedSingleCell &&
       batch == 136 && referenceBatch == 136 &&
       tf32 && Vre != nullptr && Vim != nullptr && use_hpre && !co_scheduled) {
        if (sel.bucket == 16)
        {
            launch_w2<L16, 1, false, true, true, true, true, false, true, false, true>(
                H, nullptr, nullptr, nullptr, V, batch, st, Q, raw, S0pad, T0pad,
                mu_rel, Hen, dMax, Vre, Vim, Vh);
        }
        else
        {
            launch_w2<L32, 1, false, true, true, true, true, false, false, false, true>(
                H, nullptr, nullptr, nullptr, V, batch, st, Q, raw, S0pad, T0pad,
                mu_rel, Hen, dMax, Vre, Vim, Vh);
        }
        return;
    }
    if (sel.bucket == 16) {
        const bool spb2 = smCount > 0 && (referenceBatch + 1) / 2 >= smCount;
        if (spb2) {
            if (tf32)
                if (H16) {
                    if (fuse_bs)
                        launch_w2<L16, 2, false, true, true, true, false, /*H16RECON=*/true, /*FUSE_BS=*/true>(
                                                               H, nullptr, nullptr, nullptr, V, batch, st,
                                                               Q, raw, S0pad, T0pad, mu_rel, Hen, dMax,
                                                               Vre, Vim, Vh, H16);
                    else
                        launch_w2<L16, 2, false, true, true, true, false, /*H16RECON=*/true, /*FUSE_BS=*/false>(
                                                               H, nullptr, nullptr, nullptr, V, batch, st,
                                                               Q, raw, S0pad, T0pad, mu_rel, Hen, dMax,
                                                               Vre, Vim, Vh, H16);
                } else {
                    if (fuse_bs)
                        launch_w2<L16, 2, false, true, true, true, false, /*H16RECON=*/false, /*FUSE_BS=*/true>(
                                                               H, nullptr, nullptr, nullptr, V, batch, st,
                                                               Q, raw, S0pad, T0pad, mu_rel, Hen, dMax,
                                                               Vre, Vim, Vh);
                    else
                        launch_w2<L16, 2, false, true, true, true, false, /*H16RECON=*/false, /*FUSE_BS=*/false>(
                                                               H, nullptr, nullptr, nullptr, V, batch, st,
                                                               Q, raw, S0pad, T0pad, mu_rel, Hen, dMax,
                                                               Vre, Vim, Vh);
                }
            else
                launch_w2<L16, 2, false, true, true, false>(H, nullptr, nullptr, nullptr, V, batch, st,
                                                            Q, raw, S0pad, T0pad, mu_rel, Hen, dMax,
                                                            Vre, Vim, Vh);
        } else {
            if (tf32) {
                if (use_hpre) {
                    if (fuse_bs)
                        launch_w2<L16, 1, false, true, true, true, /*HPRESTAGE=*/true, /*H16RECON=*/false, /*FUSE_BS=*/true>(H, nullptr, nullptr, nullptr, V, batch, st,
                                                                   Q, raw, S0pad, T0pad, mu_rel, Hen, dMax,
                                                                   Vre, Vim, Vh);
                    else
                        launch_w2<L16, 1, false, true, true, true, /*HPRESTAGE=*/true, /*H16RECON=*/false, /*FUSE_BS=*/false>(H, nullptr, nullptr, nullptr, V, batch, st,
                                                                   Q, raw, S0pad, T0pad, mu_rel, Hen, dMax,
                                                                   Vre, Vim, Vh);
                } else {
                    if (fuse_bs)
                        launch_w2<L16, 1, false, true, true, true, /*HPRESTAGE=*/false, /*H16RECON=*/false, /*FUSE_BS=*/true>(H, nullptr, nullptr, nullptr, V, batch, st,
                                                                   Q, raw, S0pad, T0pad, mu_rel, Hen, dMax,
                                                                   Vre, Vim, Vh);
                    else
                        launch_w2<L16, 1, false, true, true, true, /*HPRESTAGE=*/false, /*H16RECON=*/false, /*FUSE_BS=*/false>(H, nullptr, nullptr, nullptr, V, batch, st,
                                                                   Q, raw, S0pad, T0pad, mu_rel, Hen, dMax,
                                                                   Vre, Vim, Vh);
                }
            } else
                launch_w2<L16, 1, false, true, true, false>(H, nullptr, nullptr, nullptr, V, batch, st,
                                                            Q, raw, S0pad, T0pad, mu_rel, Hen, dMax,
                                                            Vre, Vim, Vh);
        }
    } else if (referenceBatch >= 256) {
        // Residency-gated K32 back-solve width. co_scheduled is false only for a single
        // non-split subset (the grid-starved mid-batch B408, and any non-split K32 batch in
        // [256, split_floor)); its ~0.5-0.8 residency wave means occupancy is grid-limited, so
        // the wider GRP_B=16 back-solve (FUSE_BS=true, 140 regs) pays. The near-full co-scheduled
        // split subsets (B816: 324/492 -> a full wave together) keep GRP_B=8 at 100 regs. Both
        // paths compute the identical V (ULP-level reassociation only) for every shape.
        const bool k32wide = !co_scheduled;
        if (tf32) {
            if (H16) {
                if (k32wide)
                    launch_w2<L32, 2, false, true, true, true, false, /*H16RECON=*/true, /*FUSE_BS=*/true>(
                                                           H, nullptr, nullptr, nullptr, V, batch, st,
                                                           Q, raw, S0pad, T0pad, mu_rel, Hen, dMax,
                                                           Vre, Vim, Vh, H16);
                else
                    launch_w2<L32, 2, false, true, true, true, false, /*H16RECON=*/true, /*FUSE_BS=*/false>(
                                                           H, nullptr, nullptr, nullptr, V, batch, st,
                                                           Q, raw, S0pad, T0pad, mu_rel, Hen, dMax,
                                                           Vre, Vim, Vh, H16);
            } else {
                if (k32wide)
                    launch_w2<L32, 2, false, true, true, true, false, /*H16RECON=*/false, /*FUSE_BS=*/true>(
                                                           H, nullptr, nullptr, nullptr, V, batch, st,
                                                           Q, raw, S0pad, T0pad, mu_rel, Hen, dMax,
                                                           Vre, Vim, Vh);
                else
                    launch_w2<L32, 2, false, true, true, true, false, /*H16RECON=*/false, /*FUSE_BS=*/false>(
                                                           H, nullptr, nullptr, nullptr, V, batch, st,
                                                           Q, raw, S0pad, T0pad, mu_rel, Hen, dMax,
                                                           Vre, Vim, Vh);
            }
        } else
            launch_w2<L32, 2, false, true, true, false>(H, nullptr, nullptr, nullptr, V, batch, st,
                                                        Q, raw, S0pad, T0pad, mu_rel, Hen, dMax,
                                                        Vre, Vim, Vh);
    } else {
        if (tf32) {
            if (use_hpre_k32)
                launch_w2<L32, 1, false, true, true, true, /*HPRESTAGE=*/true>(H, nullptr, nullptr, nullptr, V, batch, st,
                                                           Q, raw, S0pad, T0pad, mu_rel, Hen, dMax,
                                                           Vre, Vim, Vh);
            else
                launch_w2<L32, 1, false, true, true, true, /*HPRESTAGE=*/false>(H, nullptr, nullptr, nullptr, V, batch, st,
                                                           Q, raw, S0pad, T0pad, mu_rel, Hen, dMax,
                                                           Vre, Vim, Vh);
        } else
            launch_w2<L32, 1, false, true, true, false>(H, nullptr, nullptr, nullptr, V, batch, st,
                                                        Q, raw, S0pad, T0pad, mu_rel, Hen, dMax,
                                                        Vre, Vim, Vh);
    }
}

void phys_fused_mixed(int K, const float2* H, const float2* Q, const __half* raw,
                      const float2* S0pad, const float2* T0pad, const __half* mu_rel,
                      const float* Hen, int dMax, float2* V, __half2* Vh, int batch,
                      cudaStream_t st, const int* offsets, int offsetStride, int nUe,
                      const ReconstructionPolicy reconstructionPolicy) {
    using namespace ml_bfw_1::samples::wmmse_phys;
    // A complete native K32 one-cell window uses one sample per block.
    // Other windows retain the paired launch, including SDK subsets of 136.
    // Each sample retains its own dynamic offsets and FP32 solve.
#define MLBF_PHYS_MIXED(CFG, SAMPLES)                                                   \
    do {                                                                                 \
        launch_w2<CFG, SAMPLES, false, true, true, false, false, false, false, true>(    \
            H, nullptr, nullptr, nullptr, V, batch, st, Q, raw, S0pad, T0pad, mu_rel,   \
            Hen, dMax, nullptr, nullptr, Vh, nullptr, offsets, offsetStride);            \
        return;                                                                          \
    } while (0)
    if (reconstructionPolicy == ReconstructionPolicy::QualifiedSingleCell && batch == 136 && K == 32) {
        if (nUe == 8)
        {
            MLBF_PHYS_MIXED(PhysMixed32N8, 1);
        }
        if (nUe == 16)
        {
            MLBF_PHYS_MIXED(PhysMixed32N16, 1);
        }
    }
    if (K == 16) {
        if (nUe == 4)
        {
            MLBF_PHYS_MIXED(PhysMixed16N4, 2);
        }
        if (nUe == 8)
        {
            MLBF_PHYS_MIXED(PhysMixed16N8, 2);
        }
        if (nUe == 16)
        {
            MLBF_PHYS_MIXED(PhysMixed16N16, 2);
        }
    } else if (K == 32) {
        if (nUe == 8)
        {
            MLBF_PHYS_MIXED(PhysMixed32N8, 2);
        }
        if (nUe == 16)
        {
            MLBF_PHYS_MIXED(PhysMixed32N16, 2);
        }
    }
#undef MLBF_PHYS_MIXED
    phys_unsupported("pg::phys_fused_mixed", K, nUe,
                     "no scalar-FP32 SPB=2 DMAX4 mixed canvas instantiation");
}

void phys_fused_mixed_pack(int K, const float2* H, const float2* Q, const __half* raw,
                      const float2* S0pad, const float2* T0pad, const __half* mu_rel,
                      const float* Hen, int dMax, float2* V, __half2* Vh, int batch,
                      cudaStream_t st, const int* offsets, int offsetStride, int nUe,
                      const ml_bfw::AdaptEntry* entries) {
    using namespace ml_bfw_1::samples::wmmse_phys;
    // Pair samples to shorten the mixed Physics critical path at one-cell
    // batches. Each pair member retains its own dynamic offsets and FP32 solve;
    // the kernel's active guard also covers odd batches and split tails.
#define MLBF_PHYS_MIXED(CFG)                                                            \
    do {                                                                                 \
        (void)ml_bfw_1::launch_kernel<                                        \
            wmmse_phys_wood_kernel_w2_pack_mixed<CFG, 2, false, true, true, \
                false, false, false, false, true>>(                        \
            dim3((batch + 1) / 2), dim3(128), 0, st,                       \
            H, nullptr, nullptr, nullptr, V, batch, Q, raw, S0pad, T0pad,  \
            mu_rel, Hen, dMax, nullptr, nullptr, Vh, nullptr, offsets,     \
            offsetStride, entries);                            \
        return;                                                                          \
    } while (0)
    if (K == 16) {
        if (nUe == 4)  MLBF_PHYS_MIXED(PhysMixed16N4);
        if (nUe == 8)  MLBF_PHYS_MIXED(PhysMixed16N8);
    } else if (K == 32) {
        if (nUe == 8)  MLBF_PHYS_MIXED(PhysMixed32N8);
        if (nUe == 16) MLBF_PHYS_MIXED(PhysMixed32N16);
    }
#undef MLBF_PHYS_MIXED
    phys_unsupported("pg::phys_fused_mixed_pack", K, nUe,
                     "no scalar-FP32 SPB=2 DMAX4 mixed canvas instantiation");
}

}  // namespace pg

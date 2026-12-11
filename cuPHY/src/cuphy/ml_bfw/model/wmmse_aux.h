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

#ifndef CUPHY_ML_BFW_MODEL_WMMSE_AUX_H_INCLUDED_
#define CUPHY_ML_BFW_MODEL_WMMSE_AUX_H_INCLUDED_

// Per-stage WMMSE auxiliary update (S_out, T_out), ONE WARP per sample.
//
// Math (per sample; uniform block size d = streams/UE, K = n_ue * d):
//   HV   = H_c^T @ V_c                            (K x K)            HV[a,k]=sum_n H_c[n,a] V_c[n,k]
//   for each UE u (offset o = u*d):
//     S_blk[i,j] = HV[o+i, o+j]                   (d x d)            diagonal block
//     R_blk[i,j] = sum_c HV[o+i,c] conj(HV[o+j,c]) + noise*delta_ij  (d x d Herm PD)
//     U          = R^{-1} S_blk                   (d x d)            complex Cholesky solve
//     E          = I - S_blk^H @ U + eps*I        (d x d Herm PD, E <= I)
//     W          = E^{-1}                         (d x d)            complex Cholesky solve vs I
//     UW         = U @ W
//     S_out[u]   = UW @ U^H                       (d x d)
//     T_out[u]   = UW                             (d x d)
//
// Work split (the task's "tensor core vs cuda core"):
//   * HV is the only large matmul (K*K*N complex MACs, ~90% of the layer FLOPs).
//     It is computed warp-cooperatively here on the CUDA cores in fp32 (float2);
//     it is the natural TENSOR-CORE candidate -- swap step 1 for an FP16 MMA
//     (complex = 3 real m16n16k16 tiles, K and N are multiples of 16) when the
//     batch is large enough to fill the tensor cores and the fp16 accuracy
//     (verified <= 1% L2) is acceptable. See docs/ml_bfw_layer_builder_handbook.md.
//   * The per-UE d x d (d <= 4) Cholesky solves / inverse are tiny and inherently
//     sequential -> CUDA CORES. One lane owns one UE end-to-end, fully
//     register-resident (d compile-time), so no cross-lane dependency and no
//     __syncwarp() in the per-UE phase. n_ue <= K <= 32 fits the warp lanes.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>  // nvcuda::wmma tensor-core HV path

#include "common.hpp"  // TIN_UNROLL
#include "rzf_chol.h"  // c_add/c_sub/c_mul/c_mul_conja/c_mul_conjb

namespace ml_bfw_1 {
namespace layers {

// ── single-lane, register-resident complex Hermitian Cholesky (d compile-time)
// In-place A = L L^H (lower L, real positive diagonal); invd[i] = 1/L[i][i].
template <int D>
__device__ __forceinline__ void aux_herm_chol(float2* A, float* invd, float diagEps) {
    TIN_UNROLL
    for (int j = 0; j < D; ++j) {
        float d = A[j * D + j].x;
        TIN_UNROLL
        for (int p = 0; p < j; ++p) {
            float2 v = A[j * D + p];
            d -= v.x * v.x + v.y * v.y;
        }
        const float ljj = sqrtf(fmaxf(d, diagEps));
        A[j * D + j] = make_float2(ljj, 0.0f);
        invd[j] = 1.0f / ljj;
        TIN_UNROLL
        for (int i = j + 1; i < D; ++i) {
            float2 s = A[i * D + j];
            TIN_UNROLL
            for (int p = 0; p < j; ++p) s = c_sub(s, c_mul_conjb(A[i * D + p], A[j * D + p]));
            A[i * D + j] = make_float2(s.x * invd[j], s.y * invd[j]);
        }
    }
}

// Solve A X = B for D rhs columns, given the factor L (lower) + invd from
// aux_herm_chol. B, X are row-major D x D; X may alias B (in-place).
template <int D>
__device__ __forceinline__ void aux_chol_solve(const float2* L, const float* invd,
                                               const float2* B, float2* X) {
    TIN_UNROLL
    for (int k = 0; k < D; ++k) {
        TIN_UNROLL
        for (int i = 0; i < D; ++i) {  // forward: L z = b
            float2 s = B[i * D + k];
            TIN_UNROLL
            for (int p = 0; p < i; ++p) s = c_sub(s, c_mul(L[i * D + p], X[p * D + k]));
            const float ri = invd[i];
            X[i * D + k] = make_float2(s.x * ri, s.y * ri);
        }
        TIN_UNROLL
        for (int i = D - 1; i >= 0; --i) {  // back: L^H y = z
            float2 s = X[i * D + k];
            TIN_UNROLL
            for (int p = i + 1; p < D; ++p) s = c_sub(s, c_mul_conja(L[p * D + i], X[p * D + k]));
            const float ri = invd[i];
            X[i * D + k] = make_float2(s.x * ri, s.y * ri);
        }
    }
}

// Solve X A = B from the lower factor A = L L^H.  The right-hand
// side is consumed one row at a time: Y L^H = B (forward), then X L = Y
// (backward).  This avoids explicitly forming A^{-1} and multiplying B by
// that inverse.  B and X are row-major D x D; X may alias B.
template <int D>
__device__ __forceinline__ void aux_chol_solve_right(const float2* L, const float* invd,
                                                   const float2* B, float2* X) {
    TIN_UNROLL
    for (int row = 0; row < D; ++row) {
        TIN_UNROLL
        for (int j = 0; j < D; ++j) {
            float2 s = B[row * D + j];
            TIN_UNROLL
            for (int p = 0; p < j; ++p)
            {
                s = c_sub(s, c_mul_conjb(X[row * D + p], L[j * D + p]));
            }
            X[row * D + j] = make_float2(s.x * invd[j], s.y * invd[j]);
        }
        TIN_UNROLL
        for (int j = D - 1; j >= 0; --j) {
            float2 s = X[row * D + j];
            TIN_UNROLL
            for (int p = j + 1; p < D; ++p)
            {
                s = c_sub(s, c_mul(X[row * D + p], L[p * D + j]));
            }
            X[row * D + j] = make_float2(s.x * invd[j], s.y * invd[j]);
        }
    }
}

// Widen a staged complex element to float2 for the fp32 MAC. The staging buffers
// (Hs/Vs) may hold either full-precision float2 or half-precision __half2: half2
// halves their shared-memory footprint, which is what caps this kernel's
// occupancy (2 -> more CTA/SM), while the HV accumulation below stays fp32.
__device__ __forceinline__ float2 aux_widen(float2 x) { return x; }
__device__ __forceinline__ float2 aux_widen(__half2 x) { return __half22float2(x); }

// Optionally round a float2 operand through fp16 (round-to-nearest-even). The
// __half2-staged path already feeds fp16-rounded values; ROUND16 lets a float2
// path reproduce that exact value so the two stay bit-exact (Gate-1 criterion 2:
// warp-per-sample == multi-warp to the bit). ROUND16=false is a no-op.
template <bool ROUND16>
__device__ __forceinline__ float2 aux_maybe_round16(float2 f) {
    if constexpr (ROUND16) return __half22float2(__float22half2_rn(f));
    return f;
}

// HV[a,k] = sum_n H_c[n,a] V_c[n,k] -- the big GEMM (~90% of the layer FLOPs),
// spread over `nthreads` cooperating threads (`tid` in [0,nthreads)). The staged
// operand type THV is deduced (float2 = exact, __half2 = fp16-staged); each
// element is widened to float2 (and, when ROUND16, rounded through fp16) on load,
// so the MAC and HVsh output stay fp32.
//
// A thread owns one (a, k-group of KG) tile rather than one (a,k) element. One
// element per thread serialises the n-loop into a single FMA dependency chain,
// which a 40 KB-of-smem block has too few resident warps to hide; KG independent
// chains give the ILP instead, and the H load is amortised over KG V loads.
template <class Cfg, class THV, bool ROUND16 = false>
__device__ __forceinline__ void wmmse_aux_hv(const THV* __restrict__ H,
                                             const THV* __restrict__ Vc,
                                             float2* __restrict__ HVsh, int tid, int nthreads) {
    constexpr int N = Cfg::kNAnt;
    constexpr int K = Cfg::kK;
    constexpr int KG = (K % 4 == 0) ? 4 : ((K % 2 == 0) ? 2 : 1);
    constexpr int KGROUPS = K / KG;
    for (int idx = tid; idx < K * KGROUPS; idx += nthreads) {
        const int a = idx / KGROUPS;
        const int k0 = (idx % KGROUPS) * KG;
        float2 acc[KG];
        TIN_UNROLL
        for (int g = 0; g < KG; ++g) acc[g] = make_float2(0.0f, 0.0f);
        for (int n = 0; n < N; ++n) {
            const float2 h = aux_maybe_round16<ROUND16>(aux_widen(H[n * K + a]));
            const THV* vrow = Vc + n * K + k0;
            TIN_UNROLL
            for (int g = 0; g < KG; ++g)
                acc[g] = c_add(acc[g], c_mul(h, aux_maybe_round16<ROUND16>(aux_widen(vrow[g]))));
        }
        TIN_UNROLL
        for (int g = 0; g < KG; ++g) HVsh[a * K + k0 + g] = acc[g];
    }
}

// ── Tensor-core HV: the same HV[a,k] = sum_n H[n,a] V[n,k] contraction as the
// scalar wmmse_aux_hv above, but retired through the fp16 WMMA (m16n16k16) units
// with fp32 accumulation instead of a per-element scalar-FMA dependency chain
// (the measured latency bound of wmmse_aux_kernel_mw). Complex = 4 real MMAs:
//   Re(HV) = Hre^T Vre - Him^T Vim ,  Im(HV) = Hre^T Vim + Him^T Vre .
//
// Inputs are de-interleaved fp16 planes in shared, each laid out [n*K + col]
// (n in [0,N), col in [0,K)); K and N are multiples of 16 (16x2 -> K16, 16x2 the
// L32 shape -> K32; N = 64 always). The (K/16)^2 output 16x16 tiles are split
// across the WARPS warps of the block. WARPS==1 does all tiles serially on one
// warp, which is BIT-IDENTICAL to the multi-warp split (each tile's fp32
// accumulation order over n is fixed and the mma_sync op is deterministic) --
// this is what lets the multi-warp (warps=8) and warp-per-sample (warps=1)
// kernels agree to the bit, the invariant Gate-1 criterion 2 checks.
//
// `scratch` is >= 2*K*K floats of shared and MAY alias the fp16 staging planes:
// the internal barrier after the last mma_sync means every plane read has
// retired before the store overwrites them. HVsh (K*K float2) receives the
// interleaved result; the caller must __syncthreads() before reading it.
// Padded leading dimension of the four fp16 WMMA staging planes. K is a power of
// two (16 or 32); a row stride of K halfs (K32: 64 B) makes the 16 rows of every
// ldmatrix fragment load alias the same shared banks -> ncu measures a ~9.9-way
// conflict, 65-76% uncoalesced-shared wavefronts, and a short-scoreboard stall
// that dominates the kernel. +8 halfs (16 B; keeps ldm a multiple of 8 so
// load_matrix_sync stays valid) skews consecutive rows across distinct banks ->
// conflict-free ldmatrix. The extra planes cost NO occupancy: the callers fold
// the separate HVsh (K*K float2) into the pool's post-barrier tail, freeing more
// shared than the padding spends (K32: 24.6 -> 20 KB), so the 4 CTA/SM cap holds.
template <int K> __host__ __device__ constexpr int aux_plane_ld() { return K + 8; }

template <int K> __host__ __device__ constexpr int aux_hv_ld() { return K + 1; }

template <class Cfg, int WARPS>
__device__ __forceinline__ void wmmse_aux_hv_wmma(const __half* __restrict__ Hre,
                                                  const __half* __restrict__ Him,
                                                  const __half* __restrict__ Vre,
                                                  const __half* __restrict__ Vim,
                                                  float2* __restrict__ HVsh,
                                                  float* __restrict__ scratch, int tid) {
    using namespace nvcuda::wmma;
    constexpr int N = Cfg::kNAnt;
    constexpr int K = Cfg::kK;
    constexpr int LDS = aux_plane_ld<K>();  // padded plane stride (conflict-free ldmatrix)
    constexpr int MT = K / 16;             // 16x16 tiles per output dim (1 or 2)
    constexpr int NTILES = MT * MT;        // 1 or 4
    constexpr int NK = N / 16;             // contraction steps (4 at N=64)
    constexpr int NT = WARPS * 32;
    constexpr int TPW = (NTILES + WARPS - 1) / WARPS;  // output tiles per warp
    const int warp = tid >> 5;
    float* __restrict__ HVre = scratch;
    float* __restrict__ HVim = scratch + K * K;

    fragment<accumulator, 16, 16, 16, float> Re[TPW], Im[TPW];
    TIN_UNROLL
    for (int j = 0; j < TPW; ++j) {
        const int t = warp + j * WARPS;
        if (t >= NTILES) break;
        const int atile = t / MT, ktile = t % MT;
        fragment<accumulator, 16, 16, 16, float> accRR, accII, accRI, accIR;
        fill_fragment(accRR, 0.0f);
        fill_fragment(accII, 0.0f);
        fill_fragment(accRI, 0.0f);
        fill_fragment(accIR, 0.0f);
        fragment<matrix_a, 16, 16, 16, __half, col_major> hRe, hIm;  // H[n,a] -> A^T
        fragment<matrix_b, 16, 16, 16, __half, row_major> vRe, vIm;  // V[n,k]
        TIN_UNROLL
        for (int nt = 0; nt < NK; ++nt) {
            const int ho = nt * 16 * LDS + atile * 16;  // padded plane stride LDS
            const int vo = nt * 16 * LDS + ktile * 16;
            load_matrix_sync(hRe, Hre + ho, LDS);
            load_matrix_sync(hIm, Him + ho, LDS);
            load_matrix_sync(vRe, Vre + vo, LDS);
            load_matrix_sync(vIm, Vim + vo, LDS);
            mma_sync(accRR, hRe, vRe, accRR);
            mma_sync(accII, hIm, vIm, accII);
            mma_sync(accRI, hRe, vIm, accRI);
            mma_sync(accIR, hIm, vRe, accIR);
        }
        TIN_UNROLL
        for (int i = 0; i < accRR.num_elements; ++i) {
            Re[j].x[i] = accRR.x[i] - accII.x[i];
            Im[j].x[i] = accRI.x[i] + accIR.x[i];
        }
    }
    __syncthreads();  // every plane load has retired; safe to overwrite scratch
    TIN_UNROLL
    for (int j = 0; j < TPW; ++j) {
        const int t = warp + j * WARPS;
        if (t >= NTILES) break;
        const int atile = t / MT, ktile = t % MT;
        store_matrix_sync(HVre + atile * 16 * K + ktile * 16, Re[j], K, mem_row_major);
        store_matrix_sync(HVim + atile * 16 * K + ktile * 16, Im[j], K, mem_row_major);
    }
    __syncthreads();  // all tiles stored to HVre/HVim
    constexpr int HVLD = aux_hv_ld<K>();
    for (int e = tid; e < K * K; e += NT) {
        const int r = e / K, c = e - r * K;  // K is a power of two -> shift/mask
        HVsh[r * HVLD + c] = make_float2(HVre[e], HVim[e]);
    }
    // caller __syncthreads() before wmmse_aux_per_ue reads HVsh
}

// Per-UE d x d pipeline: lane u owns UE u end-to-end (CUDA cores). Reads the HV
// produced by wmmse_aux_hv; caller must have synchronised.
//
// PADDED selects the output layout of the final S/T store:
//   * PADDED=false (default): the compact per-UE D x D complex block, stride D ->
//     Sout[u*D*D + i*D + j]. This is what the standalone verifier writes.
//   * PADDED=true: the body's dMax x dMax zero-padded slot, stride `outStride`
//     (= dMax) -> Sout[u*dMax*dMax + i*dMax + j]. The off-block positions are
//     structurally zero and pre-cleared ONCE outside the graph (pgm3::zero_pad),
//     so writing only the D x D block reproduces k_pad_st's output bit-for-bit
//     and lets the unified pipeline drop the separate op_pad conversion kernel.
// FEATS additionally packs each UE's D x D (S,T) corner into the body's le0 variant
// feature buffer feats_var[u*KVAR] (KVAR=4*D*D: [S_re|S_im|T_re|T_im], each D x D
// row-major), from the same registers used for the Sout/Tout store -- so the pipeline
// drops the separate k_feats_var extraction node. feats_var is the per-BLOCK base
// (already offset by b*nUe*KVAR by the caller). Bit-identical to k_feats_var's
// static_cast<half> of the fp32 value it would have re-read from Sout/Tout.
template <class Cfg, bool PADDED = false, bool FEATS = false, int HVLD = 0>
__device__ __forceinline__ void wmmse_aux_per_ue(const float2* __restrict__ HVsh, float noise,
                                                 float2* __restrict__ Sout,
                                                 float2* __restrict__ Tout, int lane,
                                                 int outStride = 0,
                                                 __half* __restrict__ feats_var = nullptr,
                                                 int featStride = 0);

// One warp owns one sample. HVsh is per-warp shared scratch of K*K float2. THV is
// the staged operand type (float2 exact or __half2 fp16-staged); ROUND16 rounds a
// float2 operand through fp16 so this path matches the fp16-staged multi-warp path.
// PADDED / outStride forward to wmmse_aux_per_ue (see there).
template <class Cfg, class THV, bool ROUND16 = false, bool PADDED = false>
__device__ __forceinline__ void wmmse_aux_warp(
    const THV* __restrict__ H,   // (N*K) [n][a]  H_c
    const THV* __restrict__ Vc,  // (N*K) [n][k]  V_c
    float noise,                     // noise_var (scalar)
    float2* __restrict__ Sout,      // (NU*D*D) [u][i][j] output S
    float2* __restrict__ Tout,      // (NU*D*D) [u][i][j] output T
    float2* __restrict__ HVsh,      // (K*K) warp scratch
    int lane, int outStride = 0) {
    // 1) the big GEMM, then 2) the per-UE solves -- both on this one warp.
    wmmse_aux_hv<Cfg, THV, ROUND16>(H, Vc, HVsh, lane, 32);
    __syncwarp();
    wmmse_aux_per_ue<Cfg, PADDED>(HVsh, noise, Sout, Tout, lane, outStride);
}

template <class Cfg, bool PADDED, bool FEATS, int HVLD>
__device__ __forceinline__ void wmmse_aux_per_ue(const float2* __restrict__ HVsh, float noise,
                                                 float2* __restrict__ Sout,
                                                 float2* __restrict__ Tout, int lane,
                                                 int outStride, __half* __restrict__ feats_var,
                                                 int featStride) {
    constexpr int K = Cfg::kK;
    constexpr int NU = Cfg::kNUe;
    constexpr int D = Cfg::kDStreams;
    constexpr int hvld = (HVLD > 0) ? HVLD : K;  // HVsh stride (padded on the mw path)
    static_assert(NU <= 32, "warp-per-sample aux requires n_ue <= warpSize (32)");

    // per-UE d x d pipeline: lane u owns UE u end-to-end (CUDA cores).
    if (lane < NU) {
        const int o = lane * D;
        float2 S[D * D], R[D * D], U[D * D], E[D * D], W[D * D], UW[D * D];
        float invd[D];

        // S_blk and R_blk from shared HV
        TIN_UNROLL
        for (int i = 0; i < D; ++i) {
            TIN_UNROLL
            for (int j = 0; j < D; ++j) {
                S[i * D + j] = HVsh[(o + i) * hvld + (o + j)];
                float2 acc = make_float2(0.0f, 0.0f);
                for (int c = 0; c < K; ++c)
                    acc = c_add(acc, c_mul_conjb(HVsh[(o + i) * hvld + c], HVsh[(o + j) * hvld + c]));
                if (i == j) acc.x += noise;
                R[i * D + j] = acc;
            }
        }

        // U = R^{-1} S_blk
        aux_herm_chol<D>(R, invd, Cfg::kDiagEps);
        aux_chol_solve<D>(R, invd, S, U);

        // E = I - S_blk^H U + eps I   (E[i,j] = delta_ij - sum_p conj(S[p,i]) U[p,j])
        TIN_UNROLL
        for (int i = 0; i < D; ++i) {
            TIN_UNROLL
            for (int j = 0; j < D; ++j) {
                float2 acc = (i == j) ? make_float2(1.0f, 0.0f) : make_float2(0.0f, 0.0f);
                TIN_UNROLL
                for (int p = 0; p < D; ++p)
                    acc = c_sub(acc, c_mul_conja(S[p * D + i], U[p * D + j]));
                if (i == j) acc.x += Cfg::kEpsE;
                E[i * D + j] = acc;
            }
        }

        // W = E^{-1}  (Cholesky of E, then solve E W = I in place)
        float invdE[D];
        aux_herm_chol<D>(E, invdE, Cfg::kDiagEps);
        TIN_UNROLL
        for (int i = 0; i < D; ++i)
            TIN_UNROLL
            for (int j = 0; j < D; ++j)
                W[i * D + j] = (i == j) ? make_float2(1.0f, 0.0f) : make_float2(0.0f, 0.0f);
        aux_chol_solve<D>(E, invdE, W, W);

        // UW = U W ; T_out = UW ; S_out = UW U^H
        TIN_UNROLL
        for (int i = 0; i < D; ++i) {
            TIN_UNROLL
            for (int j = 0; j < D; ++j) {
                float2 acc = make_float2(0.0f, 0.0f);
                TIN_UNROLL
                for (int p = 0; p < D; ++p) acc = c_add(acc, c_mul(U[i * D + p], W[p * D + j]));
                UW[i * D + j] = acc;
            }
        }
        // Output stride: D for the compact flat block (PADDED=false, compile-time
        // fold), dMax for the zero-padded body slot (PADDED=true, runtime). Only the
        // D x D block is written either way; padded off-blocks are pre-zeroed once.
        const int oStride = PADDED ? outStride : D;
        const int ob = lane * (oStride * oStride);
        // le0 variant-feature pack (FEATS): the same D x D (S,T) values written to the
        // padded Sout/Tout also land in feats_var[u*KVAR], KVAR=4*D*D, laid out
        // [S_re|S_im|T_re|T_im] with each D x D block row-major (position i*D+j). This is
        // exactly what k_feats_var built by re-reading the padded corner and casting to
        // half, so the fused write is bit-identical and removes that per-stage node.
        constexpr int DD = D * D;
        // Per-UE row stride in the feats buffer. Default 4*DD is the DENSE feats_var
        // [ue_rows, kVar=16] layout (le0Cache split base). A non-zero featStride packs
        // the same 16-value [S_re|S_im|T_re|T_im] block into a wider packed feats row
        // (the full-width single-GEMM base: featStride = kDFeatP, the caller having
        // offset feats_var to this row-block's variant column start H_emb). The 16
        // internal writes below are unchanged either way (the variant run is contiguous).
        const int fstride = (featStride > 0) ? featStride : (4 * DD);
        __half* fv = FEATS ? (feats_var + lane * fstride) : nullptr;
        // ── Vectorized (float4) S/T corner store, general even-D form ─────────────
        // Writing the D columns of a row as separate float2 (64-bit) stores hits each
        // 32 B sector once PER COLUMN (partial-sector scatter; ncu ~half sectors excess).
        // For even D and a 16 B-aligned row base a column pair (j, j+1) fuses into ONE
        // float4 (128-bit) store: half the store transactions, full 16 B per sector.
        // Same 4 float32 to the same 4 addresses -> bit-exact (Gate-1 crit 2 / physics
        // parity hold). The row base ob + i*oStride is 16 B-aligned only when oStride is
        // even (then ob = lane*oStride*oStride and i*oStride are both even); an odd
        // oStride (odd dMax in the wider mixed-rank harness) misaligns every row after
        // the first for odd lanes, so gate on it and fall back to scalar -- this guard
        // is the required robustness fix over the unconditional D==2 float4 store. The
        // general even-D form also carries only a0,a1 (2 float2) live per column pair
        // versus the D==2 path's Sr[4] (4 float2), lowering peak register pressure.
        if constexpr (D % 2 == 0) {
            if ((oStride & 1) == 0) {
                TIN_UNROLL
                for (int i = 0; i < D; ++i) {
                    const int base = ob + i * oStride;
                    TIN_UNROLL
                    for (int j = 0; j < D; j += 2) {
                        float2 a0 = make_float2(0.0f, 0.0f), a1 = make_float2(0.0f, 0.0f);
                        TIN_UNROLL
                        for (int p = 0; p < D; ++p) {
                            a0 = c_add(a0, c_mul_conjb(UW[i * D + p], U[j * D + p]));
                            a1 = c_add(a1, c_mul_conjb(UW[i * D + p], U[(j + 1) * D + p]));
                        }
                        const float2 t0 = UW[i * D + j], t1 = UW[i * D + j + 1];
                        *reinterpret_cast<float4*>(&Sout[base + j]) =
                            make_float4(a0.x, a0.y, a1.x, a1.y);
                        *reinterpret_cast<float4*>(&Tout[base + j]) =
                            make_float4(t0.x, t0.y, t1.x, t1.y);
                        if constexpr (FEATS) {
                            const int q0 = i * D + j, q1 = q0 + 1;
                            fv[q0]          = static_cast<__half>(a0.x);
                            fv[DD + q0]     = static_cast<__half>(a0.y);
                            fv[2 * DD + q0] = static_cast<__half>(t0.x);
                            fv[3 * DD + q0] = static_cast<__half>(t0.y);
                            fv[q1]          = static_cast<__half>(a1.x);
                            fv[DD + q1]     = static_cast<__half>(a1.y);
                            fv[2 * DD + q1] = static_cast<__half>(t1.x);
                            fv[3 * DD + q1] = static_cast<__half>(t1.y);
                        }
                    }
                }
                return;
            }
        }
        // Scalar fallback: odd D, or odd oStride (row base not 16 B-aligned).
        // Compact even-D blocks always return through the vectorized store above.
        if constexpr (PADDED || D % 2 != 0) {
            TIN_UNROLL
            for (int i = 0; i < D; ++i) {
                TIN_UNROLL
                for (int j = 0; j < D; ++j) {
                    float2 acc = make_float2(0.0f, 0.0f);  // S_out[i,j] = sum_p UW[i,p] conj(U[j,p])
                    TIN_UNROLL
                    for (int p = 0; p < D; ++p) acc = c_add(acc, c_mul_conjb(UW[i * D + p], U[j * D + p]));
                    const float2 t = UW[i * D + j];
                    Sout[ob + i * oStride + j] = acc;
                    Tout[ob + i * oStride + j] = t;
                    if constexpr (FEATS) {
                        const int q = i * D + j;
                        fv[q]          = static_cast<__half>(acc.x);   // S real
                        fv[DD + q]     = static_cast<__half>(acc.y);   // S imag
                        fv[2 * DD + q] = static_cast<__half>(t.x);     // T real
                        fv[3 * DD + q] = static_cast<__half>(t.y);     // T imag
                    }
                }
            }
        }
    }
}

// Offsets-driven per-UE solve. Kept separate from wmmse_aux_per_ue so the
// uniform rank-2 instantiations and their generated code remain untouched.
template <class Cfg, int D, bool FEATS, int HVLD>
__device__ __forceinline__ void wmmse_aux_mixed_block(
    const float2* __restrict__ HVsh, float noise, int o, float2* __restrict__ Sout,
    float2* __restrict__ Tout, int ob, int oStride, __half* __restrict__ fv) {
    constexpr int K = Cfg::kK;
    constexpr int DPAD = Cfg::kDStreams;
    constexpr int hvld = (HVLD > 0) ? HVLD : K;
    static_assert(D <= DPAD, "mixed UE rank exceeds DMAX");
    float2 S[D * D], R[D * D], U[D * D], E[D * D], UW[D * D];
    float invd[D];
    TIN_UNROLL
    for (int i = 0; i < D; ++i) {
        TIN_UNROLL
        for (int j = 0; j < D; ++j) {
            S[i * D + j] = HVsh[(o + i) * hvld + o + j];
            float2 acc = make_float2(0.0f, 0.0f);
            for (int c = 0; c < K; ++c)
                acc = c_add(acc, c_mul_conjb(HVsh[(o + i) * hvld + c],
                                             HVsh[(o + j) * hvld + c]));
            if (i == j) acc.x += noise;
            R[i * D + j] = acc;
        }
    }
    aux_herm_chol<D>(R, invd, Cfg::kDiagEps);
    aux_chol_solve<D>(R, invd, S, U);
    TIN_UNROLL
    for (int i = 0; i < D; ++i) {
        TIN_UNROLL
        for (int j = 0; j < D; ++j) {
            float2 acc = (i == j) ? make_float2(1.0f, 0.0f) : make_float2(0.0f, 0.0f);
            TIN_UNROLL
            for (int p = 0; p < D; ++p)
                acc = c_sub(acc, c_mul_conja(S[p * D + i], U[p * D + j]));
            if (i == j) acc.x += Cfg::kEpsE;
            E[i * D + j] = acc;
        }
    }
    float invdE[D];
    aux_herm_chol<D>(E, invdE, Cfg::kDiagEps);
    if constexpr (D >= 3 && Cfg::kK == 32 && Cfg::kNUe == 8) {
        // Limit the right solve to the measured 8x4 mixed canvas. Other
        // canvases keep the explicit inverse, including 4x4 where the broad
        // candidate showed increased downstream Physics latency in profiling.
        // E's lower Cholesky factor already defines the Hermitian matrix used
        // by the inverse path.  Solve UW * E = U directly: no live W matrix
        // and no subsequent D^3 complex multiply.  Rank-1/2 closed forms and
        // uniform kernels retain their existing arithmetic order.
        aux_chol_solve_right<D>(E, invdE, U, UW);
    } else {
        float2 W[D * D];
        TIN_UNROLL
        for (int i = 0; i < D; ++i)
        {
            TIN_UNROLL
            for (int j = 0; j < D; ++j)
            {
                W[i * D + j] = (i == j) ? make_float2(1.0f, 0.0f)
                                       : make_float2(0.0f, 0.0f);
            }
        }
        aux_chol_solve<D>(E, invdE, W, W);
        TIN_UNROLL
        for (int i = 0; i < D; ++i)
        {
            TIN_UNROLL
            for (int j = 0; j < D; ++j) {
                float2 acc = make_float2(0.0f, 0.0f);
                TIN_UNROLL
                for (int p = 0; p < D; ++p)
                {
                    acc = c_add(acc, c_mul(U[i * D + p], W[p * D + j]));
                }
                UW[i * D + j] = acc;
            }
        }
    }
    constexpr int DD = DPAD * DPAD;
    TIN_UNROLL
    for (int i = 0; i < D; ++i)
        TIN_UNROLL
        for (int j = 0; j < D; ++j) {
            float2 sv = make_float2(0.0f, 0.0f);
            TIN_UNROLL
            for (int p = 0; p < D; ++p)
                sv = c_add(sv, c_mul_conjb(UW[i * D + p], U[j * D + p]));
            const float2 tv = UW[i * D + j];
            Sout[ob + i * oStride + j] = sv;
            Tout[ob + i * oStride + j] = tv;
            if constexpr (FEATS) {
                const int q = i * DPAD + j;
                fv[q]          = static_cast<__half>(sv.x);
                fv[DD + q]     = static_cast<__half>(sv.y);
                fv[2 * DD + q] = static_cast<__half>(tv.x);
                fv[3 * DD + q] = static_cast<__half>(tv.y);
            }
        }
}

template <class Cfg, bool PADDED, bool FEATS, int HVLD = 0, int RANK = 0>
__device__ __forceinline__ void wmmse_aux_per_ue_mixed(
    const float2* __restrict__ HVsh, float noise, float2* __restrict__ Sout,
    float2* __restrict__ Tout, int lane, const int* __restrict__ offsets, int outStride,
    __half* __restrict__ feats_var, int featStride) {
    constexpr int NU = Cfg::kNUe;
    constexpr int DPAD = Cfg::kDStreams;
    if (lane >= NU) return;
    const int o = offsets[lane];
    const int d = offsets[lane + 1] - o;
    // Each rank gets its own warp; rank-one workers also clear absent UE slots.
    if constexpr (RANK > 0)
    {
        if (d != RANK && !(RANK == 1 && d == 0))
        {
            return;
        }
    }
    const int os = PADDED ? outStride : DPAD;
    const int ob = lane * os * os;
    const int fs = featStride > 0 ? featStride : 4 * DPAD * DPAD;
    __half* fv = FEATS ? feats_var + lane * fs : nullptr;
    // A per-sample row may narrow (or become rank zero) between graph replays.
    // Clear the whole canvas slot before writing the active corner so no value
    // from an earlier wider-rank sample survives.
    if constexpr (FEATS) {
        TIN_UNROLL
        for (int q = 0; q < 4 * DPAD * DPAD; ++q) {
            fv[q] = __float2half_rn(0.0f);
        }
    }
    TIN_UNROLL
    for (int i = 0; i < DPAD; ++i)
        TIN_UNROLL
        for (int j = 0; j < DPAD; ++j) {
            Sout[ob + i * os + j] = make_float2(0.0f, 0.0f);
            Tout[ob + i * os + j] = make_float2(0.0f, 0.0f);
        }
    if constexpr (RANK > 0) {
        if (d == RANK)
        {
            wmmse_aux_mixed_block<Cfg, RANK, FEATS, HVLD>(
                HVsh, noise, o, Sout, Tout, ob, os, fv);
        }
    }
    else
    {
        switch (d)
        {
        case 1: wmmse_aux_mixed_block<Cfg, 1, FEATS, HVLD>(
                    HVsh, noise, o, Sout, Tout, ob, os, fv); break;
        case 2: wmmse_aux_mixed_block<Cfg, 2, FEATS, HVLD>(
                    HVsh, noise, o, Sout, Tout, ob, os, fv); break;
        case 3: wmmse_aux_mixed_block<Cfg, 3, FEATS, HVLD>(
                    HVsh, noise, o, Sout, Tout, ob, os, fv); break;
        case 4: wmmse_aux_mixed_block<Cfg, 4, FEATS, HVLD>(
                    HVsh, noise, o, Sout, Tout, ob, os, fv); break;
        default: break;  // repeated terminal offset: padded UE row
        }
    }
}

}  // namespace layers
}  // namespace ml_bfw_1

#endif // CUPHY_ML_BFW_MODEL_WMMSE_AUX_H_INCLUDED_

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

// pg::glue — cross-stage kernels that wire the m3 body <-> physics in one graph.
//
// These are the host-side reshape/normalize/decode steps that the multi-exe
// design used to do on the CPU between .bin round-trips (Frobenius norm, S/T
// zero-pad D->dMax, out_raw decode + block-diagonal S^-1/T build, mu_e). They
// now run on-device inside the single stream/graph. Plain float math (no physics
// header) so this TU does not clash with the ml_bfw_1::layers complex helpers.

#include "include/physics/spd_inverse.h"
#include "pipeline_launch_m3.h"
#include "common.hpp"
#include "block_reduce.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>

namespace pgm3 {

namespace {

// Frobenius-normalize H per batch: one block per sample reduces sum|H|^2.
// H is staged into shared ONCE (N*K*float2, 16KB @K32) so the normalize-write
// pass reads from shared instead of re-reading H from global -> halves the H
// DRAM read traffic of this (memory-bound) kernel. Bit-identical output.
__global__ void k_frob(const float2* __restrict__ H, float2* __restrict__ Hn,
                       float* __restrict__ Hen, int N, int K, int nAnt,
                       __half2* __restrict__ H16 = nullptr) {
    const int b = blockIdx.x;
    const int NK = N * K;
    const size_t off = static_cast<size_t>(b) * NK;
    extern __shared__ float2 Hsh[];   // NK float2 (dynamic smem)
    __shared__ float sh[256];
    float acc = 0.0f;
    for (int e = threadIdx.x; e < NK; e += blockDim.x) {
        float2 v = H[off + e];
        Hsh[e] = v;                    // cache once
        if (H16) H16[off + e] = __float22half2_rn(v);   // fp16 channel byproduct
        acc += v.x * v.x + v.y * v.y;
    }
    const float fn2 = ml_bfw_1::layers::block_reduce_sum(sh, acc);
    const float inv = rsqrtf(fn2 + 1e-12f);
    if (threadIdx.x == 0) Hen[b] = fn2 / static_cast<float>(nAnt);
    for (int e = threadIdx.x; e < NK; e += blockDim.x) {
        float2 v = Hsh[e];             // reuse cached H (no 2nd global read)
        Hn[off + e] = make_float2(v.x * inv, v.y * inv);
    }
}

// Pad D x D per-UE blocks into dMax x dMax zero-padded float [.,dMax,dMax,2].
__global__ void k_pad_st(const float2* __restrict__ S, const float2* __restrict__ T,
                         float* __restrict__ S0, float* __restrict__ T0, int nUe, int D, int dMax) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;   // (b,ue,i,j) over dMax x dMax
    const int per = nUe * dMax * dMax;
    // grid-stride not needed; launched with exact coverage per batch below.
    const int total = per;  // per-batch element count
    const int b = blockIdx.y;
    if (idx >= total) return;
    const int ue = idx / (dMax * dMax);
    const int rem = idx % (dMax * dMax);
    const int i = rem / dMax, j = rem % dMax;
    const size_t oOff = (static_cast<size_t>(b) * per + idx) * 2;
    if (i < D && j < D) {
        const size_t sOff = static_cast<size_t>(b) * nUe * D * D + static_cast<size_t>(ue) * D * D + i * D + j;
        float2 s = S[sOff], t = T[sOff];
        S0[oOff] = s.x; S0[oOff + 1] = s.y;
        T0[oOff] = t.x; T0[oOff + 1] = t.y;
    } else {
        S0[oOff] = 0.0f; S0[oOff + 1] = 0.0f;
        T0[oOff] = 0.0f; T0[oOff + 1] = 0.0f;
    }
}

// Decode body raw -> Sp/Tp (dMax blocks), then build block-diag Sinv, Tblk.
// One thread per (b,ue). D expected 2 (rank-2 physics). Hermitian D x D inverse.
//
// A UE slot that carries no streams -- the padding a sub-bucket topology leaves
// -- needs no special case, and this was measured rather than assumed. Such a
// slot arrives as all zeros in both S0 and
// raw, so Sp is the zero matrix; spdInverse floors the spectrum ABSOLUTELY, so
// the inverse comes back around 1e12 -- large, but finite. Finite is the whole
// requirement: H is zero on those streams, so they contribute nothing to V and
// nothing to the norm that scales it. The active solve is bit-identical whether
// this slot holds zeros or a conservative identity baseline, so no preparation
// pass exists, and the fused prologue in pg_phys.cu needs no case either.
__global__ void k_decode(const half* __restrict__ raw, const float* __restrict__ S0,
                         const float* __restrict__ T0, float2* __restrict__ Sinv,
                         float2* __restrict__ Tblk, int nUe, int D, int dMax, int K, int nPerUeOut,
                         const half* __restrict__ mu_rel, const float* __restrict__ Hen,
                         float* __restrict__ mu_e) {
    const int b = blockIdx.y;
    const int ue = blockIdx.x * blockDim.x + threadIdx.x;
    // Fold the (per-batch) mu_e = mu_rel*Hen + 1 into this kernel: the ue==0
    // thread of each batch writes it (was a separate B-thread k_mu_e launch).
    if (ue == 0) mu_e[b] = __half2float(mu_rel[b]) * Hen[b] + 1.0f;
    if (ue >= nUe) return;
    const size_t rBase = (static_cast<size_t>(b) * nUe + ue) * nPerUeOut;   // raw base
    const int nS = dMax * dMax;                                             // S-head reals
    const size_t padBase = (static_cast<size_t>(b) * nUe + ue) * dMax * dMax * 2;

    // Build Sp[:D,:D] (Hermitian) and Tp[:D,:D] (complex) with baseline add.
    // Matches model_m1._parse_output (tin_backend_m3.forward):
    //   dS = complex((s + s^T)/2, (s - s^T)/2), dT = complex(t_re, t_im)
    //   Sp = S_b + dS, Tp = T_b + dT   (baseline residual)
    constexpr int DMAX = 4;
    float Sr[DMAX][DMAX]{}, Si[DMAX][DMAX]{}, Tr[DMAX][DMAX]{}, Ti[DMAX][DMAX]{};
    for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j) {
            const int e = i * dMax + j, eT = j * dMax + i;
            const float sij = __half2float(raw[rBase + e]);      // real s-head
            const float sji = __half2float(raw[rBase + eT]);
            const float dSr = 0.5f * (sij + sji);                // Hermitian real
            const float dSi = 0.5f * (sij - sji);                // Hermitian imag
            const float dTr = __half2float(raw[rBase + nS + 2 * e]);
            const float dTi = __half2float(raw[rBase + nS + 2 * e + 1]);
            Sr[i][j] = S0[padBase + e * 2] + dSr;
            Si[i][j] = S0[padBase + e * 2 + 1] + dSi;
            Tr[i][j] = T0[padBase + e * 2] + dTr;
            Ti[i][j] = T0[padBase + e * 2 + 1] + dTi;
        }

    // Inverse of the D x D Hermitian block, projected onto the PD cone first:
    // the Woodbury dual consuming S^-1 needs it definite, and the body residual
    // folded into Sr/Si above does not guarantee that. A plain 1/(det + eps) is
    // not a guard -- det is signed, so an indefinite block flips the sign of
    // S^-1 instead of being rejected and the dual's Cholesky returns NaN. See
    // samples/include/physics/spd_inverse.h.
    namespace spd = ml_bfw_1::samples::spd;
    float Ir[DMAX][DMAX]{}, Ii[DMAX][DMAX]{};
    spd::spdInverseRank<DMAX>(D, Sr, Si, Ir, Ii);
    // Scatter into K x K block-diagonal (row/col = ue*D + i/j).
    const size_t kbase = static_cast<size_t>(b) * K * K;
    for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j) {
            const int r = ue * D + i, c = ue * D + j;
            Sinv[kbase + static_cast<size_t>(r) * K + c] = make_float2(Ir[i][j], Ii[i][j]);
            Tblk[kbase + static_cast<size_t>(r) * K + c] = make_float2(Tr[i][j], Ti[i][j]);
        }
}

}  // namespace

void frob_norm(const float2* H, float2* Hn, float* Hen, int B, int N, int K, cudaStream_t st,
               __half2* H16) {
    const size_t smem = static_cast<size_t>(N) * K * sizeof(float2);   // stage H once
    (void)ml_bfw_1::launch_kernel<k_frob>(
        dim3(B), dim3(256), static_cast<unsigned int>(smem), st,
        H, Hn, Hen, N, K, N, H16);
}

namespace {
__global__ void k_h_to_fp16(const float2* __restrict__ src, __half2* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float22half2_rn(src[i]);
}
}  // namespace
void convert_h_fp16(const float2* src, __half2* dst, size_t n, cudaStream_t st) {
    const int tpb = 256;
    const size_t grid = (n + tpb - 1) / tpb;
    (void)ml_bfw_1::launch_kernel<k_h_to_fp16>(
        dim3(static_cast<unsigned>(grid)), dim3(tpb), 0, st, src, dst, n);
}

void pad_st(const float2* S, const float2* T, float* S0pad, float* T0pad, int B, int nUe, int D,
            int dMax, cudaStream_t st) {
    const int per = nUe * dMax * dMax;
    dim3 g((per + 255) / 256, B);
    (void)ml_bfw_1::launch_kernel<k_pad_st>(
        g, dim3(256), 0, st, S, T, S0pad, T0pad, nUe, D, dMax);
}

// One-time zero of the K x K buffers. The block structure is FIXED (only the
// D x D diagonal blocks are ever written by k_decode), so the off-diagonal
// zeros only need to be laid down once at setup -- NOT every stage. Hoisting
// this out of decode_build removes ~2 * B*K*K*float2 memsets/stage (27 MB DRAM
// @L32/B816) from the timed pipeline / graph.
void zero_blockdiag(float2* Sinv, float2* Tblk, int B, int K, cudaStream_t st) {
    const size_t bytes = static_cast<size_t>(B) * K * K * sizeof(float2);
    ml_bfw_1::record_launch_result(
        cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(Sinv), 0, bytes,
                        reinterpret_cast<CUstream>(st)));
    ml_bfw_1::record_launch_result(
        cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(Tblk), 0, bytes,
                        reinterpret_cast<CUstream>(st)));
}

// One-time zero of the dMax x dMax zero-padded S0/T0 buffers. Only the D x D
// corner of each per-UE slot is ever written (by pg::aux_pad, the direct-write
// aux); every off-block position is structurally zero, so -- exactly as
// zero_blockdiag does for Sinv/Tblk -- lay the zeros down ONCE at setup instead of
// re-clearing them inside k_pad_st every stage. This is what lets op_pad leave the
// serial chain: aux_pad writes the corner directly and the padding is already
// there. Layout [B, nUe, dMax, dMax, 2] float (real-split complex).
void zero_pad(float* S0pad, float* T0pad, int B, int nUe, int dMax, cudaStream_t st) {
    const size_t bytes = static_cast<size_t>(B) * nUe * dMax * dMax * 2 * sizeof(float);
    ml_bfw_1::record_launch_result(
        cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(S0pad), 0, bytes,
                        reinterpret_cast<CUstream>(st)));
    ml_bfw_1::record_launch_result(
        cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(T0pad), 0, bytes,
                        reinterpret_cast<CUstream>(st)));
}


// A sub-bucket topology leaves some UE slots carrying no streams, and those
// slots need NO preparation pass -- not an identity S baseline, and not a zeroed
// body raw row. That was measured, against the expectation that both would be
// required.
//
// The reason is a chain of three, and the third link is the one that surprised:
//   - H is zero-padded on those streams, so Q is exactly zero there, which makes
//     M = S^-1 + Q/mu block-separable. The active solve cannot see the padded
//     block's VALUE.
//   - V's padded columns come out exactly zero, so ||V_un||_F -- which scales
//     every active column -- is the unpadded norm.
//   - Those two hold for FINITE padded blocks only: in IEEE arithmetic 0 * NaN
//     is NaN, so a non-finite block would spread through the very multiply that
//     contains a finite one. The zero baseline looked like it would produce one,
//     since the decode inverts Sp = S0 + dS(raw) and an unused slot gives the
//     zero matrix. It does not: spdInverse floors the spectrum ABSOLUTELY, so
//     that inverse returns about 1e12 -- large, but finite, and therefore inert.
//
// Therefore an unused slot can be left as plain zeros. The active V is bit-identical
// whether it holds zeros, garbage from the body's raw row, or a conservative
// identity baseline.

void decode_build(const half* raw, const half* mu_rel, const float* S0pad, const float* T0pad,
                  const float* Hen, float2* Sinv, float2* Tblk, float* mu_e, int B, int nUe, int D,
                  int dMax, int K, cudaStream_t st) {
    if (D < 1 || D > 4 || dMax < D || dMax > 4 || K < 1 || nUe < 1 || nUe > K / D) {
        throw std::invalid_argument(
            "decode_build requires 1 <= D <= dMax <= 4 and nUe * D <= K");
    }
    // Off-diagonals already zero (see zero_blockdiag); only rewrite the D x D
    // diagonal blocks per UE.
    const int nPerUeOut = dMax * dMax + 2 * dMax * dMax;   // 48 for dMax=4
    dim3 g((nUe + 63) / 64, B);
    // mu_e folded in (ue==0 thread writes it) -> no separate k_mu_e launch.
    (void)ml_bfw_1::launch_kernel<k_decode>(
        g, dim3(64), 0, st, raw, S0pad, T0pad, Sinv, Tblk, nUe, D, dMax, K,
        nPerUeOut, mu_rel, Hen, mu_e);
}

}  // namespace pgm3

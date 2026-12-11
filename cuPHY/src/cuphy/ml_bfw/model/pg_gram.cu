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

#include "include/physics/rzf_shared.h"   // ml_bfw_1::layers complex helpers
#include "rzf_chol.h"                      // c_add / c_mul_conjb (ml_bfw_1::layers)
#include "pipeline_launch.h"               // pg::gram declaration
#include "common.hpp"
#include <mma.h>                           // nvcuda::wmma tensor-core Gram path
#include <stdexcept>

namespace {

template <int N, int K>
__global__ void pg_gram_kernel(const float2* __restrict__ H, float2* __restrict__ Q, int nbatch) {
    using namespace ml_bfw_1::layers;
    constexpr int T = K * (K + 1) / 2;                  // lower triangle incl. diagonal
    const long long g = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long total = static_cast<long long>(nbatch) * T;
    if (g >= total) return;
    const int idx = static_cast<int>(g % T);            // lower-tri element within sample
    const long long sample = g / T;
    int a = static_cast<int>((sqrtf(8.0f * idx + 1.0f) - 1.0f) * 0.5f);
    while ((a + 1) * (a + 2) / 2 <= idx) ++a;           // correct fast-math undershoot
    while (a * (a + 1) / 2 > idx) --a;                  // correct overshoot
    const int c = idx - a * (a + 1) / 2;
    const float2* Hb = H + sample * N * K;
    float2 acc = make_float2(0.0f, 0.0f);
    for (int n = 0; n < N; ++n) acc = c_add(acc, c_mul_conjb(Hb[n * K + a], Hb[n * K + c]));
    float2* Qb = Q + sample * static_cast<long long>(K * K);
    Qb[a * K + c] = acc;                                // lower triangle (+ real diagonal)
    if (a != c) Qb[c * K + a] = make_float2(acc.x, -acc.y);   // Hermitian mirror = conj (bit-exact)
}

template <int N, int K, int WARPS>
__global__ void __launch_bounds__(WARPS * 32)
pg_gram_kernel_wmma(const float2* __restrict__ H, float2* __restrict__ Q, int nbatch) {
    using namespace nvcuda::wmma;
    constexpr int NK = N / 16;                 // contraction steps (4 at N=64)
    constexpr int PAD  = 8;                     // halfs of shared row padding
    constexpr int LDH  = K + PAD;               // padded shared row stride (halfs)
    constexpr int PLANE   = N * K;              // GLOBAL halfs per H plane (Hb, unpadded)
    constexpr int PLANE_S = N * LDH;            // padded SHARED plane size (halfs)
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const long long sample = blockIdx.x;
    if (sample >= nbatch) return;

    extern __shared__ char s_gram_raw[];
    __half* Hre = reinterpret_cast<__half*>(s_gram_raw);            // [n*LDH + col] (padded)
    __half* Him = Hre + PLANE_S;
    float* scratch = reinterpret_cast<float*>(s_gram_raw + 2 * PLANE_S * (int)sizeof(__half));
    float* reSh = scratch + warp * (2 * 16 * 16);                  // this warp's 16x16 Re tile
    float* imSh = reSh + 16 * 16;                                  // + 16x16 Im tile

    const float2* Hb = H + sample * (long long)PLANE;
    constexpr int CHUNK_G = 16 * K;             // GLOBAL halfs per 16-deep chunk (unpadded)
    constexpr int CHUNK_S = 16 * LDH;           // SHARED halfs per 16-deep chunk (padded)
    constexpr int STRIDE  = WARPS * 32;
    constexpr int PFPT    = (CHUNK_G + STRIDE - 1) / STRIDE;   // prefetch elems / thread

    #pragma unroll
    for (int p = 0; p < PFPT; ++p) {
        const int li = threadIdx.x + p * STRIDE;
        if (li < CHUNK_G) {
            const float2 h = Hb[li];
            const int spos = (li / K) * LDH + (li % K);
            Hre[spos] = __float2half(h.x);
            Him[spos] = __float2half(h.y);
        }
    }
    __syncthreads();

    int ti = 0;
    while ((ti + 1) * (ti + 2) / 2 <= warp) ++ti;
    const int tj = warp - ti * (ti + 1) / 2;

    fragment<accumulator, 16, 16, 16, float> accRR, accII, accIR, accRI;
    fill_fragment(accRR, 0.0f);
    fill_fragment(accII, 0.0f);
    fill_fragment(accIR, 0.0f);
    fill_fragment(accRI, 0.0f);
    fragment<matrix_a, 16, 16, 16, __half, col_major> aRe, aIm;    // H[n,a] -> A (row=a, k=n)
    fragment<matrix_b, 16, 16, 16, __half, row_major> cRe, cIm;    // H[n,c] -> B (k=n, col=c)

    float2 pf[PFPT];
    #pragma unroll
    for (int p = 0; p < PFPT; ++p) {
        const int li = threadIdx.x + p * STRIDE;
        if (NK > 1 && li < CHUNK_G) pf[p] = Hb[CHUNK_G + li];
    }

    #pragma unroll
    for (int nt = 0; nt < NK; ++nt) {
        const int ao = nt * CHUNK_S + ti * 16;   // padded shared offset, ld = LDH
        const int co = nt * CHUNK_S + tj * 16;
        load_matrix_sync(aRe, Hre + ao, LDH);
        load_matrix_sync(aIm, Him + ao, LDH);
        load_matrix_sync(cRe, Hre + co, LDH);
        load_matrix_sync(cIm, Him + co, LDH);
        mma_sync(accRR, aRe, cRe, accRR);   // TC compute hides chunk nt+1's loads
        mma_sync(accII, aIm, cIm, accII);
        mma_sync(accIR, aIm, cRe, accIR);
        mma_sync(accRI, aRe, cIm, accRI);

        if (nt + 1 < NK) {
            const int pbase = (nt + 1) * CHUNK_S;
            #pragma unroll
            for (int p = 0; p < PFPT; ++p) {
                const int li = threadIdx.x + p * STRIDE;
                if (li < CHUNK_G) {
                    const int spos = pbase + (li / K) * LDH + (li % K);
                    Hre[spos] = __float2half(pf[p].x);
                    Him[spos] = __float2half(pf[p].y);
                }
            }
            if (nt + 2 < NK) {
                const int nbase = (nt + 2) * CHUNK_G;
                #pragma unroll
                for (int p = 0; p < PFPT; ++p) {
                    const int li = threadIdx.x + p * STRIDE;
                    if (li < CHUNK_G) pf[p] = Hb[nbase + li];
                }
            }
            __syncthreads();
        }
    }
    fragment<accumulator, 16, 16, 16, float> Re, Im;
    #pragma unroll
    for (int i = 0; i < accRR.num_elements; ++i) {
        Re.x[i] = accRR.x[i] + accII.x[i];
        Im.x[i] = accIR.x[i] - accRI.x[i];
    }
    store_matrix_sync(reSh, Re, 16, mem_row_major);
    store_matrix_sync(imSh, Im, 16, mem_row_major);
    __syncwarp();

    float2* Qb = Q + sample * (long long)(K * K);
    const int ar = ti * 16, cc = tj * 16;
    if (ti != tj) {                            // strictly-lower tile: whole block + conj mirror
        for (int e = lane; e < 256; e += 32) {
            const int i = e >> 4, j = e & 15;
            const float re = reSh[e], im = imSh[e];
            Qb[(ar + i) * K + (cc + j)] = make_float2(re, im);
            Qb[(cc + j) * K + (ar + i)] = make_float2(re, -im);
        }
    } else {                                   // diagonal tile: lower incl diag, conj upper, real diag
        for (int e = lane; e < 256; e += 32) {
            const int i = e >> 4, j = e & 15;
            if (i > j) {
                const float re = reSh[e], im = imSh[e];
                Qb[(ar + i) * K + (cc + j)] = make_float2(re, im);
                Qb[(cc + j) * K + (ar + i)] = make_float2(re, -im);
            } else if (i == j) {
                Qb[(ar + i) * K + (cc + j)] = make_float2(reSh[e], 0.0f);  // Hermitian diagonal real
            }
        }
    }
}

}  // namespace

namespace pg {

void gram(int K, const float2* H, float2* Q, int batch, cudaStream_t st,
          int arithmeticBatch) {
    const int referenceBatch = arithmeticBatch > 0 ? arithmeticBatch : batch;
    if (K != 16 && K != 32) {
        throw std::invalid_argument("pg::gram supports only K=16 or K=32 buckets");
    }
    constexpr int N = 64;                                // kNAnt (uniform across configs)
    constexpr int TPB = 256;
    const int MT = K / 16;                               // 1 (K16) / 2 (K32)
    const int wmmaWarps = MT * (MT + 1) / 2;             // 1 (K16) / 3 (K32) = lower-tri tiles
    const int PAD = 8;                                   // must match pg_gram_kernel_wmma LDH pad
    const int wmmaShared = 2 * N * (K + PAD) * (int)sizeof(__half)
                         + wmmaWarps * 2 * 16 * 16 * (int)sizeof(float);
    int residentPerSM = (100 * 1024) / wmmaShared;
    if (residentPerSM < 1) residentPerSM = 1;
    const bool useWmma = (10LL * referenceBatch >= static_cast<long long>(82) * residentPerSM);
    if (useWmma) {
        if (K == 16) {
            (void)ml_bfw_1::launch_kernel<pg_gram_kernel_wmma<N, 16, 1>>(
                dim3(batch), dim3(32), wmmaShared, st, H, Q, batch);
        } else {
            (void)ml_bfw_1::launch_kernel<pg_gram_kernel_wmma<N, 32, 3>>(
                dim3(batch), dim3(3 * 32), wmmaShared, st, H, Q, batch);
        }
        return;
    }
    const int flatElems  = K * (K + 1) / 2;
    const long long total = static_cast<long long>(batch) * flatElems;
    const int grid = static_cast<int>((total + TPB - 1) / TPB);
    if (K == 16) {
        (void)ml_bfw_1::launch_kernel<pg_gram_kernel<N, 16>>(
            dim3(grid), dim3(TPB), 0, st, H, Q, batch);
    } else {
        (void)ml_bfw_1::launch_kernel<pg_gram_kernel<N, 32>>(
            dim3(grid), dim3(TPB), 0, st, H, Q, batch);
    }
}

}  // namespace pg

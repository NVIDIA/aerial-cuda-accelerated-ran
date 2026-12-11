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

// Per-sample replicas of the selected half-WMMA linear paths. Each split-K
// group retains its contiguous K range, half accumulator and ordered FP32 sum.
// Included inside ml_bfw_1::layers::m1 after the existing helper definitions.
/**
 * Project one or two samples with the reference split-K arithmetic.
 * Paired N4 samples share rows of one tile; N8/N16 retain one sample per CTA.
 * @tparam Cfg Canvas with at most 16 UEs.
 * @tparam K,N Input/output channel dimensions.
 * @tparam KS Number of ordered K groups, each rounded to half before summation.
 * @tparam Gelu Whether to apply the checkpoint GELU after bias.
 * @tparam RawMask Whether to mask raw output according to ranks.
 * @tparam Warps Warps per sample, four or eight.
 * @tparam Samples Samples per CTA; B must be divisible by this number.
 * @param[in] X,W,bias Input [B*Cfg::kNUe,K], row-major weights [N,K] and optional bias [N].
 * @param[out] Y Output [B*Cfg::kNUe,N]; must not alias X or weights.
 * @param[in,out] operands CTA-owned shared half scratch, at least 5120 entries.
 * @param[in,out] partials Disjoint shared half scratch, at least
 * min((N/16)*KS,Warps*Samples)*256 entries.
 * @param[in] ranks Optional raw-output ranks; ignored unless RawMask is true.
 * @param[in] rankStride Rank-row stride in bytes; zero shares one UE-rank row across samples.
 * @pre Every thread in block=(32,Warps*Samples) participates. Scratch is
 * 32-byte aligned and no earlier user remains active. All buffers are borrowed.
 */
template <class Cfg, int K, int N, int KS, bool Gelu, bool RawMask = false, int Warps = 8, int Samples = 1>
__device__ __forceinline__ void body_all_linear_sample(
    const half* X, const half* W, const half* bias, half* Y,
    half* operands, half* partials,
    const uint8_t* ranks = nullptr, int rankStride = 0) {
    static_assert(KS == 1 || KS == 2 || KS == 4, "qualified split-K factor");
    constexpr int NK = (K + 15) / 16, NT = N / 16;
    static_assert(N % 16 == 0 && NT * NK * 256 + NK * 256 <= 5120,
                  "linear operands fit dead attention AV storage");
    static_assert((Warps == 4 || Warps == 8) && Warps % KS == 0, "split-K warp groups");
    constexpr int WorkWarps = Warps * Samples;
    constexpr int Rows = Cfg::kNUe * Samples;
    static_assert(Rows <= 16, "one WMMA row tile");
    constexpr int GROUPS = WorkWarps / KS;
    const int warp = threadIdx.y;
    const int lane = threadIdx.x, tid = warp * 32 + lane;
    const int b = blockIdx.x * Samples, rowBase = b * Cfg::kNUe;
    half* weights = operands;
    half* xs = operands + NT * NK * 256;
    for (int i = tid; i < NT * NK * 256; i += 32 * WorkWarps) {
        const int nt = i / (NK * 256), kt = (i / 256) % NK, j = i & 255;
        const int n = nt * 16 + (j >> 4), k = kt * 16 + (j & 15);
        weights[i] = k < K ? W[static_cast<size_t>(n) * K + k] : __float2half(0.0f);
    }
    for (int i = tid; i < NK * 256; i += 32 * WorkWarps) {
        const int kt = i >> 8, j = i & 255, r = j >> 4, k = kt * 16 + (j & 15);
        xs[i] = r < Rows && k < K ? X[static_cast<size_t>(rowBase + r) * K + k]
                                                       : __float2half(0.0f);
    }
    __syncthreads();
    const int kg = warp % KS;
    constexpr int base = NK / KS, rem = NK % KS;
    const int first = kg * base + (kg < rem ? kg : rem);
    const int last = first + base + (kg < rem ? 1 : 0);
    for (int start = 0; start < NT; start += GROUPS) {
        const int nt = start + warp / KS;
        if (nt < NT) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> weight;
            wmma::fragment<wmma::accumulator, 16, 16, 16, half> acc;
            fill_acc(acc);
            for (int kt = first; kt < last; ++kt) {
                wmma::load_matrix_sync(a, xs + kt * 256, 16);
                wmma::load_matrix_sync(weight, weights + (nt * NK + kt) * 256, 16);
                wmma::mma_sync(acc, a, weight, acc);
            }
            wmma::store_matrix_sync(partials + warp * 256, acc, 16, wmma::mem_row_major);
        }
        __syncthreads();
        if (nt < NT && kg == 0) {
            for (int i = lane; i < 256; i += 32) {
                const int row = i >> 4, col = nt * 16 + (i & 15);
                if (row < Rows) {
                    float value;
                    if constexpr (KS == 1)
                    {
                        value = ldv(partials[warp * 256 + i]);
                    }
                    else {
                        value = 0.0f;
#pragma unroll
                        for (int group = 0; group < KS; ++group)
                        {
                            value += ldv(partials[(warp + group) * 256 + i]);
                        }
                    }
                    if (bias)
                    {
                        value += ldv(bias[col]);
                    }
                    if constexpr (Gelu)
                    {
                        value = gelu_erf(value);
                    }
                    if constexpr (RawMask) {
                        if (ranks != nullptr) {
                            const int rank = raw_head_rank<Cfg>(rowBase + row, ranks, rankStride);
                            value = raw_head_value<Cfg>(value, col, rank);
                        }
                    }
                    stv(Y[static_cast<size_t>(rowBase + row) * N + col], value);
                }
            }
        }
        __syncthreads();
    }
}

// Rank-four feature assembly preserves the original per-column FP32 value and
// final half cast. The embedding branch owns invariant columns when ready=true.
template <class Cfg, int PD, int Warps = 8, int Samples = 1>
__device__ __forceinline__ void body_all_features_sample(
    half* features, const float* Hemb, const float* S0, const float* T0,
    const float* snr, const int* offsets, int offStride, bool ready) {
    constexpr int DM = Cfg::kDMax, DD = DM * DM, SF = 2 * DD;
    constexpr int HEMB = Cfg::kHEmb, PSF = 2 * PD * PD;
    constexpr int WIDTH = HEMB + 2 * PSF + 1 + DM;
    constexpr int STRIDE = PD == DM ? WIDTH : ((WIDTH + 7) / 8) * 8;
    static_assert(DM == 4 && (PD == 2 || PD == 4), "qualified feature layout");
    const int b = blockIdx.x * Samples + threadIdx.y / Warps;
    const int tid = (threadIdx.y % Warps) * 32 + threadIdx.x;
    const int* offset = offsets + (offStride > 0 ? static_cast<size_t>(b) * offStride : 0);
    for (int i = tid; i < Cfg::kNUe * WIDTH; i += 32 * Warps) {
        const int ue = i / WIDTH, col = i % WIDTH;
        const int row = b * Cfg::kNUe + ue;
        if (ready && (col < HEMB || col >= HEMB + 2 * PSF))
        {
            continue;
        }
        float value;
        if (col < HEMB)
        {
            value = Hemb[static_cast<size_t>(row) * HEMB + col];
        }
        else if (col < HEMB + 2 * PSF) {
            const bool isT = col >= HEMB + PSF;
            const int flat = col - HEMB - (isT ? PSF : 0);
            const int component = flat / (PD * PD), compact = flat % (PD * PD);
            const int pos = (compact / PD) * DM + compact % PD;
            value = (isT ? T0 : S0)[(static_cast<size_t>(row) * DD + pos) * 2 + component];
        }
        else if (col == HEMB + 2 * PSF)
        {
            value = snr[row] / Cfg::kSnrScale;
        }
        else {
            const int rank = offset[ue + 1] - offset[ue];
            value = col - (HEMB + 2 * PSF + 1) == rank - 1 ? 1.0f : 0.0f;
        }
        stv(features[static_cast<size_t>(row) * STRIDE + col], value);
    }
    __syncthreads();
}

template <class Cfg, int SEQ, int Warps = 8, int Samples = 1>
__device__ __forceinline__ void body_all_mu_sample(
    const half* ctx, const half* W0, const half* B0, const half* W2,
    const half* B2, half* mu, half* pooled, half* raw, int nact, float* scratch) {
    if (threadIdx.y % Warps != 0)
    {
        return;
    }
    const int lane = threadIdx.x, b = blockIdx.x * Samples + threadIdx.y / Warps;
    float* pool = scratch;
    float* hidden = pool + 32;
    float sum = 0.0f;
    for (int token = 0; token < nact; ++token)
    {
        sum += ldv(ctx[(static_cast<size_t>(b) * SEQ + token) * 32 + lane]);
    }
    pool[lane] = sum / static_cast<float>(nact);
    if (pooled)
    {
        stv(pooled[b * 32 + lane], pool[lane]);
    }
    __syncwarp();
    if (lane < 16) {
        float value = ldv(B0[lane]);
        const int4* weights = reinterpret_cast<const int4*>(W0 + lane * 32);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            int4 packed = weights[c];
            const half* w = reinterpret_cast<const half*>(&packed);
#pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                value += pool[c * 8 + j] * __half2float(w[j]);
            }
        }
        hidden[lane] = gelu_erf(value);
    }
    __syncwarp();
    float part = 0.0f;
    if (lane < 16)
    {
        part += hidden[lane] * ldv(W2[lane]);
    }
#pragma unroll
    for (int step = 16; step > 0; step >>= 1)
    {
        part += __shfl_down_sync(0xffffffffu, part, step);
    }
    if (lane == 0) {
        const float value = part + ldv(B2[0]);
        if (raw)
        {
            stv(raw[b], value);
        }
        const float sigmoid = 1.0f / (1.0f + __expf(-value));
        stv(mu[b], sigmoid * Cfg::kMuMax + Cfg::kMuMin);
    }
}


template <class Cfg, int SEQ = Cfg::kNTok, class AT = float, class WT = float, bool WCACHE = false,
          bool LN1 = false, bool BCAST = false>
__device__ __forceinline__ void body_all_film_condition_scalar(const AT* __restrict__ ue_local,  // [B, nActive*D]
                                     const float* __restrict__ snr,        // [B, nUe]
                                     const WT* __restrict__ g0w, const WT* __restrict__ g0b,
                                     const WT* __restrict__ g2w, const WT* __restrict__ g2b,
                                     const WT* __restrict__ b0w, const WT* __restrict__ b0b,
                                     const WT* __restrict__ b2w, const WT* __restrict__ b2b,
                                     AT* __restrict__ filmed,           // [B,SEQ,D]
                                     AT* __restrict__ tokens,           // [B,SEQ,D] (for verify)
                                     int B,
                                     half* __restrict__ gcache = nullptr,  // [B*NUE, D] cross-stage CSE (FP16)
                                     half* __restrict__ bcache = nullptr,
                                     const WT* __restrict__ n1g = nullptr,  // LN1 gain [D] (fused pre-attn LayerNorm)
                                     const WT* __restrict__ n1b = nullptr,  // LN1 bias [D]
                                     AT* __restrict__ n1out = nullptr, int grp = 0, int localTid = 0) {    // LN1 output n1 = LN(filmed)*g+b
    constexpr int S = SEQ, D = Cfg::kDUe, FH = Cfg::kFilmHidden;
    constexpr int TP = Cfg::kTPerUe;                  // tokens per UE group
    constexpr int GPB = S / TP;                       // UE groups per batch (canvas)
    constexpr int NUE = Cfg::kNUe;                    // active UE groups per batch
    constexpr int ACT_T = Cfg::kNActive;              // active token count
    constexpr int ACT = Cfg::kNActive * D;            // active floats per batch in ue_local
    // grp is the caller-owned sample/group mapping;                       // global group = b*GPB + g
    if (grp >= B * GPB)
    {
        return;
    }
    const int b = grp / GPB, g = grp % GPB;
    const int tid = localTid;                      // 0..TP*D-1
    const int c = tid % D;                            // channel 0..D-1
    const int tg = tid / D;                           // sub-token 0..TP-1

    // snr[b, g] is the whole group's SNR (t/TP == g for every sub-token tg<TP;
    // a group is active iff its tokens are active iff g < NUE).
    const float snr_norm = (g < NUE) ? snr[b * NUE + g] / Cfg::kSnrScale : 0.0f;

    const int lane = tid & 31;                         // == c for D == 32 (2 warps/CTA)
    float gamma, beta;
    if constexpr (BCAST) {
        __shared__ float2 gb_sh[D];
        if (tg == 0) {
            film_conditioning_gb<FH>(snr_norm, c, lane, g0w, g0b, b0w, b0b, g2w, g2b, b2w, b2b, gamma, beta);
            gb_sh[c] = make_float2(gamma, beta);
        }
        __syncthreads();
        if (tg != 0) { const float2 v = gb_sh[c]; gamma = v.x; beta = v.y; }
    } else {
        film_conditioning_gb<FH>(snr_norm, c, lane, g0w, g0b, b0w, b0b, g2w, g2b, b2w, b2b, gamma, beta);
    }
    if constexpr (WCACHE) {
        if (tg == 0) {
            stv(gcache[static_cast<size_t>(grp) * D + c], gamma);
            stv(bcache[static_cast<size_t>(grp) * D + c], beta);
        }
    }

    const int t = g * TP + tg;                        // canvas token index
    const int off = t * D + c;
    const float tok = (t < ACT_T) ? ldv(ue_local[static_cast<size_t>(b) * ACT + off]) : 0.0f;
    const size_t o = static_cast<size_t>(b * S + t) * D + c;
    stv(tokens[o], tok);
    const float fv = gamma * tok + beta;
    stv(filmed[o], fv);
    if constexpr (LN1) {
        static_assert(D == 32, "fused LN1 assumes kDUe==32 (one token per warp)");
        using RT = typename red_of<AT>::type;
        AT ftmp; stv(ftmp, fv);
        const float x = ldv(ftmp);
        RT s = static_cast<RT>(x), q = static_cast<RT>(x * x);
#pragma unroll
        for (int oo = 16; oo > 0; oo >>= 1) {
            s += __shfl_xor_sync(0xffffffffu, s, oo);
            q += __shfl_xor_sync(0xffffffffu, q, oo);
        }
        const float mean = ldv(s) / D;
        const float inv = rsqrtf(fmaxf(0.0f, ldv(q) / D - mean * mean) + Cfg::kLnEps);
        stv(n1out[o], (x - mean) * inv * ldv(n1g[c]) + ldv(n1b[c]));
    }
}

template <class Cfg, int SEQ = Cfg::kNTok, class AT = float, bool LN1 = false>
__device__ __forceinline__ void body_all_film_apply_scalar(const AT* __restrict__ ue_local,   // [B, nActive*D]
                                     const half* __restrict__ gcache,   // [B*NUE, D] (FP16)
                                     const half* __restrict__ bcache,   // [B*NUE, D] (FP16)
                                     AT* __restrict__ filmed,            // [B,SEQ,D]
                                     AT* __restrict__ tokens,            // [B,SEQ,D] (for verify)
                                     int B,
                                     const half* __restrict__ n1g = nullptr,  // LN1 gain [D]
                                     const half* __restrict__ n1b = nullptr,  // LN1 bias [D]
                                     AT* __restrict__ n1out = nullptr, int grp = 0, int localTid = 0) {       // LN1 output n1 = LN(filmed)*g+b
    constexpr int S = SEQ, D = Cfg::kDUe;
    constexpr int TP = Cfg::kTPerUe;                  // tokens per UE group
    constexpr int GPB = S / TP;                       // UE groups per batch (canvas)
    constexpr int ACT_T = Cfg::kNActive;              // active token count
    constexpr int ACT = Cfg::kNActive * D;            // active floats per batch in ue_local
    // grp is the caller-owned sample/group mapping;                       // global group = b*GPB + g
    if (grp >= B * GPB)
    {
        return;
    }
    const int b = grp / GPB, g = grp % GPB;
    const int tid = localTid;                      // 0..TP*D-1
    const int c = tid % D;                            // channel 0..D-1
    const int tg = tid / D;                           // sub-token 0..TP-1

    const float ga = ldv(gcache[static_cast<size_t>(grp) * D + c]);
    const float be = ldv(bcache[static_cast<size_t>(grp) * D + c]);
    const int t = g * TP + tg;                        // canvas token index
    const int off = t * D + c;
    const float tok = (t < ACT_T) ? ldv(ue_local[static_cast<size_t>(b) * ACT + off]) : 0.0f;
    const size_t o = static_cast<size_t>(b * S + t) * D + c;
    stv(tokens[o], tok);
    const float fv = ga * tok + be;
    stv(filmed[o], fv);
    if constexpr (LN1) {
        static_assert(D == 32, "fused LN1 assumes kDUe==32 (one token per warp)");
        using RT = typename red_of<AT>::type;
        AT ftmp; stv(ftmp, fv);
        const float x = ldv(ftmp);
        RT s = static_cast<RT>(x), q = static_cast<RT>(x * x);
#pragma unroll
        for (int oo = 16; oo > 0; oo >>= 1) {
            s += __shfl_xor_sync(0xffffffffu, s, oo);
            q += __shfl_xor_sync(0xffffffffu, q, oo);
        }
        const float mean = ldv(s) / D;
        const float inv = rsqrtf(fmaxf(0.0f, ldv(q) / D - mean * mean) + Cfg::kLnEps);
        stv(n1out[o], (x - mean) * inv * ldv(n1g[c]) + ldv(n1b[c]));
    }
}

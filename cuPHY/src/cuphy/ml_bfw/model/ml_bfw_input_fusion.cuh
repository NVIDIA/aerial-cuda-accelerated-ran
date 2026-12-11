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

#ifndef CUPHY_ML_BFW_INPUT_FUSION_CUH_INCLUDED_
#define CUPHY_ML_BFW_INPUT_FUSION_CUH_INCLUDED_
// Internal experimental implementation, included inside namespace ml_bfw after
// AdaptEntry. All headers are included by the owning translation unit.
#if ML_BFW_MODEL_MAX_STREAMS >= 16
/// Preserve eager input values, or initialize inactive entries to safe padding.
enum class InactiveInputPolicy : uint8_t { Preserve, Sanitize };

namespace input_fusion_detail {
/**
 * Dynamic scratch shared by the input-fusion predicate and kernel launch.
 * @param[in] bucket Supported stream bucket, 16 or 32.
 * @return Bytes for the two padded channel planes and per-warp Gram tiles.
 * The same allocation holds the earlier 256-float Frobenius reduction.
 */
constexpr unsigned int scratchBytes(int bucket) noexcept {
    const int warps = bucket == 16 ? 1 : 3;
    return static_cast<unsigned int>(2 * 64 * (bucket + 8) * sizeof(__half)
        + warps * 2 * 16 * 16 * sizeof(float));
}

// WMMA operands and accumulation order are retained. All 256 adapter lanes
// publish the shared FP16 H tile after the original Frobenius reduction.
template <int K, int WARPS>
__device__ __forceinline__ void inputGramWmma(
    float2* __restrict__ Q, int nbatch,
    unsigned char* s_gram_raw) {
    constexpr int N = 64;
    static_assert((K == 16 && WARPS == 1) || (K == 32 && WARPS == 3), "Exact Gram tile specialization");
    const bool worker = threadIdx.x < WARPS * 32;
    if (!worker)
    {
        return; // caller published the complete shared H tile
    }
    using namespace nvcuda::wmma;
    constexpr int NK = N / 16;                 // contraction steps (4 at N=64)
    constexpr int PAD  = 8;                     // halfs of shared row padding
    constexpr int LDH  = K + PAD;               // padded shared row stride (halfs)
    constexpr int PLANE_S = N * LDH;            // padded SHARED plane size (halfs)
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const long long sample = blockIdx.x;
    if (sample >= nbatch)
    {
        return;
    }

    __half* Hre = reinterpret_cast<__half*>(s_gram_raw);            // [n*LDH + col] (padded)
    __half* Him = Hre + PLANE_S;
    float* scratch = reinterpret_cast<float*>(s_gram_raw + 2 * PLANE_S * static_cast<int>(sizeof(__half)));

    constexpr int CHUNK_S = 16 * LDH;

    int ti = 0;
    while ((ti + 1) * (ti + 2) / 2 <= warp)
    {
        ++ti;
    }
    const int tj = warp - ti * (ti + 1) / 2;

    fragment<accumulator, 16, 16, 16, float> accRR, accII, accIR, accRI;
    if (worker) {
        fill_fragment(accRR, 0.0f);
        fill_fragment(accII, 0.0f);
        fill_fragment(accIR, 0.0f);
        fill_fragment(accRI, 0.0f);
    }
    fragment<matrix_a, 16, 16, 16, __half, col_major> aRe, aIm;    // H[n,a] -> A (row=a, k=n)
    fragment<matrix_b, 16, 16, 16, __half, row_major> cRe, cIm;    // H[n,c] -> B (k=n, col=c)

    #pragma unroll
    for (int nt = 0; nt < NK; ++nt) {
        if (worker) {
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

        } // first three warps only
    }
    // No CTA barrier remains below; each participating warp is complete.
    if (!worker)
    {
        return;
    }
    float* reSh = scratch + warp * (2 * 16 * 16);                  // this warp's 16x16 Re tile
    float* imSh = reSh + 16 * 16;                                  // + 16x16 Im tile
    fragment<accumulator, 16, 16, 16, float> Re, Im;
    #pragma unroll
    for (int i = 0; i < accRR.num_elements; ++i) {
        Re.x[i] = accRR.x[i] + accII.x[i];
        Im.x[i] = accIR.x[i] - accRI.x[i];
    }
    store_matrix_sync(reSh, Re, 16, mem_row_major);
    store_matrix_sync(imSh, Im, 16, mem_row_major);
    __syncwarp();

    float2* Qb = Q + sample * static_cast<long long>(K * K);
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

} // namespace input_fusion_detail

// One sample per CTA. Adapter values remain in registers through the original
// 256-thread Frobenius reduction. Dynamic scratch is reused only after its
// reduction lifetime ends; Gram retains its original WMMA operation order.
template <int K, int PHYS_UE>
__global__ void __launch_bounds__(256) adaptSrsFrobGramCanvasKernel(
    const AdaptEntry* entries, float2* channel, float* snr, uint32_t* flags,
    float2* Hn, float* Hen, __half2* H16, float2* Q, uint32_t batchSize,
    const InactiveInputPolicy inactiveInputPolicy)
{
    const uint32_t b = blockIdx.x;
    if (b >= batchSize)
    {
        return; // uniform whole-CTA guard
    }
    constexpr int N = 64, NK = N * K, nAnt = N;
    constexpr int WARPS = K == 16 ? 1 : 3;
    static_assert(input_fusion_detail::scratchBytes(K) >= 256 * sizeof(float),
                  "Gram scratch must also hold the earlier Frobenius reduction");
    static_assert((K == 16 && (PHYS_UE == 4 || PHYS_UE == 8)) ||
                  (K == 32 && (PHYS_UE == 8 || PHYS_UE == 16)), "Supported canvas only");
    const size_t off = static_cast<size_t>(b) * NK;
    const uint32_t bucket = static_cast<uint32_t>(K);
    constexpr uint32_t physNUe = PHYS_UE;
    extern __shared__ __align__(32) unsigned char scratch[];
    float* sh = reinterpret_cast<float*>(scratch);
    float2 values[NK / 256];
    const AdaptEntry& entry = entries[b];
    // Every element owned by this lane has the same column: 256 is divisible
    // by either bucket. Resolve that column's PRG and layer strides once, then
    // vary only the antenna. Bind copies descriptors into model-owned storage;
    // they remain immutable during execution. The borrowed channel storage is
    // disjoint from the model-owned destinations.
    static_assert(256 % K == 0, "lane column is invariant across antenna tiles");
    const uint32_t stream = threadIdx.x % bucket;
    const bool active = entry.active != 0;
    if (threadIdx.x == 0)
    {
        flags[b] = active ? ML_BFW_ENTRY_ACTIVE : ML_BFW_ENTRY_INACTIVE;
    }
    if (threadIdx.x < physNUe)
    {
        snr[static_cast<size_t>(b) * physNUe + stream] =
            active && stream < entry.nUe
                ? fminf(ML_BFW_SNR_MAX_DB,
                        fmaxf(ML_BFW_SNR_MIN_DB, entry.snrDb[stream]))
                : ML_BFW_PADDING_SNR_DB;
    }
    const uint8_t source = entry.srcOfColumn[stream];
    const bool hasSource = active && source != kDeadColumn;
    const __half2* sourceChannel = nullptr;
    size_t sourceBase = 0;
    int32_t antennaStride = 0;
    if(hasSource)
    {
        const AdaptLayer& layer = entry.layers[source];
        uint16_t sourcePrg = static_cast<uint16_t>(
            entry.localPrbGroup * layer.prbGroupStride + layer.startPrbGroupOffset);
        const uint16_t absolutePrg = static_cast<uint16_t>(sourcePrg + layer.channelStartPrbGroup);
        const uint16_t endValidPrg = static_cast<uint16_t>(
            layer.startValidPrg + layer.nValidPrg - 1);
        sourcePrg = static_cast<uint16_t>(
            max(layer.startValidPrg, min(absolutePrg, endValidPrg))
            - layer.channelStartPrbGroup);
        sourcePrg = static_cast<uint16_t>(sourcePrg - (sourcePrg == kMaxPrbGroupIndex));
        sourceBase = static_cast<size_t>(sourcePrg) * layer.strides[0]
            + static_cast<size_t>(layer.ueLayerIndex) * layer.strides[2];
        antennaStride = layer.strides[1];
        sourceChannel = layer.channel;
    }
    #pragma unroll
    for(int i = 0; i < NK / 256; ++i)
    {
        const int e = threadIdx.x + i * 256;
        const uint32_t linear = static_cast<uint32_t>(off + e);
        const uint32_t antenna = static_cast<uint32_t>(e) / bucket;
        float2 value{0.0F, 0.0F};
        if(hasSource)
        {
            const size_t sourceIndex = sourceBase + static_cast<size_t>(antenna) * antennaStride;
            value = __half22float2(sourceChannel[sourceIndex]);
        }

        // Exactly the eager-empty sanitize policy selected by enqueue. Captured
        // declared graphs pass false and retain the baseline zero inactive channel.
        if(inactiveInputPolicy == InactiveInputPolicy::Sanitize && !active)
        {
            value = make_float2(antenna == stream ? 1.0f : 0.0f, 0.0f);
            if (antenna == 0 && stream < physNUe)
            {
                snr[static_cast<size_t>(b) * physNUe + stream] = ML_BFW_PADDING_SNR_DB;
            }
        }
        channel[linear] = value;
        values[i] = value;
    }
    // No cross-thread value is consumed before the reduction's first CTA join.

    // Same per-thread stride 256 sum and binary reduction as pgm3::k_frob.
    float acc = 0.0f;
    #pragma unroll
    for(int i = 0; i < NK / 256; ++i)
    {
        const int e = threadIdx.x + i * 256;
        float2 v = values[i];
        if (H16)
        {
            H16[off + e] = __float22half2_rn(v);
        }
        acc += v.x * v.x + v.y * v.y;
    }
    const float fn2 = ml_bfw_1::layers::block_reduce_sum(sh, acc);
    const float inv = rsqrtf(fn2 + 1e-12f);
    if (threadIdx.x == 0)
    {
        Hen[b] = fn2 / static_cast<float>(nAnt);
    }
    // block_reduce_sum retires every fn2 scratch read before this reuse.
    constexpr int LDH = K + 8;
    __half* gramRe = reinterpret_cast<__half*>(scratch);
    __half* gramIm = gramRe + N * LDH;
    #pragma unroll
    for(int i = 0; i < NK / 256; ++i)
    {
        const int e = threadIdx.x + i * 256;
        float2 v = values[i];
        Hn[off + e] = make_float2(v.x * inv, v.y * inv);
        const int gramPos = (e / K) * LDH + e % K;
        gramRe[gramPos] = __float2half(v.x);
        gramIm[gramPos] = __float2half(v.y);
    }
    __syncthreads(); // End reduction scratch and register-value lifetimes.
    input_fusion_detail::inputGramWmma<K, WARPS>(Q, static_cast<int>(batchSize), scratch);
}
#endif // ML_BFW_MODEL_MAX_STREAMS >= 16
#endif // CUPHY_ML_BFW_INPUT_FUSION_CUH_INCLUDED_

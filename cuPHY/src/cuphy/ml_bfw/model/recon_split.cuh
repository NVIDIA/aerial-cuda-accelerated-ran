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

#ifndef CUPHY_ML_BFW_MODEL_RECON_SPLIT_CUH_INCLUDED_
#define CUPHY_ML_BFW_MODEL_RECON_SPLIT_CUH_INCLUDED_

// Split-precision helpers for the rank-two Physics reconstruction V = H^H * inner
// (pg_phys.cu). Kept in a header so the arithmetic can be unit-tested against an
// FP64 reference independently of the fused Physics kernel.

#include <cuda_fp16.h>
#include <mma.h>

namespace ml_bfw_1 {
namespace recon {

/**
 * Rank-two TF32 reconstruction precision policy.
 *
 * V = H^H * inner runs on TF32 tensor cores. H comes from FP16 and is exact in
 * TF32, but inner keeps ~2^-11 relative rounding, which the stage-1 WMMSE chain
 * amplifies 14-19x at 25 dB (rank-2 final-V parity 6-9%, and up to -0.35% MI at
 * K=32). The inner operand is therefore staged in FP32 and split per fragment
 * into hi = tf32(x) and lo = tf32(x - hi), so V = H^H hi + H^H lo is ~FP32
 * accurate (2xTF32: eight MMAs instead of four, no extra shared memory).
 * K=16 also uses this path for two samples per CTA instead of the block-scaled
 * FP16 reconstruction, so multi-cell batches match one-cell accuracy. K=32 at
 * batch >= 256 keeps the FP16 route, which splits its operand the same way
 * (2xFP16, see recon_cmma_fp16); rerouting it to TF32 would cost +8-10%.
 * Measured cost: K=16 0% at B136, +2.5-5.5% at B264-B812; K=32 +1.1% at B136,
 * +3.1-3.6% at B200-B255, 0% at batch >= 256.
 */
template <int K>
inline constexpr bool kReconSplitTf32 = (K == 16 || K == 32);

/**
 * 2xFP16 reconstruction for the large-batch FP16 route (K=32, two samples per CTA).
 *
 * The block-scaled FP16 inner operand keeps ~2^-11 relative rounding, which the
 * stage-1 WMMSE chain amplifies at high SNR: measured -0.24..-0.44% MI at 11x2..16x2
 * for 3/6 cells at 25 dB. The operand is therefore split into hi = fp16(x) and
 * lo = fp16(x - hi) planes and both products are accumulated in FP32 (eight FP16
 * MMAs per k-tile instead of four). H is FP16-origin and exact. Measured: MI delta
 * within +/-0.05%, 9x2 3-cell final V 7.1% -> 0.9%; +2.2-2.5% at B264-B408 and
 * +1.6-1.8% at B812. Shared memory is unchanged (see wood_recon_wmma_fp16): adding
 * a separate lo buffer dropped residency 3 -> 2 CTA/SM and cost +21%.
 */
template <class FA, class FB, class ACC>
__device__ __forceinline__ void recon_cmma_fp16(ACC& rr, ACC& ii, ACC& ri, ACC& ir,
                                                const FA& hr, const FA& hi, const FB& zr, const FB& zi) {
    using nvcuda::wmma::mma_sync;
    mma_sync(rr, hr, zr, rr); mma_sync(ii, hi, zi, ii);
    mma_sync(ri, hr, zi, ri); mma_sync(ir, hi, zr, ir);
}

/** Stage one inner element: raw FP32 when the MMA splits it, else rounded TF32. */
template <bool Split>
__device__ __forceinline__ float recon_inner_tf32(float x) {
    if constexpr (Split)
    {
        return x;
    }
    else
    {
        return nvcuda::wmma::__float_to_tf32(x);
    }
}

/**
 * Accumulate one complex TF32 product tile pair (H fragments times inner fragments).
 * With Split the raw FP32 inner fragments are split into hi/lo TF32 parts in
 * registers; the lo products are accumulated first so they are not absorbed.
 */
template <bool Split, class FA, class FB, class ACC>
__device__ __forceinline__ void recon_cmma_tf32(ACC& rr, ACC& ii, ACC& ri, ACC& ir,
                                                const FA& hr, const FA& hi, FB& zr, FB& zi) {
    using nvcuda::wmma::mma_sync;
    if constexpr (Split) {
        FB zrl, zil;
#pragma unroll
        for (int i = 0; i < zr.num_elements; ++i) {
            const float xr = zr.x[i], xi = zi.x[i];
            const float xrHi = nvcuda::wmma::__float_to_tf32(xr);
            const float xiHi = nvcuda::wmma::__float_to_tf32(xi);
            zr.x[i] = xrHi; zrl.x[i] = nvcuda::wmma::__float_to_tf32(xr - xrHi);
            zi.x[i] = xiHi; zil.x[i] = nvcuda::wmma::__float_to_tf32(xi - xiHi);
        }
        mma_sync(rr, hr, zrl, rr); mma_sync(ii, hi, zil, ii);
        mma_sync(ri, hr, zil, ri); mma_sync(ir, hi, zrl, ir);
    }
    mma_sync(rr, hr, zr, rr); mma_sync(ii, hi, zi, ii);
    mma_sync(ri, hr, zi, ri); mma_sync(ir, hi, zr, ir);
}
/**
 * Split one FP32 value into FP16 hi and lo terms for the 2xFP16 route.
 * @param[in] x Value to split (already block-scaled by the caller).
 * @param[out] hi fp16(x).
 * @param[out] lo fp16(x - hi), the rounding residual of hi.
 */
__device__ __forceinline__ void recon_split_fp16(float x, __half& hi, __half& lo) {
    hi = __float2half_rn(x);
    lo = __float2half_rn(x - __half2float(hi));
}

/**
 * Split two FP32 values into packed FP16 hi and lo terms for the 2xFP16 route.
 * @param[in] x0,x1 Values to split (already block-scaled by the caller).
 * @param[out] hi Packed fp16(x0), fp16(x1).
 * @param[out] lo Packed rounding residuals of hi.
 */
__device__ __forceinline__ void recon_split_fp16(float x0, float x1, __half2& hi, __half2& lo) {
    hi = __floats2half2_rn(x0, x1);
    const float2 h = __half22float2(hi);
    lo = __floats2half2_rn(x0 - h.x, x1 - h.y);
}

}  // namespace recon
}  // namespace ml_bfw_1

#endif  // CUPHY_ML_BFW_MODEL_RECON_SPLIT_CUH_INCLUDED_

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

#ifndef CUPHY_ML_BFW_MODEL_BLOCK_REDUCE_CUH_INCLUDED_
#define CUPHY_ML_BFW_MODEL_BLOCK_REDUCE_CUH_INCLUDED_

#include <cuda_runtime.h>

namespace ml_bfw_1 {
namespace layers {

/**
 * Sum one FP32 partial per thread using the original descending binary tree.
 * Cross-warp levels use CTA barriers; the last five levels use warp barriers.
 * @param[in,out] red Borrowed CTA-shared scratch with blockDim.x float entries.
 * Scratch must not alias any other live buffer accessed by this CTA.
 * @param[in] val This thread's partial, accumulated in the caller's original order.
 * @return The same sum in every CTA thread; red[0] also contains the sum.
 * @pre Every thread participates in a one-dimensional block whose size is a
 * power of two and at least 32. No earlier scratch user remains live.
 * @post The final CTA barrier retires all result reads, so scratch may be reused.
 */
__device__ __forceinline__ float block_reduce_sum(float* red, float val) {
    const int t = threadIdx.x;
    red[t] = val;
    __syncthreads();
    for (int s = blockDim.x >> 1; s >= 32; s >>= 1) {   // cross-warp: CTA barrier
        if (t < s)
        {
            red[t] += red[t + s];
        }
        __syncthreads();
    }
    if (t < 32) {                                        // tail lives in warp 0 only
        for (int s = 16; s > 0; s >>= 1) {
            if (t < s)
            {
                red[t] += red[t + s];
            }
            __syncwarp();
        }
    }
    __syncthreads();                                     // publish red[0] to all warps
    const float r = red[0];
    __syncthreads();
    return r;
}

} // namespace layers
} // namespace ml_bfw_1
#endif // CUPHY_ML_BFW_MODEL_BLOCK_REDUCE_CUH_INCLUDED_

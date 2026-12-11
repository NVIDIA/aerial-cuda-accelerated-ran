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

#ifndef CUPHY_ML_BFW_INPUT_SNR_SCALE_CUH_INCLUDED_
#define CUPHY_ML_BFW_INPUT_SNR_SCALE_CUH_INCLUDED_

// Per-UE SNR saturation and the input SNR rescale. Self-contained so a test can
// launch the production kernel directly; the kernel has internal linkage, so
// every including translation unit gets its own copy.

#include "ml_bfw_model.h"
#include "ml_bfw_pack_internal.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace ml_bfw {

/**
 * Saturate a reported per-UE SNR to the model's operating range.
 * @param[in] reportedDb Finite reported SNR in dB.
 * @return The SNR in [ML_BFW_SNR_MIN_DB, ML_BFW_SNR_MAX_DB] the model sees.
 */
__host__ __device__ inline float saturateModelSnrDb(float reportedDb)
{
    return fminf(ML_BFW_SNR_MAX_DB, fmaxf(ML_BFW_SNR_MIN_DB, reportedDb));
}

/**
 * Rescale each UE's channel columns to mean |h|^2 = 10^(snr_db / 10) per element.
 *
 * snr_db is the model's per-UE SNR, i.e. the reported ue_snr_db after
 * adaptSrsToModelKernel saturated it to [ML_BFW_SNR_MIN_DB, ML_BFW_SNR_MAX_DB]:
 * an out-of-range report rescales to the nearest bound, not to the report.
 *
 * The checkpoint was trained with noise = 1 and the SNR carried by the channel
 * amplitude: rZF, WMMSE aux and the Woodbury regularizer all read the raw
 * channel against that unit noise. An SRS estimate arrives in receive-amplitude
 * units instead, so this puts it on the trained scale using the same per-UE SNR
 * the body is conditioned on. One CTA per sample, in place, inactive entries
 * untouched.
 *
 * @param[in] entries Per-sample binding descriptors (column and rank maps).
 * @param[in,out] channel Adapted channel [B][kAntennas][bucket].
 * @param[in] snr Per-UE SNR in dB [B][physNUe], already saturated by adaptation.
 * @param[in] batchSize Samples in the region.
 * @param[in] bucket Stream stride of the region's operating point.
 * @param[in] physNUe UE stride of the SNR buffer.
 */
static __global__ void __launch_bounds__(256) scaleChannelToSnrKernel(const AdaptEntry* entries,
                                                                    float2* channel,
                                                                    const float* snr,
                                                                    uint32_t batchSize,
                                                                    uint32_t bucket,
                                                                    uint32_t physNUe)
{
    constexpr uint32_t kAntennas = ML_BFW_MODEL_GNB_ANT;
    const uint32_t b = blockIdx.x;
    if(b >= batchSize)
    {
        return;
    }
    const AdaptEntry& entry = entries[b];
    if(!entry.active) // uniform whole-CTA guard
    {
        return;
    }
    __shared__ float colEnergy[ML_BFW_MODEL_MAX_STREAMS];
    __shared__ float colScale[ML_BFW_MODEL_MAX_STREAMS];
    __shared__ uint8_t colUe[ML_BFW_MODEL_MAX_STREAMS];
    float2* const h = channel + static_cast<size_t>(b) * kAntennas * bucket;
    const uint32_t t = threadIdx.x;
    if(t < bucket)
    {
        float energy = 0.0F;
        uint8_t ue = kDeadColumn;
        const uint8_t source = entry.srcOfColumn[t];
        if(source != kDeadColumn)
        {
            for(uint32_t a = 0; a < kAntennas; ++a)
            {
                const float2 v = h[a * bucket + t];
                energy += v.x * v.x + v.y * v.y;
            }
            // Caller layers are UE-major and dense, so the UE is the rank prefix
            // the source layer falls in; bind() tabulates that prefix in offsets.
            for(uint32_t u = 0; u < entry.nUe; ++u)
            {
                if(static_cast<int>(source) < entry.offsets[u + 1])
                {
                    ue = static_cast<uint8_t>(u);
                    break;
                }
            }
        }
        colEnergy[t] = energy;
        colUe[t] = ue;
    }
    __syncthreads();
    if(t < bucket)
    {
        float scale = 1.0F;
        const uint8_t ue = colUe[t];
        if(ue != kDeadColumn)
        {
            float energy = 0.0F;
            uint32_t live = 0;
            for(uint32_t c = 0; c < bucket; ++c)
            {
                if(colUe[c] == ue)
                {
                    energy += colEnergy[c];
                    ++live;
                }
            }
            const float snrLinear = expf(0.2302585093F * snr[static_cast<size_t>(b) * physNUe + ue]);
            const float target = snrLinear * static_cast<float>(kAntennas * live);
            scale = energy > 1.0e-30F ? sqrtf(target / energy) : 1.0F;
        }
        colScale[t] = scale;
    }
    __syncthreads();
    for(uint32_t e = t; e < kAntennas * bucket; e += blockDim.x)
    {
        const float scale = colScale[e % bucket];
        h[e].x *= scale;
        h[e].y *= scale;
    }
}

} // namespace ml_bfw

#endif // CUPHY_ML_BFW_INPUT_SNR_SCALE_CUH_INCLUDED_

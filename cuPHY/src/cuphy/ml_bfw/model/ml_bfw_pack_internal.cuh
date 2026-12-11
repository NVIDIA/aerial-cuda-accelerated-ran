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

#ifndef CUPHY_ML_BFW_PACK_INTERNAL_CUH_INCLUDED_
#define CUPHY_ML_BFW_PACK_INTERNAL_CUH_INCLUDED_
#include "ml_bfw_model.h"
#include "ml_bfw_pack_layout.cuh"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstddef>
#include <cstdint>

namespace ml_bfw {
struct AdaptLayer final {
    const __half2* channel;
    int32_t strides[3];
    uint16_t startPrbGroupOffset;
    uint16_t prbGroupStride;
    uint16_t channelStartPrbGroup;
    uint16_t startValidPrg;
    uint16_t nValidPrg;
    uint8_t ueLayerIndex;
};

/**
 * Where a UE's live streams sit inside its padded block, both ways round.
 *
 * The two kernels that cross the boundary between the caller's layer numbering
 * and the model's bucket layout need opposite directions of the same map, and
 * both need it per entry because the layout rank is the point's while the true
 * rank is the group's.
 *
 * `srcOfColumn[c]` is the caller layer that bucket column c gathers, or
 * kDeadColumn when the column is padding. `columnOfLayer[l]` is where caller
 * layer l ended up. When the layout rank equals the true rank -- every rank 1, 2
 * and 4 topology -- both are the identity over the live range, so the kernels
 * compute exactly what they computed before the map existed.
 */
inline constexpr uint8_t kDeadColumn = 0xFFU;

struct AdaptEntry final {
    AdaptLayer layers[ML_BFW_MODEL_MAX_STREAMS];
    float snrDb[ML_BFW_MODEL_MAX_UES];
    uint8_t srcOfColumn[ML_BFW_MODEL_MAX_STREAMS];
    uint8_t columnOfLayer[ML_BFW_MODEL_MAX_STREAMS];
    // Live slots inside each UE's block, for EVERY canvas UE rather than just
    // the ones this group carries: body::maskDeadLanes reads it strided out of
    // this array and covers the whole canvas, so the slots above `nUe` are
    // filled with the block width, which the mask reads as "nothing to clear".
    uint8_t ueRank[ML_BFW_MODEL_MAX_UES];
    // Per-sample prefix row used by offsets-driven body/aux/physics. Padded UE
    // rows repeat the terminal true-stream offset, encoding rank zero.
    int offsets[(ML_BFW_MODEL_MAX_UES + 1)];
    // This sample's TRUE stream count, as one byte, so the universal rZF can read
    // it strided out of this array. A duplicate of `streams` below and kept in
    // step with it by bind(); the duplication buys a one-byte stride-read where
    // reading the uint32 would depend on the host's byte order.
    uint8_t kTrue;
    // Tokens of the body's canvas this sample's UEs occupy, nUe * kTokensPerUe.
    // Read strided out of this array by the two masked body kernels, which is
    // what lets one launch cover samples of different UE counts. A region uniform
    // in nUe passes the same number as a scalar and never reads it.
    uint8_t nAct;
    uint8_t* output;
    uint32_t active;
    uint32_t streams;
    uint32_t nUe;
    uint32_t nPrbGroups;
    uint32_t localPrbGroup;
    uint32_t normalizationSelector;
    uint32_t compressionBitwidth;
    float beta;
    int32_t beamIdBase;
};
static_assert(offsetof(AdaptEntry, offsets) % alignof(int) == 0,
              "AdaptEntry offsets must be naturally aligned for device int loads");
template <int BucketK>
struct PackShared final {
    __align__(16) float2 weights[(ML_BFW_MODEL_GNB_ANT + 1) * BucketK];
    float layerScale[BucketK];
    float antennaEnergy[ML_BFW_MODEL_GNB_ANT];
    float reduction[256];
    float outputScale;
};

static_assert(sizeof(PackShared<16>) == 9680, "K16 pack scratch differs");
static_assert(sizeof(PackShared<32>) == 18064, "K32 pack scratch differs");
template <int BucketK, int Threads, bool FullBucket = false>
__device__ void stagePackVirtual256(const AdaptEntry& entry,
                          const float2* weights,
                          uint32_t b,
                          PackShared<BucketK>& shared,
                          uint32_t tid)
{
    const uint32_t activeStreams = FullBucket ? BucketK : entry.streams;
    float2* const sharedWeights = shared.weights;
    float* const layerScale = shared.layerScale;
    float* const antennaEnergy = shared.antennaEnergy;
    float* const reduction = shared.reduction;
    float& outputScale = shared.outputScale;

    // Staged by CALLER layer, gathered from the layer's bucket column. The two
    // differ only when the layout rank is wider than the topology's own, and
    // then the live columns are not a prefix: 4 UEs at rank 3 live at columns
    // 0,1,2, 4,5,6, 8,9,10, 12,13,14 of a 16-wide bucket. Compacting them here
    // is what lets the compressor keep reading the first ActiveStreams rows,
    // which is the one thing about it that must not change -- the width it
    // stores is the width the caller's coefficient buffer was sized by.
    //
    // columnOfLayer is the identity for every rank 1, 2 and 4 topology, padding
    // included, so this is the same gather it always was on those.
    for(uint32_t i = tid; i < ML_BFW_MODEL_GNB_ANT * BucketK; i += Threads)
    {
        // Adjacent lanes gather adjacent columns of the antenna-major V row.
        // Only the staging traversal changes; shared layer/antenna ownership,
        // every value, and the subsequent 256-logical-thread reduction stay fixed.
        const uint32_t antenna = i / BucketK;
        const uint32_t layer = i % BucketK;
        const uint32_t stream = entry.columnOfLayer[layer];
        sharedWeights[layer * (ML_BFW_MODEL_GNB_ANT + 1) + antenna] =
            weights[static_cast<size_t>(b) * ML_BFW_MODEL_GNB_ANT * BucketK
                    + static_cast<size_t>(antenna) * BucketK + stream];
    }
    __syncthreads();

    if(entry.normalizationSelector == 0)
    {
        // Each physical thread evaluates several BASELINE logical threads.
        // Keep the baseline stride and each partial's accumulation order.
        for(uint32_t logical = tid; logical < 256; logical += Threads)
        {
            float energy = 0.0F;
            for(uint32_t i = logical; i < activeStreams * ML_BFW_MODEL_GNB_ANT; i += 256)
            {
                const uint32_t stream = i / ML_BFW_MODEL_GNB_ANT;
                const uint32_t antenna = i - stream * ML_BFW_MODEL_GNB_ANT;
                const float2 value = sharedWeights[stream * (ML_BFW_MODEL_GNB_ANT + 1) + antenna];
                energy += value.x * value.x + value.y * value.y;
            }
            reduction[logical] = energy;
        }
        __syncthreads();
        if constexpr(Threads == 128)
        {
            // Preserve all 256 logical partials and their ordered addition tree.
            // After the first two levels, warp 0 owns the final six levels;
            // shuffles publish those operands without six whole-CTA barriers.
            for(uint32_t width = 128; width >= 64; width /= 2)
            {
                if (tid < width)
                {
                    reduction[tid] += reduction[tid + width];
                }
                __syncthreads();
            }
            if(tid < 32)
            {
                float energy = reduction[tid] + reduction[tid + 32];
                #pragma unroll
                for(uint32_t width = 16; width != 0; width /= 2)
                {
                    const float other = __shfl_down_sync(0xffffffffU, energy, width);
                    if (tid < width)
                    {
                        energy += other;
                    }
                }
                if (tid == 0)
                {
                    outputScale = rsqrtf(fmaxf(energy, 1.0e-20F));
                }
            }
        }
        else
        {
            for(uint32_t width = 128; width != 0; width /= 2)
            {
                for (uint32_t logical = tid; logical < width; logical += Threads)
                {
                    reduction[logical] += reduction[logical + width];
                }
                __syncthreads();
            }
            if (tid == 0)
            {
                outputScale = rsqrtf(fmaxf(reduction[0], 1.0e-20F));
            }
        }
    }
    else
    {
        if(tid < activeStreams)
        {
            float energy = 0.0F;
            for(uint32_t antenna = 0; antenna < ML_BFW_MODEL_GNB_ANT; ++antenna)
            {
                const float2 value = sharedWeights[tid * (ML_BFW_MODEL_GNB_ANT + 1) + antenna];
                energy += value.x * value.x + value.y * value.y;
            }
            layerScale[tid] = rsqrtf(fmaxf(energy, 1.0e-20F));
        }
        __syncthreads();

        if(tid < ML_BFW_MODEL_GNB_ANT)
        {
            float energy = 0.0F;
            for(uint32_t stream = 0; stream < activeStreams; ++stream)
            {
                float2& value = sharedWeights[stream * (ML_BFW_MODEL_GNB_ANT + 1) + tid];
                value.x *= layerScale[stream];
                value.y *= layerScale[stream];
                energy += value.x * value.x + value.y * value.y;
            }
            antennaEnergy[tid] = energy;
        }
        __syncthreads();
        if(tid == 0)
        {
            float maxEnergy = antennaEnergy[0];
            for(uint32_t antenna = 1; antenna < ML_BFW_MODEL_GNB_ANT; ++antenna)
            {
                maxEnergy = fmaxf(maxEnergy, antennaEnergy[antenna]);
            }
            outputScale = rsqrtf(fmaxf(maxEnergy, 1.0e-20F));
        }
    }
    __syncthreads();
}

template <int ActiveStreams, int Threads>
__device__ void packModelEntryPhysical(const AdaptEntry& entry,
                               float2* sharedWeights,
                               const float scale,
                               const uint32_t tid)
{
    constexpr int kSharedLeadingDimension = ML_BFW_MODEL_GNB_ANT + 1;
    const int32_t bytesPerBundle = 2 * ML_BFW_MODEL_GNB_ANT / 8 * 9 + 1
        + 2 * (entry.beamIdBase >= 0);
    uint8_t* output = entry.output + entry.localPrbGroup * bytesPerBundle;
    // ActiveStreams, not the bucket, is the compressor's N_LAYERS. That is the
    // whole of what sub-bucket support needs here, and it needs no change to the
    // shared compressor: N_LAYERS is only the width read, scaled and stored,
    // while the per-layer stride through the staging array is SM_LDIM, which
    // stays at the bucket's. So a shorter N_LAYERS reads the first ActiveStreams
    // layers out of a bucket-wide __shared__ array and stores exactly the width
    // the caller's coefficient buffer was sized by. Passing the bucket instead is
    // what packed a full bucket of layers into a shorter buffer, and is why
    // sub-bucket topologies used to be refused outright.
    pack_detail::bfw_scale_compress_blockFP_indexed<float2,
                               kSharedLeadingDimension,
                               ML_BFW_MODEL_GNB_ANT,
                               ActiveStreams,
                               137,
                               Threads>(sharedWeights,
                                              output,
                                              entry.beta * scale,
                                              static_cast<uint8_t>(entry.compressionBitwidth),
                                              entry.beamIdBase,
                                              static_cast<int32_t>(tid),
                                              static_cast<int32_t>(entry.nPrbGroups), entry.localPrbGroup);
}

template <int BucketK, int Threads, int Width = 1>
__device__ void packEntryPhysical(const AdaptEntry& entry, PackShared<BucketK>& shared,
                                 uint32_t tid)
{
    if constexpr (Width <= BucketK)
    {
        if (entry.streams == Width)
        {
            packModelEntryPhysical<Width, Threads>(entry, shared.weights, shared.outputScale, tid);
        }
        else
        {
            packEntryPhysical<BucketK, Threads, Width + 1>(entry, shared, tid);
        }
    }
}

// Called only for a CTA-uniform valid sample after the final normalized V stores.
// Physics no longer uses its scratch after this point; all threads publish those
// stores before changing the active member of the shared-memory scratch union.
template <int BucketK, int Threads>
__device__ __forceinline__ void finishWeightsAndPack(const AdaptEntry* entries, float2* weights,
                                    uint32_t b, PackShared<BucketK>& shared, uint32_t tid)
{
    static_assert(Threads >= 64 && Threads <= 256 && 256 % Threads == 0);
    static_assert(ML_BFW_MODEL_GNB_ANT == 64);
    __syncthreads();
    const AdaptEntry& entry = entries[b];
    if(!entry.active)
    {
        for (uint32_t i = tid; i < ML_BFW_MODEL_GNB_ANT * BucketK; i += Threads)
        {
            weights[static_cast<size_t>(b) * ML_BFW_MODEL_GNB_ANT * BucketK + i] =
                make_float2(0.0F, 0.0F);
        }
        return; // Uniform across the CTA; inactive descriptors have no output.
    }
    // Full-bucket samples use compile-time loop bounds and direct pack dispatch.
    // Partial/mixed descriptors retain the same generic producer and mapping.
    if(entry.streams == BucketK)
    {
        stagePackVirtual256<BucketK, Threads, true>(entry, weights, b, shared, tid);
        packModelEntryPhysical<BucketK, Threads>(
            entry, shared.weights, shared.outputScale, tid);
    }
    else
    {
        stagePackVirtual256<BucketK, Threads>(entry, weights, b, shared, tid);
        packEntryPhysical<BucketK, Threads>(entry, shared, tid);
    }
}


} // namespace ml_bfw
#endif // CUPHY_ML_BFW_PACK_INTERNAL_CUH_INCLUDED_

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

#ifndef CUPHY_ML_BFW_PACK_LAYOUT_CUH_INCLUDED_
#define CUPHY_ML_BFW_PACK_LAYOUT_CUH_INCLUDED_
#include <cstdint>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include "compression_decompression/bfw_packing.cuh"

// Standalone pack correctness only. No Physics fusion or scheduling changes.
namespace ml_bfw {
namespace pack_detail {

namespace cg = cooperative_groups;

// The public MLBF contract accepts only BFP9. Keep the original nine payload
// stores and pass header presence explicitly: a valid uint16 beam ID with bit
// 15 set must not move the IQ payload two bytes earlier.
__device__ inline void packPrbBfp9ExplicitHeader(
    uint8_t* sm, int32_t tx_prb, const int32_t vi[4], const int32_t vq[4],
    int32_t compParam, bool beamIdPresent)
{
    const int offset = tx_prb * 9 + (beamIdPresent ? 2 : 0);
    if(tx_prb == 0)
    {
        sm[0] = static_cast<uint8_t>(compParam);
        if(beamIdPresent)
        {
            sm[2] = static_cast<uint8_t>(compParam >> 8);
            sm[1] = static_cast<uint8_t>(compParam >> 16);
        }
    }
    sm[offset + 1] = static_cast<uint8_t>(vi[0] >> 1);
    sm[offset + 2] = static_cast<uint8_t>((vi[0] << 7) | ((vq[0] >> 2) & 0x7f));
    sm[offset + 3] = static_cast<uint8_t>((vq[0] << 6) | ((vi[1] >> 3) & 0x3f));
    sm[offset + 4] = static_cast<uint8_t>((vi[1] << 5) | ((vq[1] >> 4) & 0x1f));
    sm[offset + 5] = static_cast<uint8_t>((vq[1] << 4) | ((vi[2] >> 5) & 0x0f));
    sm[offset + 6] = static_cast<uint8_t>((vi[2] << 3) | ((vq[2] >> 6) & 0x07));
    sm[offset + 7] = static_cast<uint8_t>((vq[2] << 2) | ((vi[3] >> 7) & 0x03));
    sm[offset + 8] = static_cast<uint8_t>((vi[3] << 1) | ((vq[3] >> 8) & 0x01));
    sm[offset + 9] = static_cast<uint8_t>(vq[3]);
}
template <typename TComplex, int SM_LDIM, int N_ANT, int N_LAYERS, int MAX_PRBG_PER_LAYER, int N_THREADS>
__device__ inline void bfw_scale_compress_blockFP_indexed(
    TComplex* smem,                                     // Shared memory input pointer for the antennas
    uint8_t* __restrict__ output,                       // Output pointer for the first antenna
    float   beta,                                       // Scaling factor
    uint8_t compbits,                                   // Number of bits. If >= 16, pass-through uncompressed
    int32_t beamIdBase,                                 // Original descriptor base; negative disables header
    int32_t tid,                                        // 1D thread rank
    int32_t ngrps,                                      // Number of PRB groups
    uint32_t localPrbGroup)                             // Group-local PRG, independent of launch/subset index
{
    static_assert(N_THREADS % 32 == 0);
    static_assert(N_ANT == 4 || N_ANT == 8 || N_ANT == 16 || N_ANT == 32 || N_ANT == 64);

    // Special debug mode to write uncompressed scaled FP values.
    if(compbits == 32)
    {
        // In this mode, each thread processes one antenna, fully coalesced.
        static_assert(N_THREADS % N_ANT == 0);
        int           prb_id         = tid / N_ANT;
        int           ant_id         = tid % N_ANT;
        constexpr int layers_per_cta = N_THREADS / N_ANT;
        TComplex*     output_ptr     = reinterpret_cast<TComplex*>(output);
        // Loop on all the layers
        for(int prb_loop = 0; prb_loop < N_LAYERS; prb_loop += layers_per_cta)
        {
            int cur_prb = prb_loop + prb_id;
            if(N_LAYERS % layers_per_cta == 0 || cur_prb < N_LAYERS)
            {
                int output_index = cur_prb * ngrps * N_ANT + ant_id;
                // Scale and transpose from (ANT, LAYERS, PRB_GRP) -> (ANT, PRB_GRP, LAYERS)
                TComplex v = smem[cur_prb * SM_LDIM + ant_id];
                v.x *= beta;
                v.y *= beta;
                output_ptr[output_index] = v;
            }
        }
        return;
    }

    // Each thread works on 4 IQ pairs
    constexpr int32_t threads_per_prb = N_ANT / 4;
    constexpr int32_t prbs_per_cta    = N_THREADS / threads_per_prb;

    // Split the block into sub-warp partitions working on the same PRB
    auto tile_prb = cg::tiled_partition<threads_per_prb>(cg::this_thread_block());
    int  tx_prb   = tile_prb.thread_rank();
    int  ty_prb   = tile_prb.meta_group_rank();

    // Loop on all the PRBs, using all the threads
    for(int prb_loop = 0; prb_loop < N_LAYERS; prb_loop += prbs_per_cta)
    {
        // Load 4 consecutive IQ pairs per thread, scale and convert to 32-bit integers
        int vi[4]{}, vq[4]{};
        if(prb_loop + ty_prb < N_LAYERS)
        {
            for(int i = 0; i < 4; i++)
            {
                TComplex v = smem[(prb_loop + ty_prb) * SM_LDIM + 4 * tx_prb + i];

                vi[i] = static_cast<int>(static_cast<float>(v.x) * beta);
                vq[i] = static_cast<int>(static_cast<float>(v.y) * beta);
            }
        }

        int32_t shift = 0;

        if(compbits < 16) // Compression
        {
            // Min / max of all the local values
            int vmin = min(min(min(vi[0], vq[0]), min(vi[1], vq[1])),
                           min(min(vi[2], vq[2]), min(vi[3], vq[3])));
            int vmax = max(max(max(vi[0], vq[0]), max(vi[1], vq[1])),
                           max(max(vi[2], vq[2]), max(vi[3], vq[3])));

            // Absolute max across all the PRB
            vmax = max(vmax, abs(vmin) - 1);
            vmax = cg::reduce(tile_prb, vmax, cg::greater<int>());

            // Find the right shift so that the max value will fit in (compbits-1) bits
            // __clz return type changed in CUDA 13.2+ from signed to unsigned for ARM64 systems, thus the explicit cast
            shift = max(0, 33 - static_cast<int>(__clz(vmax)) - compbits); // shift is between 0 and 15 = 4 bits

            // Shift all the values to remove the exponent
            for(int i = 0; i < 4; i++)
            {
                vi[i] >>= shift;
                vq[i] >>= shift;
            }
            if(beamIdBase >= 0){
                const uint32_t beamId = (static_cast<uint32_t>(beamIdBase)
                    + static_cast<uint32_t>(prb_loop + ty_prb) * MAX_PRBG_PER_LAYER
                    + localPrbGroup) & 0xffffu;
                shift |= static_cast<int32_t>(beamId << 8);
            } else {
                shift |= 0x00FFFF00; // TODO: clean this up
            }
        }

        // The shared memory is used to stage the packed compressed data, it is used
        // in-place, so each PRB is written at the same offset as when uncompressed.
        tile_prb.sync();

        uint8_t* prb_u8 = reinterpret_cast<uint8_t*>(smem + (prb_loop + ty_prb) * SM_LDIM);
        if(prb_loop + ty_prb < N_LAYERS)
        {
            if (compbits == 9)
            {
                packPrbBfp9ExplicitHeader(prb_u8, tx_prb, vi, vq, shift, beamIdBase >= 0);
            }
            else
            {
                packPRB(prb_u8, tx_prb, vi, vq, shift, compbits);
            }
        }

        // Now work at the warp level
        // Each warp will transpose and write all the PRBs that it has produced
        auto tile32 = cg::tiled_partition<32>(cg::this_thread_block());
        tile32.sync(); // Publish all packed PRBs before this warp gathers their bytes.
        auto tx     = tile32.thread_rank();
        auto ty     = tile32.meta_group_rank();

        constexpr int prbs_per_warp = 32 * 4 / N_ANT; // 32 threads x 4 antennas per thread

        // Number of bytes for one compressed PRB
        int32_t compbytes = (compbits == 16) ? N_ANT * 4 : 2 * N_ANT / 8 * compbits + 1;
        compbytes += 2*(beamIdBase>=0); // Original descriptor owns both inner and outer stride

        // Loop on all the PRBs produced by the warp
        for(int i = 0; i < prbs_per_warp; i++)
        {
            int iprb = prb_loop + ty * prbs_per_warp + i;
            if(iprb < N_LAYERS)
            {
                // Transpose to an output (N_ANT, ngrps, N_LAYERS)
                uint8_t* compVals = reinterpret_cast<uint8_t*>(smem + iprb * SM_LDIM);
                uint32_t out_offset = iprb * ngrps * compbytes;

                // Copy compressed bytes to global memory
                for (int b = tx; b < compbytes; b += 32) {
                    output[out_offset + b] = compVals[b];
                }
            }
        }
    }
}

} // namespace pack_detail
} // namespace ml_bfw
#endif

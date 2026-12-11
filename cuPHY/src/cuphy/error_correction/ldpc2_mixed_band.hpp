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

#ifndef LDPC2_MIXED_BAND_HPP_INCLUDED_
#define LDPC2_MIXED_BAND_HPP_INCLUDED_

#include <algorithm>
#include <array>
#include <limits>
#include "ldpc2_mixed.hpp"
#include "ldpc2_desc.cuh"

namespace ldpc2
{
// Validate the complete batch before deriving launch maxima or TB boundaries.
template <int BG = 1, class MixedConfig, class SharedBytes>
[[nodiscard]] inline cuphyStatus_t prepare_mixed_band(cuphyLDPCDecoder_t decoder,
                                       MixedConfig& mixed,
                                       int algo, int min_p, int max_p,
                                       bool mixed_z, SharedBytes shared_bytes, int min_z = 32, int max_z = 384)
{
    auto& lc = mixed.launch;
    auto& d = lc.decode_desc;
    lc.kernel_node_params_driver = {};
    if(!decoder || d.num_tbs <= 0 || d.num_tbs > CUPHY_LDPC_DECODE_DESC_MAX_TB)
        return CUPHY_STATUS_INVALID_ARGUMENT;
    if(d.config.algo != algo || d.config.BG != BG || (BG == 1 ? d.config.Kb != 22 :
           d.config.Kb != 6 && d.config.Kb != 8 && d.config.Kb != 9 && d.config.Kb != 10) ||
       d.config.llr_type != CUPHY_R_16F || d.config.max_iterations <= 0 ||
       (d.config.flags & ~CUPHY_LDPC_DECODE_CHOOSE_THROUGHPUT) || d.interm_results)
        return CUPHY_STATUS_UNSUPPORTED_CONFIG;
    int pmax = min_p, zmax = min_z, distinct = 0;
    unsigned smem = 0;
    std::array<int, mixed_lifting_capacity> zs{};
    for(int tb = 0; tb < d.num_tbs; ++tb)
    {
        const int p = d.tb_config[tb].num_parity_nodes, z = d.tb_config[tb].Z;
        if(p < min_p || p > max_p || z < min_z || z > max_z ||
           !(min_z < 32 ? get_adj_BG_desc_small<__half2, BG>(z) : get_adj_BG_desc<__half2, BG>(z)) || (!mixed_z && z != d.tb_config[0].Z))
            return CUPHY_STATUS_UNSUPPORTED_CONFIG;
        const auto& in = d.llr_input[tb];
        const auto& out = d.tb_output[tb];
        if(!in.addr || !out.addr || in.num_codewords <= 0 || in.num_codewords >= (1 << 26) ||
           out.num_codewords != in.num_codewords ||
           (reinterpret_cast<uintptr_t>(in.addr) & (alignof(uint2) - 1)) ||
           (reinterpret_cast<uintptr_t>(out.addr) & (alignof(uint32_t) - 1)) ||
           in.stride_elements % 4 || in.stride_elements < ((BG == 1 ? 22 : 10) + p) * z ||
           out.stride_words < (d.config.Kb * z + 31) / 32 ||
           static_cast<int64_t>(in.stride_elements) * in.num_codewords * sizeof(__half) > std::numeric_limits<int>::max() ||
           static_cast<int64_t>(out.stride_words) * out.num_codewords > std::numeric_limits<int>::max())
            return CUPHY_STATUS_INVALID_ARGUMENT;
        int slot = 0;
        while(slot < distinct && zs[slot] != z) ++slot;
        if(slot == distinct)
        {
            if(distinct == mixed_lifting_capacity) return CUPHY_STATUS_UNSUPPORTED_CONFIG;
            zs[slot] = z;
            mixed.parameters.bg[slot] = *(min_z < 32 ? get_adj_BG_desc_small<__half2, BG>(z) : get_adj_BG_desc<__half2, BG>(z));
            ++distinct;
        }
        mixed.parameters.bg_index[tb] = static_cast<int16_t>(slot);
        pmax = std::max(pmax, p);
        zmax = std::max(zmax, z);
        // Reserve the largest actual TB image; occupancy depends on the kernel and GPU.
        smem = std::max(smem, static_cast<unsigned>(shared_bytes(p, z)));
    }
    d.config.num_parity_nodes = static_cast<int16_t>(pmax);
    d.config.Z = static_cast<int16_t>(zmax);
    const auto status = cuphyErrorCorrectionLDPCDecodeGetLaunchDescriptor(decoder, &lc);
    if(status != CUPHY_STATUS_SUCCESS) return status;
    lc.kernel_node_params_driver.sharedMemBytes = smem;
    if(min_z < 32)
    {
        int end = 0, threads = 0;
        for(int tb = 0; tb < d.num_tbs; ++tb)
        {
            const int z = d.tb_config[tb].Z, pairs = 32 / z, count = d.llr_input[tb].num_codewords;
            d.llr_output[tb].addr = nullptr;
            d.llr_output[tb].stride_elements = end;
            end += (count + mixed_codewords_per_pair * pairs - 1) / (mixed_codewords_per_pair * pairs);
            d.llr_output[tb].num_codewords = end;
            threads = std::max(threads, pairs * z);
        }
        lc.kernel_node_params_driver.gridDimX = end;
        lc.kernel_node_params_driver.blockDimX = threads;
    }
    else prepare_ldpc_tb_group_index(d, mixed_codewords_per_pair);
    lc.kernel_args[1] = mixed_z ? static_cast<void*>(&mixed.parameters) : static_cast<void*>(&mixed.parameters.bg[0]);
    if(algo != 204) lc.kernel_args[2] = nullptr;
    return CUPHY_STATUS_SUCCESS;
}

// A single-CTA view lets existing loaders and writers retain their exact geometry.
__device__ __forceinline__ int mixed_tb(const cuphyLDPCDecodeDesc_t& desc)
{
    int tb = 0;
    while(tb + 1 < desc.num_tbs &&
          blockIdx.x >= static_cast<unsigned>(desc.llr_output[tb + 1].stride_elements)) ++tb;
    return tb;
}


__device__ __forceinline__ tb_token mixed_pair_token(const cuphyLDPCDecodeDesc_t& desc)
{
    const int tb = mixed_tb(desc);
    const int cw = mixed_codewords_per_pair * (static_cast<int>(blockIdx.x) - desc.llr_output[tb].stride_elements);
    return to_token_partial(tb, cw, cw + 1 >= desc.llr_input[tb].num_codewords);
}

__device__ __forceinline__ cuphyLDPCDecodeDesc_t mixed_cta_desc(const cuphyLDPCDecodeDesc_t& desc,
                                                              int tb, int cw, int count)
{
    cuphyLDPCDecodeDesc_t local{};
    local.config = desc.config;
    local.config.num_parity_nodes = static_cast<int16_t>(desc.tb_config[tb].num_parity_nodes);
    local.config.Z = static_cast<int16_t>(desc.tb_config[tb].Z);
    local.num_tbs = 1;
    local.llr_input[0] = desc.llr_input[tb];
    local.llr_input[0].addr = static_cast<__half*>(desc.llr_input[tb].addr) + cw * desc.llr_input[tb].stride_elements;
    local.llr_input[0].num_codewords = min(count, desc.llr_input[tb].num_codewords - cw);
    local.tb_output[0] = desc.tb_output[tb];
    local.tb_output[0].addr += cw * desc.tb_output[tb].stride_words;
    local.tb_output[0].num_codewords = local.llr_input[0].num_codewords;
    return local;
}
} // namespace ldpc2
#endif // LDPC2_MIXED_BAND_HPP_INCLUDED_

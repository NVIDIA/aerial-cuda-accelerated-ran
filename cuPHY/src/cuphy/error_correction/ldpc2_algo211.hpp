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

#if !defined(LDPC2_ALGO211_HPP_INCLUDED_)
#define LDPC2_ALGO211_HPP_INCLUDED_

#include "ldpc.hpp"

namespace ldpc2
{

////////////////////////////////////////////////////////////////////////
// bg1_zlt32_x2
// BG1 / every 38.212 lifting below 32 / p=4..13.
// LDPC_ALGO_BG1_ZLT32_X2 = 211.
//
// The BG1 twin of ALGO 212. Its parity band stops at 13, and that is a
// property of 38.212 rather than a tuning choice: BG1 is only selected for
// a transport block small enough to reach Z<32 when the target rate exceeds
// 0.67 (A>292, A<=644), and R = 22/(22+p-2) puts p<=13 for every such
// grant. Narrowing to that band is what keeps this kernel's register
// pressure below ALGO 33's, despite Kb=22.
//
// Below Z=32 a CTA is a single warp holding floor(32/Z) codewords along
// the lanes, x2 on top of that, so the blockDim == Z mapping the 200-series
// uses cannot apply: at Z=18 it would be a sub-warp CTA. ALGO 33
// (reg_index_fp_desc_dyn_small) is the only other provider in this zone and
// is not modified by this work; whatever this kernel refuses still routes
// there.
//
// Hard decisions only. fp32 and the ET/CRC accessory twins stay on
// ALGO 33.
class bg1_zlt32_x2 : public ldpc::decode_algo
{
public:
    explicit bg1_zlt32_x2(ldpc::decoder& dec);

    virtual cuphyStatus_t decode_tb(ldpc::decoder&               dec,
                                    const cuphyLDPCDecodeDesc_t& decodeDesc,
                                    cudaStream_t                 strm) override;

    virtual std::pair<bool, size_t> get_workspace_size(const ldpc::decoder&               dec,
                                                       const cuphyLDPCDecodeConfigDesc_t& config,
                                                       int                                num_cw) override;

    virtual bool can_decode_config(const ldpc::decoder&               dec,
                                   const cuphyLDPCDecodeConfigDesc_t& config) override;

    virtual cuphyStatus_t get_launch_config(const ldpc::decoder&           dec,
                                            cuphyLDPCDecodeLaunchConfig_t& launchConfig) override;

    // Stated once here so a refusal can explain itself; see
    // decode_algo::supported_config_desc().
    const char* supported_config_desc() const override
    {
        return "hard decisions only (no soft outputs, no early termination)";
    }
};

} // namespace ldpc2

#endif // !defined(LDPC2_ALGO211_HPP_INCLUDED_)

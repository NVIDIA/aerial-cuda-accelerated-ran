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

#if !defined(LDPC2_ALGO103_CLM_PAIRS_HPP_INCLUDED_)
#define LDPC2_ALGO103_CLM_PAIRS_HPP_INCLUDED_

#include "ldpc2_algo103.hpp"

namespace ldpc2
{

////////////////////////////////////////////////////////////////////////
// bg1_z384_p4_x2_clm_pairs
// algo103 with the column-pair APP layout, registered as algo 104 on compute
// capability 12.x (sm_120, sm_121) only.  Explicit selection only: the
// choosers keep returning the flat algo 103.
// - GB203 (sm_120) issues LDS.32 at 0.5 per clock per SM, which limits the
//   flat layout.  With the column pairs, 22 of the 67 systematic-column edges
//   per BP iteration load with 11 LDS.64 and store with 11 STS.64.  Single
//   accesses to a paired column then take a 2-way bank conflict, and the
//   decode is still faster than with the flat layout.
// - GH200 (sm_90) issues LDS.32 at 1 per clock, so the saved issue cycles
//   do not pay for the bank conflicts, and the column pairs made the decode
//   slower there.  CC 9.0 and CC 10.0 (B200, not measured) keep
//   bg1_z384_p4_x2's flat layout.
// The class keeps bg1_z384_p4_x2's config checks, grid (1 CTA per codeword
// pair) and shared memory size; only the kernels differ.  It has no early
// termination and refuses CUPHY_LDPC_DECODE_EARLY_TERM.
class bg1_z384_p4_x2_clm_pairs final : public bg1_z384_p4_x2
{
public:
    explicit bg1_z384_p4_x2_clm_pairs(ldpc::decoder& dec);

    bool can_decode_config(const ldpc::decoder&               dec,
                           const cuphyLDPCDecodeConfigDesc_t& config) override;

    const char* supported_config_desc() const override
    {
        return "punctured input (it never loads the punctured columns V0/V1), "
               "and no early termination (CUPHY_LDPC_DECODE_EARLY_TERM)";
    }

    cuphyStatus_t decode_tb(ldpc::decoder&               dec,
                            const cuphyLDPCDecodeDesc_t& decodeDesc,
                            cudaStream_t                 strm) override;

    cuphyStatus_t get_launch_config(const ldpc::decoder&           dec,
                                    cuphyLDPCDecodeLaunchConfig_t& launchConfig) override;
};

} // namespace ldpc2

#endif // !defined(LDPC2_ALGO103_CLM_PAIRS_HPP_INCLUDED_)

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

#if !defined(LDPC2_SHUFFLED_HPP_INCLUDED_)
#define LDPC2_SHUFFLED_HPP_INCLUDED_

#include "ldpc.hpp"

namespace ldpc2
{

////////////////////////////////////////////////////////////////////////
// Min-sum LDPC decoder with shuffled schedule for one config: 
// BG1, Z=384, p=4, fp16 LLRs. 2 CBs per CTA.
// can_decode_config() rejects everything else.
//
// Z=384 is compile-time: the per-edge circulant shifts are
// template arguments already reduced for Z=384's 38.212 lifting set, the modulo
// is a compare-and-subtract against it, and V*Z folds into an address
// immediate. Another lifting size is a different shift table, not a different
// modulus, so supporting one means the runtime descriptor path algo201 uses.
//
// The schedule is shuffled rather than layered: one decoder iteration runs 4
// sub-iterations, each over a growing column prefix and each publishing its
// posteriors before the next starts, where a layered decoder runs one pass per
// iteration. So max_iterations means 4x the work here, and iteration counts do
// not compare 1:1 with algo55 / algo56.
//
// The 4 sub-iterations are QAM256's 4 bit-reliability levels, so the schedule
// assumes QAM256. Nothing can check that: the decoder is handed LLRs and the
// config carries no modulation order, so it is the caller's contract.
// Registered as LDPC algo 62.
//
// Early termination is compiled into a separate kernel twin and chosen per
// launch from the decode flags, so a decode that asks for no accessory
// pays nothing for it. See ldpc2_shuffled.cu.
class bg1_shuffled_z384_p4_x2 : public ldpc::decode_algo
{
public:
    bg1_shuffled_z384_p4_x2(ldpc::decoder& dec);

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
};

} // namespace ldpc2

#endif // !defined(LDPC2_SHUFFLED_HPP_INCLUDED_)

/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#if !defined(LDPC2_ALGO204_HPP_INCLUDED_)
#define LDPC2_ALGO204_HPP_INCLUDED_

#include "ldpc.hpp"

namespace ldpc2
{

////////////////////////////////////////////////////////////////////////
// bg1_z32up_bp_gmext_x2
class bg1_z32up_bp_gmext_x2 : public ldpc::decode_algo
{
public:
    //------------------------------------------------------------------
    // Constructor
    explicit bg1_z32up_bp_gmext_x2(ldpc::decoder& desc);
    //------------------------------------------------------------------
    // Destructor (releases the smid-sliced ext scratch)
    virtual ~bg1_z32up_bp_gmext_x2();
    //------------------------------------------------------------------
    // decode_tb()
    virtual cuphyStatus_t decode_tb(ldpc::decoder&               dec,
                                    const cuphyLDPCDecodeDesc_t& decodeDesc,
                                    cudaStream_t                 strm) override;
    //------------------------------------------------------------------
    // get_workspace_size()
    virtual std::pair<bool, size_t> get_workspace_size(const ldpc::decoder&               dec,
                                                       const cuphyLDPCDecodeConfigDesc_t& config,
                                                       int                                num_cw) override;
    //------------------------------------------------------------------
    /**
     * Determine whether this algorithm supports a decode configuration.
     *
     * @param[in] dec Decoder instance providing device capability information.
     * @param[in] config LDPC decode configuration to validate.
     * @return true when the configuration is supported.
     * @return false when the configuration is not supported.
     */
    virtual bool can_decode_config(const ldpc::decoder&               dec,
                                   const cuphyLDPCDecodeConfigDesc_t& config) override;
    //------------------------------------------------------------------
    // get_launch_config()
    virtual cuphyStatus_t get_launch_config(const ldpc::decoder&           dec,
                                            cuphyLDPCDecodeLaunchConfig_t& launchConfig) override;

    //------------------------------------------------------------------
    // Non-copyable: this is the only decode_algo in the tree that OWNS a
    // device allocation, and the base class does not delete these. A copy
    // would duplicate m_scratch_d and free it twice.
    bg1_z32up_bp_gmext_x2(const bg1_z32up_bp_gmext_x2&)            = delete;
    bg1_z32up_bp_gmext_x2& operator=(const bg1_z32up_bp_gmext_x2&) = delete;

private:
    //------------------------------------------------------------------
    // Constructor-allocated scratch for extension-column APP values from
    // rows EXT_DEEP_FIRST..45 (default 40..45), indexed by physical SM ID.
    void* m_scratch_d = nullptr;
};

} // namespace ldpc2

#endif // !defined(LDPC2_ALGO204_HPP_INCLUDED_)

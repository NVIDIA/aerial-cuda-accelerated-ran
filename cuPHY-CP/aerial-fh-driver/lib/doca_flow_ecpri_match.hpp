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

#ifndef AERIAL_FH_DOCA_FLOW_ECPRI_MATCH_HPP__
#define AERIAL_FH_DOCA_FLOW_ECPRI_MATCH_HPP__

#include <cstdint>

#if defined(AERIAL_FH_USE_DOCA_FLOW) && defined(HAVE_DOCA_FLOW_CUSTOM_HEADER)

struct doca_dev;

namespace aerial_fh {

struct AerialEcpriCommonHeader {
    uint8_t  rev_res_c;
    uint8_t  message_type;
    uint16_t payload_size;
};

struct AerialEcpriL2Fields {
    AerialEcpriCommonHeader common;
    uint16_t                pc_id;
    uint8_t                 valid;
    uint8_t                 pc_id_valid;
};

#if defined(HAVE_DOCA_FLOW_PIPE_V2_API)
struct AerialDocaFlowMatch {
    doca_flow_match_v2  base;
    AerialEcpriL2Fields l2_ecpri;
};
#elif defined(HAVE_DOCA_FLOW_V1_API)
struct AerialDocaFlowMatch {
    doca_flow_match_v1  base;
    AerialEcpriL2Fields l2_ecpri;
};
#else
struct AerialDocaFlowMatch {
    doca_flow_match     base;
    AerialEcpriL2Fields l2_ecpri;
};
#endif

struct AerialEcpriL2ActionFields {
    uint8_t  message_type;
    uint16_t pc_id;
};

#if defined(HAVE_DOCA_FLOW_PIPE_V2_API)
struct AerialDocaFlowActions {
    doca_flow_actions_v2      base;
    AerialEcpriL2ActionFields l2_ecpri;
};
#elif defined(HAVE_DOCA_FLOW_V1_API)
struct AerialDocaFlowActions {
    doca_flow_actions_v1      base;
    AerialEcpriL2ActionFields l2_ecpri;
};
#else
struct AerialDocaFlowActions {
    doca_flow_actions         base;
    AerialEcpriL2ActionFields l2_ecpri;
};
#endif

// Populate l2_ecpri match/mask when per-eAxC flex matching is active on @p ddev.
void doca_flow_ecpri_flex_fill_match(AerialDocaFlowMatch &match,
                                     AerialDocaFlowMatch &mask,
                                     struct doca_dev     *ddev,
                                     bool                 match_ecpri,
                                     uint8_t              ecpri_msg_type,
                                     uint16_t             ecpri_pc_id);

} // namespace aerial_fh

#endif // AERIAL_FH_USE_DOCA_FLOW && HAVE_DOCA_FLOW_CUSTOM_HEADER

#endif // AERIAL_FH_DOCA_FLOW_ECPRI_MATCH_HPP__

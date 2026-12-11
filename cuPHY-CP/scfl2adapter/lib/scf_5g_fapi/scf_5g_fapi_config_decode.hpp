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

#ifndef SCF_5G_FAPI_CONFIG_DECODE_HPP
#define SCF_5G_FAPI_CONFIG_DECODE_HPP

#include "scf_5g_fapi.h"               // scf_fapi_config_request_msg_t, scf_fapi_tl_t, CONFIG_TLV_*
#include "nv_phy_fapi_msg_common.hpp"  // nv::cell_update_config

#include <vector>

#include "dbt_pdu_layout.hpp"         // nv::DbtPduError

namespace scf_5g_fapi
{

/**
 * Decodes the reconfigurable subset of CONFIG.request TLVs into @p out.
 *
 * Shared by the serial (phy::on_config_request) and offload
 * (phy::on_config_request_offload) reconfiguration paths so the two TLV
 * decoders can never silently diverge.
 *
 * This is a pure decode step: it writes only @p out (and, when @p dbt_tlvs is
 * non-null, the addresses of the DBT TLVs inside @p config_request) and touches
 * no PHY/driver/global state, so it can be unit-tested with a synthetic TLV
 * buffer. The actual DBT-PDU store, phyCellId-mismatch check, and
 * l1_cell_update_cell_config dispatch remain in the callers.
 *
 * TLVs outside the reconfigurable subset, including TDD_PERIOD and SLOT_CONFIG,
 * are ignored.
 *
 * @param[in]  config_request The CONFIG.request message.
 * @param[out] out           Reconfiguration target; only the reconfigurable
 *                            carrier/cell/PRACH fields present in the request are written.
 *                            Passed by reference (large struct) rather than returned.
 * @param[out] dbt_tlvs      When non-null, cleared and then appended with one
 *                            entry per DBT TLV header inside @p config_request, in
 *                            message order; left empty when that TLV is absent.
 *                            The payload bytes follow a header only for an inline TLV.
 * @return true iff a VENDOR_DIGITAL_BEAM_TABLE_PDU TLV is present.
 */
[[nodiscard]] bool decode_reconfig_tlvs(const scf_fapi_config_request_msg_t& config_request,
                                        nv::cell_update_config&              out,
                                        std::vector<const scf_fapi_tl_t*>*   dbt_tlvs = nullptr);

/**
 * SCF error code CONFIG.response reports when a DBT PDU could not be stored.
 *
 * A malformed PDU is a configuration error, an unknown static beam ID keeps its dedicated code,
 * and a missing fronthaul means the PHY has nothing to store the table in.
 *
 * @param[in] error Why the DBT PDU was not stored
 */
[[nodiscard]] constexpr scf_fapi_error_codes_t dbt_store_error_code(const nv::DbtPduError error) noexcept
{
    switch (error)
    {
        case nv::DbtPduError::TooShort:
        case nv::DbtPduError::Truncated:        return SCF_ERROR_CODE_MSG_INVALID_CONFIG;
        case nv::DbtPduError::BeamIdOutOfRange: return SCF_ERROR_CODE_BEAM_ID_OUT_OF_RANGE;
        case nv::DbtPduError::NoFronthaul:      return SCF_ERROR_CODE_MSG_UNINSTANTIATED_PHY;
    }
    return SCF_ERROR_CODE_MSG_INVALID_CONFIG;
}

} // namespace scf_5g_fapi

#endif // SCF_5G_FAPI_CONFIG_DECODE_HPP

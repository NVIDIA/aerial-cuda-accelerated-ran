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

#ifndef SCF_5G_FAPI_PUSCH_VALIDATE_HPP_INCLUDED_
#define SCF_5G_FAPI_PUSCH_VALIDATE_HPP_INCLUDED_

#include <cstddef>
#include <cstdint>

#include <scf_5g_fapi.h>

namespace scf_5g_fapi
{

/// Largest NR carrier, in PRBs. BWP and RB-allocation bounds are checked against it.
inline constexpr uint16_t MAX_CARRIER_PRBS = 275u;

/// Exclusive upper bound on a FAPI UCI bit length (HARQ-ACK, CSI part 1, CSI part 2).
inline constexpr uint16_t UCI_BIT_LEN_LIMIT = 1707u;

} // namespace scf_5g_fapi

/**
 * Check that a PUSCH PDU body holds every section validate_pusch_pdu reads.
 *
 * @param[in] pdu_info  PUSCH PDU body, starting after the generic PDU header.
 * @param[in] pdu_bytes Bytes available for the body.
 * @return VALID_FAPI_PDU when the fixed fields and every advertised optional
 *         section fit, INVALID_FAPI_PDU otherwise. Return value must be checked.
 */
[[nodiscard]] int validate_pusch_pdu_size(const scf_fapi_pusch_pdu_t& pdu_info, std::size_t pdu_bytes) noexcept;

/**
 * Check the PUSCH PDU fields gated by the PUSCH fapi_config_check_mask bit.
 *
 * The caller must already know that the body holds every section the PDU
 * advertises (validate_pusch_pdu_size, or a bounded PDU walk).
 *
 * @param[in] pdu_info PUSCH PDU body.
 * @return VALID_FAPI_PDU when every check passes, INVALID_FAPI_PDU on the first
 *         failure. Return value must be checked.
 */
[[nodiscard]] int validate_pusch_pdu(const scf_fapi_pusch_pdu_t& pdu_info) noexcept;

#endif // SCF_5G_FAPI_PUSCH_VALIDATE_HPP_INCLUDED_

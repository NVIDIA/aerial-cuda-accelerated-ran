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

#if !defined(SCF_5G_FAPI_SRS_PDU_CHECKS_HPP_INCLUDED_)
#define SCF_5G_FAPI_SRS_PDU_CHECKS_HPP_INCLUDED_

#include <cstdint>
#include <iterator>

#include <tl/expected.hpp>
#include <wise_enum/wise_enum.h>

#include "scf_5g_fapi.h"
#include "scf_5g_fapi_srs_consts.hpp"
#include "slot_command/slot_command.hpp"

namespace scf_5g_fapi {

/// SRS PDU field that failed a range check. Use wise_enum::to_string for the log-friendly name.
WISE_ENUM_CLASS((SrsPduFieldError, std::uint8_t),
    NumAntPorts,    //!< nrOfAntennaPorts index outside srs_ant_idx_to_port
    NumSymbols,     //!< nrOfSymbols index outside srs_symb_idx_to_num_symb
    NumRepetitions, //!< repetitionFactor index outside srs_rep_factor_idx_to_num_rep_factor
    CombSize,       //!< combSize index outside srs_comb_idx_to_comb_size
    ConfigIndex,    //!< configIndex (C_SRS) outside the SRS bandwidth table
    BandwidthIndex, //!< bandwidthIndex (B_SRS) outside the SRS bandwidth table row
    SymbolWindow,   //!< timeStartPosition + nrOfSymbols runs past the end of the slot
    ZeroPeriod);    //!< periodic or semi-persistent resource with T_SRS = 0

/**
 * Check every SRS PDU field the L1 uses to index a fixed-size table or per-symbol array.
 *
 * Covers the FAPI lookup-table indices, the SRS bandwidth table row and column, and the symbol
 * window: timeStartPosition is l_0 and the PDU occupies nrOfSymbols symbols from it, so
 * l_0 + N_symb > OFDM_SYMBOLS_PER_SLOT would index past the per-symbol arrays (3GPP TS 38.211 §6.4.1.4.1).
 * Shared by the SrsPduParser path and the legacy update_cell_command path so both reject the
 * same PDUs.
 *
 * @param[in] pdu SRS PDU as received from L2
 * @return void when every field is in range, otherwise the first field that is not
 */
[[nodiscard]] inline tl::expected<void, SrsPduFieldError>
check_srs_pdu_index_fields(const scf_fapi_srs_pdu_t& pdu) noexcept
{
    const std::uint8_t num_symbols = pdu.num_symbols;
    if (pdu.num_ant_ports >= std::size(detail::srs_ant_idx_to_port))
    {
        return tl::unexpected(SrsPduFieldError::NumAntPorts);
    }
    if (num_symbols >= std::size(detail::srs_symb_idx_to_num_symb))
    {
        return tl::unexpected(SrsPduFieldError::NumSymbols);
    }
    if (pdu.num_repetitions >= std::size(detail::srs_rep_factor_idx_to_num_rep_factor))
    {
        return tl::unexpected(SrsPduFieldError::NumRepetitions);
    }
    if (pdu.comb_size >= std::size(detail::srs_comb_idx_to_comb_size))
    {
        return tl::unexpected(SrsPduFieldError::CombSize);
    }
    if (pdu.config_index >= std::size(slot_command_api::srs_bw_table))
    {
        return tl::unexpected(SrsPduFieldError::ConfigIndex);
    }
    if (pdu.bandwidth_index >= std::size(slot_command_api::srs_bw_table[0].bsrs_info))
    {
        return tl::unexpected(SrsPduFieldError::BandwidthIndex);
    }
    const std::uint32_t window_end =
        std::uint32_t{pdu.time_start_position} + std::uint32_t{detail::srs_symb_idx_to_num_symb[num_symbols]};
    if (window_end > OFDM_SYMBOLS_PER_SLOT)
    {
        return tl::unexpected(SrsPduFieldError::SymbolWindow);
    }
    return {};
}

/**
 * Check that a periodic or semi-persistent SRS resource has a non-zero period.
 *
 * The frequency-hopping counter n_SRS divides the slot number by T_SRS for resourceType 1
 * (semi-persistent) and 2 (periodic) (3GPP TS 38.211 §6.4.1.4.3), so T_SRS = 0 is a division
 * by zero. Aperiodic resources (resourceType 0) do not use T_SRS.
 *
 * @param[in] pdu SRS PDU as received from L2
 * @return void when the period is usable, otherwise SrsPduFieldError::ZeroPeriod
 */
[[nodiscard]] inline tl::expected<void, SrsPduFieldError>
check_srs_pdu_period(const scf_fapi_srs_pdu_t& pdu) noexcept
{
    const std::uint16_t t_srs = pdu.t_srs;
    if (pdu.resource_type != 0u && t_srs == 0u)
    {
        return tl::unexpected(SrsPduFieldError::ZeroPeriod);
    }
    return {};
}

} // namespace scf_5g_fapi

#endif // SCF_5G_FAPI_SRS_PDU_CHECKS_HPP_INCLUDED_

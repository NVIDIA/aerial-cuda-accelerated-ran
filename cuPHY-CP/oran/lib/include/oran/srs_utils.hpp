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

#ifndef AERIAL_ORAN_SRS_UTILS_HPP
#define AERIAL_ORAN_SRS_UTILS_HPP

#include <cstdint>

#include <tl/expected.hpp>
#include <wise_enum.h>

#include "oran/oran_export.hpp"

namespace aerial::oran {

/// SRS error codes
enum class [[nodiscard]] SrsError : std::uint8_t {
    InvalidConfigIndex,    //!< C_SRS configuration index out of range (must be 0-63)
    InvalidBandwidthIndex, //!< B_SRS bandwidth index out of range (must be 0-3)
};

/// SRS bandwidth entry from 3GPP TS 38.211 Table 6.4.1.4.3-1
struct SrsBandwidthEntry final {
    std::uint16_t m_srs{}; //!< m_SRS,b - number of PRBs
    std::uint8_t n_b{};    //!< N_b - bandwidth factor for hopping
};

/// Input parameters for SRS PRB allocation calculation (layout optimized for minimal padding)
struct SrsAllocationParams final {
    std::uint16_t frequency_shift{};   //!< n_shift frequency domain shift
    std::uint8_t config_index{};       //!< C_SRS configuration index (0-63)
    std::uint8_t bandwidth_index{};    //!< B_SRS bandwidth index (0-3)
    std::uint8_t frequency_position{}; //!< n_RRC frequency domain position
    std::uint32_t slot_offset{}; //!< n_SRS_base = (slot_idx / T_SRS) * n_hops_in_slot (periodic)
    std::uint8_t hop_index{};    //!< Intra-slot hop index (0 .. n_hops_in_slot-1)
    std::uint8_t frequency_hopping{}; //!< b_hop; F_b applies for b > b_hop when b_hop < B_SRS
};

/// Input parameters for SRS slot offset calculation (per aerial_sdk formula)
/// Layout: 8-byte aligned absolute_slot first, then smaller members packed together
struct SrsSlotOffsetParams final {
    std::uint64_t absolute_slot{};  //!< Current absolute slot (sfn * slots_per_frame + slot)
    std::uint16_t t_offset{};       //!< T_offset from SRS PDU
    std::uint16_t t_srs{};          //!< T_SRS periodicity from SRS PDU
    std::uint8_t num_symbols_idx{}; //!< FAPI num_symbols index (0→1, 1→2, 2→4, 3→8 symbols)
    std::uint8_t num_repetitions_idx{}; //!< FAPI num_repetitions index (0→1, 1→2, 2→4, 3→1)
    std::uint8_t resource_type{};       //!< 0=aperiodic, 1=semi-persistent, 2=periodic
    std::uint8_t frequency_hopping{};   //!< b_hop (unused here; allocation applies F_b vs b_hop)
};

/**
 * Convert SRS num_symbols index (0-3) to actual symbol count (1, 2, 4, 8).
 *
 * @param[in] index SRS num_symbols index.
 * @return Symbol count. Returns 0 for out-of-range indices.
 */
[[nodiscard]] ORAN_EXPORT std::uint8_t srs_num_symbols_from_index(std::uint8_t index) noexcept;

/**
 * Convert SRS num_repetitions index (0-3) to repetition factor (1, 2, 4, 1).
 *
 * @param[in] index SRS num_repetitions index.
 * @return Repetition factor. Returns 0 for out-of-range indices.
 */
[[nodiscard]] ORAN_EXPORT std::uint8_t srs_rep_factor_from_index(std::uint8_t index) noexcept;

/// SRS PRB allocation result
struct SrsAllocation final {
    std::uint16_t rb_start{}; //!< Start PRB index
    std::uint16_t rb_size{};  //!< Number of PRBs
};

/**
 * Look up SRS bandwidth from configuration table
 *
 * @param[in] config_index C_SRS configuration index (0-63)
 * @param[in] bandwidth_index B_SRS bandwidth index (0-3)
 * @return SrsBandwidthEntry on success, SrsError if indices are out of range
 */
[[nodiscard]] ORAN_EXPORT tl::expected<SrsBandwidthEntry, SrsError>
get_srs_bandwidth(std::uint8_t config_index, std::uint8_t bandwidth_index) noexcept;

/**
 * Calculate SRS PRB allocation from parameters
 *
 * Matches STORE_REPLAY=OFF `calc_start_prb` / 3GPP TS 38.211 6.4.1.4.3: accumulate
 * `m_SRS,b * n_b` over b = 0..B_SRS from `n_shift`. `n_b` uses
 * `floor(4*n_RRC/m_SRS,b) mod N_b` for b <= b_hop (and when b_hop >= B_SRS);
 * otherwise F_b(n_SRS) with n_SRS = slot_offset + hop_index.
 * `frequency_hopping` is b_hop, not an on/off flag — b_hop = 0 still hops for b > 0.
 *
 * @param[in] params SRS allocation parameters
 * @return SrsAllocation on success, SrsError on failure
 */
[[nodiscard]] ORAN_EXPORT tl::expected<SrsAllocation, SrsError>
calculate_srs_allocation(const SrsAllocationParams &params);

/**
 * Calculate SRS slot offset for frequency hopping (n_SRS_base)
 *
 * Periodic/semi-persistent: n_SRS_base = (slot_idx / T_SRS) * n_hops_in_slot
 * where slot_idx = absolute_slot - T_offset, n_hops_in_slot = num_symbols / num_repetitions.
 * Intra-slot hops add hop_index in calculate_srs_allocation.
 * Always computed for periodic SRS (b_hop = 0 still uses n_SRS for b > b_hop).
 *
 * @param[in] params Slot offset calculation parameters
 * @return n_SRS_base, or 0 when aperiodic, invalid table index, t_srs == 0,
 *         or absolute_slot < t_offset
 */
[[nodiscard]] ORAN_EXPORT std::uint32_t
calculate_srs_slot_offset(const SrsSlotOffsetParams &params) noexcept;

} // namespace aerial::oran

// Enable wise_enum reflection (at global namespace scope for ADL)
WISE_ENUM_ADAPT(aerial::oran::SrsError, InvalidConfigIndex, InvalidBandwidthIndex)

#endif // AERIAL_ORAN_SRS_UTILS_HPP

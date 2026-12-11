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

#ifndef AERIAL_ORAN_CSI_RS_UTILS_HPP
#define AERIAL_ORAN_CSI_RS_UTILS_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

#include <tl/expected.hpp>
#include <wise_enum.h>

#include "oran/oran_export.hpp"

namespace aerial::oran {

/// Max DMRS/layer port index stored in a beam mapping.
/// Matches cuPHY MAX_DL_LAYERS (32). nlAbove16 shifts the port mask by 16, so
/// 24-layer and 32-layer MU-MIMO use indices 16..31.
inline constexpr std::uint8_t MAX_BEAM_MAPPING_PORTS = 32;

/// CSI-RS beam IDs are applied only to ports 0..15.
/// A 32-port row still lists up to 32 FAPI beam IDs, but ports 16..31 stay
/// beam id 0, which is the mapping window from before the 32-layer PDSCH cap.
/// PDSCH keeps MAX_BEAM_MAPPING_PORTS.
inline constexpr std::uint8_t MAX_CSI_RS_BEAM_MAPPING_PORTS = 16;

/// Per-port beam ID mapping (replaces packed uint64_t)
using BeamMapping = std::array<std::uint16_t, MAX_BEAM_MAPPING_PORTS>;

/// CSI-RS frequency density values (cuPHY/FAPI encoding per 3GPP TS 38.211)
enum class CsiRsFreqDensity : std::uint8_t {
    Dot5Even = 0, //!< Density 0.5 on even PRBs (alternate PRB, rb=1)
    Dot5Odd = 1,  //!< Density 0.5 on odd PRBs (alternate PRB, rb=1)
    One = 2,      //!< Density 1.0 (every PRB, rb=0)
    Three = 3,    //!< Density 3.0 (TRS, rb=0)
};

/// Returns true if the CSI-RS frequency density uses alternate PRB addressing (density 0.5)
[[nodiscard]] constexpr bool uses_alternate_prb(CsiRsFreqDensity density) noexcept {
    return density == CsiRsFreqDensity::Dot5Even || density == CsiRsFreqDensity::Dot5Odd;
}

/// Check if PRB is occupied by CSI-RS given its frequency density
/// @param[in] prb PRB index to check
/// @param[in] density CSI-RS frequency density
/// @return true if the PRB is occupied by CSI-RS
/// @throws std::invalid_argument if density is not a valid CsiRsFreqDensity value
[[nodiscard]] constexpr bool csirs_occupies_prb(std::uint16_t prb, CsiRsFreqDensity density) {
    switch (density) {
    case CsiRsFreqDensity::Dot5Even:
        return (prb % 2) == 0;
    case CsiRsFreqDensity::Dot5Odd:
        return (prb % 2) == 1;
    case CsiRsFreqDensity::One:
    case CsiRsFreqDensity::Three:
        return true; // All PRBs
    }
    throw std::invalid_argument("Invalid CsiRsFreqDensity value");
}

/// CSI-RS resource type per FAPI csi_type / TS 38.214.
enum class CsiRsType : std::uint8_t {
    Trs = 0, //!< Tracking RS
    Nzp = 1, //!< Non-zero-power CSI-RS
    Zp = 2,  //!< Zero-power CSI-RS (rate-matches PDSCH; no signal emitted)
};

/// Maximum number of CDM groups that produce distinct RE masks.
/// Derived from max(len_k_bar) across CSI_RS_ROW_TABLE: row 9 has len_k_bar=6.
inline constexpr std::size_t MAX_CDM_RE_GROUPS = 6U;

/// Maximum distinct per-flow CSI-RS RE masks on one symbol, for any DL flow count.
/// A flow's mask is a union of the row's len_k_bar per-port masks, and each active
/// flow carries at least one port, so a row needs at most
/// min(num_ports, 2^len_k_bar - 1) groups. Rows 11, 12, 17 and 18 reach 15.
inline constexpr std::size_t MAX_CSI_RS_FLOW_GROUPS = 15U;

/// Maximum OFDM symbols one CSI-RS resource occupies: len_l_bar * len_l_prime
/// across CSI_RS_ROW_TABLE. Rows 13, 14, 16, 17 and 18 reach 4.
inline constexpr std::size_t MAX_CSI_RS_SYMBOLS_PER_RESOURCE = 4U;

/// Maximum CSI-RS configs per slot.
inline constexpr std::size_t MAX_CSIRS = 32U;

/// Per-CDM-group RE mask and port mapping
struct CdmGroupReMask final {
    std::uint16_t re_mask{};           //!< 12-bit RE mask for this CDM group
    std::uint8_t first_port_index{};   //!< Lowest port index in this CDM group
    std::uint8_t num_ports_in_group{}; //!< Number of ports in this CDM group
};

/// DL flows that carry the same CSI-RS RE mask on one symbol.
struct CsiRsSymbolPortGroup final {
    std::uint16_t re_mask{};   //!< Union of the RE masks of every port folded onto these flows
    std::uint64_t port_mask{}; //!< DL flows carrying exactly re_mask on this symbol
};

/// CSI-RS flow groups active on one symbol. Each active flow is in one group.
struct CsiRsSymbolPortGroups final {
    std::array<CsiRsSymbolPortGroup, MAX_CSI_RS_FLOW_GROUPS>
            groups{};          //!< Active groups, one per distinct flow RE mask
    std::uint16_t re_mask{};   //!< OR of all group RE masks active on this symbol
    std::uint64_t port_mask{}; //!< OR of all group port masks active on this symbol
    std::uint8_t count{};      //!< Number of valid entries in groups
};

/// CSI-RS flow groups of the symbols one CSI-RS resource occupies, looked up by
/// OFDM symbol. Only occupied symbols are stored.
class CsiRsFlowGroupsBySymbol final {
public:
    /**
     * Flow groups of one symbol.
     *
     * @param[in] symbol OFDM symbol index.
     * @return The symbol's flow groups, or empty groups (count 0) when the
     *         resource does not occupy @p symbol.
     */
    [[nodiscard]] const CsiRsSymbolPortGroups &for_symbol(const std::uint8_t symbol) const {
        const auto symbols = std::span{symbols_}.first(count_);
        const auto it = std::ranges::find(symbols, symbol);
        return (it == symbols.end()) ? EMPTY_SYMBOL
                                     : groups_.at(static_cast<std::size_t>(it - symbols.begin()));
    }

    /**
     * Start the flow groups of a symbol the resource occupies.
     *
     * @param[in] symbol OFDM symbol index, not added before.
     * @return Empty flow groups for @p symbol.
     * @throws std::out_of_range if more than MAX_CSI_RS_SYMBOLS_PER_RESOURCE
     *         symbols are added.
     */
    [[nodiscard]] CsiRsSymbolPortGroups &add_symbol(const std::uint8_t symbol) {
        symbols_.at(count_) = symbol;
        return groups_.at(count_++);
    }

private:
    static constexpr CsiRsSymbolPortGroups EMPTY_SYMBOL{}; //!< Groups of an unoccupied symbol
    std::array<CsiRsSymbolPortGroups, MAX_CSI_RS_SYMBOLS_PER_RESOURCE>
            groups_{}; //!< Flow groups, parallel to symbols_
    std::array<std::uint8_t, MAX_CSI_RS_SYMBOLS_PER_RESOURCE> symbols_{}; //!< Occupied symbols
    std::uint8_t count_{}; //!< Number of valid entries in symbols_ and groups_
};

/// Extracted CSI-RS info for multiplexing (plain data, no pointers)
struct CsiRsInfo final {
    std::uint16_t rb_start{};        //!< Starting resource block index
    std::uint16_t rb_size{};         //!< Number of resource blocks
    std::uint16_t re_mask{};         //!< Combined RE mask (union of all CDM groups)
    std::uint16_t symbol_mask{};     //!< 14-bit symbol occupation mask
    CsiRsFreqDensity freq_density{}; //!< Dot5Even, Dot5Odd, One, or Three
    std::uint64_t port_mask{};       //!< Combined port mask
    CsiRsFlowGroupsBySymbol
            symbol_port_groups{}; //!< Active flow masks grouped by symbol and RE mask

    // port_mask/symbol_port_groups describe logical CSI-RS ports and drive the PDSCH
    // mux/puncture split. Standalone BFP emission uses standalone_port_mask (BF eAxC,
    // union remask). Standalone MODCOMP uses symbol_port_groups (per-flow union remask).
    std::uint64_t standalone_port_mask{}; //!< Flow mask for standalone BFP (non-muxed) emission

    // Per-CDM-group RE variation (populated for rows with len_k_bar > 1).
    // Default: num_cdm_groups == 1, cdm_groups[0].re_mask == combined re_mask,
    // cdm_groups[0] covers all ports. Downstream per-CDM loops iterate once,
    // producing one mux message — behavior identical to before this change.
    std::uint8_t num_cdm_groups{1}; //!< 1 = all ports share re_mask (default)
    std::array<CdmGroupReMask, MAX_CDM_RE_GROUPS> cdm_groups{}; //!< Per-CDM-group RE masks
    BeamMapping beam_mapping{};                                 //!< Resolved CSI-RS beam mapping

    // Modulation compression (populated when modcomp enabled)
    float beta{1.0F};       //!< Amplitude scaling factor (linear)
    bool modcomp_enabled{}; //!< True when modcomp fields are valid

    // BFW geometry from BF PDU (for static ext11)
    std::uint16_t bfw_prg_size{}; //!< prg_size from tx_precoding_beamforming (0 = none)
    std::uint16_t bfw_num_prgs{}; //!< num_prgs from tx_precoding_beamforming

    CsiRsType csi_type{}; //!< ZP => rate-matches PDSCH, emits no section
};

/// Single CSI-RS overlap descriptor
struct CsiRsOverlap final {
    std::size_t csirs_idx{};           //!< Index into csirs array
    std::uint16_t rb_start{};          //!< Overlap PRB start
    std::uint16_t rb_end{};            //!< Overlap PRB end (exclusive)
    std::uint16_t csirs_re_mask{};     //!< RE mask from CSI-RS
    std::uint16_t csirs_symbol_mask{}; //!< Symbols where this CSI-RS overlaps chunk
    CsiRsFreqDensity freq_density{};   //!< Frequency density (affects which PRBs are occupied)
    std::uint64_t csirs_port_mask{};   //!< CSI-RS port mask (OR'd with PDSCH at mux emit time)
};

/// Maximum number of k indices in CSI-RS row configuration
inline constexpr std::size_t CSI_RS_MAX_K_INDICES = 16U;
/// Maximum number of l indices in CSI-RS row configuration
inline constexpr std::size_t CSI_RS_MAX_L_INDICES = 4U;

/// CSI-RS row configuration data (from 3GPP 38.211 Table 7.4.1.5.3-1)
struct CsiRsRowConfig final {
    std::uint8_t num_ports{};                                   //!< Number of CSI-RS ports
    std::uint8_t max_k_bits{};                                  //!< Max bits in freq domain bitmap
    std::uint8_t max_k{};                                       //!< Max k values from bitmap
    std::uint8_t max_l{};                                       //!< Max l values (1 or 2 symbols)
    std::uint8_t len_k_bar{};                                   //!< Length of k_bar iteration
    std::uint8_t len_l_bar{};                                   //!< Length of l_bar iteration
    std::uint8_t len_k_prime{};                                 //!< Length of k' iteration
    std::uint8_t len_l_prime{};                                 //!< Length of l' iteration
    std::array<std::uint8_t, CSI_RS_MAX_K_INDICES> k_indices{}; //!< k index mapping per k_bar
    std::array<std::uint8_t, CSI_RS_MAX_K_INDICES> k_offsets{}; //!< k offset per k_bar
    std::array<std::uint8_t, CSI_RS_MAX_L_INDICES> l_indices{}; //!< l index mapping per l_bar
    std::array<std::uint8_t, CSI_RS_MAX_L_INDICES> l_offsets{}; //!< l offset per l_bar
    std::array<std::uint8_t, CSI_RS_MAX_K_INDICES>
            cdm_group_indices{};   //!< CDM group index per k_bar
    std::uint8_t cdm_group_size{}; //!< Ports per CDM group
};

/// Result of CSI-RS RE mask calculation
struct CsiRsReMaskResult final {
    std::uint16_t combined_re_mask{}; //!< Union of all CDM groups' RE masks
    std::uint16_t symbol_mask{};      //!< 14-bit symbol mask (which symbols are occupied)
    std::uint8_t num_ports{};         //!< Number of CSI-RS ports for this row
    std::uint8_t num_cdm_groups{1};   //!< Number of distinct RE mask groups
    std::array<CdmGroupReMask, MAX_CDM_RE_GROUPS> cdm_groups{}; //!< Per-group info
};

/// Per-port transmission info (which symbol(s) and RE mask a single CSI-RS port uses)
struct CsiRsPortTxInfo final {
    std::uint16_t symbol_mask{}; //!< Which symbols this port occupies
    std::uint16_t re_mask{};     //!< 12-bit RE mask for this port
};

/// Maximum number of CSI-RS antenna ports (row 18: 32 ports)
inline constexpr std::uint8_t MAX_CSI_RS_PORTS = 32;

/// Per-port map for an entire CSI-RS resource
struct CsiRsPortMap final {
    std::uint8_t num_ports{};                              //!< Number of CSI-RS ports
    std::array<CsiRsPortTxInfo, MAX_CSI_RS_PORTS> ports{}; //!< Per-port (symbol, RE mask)
};

/// Error type for CSI-RS operations
enum class [[nodiscard]] CsiRsError : std::uint8_t {
    InvalidRow,        //!< Row number out of range (must be 1-18)
    InvalidFreqDomain, //!< Empty or invalid frequency domain bitmap
    InvalidSymbol      //!< Symbol position out of range
};

/// CSI-RS parameters for RE mask calculation
struct CsiRsParams final {
    std::uint8_t row{};          //!< Row number (1-18)
    std::uint16_t freq_domain{}; //!< Frequency domain allocation bitmap
    std::uint8_t symb_l0{};      //!< First symbol position (0-13)
    std::uint8_t symb_l1{};      //!< Second symbol position if max_l > 1 (0-13)
};

/**
 * Compute the RE mask for a CSI-RS resource.
 *
 * Calculates which Resource Elements (REs) and symbols are occupied by
 * a CSI-RS resource based on 3GPP TS 38.211 Table 7.4.1.5.3-1.
 *
 * @param[in] params CSI-RS parameters (row, frequency-domain bitmap, symbol positions)
 * @return CsiRsReMaskResult on success, or one of:
 *         - CsiRsError::InvalidRow if row is outside the supported range (1-18)
 *         - CsiRsError::InvalidFreqDomain if the masked frequency-domain bitmap is empty
 *         - CsiRsError::InvalidSymbol if any symbol position is out of range (> 13)
 */
[[nodiscard]] ORAN_EXPORT tl::expected<CsiRsReMaskResult, CsiRsError>
compute_csi_rs_re_mask(const CsiRsParams &params);

/**
 * Get the number of CSI-RS ports for a given row.
 *
 * @param[in] row Row number (1-18)
 * @return Port count on success, or CsiRsError::InvalidRow if row is outside the supported range
 */
[[nodiscard]] ORAN_EXPORT tl::expected<std::uint8_t, CsiRsError>
get_csi_rs_num_ports(std::uint8_t row);

/**
 * Compute per-port (symbol_mask, re_mask) map for a CSI-RS resource.
 *
 * Each CSI-RS port occupies specific symbols and subcarriers determined by
 * its position in the 3GPP TS 38.211 Table 7.4.1.5.3-1 row configuration.
 * The port-to-(symbol, RE) mapping is:
 *   position = port / cdm_group_size
 *   l_bar = position / len_k_bar  → determines symbol(s)
 *   k_bar = position % len_k_bar  → determines CDM group (RE mask)
 *
 * @param[in] params CSI-RS parameters (row, frequency-domain bitmap, symbol positions)
 * @return CsiRsPortMap on success, or one of:
 *         - CsiRsError::InvalidRow if row is outside supported range (1-18)
 *         - CsiRsError::InvalidFreqDomain if the masked frequency-domain bitmap is empty
 *         - CsiRsError::InvalidSymbol if any symbol position is out of range (> 13)
 */
[[nodiscard]] ORAN_EXPORT tl::expected<CsiRsPortMap, CsiRsError>
compute_csi_rs_port_map(const CsiRsParams &params);

} // namespace aerial::oran

// Enable wise_enum reflection for CsiRsError (at global namespace scope for ADL)
WISE_ENUM_ADAPT(aerial::oran::CsiRsError, InvalidRow, InvalidFreqDomain, InvalidSymbol)

// Enable wise_enum reflection for CsiRsFreqDensity
WISE_ENUM_ADAPT(aerial::oran::CsiRsFreqDensity, Dot5Even, Dot5Odd, One, Three)

#endif // AERIAL_ORAN_CSI_RS_UTILS_HPP

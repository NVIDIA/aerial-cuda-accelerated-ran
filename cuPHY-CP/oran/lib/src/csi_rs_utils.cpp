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

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>

#include <gsl-lite/gsl-lite.hpp>
#include <tl/expected.hpp>

#include "oran/csi_rs_utils.hpp"

namespace aerial::oran {

namespace {

/// Maximum CSI-RS row number (1-indexed)
constexpr std::uint8_t MAX_CSI_RS_ROW = 18;

/// Maximum number of k indices (from 3GPP spec, max 6 frequency positions)
constexpr std::size_t MAX_K_INDICES = 6;

// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

/// CSI-RS row configuration table (from 3GPP 38.211 Table 7.4.1.5.3-1)
/// Index 0 is unused to allow 1-based row indexing
constexpr std::array<CsiRsRowConfig, MAX_CSI_RS_ROW + 1> CSI_RS_ROW_TABLE = {{
        // Row 0: Unused (placeholder for 1-based indexing)
        {0, 0, 0, 0, 0, 0, 0, 0, {}, {}, {}, {}, {}, 0},

        // Row 1: 1 port, TRS pattern
        {1, 4, 1, 1, 3, 1, 1, 1, {0, 0, 0}, {0, 4, 8}, {0}, {0}, {0, 0, 0}, 1},

        // Row 2: 1 port
        {1, 11, 1, 1, 1, 1, 1, 1, {0}, {0}, {0}, {0}, {0}, 1},

        // Row 3: 2 ports
        {2, 6, 1, 1, 1, 1, 2, 1, {0}, {0}, {0}, {0}, {0}, 2},

        // Row 4: 4 ports
        {4, 3, 1, 1, 2, 1, 2, 1, {0, 0}, {0, 2}, {0}, {0}, {0, 1}, 2},

        // Row 5: 4 ports, 2 symbols
        {4, 6, 1, 1, 1, 2, 2, 1, {0}, {0}, {0, 0}, {0, 1}, {0, 1}, 2},

        // Row 6: 8 ports
        {8, 6, 4, 1, 4, 1, 2, 1, {0, 1, 2, 3}, {0, 0, 0, 0}, {0}, {0}, {0, 1, 2, 3}, 2},

        // Row 7: 8 ports, 2 symbols
        {8, 6, 2, 1, 2, 2, 2, 1, {0, 1}, {0, 0}, {0, 0}, {0, 1}, {0, 1, 2, 3}, 2},

        // Row 8: 8 ports, CDM4
        {8, 6, 2, 1, 2, 1, 2, 1, {0, 1}, {0, 0}, {0}, {0}, {0, 1}, 4},

        // Row 9: 12 ports
        {12,
         6,
         6,
         1,
         6,
         1,
         2,
         1,
         {0, 1, 2, 3, 4, 5},
         {0, 0, 0, 0, 0, 0},
         {0},
         {0},
         {0, 1, 2, 3, 4, 5},
         2},

        // Row 10: 12 ports, CDM4
        {12, 6, 3, 1, 3, 1, 2, 2, {0, 1, 2}, {0, 0, 0}, {0}, {0}, {0, 1, 2}, 4},

        // Row 11: 16 ports, 2 symbols
        {16,
         6,
         3,
         1,
         4,
         2,
         2,
         1,
         {0, 1, 2, 3},
         {0, 0, 0, 0},
         {0, 0},
         {0, 1},
         {0, 1, 2, 3, 4, 5, 6, 7},
         2},

        // Row 12: 16 ports, CDM4
        {16, 6, 4, 1, 4, 1, 2, 2, {0, 1, 2, 3}, {0, 0, 0, 0}, {0}, {0}, {0, 1, 2, 3}, 4},

        // Row 13: 24 ports, 4 l_bar
        {24,
         6,
         3,
         2,
         3,
         4,
         2,
         1,
         {0, 1, 2},
         {0, 0, 0},
         {0, 0, 1, 1},
         {0, 1, 0, 1},
         {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11},
         2},

        // Row 14: 24 ports, 2 l_bar, CDM4
        {24, 6, 3, 2, 3, 2, 2, 2, {0, 1, 2}, {0, 0, 0}, {0, 1}, {0, 0}, {0, 1, 2, 3, 4, 5}, 4},

        // Row 15: 24 ports, CDM8
        {24, 6, 3, 1, 3, 1, 2, 4, {0, 1, 2}, {0, 0, 0}, {0}, {0}, {0, 1, 2}, 8},

        // Row 16: 32 ports, 4 l_bar
        {32,
         6,
         4,
         2,
         4,
         4,
         2,
         1,
         {0, 1, 2, 3},
         {0, 0, 0, 0},
         {0, 0, 1, 1},
         {0, 1, 0, 1},
         {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
         2},

        // Row 17: 32 ports, 2 l_bar, CDM4
        {32,
         6,
         4,
         2,
         4,
         2,
         2,
         2,
         {0, 1, 2, 3},
         {0, 0, 0, 0},
         {0, 1},
         {0, 0},
         {0, 1, 2, 3, 4, 5, 6, 7},
         4},

        // Row 18: 32 ports, CDM8
        {32, 6, 4, 1, 4, 1, 2, 4, {0, 1, 2, 3}, {0, 0, 0, 0}, {0}, {0}, {0, 1, 2, 3}, 8},
}};

// NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

/**
 * Upper bound on the distinct per-flow RE masks one row can put on a symbol.
 *
 * Every flow carries at least one port, and its mask is a non-empty union of
 * the row's len_k_bar per-port masks.
 *
 * @param[in] rc CSI-RS row configuration.
 * @return min(rc.num_ports, 2^rc.len_k_bar - 1); 0 for the empty row-0 entry.
 */
[[nodiscard]] constexpr std::size_t max_flow_groups(const CsiRsRowConfig &rc) noexcept {
    const std::size_t mask_unions = (std::size_t{1} << rc.len_k_bar) - 1U;
    return std::min(static_cast<std::size_t>(rc.num_ports), mask_unions);
}

static_assert(
        max_flow_groups(std::ranges::max(CSI_RS_ROW_TABLE, {}, max_flow_groups)) ==
                MAX_CSI_RS_FLOW_GROUPS,
        "MAX_CSI_RS_FLOW_GROUPS must hold every flow RE mask any row can produce");

/**
 * Upper bound on the OFDM symbols one row occupies.
 *
 * @param[in] rc CSI-RS row configuration.
 * @return rc.len_l_bar * rc.len_l_prime; 0 for the empty row-0 entry.
 */
[[nodiscard]] constexpr std::size_t max_symbols(const CsiRsRowConfig &rc) noexcept {
    return static_cast<std::size_t>(rc.len_l_bar) * rc.len_l_prime;
}

static_assert(
        max_symbols(std::ranges::max(CSI_RS_ROW_TABLE, {}, max_symbols)) ==
                MAX_CSI_RS_SYMBOLS_PER_RESOURCE,
        "MAX_CSI_RS_SYMBOLS_PER_RESOURCE must hold every symbol any row occupies");

/// Get row configuration (internal helper)
[[nodiscard]] const CsiRsRowConfig *get_row_config(const std::uint8_t row) {
    if (row == 0 || row > MAX_CSI_RS_ROW) {
        return nullptr;
    }
    // cppcheck-suppress containerOutOfBounds ; row is validated above, table has 19 elements (0-18)
    return &CSI_RS_ROW_TABLE.at(row);
}

/// Extract ki values from frequency domain bitmap
void extract_ki_values(
        const std::uint16_t freq_domain,
        const CsiRsRowConfig &row_config,
        const std::uint8_t row,
        std::span<std::uint8_t> ki_out) {
    // Row identifiers that determine scaling behavior
    static constexpr std::uint8_t ROW_ID_NO_SCALE_1 = 1;
    static constexpr std::uint8_t ROW_ID_NO_SCALE_2 = 2;
    static constexpr std::uint8_t ROW_ID_SCALE_BY_4 = 4;
    // Scale factors applied to ki values
    static constexpr std::uint8_t K_SCALE_2 = 2;
    static constexpr std::uint8_t K_SCALE_4 = 4;

    std::uint8_t ki_idx = 0;
    for (std::uint8_t bit = 0; bit < row_config.max_k_bits && ki_idx < row_config.max_k; ++bit) {
        if ((freq_domain & (1U << bit)) != 0) {
            std::uint8_t ki_value = bit;
            // Apply row-specific scaling:
            // - Rows 1, 2: no scaling (ki_value = bit)
            // - Row 4: scale by 4
            // - All other rows (3, 5-18): scale by 2
            if (row == ROW_ID_SCALE_BY_4) {
                ki_value = static_cast<std::uint8_t>(K_SCALE_4 * ki_value);
            } else if (row != ROW_ID_NO_SCALE_1 && row != ROW_ID_NO_SCALE_2) {
                ki_value = static_cast<std::uint8_t>(K_SCALE_2 * ki_value);
            }
            gsl_lite::at(ki_out, ki_idx++) = ki_value;
        }
    }
}

/// Compute RE/symbol masks and per-CDM-group info
void compute_re_and_symbol_masks(
        const CsiRsRowConfig &row_config,
        const std::array<std::uint8_t, MAX_K_INDICES> &ki,
        const std::array<std::uint8_t, 2> &li,
        CsiRsReMaskResult &result) {
    static constexpr std::uint8_t RES_PER_PRB = 12;
    std::uint8_t max_cdm_group_seen = 0;

    for (std::uint8_t l_bar = 0; l_bar < row_config.len_l_bar; ++l_bar) {
        for (std::uint8_t k_bar = 0; k_bar < row_config.len_k_bar; ++k_bar) {
            const auto cdm_group = row_config.cdm_group_indices.at(k_bar);
            if (cdm_group >= max_cdm_group_seen) {
                max_cdm_group_seen = static_cast<std::uint8_t>(cdm_group + 1);
            }

            for (std::uint8_t l_prime = 0; l_prime < row_config.len_l_prime; ++l_prime) {
                const auto l_idx = row_config.l_indices.at(l_bar);
                const auto l = static_cast<std::uint8_t>(
                        li.at(l_idx) + row_config.l_offsets.at(l_bar) + l_prime);
                result.symbol_mask |= static_cast<std::uint16_t>(1U << l);

                for (std::uint8_t k_prime = 0; k_prime < row_config.len_k_prime; ++k_prime) {
                    const auto k_idx = row_config.k_indices.at(k_bar);
                    const auto k = static_cast<std::uint8_t>(
                            ki.at(k_idx) + row_config.k_offsets.at(k_bar) + k_prime);
                    const auto re_bit = static_cast<std::uint16_t>(1U << (RES_PER_PRB - k - 1U));
                    result.cdm_groups.at(cdm_group).re_mask |= re_bit;
                    result.combined_re_mask |= re_bit;
                }
            }
        }
    }

    result.num_cdm_groups = max_cdm_group_seen;
    for (std::uint8_t g = 0; g < result.num_cdm_groups; ++g) {
        result.cdm_groups.at(g).first_port_index =
                static_cast<std::uint8_t>(g * row_config.cdm_group_size);
        result.cdm_groups.at(g).num_ports_in_group = row_config.cdm_group_size;
    }
}

} // namespace

tl::expected<CsiRsReMaskResult, CsiRsError> compute_csi_rs_re_mask(const CsiRsParams &params) {
    static constexpr std::uint8_t MAX_SYMBOL = 13;

    // Validate row range
    if (params.row == 0 || params.row > MAX_CSI_RS_ROW) {
        return tl::unexpected{CsiRsError::InvalidRow};
    }

    const auto *row_config = get_row_config(params.row);
    if (row_config == nullptr) {
        return tl::unexpected{CsiRsError::InvalidRow};
    }

    // Mask frequency domain to valid bits for this row
    const auto masked_freq =
            static_cast<std::uint16_t>(params.freq_domain & ((1U << row_config->max_k_bits) - 1U));

    // Validate frequency domain is not empty
    if (masked_freq == 0) {
        return tl::unexpected{CsiRsError::InvalidFreqDomain};
    }

    // Validate symbol positions
    if (params.symb_l0 > MAX_SYMBOL) {
        return tl::unexpected{CsiRsError::InvalidSymbol};
    }
    if (row_config->max_l > 1 && params.symb_l1 > MAX_SYMBOL) {
        return tl::unexpected{CsiRsError::InvalidSymbol};
    }

    // Limit frequency domain to max_k set bits
    std::uint16_t freq_domain_limited = masked_freq;
    if (std::popcount(freq_domain_limited) > row_config->max_k) {
        std::uint16_t filtered = 0;
        std::uint8_t count = 0;
        std::uint16_t temp = freq_domain_limited;
        while (temp != 0 && count < row_config->max_k) {
            const auto pos = static_cast<std::uint32_t>(std::countr_zero(temp));
            filtered |= static_cast<std::uint16_t>(1U << pos);
            temp &= static_cast<std::uint16_t>(~(1U << pos));
            ++count;
        }
        freq_domain_limited = filtered;
    }

    // Extract and scale ki values
    std::array<std::uint8_t, MAX_K_INDICES> ki{};
    extract_ki_values(freq_domain_limited, *row_config, params.row, ki);

    // Symbol array (l0 and l1)
    const std::array<std::uint8_t, 2> li = {
            params.symb_l0, static_cast<std::uint8_t>(row_config->max_l > 1 ? params.symb_l1 : 0U)};

    CsiRsReMaskResult result{};
    result.num_ports = row_config->num_ports;

    compute_re_and_symbol_masks(*row_config, ki, li, result);

    return result;
}

tl::expected<std::uint8_t, CsiRsError> get_csi_rs_num_ports(const std::uint8_t row) {
    if (row == 0 || row > MAX_CSI_RS_ROW) {
        return tl::unexpected{CsiRsError::InvalidRow};
    }
    return CSI_RS_ROW_TABLE.at(row).num_ports;
}

tl::expected<CsiRsPortMap, CsiRsError> compute_csi_rs_port_map(const CsiRsParams &params) {
    // Get CDM group RE masks from compute_csi_rs_re_mask
    const auto re_result = compute_csi_rs_re_mask(params);
    if (!re_result) {
        return tl::unexpected{re_result.error()};
    }

    const auto *rc = get_row_config(params.row);
    if (rc == nullptr) {
        return tl::unexpected{CsiRsError::InvalidRow};
    }
    if (rc->len_k_bar == 0) {
        return tl::unexpected{CsiRsError::InvalidRow};
    }
    const std::array<std::uint8_t, 2> li = {
            params.symb_l0, static_cast<std::uint8_t>(rc->max_l > 1 ? params.symb_l1 : 0U)};

    CsiRsPortMap map{};
    map.num_ports = rc->num_ports;

    // Validate row config array bounds before the per-port loop.
    // max_position = (num_ports - 1) / cdm_group_size, max_l_bar = max_position / len_k_bar.
    const auto max_position = static_cast<std::uint8_t>((rc->num_ports - 1) / rc->cdm_group_size);
    const auto max_l_bar = static_cast<std::uint8_t>(max_position / rc->len_k_bar);
    if (rc->num_ports > map.ports.size() || rc->len_k_bar > rc->cdm_group_indices.size() ||
        max_l_bar >= rc->l_indices.size() || max_l_bar >= rc->l_offsets.size()) {
        return tl::unexpected{CsiRsError::InvalidRow};
    }
    // Validate l_indices point into the 2-element li array
    for (std::uint8_t i = 0; i <= max_l_bar; ++i) {
        // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-constant-array-index)
        if (rc->l_indices[i] >= li.size()) {
            return tl::unexpected{CsiRsError::InvalidSymbol};
        }
    }

    // NOLINTBEGIN(cppcoreguidelines-pro-bounds-constant-array-index)
    for (std::uint8_t port = 0; port < map.num_ports; ++port) {
        const auto position = static_cast<std::uint8_t>(port / rc->cdm_group_size);
        const auto l_bar = static_cast<std::uint8_t>(position / rc->len_k_bar);
        const auto k_bar = static_cast<std::uint8_t>(position % rc->len_k_bar);

        const auto cdm_group = rc->cdm_group_indices[k_bar];
        if (cdm_group >= re_result->cdm_groups.size()) {
            return tl::unexpected{CsiRsError::InvalidRow};
        }
        map.ports[port].re_mask = re_result->cdm_groups[cdm_group].re_mask;

        std::uint16_t sym_mask = 0;
        for (std::uint8_t l_prime = 0; l_prime < rc->len_l_prime; ++l_prime) {
            const auto l_idx = rc->l_indices[l_bar];
            const auto l = static_cast<std::uint8_t>(li[l_idx] + rc->l_offsets[l_bar] + l_prime);
            sym_mask |= static_cast<std::uint16_t>(1U << l);
        }
        map.ports[port].symbol_mask = sym_mask;
    }
    // NOLINTEND(cppcoreguidelines-pro-bounds-constant-array-index)

    return map;
}

} // namespace aerial::oran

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

#include <array>
#include <cstddef>
#include <cstdint>

#include <tl/expected.hpp>

#include "oran/srs_utils.hpp"

namespace aerial::oran {

namespace {

/// Maximum C_SRS configuration index
constexpr std::uint8_t MAX_CONFIG_INDEX = 63;

/// Maximum B_SRS bandwidth index
constexpr std::uint8_t MAX_BANDWIDTH_INDEX = 3;

/// Number of C_SRS configurations
constexpr std::size_t CONFIG_TABLE_SIZE = 64;

/// Number of B_SRS indices per configuration
constexpr std::size_t BANDWIDTH_INDICES_PER_CONFIG = 4;

// Compile-time consistency checks between table dimensions and index limits
static_assert(
        CONFIG_TABLE_SIZE == static_cast<std::size_t>(MAX_CONFIG_INDEX) + 1,
        "SRS_BW_CONFIG_TABLE rows must match MAX_CONFIG_INDEX+1");
static_assert(
        BANDWIDTH_INDICES_PER_CONFIG == static_cast<std::size_t>(MAX_BANDWIDTH_INDEX) + 1,
        "SRS_BW_CONFIG_TABLE columns must match MAX_BANDWIDTH_INDEX+1");

/// SRS num_symbols index to actual symbol count (3GPP TS 38.211)
constexpr std::array<std::uint8_t, 4> SRS_NUM_SYMBOLS = {1, 2, 4, 8};

/// SRS repetition factor index to actual factor (3GPP TS 38.211)
/// Index 3 maps to 1 (repetitionFactor=n1 per spec)
constexpr std::array<std::uint8_t, 4> SRS_REP_FACTOR = {1, 2, 4, 1};

/// 3GPP TS 38.211 Table 6.4.1.4.3-1: SRS bandwidth configuration
/// Indexed by [config_index][bandwidth_index] -> {m_SRS, N_b}
// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)
constexpr std::array<std::array<SrsBandwidthEntry, BANDWIDTH_INDICES_PER_CONFIG>, CONFIG_TABLE_SIZE>
        SRS_BW_CONFIG_TABLE = {{
                {{{4, 1}, {4, 1}, {4, 1}, {4, 1}}},       // C_SRS = 0
                {{{8, 1}, {4, 2}, {4, 1}, {4, 1}}},       // C_SRS = 1
                {{{12, 1}, {4, 3}, {4, 1}, {4, 1}}},      // C_SRS = 2
                {{{16, 1}, {4, 4}, {4, 1}, {4, 1}}},      // C_SRS = 3
                {{{16, 1}, {8, 2}, {4, 2}, {4, 1}}},      // C_SRS = 4
                {{{20, 1}, {4, 5}, {4, 1}, {4, 1}}},      // C_SRS = 5
                {{{24, 1}, {4, 6}, {4, 1}, {4, 1}}},      // C_SRS = 6
                {{{24, 1}, {12, 2}, {4, 3}, {4, 1}}},     // C_SRS = 7
                {{{28, 1}, {4, 7}, {4, 1}, {4, 1}}},      // C_SRS = 8
                {{{32, 1}, {16, 2}, {8, 2}, {4, 2}}},     // C_SRS = 9
                {{{36, 1}, {12, 3}, {4, 3}, {4, 1}}},     // C_SRS = 10
                {{{40, 1}, {20, 2}, {4, 5}, {4, 1}}},     // C_SRS = 11
                {{{48, 1}, {16, 3}, {8, 2}, {4, 2}}},     // C_SRS = 12
                {{{48, 1}, {24, 2}, {12, 2}, {4, 3}}},    // C_SRS = 13
                {{{52, 1}, {4, 13}, {4, 1}, {4, 1}}},     // C_SRS = 14
                {{{56, 1}, {28, 2}, {4, 7}, {4, 1}}},     // C_SRS = 15
                {{{60, 1}, {20, 3}, {4, 5}, {4, 1}}},     // C_SRS = 16
                {{{64, 1}, {32, 2}, {16, 2}, {4, 4}}},    // C_SRS = 17
                {{{72, 1}, {24, 3}, {12, 2}, {4, 3}}},    // C_SRS = 18
                {{{72, 1}, {36, 2}, {12, 3}, {4, 3}}},    // C_SRS = 19
                {{{76, 1}, {4, 19}, {4, 1}, {4, 1}}},     // C_SRS = 20
                {{{80, 1}, {40, 2}, {20, 2}, {4, 5}}},    // C_SRS = 21
                {{{88, 1}, {44, 2}, {4, 11}, {4, 1}}},    // C_SRS = 22
                {{{96, 1}, {32, 3}, {16, 2}, {4, 4}}},    // C_SRS = 23
                {{{96, 1}, {48, 2}, {24, 2}, {4, 6}}},    // C_SRS = 24
                {{{104, 1}, {52, 2}, {4, 13}, {4, 1}}},   // C_SRS = 25
                {{{112, 1}, {56, 2}, {28, 2}, {4, 7}}},   // C_SRS = 26
                {{{120, 1}, {60, 2}, {20, 3}, {4, 5}}},   // C_SRS = 27
                {{{120, 1}, {40, 3}, {8, 5}, {4, 2}}},    // C_SRS = 28
                {{{120, 1}, {24, 5}, {12, 2}, {4, 3}}},   // C_SRS = 29
                {{{128, 1}, {64, 2}, {32, 2}, {4, 8}}},   // C_SRS = 30
                {{{128, 1}, {64, 2}, {16, 4}, {4, 4}}},   // C_SRS = 31
                {{{128, 1}, {16, 8}, {8, 2}, {4, 2}}},    // C_SRS = 32
                {{{132, 1}, {44, 3}, {4, 11}, {4, 1}}},   // C_SRS = 33
                {{{136, 1}, {68, 2}, {4, 17}, {4, 1}}},   // C_SRS = 34
                {{{144, 1}, {72, 2}, {36, 2}, {4, 9}}},   // C_SRS = 35
                {{{144, 1}, {48, 3}, {24, 2}, {12, 2}}},  // C_SRS = 36
                {{{144, 1}, {48, 3}, {16, 3}, {4, 4}}},   // C_SRS = 37
                {{{144, 1}, {16, 9}, {8, 2}, {4, 2}}},    // C_SRS = 38
                {{{152, 1}, {76, 2}, {4, 19}, {4, 1}}},   // C_SRS = 39
                {{{160, 1}, {80, 2}, {40, 2}, {4, 10}}},  // C_SRS = 40
                {{{160, 1}, {80, 2}, {20, 4}, {4, 5}}},   // C_SRS = 41
                {{{160, 1}, {32, 5}, {16, 2}, {4, 4}}},   // C_SRS = 42
                {{{168, 1}, {84, 2}, {28, 3}, {4, 7}}},   // C_SRS = 43
                {{{176, 1}, {88, 2}, {44, 2}, {4, 11}}},  // C_SRS = 44
                {{{184, 1}, {92, 2}, {4, 23}, {4, 1}}},   // C_SRS = 45
                {{{192, 1}, {96, 2}, {48, 2}, {4, 12}}},  // C_SRS = 46
                {{{192, 1}, {96, 2}, {24, 4}, {4, 6}}},   // C_SRS = 47
                {{{192, 1}, {64, 3}, {16, 4}, {4, 4}}},   // C_SRS = 48
                {{{192, 1}, {24, 8}, {8, 3}, {4, 2}}},    // C_SRS = 49
                {{{208, 1}, {104, 2}, {52, 2}, {4, 13}}}, // C_SRS = 50
                {{{216, 1}, {108, 2}, {36, 3}, {4, 9}}},  // C_SRS = 51
                {{{224, 1}, {112, 2}, {56, 2}, {4, 14}}}, // C_SRS = 52
                {{{240, 1}, {120, 2}, {60, 2}, {4, 15}}}, // C_SRS = 53
                {{{240, 1}, {80, 3}, {20, 4}, {4, 5}}},   // C_SRS = 54
                {{{240, 1}, {48, 5}, {16, 3}, {8, 2}}},   // C_SRS = 55
                {{{240, 1}, {24, 10}, {12, 2}, {4, 3}}},  // C_SRS = 56
                {{{256, 1}, {128, 2}, {64, 2}, {4, 16}}}, // C_SRS = 57
                {{{256, 1}, {128, 2}, {32, 4}, {4, 8}}},  // C_SRS = 58
                {{{256, 1}, {16, 16}, {8, 2}, {4, 2}}},   // C_SRS = 59
                {{{264, 1}, {132, 2}, {44, 3}, {4, 11}}}, // C_SRS = 60
                {{{272, 1}, {136, 2}, {68, 2}, {4, 17}}}, // C_SRS = 61
                {{{272, 1}, {68, 4}, {4, 17}, {4, 1}}},   // C_SRS = 62
                {{{272, 1}, {16, 17}, {8, 2}, {4, 2}}},   // C_SRS = 63
        }};
// NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

} // namespace

tl::expected<SrsBandwidthEntry, SrsError>
get_srs_bandwidth(const std::uint8_t config_index, const std::uint8_t bandwidth_index) noexcept {
    if (config_index > MAX_CONFIG_INDEX) {
        return tl::unexpected{SrsError::InvalidConfigIndex};
    }
    if (bandwidth_index > MAX_BANDWIDTH_INDEX) {
        return tl::unexpected{SrsError::InvalidBandwidthIndex};
    }

    // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-constant-array-index)
    return SRS_BW_CONFIG_TABLE[config_index][bandwidth_index];
}

tl::expected<SrsAllocation, SrsError> calculate_srs_allocation(const SrsAllocationParams &params) {
    // Validate C_SRS / B_SRS before accumulating over b = 0..B_SRS.
    const auto top = get_srs_bandwidth(params.config_index, params.bandwidth_index);
    if (!top) {
        return tl::unexpected{top.error()};
    }

    SrsAllocation alloc{};
    alloc.rb_start = params.frequency_shift;
    const std::uint32_t n_srs = params.slot_offset + static_cast<std::uint32_t>(params.hop_index);

    for (std::uint8_t b = 0; b <= params.bandwidth_index; ++b) {
        const auto entry = get_srs_bandwidth(params.config_index, b);
        if (!entry) {
            return tl::unexpected{entry.error()};
        }
        if (entry->n_b == 0 || entry->m_srs == 0) {
            return tl::unexpected{SrsError::InvalidBandwidthIndex};
        }

        std::uint32_t n_b = 0;
        if (params.frequency_hopping >= params.bandwidth_index || b <= params.frequency_hopping) {
            n_b = (4U * params.frequency_position / entry->m_srs) % entry->n_b;
        } else {
            // b > b_hop: F_b(n_SRS) per 38.211 / calc_start_prb.
            std::uint32_t pi_bm1 = 1;
            for (auto b_prime = static_cast<std::uint8_t>(params.frequency_hopping + 1);
                 b_prime <= static_cast<std::uint8_t>(b - 1);
                 ++b_prime) {
                const auto mid = get_srs_bandwidth(params.config_index, b_prime);
                if (!mid) {
                    return tl::unexpected{mid.error()};
                }
                pi_bm1 *= mid->n_b;
            }
            const std::uint32_t pi_b = pi_bm1 * entry->n_b;
            std::uint32_t f_b = 0;
            if ((entry->n_b % 2U) == 0U) {
                f_b = (entry->n_b / 2U) * ((n_srs % pi_b) / pi_bm1) +
                      ((n_srs % pi_b) / (2U * pi_bm1));
            } else {
                f_b = (entry->n_b / 2U) * (n_srs / pi_bm1);
            }
            n_b = (f_b + (4U * params.frequency_position / entry->m_srs)) % entry->n_b;
        }
        alloc.rb_start = static_cast<std::uint16_t>(alloc.rb_start + entry->m_srs * n_b);
        alloc.rb_size = entry->m_srs;
    }
    return alloc;
}

std::uint32_t calculate_srs_slot_offset(const SrsSlotOffsetParams &params) noexcept {
    // Aperiodic SRS (resource_type=0): n_SRS_base = 0; hop_index is applied later.
    if (params.resource_type == 0) {
        return 0;
    }

    // Periodic or semi-persistent SRS
    // Guard against invalid indices
    if (params.num_symbols_idx >= SRS_NUM_SYMBOLS.size() ||
        params.num_repetitions_idx >= SRS_REP_FACTOR.size()) {
        return 0;
    }

    // Guard against division by zero
    if (params.t_srs == 0) {
        return 0;
    }

    // NOLINTBEGIN(cppcoreguidelines-pro-bounds-constant-array-index)
    const std::uint8_t num_symbols = SRS_NUM_SYMBOLS[params.num_symbols_idx];
    const std::uint8_t rep_factor = SRS_REP_FACTOR[params.num_repetitions_idx];
    // NOLINTEND(cppcoreguidelines-pro-bounds-constant-array-index)

    // Guard against division by zero (shouldn't happen with valid table)
    if (rep_factor == 0) {
        return 0;
    }

    const std::uint8_t n_hops_in_slot = num_symbols / rep_factor;

    // Guard against unsigned underflow: absolute_slot must be >= t_offset
    if (params.absolute_slot < params.t_offset) {
        return 0;
    }

    // slot_idx = absolute_slot - t_offset
    // n_SRS = (slot_idx / t_srs) * n_hops_in_slot
    // For first hop (hop_idx = 0), we don't add hop_idx
    const std::uint64_t slot_idx = params.absolute_slot - params.t_offset;
    const std::uint64_t n_srs = (slot_idx / params.t_srs) * n_hops_in_slot;

    return static_cast<std::uint32_t>(n_srs);
}

std::uint8_t srs_num_symbols_from_index(const std::uint8_t index) noexcept {
    // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-constant-array-index)
    return (index < SRS_NUM_SYMBOLS.size()) ? SRS_NUM_SYMBOLS[index] : 0;
}

std::uint8_t srs_rep_factor_from_index(const std::uint8_t index) noexcept {
    // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-constant-array-index)
    return (index < SRS_REP_FACTOR.size()) ? SRS_REP_FACTOR[index] : 0;
}

} // namespace aerial::oran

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
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>

#include <tl/expected.hpp>

#include "oran/pdcch_utils.hpp"

namespace aerial::oran {

std::uint16_t count_coreset_rb_groups(
        const std::array<std::uint8_t, CORESET_FREQ_BITMAP_BYTES> &freq_domain_resource) {
    std::uint16_t count = 0;
    for (const auto byte : freq_domain_resource) {
        // cppcheck-suppress useStlAlgorithm ; std::accumulate with popcount is less readable
        count += static_cast<std::uint16_t>(std::popcount(byte));
    }
    return count;
}

std::uint8_t find_coreset_first_rb_group(
        const std::array<std::uint8_t, CORESET_FREQ_BITMAP_BYTES> &freq_domain_resource) {
    static constexpr std::uint8_t BITS_PER_BYTE = 8;

    for (std::size_t byte_idx = 0; byte_idx < CORESET_FREQ_BITMAP_BYTES; ++byte_idx) {
        const auto byte_val = freq_domain_resource.at(byte_idx);
        if (byte_val != 0) {
            const auto bit = static_cast<std::uint8_t>(std::countl_zero(byte_val));
            const auto bit_position = static_cast<std::uint8_t>(byte_idx * BITS_PER_BYTE + bit);
            return (bit_position < CORESET_BITMAP_MAX_BITS) ? bit_position
                                                            : CORESET_BITMAP_MAX_BITS;
        }
    }
    return CORESET_BITMAP_MAX_BITS;
}

tl::expected<CoresetBitmapResult, PdcchError> parse_coreset_bitmap(
        const std::array<std::uint8_t, CORESET_FREQ_BITMAP_BYTES> &freq_domain_resource,
        const std::uint16_t bwp_start) {
    const std::uint16_t num_rb_groups = count_coreset_rb_groups(freq_domain_resource);
    if (num_rb_groups == 0) {
        return tl::unexpected{PdcchError::EmptyBitmap};
    }

    const std::uint8_t first_rb_group = find_coreset_first_rb_group(freq_domain_resource);

    return CoresetBitmapResult{
            .num_rb_groups = num_rb_groups,
            .first_rb_group = first_rb_group,
            .rb_start =
                    static_cast<std::uint16_t>(bwp_start + (first_rb_group * CORESET_RBS_PER_BIT)),
            .rb_size = static_cast<std::uint16_t>(num_rb_groups * CORESET_RBS_PER_BIT)};
}

namespace {

[[nodiscard]] std::uint64_t pack_coreset_freq_domain(
        const std::array<std::uint8_t, CORESET_FREQ_BITMAP_BYTES> &freq_domain_resource) {
    static constexpr std::uint8_t MSBYTE_SHIFT = 56;
    static constexpr std::uint8_t BITS_PER_BYTE = 8;

    std::uint64_t packed{};
    for (std::size_t i = 0; i < CORESET_FREQ_BITMAP_BYTES; ++i) {
        packed |= static_cast<std::uint64_t>(freq_domain_resource.at(i))
                  << (MSBYTE_SHIFT - (i * BITS_PER_BYTE));
    }
    return packed;
}

/// CCE-to-REG logical bundle index. Non-interleaved is identity; interleaved
/// applies the row-column map with shift, then wraps in the CORESET.
[[nodiscard]] std::uint32_t mapped_logical_bundle_id(
        const std::uint32_t logical_bundle,
        const bool interleaved,
        const std::uint32_t interleaver_size,
        const std::uint32_t columns,
        const std::uint32_t shift_index,
        const std::uint32_t n_bundle) {
    if (!interleaved) {
        return logical_bundle;
    }
    const auto c = logical_bundle / interleaver_size;
    const auto r = logical_bundle % interleaver_size;
    return (r * columns + c + shift_index) % n_bundle;
}

/// Build the logical-to-physical bundle table from the set bits of the CORESET
/// bitmap. Each set bit owns `bundles_per_coreset_bit` consecutive bundles.
void build_bundle_table(
        const std::uint64_t coreset_map,
        const std::uint32_t rb_coreset,
        const std::uint32_t bundles_per_coreset_bit,
        std::array<std::uint32_t, MAX_PDCCH_BUNDLES> &bundle_table) {
    std::uint32_t log_bundle_id = 0;
    std::uint32_t phy_bundle_id = 0;
    for (std::uint32_t i = 0; i < rb_coreset; ++i) {
        const auto bit_set = ((coreset_map >> (rb_coreset - i - 1U)) & 0x1U) != 0U;
        if (bit_set) {
            for (std::uint32_t j = 0; j < bundles_per_coreset_bit; ++j) {
                bundle_table.at(log_bundle_id + j) = phy_bundle_id + j;
            }
            log_bundle_id += bundles_per_coreset_bit;
        }
        phy_bundle_id += bundles_per_coreset_bit;
    }
}

/// Mark every physical bundle covered by a DCI's CCEs, recording the DCI index
/// so run building can split on DCI boundaries.
// NOLINTBEGIN(bugprone-easily-swappable-parameters) REG/L-size parameters mirror the 38.211
// interleaver layout; grouping them would obscure the formula
void mark_used_bundles(
        const std::span<const PdcchDciCceAlloc> dcis,
        const std::uint32_t n_cce,
        const std::uint32_t n_bundle,
        const std::uint32_t bundles_per_cce,
        const bool interleaved,
        const std::uint32_t interleaver_size,
        const std::uint32_t columns,
        const std::uint32_t shift_index,
        const std::array<std::uint32_t, MAX_PDCCH_BUNDLES> &bundle_table,
        std::array<std::uint8_t, MAX_PDCCH_BUNDLES> &used_bundle_map,
        std::array<std::uint8_t, MAX_PDCCH_BUNDLES> &used_bundle_dci_map) {
    for (std::size_t dci_idx = 0; dci_idx < dcis.size(); ++dci_idx) {
        const auto &dci = dcis[dci_idx];
        const auto dci_index = static_cast<std::uint8_t>(dci_idx);
        const auto al = static_cast<std::uint32_t>(dci.aggregation_level);
        const auto cce0 = static_cast<std::uint32_t>(dci.cce_index);
        if ((al == 0U) || (cce0 >= n_cce) || (al > (n_cce - cce0))) {
            continue;
        }
        for (std::uint32_t j = 0; j < al; ++j) {
            for (std::uint32_t used_bundle = 0; used_bundle < bundles_per_cce; ++used_bundle) {
                const auto src_bundle = bundles_per_cce * (cce0 + j) + used_bundle;
                // Interleaver modulo is defined only for logical x in [0, n_bundle).
                if (src_bundle >= n_bundle) {
                    continue;
                }
                const auto mapped = mapped_logical_bundle_id(
                        src_bundle, interleaved, interleaver_size, columns, shift_index, n_bundle);
                const auto phy = bundle_table.at(mapped);
                used_bundle_map.at(phy) = 1U;
                used_bundle_dci_map.at(phy) = dci_index;
            }
        }
    }
}
// NOLINTEND(bugprone-easily-swappable-parameters)

/// Walk the physical bundles and coalesce consecutive used bundles sharing a DCI
/// index into PRB runs. Returns the number of runs written, or 0 when out_runs
/// would overflow.
[[nodiscard]] std::size_t collect_prb_runs(
        const std::uint32_t n_bundle_phy,
        const std::uint16_t prbs_per_bundle,
        const std::uint16_t bwp_start,
        const std::array<std::uint8_t, MAX_PDCCH_BUNDLES> &used_bundle_map,
        const std::array<std::uint8_t, MAX_PDCCH_BUNDLES> &used_bundle_dci_map,
        const std::span<CoresetPrbRun> out_runs) {
    std::size_t n_runs = 0;
    std::uint32_t n_run_bundles = 0;
    CoresetPrbRun prb_run{};
    const auto add_run = [&]() -> bool {
        if (n_run_bundles == 0) {
            return true;
        }
        if (n_runs >= out_runs.size()) {
            return false;
        }
        prb_run.rb_size = static_cast<std::uint16_t>(
                static_cast<std::uint32_t>(prbs_per_bundle) * n_run_bundles);
        out_runs[n_runs] = prb_run;
        ++n_runs;
        n_run_bundles = 0;
        return true;
    };

    for (std::uint32_t phy = 0; phy < n_bundle_phy; ++phy) {
        if (used_bundle_map.at(phy) == 1U) {
            const auto dci_index = used_bundle_dci_map.at(phy);
            if (n_run_bundles == 0) {
                prb_run.rb_start = static_cast<std::uint16_t>(
                        (phy * static_cast<std::uint32_t>(prbs_per_bundle)) + bwp_start);
                prb_run.dci_index = dci_index;
            } else if (dci_index != prb_run.dci_index) {
                if (!add_run()) {
                    return 0;
                }
                prb_run.rb_start = static_cast<std::uint16_t>(
                        (phy * static_cast<std::uint32_t>(prbs_per_bundle)) + bwp_start);
                prb_run.dci_index = dci_index;
            }
            ++n_run_bundles;
        } else if (!add_run()) {
            return 0;
        }
    }
    if (!add_run()) {
        return 0;
    }
    return n_runs;
}

} // namespace

// NOLINTNEXTLINE(readability-function-cognitive-complexity) CCE-to-PRB run building walks
// interleaver and DCI-boundary state; splitting would obscure the mapping
std::size_t map_used_cces_to_prb_runs(
        const CoresetCceMapParams &params,
        const std::span<const PdcchDciCceAlloc> dcis,
        const std::span<CoresetPrbRun> out_runs) {
    const auto n_sym = static_cast<std::uint32_t>(params.n_sym);
    const auto bundle_size = static_cast<std::uint32_t>(params.bundle_size);
    if ((n_sym == 0U) || (bundle_size == 0U)) {
        return 0;
    }
    // L in {2, 3, 6} and must divide evenly so bundle_size / n_sym and
    // 6 / bundle_size do not truncate.
    if (((bundle_size != 2U) && (bundle_size != 3U) && (bundle_size != CORESET_RBS_PER_BIT)) ||
        ((bundle_size % n_sym) != 0U)) {
        return 0;
    }
    const auto interleaved = params.cce_reg_mapping_type != 0U;
    const auto interleaver_size = static_cast<std::uint32_t>(params.interleaver_size);
    if (interleaved && ((interleaver_size != 2U) && (interleaver_size != 3U) &&
                        (interleaver_size != CORESET_RBS_PER_BIT))) {
        return 0;
    }
    const auto prbs_per_bundle = static_cast<std::uint16_t>(bundle_size / n_sym);
    const std::uint64_t freq = pack_coreset_freq_domain(params.freq_domain_resource);
    if (freq == 0U) {
        return 0;
    }

    static constexpr std::uint32_t UINT64_BITS = 64U;
    const auto rb_coreset = UINT64_BITS - static_cast<std::uint32_t>(std::countr_zero(freq));
    const auto coreset_map = freq >> (UINT64_BITS - rb_coreset);
    const auto n_cce = static_cast<std::uint32_t>(std::popcount(freq)) * n_sym;
    const auto bundles_per_coreset_bit =
            (static_cast<std::uint32_t>(CORESET_RBS_PER_BIT) * n_sym) / bundle_size;
    const auto n_bundle = n_cce * bundles_per_coreset_bit / n_sym;
    const auto n_bundle_phy = rb_coreset * bundles_per_coreset_bit;
    if ((n_bundle == 0U) || (n_bundle > MAX_PDCCH_BUNDLES) || (n_bundle_phy > MAX_PDCCH_BUNDLES)) {
        return 0;
    }
    // C = n_bundle / R must be an integer; otherwise columns truncates.
    if (interleaved && ((n_bundle % interleaver_size) != 0U)) {
        return 0;
    }

    const auto shift_index = static_cast<std::uint32_t>(params.shift_index);
    const auto interleaver_span = bundle_size * interleaver_size;
    const auto columns =
            interleaved
                    ? ((n_cce * static_cast<std::uint32_t>(CORESET_RBS_PER_BIT)) / interleaver_span)
                    : 1U;

    std::array<std::uint32_t, MAX_PDCCH_BUNDLES> bundle_table{};
    build_bundle_table(coreset_map, rb_coreset, bundles_per_coreset_bit, bundle_table);

    const auto bundles_per_cce = static_cast<std::uint32_t>(CORESET_RBS_PER_BIT) / bundle_size;

    std::array<std::uint8_t, MAX_PDCCH_BUNDLES> used_bundle_map{};
    std::array<std::uint8_t, MAX_PDCCH_BUNDLES> used_bundle_dci_map{};
    mark_used_bundles(
            dcis,
            n_cce,
            n_bundle,
            bundles_per_cce,
            interleaved,
            interleaver_size,
            columns,
            shift_index,
            bundle_table,
            used_bundle_map,
            used_bundle_dci_map);

    return collect_prb_runs(
            n_bundle_phy,
            prbs_per_bundle,
            params.bwp_start,
            used_bundle_map,
            used_bundle_dci_map,
            out_runs);
}

} // namespace aerial::oran

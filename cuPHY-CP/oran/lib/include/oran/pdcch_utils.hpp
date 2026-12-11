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

#ifndef AERIAL_ORAN_PDCCH_UTILS_HPP
#define AERIAL_ORAN_PDCCH_UTILS_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

#include <tl/expected.hpp>
#include <wise_enum.h>

#include "oran/oran_export.hpp"

namespace aerial::oran {

/// CORESET frequency domain bitmap size (45 bits = 6 bytes)
inline constexpr std::size_t CORESET_FREQ_BITMAP_BYTES = 6U;

/// RBs per CORESET bitmap bit (each bit represents 6 RBs)
inline constexpr std::uint16_t CORESET_RBS_PER_BIT = 6U;

/// Maximum bit position in CORESET bitmap (45 bits total)
inline constexpr std::uint8_t CORESET_BITMAP_MAX_BITS = 45U;

/// Matches `CUPHY_PDCCH_MAX_DCIS_PER_CORESET`.
inline constexpr std::size_t MAX_PDCCH_DCIS_PER_CORESET = 91U;

/// Capacity of the CCE-to-REG bundle tables for one CORESET
inline constexpr std::size_t MAX_PDCCH_BUNDLES = 276U;

/// Capacity of the output run list for one CORESET.
/// A run breaks at every unused-CCE gap and every DCI-index change, so the
/// bound is the physical bundle count (at most `MAX_PDCCH_BUNDLES`).
inline constexpr std::size_t MAX_PDCCH_PRB_RUNS = MAX_PDCCH_BUNDLES;

/// Error type for PDCCH/CORESET operations
enum class [[nodiscard]] PdcchError : std::uint8_t {
    EmptyBitmap //!< No bits set in frequency domain bitmap
};

/// Result of CORESET bitmap parsing
struct CoresetBitmapResult final {
    std::uint16_t num_rb_groups{}; //!< Number of 6-RB groups allocated (set bits)
    std::uint8_t first_rb_group{}; //!< Bit position of first set bit (0-44), or 45 if none
    std::uint16_t rb_start{};      //!< Starting RB (first_rb_group * 6 + bwp_start)
    std::uint16_t rb_size{};       //!< Total RBs allocated (num_rb_groups * 6)
};

/// One contiguous Type-1 PDCCH PRB run (used CCE/REG bundles, unused CCEs omitted)
struct CoresetPrbRun final {
    std::uint16_t rb_start{}; //!< First PRB of this used run
    std::uint16_t rb_size{};  //!< Number of PRBs in this used run
    std::uint8_t dci_index{}; //!< DCI index in the FAPI PDCCH PDU (for per-run beams/PMI)
};

/// FAPI CORESET CCE-to-REG fields needed to mark used bundles
struct CoresetCceMapParams final {
    std::array<std::uint8_t, CORESET_FREQ_BITMAP_BYTES> freq_domain_resource{};
    std::uint16_t bwp_start{};
    std::uint8_t n_sym{};                //!< CORESET duration in symbols
    std::uint8_t bundle_size{};          //!< REG bundle size (2, 3, or 6)
    std::uint8_t interleaver_size{};     //!< Interleaver size (ignored if non-interleaved)
    std::uint8_t cce_reg_mapping_type{}; //!< 0 = non-interleaved, non-zero = interleaved
    std::uint16_t shift_index{};         //!< Interleaver shift
};

/// One DCI's CCE allocation in a CORESET
struct PdcchDciCceAlloc final {
    std::uint8_t cce_index{};
    std::uint8_t aggregation_level{};
};

/**
 * Count set bits in CORESET frequency domain resource bitmap
 *
 * The freq_domain_resource is a 45-bit bitmap where each bit represents 6 RBs.
 * Returns the count of set bits (number of 6-RB groups allocated).
 *
 * @param[in] freq_domain_resource 6-byte bitmap array (45 bits used)
 * @return Number of 6-RB groups allocated (0-45)
 */
[[nodiscard]] ORAN_EXPORT std::uint16_t count_coreset_rb_groups(
        const std::array<std::uint8_t, CORESET_FREQ_BITMAP_BYTES> &freq_domain_resource);

/**
 * Find first set bit position in CORESET frequency domain resource bitmap
 *
 * Scans the bitmap from MSB to LSB (as per 3GPP convention) to find
 * the first allocated RB group.
 *
 * @param[in] freq_domain_resource 6-byte bitmap array (45 bits used)
 * @return Bit position of first set bit (0-44), or CORESET_BITMAP_MAX_BITS (45) if none found
 */
[[nodiscard]] ORAN_EXPORT std::uint8_t find_coreset_first_rb_group(
        const std::array<std::uint8_t, CORESET_FREQ_BITMAP_BYTES> &freq_domain_resource);

/**
 * Parse CORESET frequency domain resource bitmap
 *
 * Combines count and first-bit operations to provide complete allocation info.
 *
 * @param[in] freq_domain_resource 6-byte bitmap array (45 bits used)
 * @param[in] bwp_start BWP starting RB offset
 * @return CoresetBitmapResult on success, or PdcchError::EmptyBitmap if no bits set
 */
[[nodiscard]] ORAN_EXPORT tl::expected<CoresetBitmapResult, PdcchError> parse_coreset_bitmap(
        const std::array<std::uint8_t, CORESET_FREQ_BITMAP_BYTES> &freq_domain_resource,
        std::uint16_t bwp_start);

/**
 * Map used CCEs through CCE-to-REG into contiguous Type-1 PRB runs
 *
 * Occupied REG bundles become a new run at each unused-CCE gap or DCI index
 * change. The caller merges adjacent runs whose radio matches and stamps
 * each run with that DCI's radio. Returns 0 when no bundles are marked used,
 * CORESET mapping fields are invalid (`n_sym` / `bundle_size` / interleaver),
 * the CCE-to-REG tables would exceed MAX_PDCCH_BUNDLES, or out_runs is full.
 *
 * @param[in] params CORESET mapping fields from the FAPI PDCCH PDU
 * @param[in] dcis DCI CCE index / aggregation-level pairs
 * @param[out] out_runs Output runs (capacity should be MAX_PDCCH_PRB_RUNS)
 * @return Number of runs written, or 0 if none. Return value must be checked.
 */
[[nodiscard]] ORAN_EXPORT std::size_t map_used_cces_to_prb_runs(
        const CoresetCceMapParams &params,
        std::span<const PdcchDciCceAlloc> dcis,
        std::span<CoresetPrbRun> out_runs);

} // namespace aerial::oran

// Enable wise_enum reflection for PdcchError (at global namespace scope for ADL)
WISE_ENUM_ADAPT(aerial::oran::PdcchError, EmptyBitmap)

#endif // AERIAL_ORAN_PDCCH_UTILS_HPP

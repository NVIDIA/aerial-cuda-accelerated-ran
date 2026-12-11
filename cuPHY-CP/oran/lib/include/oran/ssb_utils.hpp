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

#ifndef AERIAL_ORAN_SSB_UTILS_HPP
#define AERIAL_ORAN_SSB_UTILS_HPP

#include <cstddef>
#include <cstdint>
#include <span>

#include <tl/expected.hpp>
#include <wise_enum.h>

#include "oran/numerology.hpp"
#include "oran/oran_common.hpp"
#include "oran/oran_export.hpp"

namespace aerial::oran {

/// SSB Case definitions from 3GPP TS 38.213 Section 4.1
enum class SsbCase : std::uint8_t {
    CaseA = 0, //!< 15 kHz SCS, FR1
    CaseB = 1, //!< 30 kHz SCS, FR1, TDD (unpaired spectrum)
    CaseC = 2, //!< 30 kHz SCS, FR1, FDD (paired spectrum)
    CaseD = 3, //!< 120 kHz SCS, FR2
    CaseE = 4  //!< 240 kHz SCS, FR2
};

/// Result of SSB symbol calculation
struct SsbSymbolResult final {
    std::uint16_t symbol_in_half_frame{}; //!< Absolute symbol index in half frame
    std::uint8_t slot_in_half_frame{};    //!< Slot number within half frame
    std::uint8_t symbol_in_slot{};        //!< Starting symbol within the slot
};

/// Error type for SSB operations
enum class [[nodiscard]] SsbError : std::uint8_t {
    InvalidCase,       //!< Invalid SSB case
    InvalidBlockIndex, //!< Block index out of range for L_max
    InvalidLMax,       //!< L_max value not supported (must be 4, 8, or 64)
    InvalidFrequency   //!< Frequency out of range for SSB case (FR1 case with FR2 frequency)
};

/// SSB parameters for symbol calculation
struct SsbParams final {
    SsbCase ssb_case{};         //!< SSB case (A, B, C, D, E)
    std::uint8_t block_index{}; //!< SSB block index (0 to L_max-1)
    std::uint8_t l_max{};       //!< Maximum SSB blocks per half-frame (4, 8, or 64)
};

/// SSB/PBCH signal regions used by legacy modulation-compression layout.
enum class SsbSignalRegion : std::uint8_t {
    Pss,         //!< Primary synchronization signal (BPSK, beta_pss)
    Sss,         //!< Secondary synchronization signal (BPSK, beta 1.0)
    PbchDmrsData //!< PBCH DMRS/data region (QPSK, beta 1.0)
};

/// One PRB slice of a legacy SSB/PBCH modulation-compression region.
struct SsbModcompPrbSlice final {
    std::uint8_t symbol_offset{}; //!< Symbol offset within the 4-symbol SSB
    SsbSignalRegion signal{};     //!< Signal region carried by this slice
    std::uint16_t rb_start{};     //!< Start PRB in normalized SSB numerology coordinates
    std::uint16_t rb_size{};      //!< Number of PRBs in this slice
    std::uint16_t re_mask{};      //!< Legacy setPrbReMask-compatible 12-bit RE mask
};

/// Legacy SSB has 6 RE regions. Each can emit first partial, aligned middle, last partial PRB.
inline constexpr std::size_t MAX_SSB_MODCOMP_PRB_SLICES = 6U * 3U;

/**
 * Normalize raw FAPI SSB Point A/kSSB offset using the common-SCS shift.
 *
 * @param[in] ssb_offset_point_a SSB Point A offset in PRBs
 * @param[in] ssb_subcarrier_offset SSB subcarrier offset (kSSB)
 * @param[in] ssb_subcarrier_spacing Common SCS corresponding to legacy sub_c_common
 * @return Normalized SSB f0 in common-SCS subcarriers
 */
[[nodiscard]] constexpr std::uint16_t normalize_ssb_f0(
        const std::uint16_t ssb_offset_point_a,
        const std::uint16_t ssb_subcarrier_offset,
        const SubcarrierSpacing ssb_subcarrier_spacing) noexcept {
    constexpr std::uint16_t SUBCARRIERS_PER_PRB = 12;
    const auto unscaled_f0 = static_cast<std::uint32_t>(ssb_offset_point_a) * SUBCARRIERS_PER_PRB +
                             ssb_subcarrier_offset;
    return static_cast<std::uint16_t>(unscaled_f0 >> to_mu(ssb_subcarrier_spacing));
}

/**
 * Build legacy SSB/PBCH modulation-compression PRB slices for a normalized SSB f0.
 *
 * The caller owns fixed storage. The function fills up to
 * MAX_SSB_MODCOMP_PRB_SLICES entries and returns the populated count.
 *
 * @param[in] normalized_ssb_f0 SSB f0 already normalized to SSB numerology coordinates
 * @param[out] slices Fixed-size slice storage
 * @return Number of populated slices
 */
[[nodiscard]] ORAN_EXPORT std::size_t get_ssb_modcomp_prb_slices(
        std::uint16_t normalized_ssb_f0,
        std::span<SsbModcompPrbSlice, MAX_SSB_MODCOMP_PRB_SLICES> slices) noexcept;

/**
 * Calculate the SSB start symbol from block index and SSB case.
 *
 * Uses 3GPP TS 38.213 Table 4.1-1 to determine the OFDM symbol position
 * for a given SSB block within a half-frame.
 *
 * @param[in] params SSB parameters (case, block_index, l_max)
 * @return SsbSymbolResult on success, or one of:
 *         - SsbError::InvalidCase if ssb_case is invalid for the given l_max
 *         - SsbError::InvalidBlockIndex if block_index >= l_max
 *         - SsbError::InvalidLMax if l_max is not 4, 8, or 64
 */
[[nodiscard]] ORAN_EXPORT tl::expected<SsbSymbolResult, SsbError>
calculate_ssb_symbol(const SsbParams &params);

/**
 * Get L_max for a given SSB case and DL frequency.
 *
 * Returns the maximum number of SSB blocks per half-frame based on SSB case
 * and frequency range per 3GPP TS 38.213.
 *
 * @param[in] ssb_case SSB case (A, B, C, D, E)
 * @param[in] dl_freq DL Point A frequency
 * @return L_max value on success: 4 (freq <= 3 GHz), 8 (3 < freq <= 6 GHz), or 64 (CaseD/CaseE),
 *         or SsbError::InvalidFrequency if FR1 case (A, B, C) is used with frequency > 6 GHz
 */
[[nodiscard]] ORAN_EXPORT tl::expected<std::uint8_t, SsbError>
get_ssb_l_max(SsbCase ssb_case, FrequencyKhz dl_freq);

/**
 * Get SSB case from DL/UL frequencies and SSB subcarrier spacing.
 *
 * Identifies the NR band from frequency ranges, then looks up the
 * SS/PBCH block pattern per 3GPP TS 38.213 Table 13-1. Matches the
 * production nv::getSSBCase implementation.
 *
 * @param[in] dl_freq DL Point A frequency
 * @param[in] ul_freq UL Point A frequency
 * @param[in] ssb_mu SSB numerology (0=15kHz, 1=30kHz, 3=120kHz, 4=240kHz)
 * @return SsbCase on success, or SsbError::InvalidCase if band/SCS not found
 *
 * @note SDL-only bands (N75, N76) and SUL-only bands (N80-N85) cannot be
 *       matched because they lack one frequency direction. Callers for those
 *       bands must provide the SSB case directly.
 */
[[nodiscard]] ORAN_EXPORT tl::expected<SsbCase, SsbError>
get_ssb_case(FrequencyKhz dl_freq, FrequencyKhz ul_freq, std::uint8_t ssb_mu);

} // namespace aerial::oran

// Enable wise_enum reflection
WISE_ENUM_ADAPT(aerial::oran::SsbCase, CaseA, CaseB, CaseC, CaseD, CaseE)
WISE_ENUM_ADAPT(
        aerial::oran::SsbError, InvalidCase, InvalidBlockIndex, InvalidLMax, InvalidFrequency)

#endif // AERIAL_ORAN_SSB_UTILS_HPP

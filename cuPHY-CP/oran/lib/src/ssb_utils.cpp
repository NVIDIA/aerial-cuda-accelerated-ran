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
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <type_traits>

#include <tl/expected.hpp>

#include "oran/oran_common.hpp"
#include "oran/ssb_utils.hpp"

namespace aerial::oran {

namespace {

struct SsbRegionReRange final {
    SsbSignalRegion signal{};
    std::uint16_t start_re{};
    std::uint16_t end_re{};
};

[[nodiscard]] constexpr std::uint16_t
make_re_mask(const std::uint16_t num_re, const std::uint16_t offset_in_prb) noexcept {
    constexpr std::uint16_t SUBCARRIERS_PER_PRB = 12;
    const auto re_count = static_cast<unsigned>(num_re);
    const auto re_offset = static_cast<unsigned>(offset_in_prb);
    const auto shift = static_cast<unsigned>(SUBCARRIERS_PER_PRB) - re_count - re_offset;
    return static_cast<std::uint16_t>(((1U << re_count) - 1U) << shift);
}

void append_slice(
        std::span<SsbModcompPrbSlice, MAX_SSB_MODCOMP_PRB_SLICES> slices,
        std::size_t &count,
        const std::uint8_t symbol_offset,
        const SsbSignalRegion signal,
        const std::uint16_t rb_start,
        const std::uint16_t rb_size,
        const std::uint16_t re_mask) noexcept {
    if (count >= slices.size()) {
        return;
    }
    slices[count++] = SsbModcompPrbSlice{
            .symbol_offset = symbol_offset,
            .signal = signal,
            .rb_start = rb_start,
            .rb_size = rb_size,
            .re_mask = re_mask};
}

void append_region_slices(
        std::span<SsbModcompPrbSlice, MAX_SSB_MODCOMP_PRB_SLICES> slices,
        std::size_t &count,
        const std::uint16_t normalized_ssb_f0,
        const std::uint8_t symbol_offset,
        const SsbRegionReRange &region) noexcept {
    static constexpr std::uint16_t SUBCARRIERS_PER_PRB = 12;
    static constexpr auto FULL_PRB_RE_MASK = make_re_mask(SUBCARRIERS_PER_PRB, 0);

    auto cur_re = static_cast<std::uint16_t>(normalized_ssb_f0 + region.start_re);
    const auto end_re = static_cast<std::uint16_t>(normalized_ssb_f0 + region.end_re + 1U);

    while (cur_re < end_re) {
        const auto offset_in_prb = static_cast<std::uint16_t>(cur_re % SUBCARRIERS_PER_PRB);
        const auto remaining = static_cast<std::uint16_t>(end_re - cur_re);

        std::uint16_t rb_size{};
        std::uint16_t re_mask{};
        std::uint16_t consumed_re{};
        if (offset_in_prb != 0) {
            consumed_re = std::min<std::uint16_t>(
                    static_cast<std::uint16_t>(SUBCARRIERS_PER_PRB - offset_in_prb), remaining);
            rb_size = 1;
            re_mask = make_re_mask(consumed_re, offset_in_prb);
        } else if (remaining < SUBCARRIERS_PER_PRB) {
            consumed_re = remaining;
            rb_size = 1;
            re_mask = make_re_mask(consumed_re, 0);
        } else {
            rb_size = static_cast<std::uint16_t>(remaining / SUBCARRIERS_PER_PRB);
            consumed_re = static_cast<std::uint16_t>(rb_size * SUBCARRIERS_PER_PRB);
            re_mask = FULL_PRB_RE_MASK;
        }

        append_slice(
                slices,
                count,
                symbol_offset,
                region.signal,
                static_cast<std::uint16_t>(cur_re / SUBCARRIERS_PER_PRB),
                rb_size,
                re_mask);
        cur_re = static_cast<std::uint16_t>(cur_re + consumed_re);
    }
}

/// L_max values (used in multiple functions and lookup table sizing)
constexpr std::uint8_t L_MAX_4 = 4;
constexpr std::uint8_t L_MAX_8 = 8;
constexpr std::uint8_t L_MAX_64 = 64;

// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

/// SSB symbol positions for L_max=4 (FR1 <= 3 GHz)
/// Index 0: Case A, Index 1: Case B, Index 2: Case C
/// From 3GPP TS 38.213 Table 4.1-1
constexpr std::array<std::array<std::uint16_t, L_MAX_4>, 3> L_MAX_4_SYMBOLS = {{
        {2, 8, 16, 22}, // Case A: {2,8} + 14n, n=0,1
        {4, 8, 16, 20}, // Case B: {4,8,16,20} + 28n, n=0
        {2, 8, 16, 22}  // Case C: {2,8} + 14n, n=0,1
}};

/// SSB symbol positions for L_max=8 (3 GHz < FR1 <= 6 GHz)
/// Index 0: Case A, Index 1: Case B, Index 2: Case C
constexpr std::array<std::array<std::uint16_t, L_MAX_8>, 3> L_MAX_8_SYMBOLS = {{
        {2, 8, 16, 22, 30, 36, 44, 50}, // Case A
        {4, 8, 16, 20, 32, 36, 44, 48}, // Case B
        {2, 8, 16, 22, 30, 36, 44, 50}  // Case C
}};

/// SSB symbol positions for L_max=64 (FR2 > 6 GHz)
/// Index 0: Case D (120 kHz), Index 1: Case E (240 kHz)
constexpr std::array<std::array<std::uint16_t, L_MAX_64>, 2> L_MAX_64_SYMBOLS = {
        {// Case D: 120 kHz SCS
         {4,   8,   16,  20,  32,  36,  44,  48,  60,  64,  72,  76,  88,  92,  100, 104,
          144, 148, 156, 160, 172, 176, 184, 188, 200, 204, 212, 216, 228, 232, 240, 244,
          284, 288, 296, 300, 312, 316, 324, 328, 340, 344, 352, 356, 368, 372, 380, 384,
          424, 428, 436, 440, 452, 456, 464, 468, 480, 484, 492, 496, 508, 512, 520, 524},
         // Case E: 240 kHz SCS
         {8,   12,  16,  20,  32,  36,  40,  44,  64,  68,  72,  76,  88,  92,  96,  100,
          120, 124, 128, 132, 144, 148, 152, 156, 176, 180, 184, 188, 200, 204, 208, 212,
          288, 292, 296, 300, 312, 316, 320, 324, 344, 348, 352, 356, 368, 372, 376, 380,
          400, 404, 408, 412, 424, 428, 432, 436, 456, 460, 464, 468, 480, 484, 488, 492}}};

// NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

/// Get symbol position in half frame from lookup table
[[nodiscard]] tl::expected<std::uint16_t, SsbError> get_symbol_in_half_frame(
        const SsbCase ssb_case, const std::uint8_t block_index, const std::uint8_t l_max) {
    const auto case_idx = static_cast<std::size_t>(ssb_case);

    switch (l_max) {
    case L_MAX_4:
        if (case_idx >= L_MAX_4_SYMBOLS.size()) {
            return tl::unexpected{SsbError::InvalidCase};
        }
        if (block_index >= L_MAX_4) {
            return tl::unexpected{SsbError::InvalidBlockIndex};
        }
        return L_MAX_4_SYMBOLS.at(case_idx).at(block_index);

    case L_MAX_8:
        if (case_idx >= L_MAX_8_SYMBOLS.size()) {
            return tl::unexpected{SsbError::InvalidCase};
        }
        if (block_index >= L_MAX_8) {
            return tl::unexpected{SsbError::InvalidBlockIndex};
        }
        return L_MAX_8_SYMBOLS.at(case_idx).at(block_index);

    case L_MAX_64:
        // Cases D and E map to indices 0 and 1 in L_MAX_64_SYMBOLS
        if (ssb_case != SsbCase::CaseD && ssb_case != SsbCase::CaseE) {
            return tl::unexpected{SsbError::InvalidCase};
        }
        if (block_index >= L_MAX_64) {
            return tl::unexpected{SsbError::InvalidBlockIndex};
        }
        {
            const auto fr2_idx = static_cast<std::size_t>(ssb_case == SsbCase::CaseD ? 0 : 1);
            return L_MAX_64_SYMBOLS.at(fr2_idx).at(block_index);
        }

    default:
        return tl::unexpected{SsbError::InvalidLMax};
    }
}

/// NR band identifier (internal to lookup tables)
enum class NrBand : std::uint8_t {
    N1,
    N2,
    N3,
    N5,
    N7,
    N8,
    N12,
    N20,
    N25,
    N28,
    N34,
    N38,
    N39,
    N40,
    N41,
    N50,
    N51,
    N66,
    N70,
    N71,
    N74,
    N75,
    N76,
    N77,
    N78,
    N79,
    N80,
    N81,
    N82,
    N83,
    N84,
    N85,
    N257,
    N258,
    N260,
    N261
};

struct NrBandEntry final {
    NrBand band{};
    std::uint32_t ul_low_khz{};
    std::uint32_t ul_high_khz{};
    std::uint32_t dl_low_khz{};
    std::uint32_t dl_high_khz{};
};

struct SsRasterEntry final {
    NrBand band{};
    std::uint8_t ssb_mu{};
    SsbCase block_pattern{};
};

constexpr std::uint32_t NOT_APPLICABLE = std::numeric_limits<std::uint32_t>::max();

// 3GPP TS 38.104 Table 5.2-1 (frequencies in kHz)
// clang-format off
constexpr std::array<NrBandEntry, 36> NR_BANDS = {{
    {NrBand::N1,   1920000, 1980000, 2110000, 2170000},
    {NrBand::N2,   1850000, 1910000, 1930000, 1990000},
    {NrBand::N3,   1710000, 1785000, 1805000, 1880000},
    {NrBand::N5,    824000,  849000,  869000,  894000},
    {NrBand::N7,   2500000, 2570000, 2620000, 2690000},
    {NrBand::N8,    880000,  915000,  925000,  960000},
    {NrBand::N12,   699000,  716000,  729000,  746000},
    {NrBand::N20,   832000,  862000,  791000,  821000},
    {NrBand::N25,  1850000, 1915000, 1920000, 1995000},
    {NrBand::N28,   703000,  748000,  758000,  803000},
    {NrBand::N34,  2010000, 2025000, 2010000, 2025000},
    {NrBand::N38,  2570000, 2620000, 2570000, 2620000},
    {NrBand::N39,  1880000, 1920000, 1880000, 1920000},
    {NrBand::N40,  2300000, 2400000, 2300000, 2400000},
    {NrBand::N41,  2496000, 2690000, 2496000, 2690000},
    {NrBand::N50,  1432000, 1517000, 1432000, 1517000},
    {NrBand::N51,  1427000, 1432000, 1427000, 1432000},
    {NrBand::N66,  1710000, 1780000, 2110000, 2200000},
    {NrBand::N70,  1695000, 1710000, 1995000, 2200000},
    {NrBand::N71,   663000,  698000,  617000,  652000},
    {NrBand::N74,  1427000, 1470000, 1475000, 1518000},
    {NrBand::N75,  NOT_APPLICABLE, NOT_APPLICABLE, 1432000, 1517000},
    {NrBand::N76,  NOT_APPLICABLE, NOT_APPLICABLE, 1427000, 1432000},
    {NrBand::N77,  3300000, 4200000, 3300000, 4200000},
    {NrBand::N78,  3300000, 3800000, 3300000, 3800000},
    {NrBand::N79,  4400000, 5000000, 4400000, 5000000},
    {NrBand::N80,  1710000, 1785000, NOT_APPLICABLE, NOT_APPLICABLE},
    {NrBand::N81,   880000,  915000, NOT_APPLICABLE, NOT_APPLICABLE},
    {NrBand::N82,   832000,  862000, NOT_APPLICABLE, NOT_APPLICABLE},
    {NrBand::N83,   703000,  748000, NOT_APPLICABLE, NOT_APPLICABLE},
    {NrBand::N84,  1920000, 1980000, NOT_APPLICABLE, NOT_APPLICABLE},
    {NrBand::N85,  1710000, 1780000, NOT_APPLICABLE, NOT_APPLICABLE},
    {NrBand::N257, 26500000, 29500000, 26500000, 29500000},
    {NrBand::N258, 24250000, 27500000, 24250000, 27500000},
    {NrBand::N260, 37000000, 40000000, 37000000, 40000000},
    {NrBand::N261, 27500000, 28350000, 27500000, 28350000},
}};

// 3GPP TS 38.213 Table 13-1
constexpr std::array<SsRasterEntry, 37> SS_RASTER = {{
    {NrBand::N1,   0, SsbCase::CaseA},
    {NrBand::N2,   0, SsbCase::CaseA},
    {NrBand::N3,   0, SsbCase::CaseA},
    {NrBand::N5,   0, SsbCase::CaseA},
    {NrBand::N5,   1, SsbCase::CaseB},
    {NrBand::N7,   0, SsbCase::CaseA},
    {NrBand::N8,   0, SsbCase::CaseA},
    {NrBand::N12,  0, SsbCase::CaseA},
    {NrBand::N20,  0, SsbCase::CaseA},
    {NrBand::N25,  0, SsbCase::CaseA},
    {NrBand::N28,  0, SsbCase::CaseA},
    {NrBand::N34,  0, SsbCase::CaseA},
    {NrBand::N38,  0, SsbCase::CaseA},
    {NrBand::N39,  0, SsbCase::CaseA},
    {NrBand::N40,  0, SsbCase::CaseA},
    {NrBand::N41,  0, SsbCase::CaseA},
    {NrBand::N41,  1, SsbCase::CaseC},
    {NrBand::N50,  0, SsbCase::CaseA},
    {NrBand::N51,  0, SsbCase::CaseA},
    {NrBand::N66,  0, SsbCase::CaseA},
    {NrBand::N66,  1, SsbCase::CaseB},
    {NrBand::N70,  0, SsbCase::CaseA},
    {NrBand::N71,  0, SsbCase::CaseA},
    {NrBand::N74,  0, SsbCase::CaseA},
    {NrBand::N75,  0, SsbCase::CaseA},
    {NrBand::N76,  0, SsbCase::CaseA},
    {NrBand::N77,  1, SsbCase::CaseC},
    {NrBand::N78,  1, SsbCase::CaseC},
    {NrBand::N79,  1, SsbCase::CaseC},
    {NrBand::N257, 3, SsbCase::CaseD},
    {NrBand::N257, 4, SsbCase::CaseE},
    {NrBand::N258, 3, SsbCase::CaseD},
    {NrBand::N258, 4, SsbCase::CaseE},
    {NrBand::N260, 3, SsbCase::CaseD},
    {NrBand::N260, 4, SsbCase::CaseE},
    {NrBand::N261, 3, SsbCase::CaseD},
    {NrBand::N261, 4, SsbCase::CaseE},
}};
// clang-format on

} // namespace

std::size_t get_ssb_modcomp_prb_slices(
        const std::uint16_t normalized_ssb_f0,
        std::span<SsbModcompPrbSlice, MAX_SSB_MODCOMP_PRB_SLICES> slices) noexcept {
    static constexpr std::uint8_t SSB_DURATION_SYMBOLS = 4;
    static constexpr std::array<std::array<SsbRegionReRange, 3>, SSB_DURATION_SYMBOLS>
            SSB_MODCOMP_REGIONS{{
                    {{
                            {SsbSignalRegion::Pss, 56, 182},
                            {},
                            {},
                    }},
                    {{
                            {SsbSignalRegion::PbchDmrsData, 0, 239},
                            {},
                            {},
                    }},
                    {{
                            {SsbSignalRegion::PbchDmrsData, 0, 47},
                            {SsbSignalRegion::Sss, 56, 182},
                            {SsbSignalRegion::PbchDmrsData, 192, 239},
                    }},
                    {{
                            {SsbSignalRegion::PbchDmrsData, 0, 239},
                            {},
                            {},
                    }},
            }};
    static constexpr std::array<std::uint8_t, SSB_DURATION_SYMBOLS> SSB_MODCOMP_REGION_COUNTS{
            1, 1, 3, 1};
    static_assert(SSB_MODCOMP_REGION_COUNTS.size() == SSB_MODCOMP_REGIONS.size());
    static_assert(
            (SSB_MODCOMP_REGION_COUNTS[0] + SSB_MODCOMP_REGION_COUNTS[1] +
             SSB_MODCOMP_REGION_COUNTS[2] + SSB_MODCOMP_REGION_COUNTS[3]) *
                    3U <=
            MAX_SSB_MODCOMP_PRB_SLICES);

    std::size_t count{};
    for (std::uint8_t symbol_offset = 0; symbol_offset < SSB_DURATION_SYMBOLS; ++symbol_offset) {
        for (std::uint8_t i = 0; i < SSB_MODCOMP_REGION_COUNTS.at(symbol_offset); ++i) {
            append_region_slices(
                    slices,
                    count,
                    normalized_ssb_f0,
                    symbol_offset,
                    SSB_MODCOMP_REGIONS.at(symbol_offset).at(i));
        }
    }
    return count;
}

tl::expected<SsbSymbolResult, SsbError> calculate_ssb_symbol(const SsbParams &params) {
    static constexpr std::uint8_t SYMBOLS_PER_SLOT = 14;

    return get_symbol_in_half_frame(params.ssb_case, params.block_index, params.l_max)
            .transform([](const std::uint16_t symbol_in_half_frame) {
                return SsbSymbolResult{
                        .symbol_in_half_frame = symbol_in_half_frame,
                        .slot_in_half_frame =
                                static_cast<std::uint8_t>(symbol_in_half_frame / SYMBOLS_PER_SLOT),
                        .symbol_in_slot =
                                static_cast<std::uint8_t>(symbol_in_half_frame % SYMBOLS_PER_SLOT)};
            });
}

tl::expected<std::uint8_t, SsbError>
get_ssb_l_max(const SsbCase ssb_case, const FrequencyKhz dl_freq) {
    static constexpr std::uint32_t FREQ_3GHZ_KHZ = 3'000'000;
    static constexpr std::uint32_t FREQ_6GHZ_KHZ = 6'000'000;

    // FR2 cases always use L_max=64
    if (ssb_case == SsbCase::CaseD || ssb_case == SsbCase::CaseE) {
        return L_MAX_64;
    }

    // FR1 cases depend on frequency
    const auto freq_khz = dl_freq.get();
    if (freq_khz <= FREQ_3GHZ_KHZ) {
        return L_MAX_4;
    }
    if (freq_khz <= FREQ_6GHZ_KHZ) {
        return L_MAX_8;
    }

    // Above 6 GHz is FR2, FR1 cases (A, B, C) are invalid
    return tl::unexpected{SsbError::InvalidFrequency};
}

tl::expected<SsbCase, SsbError>
get_ssb_case(const FrequencyKhz dl_freq, const FrequencyKhz ul_freq, const std::uint8_t ssb_mu) {
    const auto dl = dl_freq.get();
    const auto ul = ul_freq.get();

    // NOTE: First-match lookup — N38 (2570-2620 MHz) precedes N41 (2496-2690 MHz)
    // in NR_BANDS, so frequencies in the 2570-2620 MHz overlap match N38.
    // N41 deployments in that sub-range would need band reordering or explicit disambiguation.
    const auto *band_it =
            std::find_if(NR_BANDS.begin(), NR_BANDS.end(), [dl, ul](const NrBandEntry &e) {
                return ul >= e.ul_low_khz && ul <= e.ul_high_khz && dl >= e.dl_low_khz &&
                       dl <= e.dl_high_khz;
            });

    if (band_it == NR_BANDS.end()) {
        return tl::unexpected{SsbError::InvalidCase};
    }

    const auto *raster_it = std::find_if(
            SS_RASTER.begin(),
            SS_RASTER.end(),
            [band = band_it->band, ssb_mu](const SsRasterEntry &e) {
                return e.band == band && e.ssb_mu == ssb_mu;
            });

    if (raster_it == SS_RASTER.end()) {
        return tl::unexpected{SsbError::InvalidCase};
    }

    return raster_it->block_pattern;
}

} // namespace aerial::oran

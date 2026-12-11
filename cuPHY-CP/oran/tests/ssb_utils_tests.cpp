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
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>
#include <tl/expected.hpp>
#include <wise_enum.h>

#include "oran/numerology.hpp"
#include "oran/oran_common.hpp"
#include "oran/ssb_utils.hpp"

namespace {

using aerial::oran::calculate_ssb_symbol;
using aerial::oran::FrequencyKhz;
using aerial::oran::get_ssb_case;
using aerial::oran::get_ssb_l_max;
using aerial::oran::get_ssb_modcomp_prb_slices;
using aerial::oran::MAX_SSB_MODCOMP_PRB_SLICES;
using aerial::oran::normalize_ssb_f0;
using aerial::oran::SsbCase;
using aerial::oran::SsbError;
using aerial::oran::SsbModcompPrbSlice;
using aerial::oran::SsbParams;
using aerial::oran::SsbSignalRegion;
using aerial::oran::SubcarrierSpacing;

// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

struct SsbSymbolTestCase final {
    SsbCase ssb_case{};
    std::uint8_t block_index{};
    std::uint8_t l_max{};
    std::optional<std::uint16_t> expected_symbol_in_half_frame;
    std::optional<std::uint8_t> expected_slot;
    std::optional<std::uint8_t> expected_symbol_in_slot;
    SsbError expected_error{};
    std::string_view description;
};

// Test cases based on 3GPP TS 38.213 Table 4.1-1
// Symbol positions are absolute within a half-frame
// slot = symbol_in_half_frame / 14, symbol_in_slot = symbol_in_half_frame % 14
constexpr std::array SSB_SYMBOL_TEST_CASES = {
        // ========== Case A, L_max=4 (FR1 <= 3 GHz) ==========
        // Case A symbols: {2, 8, 16, 22}
        SsbSymbolTestCase{SsbCase::CaseA, 0, 4, 2, 0, 2, {}, "Case A, block 0, L=4: symbol 2"},
        SsbSymbolTestCase{SsbCase::CaseA, 1, 4, 8, 0, 8, {}, "Case A, block 1, L=4: symbol 8"},
        SsbSymbolTestCase{
                SsbCase::CaseA,
                2,
                4,
                16,
                1,
                2,
                {},
                "Case A, block 2, L=4: symbol 16 (slot 1, sym 2)"},
        SsbSymbolTestCase{
                SsbCase::CaseA,
                3,
                4,
                22,
                1,
                8,
                {},
                "Case A, block 3, L=4: symbol 22 (slot 1, sym 8)"},

        // ========== Case B, L_max=4 ==========
        // Case B symbols: {4, 8, 16, 20}
        SsbSymbolTestCase{SsbCase::CaseB, 0, 4, 4, 0, 4, {}, "Case B, block 0, L=4: symbol 4"},
        SsbSymbolTestCase{SsbCase::CaseB, 1, 4, 8, 0, 8, {}, "Case B, block 1, L=4: symbol 8"},
        SsbSymbolTestCase{SsbCase::CaseB, 2, 4, 16, 1, 2, {}, "Case B, block 2, L=4: symbol 16"},
        SsbSymbolTestCase{
                SsbCase::CaseB,
                3,
                4,
                20,
                1,
                6,
                {},
                "Case B, block 3, L=4: symbol 20 (slot 1, sym 6)"},

        // ========== Case C, L_max=4 ==========
        // Case C symbols: {2, 8, 16, 22} (same as Case A)
        SsbSymbolTestCase{SsbCase::CaseC, 0, 4, 2, 0, 2, {}, "Case C, block 0, L=4: symbol 2"},
        SsbSymbolTestCase{SsbCase::CaseC, 3, 4, 22, 1, 8, {}, "Case C, block 3, L=4: symbol 22"},

        // ========== Case A, L_max=8 (3 GHz < FR1 <= 6 GHz) ==========
        // Case A symbols: {2, 8, 16, 22, 30, 36, 44, 50}
        SsbSymbolTestCase{SsbCase::CaseA, 0, 8, 2, 0, 2, {}, "Case A, block 0, L=8: symbol 2"},
        SsbSymbolTestCase{
                SsbCase::CaseA,
                4,
                8,
                30,
                2,
                2,
                {},
                "Case A, block 4, L=8: symbol 30 (slot 2, sym 2)"},
        SsbSymbolTestCase{
                SsbCase::CaseA,
                7,
                8,
                50,
                3,
                8,
                {},
                "Case A, block 7, L=8: symbol 50 (slot 3, sym 8)"},

        // ========== Case B, L_max=8 ==========
        // Case B symbols: {4, 8, 16, 20, 32, 36, 44, 48}
        SsbSymbolTestCase{
                SsbCase::CaseB,
                4,
                8,
                32,
                2,
                4,
                {},
                "Case B, block 4, L=8: symbol 32 (slot 2, sym 4)"},
        SsbSymbolTestCase{
                SsbCase::CaseB,
                7,
                8,
                48,
                3,
                6,
                {},
                "Case B, block 7, L=8: symbol 48 (slot 3, sym 6)"},

        // ========== Case C, L_max=8 ==========
        // Case C symbols: {2, 8, 16, 22, 30, 36, 44, 50}
        SsbSymbolTestCase{SsbCase::CaseC, 7, 8, 50, 3, 8, {}, "Case C, block 7, L=8: symbol 50"},

        // ========== Case D, L_max=64 (FR2, 120 kHz) ==========
        // Case D: first few symbols are {4, 8, 16, 20, 32, 36, 44, 48, ...}
        SsbSymbolTestCase{SsbCase::CaseD, 0, 64, 4, 0, 4, {}, "Case D, block 0, L=64: symbol 4"},
        SsbSymbolTestCase{SsbCase::CaseD, 1, 64, 8, 0, 8, {}, "Case D, block 1, L=64: symbol 8"},
        SsbSymbolTestCase{
                SsbCase::CaseD,
                7,
                64,
                48,
                3,
                6,
                {},
                "Case D, block 7, L=64: symbol 48 (slot 3, sym 6)"},
        SsbSymbolTestCase{
                SsbCase::CaseD,
                63,
                64,
                524,
                37,
                6,
                {},
                "Case D, block 63, L=64: symbol 524 (slot 37, sym 6)"},

        // ========== Case E, L_max=64 (FR2, 240 kHz) ==========
        // Case E: first few symbols are {8, 12, 16, 20, 32, 36, 40, 44, ...}
        SsbSymbolTestCase{SsbCase::CaseE, 0, 64, 8, 0, 8, {}, "Case E, block 0, L=64: symbol 8"},
        SsbSymbolTestCase{SsbCase::CaseE, 1, 64, 12, 0, 12, {}, "Case E, block 1, L=64: symbol 12"},
        SsbSymbolTestCase{
                SsbCase::CaseE,
                63,
                64,
                492,
                35,
                2,
                {},
                "Case E, block 63, L=64: symbol 492 (slot 35, sym 2)"},

        // ========== Invalid cases ==========
        // Block index out of range
        SsbSymbolTestCase{
                SsbCase::CaseA,
                4,
                4,
                std::nullopt,
                std::nullopt,
                std::nullopt,
                SsbError::InvalidBlockIndex,
                "Case A: block 4 invalid for L=4"},
        SsbSymbolTestCase{
                SsbCase::CaseA,
                8,
                8,
                std::nullopt,
                std::nullopt,
                std::nullopt,
                SsbError::InvalidBlockIndex,
                "Case A: block 8 invalid for L=8"},
        SsbSymbolTestCase{
                SsbCase::CaseD,
                64,
                64,
                std::nullopt,
                std::nullopt,
                std::nullopt,
                SsbError::InvalidBlockIndex,
                "Case D: block 64 invalid for L=64"},

        // Invalid L_max
        SsbSymbolTestCase{
                SsbCase::CaseA,
                0,
                16,
                std::nullopt,
                std::nullopt,
                std::nullopt,
                SsbError::InvalidLMax,
                "Invalid L_max=16"},
        SsbSymbolTestCase{
                SsbCase::CaseA,
                0,
                0,
                std::nullopt,
                std::nullopt,
                std::nullopt,
                SsbError::InvalidLMax,
                "Invalid L_max=0"},

        // FR1 case with L_max=64 (mismatch)
        SsbSymbolTestCase{
                SsbCase::CaseA,
                0,
                64,
                std::nullopt,
                std::nullopt,
                std::nullopt,
                SsbError::InvalidCase,
                "Case A invalid for L=64"},
        SsbSymbolTestCase{
                SsbCase::CaseB,
                0,
                64,
                std::nullopt,
                std::nullopt,
                std::nullopt,
                SsbError::InvalidCase,
                "Case B invalid for L=64"},

        // FR2 case with L_max=4 or 8 (mismatch)
        SsbSymbolTestCase{
                SsbCase::CaseD,
                0,
                4,
                std::nullopt,
                std::nullopt,
                std::nullopt,
                SsbError::InvalidCase,
                "Case D invalid for L=4"},
        SsbSymbolTestCase{
                SsbCase::CaseE,
                0,
                8,
                std::nullopt,
                std::nullopt,
                std::nullopt,
                SsbError::InvalidCase,
                "Case E invalid for L=8"},
};

TEST(SsbUtilsTest, CalculateSsbSymbolTableDriven) {
    for (const auto &tc : SSB_SYMBOL_TEST_CASES) {
        SCOPED_TRACE(tc.description);

        const SsbParams params{
                .ssb_case = tc.ssb_case, .block_index = tc.block_index, .l_max = tc.l_max};

        const auto result = calculate_ssb_symbol(params);

        if (tc.expected_symbol_in_half_frame.has_value()) {
            // Success case
            ASSERT_TRUE(result.has_value())
                    << "Expected success but got error: " << wise_enum::to_string(result.error());
            // NOLINTBEGIN(bugprone-unchecked-optional-access)
            EXPECT_EQ(result->symbol_in_half_frame, tc.expected_symbol_in_half_frame.value());
            EXPECT_EQ(result->slot_in_half_frame, tc.expected_slot.value());
            EXPECT_EQ(result->symbol_in_slot, tc.expected_symbol_in_slot.value());
            // NOLINTEND(bugprone-unchecked-optional-access)
        } else {
            // Error case
            ASSERT_FALSE(result.has_value()) << "Expected error but got success";
            EXPECT_EQ(result.error(), tc.expected_error)
                    << "Error mismatch (got " << wise_enum::to_string(result.error())
                    << ", expected " << wise_enum::to_string(tc.expected_error) << ")";
        }
    }
}

struct SsbF0Case final {
    SubcarrierSpacing ssb_subcarrier_spacing{};
    std::uint16_t offset_point_a{};
    std::uint16_t subcarrier_offset{};
    std::uint16_t expected_f0{};
    std::string_view description;
};

constexpr std::array SSB_F0_CASES = {
        SsbF0Case{SubcarrierSpacing::Scs15Khz, 100, 0, 1200, "15 kHz no scaling"},
        SsbF0Case{SubcarrierSpacing::Scs15Khz, 100, 5, 1205, "15 kHz keeps kSSB"},
        SsbF0Case{SubcarrierSpacing::Scs30Khz, 100, 0, 600, "30 kHz divides by 2"},
        SsbF0Case{SubcarrierSpacing::Scs30Khz, 100, 6, 603, "30 kHz scales kSSB too"},
        SsbF0Case{SubcarrierSpacing::Scs120Khz, 100, 0, 150, "120 kHz divides by 8"},
        SsbF0Case{SubcarrierSpacing::Scs240Khz, 100, 0, 75, "240 kHz divides by 16"},
        SsbF0Case{SubcarrierSpacing::Scs240Khz, 100, 16, 76, "240 kHz scales kSSB too"},
};

TEST(SsbUtilsTest, NormalizeSsbF0MatchesLegacyFormula) {
    for (const auto &tc : SSB_F0_CASES) {
        SCOPED_TRACE(tc.description);
        EXPECT_EQ(
                normalize_ssb_f0(
                        tc.offset_point_a, tc.subcarrier_offset, tc.ssb_subcarrier_spacing),
                tc.expected_f0);
    }
}

TEST(SsbUtilsTest, ModcompSlicesMatchLegacyRegionsForAlignedF0) {
    std::array<SsbModcompPrbSlice, MAX_SSB_MODCOMP_PRB_SLICES> slices{};
    const auto count = get_ssb_modcomp_prb_slices(1200, slices);
    const auto view = std::span{slices}.first(count);

    ASSERT_GT(view.size(), 0U);
    EXPECT_EQ(count, 10U);

    // Symbol 0 PSS: 127 RE from 56..182, split as partial + full + partial.
    EXPECT_EQ(view[0].symbol_offset, 0);
    EXPECT_EQ(view[0].signal, SsbSignalRegion::Pss);
    EXPECT_EQ(view[0].rb_start, 104);
    EXPECT_EQ(view[0].rb_size, 1);
    EXPECT_EQ(view[0].re_mask, 0x00F);

    const auto sym1 = std::find_if(view.begin(), view.end(), [](const auto &slice) {
        return slice.symbol_offset == 1 && slice.signal == SsbSignalRegion::PbchDmrsData;
    });
    ASSERT_NE(sym1, view.end());
    EXPECT_EQ(sym1->rb_start, 100);
    EXPECT_EQ(sym1->rb_size, 20);
    EXPECT_EQ(sym1->re_mask, 0x0FFF);

    const auto sym2_sss = std::find_if(view.begin(), view.end(), [](const auto &slice) {
        return slice.symbol_offset == 2 && slice.signal == SsbSignalRegion::Sss;
    });
    ASSERT_NE(sym2_sss, view.end());
    EXPECT_EQ(sym2_sss->rb_start, 104);
    EXPECT_EQ(sym2_sss->re_mask, 0x00F);

    const auto sym3_pbch = std::find_if(view.begin(), view.end(), [](const auto &slice) {
        return slice.symbol_offset == 3 && slice.signal == SsbSignalRegion::PbchDmrsData;
    });
    ASSERT_NE(sym3_pbch, view.end());
    EXPECT_EQ(sym3_pbch->rb_start, 100);
    EXPECT_EQ(sym3_pbch->rb_size, 20);
    EXPECT_EQ(sym3_pbch->re_mask, 0x0FFF);
}

TEST(SsbUtilsTest, ModcompSlicesHandleUnalignedF0) {
    std::array<SsbModcompPrbSlice, MAX_SSB_MODCOMP_PRB_SLICES> slices{};
    const auto count = get_ssb_modcomp_prb_slices(1205, slices);
    const auto view = std::span{slices}.first(count);

    const auto first_pbch = std::find_if(view.begin(), view.end(), [](const auto &slice) {
        return slice.symbol_offset == 1 && slice.signal == SsbSignalRegion::PbchDmrsData;
    });
    ASSERT_NE(first_pbch, view.end());

    EXPECT_EQ(first_pbch->rb_start, 100);
    EXPECT_EQ(first_pbch->rb_size, 1);
    EXPECT_EQ(first_pbch->re_mask, 0x07F);

    const auto last_pbch = std::find_if(view.begin(), view.end(), [](const auto &slice) {
        return slice.symbol_offset == 1 && slice.signal == SsbSignalRegion::PbchDmrsData &&
               slice.rb_start == 120;
    });
    ASSERT_NE(last_pbch, view.end());
    EXPECT_EQ(last_pbch->rb_size, 1);
    EXPECT_EQ(last_pbch->re_mask, 0xF80);
}

TEST(SsbUtilsTest, ModcompSlicesContainPssSssAndPbchRegions) {
    std::array<SsbModcompPrbSlice, MAX_SSB_MODCOMP_PRB_SLICES> slices{};
    const auto count = get_ssb_modcomp_prb_slices(1200, slices);
    const auto view = std::span{slices}.first(count);

    EXPECT_TRUE(std::any_of(view.begin(), view.end(), [](const auto &s) {
        return s.signal == SsbSignalRegion::Pss;
    }));
    EXPECT_TRUE(std::any_of(view.begin(), view.end(), [](const auto &s) {
        return s.signal == SsbSignalRegion::Sss;
    }));
    EXPECT_TRUE(std::any_of(view.begin(), view.end(), [](const auto &s) {
        return s.signal == SsbSignalRegion::PbchDmrsData;
    }));
}

struct SsbLMaxTestCase final {
    SsbCase ssb_case{};
    std::uint32_t dl_freq_khz{};
    std::uint8_t expected_l_max{};
    std::string_view description;
};

constexpr std::array SSB_L_MAX_TEST_CASES = {
        // FR1 <= 3 GHz -> L_max=4
        SsbLMaxTestCase{SsbCase::CaseA, 2'000'000, 4, "2 GHz, Case A -> L=4"},
        SsbLMaxTestCase{SsbCase::CaseC, 2'500'000, 4, "2.5 GHz, Case C -> L=4"},
        SsbLMaxTestCase{SsbCase::CaseA, 3'000'000, 4, "3 GHz (boundary), Case A -> L=4"},

        // 3 GHz < FR1 <= 6 GHz -> L_max=8
        SsbLMaxTestCase{SsbCase::CaseA, 3'500'000, 8, "3.5 GHz, Case A -> L=8"},
        SsbLMaxTestCase{SsbCase::CaseC, 3'700'000, 8, "3.7 GHz (n78), Case C -> L=8"},
        SsbLMaxTestCase{SsbCase::CaseA, 6'000'000, 8, "6 GHz (boundary), Case A -> L=8"},

        // FR2 > 6 GHz -> L_max=64
        SsbLMaxTestCase{SsbCase::CaseD, 28'000'000, 64, "28 GHz, Case D -> L=64"},
        SsbLMaxTestCase{SsbCase::CaseE, 39'000'000, 64, "39 GHz, Case E -> L=64"},

        // FR2 cases always return L=64 regardless of frequency
        SsbLMaxTestCase{SsbCase::CaseD, 2'000'000, 64, "Case D always L=64 (even low freq)"},
        SsbLMaxTestCase{SsbCase::CaseE, 3'500'000, 64, "Case E always L=64 (even mid freq)"},
};

TEST(SsbUtilsTest, GetSsbLMaxTableDriven) {
    for (const auto &tc : SSB_L_MAX_TEST_CASES) {
        SCOPED_TRACE(tc.description);
        const auto result = get_ssb_l_max(tc.ssb_case, FrequencyKhz{tc.dl_freq_khz});
        ASSERT_TRUE(result.has_value());
        EXPECT_EQ(result.value(), tc.expected_l_max);
    }
}

struct SsbLMaxErrorTestCase final {
    SsbCase ssb_case{};
    std::uint32_t dl_freq_khz{};
    SsbError expected_error{};
    std::string_view description;
};

constexpr std::array SSB_L_MAX_ERROR_TEST_CASES = {
        // FR1 cases (A, B, C) above 6 GHz -> InvalidFrequency error
        SsbLMaxErrorTestCase{
                SsbCase::CaseA,
                7'000'000,
                SsbError::InvalidFrequency,
                "7 GHz, Case A -> InvalidFrequency"},
        SsbLMaxErrorTestCase{
                SsbCase::CaseB,
                10'000'000,
                SsbError::InvalidFrequency,
                "10 GHz, Case B -> InvalidFrequency"},
        SsbLMaxErrorTestCase{
                SsbCase::CaseC,
                28'000'000,
                SsbError::InvalidFrequency,
                "28 GHz, Case C -> InvalidFrequency"},
        SsbLMaxErrorTestCase{
                SsbCase::CaseA,
                6'000'001,
                SsbError::InvalidFrequency,
                "6 GHz + 1 kHz (boundary), Case A -> InvalidFrequency"},
};

TEST(SsbUtilsTest, GetSsbLMaxErrorTableDriven) {
    for (const auto &tc : SSB_L_MAX_ERROR_TEST_CASES) {
        SCOPED_TRACE(tc.description);
        const auto result = get_ssb_l_max(tc.ssb_case, FrequencyKhz{tc.dl_freq_khz});
        ASSERT_FALSE(result.has_value()) << "Expected error but got success";
        EXPECT_EQ(result.error(), tc.expected_error)
                << "Error mismatch (got " << wise_enum::to_string(result.error()) << ", expected "
                << wise_enum::to_string(tc.expected_error) << ")";
    }
}

struct SsbCaseTestCase final {
    std::uint32_t dl_freq_khz{};
    std::uint32_t ul_freq_khz{};
    std::uint8_t ssb_mu{};
    std::optional<SsbCase> expected_case;
    SsbError expected_error{};
    std::string_view description;
};

// clang-format off
// NOLINTBEGIN(cert-err58-cpp)
const std::vector<SsbCaseTestCase> SSB_CASE_TEST_CASES = {
        // FR1 FDD — 15 kHz SSB SCS → Case A
        {2140000, 1950000, 0, SsbCase::CaseA, {}, "N1 mu=0 -> CaseA"},
        {1960000, 1880000, 0, SsbCase::CaseA, {}, "N2 mu=0 -> CaseA"},
        { 881000,  836000, 0, SsbCase::CaseA, {}, "N5 mu=0 -> CaseA"},

        // N5 FDD — 30 kHz SSB SCS → Case B (FDD band, NOT CaseC)
        { 881000,  836000, 1, SsbCase::CaseB, {}, "N5 mu=1 -> CaseB"},

        // N66 FDD — 30 kHz SSB SCS → Case B
        {2150000, 1750000, 1, SsbCase::CaseB, {}, "N66 mu=1 -> CaseB"},

        // N41 TDD — 15 kHz → CaseA, 30 kHz → CaseC (TDD band, NOT CaseB)
        // Use 2650 MHz to avoid N38 overlap (N38 is 2570-2620 MHz)
        {2650000, 2650000, 0, SsbCase::CaseA, {}, "N41 mu=0 -> CaseA"},
        {2650000, 2650000, 1, SsbCase::CaseC, {}, "N41 mu=1 -> CaseC"},

        // N77/N78/N79 TDD — 30 kHz → Case C (the original PBCH symbol bug)
        {3750000, 3750000, 1, SsbCase::CaseC, {}, "N77 mu=1 -> CaseC"},
        {3550000, 3550000, 1, SsbCase::CaseC, {}, "N78 mu=1 -> CaseC"},
        {4700000, 4700000, 1, SsbCase::CaseC, {}, "N79 mu=1 -> CaseC"},

        // FR2 — 120 kHz → Case D, 240 kHz → Case E
        {28000000, 28000000, 3, SsbCase::CaseD, {}, "N257 mu=3 -> CaseD"},
        {28000000, 28000000, 4, SsbCase::CaseE, {}, "N257 mu=4 -> CaseE"},
        {25000000, 25000000, 3, SsbCase::CaseD, {}, "N258 mu=3 -> CaseD"},

        // Error: frequency not in any band
        {99000000, 99000000, 1, std::nullopt, SsbError::InvalidCase,
         "unknown freq -> error"},

        // Error: valid band, unsupported SCS for that band
        {3550000, 3550000, 0, std::nullopt, SsbError::InvalidCase,
         "N78 mu=0 not in raster"},

        // Error: valid band, mu=2 not a valid SSB SCS at all
        {3550000, 3550000, 2, std::nullopt, SsbError::InvalidCase,
         "N78 mu=2 invalid"},

        // N77/N78 overlap: N77 (3300-4200) contains N78 (3300-3800).
        // 3700 MHz is in both — find_if matches N77 first (index 23).
        // Both map to CaseC, so result is correct regardless of match order.
        {3700000, 3700000, 1, SsbCase::CaseC, {},
         "N77/N78 overlap at 3700MHz -> CaseC (N77 matches first)"},
};
// NOLINTEND(cert-err58-cpp)
// clang-format on

TEST(SsbUtilsTest, TddBandsHaveMatchingUlDlRanges) {
    // TDD bands use the same frequency range for UL and DL. Verify that
    // get_ssb_case finds the band when queried with UL == DL (the TDD invariant).
    struct TddBandFreq final {
        std::uint32_t freq_low_khz{};
        std::uint32_t freq_high_khz{};
        std::string_view description;
    };

    constexpr std::array<TddBandFreq, 5> TDD_BANDS = {{
            {2010000, 2025000, "N34"},
            {2570000, 2620000, "N38"},
            {1880000, 1920000, "N39"},
            {2300000, 2400000, "N40"},
            {2496000, 2690000, "N41"},
    }};

    for (const auto &band : TDD_BANDS) {
        SCOPED_TRACE(band.description);
        const auto mid = (band.freq_low_khz + band.freq_high_khz) / 2;
        const auto result = get_ssb_case(FrequencyKhz{mid}, FrequencyKhz{mid}, 0);
        EXPECT_TRUE(result.has_value())
                << "TDD band should be found with UL==DL at " << mid << " kHz";
    }
}

TEST(SsbUtilsTest, GetSsbCaseTableDriven) {
    for (const auto &tc : SSB_CASE_TEST_CASES) {
        SCOPED_TRACE(tc.description);
        const auto result =
                get_ssb_case(FrequencyKhz{tc.dl_freq_khz}, FrequencyKhz{tc.ul_freq_khz}, tc.ssb_mu);

        if (tc.expected_case.has_value()) {
            ASSERT_TRUE(result.has_value()) << "Expected success but got error";
            EXPECT_EQ(result.value(), tc.expected_case.value());
        } else {
            ASSERT_FALSE(result.has_value()) << "Expected error but got success";
            EXPECT_EQ(result.error(), tc.expected_error);
        }
    }
}

TEST(SsbUtilsTest, WiseEnumReflection) {
    // Verify wise_enum works for SsbCase
    EXPECT_EQ(wise_enum::to_string(SsbCase::CaseA), "CaseA");
    EXPECT_EQ(wise_enum::to_string(SsbCase::CaseB), "CaseB");
    EXPECT_EQ(wise_enum::to_string(SsbCase::CaseC), "CaseC");
    EXPECT_EQ(wise_enum::to_string(SsbCase::CaseD), "CaseD");
    EXPECT_EQ(wise_enum::to_string(SsbCase::CaseE), "CaseE");
    EXPECT_EQ(wise_enum::size<SsbCase>, 5U);

    // Verify wise_enum works for SsbError
    EXPECT_EQ(wise_enum::to_string(SsbError::InvalidCase), "InvalidCase");
    EXPECT_EQ(wise_enum::to_string(SsbError::InvalidBlockIndex), "InvalidBlockIndex");
    EXPECT_EQ(wise_enum::to_string(SsbError::InvalidLMax), "InvalidLMax");
    EXPECT_EQ(wise_enum::to_string(SsbError::InvalidFrequency), "InvalidFrequency");
    EXPECT_EQ(wise_enum::size<SsbError>, 4U);
}

// NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

} // namespace

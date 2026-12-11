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
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>

#include <gtest/gtest.h>
#include <tl/expected.hpp>
#include <wise_enum.h>

#include "oran/pdcch_utils.hpp"

namespace {

using aerial::oran::CORESET_BITMAP_MAX_BITS;
using aerial::oran::CORESET_FREQ_BITMAP_BYTES;
using aerial::oran::CORESET_RBS_PER_BIT;
using aerial::oran::CoresetCceMapParams;
using aerial::oran::CoresetPrbRun;
using aerial::oran::count_coreset_rb_groups;
using aerial::oran::find_coreset_first_rb_group;
using aerial::oran::map_used_cces_to_prb_runs;
using aerial::oran::MAX_PDCCH_BUNDLES;
using aerial::oran::MAX_PDCCH_PRB_RUNS;
using aerial::oran::parse_coreset_bitmap;
using aerial::oran::PdcchDciCceAlloc;
using aerial::oran::PdcchError;

// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

/// Test case for CORESET bitmap parsing
struct CoresetBitmapTestCase final {
    std::array<std::uint8_t, CORESET_FREQ_BITMAP_BYTES> bitmap{};
    std::uint16_t expected_rb_groups{};
    std::uint8_t expected_first_group{};
    std::string_view description;
};

// Test cases based on 3GPP CORESET frequency domain resource bitmap
// Each bit represents 6 RBs, bitmap is 45 bits (6 bytes, 3 bits unused in last byte)
// Bit 0 is MSB of byte 0, bit 44 is bit 4 of byte 5
constexpr std::array CORESET_BITMAP_TEST_CASES = {
        // Empty bitmap
        CoresetBitmapTestCase{{0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, 0, 45, "Empty bitmap"},

        // Single bit at various positions
        CoresetBitmapTestCase{
                {0x80, 0x00, 0x00, 0x00, 0x00, 0x00}, 1, 0, "Single bit at position 0"},
        CoresetBitmapTestCase{
                {0x40, 0x00, 0x00, 0x00, 0x00, 0x00}, 1, 1, "Single bit at position 1"},
        CoresetBitmapTestCase{
                {0x01, 0x00, 0x00, 0x00, 0x00, 0x00}, 1, 7, "Single bit at position 7"},
        CoresetBitmapTestCase{
                {0x00, 0x80, 0x00, 0x00, 0x00, 0x00}, 1, 8, "Single bit at position 8"},
        CoresetBitmapTestCase{
                {0x00, 0x00, 0x00, 0x00, 0x00, 0x08}, 1, 44, "Single bit at position 44"},

        // Multiple contiguous bits
        CoresetBitmapTestCase{
                {0xC0, 0x00, 0x00, 0x00, 0x00, 0x00}, 2, 0, "Two contiguous bits at start"},
        CoresetBitmapTestCase{
                {0xF0, 0x00, 0x00, 0x00, 0x00, 0x00}, 4, 0, "Four contiguous bits at start"},
        CoresetBitmapTestCase{
                {0xFF, 0x00, 0x00, 0x00, 0x00, 0x00}, 8, 0, "Eight contiguous bits (byte 0)"},
        CoresetBitmapTestCase{
                {0x00, 0x00, 0x00, 0x00, 0x00, 0x78}, 4, 41, "Four bits near end (41-44)"},

        // Multiple non-contiguous bits
        CoresetBitmapTestCase{{0x88, 0x00, 0x00, 0x00, 0x00, 0x00}, 2, 0, "Bits at 0 and 4"},
        CoresetBitmapTestCase{{0x80, 0x80, 0x00, 0x00, 0x00, 0x00}, 2, 0, "Bits at 0 and 8"},
        CoresetBitmapTestCase{{0x80, 0x00, 0x00, 0x00, 0x00, 0x08}, 2, 0, "Bits at 0 and 44"},

        // Full allocations
        CoresetBitmapTestCase{{0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xF8}, 45, 0, "All 45 bits set"},
        CoresetBitmapTestCase{{0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00}, 16, 0, "First 16 bits set"},
};

TEST(PdcchUtilsTest, CountCoresetRbGroupsTableDriven) {
    for (const auto &tc : CORESET_BITMAP_TEST_CASES) {
        SCOPED_TRACE(tc.description);

        const std::uint16_t count = count_coreset_rb_groups(tc.bitmap);
        EXPECT_EQ(count, tc.expected_rb_groups);
    }
}

TEST(PdcchUtilsTest, FindCoresetFirstRbGroupTableDriven) {
    for (const auto &tc : CORESET_BITMAP_TEST_CASES) {
        SCOPED_TRACE(tc.description);

        const std::uint8_t first = find_coreset_first_rb_group(tc.bitmap);
        EXPECT_EQ(first, tc.expected_first_group);
    }
}

/// Test case for full CORESET bitmap parsing with BWP offset
struct CoresetParseTestCase final {
    std::array<std::uint8_t, CORESET_FREQ_BITMAP_BYTES> bitmap{};
    std::uint16_t bwp_start{};
    std::uint16_t expected_rb_start{};
    std::uint16_t expected_rb_size{};
    std::string_view description;
};

constexpr std::array CORESET_PARSE_TEST_CASES = {
        // Basic cases without BWP offset
        CoresetParseTestCase{
                {0x80, 0x00, 0x00, 0x00, 0x00, 0x00}, 0, 0, 6, "Single group at start, no offset"},
        CoresetParseTestCase{
                {0xC0, 0x00, 0x00, 0x00, 0x00, 0x00}, 0, 0, 12, "Two groups at start, no offset"},
        CoresetParseTestCase{
                {0xF0, 0x00, 0x00, 0x00, 0x00, 0x00}, 0, 0, 24, "Four groups at start, no offset"},

        // With BWP offset
        CoresetParseTestCase{
                {0x80, 0x00, 0x00, 0x00, 0x00, 0x00}, 50, 50, 6, "Single group with BWP offset 50"},
        CoresetParseTestCase{
                {0xC0, 0x00, 0x00, 0x00, 0x00, 0x00},
                100,
                100,
                12,
                "Two groups with BWP offset 100"},

        // First group not at position 0
        CoresetParseTestCase{
                {0x08, 0x00, 0x00, 0x00, 0x00, 0x00}, 0, 24, 6, "Single group at position 4"},
        CoresetParseTestCase{
                {0x00, 0x80, 0x00, 0x00, 0x00, 0x00}, 0, 48, 6, "Single group at position 8"},
        CoresetParseTestCase{
                {0x00, 0x80, 0x00, 0x00, 0x00, 0x00}, 10, 58, 6, "Position 8 with BWP offset 10"},
};

TEST(PdcchUtilsTest, ParseCoresetBitmapTableDriven) {
    for (const auto &tc : CORESET_PARSE_TEST_CASES) {
        SCOPED_TRACE(tc.description);

        const auto result = parse_coreset_bitmap(tc.bitmap, tc.bwp_start);
        ASSERT_TRUE(result.has_value())
                << "Expected success but got error: " << wise_enum::to_string(result.error());
        EXPECT_EQ(result->rb_start, tc.expected_rb_start);
        EXPECT_EQ(result->rb_size, tc.expected_rb_size);
    }
}

TEST(PdcchUtilsTest, ParseCoresetBitmapEmptyBitmapReturnsError) {
    const std::array<std::uint8_t, CORESET_FREQ_BITMAP_BYTES> empty_bitmap{};
    const auto result = parse_coreset_bitmap(empty_bitmap, 0);

    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error(), PdcchError::EmptyBitmap);
}

TEST(PdcchUtilsTest, ConstantsAreCorrect) {
    EXPECT_EQ(CORESET_FREQ_BITMAP_BYTES, 6U);
    EXPECT_EQ(CORESET_RBS_PER_BIT, 6U);
    EXPECT_EQ(CORESET_BITMAP_MAX_BITS, 45U);
    EXPECT_EQ(MAX_PDCCH_PRB_RUNS, MAX_PDCCH_BUNDLES);
}

TEST(PdcchUtilsTest, MapUsedCcesToPrbRunsTableDriven) {
    struct ExpectedRun final {
        std::uint16_t rb_start{};
        std::uint16_t rb_size{};
        std::uint8_t dci_index{};
    };
    struct Case final {
        std::string_view description;
        CoresetCceMapParams params{};
        std::array<PdcchDciCceAlloc, 4> dcis{};
        std::uint8_t n_dcis{};
        std::uint8_t expected_n_runs{};
        std::array<ExpectedRun, 4> expected{};
    };

    const std::array cases = {
            Case{.description = "empty_dcis",
                 .params =
                         {.freq_domain_resource = {0x80, 0, 0, 0, 0, 0},
                          .n_sym = 1,
                          .bundle_size = 6}},
            // Bits 0 and 4: 6-PRB groups at RB 0 and 24.
            Case{.description = "gapped_bitmap_emits_separate_runs",
                 .params =
                         {.freq_domain_resource = {0x88, 0, 0, 0, 0, 0},
                          .n_sym = 1,
                          .bundle_size = 6},
                 .dcis = {PdcchDciCceAlloc{.aggregation_level = 2}},
                 .n_dcis = 1,
                 .expected_n_runs = 2,
                 .expected = {ExpectedRun{0, 6, 0}, ExpectedRun{24, 6, 0}}},
            // Bits 18-25: 48 PRBs starting at 108.
            Case{.description = "fully_occupied_contiguous_coreset",
                 .params =
                         {.freq_domain_resource = {0x00, 0x00, 0x3F, 0xC0, 0x00, 0x00},
                          .n_sym = 1,
                          .bundle_size = 6},
                 .dcis = {PdcchDciCceAlloc{.aggregation_level = 8}},
                 .n_dcis = 1,
                 .expected_n_runs = 1,
                 .expected = {ExpectedRun{108, 48, 0}}},
            // Bits 27-42: used AL=2 CCEs at 2,6,10,14 → 174/12 × 4.
            Case{.description = "gapped_coreset_used_cces",
                 .params =
                         {.freq_domain_resource = {0x00, 0x00, 0x00, 0x1F, 0xFF, 0xE0},
                          .n_sym = 1,
                          .bundle_size = 6},
                 .dcis =
                         {PdcchDciCceAlloc{.cce_index = 2, .aggregation_level = 2},
                          PdcchDciCceAlloc{.cce_index = 6, .aggregation_level = 2},
                          PdcchDciCceAlloc{.cce_index = 10, .aggregation_level = 2},
                          PdcchDciCceAlloc{.cce_index = 14, .aggregation_level = 2}},
                 .n_dcis = 4,
                 .expected_n_runs = 4,
                 .expected =
                         {ExpectedRun{174, 12, 0},
                          ExpectedRun{198, 12, 1},
                          ExpectedRun{222, 12, 2},
                          ExpectedRun{246, 12, 3}}},
            // Two AL=1 DCIs on contiguous groups 0-1: split on DCI index change.
            Case{.description = "adjacent_dci_index_split",
                 .params =
                         {.freq_domain_resource = {0xC0, 0, 0, 0, 0, 0},
                          .n_sym = 1,
                          .bundle_size = 6},
                 .dcis =
                         {PdcchDciCceAlloc{.cce_index = 0, .aggregation_level = 1},
                          PdcchDciCceAlloc{.cce_index = 1, .aggregation_level = 1}},
                 .n_dcis = 2,
                 .expected_n_runs = 2,
                 .expected = {ExpectedRun{0, 6, 0}, ExpectedRun{6, 6, 1}}},
            Case{.description = "same_dci_adjacent_cces_stay_one_run",
                 .params =
                         {.freq_domain_resource = {0xC0, 0, 0, 0, 0, 0},
                          .n_sym = 1,
                          .bundle_size = 6},
                 .dcis = {PdcchDciCceAlloc{.aggregation_level = 2}},
                 .n_dcis = 1,
                 .expected_n_runs = 1,
                 .expected = {ExpectedRun{0, 12, 0}}},
            // L=2, duration 1: one CCE is three 2-PRB bundles → one 6-PRB run.
            Case{.description = "reg_bundle_size_2_one_cce_one_run",
                 .params =
                         {.freq_domain_resource = {0x80, 0, 0, 0, 0, 0},
                          .n_sym = 1,
                          .bundle_size = 2},
                 .dcis = {PdcchDciCceAlloc{.aggregation_level = 1}},
                 .n_dcis = 1,
                 .expected_n_runs = 1,
                 .expected = {ExpectedRun{0, 6, 0}}},
            // Four groups, L=6, R=2 → C=2. CCE 1 → logical 1 → f(1)=2 → RB 12.
            Case{.description = "interleaved_cce1_maps_to_bundle2",
                 .params =
                         {.freq_domain_resource = {0xF0, 0, 0, 0, 0, 0},
                          .n_sym = 1,
                          .bundle_size = 6,
                          .interleaver_size = 2,
                          .cce_reg_mapping_type = 1},
                 .dcis = {PdcchDciCceAlloc{.cce_index = 1, .aggregation_level = 1}},
                 .n_dcis = 1,
                 .expected_n_runs = 1,
                 .expected = {ExpectedRun{12, 6, 0}}},
    };

    for (const auto &tc : cases) {
        SCOPED_TRACE(tc.description);
        std::array<CoresetPrbRun, MAX_PDCCH_PRB_RUNS> runs{};
        const auto n_runs = map_used_cces_to_prb_runs(
                tc.params, std::span<const PdcchDciCceAlloc>{tc.dcis.data(), tc.n_dcis}, runs);
        ASSERT_EQ(n_runs, tc.expected_n_runs);
        for (std::uint8_t i = 0; i < tc.expected_n_runs; ++i) {
            EXPECT_EQ(runs.at(i).rb_start, tc.expected.at(i).rb_start);
            EXPECT_EQ(runs.at(i).rb_size, tc.expected.at(i).rb_size);
            EXPECT_EQ(runs.at(i).dci_index, tc.expected.at(i).dci_index);
        }
    }
}

TEST(PdcchUtilsTest, MapUsedCcesToPrbRunsReturnsZeroWhenOutRunsFull) {
    const std::array<PdcchDciCceAlloc, 2> dcis{
            PdcchDciCceAlloc{.cce_index = 0, .aggregation_level = 1},
            PdcchDciCceAlloc{.cce_index = 1, .aggregation_level = 1}};
    std::array<CoresetPrbRun, 1> runs{};
    const auto n_runs = map_used_cces_to_prb_runs(
            CoresetCceMapParams{
                    .freq_domain_resource = {0xC0, 0, 0, 0, 0, 0}, .n_sym = 1, .bundle_size = 6},
            dcis,
            runs);
    EXPECT_EQ(n_runs, 0U);
}

TEST(PdcchUtilsTest, MapUsedCcesToPrbRunsRejectsInvalidMappingFields) {
    const std::array dcis{PdcchDciCceAlloc{.aggregation_level = 1}};
    std::array<CoresetPrbRun, MAX_PDCCH_PRB_RUNS> runs{};
    const auto map = [&](const CoresetCceMapParams &params) {
        return map_used_cces_to_prb_runs(params, dcis, runs);
    };

    EXPECT_EQ(
            map(CoresetCceMapParams{
                    .freq_domain_resource = {0x80, 0, 0, 0, 0, 0}, .n_sym = 0, .bundle_size = 6}),
            0U);
    EXPECT_EQ(
            map(CoresetCceMapParams{
                    .freq_domain_resource = {0x80, 0, 0, 0, 0, 0}, .n_sym = 1, .bundle_size = 0}),
            0U);
    EXPECT_EQ(
            map(CoresetCceMapParams{
                    .freq_domain_resource = {0x80, 0, 0, 0, 0, 0}, .n_sym = 1, .bundle_size = 4}),
            0U);
    EXPECT_EQ(
            map(CoresetCceMapParams{
                    .freq_domain_resource = {0x80, 0, 0, 0, 0, 0}, .n_sym = 1, .bundle_size = 1}),
            0U);
    EXPECT_EQ(
            map(CoresetCceMapParams{
                    .freq_domain_resource = {0x80, 0, 0, 0, 0, 0}, .n_sym = 3, .bundle_size = 2}),
            0U);
    EXPECT_EQ(
            map(CoresetCceMapParams{
                    .freq_domain_resource = {0x80, 0, 0, 0, 0, 0}, .n_sym = 2, .bundle_size = 3}),
            0U);
    EXPECT_EQ(
            map(CoresetCceMapParams{
                    .freq_domain_resource = {0x80, 0, 0, 0, 0, 0},
                    .n_sym = 1,
                    .bundle_size = 6,
                    .interleaver_size = 0,
                    .cce_reg_mapping_type = 1}),
            0U);
    EXPECT_EQ(
            map(CoresetCceMapParams{
                    .freq_domain_resource = {0x80, 0, 0, 0, 0, 0},
                    .n_sym = 1,
                    .bundle_size = 6,
                    .interleaver_size = 1,
                    .cce_reg_mapping_type = 1}),
            0U);
    EXPECT_EQ(
            map(CoresetCceMapParams{
                    .freq_domain_resource = {0x80, 0, 0, 0, 0, 0},
                    .n_sym = 1,
                    .bundle_size = 6,
                    .interleaver_size = 4,
                    .cce_reg_mapping_type = 1}),
            0U);
    EXPECT_EQ(
            map(CoresetCceMapParams{
                    .freq_domain_resource = {0xE0, 0, 0, 0, 0, 0},
                    .n_sym = 1,
                    .bundle_size = 6,
                    .interleaver_size = 2,
                    .cce_reg_mapping_type = 1}),
            0U);
    EXPECT_EQ(map(CoresetCceMapParams{.n_sym = 1, .bundle_size = 6}), 0U);
}

TEST(PdcchUtilsTest, MapUsedCcesToPrbRunsSkipsOutOfRangeCceIndex) {
    const std::array dcis{PdcchDciCceAlloc{.cce_index = 200, .aggregation_level = 1}};
    std::array<CoresetPrbRun, MAX_PDCCH_PRB_RUNS> runs{};
    const auto n_runs = map_used_cces_to_prb_runs(
            CoresetCceMapParams{
                    .freq_domain_resource = {0x80, 0, 0, 0, 0, 0}, .n_sym = 1, .bundle_size = 6},
            dcis,
            runs);
    EXPECT_EQ(n_runs, 0U);
}

// One CCE in the CORESET: AL=2 starts in-range but the second CCE does not.
TEST(PdcchUtilsTest, MapUsedCcesToPrbRunsRejectsAggregationLevelPastCoreset) {
    const CoresetCceMapParams one_cce{
            .freq_domain_resource = {0x80, 0, 0, 0, 0, 0}, .n_sym = 1, .bundle_size = 6};
    std::array<CoresetPrbRun, MAX_PDCCH_PRB_RUNS> runs{};

    const std::array overrun_only{PdcchDciCceAlloc{.cce_index = 0, .aggregation_level = 2}};
    EXPECT_EQ(map_used_cces_to_prb_runs(one_cce, overrun_only, runs), 0U);

    const CoresetCceMapParams two_cce{
            .freq_domain_resource = {0xC0, 0, 0, 0, 0, 0}, .n_sym = 1, .bundle_size = 6};
    const std::array valid_and_overrun{
            PdcchDciCceAlloc{.cce_index = 0, .aggregation_level = 1},
            PdcchDciCceAlloc{.cce_index = 1, .aggregation_level = 2}};
    const auto n_runs = map_used_cces_to_prb_runs(two_cce, valid_and_overrun, runs);
    ASSERT_EQ(n_runs, 1U);
    EXPECT_EQ(runs.at(0).rb_start, 0);
    EXPECT_EQ(runs.at(0).rb_size, 6);
    EXPECT_EQ(runs.at(0).dci_index, 0);
}

// Four 6-PRB groups, L=6, R=2 → C=2, n_bundle=4. Logical bundle 4 (CCE 4)
// interleaved-maps to bundle 2 (RB 12) if modulo runs before the range check.
TEST(PdcchUtilsTest, MapUsedCcesToPrbRunsSkipsOutOfRangeInterleavedCceIndex) {
    const CoresetCceMapParams params{
            .freq_domain_resource = {0xF0, 0, 0, 0, 0, 0},
            .n_sym = 1,
            .bundle_size = 6,
            .interleaver_size = 2,
            .cce_reg_mapping_type = 1};
    std::array<CoresetPrbRun, MAX_PDCCH_PRB_RUNS> runs{};

    const std::array oor_only{PdcchDciCceAlloc{.cce_index = 4, .aggregation_level = 1}};
    EXPECT_EQ(map_used_cces_to_prb_runs(params, oor_only, runs), 0U);

    const std::array valid_and_oor{
            PdcchDciCceAlloc{.cce_index = 0, .aggregation_level = 1},
            PdcchDciCceAlloc{.cce_index = 4, .aggregation_level = 1}};
    const auto n_runs = map_used_cces_to_prb_runs(params, valid_and_oor, runs);
    ASSERT_EQ(n_runs, 1U);
    EXPECT_EQ(runs.at(0).rb_start, 0);
    EXPECT_EQ(runs.at(0).rb_size, 6);
    EXPECT_EQ(runs.at(0).dci_index, 0);
}

TEST(PdcchUtilsTest, MapUsedCcesToPrbRunsFitsMoreThanSixtyFourDciRuns) {
    static constexpr std::size_t N_DCIS = 65;
    std::array<PdcchDciCceAlloc, N_DCIS> dcis{};
    for (std::size_t i = 0; i < N_DCIS; ++i) {
        dcis.at(i) =
                PdcchDciCceAlloc{.cce_index = static_cast<std::uint8_t>(i), .aggregation_level = 1};
    }
    std::array<CoresetPrbRun, MAX_PDCCH_PRB_RUNS> runs{};
    const auto n_runs = map_used_cces_to_prb_runs(
            CoresetCceMapParams{
                    .freq_domain_resource = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xF8},
                    .n_sym = 3,
                    .bundle_size = 6},
            dcis,
            runs);
    EXPECT_EQ(n_runs, N_DCIS);
}

// NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

} // namespace

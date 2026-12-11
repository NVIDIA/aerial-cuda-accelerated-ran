/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
#include <optional>
#include <string_view>
#include <system_error>

#include <fmt/format.h>
#include <gtest/gtest.h>
#include <tl/expected.hpp>
#include <wise_enum.h>

#include "oran/cplane_generator.hpp"
#include "oran/cplane_types.hpp"
#include "oran/fapi_to_cplane.hpp"
#include "oran/oran_errors.hpp"

namespace {

using aerial::oran::calculate_dmrs_port_mask;
using aerial::oran::calculate_port_mask;
using aerial::oran::ChannelType;
using aerial::oran::FlowCategory;
using aerial::oran::MimoMode;
using aerial::oran::OranErrc;
using aerial::oran::PortMaskParams;
using aerial::oran::RuSectionMode;

// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

// ============================================================================
// DMRS Port Mask Tests
// ============================================================================

TEST(DmrsPortMask, TableDriven) {
    struct TestCase final {
        std::string_view description;
        std::uint16_t dmrs_ports{};
        std::uint8_t scid{};
        std::uint64_t expected_mask{};
    };

    static constexpr std::array CASES = {
            TestCase{"SinglePort_scid0", 0x0001, 0, 0x0001},
            TestCase{"TwoPorts_scid0", 0x0003, 0, 0x0003},
            TestCase{"TwoPorts_scid1", 0x0003, 1, 0x0300},
            TestCase{"FourPorts_scid0", 0x000F, 0, 0x000F},
            TestCase{"ExtendedRange_bit15", 0x8001, 0, 0x00010000},
            TestCase{"ExtendedRange_scid1", 0x8003, 1, 0x03000000},
            TestCase{"All12DmrsPorts", 0x0FFF, 0, 0x0FFF},
            TestCase{"ZeroMask", 0x0000, 0, 0x0000},
            TestCase{"SinglePort_scid1", 0x0001, 1, 0x0100},
            TestCase{"Bits12_14_Ignored", 0x7001, 0, 0x0001},
            TestCase{"Bits12_14_Ignored_ExtRange", 0xF001, 0, 0x00010000},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);
        EXPECT_EQ(calculate_dmrs_port_mask(tc.dmrs_ports, tc.scid), tc.expected_mask);
    }
}

// ============================================================================
// num_ports / max_ports Tests
// ============================================================================

TEST(PortMask, GetNumPortsAndMaxPorts) {
    using aerial::oran::PortMaskConfig;

    struct TestCase final {
        std::string_view description;
        PortMaskConfig config;
        FlowCategory cat;
        std::uint16_t expected_ports{};
        std::uint16_t expected_max{};
    };

    static constexpr std::array CASES = {
            TestCase{
                    "Ul",
                    {.num_ul_ports = 4,
                     .num_dl_ports = 8,
                     .num_prach_ports = 2,
                     .num_srs_ports = 16},
                    FlowCategory::Ul,
                    4,
                    16},
            TestCase{
                    "Dl",
                    {.num_ul_ports = 4,
                     .num_dl_ports = 8,
                     .num_prach_ports = 2,
                     .num_srs_ports = 16},
                    FlowCategory::Dl,
                    8,
                    16},
            TestCase{
                    "Prach",
                    {.num_ul_ports = 4,
                     .num_dl_ports = 8,
                     .num_prach_ports = 2,
                     .num_srs_ports = 16},
                    FlowCategory::Prach,
                    2,
                    16},
            TestCase{
                    "Srs",
                    {.num_ul_ports = 4,
                     .num_dl_ports = 8,
                     .num_prach_ports = 2,
                     .num_srs_ports = 16},
                    FlowCategory::Srs,
                    16,
                    16},
            TestCase{
                    "AllEqual",
                    {.num_ul_ports = 4,
                     .num_dl_ports = 4,
                     .num_prach_ports = 4,
                     .num_srs_ports = 4},
                    FlowCategory::Ul,
                    4,
                    4},
            TestCase{
                    "Srs64",
                    {.num_ul_ports = 4,
                     .num_dl_ports = 4,
                     .num_prach_ports = 4,
                     .num_srs_ports = 64},
                    FlowCategory::Srs,
                    64,
                    64},
            TestCase{
                    "DlMassiveMimoDoesNotChangeCounts",
                    {.mimo_mode = MimoMode::MassiveMimo,
                     .num_ul_ports = 4,
                     .num_dl_ports = 8,
                     .num_prach_ports = 2,
                     .num_srs_ports = 16},
                    FlowCategory::Dl,
                    8,
                    16},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);
        EXPECT_EQ(aerial::oran::num_ports(tc.config, tc.cat), tc.expected_ports);
        EXPECT_EQ(tc.config.max_ports(), tc.expected_max);
    }
}

TEST(PortMask, MimoModeNamesTableDriven) {
    struct Case final {
        std::string_view description;
        MimoMode mode{};
        std::string_view expected;
    };
    static constexpr std::array CASES = {
            Case{"regular", MimoMode::Regular, "Regular"},
            Case{"massive_mimo", MimoMode::MassiveMimo, "MassiveMimo"},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);
        EXPECT_EQ(wise_enum::to_string(tc.mode), tc.expected);
    }
}

// ============================================================================
// calculate_port_mask Tests
// ============================================================================

TEST(PortMask, ValidationErrors) {
    struct TestCase final {
        std::string_view description;
        PortMaskParams params;
        OranErrc expected_error{};
    };

    static constexpr std::array CASES = {
            TestCase{
                    "ZeroAntennaPorts",
                    {.channel = ChannelType::Pusch, .num_antenna_ports = 0},
                    OranErrc::InvalidNumAntennaPorts},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);
        const auto result = calculate_port_mask(tc.params);
        ASSERT_FALSE(result.has_value()) << "Expected error for: " << tc.description;
        EXPECT_EQ(result.error(), make_error_code(tc.expected_error));
    }
}

TEST(PortMask, SingleSection) {
    struct TestCase final {
        std::string_view description;
        PortMaskParams params;
        std::uint64_t expected_mask{};
    };

    static constexpr std::array CASES = {
            TestCase{
                    "SingleSection_Pdsch_4ports",
                    {.channel = ChannelType::Pdsch,
                     .section_mode = RuSectionMode::SingleSection,
                     .num_antenna_ports = 4},
                    0xF},
            TestCase{
                    "SingleSection_Pdcch_4ports",
                    {.channel = ChannelType::Pdcch,
                     .section_mode = RuSectionMode::SingleSection,
                     .num_antenna_ports = 4},
                    0xF},
            TestCase{
                    "SingleSection_Pusch_4ports",
                    {.channel = ChannelType::Pusch,
                     .section_mode = RuSectionMode::SingleSection,
                     .num_antenna_ports = 4},
                    0xF},
            TestCase{
                    "SingleSection_1port",
                    {.channel = ChannelType::Pdcch,
                     .section_mode = RuSectionMode::SingleSection,
                     .num_antenna_ports = 1},
                    0x1},
            TestCase{
                    "pdsch_mmimo_single_section_zero_dmrs_all_ports",
                    {.channel = ChannelType::Pdsch,
                     .section_mode = RuSectionMode::SingleSection,
                     .num_antenna_ports = 4,
                     .config = {.mimo_mode = MimoMode::MassiveMimo},
                     .dmrs_ports = 0x0000,
                     .rnti = 0xFFFF,
                     .num_layers = 1},
                    0xF},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);
        const auto result = calculate_port_mask(tc.params);
        ASSERT_TRUE(result.has_value()) << "Unexpected error: " << result.error().message();
        EXPECT_EQ(*result, tc.expected_mask);
    }
}

TEST(PortMask, UlChannels) {
    struct TestCase final {
        std::string_view description;
        PortMaskParams params;
        std::uint64_t expected_mask{};
    };

    static constexpr std::array CASES = {
            TestCase{"Pusch_4ports", {.channel = ChannelType::Pusch, .num_antenna_ports = 4}, 0xF},
            TestCase{"Pucch_4ports", {.channel = ChannelType::Pucch, .num_antenna_ports = 4}, 0xF},
            TestCase{"Prach_4ports", {.channel = ChannelType::Prach, .num_antenna_ports = 4}, 0xF},
            TestCase{"Srs_4ports", {.channel = ChannelType::Srs, .num_antenna_ports = 4}, 0xF},
            TestCase{"Pusch_2ports", {.channel = ChannelType::Pusch, .num_antenna_ports = 2}, 0x3},
            TestCase{"Pusch_1port", {.channel = ChannelType::Pusch, .num_antenna_ports = 1}, 0x1},
            TestCase{"Prach_2ports", {.channel = ChannelType::Prach, .num_antenna_ports = 2}, 0x3},
            TestCase{"Srs_8ports", {.channel = ChannelType::Srs, .num_antenna_ports = 8}, 0xFF},
            TestCase{"Pucch_1port", {.channel = ChannelType::Pucch, .num_antenna_ports = 1}, 0x1},
            TestCase{
                    "srs_mmimo_all_ports",
                    {.channel = ChannelType::Srs,
                     .num_antenna_ports = 16,
                     .config = {.mimo_mode = MimoMode::MassiveMimo}},
                    0xFFFF},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);
        const auto result = calculate_port_mask(tc.params);
        ASSERT_TRUE(result.has_value()) << "Unexpected error: " << result.error().message();
        EXPECT_EQ(*result, tc.expected_mask);
    }
}

TEST(PortMask, PdschDmrs) {
    struct TestCase final {
        std::string_view description;
        PortMaskParams params;
        std::uint64_t expected_mask{};
    };

    static constexpr std::array CASES = {
            TestCase{
                    "Pdsch_DMRS_1port_scid0",
                    {.channel = ChannelType::Pdsch,
                     .num_antenna_ports = 4,
                     .dmrs_ports = 0x0001,
                     .scid = 0,
                     .rnti = 0x1234},
                    0x1},
            TestCase{
                    "Pdsch_DMRS_2ports_scid0",
                    {.channel = ChannelType::Pdsch,
                     .num_antenna_ports = 4,
                     .dmrs_ports = 0x0003,
                     .scid = 0,
                     .rnti = 0x1234},
                    0x3},
            TestCase{
                    "Pdsch_DMRS_2ports_scid1",
                    {.channel = ChannelType::Pdsch,
                     .num_antenna_ports = 4,
                     .dmrs_ports = 0x0003,
                     .scid = 1,
                     .rnti = 0x1234},
                    0x300},
            TestCase{
                    "Pdsch_DMRS_4ports_scid0",
                    {.channel = ChannelType::Pdsch,
                     .num_antenna_ports = 4,
                     .dmrs_ports = 0x000F,
                     .scid = 0,
                     .rnti = 0x1234},
                    0xF},
            TestCase{
                    "Pdsch_DMRS_ExtendedRange",
                    {.channel = ChannelType::Pdsch,
                     .num_antenna_ports = 4,
                     .dmrs_ports = 0x8001,
                     .scid = 0,
                     .rnti = 0x1234},
                    0x10000},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);
        const auto result = calculate_port_mask(tc.params);
        ASSERT_TRUE(result.has_value()) << "Unexpected error: " << result.error().message();
        EXPECT_EQ(*result, tc.expected_mask);
    }
}

TEST(PortMask, PdschSiRnti) {
    struct TestCase final {
        std::string_view description;
        PortMaskParams params;
        std::optional<std::uint64_t> expected_mask;
        std::optional<OranErrc> expected_error;
    };

    static constexpr std::array CASES = {
            // DMRS=0x01 | SI-RNTI 1layer -> 0x01 | 0x03 = 0x03
            TestCase{
                    "Pdsch_SiRnti_Regular_1layerReplicates",
                    {.channel = ChannelType::Pdsch,
                     .num_antenna_ports = 4,
                     .config = {.mimo_mode = MimoMode::Regular},
                     .dmrs_ports = 0x0001,
                     .scid = 0,
                     .rnti = 0xFFFF,
                     .num_layers = 1},
                    0x03,
                    std::nullopt},
            TestCase{
                    "Pdsch_SiRnti_Mmimo_1layerUsesDmrsOnly",
                    {.channel = ChannelType::Pdsch,
                     .num_antenna_ports = 4,
                     .config = {.mimo_mode = MimoMode::MassiveMimo},
                     .dmrs_ports = 0x0001,
                     .scid = 0,
                     .rnti = 0xFFFF,
                     .num_layers = 1},
                    0x01,
                    std::nullopt},
            // DMRS=0x03 | SI-RNTI 2layers -> 0x03 | 0x0F = 0x0F
            TestCase{
                    "Pdsch_SiRnti_2layers",
                    {.channel = ChannelType::Pdsch,
                     .num_antenna_ports = 4,
                     .dmrs_ports = 0x0003,
                     .scid = 0,
                     .rnti = 0xFFFF,
                     .num_layers = 2},
                    0x0F,
                    std::nullopt},
            // DMRS=0x00 | SI-RNTI 1layer -> 0x00 | 0x03 = 0x03
            TestCase{
                    "Pdsch_SiRnti_zeroDmrs",
                    {.channel = ChannelType::Pdsch,
                     .num_antenna_ports = 4,
                     .dmrs_ports = 0x0000,
                     .scid = 0,
                     .rnti = 0xFFFF,
                     .num_layers = 1},
                    0x03,
                    std::nullopt},
            TestCase{
                    "Pdsch_SiRnti_Mmimo_ZeroDmrsErrors",
                    {.channel = ChannelType::Pdsch,
                     .num_antenna_ports = 4,
                     .config = {.mimo_mode = MimoMode::MassiveMimo},
                     .dmrs_ports = 0x0000,
                     .scid = 0,
                     .rnti = 0xFFFF,
                     .num_layers = 1},
                    std::nullopt,
                    OranErrc::PortMaskZeroResult},
            TestCase{
                    "Pdsch_SiRnti_Mmimo_PmiLookupFallbackPreservesSdk4tr",
                    {.channel = ChannelType::Pdsch,
                     .num_antenna_ports = 4,
                     .config = {.precoding_enabled = true, .mimo_mode = MimoMode::MassiveMimo},
                     .dmrs_ports = 0x0000,
                     .scid = 0,
                     .rnti = 0xFFFF,
                     .num_layers = 1,
                     .num_precoding_ports = 0,
                     .precoding_fallback_without_ports = true},
                    0x03,
                    std::nullopt},
            // DMRS=0x01 scid=1 | SI-RNTI 1layer -> 0x100 | 0x03 = 0x103
            TestCase{
                    "Pdsch_SiRnti_scid1",
                    {.channel = ChannelType::Pdsch,
                     .num_antenna_ports = 4,
                     .dmrs_ports = 0x0001,
                     .scid = 1,
                     .rnti = 0xFFFF,
                     .num_layers = 1},
                    0x103,
                    std::nullopt},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);
        const auto result = calculate_port_mask(tc.params);
        if (tc.expected_error.has_value()) {
            ASSERT_FALSE(result.has_value());
            EXPECT_EQ(result.error(), make_error_code(*tc.expected_error));
            continue;
        }
        ASSERT_TRUE(result.has_value()) << "Unexpected error: " << result.error().message();
        EXPECT_EQ(*result, tc.expected_mask.value_or(0U));
    }
}

TEST(PortMask, PdschZeroDmrsNonSiRnti) {
    PortMaskParams params{};
    params.channel = ChannelType::Pdsch;
    params.num_antenna_ports = 4;
    params.dmrs_ports = 0x0000;
    params.rnti = 0x1234;

    const auto result = calculate_port_mask(params);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error(), make_error_code(OranErrc::PortMaskZeroResult));
}

TEST(PortMask, PdschPrecoding) {
    struct TestCase final {
        std::string_view description;
        PortMaskParams params;
        std::uint64_t expected_mask{};
    };

    static constexpr std::array CASES = {
            TestCase{
                    "Pdsch_Precoding_4ports",
                    {.channel = ChannelType::Pdsch,
                     .num_antenna_ports = 4,
                     .config = {.precoding_enabled = true},
                     .dmrs_ports = 0x0001,
                     .scid = 0,
                     .rnti = 0x1234,
                     .num_precoding_ports = 4},
                    0xF},
            TestCase{
                    "Pdsch_Precoding_2ports",
                    {.channel = ChannelType::Pdsch,
                     .num_antenna_ports = 4,
                     .config = {.precoding_enabled = true},
                     .dmrs_ports = 0x0003,
                     .scid = 1,
                     .rnti = 0x1234,
                     .num_precoding_ports = 2},
                    0x3},
            TestCase{
                    "Pdsch_Precoding_1port",
                    {.channel = ChannelType::Pdsch,
                     .num_antenna_ports = 4,
                     .config = {.precoding_enabled = true},
                     .dmrs_ports = 0x000F,
                     .scid = 0,
                     .rnti = 0x1234,
                     .num_precoding_ports = 1},
                    0x1},
            TestCase{
                    "Pdsch_Precoding_OverridesDmrs",
                    {.channel = ChannelType::Pdsch,
                     .num_antenna_ports = 4,
                     .config = {.precoding_enabled = true},
                     .dmrs_ports = 0x000F,
                     .scid = 0,
                     .rnti = 0x1234,
                     .num_precoding_ports = 2},
                    0x3},
            TestCase{
                    "Pdsch_Precoding_SiRntiIgnored",
                    {.channel = ChannelType::Pdsch,
                     .num_antenna_ports = 4,
                     .config = {.precoding_enabled = true},
                     .dmrs_ports = 0x0001,
                     .scid = 0,
                     .rnti = 0xFFFF,
                     .num_layers = 2,
                     .num_precoding_ports = 4},
                    0xF},
            // Edge: prec enabled but 0 ports -> falls through to DMRS
            TestCase{
                    "Pdsch_PrecEnabled_ZeroPorts",
                    {.channel = ChannelType::Pdsch,
                     .num_antenna_ports = 4,
                     .config = {.precoding_enabled = true},
                     .dmrs_ports = 0x0003,
                     .scid = 0,
                     .rnti = 0x1234,
                     .num_precoding_ports = 0},
                    0x3},
            // Edge: prec disabled but non-zero ports -> DMRS (prec ignored)
            TestCase{
                    "Pdsch_PrecDisabled_NonzeroPorts",
                    {.channel = ChannelType::Pdsch,
                     .num_antenna_ports = 4,
                     .dmrs_ports = 0x0001,
                     .scid = 0,
                     .rnti = 0x1234,
                     .num_precoding_ports = 4},
                    0x1},
            // Edge: bf enabled without prec -> DMRS (bf ignored for PDSCH)
            TestCase{
                    "Pdsch_BfOnly_DmrsFallback",
                    {.channel = ChannelType::Pdsch,
                     .num_antenna_ports = 4,
                     .config = {.bf_enabled = true},
                     .num_digital_bf_streams = 4,
                     .dmrs_ports = 0x0003,
                     .scid = 0,
                     .rnti = 0x1234},
                    0x3},
            TestCase{
                    "Pdsch_Mmimo_BfOnly_UsesDmrsNotDigBf",
                    {.channel = ChannelType::Pdsch,
                     .num_antenna_ports = 8,
                     .config = {.bf_enabled = true, .mimo_mode = MimoMode::MassiveMimo},
                     .num_digital_bf_streams = 2,
                     .dmrs_ports = 0x0005,
                     .scid = 0,
                     .rnti = 0x1234},
                    0x5},
            // Edge: both prec and bf enabled -> precoding wins (bf ignored for PDSCH)
            TestCase{
                    "Pdsch_PrecAndBf_PrecWins",
                    {.channel = ChannelType::Pdsch,
                     .num_antenna_ports = 4,
                     .config = {.bf_enabled = true, .precoding_enabled = true},
                     .num_digital_bf_streams = 4,
                     .dmrs_ports = 0x0001,
                     .scid = 0,
                     .rnti = 0x1234,
                     .num_precoding_ports = 2},
                    0x3},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);
        const auto result = calculate_port_mask(tc.params);
        ASSERT_TRUE(result.has_value()) << "Unexpected error: " << result.error().message();
        EXPECT_EQ(*result, tc.expected_mask);
    }
}

TEST(PortMask, PdcchDecision) {
    struct TestCase final {
        std::string_view description;
        PortMaskParams params;
        std::uint64_t expected_mask{};
    };

    static constexpr std::array CASES = {
            TestCase{
                    "Pdcch_Precoding_4ports",
                    {.channel = ChannelType::Pdcch,
                     .num_antenna_ports = 4,
                     .config = {.precoding_enabled = true},
                     .num_precoding_ports = 4},
                    0xF},
            TestCase{
                    "Pdcch_Precoding_2ports",
                    {.channel = ChannelType::Pdcch,
                     .num_antenna_ports = 4,
                     .config = {.precoding_enabled = true},
                     .num_precoding_ports = 2},
                    0x3},
            TestCase{
                    "Pdcch_Precoding_1port",
                    {.channel = ChannelType::Pdcch,
                     .num_antenna_ports = 4,
                     .config = {.precoding_enabled = true},
                     .num_precoding_ports = 1},
                    0x1},
            TestCase{
                    "Pdcch_BF_4streams",
                    {.channel = ChannelType::Pdcch,
                     .num_antenna_ports = 4,
                     .config = {.bf_enabled = true},
                     .num_digital_bf_streams = 4},
                    0xF},
            TestCase{
                    "Pdcch_BF_2streams",
                    {.channel = ChannelType::Pdcch,
                     .num_antenna_ports = 4,
                     .config = {.bf_enabled = true},
                     .num_digital_bf_streams = 2},
                    0x3},
            TestCase{
                    "pdcch_mmimo_bf_2streams",
                    {.channel = ChannelType::Pdcch,
                     .num_antenna_ports = 4,
                     .config = {.bf_enabled = true, .mimo_mode = MimoMode::MassiveMimo},
                     .num_digital_bf_streams = 2},
                    0x3},
            TestCase{
                    "Pdcch_BF_1stream",
                    {.channel = ChannelType::Pdcch,
                     .num_antenna_ports = 4,
                     .config = {.bf_enabled = true},
                     .num_digital_bf_streams = 1},
                    0x1},
            TestCase{"Pdcch_Neither", {.channel = ChannelType::Pdcch, .num_antenna_ports = 4}, 0x1},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);
        const auto result = calculate_port_mask(tc.params);
        ASSERT_TRUE(result.has_value()) << "Unexpected error: " << result.error().message();
        EXPECT_EQ(*result, tc.expected_mask);
    }
}

TEST(PortMask, PdcchPrecEdgeCases) {
    struct TestCase final {
        std::string_view description;
        PortMaskParams params;
        std::uint64_t expected_mask{};
    };

    static constexpr std::array CASES = {
            // Prec enabled but 0 ports -> falls through to BF
            TestCase{
                    "Pdcch_PrecEnabled_ZeroPorts",
                    {.channel = ChannelType::Pdcch,
                     .num_antenna_ports = 4,
                     .config = {.bf_enabled = true, .precoding_enabled = true},
                     .num_digital_bf_streams = 2,
                     .num_precoding_ports = 0},
                    0x3},
            // Prec disabled but non-zero ports -> BF wins
            TestCase{
                    "Pdcch_PrecDisabled_NonzeroPorts",
                    {.channel = ChannelType::Pdcch,
                     .num_antenna_ports = 4,
                     .config = {.bf_enabled = true},
                     .num_digital_bf_streams = 2,
                     .num_precoding_ports = 4},
                    0x3},
            // Both prec and BF -> prec wins
            TestCase{
                    "Pdcch_PrecAndBF_PrecWins",
                    {.channel = ChannelType::Pdcch,
                     .num_antenna_ports = 4,
                     .config = {.bf_enabled = true, .precoding_enabled = true},
                     .num_digital_bf_streams = 4,
                     .num_precoding_ports = 2},
                    0x3},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);
        const auto result = calculate_port_mask(tc.params);
        ASSERT_TRUE(result.has_value()) << "Unexpected error: " << result.error().message();
        EXPECT_EQ(*result, tc.expected_mask);
    }
}

TEST(PortMask, SsbDecision) {
    struct TestCase final {
        std::string_view description;
        PortMaskParams params;
        std::uint64_t expected_mask{};
    };

    static constexpr std::array CASES = {
            TestCase{
                    "Ssb_Precoding_4ports",
                    {.channel = ChannelType::Ssb,
                     .num_antenna_ports = 4,
                     .config = {.precoding_enabled = true},
                     .num_precoding_ports = 4},
                    0xF},
            TestCase{
                    "Ssb_BF_2streams",
                    {.channel = ChannelType::Ssb,
                     .num_antenna_ports = 4,
                     .config = {.bf_enabled = true},
                     .num_digital_bf_streams = 2},
                    0x3},
            TestCase{
                    "ssb_mmimo_bf_2streams",
                    {.channel = ChannelType::Ssb,
                     .num_antenna_ports = 4,
                     .config = {.bf_enabled = true, .mimo_mode = MimoMode::MassiveMimo},
                     .num_digital_bf_streams = 2},
                    0x3},
            TestCase{
                    "Ssb_BF_1stream",
                    {.channel = ChannelType::Ssb,
                     .num_antenna_ports = 4,
                     .config = {.bf_enabled = true},
                     .num_digital_bf_streams = 1},
                    0x1},
            TestCase{"Ssb_Neither", {.channel = ChannelType::Ssb, .num_antenna_ports = 4}, 0x1},
            TestCase{
                    "Ssb_PrecAndBF_PrecWins",
                    {.channel = ChannelType::Ssb,
                     .num_antenna_ports = 4,
                     .config = {.bf_enabled = true, .precoding_enabled = true},
                     .num_digital_bf_streams = 4,
                     .num_precoding_ports = 2},
                    0x3},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);
        const auto result = calculate_port_mask(tc.params);
        ASSERT_TRUE(result.has_value()) << "Unexpected error: " << result.error().message();
        EXPECT_EQ(*result, tc.expected_mask);
    }
}

TEST(PortMask, CsiRsDecision) {
    struct TestCase final {
        std::string_view description;
        PortMaskParams params;
        std::uint64_t expected_mask{};
    };

    static constexpr std::array CASES = {
            TestCase{
                    "CsiRs_Precoding_4ports",
                    {.channel = ChannelType::CsiRs,
                     .num_antenna_ports = 4,
                     .config = {.precoding_enabled = true},
                     .num_precoding_ports = 4},
                    0xF},
            TestCase{
                    "CsiRs_Precoding_2ports",
                    {.channel = ChannelType::CsiRs,
                     .num_antenna_ports = 4,
                     .config = {.precoding_enabled = true},
                     .num_precoding_ports = 2},
                    0x3},
            TestCase{
                    "CsiRs_BF_4streams",
                    {.channel = ChannelType::CsiRs,
                     .num_antenna_ports = 4,
                     .config = {.bf_enabled = true},
                     .num_digital_bf_streams = 4},
                    0xF},
            TestCase{
                    "CsiRs_BF_2streams",
                    {.channel = ChannelType::CsiRs,
                     .num_antenna_ports = 4,
                     .config = {.bf_enabled = true},
                     .num_digital_bf_streams = 2},
                    0x3},
            TestCase{
                    "csirs_mmimo_bf_2streams",
                    {.channel = ChannelType::CsiRs,
                     .num_antenna_ports = 4,
                     .config = {.bf_enabled = true, .mimo_mode = MimoMode::MassiveMimo},
                     .num_digital_bf_streams = 2,
                     .csirs_num_ports = 4},
                    0x3},
            TestCase{
                    "CsiRs_Neither_4ports",
                    {.channel = ChannelType::CsiRs, .num_antenna_ports = 4, .csirs_num_ports = 4},
                    0xF},
            TestCase{
                    "csirs_mmimo_row_ports_no_bf",
                    {.channel = ChannelType::CsiRs,
                     .num_antenna_ports = 4,
                     .config = {.mimo_mode = MimoMode::MassiveMimo},
                     .csirs_num_ports = 4},
                    0xF},
            TestCase{
                    "CsiRs_Neither_2ports",
                    {.channel = ChannelType::CsiRs, .num_antenna_ports = 4, .csirs_num_ports = 2},
                    0x3},
            TestCase{
                    "CsiRs_Neither_1port",
                    {.channel = ChannelType::CsiRs, .num_antenna_ports = 4, .csirs_num_ports = 1},
                    0x1},
            TestCase{
                    "CsiRs_PrecAndBF_PrecWins",
                    {.channel = ChannelType::CsiRs,
                     .num_antenna_ports = 4,
                     .config = {.bf_enabled = true, .precoding_enabled = true},
                     .num_digital_bf_streams = 4,
                     .num_precoding_ports = 2},
                    0x3},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);
        const auto result = calculate_port_mask(tc.params);
        ASSERT_TRUE(result.has_value()) << "Unexpected error: " << result.error().message();
        EXPECT_EQ(*result, tc.expected_mask);
    }
}

TEST(PortMask, DlNonPdschBfZeroStreamsTableDriven) {
    struct Case final {
        std::string_view description;
        ChannelType channel{};
        MimoMode mode{};
        std::uint8_t csirs_num_ports{};
        OranErrc expected_error{};
    };

    static constexpr std::array CASES = {
            Case{"pdcch_regular",
                 ChannelType::Pdcch,
                 MimoMode::Regular,
                 0,
                 OranErrc::PortMaskDigBfStreamsZero},
            Case{"pdcch_mmimo",
                 ChannelType::Pdcch,
                 MimoMode::MassiveMimo,
                 0,
                 OranErrc::PortMaskDigBfStreamsZero},
            Case{"ssb_regular",
                 ChannelType::Ssb,
                 MimoMode::Regular,
                 0,
                 OranErrc::PortMaskDigBfStreamsZero},
            Case{"ssb_mmimo",
                 ChannelType::Ssb,
                 MimoMode::MassiveMimo,
                 0,
                 OranErrc::PortMaskDigBfStreamsZero},
            Case{"csirs_regular",
                 ChannelType::CsiRs,
                 MimoMode::Regular,
                 4,
                 OranErrc::PortMaskDigBfStreamsZero},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);
        PortMaskParams params{};
        params.channel = tc.channel;
        params.num_antenna_ports = 4;
        params.config.bf_enabled = true;
        params.config.mimo_mode = tc.mode;
        params.num_digital_bf_streams = 0;
        params.csirs_num_ports = tc.csirs_num_ports;

        const auto result = calculate_port_mask(params);
        ASSERT_FALSE(result.has_value());
        EXPECT_EQ(result.error(), make_error_code(tc.expected_error));
    }
}

TEST(PortMask, CsiRsMmimoZeroStreamsUsesLogicalPorts) {
    PortMaskParams params{};
    params.channel = ChannelType::CsiRs;
    params.num_antenna_ports = 4;
    params.config.bf_enabled = true;
    params.config.mimo_mode = MimoMode::MassiveMimo;
    params.num_digital_bf_streams = 0;
    params.csirs_num_ports = 4;

    const auto result = calculate_port_mask(params);
    ASSERT_TRUE(result.has_value()) << "Unexpected error: " << result.error().message();
    EXPECT_EQ(*result, std::uint64_t{0xF});
}

TEST(PortMask, CsiRsNeither0Ports) {
    PortMaskParams params{};
    params.channel = ChannelType::CsiRs;
    params.num_antenna_ports = 4;
    params.csirs_num_ports = 0;

    const auto result = calculate_port_mask(params);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error(), make_error_code(OranErrc::PortMaskZeroResult));
}

TEST(PortMask, PortMaskNBits) {
    struct Case final {
        std::uint16_t n{};
        std::uint64_t expected{};
    };
    static constexpr std::array CASES = {
            Case{0, 0x0000000000000000ULL},
            Case{1, 0x0000000000000001ULL},
            Case{4, 0x000000000000000FULL},
            Case{16, 0x000000000000FFFFULL},
            Case{32, 0x00000000FFFFFFFFULL},
            Case{63, 0x7FFFFFFFFFFFFFFFULL},
            Case{64, 0xFFFFFFFFFFFFFFFFULL},
            Case{65, 0xFFFFFFFFFFFFFFFFULL},
            Case{128, 0xFFFFFFFFFFFFFFFFULL},
    };
    for (const auto &[n, expected] : CASES) {
        SCOPED_TRACE(fmt::format("n={}", n));
        EXPECT_EQ(aerial::oran::port_mask_n_bits(n), expected);
    }
}

// NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

} // namespace

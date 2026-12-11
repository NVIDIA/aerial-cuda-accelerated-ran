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
#include <ios>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>
#include <tl/expected.hpp>
#include <wise_enum.h>

#include "oran/csi_rs_utils.hpp"

namespace {

using aerial::oran::compute_csi_rs_port_map;
using aerial::oran::compute_csi_rs_re_mask;
using aerial::oran::CsiRsError;
using aerial::oran::CsiRsParams;
using aerial::oran::get_csi_rs_num_ports;

// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

struct CsiRsTestCase final {
    std::uint8_t row{};
    std::uint16_t freq_domain{};
    std::uint8_t symb_l0{};
    std::uint8_t symb_l1{};
    std::optional<std::uint16_t> expected_re_mask;     //!< nullopt if error expected (combined)
    std::optional<std::uint16_t> expected_symbol_mask; //!< nullopt if error expected
    std::optional<std::uint8_t> expected_num_ports;    //!< nullopt if error expected
    CsiRsError expected_error{};                       //!< Expected error if result is error
    std::string_view description;
};

// Test cases based on 3GPP 38.211 Table 7.4.1.5.3-1
// Expected values computed from the CSI-RS row configuration table:
// - Row 1: TRS pattern, 3 k_bar positions (offsets 0,4,8), single k from freq_domain
// - Rows 2+: k scaled by 2 (except row 4 scaled by 4, rows 1,2 no scaling)
// - RE mask: bit (11-k) for each occupied RE
// - Symbol mask: bit l for each occupied symbol
constexpr std::array TEST_CASES = {
        // ========== Row 1 (TRS, 1 port) ==========
        // Row 1 has len_k_bar=3 with k_indices={0,0,0}, k_offsets={0,4,8}
        // So for any single freq_domain bit, we get 3 REs at k, k+4, k+8
        CsiRsTestCase{1, 0b0001, 4, 0, 0x888, 0x0010, 1, {}, "Row 1: k=0, l0=4 (REs at 0,4,8)"},
        CsiRsTestCase{1, 0b0010, 4, 0, 0x444, 0x0010, 1, {}, "Row 1: k=1, l0=4 (REs at 1,5,9)"},
        CsiRsTestCase{1, 0b0100, 4, 0, 0x222, 0x0010, 1, {}, "Row 1: k=2, l0=4 (REs at 2,6,10)"},
        CsiRsTestCase{1, 0b0111, 4, 0, 0x888, 0x0010, 1, {}, "Row 1: max_k=1, uses first bit only"},

        // ========== Row 2 (1 port) ==========
        // Row 2 has len_k_bar=1, len_k_prime=1, no scaling
        CsiRsTestCase{2, 0b0000000001, 6, 0, 0x800, 0x0040, 1, {}, "Row 2: k=0, l0=6"},
        CsiRsTestCase{2, 0b0000000010, 6, 0, 0x400, 0x0040, 1, {}, "Row 2: k=1, l0=6"},
        CsiRsTestCase{2, 0b0100000000, 6, 0, 0x008, 0x0040, 1, {}, "Row 2: k=8, l0=6"},

        // ========== Row 3 (2 ports, CDM2) ==========
        // Row 3 has len_k_prime=2, k scaled by 2
        CsiRsTestCase{3, 0b000001, 5, 0, 0xC00, 0x0020, 2, {}, "Row 3: k=0*2=0, 2 REs"},
        CsiRsTestCase{3, 0b000010, 5, 0, 0x300, 0x0020, 2, {}, "Row 3: k=1*2=2, 2 REs"},
        CsiRsTestCase{3, 0b000100, 5, 0, 0x0C0, 0x0020, 2, {}, "Row 3: k=2*2=4, 2 REs"},

        // ========== Row 4 (4 ports) ==========
        // Row 4 has len_k_bar=2 (offsets 0,2), len_k_prime=2, k scaled by 4
        CsiRsTestCase{4, 0b001, 5, 0, 0xF00, 0x0020, 4, {}, "Row 4: k=0*4=0, 4 REs"},
        CsiRsTestCase{4, 0b010, 5, 0, 0x0F0, 0x0020, 4, {}, "Row 4: k=1*4=4, 4 REs"},

        // ========== Row 5 (4 ports, 2 l_bar positions) ==========
        // Row 5 has len_l_bar=2, l_offsets={0,1}, so symbols l0 and l0+1
        CsiRsTestCase{5, 0b000001, 4, 8, 0xC00, 0x0030, 4, {}, "Row 5: k=0, l0=4 (symbols 4,5)"},
        CsiRsTestCase{5, 0b000010, 4, 8, 0x300, 0x0030, 4, {}, "Row 5: k=1*2=2 (symbols 4,5)"},

        // ========== Row 6 (8 ports) ==========
        // Row 6 has len_k_bar=4, each k_bar uses different ki entry
        CsiRsTestCase{6, 0b000001, 5, 0, 0xC00, 0x0020, 8, {}, "Row 6: k0=0"},
        CsiRsTestCase{6, 0b000011, 5, 0, 0xF00, 0x0020, 8, {}, "Row 6: k0=0,k1=1"},
        CsiRsTestCase{6, 0b001111, 5, 0, 0xFF0, 0x0020, 8, {}, "Row 6: k0-k3"},

        // ========== Row 7 (8 ports, 2 symbols) ==========
        CsiRsTestCase{7, 0b000001, 4, 8, 0xC00, 0x0030, 8, {}, "Row 7: k0=0 (symbols l0,l0+1)"},
        CsiRsTestCase{7, 0b000011, 4, 8, 0xF00, 0x0030, 8, {}, "Row 7: k0=0,k1=1"},

        // ========== Row 8 (8 ports, CDM4) ==========
        CsiRsTestCase{8, 0b000001, 5, 0, 0xC00, 0x0020, 8, {}, "Row 8: k0=0"},
        CsiRsTestCase{8, 0b000011, 5, 0, 0xF00, 0x0020, 8, {}, "Row 8: k0=0,k1=1"},

        // ========== Row 9 (12 ports) ==========
        CsiRsTestCase{9, 0b000001, 5, 0, 0xC00, 0x0020, 12, {}, "Row 9: k0=0"},
        CsiRsTestCase{9, 0b111111, 5, 0, 0xFFF, 0x0020, 12, {}, "Row 9: k0-k5"},

        // ========== Row 10 (12 ports, CDM4, len_l_prime=2) ==========
        // Row 10 has len_l_prime=2, so symbols l0 and l0+1
        CsiRsTestCase{10, 0b000001, 5, 0, 0xC00, 0x0060, 12, {}, "Row 10: k0=0 (symbols 5,6)"},
        CsiRsTestCase{10, 0b000111, 5, 0, 0xFC0, 0x0060, 12, {}, "Row 10: k0-k2"},

        // ========== Row 11 (16 ports, 2 l_bar) ==========
        CsiRsTestCase{11, 0b000001, 4, 8, 0xC00, 0x0030, 16, {}, "Row 11: k0=0 (symbols 4,5)"},

        // ========== Row 12 (16 ports, CDM4, len_l_prime=2) ==========
        CsiRsTestCase{12, 0b000001, 5, 0, 0xC00, 0x0060, 16, {}, "Row 12: k0=0 (symbols 5,6)"},
        CsiRsTestCase{12, 0b001111, 5, 0, 0xFF0, 0x0060, 16, {}, "Row 12: k0-k3"},

        // ========== Row 13 (24 ports, 4 l_bar) ==========
        // Row 13 has max_l=2, l_indices={0,0,1,1}, l_offsets={0,1,0,1}
        CsiRsTestCase{13, 0b000001, 4, 8, 0xC00, 0x0330, 24, {}, "Row 13: k0=0 (symbols 4,5,8,9)"},

        // ========== Row 14 (24 ports, 2 l_bar, CDM4, len_l_prime=2) ==========
        // Row 14 has max_l=2, l_indices={0,1}, l_offsets={0,0}, len_l_prime=2
        CsiRsTestCase{14, 0b000001, 4, 8, 0xC00, 0x0330, 24, {}, "Row 14: k0=0 (symbols 4,5,8,9)"},

        // ========== Row 15 (24 ports, CDM8, len_l_prime=4) ==========
        // Row 15 has len_l_prime=4, so symbols l0,l0+1,l0+2,l0+3
        CsiRsTestCase{15, 0b000001, 5, 0, 0xC00, 0x01E0, 24, {}, "Row 15: k0=0 (symbols 5,6,7,8)"},

        // ========== Row 16 (32 ports, 4 l_bar) ==========
        CsiRsTestCase{16, 0b000001, 4, 8, 0xC00, 0x0330, 32, {}, "Row 16: k0=0 (symbols 4,5,8,9)"},

        // ========== Row 17 (32 ports, 2 l_bar, CDM4, len_l_prime=2) ==========
        CsiRsTestCase{17, 0b000001, 4, 8, 0xC00, 0x0330, 32, {}, "Row 17: k0=0 (symbols 4,5,8,9)"},

        // ========== Row 18 (32 ports, CDM8, len_l_prime=4) ==========
        CsiRsTestCase{18, 0b000001, 5, 0, 0xC00, 0x01E0, 32, {}, "Row 18: k0=0 (symbols 5,6,7,8)"},
        CsiRsTestCase{18, 0b001111, 5, 0, 0xFF0, 0x01E0, 32, {}, "Row 18: k0-k3"},

        // ========== Invalid cases ==========
        CsiRsTestCase{
                0,
                0b0001,
                4,
                0,
                std::nullopt,
                std::nullopt,
                std::nullopt,
                CsiRsError::InvalidRow,
                "Invalid row 0"},
        CsiRsTestCase{
                19,
                0b0001,
                4,
                0,
                std::nullopt,
                std::nullopt,
                std::nullopt,
                CsiRsError::InvalidRow,
                "Invalid row 19"},
        CsiRsTestCase{
                255,
                0b0001,
                4,
                0,
                std::nullopt,
                std::nullopt,
                std::nullopt,
                CsiRsError::InvalidRow,
                "Invalid row 255"},
        CsiRsTestCase{
                1,
                0,
                4,
                0,
                std::nullopt,
                std::nullopt,
                std::nullopt,
                CsiRsError::InvalidFreqDomain,
                "Empty freq_domain"},
        CsiRsTestCase{
                1,
                0b11110000,
                4,
                0,
                std::nullopt,
                std::nullopt,
                std::nullopt,
                CsiRsError::InvalidFreqDomain,
                "freq_domain outside valid bits"},
        CsiRsTestCase{
                1,
                0b0001,
                14,
                0,
                std::nullopt,
                std::nullopt,
                std::nullopt,
                CsiRsError::InvalidSymbol,
                "Invalid symb_l0=14"},
        // Rows with max_l > 1 (rows 13, 14, 16, 17) use symb_l1 and validate it
        CsiRsTestCase{
                13,
                0b000001,
                4,
                14,
                std::nullopt,
                std::nullopt,
                std::nullopt,
                CsiRsError::InvalidSymbol,
                "Row 13: Invalid symb_l1=14"},
        CsiRsTestCase{
                14,
                0b000001,
                4,
                14,
                std::nullopt,
                std::nullopt,
                std::nullopt,
                CsiRsError::InvalidSymbol,
                "Row 14: Invalid symb_l1=14"},
        CsiRsTestCase{
                16,
                0b000001,
                4,
                14,
                std::nullopt,
                std::nullopt,
                std::nullopt,
                CsiRsError::InvalidSymbol,
                "Row 16: Invalid symb_l1=14"},

        // ========== Boundary cases ==========
        CsiRsTestCase{1, 0b0111, 13, 0, 0x888, 0x2000, 1, {}, "Row 1: max l0=13"},
        CsiRsTestCase{1, 0b0111, 0, 0, 0x888, 0x0001, 1, {}, "Row 1: min l0=0"},
        CsiRsTestCase{2, 0b10000000000, 6, 0, 0x002, 0x0040, 1, {}, "Row 2: max k=10"},
};

TEST(CsiRsUtilsTest, ComputeReMaskAndPortsTableDriven) {
    for (const auto &tc : TEST_CASES) {
        SCOPED_TRACE(tc.description);

        const CsiRsParams params{
                .row = tc.row,
                .freq_domain = tc.freq_domain,
                .symb_l0 = tc.symb_l0,
                .symb_l1 = tc.symb_l1};

        const auto result = compute_csi_rs_re_mask(params);

        if (tc.expected_re_mask.has_value()) {
            // Success case
            ASSERT_TRUE(result.has_value())
                    << "Expected success but got error: " << wise_enum::to_string(result.error());
            // NOLINTBEGIN(bugprone-unchecked-optional-access)
            EXPECT_EQ(result->combined_re_mask, tc.expected_re_mask.value())
                    << "RE mask mismatch (got 0x" << std::hex << result->combined_re_mask
                    << ", expected 0x" << tc.expected_re_mask.value() << std::dec << ")";
            EXPECT_EQ(result->symbol_mask, tc.expected_symbol_mask.value())
                    << "Symbol mask mismatch (got 0x" << std::hex << result->symbol_mask
                    << ", expected 0x" << tc.expected_symbol_mask.value() << std::dec << ")";
            EXPECT_EQ(result->num_ports, tc.expected_num_ports.value());
            // NOLINTEND(bugprone-unchecked-optional-access)
        } else {
            // Error case
            ASSERT_FALSE(result.has_value()) << "Expected error but got success with re_mask=0x"
                                             << std::hex << result->combined_re_mask << std::dec;
            EXPECT_EQ(result.error(), tc.expected_error)
                    << "Error mismatch (got " << wise_enum::to_string(result.error())
                    << ", expected " << wise_enum::to_string(tc.expected_error) << ")";
        }
    }
}

TEST(CsiRsUtilsTest, GetNumPortsValidRows) {
    // Test all valid rows (1-18)
    constexpr std::array<std::uint8_t, 18> EXPECTED_PORTS = {
            1,  // Row 1
            1,  // Row 2
            2,  // Row 3
            4,  // Row 4
            4,  // Row 5
            8,  // Row 6
            8,  // Row 7
            8,  // Row 8
            12, // Row 9
            12, // Row 10
            16, // Row 11
            16, // Row 12
            24, // Row 13
            24, // Row 14
            24, // Row 15
            32, // Row 16
            32, // Row 17
            32, // Row 18
    };

    for (std::uint8_t row = 1; row <= 18; ++row) {
        SCOPED_TRACE("Row " + std::to_string(row));
        const auto result = get_csi_rs_num_ports(row);
        ASSERT_TRUE(result.has_value()) << "Expected success for row " << static_cast<int>(row);
        EXPECT_EQ(result.value(), EXPECTED_PORTS.at(row - 1));
    }
}

TEST(CsiRsUtilsTest, GetNumPortsInvalidRows) {
    // Row 0
    auto result = get_csi_rs_num_ports(0);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error(), CsiRsError::InvalidRow);

    // Row 19
    result = get_csi_rs_num_ports(19);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error(), CsiRsError::InvalidRow);

    // Row 255
    result = get_csi_rs_num_ports(255);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error(), CsiRsError::InvalidRow);
}

TEST(CsiRsUtilsTest, WiseEnumReflection) {
    // Verify wise_enum works for CsiRsError
    EXPECT_EQ(wise_enum::to_string(CsiRsError::InvalidRow), "InvalidRow");
    EXPECT_EQ(wise_enum::to_string(CsiRsError::InvalidFreqDomain), "InvalidFreqDomain");
    EXPECT_EQ(wise_enum::to_string(CsiRsError::InvalidSymbol), "InvalidSymbol");

    // Verify enum size
    EXPECT_EQ(wise_enum::size<CsiRsError>, 3U);
}

TEST(CsiRsUtilsTest, FreqDomainBitLimiting) {
    // Test that extra bits beyond max_k are ignored
    // Row 1 has max_k=1, so only first bit is used
    const CsiRsParams params{.row = 1, .freq_domain = 0b0111, .symb_l0 = 4, .symb_l1 = 0};

    const auto result = compute_csi_rs_re_mask(params);
    ASSERT_TRUE(result.has_value());
    // Only first bit used, so same result as freq_domain=0b0001
    EXPECT_EQ(result->combined_re_mask, 0x888);
}

TEST(CsiRsReMask, PerCdmGroupReMasks) {
    struct Case {
        std::string_view description;
        CsiRsParams params;
        std::uint8_t expected_num_groups{};
        std::vector<std::uint16_t> expected_re_masks; //!< per CDM group
    };

    const std::vector<Case> test_cases = {
            {"Row1_TRS_1group", {.row = 1, .freq_domain = 0x0001, .symb_l0 = 4}, 1, {0x888}},
            {"Row2_1port_1group", {.row = 2, .freq_domain = 0x0001, .symb_l0 = 4}, 1, {0x800}},
            {"Row3_2port_1group", {.row = 3, .freq_domain = 0x0001, .symb_l0 = 5}, 1, {0xC00}},
            {"Row4_4port_2groups",
             {.row = 4, .freq_domain = 0x0001, .symb_l0 = 5},
             2,
             {0xC00, 0x300}},
            {"Row6_8port_4groups",
             {.row = 6, .freq_domain = 0x000F, .symb_l0 = 5},
             4,
             {0xC00, 0x300, 0x0C0, 0x030}},
            {"Row8_CDM4_2groups",
             {.row = 8, .freq_domain = 0x0003, .symb_l0 = 5},
             2,
             {0xC00, 0x300}},
            {"Row9_12port_6groups",
             {.row = 9, .freq_domain = 0x003F, .symb_l0 = 5},
             6,
             {0xC00, 0x300, 0x0C0, 0x030, 0x00C, 0x003}},
    };

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.description);
        const auto result = compute_csi_rs_re_mask(tc.params);
        ASSERT_TRUE(result.has_value())
                << "Expected success but got error: " << wise_enum::to_string(result.error());
        ASSERT_EQ(result->num_cdm_groups, tc.expected_num_groups);
        for (std::uint8_t g = 0; g < tc.expected_num_groups; ++g) {
            EXPECT_EQ(result->cdm_groups.at(g).re_mask, tc.expected_re_masks.at(g))
                    << "CDM group " << static_cast<int>(g) << " RE mask mismatch (got 0x"
                    << std::hex << result->cdm_groups.at(g).re_mask << ", expected 0x"
                    << tc.expected_re_masks.at(g) << std::dec << ")";
        }
        // Combined mask is OR of all group masks
        std::uint16_t combined = 0;
        for (std::uint8_t g = 0; g < result->num_cdm_groups; ++g) {
            combined |= result->cdm_groups.at(g).re_mask;
        }
        EXPECT_EQ(combined, result->combined_re_mask);
    }
}

TEST(CsiRsPortMap, PerPortSymbolAndReMask) {
    struct ExpectedPortTx final {
        std::uint8_t port{};
        std::uint16_t symbol_mask{};
        std::uint16_t re_mask{};
    };

    struct PortMapCase final {
        std::string_view description;
        CsiRsParams params;
        std::uint8_t expected_num_ports{};
        std::vector<ExpectedPortTx> expected_ports;
    };
    // sym_l0=2, sym_l1=4 used for multi-l_bar cases
    const std::vector<PortMapCase> test_cases = {
            // Row 1: TRS, 1 port, single l_bar
            {"Row1_TRS_1port",
             {.row = 1, .freq_domain = 0x0001, .symb_l0 = 4},
             1,
             {{.port = 0, .symbol_mask = 0x0010, .re_mask = 0x888}}},

            // Row 2: 1 port, single l_bar
            {"Row2_1port",
             {.row = 2, .freq_domain = 0x0001, .symb_l0 = 6},
             1,
             {{.port = 0, .symbol_mask = 0x0040, .re_mask = 0x800}}},

            // Row 3: 2 ports, CDM2, single l_bar — both ports same symbol/RE
            {"Row3_2port",
             {.row = 3, .freq_domain = 0x0001, .symb_l0 = 5},
             2,
             {{.port = 0, .symbol_mask = 0x0020, .re_mask = 0xC00},
              {.port = 1, .symbol_mask = 0x0020, .re_mask = 0xC00}}},

            // Row 4: 4 ports, 2 CDM groups, single l_bar — same symbol, different RE
            {"Row4_4port_2CDM",
             {.row = 4, .freq_domain = 0x0001, .symb_l0 = 5},
             4,
             {{.port = 0, .symbol_mask = 0x0020, .re_mask = 0xC00},
              {.port = 1, .symbol_mask = 0x0020, .re_mask = 0xC00},
              {.port = 2, .symbol_mask = 0x0020, .re_mask = 0x300},
              {.port = 3, .symbol_mask = 0x0020, .re_mask = 0x300}}},

            // Row 5: 4 ports, 2 l_bar — ports 0-1 on sym_l0, ports 2-3 on sym_l1
            {"Row5_4port_2lbar",
             {.row = 5, .freq_domain = 0x0004, .symb_l0 = 2, .symb_l1 = 3},
             4,
             {{.port = 0, .symbol_mask = 0x0004, .re_mask = 0x0C0},
              {.port = 1, .symbol_mask = 0x0004, .re_mask = 0x0C0},
              {.port = 2, .symbol_mask = 0x0008, .re_mask = 0x0C0},
              {.port = 3, .symbol_mask = 0x0008, .re_mask = 0x0C0}}},

            // Row 7: 8 ports, 2 CDM × 2 l_bar
            {"Row7_8port_2CDM_2lbar",
             {.row = 7, .freq_domain = 0x0030, .symb_l0 = 4, .symb_l1 = 5},
             8,
             {{.port = 0, .symbol_mask = 0x0010, .re_mask = 0x00C},
              {.port = 1, .symbol_mask = 0x0010, .re_mask = 0x00C},
              {.port = 2, .symbol_mask = 0x0010, .re_mask = 0x003},
              {.port = 3, .symbol_mask = 0x0010, .re_mask = 0x003},
              {.port = 4, .symbol_mask = 0x0020, .re_mask = 0x00C},
              {.port = 5, .symbol_mask = 0x0020, .re_mask = 0x00C},
              {.port = 6, .symbol_mask = 0x0020, .re_mask = 0x003},
              {.port = 7, .symbol_mask = 0x0020, .re_mask = 0x003}}},

            // Row 8: 8 ports, CDM4, single l_bar — all same symbol
            {"Row8_CDM4_8port",
             {.row = 8, .freq_domain = 0x0003, .symb_l0 = 5},
             8,
             {{.port = 0, .symbol_mask = 0x0020, .re_mask = 0xC00},
              {.port = 3, .symbol_mask = 0x0020, .re_mask = 0xC00},
              {.port = 4, .symbol_mask = 0x0020, .re_mask = 0x300},
              {.port = 7, .symbol_mask = 0x0020, .re_mask = 0x300}}},

            // Row 11: 16 ports, 4 CDM groups × 2 l_bar (cdm_group_size=2)
            // l_indices={0,0}, l_offsets={0,1}: l_bar 0→sym_l0, l_bar 1→sym_l0+1
            // With freq_domain=0x0007 (3 bits, max_k=3): ki={0,2,4}
            // CDM 0: RE 0xC00, CDM 1: RE 0x300, CDM 2: RE 0x0C0
            // CDM 3 (k_bar=3): ki[3]=0 (only 3 ki values), same RE as CDM 0 → 0xC00
            {"Row11_16port",
             {.row = 11, .freq_domain = 0x0007, .symb_l0 = 2, .symb_l1 = 4},
             16,
             {{.port = 0, .symbol_mask = 0x0004, .re_mask = 0xC00},
              {.port = 1, .symbol_mask = 0x0004, .re_mask = 0xC00},
              {.port = 4, .symbol_mask = 0x0004, .re_mask = 0x0C0},
              {.port = 6, .symbol_mask = 0x0004, .re_mask = 0xC00},
              {.port = 8, .symbol_mask = 0x0008, .re_mask = 0xC00},
              {.port = 12, .symbol_mask = 0x0008, .re_mask = 0x0C0}}},

            // Row 13: 24 ports, 3 CDM × 4 l_bar
            {"Row13_24port",
             {.row = 13, .freq_domain = 0x0007, .symb_l0 = 2, .symb_l1 = 4},
             24,
             {{.port = 0, .symbol_mask = 0x0004, .re_mask = 0xC00},
              {.port = 6, .symbol_mask = 0x0008, .re_mask = 0xC00},
              {.port = 12, .symbol_mask = 0x0010, .re_mask = 0xC00},
              {.port = 18, .symbol_mask = 0x0020, .re_mask = 0xC00}}},

            // Row 14: 24 ports, CDM4, 2 l_bar, len_l_prime=2
            // l_indices={0,1}, l_offsets={0,0}: each port spans 2 symbols (l, l+1)
            {"Row14_CDM4_24port",
             {.row = 14, .freq_domain = 0x0007, .symb_l0 = 2, .symb_l1 = 4},
             24,
             {{.port = 0, .symbol_mask = 0x000C, .re_mask = 0xC00},
              {.port = 3, .symbol_mask = 0x000C, .re_mask = 0xC00},
              {.port = 12, .symbol_mask = 0x0030, .re_mask = 0xC00},
              {.port = 15, .symbol_mask = 0x0030, .re_mask = 0xC00}}},

            // Row 15: 24 ports, CDM8, single l_bar, len_l_prime=4
            // Each port spans 4 symbols: l0, l0+1, l0+2, l0+3
            {"Row15_CDM8_24port",
             {.row = 15, .freq_domain = 0x0007, .symb_l0 = 5},
             24,
             {{.port = 0, .symbol_mask = 0x01E0, .re_mask = 0xC00},
              {.port = 7, .symbol_mask = 0x01E0, .re_mask = 0xC00},
              {.port = 8, .symbol_mask = 0x01E0, .re_mask = 0x300},
              {.port = 23, .symbol_mask = 0x01E0, .re_mask = 0x0C0}}},

            // Row 16: 32 ports, 4 CDM × 4 l_bar (the TV 13367 case)
            // ki={0,2,4,6}: CDM0=0xC00, CDM1=0x300, CDM2=0x0C0, CDM3=0x030
            {"Row16_32port",
             {.row = 16, .freq_domain = 0x003F, .symb_l0 = 2, .symb_l1 = 4},
             32,
             {{.port = 0, .symbol_mask = 0x0004, .re_mask = 0xC00},
              {.port = 1, .symbol_mask = 0x0004, .re_mask = 0xC00},
              {.port = 2, .symbol_mask = 0x0004, .re_mask = 0x300},
              {.port = 6, .symbol_mask = 0x0004, .re_mask = 0x030},
              {.port = 8, .symbol_mask = 0x0008, .re_mask = 0xC00},
              {.port = 16, .symbol_mask = 0x0010, .re_mask = 0xC00},
              {.port = 24, .symbol_mask = 0x0020, .re_mask = 0xC00},
              {.port = 31, .symbol_mask = 0x0020, .re_mask = 0x030}}},

            // Row 17: 32 ports, CDM4, 2 l_bar, len_l_prime=2
            // Each port spans 2 symbols: l, l+1
            {"Row17_CDM4_32port",
             {.row = 17, .freq_domain = 0x000F, .symb_l0 = 2, .symb_l1 = 4},
             32,
             {{.port = 0, .symbol_mask = 0x000C, .re_mask = 0xC00},
              {.port = 3, .symbol_mask = 0x000C, .re_mask = 0xC00},
              {.port = 16, .symbol_mask = 0x0030, .re_mask = 0xC00},
              {.port = 31, .symbol_mask = 0x0030, .re_mask = 0x030}}},

            // Row 18: 32 ports, CDM8, single l_bar, len_l_prime=4
            // Each port spans 4 symbols: l0, l0+1, l0+2, l0+3
            // ki={0,2,4,6}: CDM0=0xC00, CDM1=0x300, CDM2=0x0C0, CDM3=0x030
            {"Row18_CDM8_32port",
             {.row = 18, .freq_domain = 0x000F, .symb_l0 = 5},
             32,
             {{.port = 0, .symbol_mask = 0x01E0, .re_mask = 0xC00},
              {.port = 7, .symbol_mask = 0x01E0, .re_mask = 0xC00},
              {.port = 8, .symbol_mask = 0x01E0, .re_mask = 0x300},
              {.port = 24, .symbol_mask = 0x01E0, .re_mask = 0x030},
              {.port = 31, .symbol_mask = 0x01E0, .re_mask = 0x030}}},
    };

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.description);
        const auto result = compute_csi_rs_port_map(tc.params);
        ASSERT_TRUE(result.has_value())
                << "Expected success but got error: " << wise_enum::to_string(result.error());
        ASSERT_EQ(result->num_ports, tc.expected_num_ports);
        for (const auto &ep : tc.expected_ports) {
            SCOPED_TRACE("port " + std::to_string(ep.port));
            EXPECT_EQ(result->ports.at(ep.port).symbol_mask, ep.symbol_mask)
                    << "symbol_mask mismatch (got 0x" << std::hex
                    << result->ports.at(ep.port).symbol_mask << ", expected 0x" << ep.symbol_mask
                    << std::dec << ")";
            EXPECT_EQ(result->ports.at(ep.port).re_mask, ep.re_mask)
                    << "re_mask mismatch (got 0x" << std::hex << result->ports.at(ep.port).re_mask
                    << ", expected 0x" << ep.re_mask << std::dec << ")";
        }
    }
}

TEST(CsiRsPortMap, ErrorCases) {
    // Invalid row 0
    EXPECT_EQ(
            compute_csi_rs_port_map({.row = 0, .freq_domain = 1, .symb_l0 = 4}).error(),
            CsiRsError::InvalidRow);
    // Invalid row 19
    EXPECT_EQ(
            compute_csi_rs_port_map({.row = 19, .freq_domain = 1, .symb_l0 = 4}).error(),
            CsiRsError::InvalidRow);
    // Empty frequency domain
    EXPECT_EQ(
            compute_csi_rs_port_map({.row = 2, .freq_domain = 0, .symb_l0 = 4}).error(),
            CsiRsError::InvalidFreqDomain);
}

TEST(CsiRsFlowGroupsBySymbol, UnoccupiedSymbolHasNoGroups) {
    const aerial::oran::CsiRsFlowGroupsBySymbol groups{};
    const auto &symbol_groups = groups.for_symbol(4);
    EXPECT_EQ(symbol_groups.count, 0);
    EXPECT_EQ(symbol_groups.re_mask, 0);
    EXPECT_EQ(symbol_groups.port_mask, 0U);
}

TEST(CsiRsFlowGroupsBySymbol, LooksUpAddedSymbols) {
    aerial::oran::CsiRsFlowGroupsBySymbol groups{};
    auto &sym8 = groups.add_symbol(8);
    sym8.count = 1;
    sym8.re_mask = 0xCC0;
    auto &sym12 = groups.add_symbol(12);
    sym12.count = 2;
    sym12.re_mask = 0x330;

    EXPECT_EQ(groups.for_symbol(8).re_mask, 0xCC0);
    EXPECT_EQ(groups.for_symbol(8).count, 1);
    EXPECT_EQ(groups.for_symbol(12).re_mask, 0x330);
    EXPECT_EQ(groups.for_symbol(12).count, 2);
    EXPECT_EQ(groups.for_symbol(9).count, 0) << "symbol never added";
}

TEST(CsiRsFlowGroupsBySymbol, RejectsMoreSymbolsThanAnyRowOccupies) {
    aerial::oran::CsiRsFlowGroupsBySymbol groups{};
    constexpr auto MAX_SYMBOLS =
            static_cast<std::uint8_t>(aerial::oran::MAX_CSI_RS_SYMBOLS_PER_RESOURCE);
    for (std::uint8_t sym = 0; sym < MAX_SYMBOLS; ++sym) {
        static_cast<void>(groups.add_symbol(sym));
    }
    EXPECT_THROW(static_cast<void>(groups.add_symbol(MAX_SYMBOLS)), std::out_of_range);
}

// NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

} // namespace

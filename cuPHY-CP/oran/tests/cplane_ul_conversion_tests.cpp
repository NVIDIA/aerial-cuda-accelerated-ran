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

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include <aerial-fh-driver/oran.hpp>
#include <scf_5g_fapi.h>

#include <gsl-lite/gsl-lite.hpp>
#include <gtest/gtest.h>
#include <wise_enum.h>

#include "aerial/casts/casts.hpp"
#include "fapi_test_helpers.hpp"
#include "oran/bfw_store.hpp"
#include "oran/bfw_utils.hpp"
#include "oran/cplane_types.hpp"
#include "oran/fapi_to_cplane.hpp"
#include "oran/oran_errors.hpp"
#include "oran/prach_utils.hpp"

namespace {

// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers,cppcoreguidelines-pro-type-union-access)

using aerial::oran::ChannelType;
using aerial::oran::MimoMode;
using aerial::oran::OranErrc;
using aerial::oran::RuSectionMode;

// Common test data from shared helpers
using aerial::oran::test::DEFAULT_TEST_SLOT_TIMING;
using aerial::oran::test::PduConfig;
using aerial::oran::test::PrbRange;
using aerial::oran::test::SYMBOL_DURATION_30_KHZ_NS;

// UL PDU parameter structs from shared helpers
using aerial::oran::test::MixedPduRequestConfig;
using aerial::oran::test::PrachConfigParams;
using aerial::oran::test::PrachPduConfig;
using aerial::oran::test::PucchPduConfig;
using aerial::oran::test::PuschPduConfig;
using aerial::oran::test::SrsPduConfig;

// Helper functions from shared helpers
using aerial::oran::test::convert_single_pusch_pdu_to_cplane;
using aerial::oran::test::create_30khz_numerology;
using aerial::oran::test::create_basic_pusch_pdu;
using aerial::oran::test::create_prach_pdu;
using aerial::oran::test::create_pucch_pdu;
using aerial::oran::test::create_pusch_test_vector_pdu;
using aerial::oran::test::create_srs_pdu;
using aerial::oran::test::create_test_prach_config;
using aerial::oran::test::create_test_tx_windows;
using aerial::oran::test::create_ul_tti_request_mixed;
using aerial::oran::test::create_ul_tti_request_with_prach;
using aerial::oran::test::create_ul_tti_request_with_pucch;
using aerial::oran::test::create_ul_tti_request_with_pusch;
using aerial::oran::test::create_ul_tti_request_with_pusch_payload;
using aerial::oran::test::make_ul_test_config;
using aerial::oran::test::make_ulpi_ul_test_config;
using aerial::oran::test::reserve_test_chunks;
using aerial::oran::test::reserve_test_slot_data;

constexpr std::uint16_t TEST_NUM_ANTENNA_PORTS = 4;

/// ULPI-A layers of an ST5 section as they appear on the wire: layer 0 is the section's own
/// ueId and SE10's firstPortListIndex, layers 1.. are the SE10 bgt11 members. A single-layer
/// section carries no SE10.
struct WireUlpiLayers final {
    std::uint8_t num_layers{};
    std::array<std::uint16_t, aerial::oran::MAX_ULPI_LAYERS> ue_id{};
    std::array<std::uint8_t, aerial::oran::MAX_ULPI_LAYERS> port_list_index{};
};

[[nodiscard]] WireUlpiLayers
decode_ulpi_layers(const aerial::oran::OranCPlaneSectionInfo &section) {
    WireUlpiLayers out{};
    out.ue_id.at(0) = section.sect_5.ueId.get();
    if (section.ext10_wire.size == 0U) {
        out.num_layers = 1U;
        return out;
    }
    const auto *wire = section.ext10_wire.data.data();
    oran_cmsg_sect_ext_type_10 common{};
    std::memcpy(&common, wire, sizeof(common));
    oran_cmsg_sect_ext_type_10_bgt11 prefix{};
    std::memcpy(&prefix, std::next(wire, sizeof(common)), sizeof(prefix));
    out.num_layers = common.numPortc.get();
    out.port_list_index.at(0) = prefix.firstPortListIndex;
    for (std::size_t layer = 1; layer < out.num_layers; ++layer) {
        oran_cmsg_sect_ext_type_10_bgt11_member member{};
        std::memcpy(
                &member,
                std::next(
                        wire,
                        static_cast<std::ptrdiff_t>(
                                sizeof(common) + sizeof(prefix) + (layer - 1U) * sizeof(member))),
                sizeof(member));
        out.ue_id.at(layer) = member.beamIdOrUeId.get();
        out.port_list_index.at(layer) = member.portListIndex;
    }
    return out;
}

[[nodiscard]] aerial::oran::DynamicBfwCompletionRecord make_pusch_completion_record(
        const PuschPduConfig &pusch,
        const std::uint8_t *bfw_storage,
        const std::uint16_t target_pdu_index = 0) {
    aerial::oran::DynamicBfwCompletionRecord record{
            .target_pdu_index = target_pdu_index,
            .rnti = pusch.rnti,
            .rb_start = pusch.rb_start,
            .rb_size = pusch.rb_size,
            .num_prgs = 1,
            .prg_size = pusch.rb_size,
            .ue_layer_indices = {},
            .layer_base = 0,
            .num_layers = pusch.num_of_layers,
            .group_num_layers = pusch.num_of_layers,
            .host_bfws = bfw_storage,
            .num_antenna_ports = TEST_NUM_ANTENNA_PORTS,
            .bfw_iq_bitwidth = 9,
    };
    std::iota(record.ue_layer_indices.begin(), record.ue_layer_indices.end(), std::uint8_t{0});
    return record;
}

[[nodiscard]] std::error_code convert_ul_tti(
        const std::vector<std::uint8_t> &buffer,
        const aerial::oran::OranCPlaneConfig &config,
        aerial::oran::CPlaneSlotData &slot_data) {
    const auto *request = aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data());
    const auto body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    return aerial::oran::convert_ul_tti_request_to_cplane(
            *request, body_len, config, aerial::oran::PrachConfig{}, slot_data);
}

[[nodiscard]] const aerial::oran::OranCPlaneMsgInfo *
find_ulpi_msg(const aerial::oran::CPlaneSlotData &slot_data) {
    const auto it = std::ranges::find_if(slot_data.msg_infos, [](const auto &msg) {
        return msg.channel_type == ChannelType::PuschUlpi;
    });
    return it == slot_data.msg_infos.end() ? nullptr : &*it;
}

// ============================================================================
// UL-Specific Test Case Structures
// ============================================================================

/// Expected chunk output for validation
struct ExpectedChunk {
    std::uint16_t rb_start{};          //!< Expected starting resource block
    std::uint16_t rb_size{};           //!< Expected number of resource blocks
    std::uint8_t start_symbol_index{}; //!< Expected starting symbol index
    std::uint8_t num_of_symbols{};     //!< Expected number of symbols
};

/// PRB chunk test case with description and expected outputs
struct PrbChunkTestCase {
    std::string_view description;               //!< Test case description
    std::vector<PduConfig> pdu_configs;         //!< Input PDU configurations
    std::vector<ExpectedChunk> expected_chunks; //!< Expected output chunks
};

/// Antenna port configuration test case
struct AntennaPortTestCase {
    std::string_view description;      //!< Test case description
    std::uint16_t num_antenna_ports{}; //!< Number of antenna ports
    std::uint16_t dmrs_ports{};        //!< DMRS port bitmask
    std::uint8_t scid{};               //!< Scrambling ID
    std::size_t expected_msg_count{};  //!< Expected message count
};

/// PRB allocation test case
struct PrbAllocationTestCase {
    std::string_view description; //!< Test case description
    std::uint16_t rb_start{};     //!< Starting resource block
    std::uint16_t rb_size{};      //!< Number of resource blocks
};

/// Symbol allocation test case
struct SymbolAllocationTestCase {
    std::string_view description; //!< Test case description
    std::uint8_t start_symbol{};  //!< Starting symbol index
    std::uint8_t num_symbols{};   //!< Number of symbols
};

/// Section splitting test case
struct SectionSplitTestCase {
    std::string_view description;     //!< Test case description
    std::uint16_t rb_size{};          //!< Number of resource blocks
    std::uint8_t expected_sections{}; //!< Expected number of sections
};

/// Error handling test case
struct ErrorTestCase {
    std::string_view description;      //!< Test case description
    std::uint16_t rb_size{};           //!< Number of resource blocks
    std::uint8_t start_symbol_index{}; //!< Starting symbol index
    std::uint8_t num_of_symbols{};     //!< Number of symbols
    bool expect_error{};               //!< Whether an error is expected
};

/// Detailed allocation verification test case
struct DetailedAllocationTestCase {
    std::string_view description;      //!< Test case description
    std::uint16_t num_antenna_ports{}; //!< Number of antenna ports
    std::uint8_t start_symbol{};       //!< Starting symbol index
    std::uint8_t num_symbols{};        //!< Number of symbols
    std::uint16_t rb_start{};          //!< Starting resource block
    std::uint16_t rb_size{};           //!< Number of resource blocks
    std::size_t expected_msg_count{};  //!< Expected message count
};

// ============================================================================
// UL FAPI to C-Plane Conversion Tests
// ============================================================================

TEST(UlFapiToCPlane, ConvertPuschBasic) {
    const auto pdu = create_basic_pusch_pdu();
    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const auto slot_timing =
            aerial::oran::OranSlotTiming{.frame_id = 42, .subframe_id = 5, .slot_id = 3};
    const auto tx_windows = create_test_tx_windows();

    const std::error_code result = convert_single_pusch_pdu_to_cplane(
            pdu, slot_timing, 4, tx_windows, create_30khz_numerology(), slot_data);

    ASSERT_FALSE(result) << "Error: " << result.message();
    // Single message template covers all antenna ports via port_mask
    ASSERT_EQ(slot_data.msg_infos.size(), 1U);

    const auto &msg_info = slot_data.msg_infos.at(0);
    const auto &radio_hdr = msg_info.section_common_hdr.sect_1_common_hdr.radioAppHdr;
    EXPECT_EQ(radio_hdr.frameId, 42);
    EXPECT_EQ(radio_hdr.subframeId.get(), 5U);
    EXPECT_EQ(radio_hdr.slotId.get(), 3U);
    EXPECT_EQ(radio_hdr.startSymbolId.get(), 0U);
    EXPECT_EQ(radio_hdr.sectionType, ORAN_CMSG_SECTION_TYPE_1);
    EXPECT_EQ(radio_hdr.dataDirection.get(), static_cast<std::uint8_t>(DIRECTION_UPLINK));

    EXPECT_EQ(msg_info.data_direction, DIRECTION_UPLINK);
    EXPECT_EQ(msg_info.section_ext_mask, aerial::oran::SectionExtMask::None);
    EXPECT_EQ(msg_info.num_sections, 1);
    EXPECT_EQ(msg_info.port_mask, 0x000FULL); // All 4 antenna ports

    const auto sections = slot_data.get_sections(msg_info);
    const auto &section = sections[0].sect_1;
    EXPECT_EQ(section.sectionId.get(), 0U);
    EXPECT_EQ(section.startPrbc.get(), 0U);
    EXPECT_EQ(section.numPrbc.get(), 50U);
    EXPECT_EQ(section.reMask.get(), 0x0FFFU);
    EXPECT_EQ(section.numSymbol.get(), 14U);
}

TEST(UlFapiToCPlane, AntennaPortConfigurations) {
    const std::vector<AntennaPortTestCase> test_cases = {
            {"SingleAntennaPort", 1, 0x0001, 0, 1},
            {"TwoAntennaPorts", 2, 0x0003, 0, 1},
            {"FourAntennaPorts", 4, 0x000F, 0, 1},
            {"EightAntennaPorts", 8, 0x00FF, 0, 1},
            {"SixteenAntennaPorts", 16, 0x000F, 1, 1},
            {"FourPorts_Scid1", 4, 0x000F, 1, 1},
            {"FourPorts_DmrsPorts0x0055", 4, 0x0055, 0, 1},
            {"FourPorts_DmrsPorts0x0000", 4, 0x0000, 0, 1},
    };

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.description);

        auto pdu = create_basic_pusch_pdu();
        pdu.dmrs_ports = tc.dmrs_ports;
        pdu.scid = tc.scid;

        aerial::oran::CPlaneSlotData slot_data;
        reserve_test_slot_data(slot_data);
        const auto tx_windows = create_test_tx_windows();

        const std::error_code result = convert_single_pusch_pdu_to_cplane(
                pdu,
                DEFAULT_TEST_SLOT_TIMING,
                tc.num_antenna_ports,
                tx_windows,
                create_30khz_numerology(),
                slot_data);

        ASSERT_FALSE(result) << "Error: " << result.message();
        // Single message template per allocation, ports expanded at send time
        EXPECT_EQ(slot_data.msg_infos.size(), tc.expected_msg_count);

        const auto &msg_info = slot_data.msg_infos.at(0);
        EXPECT_EQ(msg_info.data_direction, DIRECTION_UPLINK);
        EXPECT_EQ(msg_info.num_sections, 1);
        // Check port_mask contains all expected ports
        const std::uint64_t expected_mask = aerial::oran::port_mask_n_bits(tc.num_antenna_ports);
        EXPECT_EQ(msg_info.port_mask, expected_mask);
    }
}

TEST(UlFapiToCPlane, PrbAllocations) {
    const std::vector<PrbAllocationTestCase> test_cases = {
            {"Start0_25PRBs", 0, 25},
            {"Start25_25PRBs", 25, 25},
            {"Start50_50PRBs", 50, 50},
            {"Start100_73PRBs", 100, 73},
            {"Start50_1PRB_Minimal", 50, 1},
    };

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.description);

        auto pdu = create_basic_pusch_pdu();
        pdu.bwp.bwp_size = 273;
        pdu.rb_start = tc.rb_start;
        pdu.rb_size = tc.rb_size;

        aerial::oran::CPlaneSlotData slot_data;
        reserve_test_slot_data(slot_data);
        const auto tx_windows = create_test_tx_windows();

        const std::error_code result = convert_single_pusch_pdu_to_cplane(
                pdu, DEFAULT_TEST_SLOT_TIMING, 4, tx_windows, create_30khz_numerology(), slot_data);

        ASSERT_FALSE(result) << "Error: " << result.message();
        ASSERT_GE(slot_data.msg_infos.size(), 1U);
        auto sections = slot_data.get_sections(slot_data.msg_infos.at(0));
        EXPECT_EQ(sections[0].sect_1.startPrbc.get(), tc.rb_start);
        EXPECT_EQ(sections[0].sect_1.numPrbc.get(), tc.rb_size);
    }
}

TEST(UlFapiToCPlane, SymbolAllocations) {
    const std::vector<SymbolAllocationTestCase> test_cases = {
            {"FullSlot_0to14", 0, 14},
            {"FirstHalf_0to7", 0, 7},
            {"SecondHalf_7to14", 7, 7},
            {"Middle_2to10", 2, 10},
            {"PartialSlot_2to12", 2, 12},
            {"SingleSymbol_7", 7, 1},
            {"LastSymbol_13", 13, 1},
    };

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.description);

        auto pdu = create_basic_pusch_pdu();
        pdu.start_symbol_index = tc.start_symbol;
        pdu.num_of_symbols = tc.num_symbols;

        aerial::oran::CPlaneSlotData slot_data;
        reserve_test_slot_data(slot_data);
        const auto tx_windows = create_test_tx_windows();

        const std::error_code result = convert_single_pusch_pdu_to_cplane(
                pdu, DEFAULT_TEST_SLOT_TIMING, 4, tx_windows, create_30khz_numerology(), slot_data);

        ASSERT_FALSE(result) << "Error: " << result.message();
        ASSERT_EQ(slot_data.msg_infos.size(), 1U);

        EXPECT_EQ(
                slot_data.msg_infos.at(0)
                        .section_common_hdr.sect_1_common_hdr.radioAppHdr.startSymbolId.get(),
                tc.start_symbol);
        auto sections = slot_data.get_sections(slot_data.msg_infos.at(0));
        EXPECT_EQ(sections[0].sect_1.numSymbol.get(), tc.num_symbols);
        EXPECT_EQ(slot_data.msg_infos.at(0).port_mask, 0x000FULL); // 4 ports
    }
}

TEST(UlFapiToCPlane, SectionSplitting) {
    const std::vector<SectionSplitTestCase> test_cases = {
            {"50PRBs_1Section", 50, 1},
            {"255PRBs_1Section_Boundary", 255, 1},
            {"256PRBs_2Sections", 256, 2},
            {"273PRBs_1Section_FullBW", 273, 1},
    };

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.description);

        auto pdu = create_basic_pusch_pdu();
        pdu.bwp.bwp_size = 510;
        pdu.rb_start = 0;
        pdu.rb_size = tc.rb_size;
        pdu.num_of_symbols = 1;

        aerial::oran::CPlaneSlotData slot_data;
        reserve_test_slot_data(slot_data);
        const auto tx_windows = create_test_tx_windows();

        const std::error_code result = convert_single_pusch_pdu_to_cplane(
                pdu, DEFAULT_TEST_SLOT_TIMING, 4, tx_windows, create_30khz_numerology(), slot_data);

        ASSERT_FALSE(result) << "Error: " << result.message();
        ASSERT_GE(slot_data.msg_infos.size(), 1U);
        EXPECT_EQ(slot_data.msg_infos.at(0).num_sections, tc.expected_sections);

        auto sections = slot_data.get_sections(slot_data.msg_infos.at(0));
        std::uint16_t total_prbs = 0;
        for (std::uint8_t i = 0; i < slot_data.msg_infos.at(0).num_sections; ++i) {
            // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
            const auto num_prbc = sections[i].sect_1.numPrbc.get();
            // NOLINTEND(cppcoreguidelines-pro-type-union-access)
            // numPrbc=0 means "all remaining PRBs" (full bandwidth)
            total_prbs = static_cast<std::uint16_t>(
                    total_prbs + ((num_prbc == 0) ? tc.rb_size : num_prbc));
        }
        EXPECT_EQ(total_prbs, tc.rb_size);
    }
}

TEST(UlFapiToCPlane, MaxPrbAllocation273) {
    // 273 PRBs = full bandwidth → numPrbc=0, single section
    auto pdu = create_basic_pusch_pdu();
    pdu.bwp.bwp_size = 273;
    pdu.rb_start = 0;
    pdu.rb_size = 273;

    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const auto tx_windows = create_test_tx_windows();

    const std::error_code result = convert_single_pusch_pdu_to_cplane(
            pdu, DEFAULT_TEST_SLOT_TIMING, 4, tx_windows, create_30khz_numerology(), slot_data);

    ASSERT_FALSE(result) << "Error: " << result.message();
    ASSERT_EQ(slot_data.msg_infos.size(), 1U);
    EXPECT_EQ(slot_data.msg_infos.at(0).num_sections, 1);
    EXPECT_EQ(slot_data.msg_infos.at(0).port_mask, 0x000FULL); // 4 ports

    // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
    auto sections = slot_data.get_sections(slot_data.msg_infos.at(0));
    EXPECT_EQ(sections[0].sect_1.sectionId.get(), 0U);
    EXPECT_EQ(sections[0].sect_1.startPrbc.get(), 0U);
    EXPECT_EQ(sections[0].sect_1.numPrbc.get(), 0U) << "Full BW uses numPrbc=0";
    // NOLINTEND(cppcoreguidelines-pro-type-union-access)
}

TEST(UlFapiToCPlane, PuschTestVectorMatch) {
    const auto pdu = create_pusch_test_vector_pdu();
    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const auto slot_timing =
            aerial::oran::OranSlotTiming{.frame_id = 200, .subframe_id = 2, .slot_id = 3};
    const auto tx_windows = create_test_tx_windows();

    const std::error_code result = convert_single_pusch_pdu_to_cplane(
            pdu, slot_timing, 4, tx_windows, create_30khz_numerology(), slot_data);

    ASSERT_FALSE(result) << "Error: " << result.message();
    ASSERT_EQ(slot_data.msg_infos.size(), 1U);

    const auto &msg_info = slot_data.msg_infos.at(0);
    EXPECT_EQ(msg_info.port_mask, 0x000FULL); // 4 ports
    const auto &radio_hdr = msg_info.section_common_hdr.sect_1_common_hdr.radioAppHdr;
    EXPECT_EQ(radio_hdr.frameId, 200);
    EXPECT_EQ(radio_hdr.subframeId.get(), 2U);
    EXPECT_EQ(radio_hdr.slotId.get(), 3U);
    EXPECT_EQ(radio_hdr.startSymbolId.get(), 0U);

    auto sections = slot_data.get_sections(msg_info);
    const auto &section = sections[0].sect_1;
    EXPECT_EQ(section.startPrbc.get(), 0U);
    EXPECT_EQ(section.numPrbc.get(), 50U);
    EXPECT_EQ(section.numSymbol.get(), 14U);
    EXPECT_EQ(radio_hdr.sectionType, ORAN_CMSG_SECTION_TYPE_1);
    EXPECT_EQ(msg_info.data_direction, DIRECTION_UPLINK);
}

TEST(UlFapiToCPlane, EdgeCaseValidation) {
    const std::vector<ErrorTestCase> test_cases = {
            {"ZeroPRBs_Error", 0, 0, 14, true},
            {"ZeroSymbols_Error", 50, 0, 0, true},
            {"SymbolOverflow_Error", 50, 10, 5, true},
            {"ValidMinimal_Success", 1, 0, 1, false},
    };

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.description);

        auto pdu = create_basic_pusch_pdu();
        pdu.rb_size = tc.rb_size;
        pdu.start_symbol_index = tc.start_symbol_index;
        pdu.num_of_symbols = tc.num_of_symbols;

        aerial::oran::CPlaneSlotData slot_data;
        reserve_test_slot_data(slot_data);
        const auto tx_windows = create_test_tx_windows();

        const std::error_code result = convert_single_pusch_pdu_to_cplane(
                pdu, DEFAULT_TEST_SLOT_TIMING, 4, tx_windows, create_30khz_numerology(), slot_data);

        if (tc.expect_error) {
            EXPECT_TRUE(result);
            EXPECT_EQ(slot_data.msg_infos.size(), 0U);
        } else {
            ASSERT_FALSE(result) << "Error: " << result.message();
            EXPECT_GE(slot_data.msg_infos.size(), 1U);
        }
    }
}

TEST(UlFapiToCPlane, DetailedAllocationVerification) {
    const std::vector<DetailedAllocationTestCase> test_cases = {
            {"MinimalAllocation_1PRB_1Symbol_1Port", 1, 0, 1, 0, 1, 1},
            {"FullSlot_14Symbols_1Port", 1, 0, 14, 0, 50, 1},
            {"LastSymbol_1Port", 1, 13, 1, 0, 50, 1},
            {"TwoPorts_DefaultPRB", 2, 0, 14, 0, 50, 1},
    };

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.description);

        auto pdu = create_basic_pusch_pdu();
        pdu.start_symbol_index = tc.start_symbol;
        pdu.num_of_symbols = tc.num_symbols;
        pdu.rb_start = tc.rb_start;
        pdu.rb_size = tc.rb_size;

        aerial::oran::CPlaneSlotData slot_data;
        reserve_test_slot_data(slot_data);
        const auto tx_windows = create_test_tx_windows();

        const std::error_code result = convert_single_pusch_pdu_to_cplane(
                pdu,
                DEFAULT_TEST_SLOT_TIMING,
                tc.num_antenna_ports,
                tx_windows,
                create_30khz_numerology(),
                slot_data);

        ASSERT_FALSE(result) << "Error: " << result.message();
        // Single message template per allocation, ports expanded at send time
        ASSERT_EQ(slot_data.msg_infos.size(), tc.expected_msg_count);

        const auto &msg = slot_data.msg_infos.at(0);
        const auto &radio_hdr = msg.section_common_hdr.sect_1_common_hdr.radioAppHdr;
        auto sections = slot_data.get_sections(msg);

        EXPECT_EQ(msg.data_direction, DIRECTION_UPLINK);
        EXPECT_EQ(msg.num_sections, 1);
        EXPECT_EQ(radio_hdr.startSymbolId.get(), tc.start_symbol);
        EXPECT_EQ(sections[0].sect_1.startPrbc.get(), tc.rb_start);
        EXPECT_EQ(sections[0].sect_1.numPrbc.get(), tc.rb_size);
        EXPECT_EQ(sections[0].sect_1.numSymbol.get(), tc.num_symbols);
        // Check port_mask contains all expected ports
        const std::uint64_t expected_mask = aerial::oran::port_mask_n_bits(tc.num_antenna_ports);
        EXPECT_EQ(msg.port_mask, expected_mask);
    }
}

// ============================================================================
// UL_TTI.request Conversion Tests
// ============================================================================

TEST(UlFapiToCPlane, ConvertUlTtiRequestBasic) {
    const auto request_buffer = create_ul_tti_request_with_pusch();
    const gsl_lite::not_null<const scf_fapi_ul_tti_req_t *> request{
            aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(request_buffer.data())};

    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const std::size_t body_len = request_buffer.size() - sizeof(scf_fapi_body_header_t);
    const auto config = make_ul_test_config(TEST_NUM_ANTENNA_PORTS);
    const std::error_code ec = aerial::oran::convert_ul_tti_request_to_cplane(
            *request, body_len, config, aerial::oran::PrachConfig{}, slot_data);

    ASSERT_FALSE(ec) << "Error: " << ec.message();
    EXPECT_EQ(slot_data.msg_infos.size(), 1U);

    const auto &msg_info = slot_data.msg_infos.at(0);
    EXPECT_EQ(msg_info.data_direction, DIRECTION_UPLINK);
    EXPECT_EQ(msg_info.port_mask, 0x000FULL); // 4 ports
    EXPECT_EQ(msg_info.section_common_hdr.sect_1_common_hdr.radioAppHdr.frameId, 200);
}

TEST(UlFapiToCPlane, ConvertUlTtiRequestTimingExtraction) {
    const auto request_buffer = create_ul_tti_request_with_pusch();
    const gsl_lite::not_null<const scf_fapi_ul_tti_req_t *> request{
            aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(request_buffer.data())};

    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const std::size_t body_len = request_buffer.size() - sizeof(scf_fapi_body_header_t);
    const auto config = make_ul_test_config(TEST_NUM_ANTENNA_PORTS);
    const std::error_code ec = aerial::oran::convert_ul_tti_request_to_cplane(
            *request, body_len, config, aerial::oran::PrachConfig{}, slot_data);

    ASSERT_FALSE(ec) << "Error: " << ec.message();
    ASSERT_EQ(slot_data.msg_infos.size(), 1U);

    const auto &radio_hdr =
            slot_data.msg_infos.at(0).section_common_hdr.sect_1_common_hdr.radioAppHdr;
    EXPECT_EQ(radio_hdr.frameId, 200);
    EXPECT_EQ(radio_hdr.subframeId.get(), 11U);
    EXPECT_EQ(radio_hdr.slotId.get(), 1U);
}

TEST(UlFapiToCPlane, PuschAppendsToSlotData) {
    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const auto tx_windows = create_test_tx_windows();

    const auto pdu1 = create_basic_pusch_pdu();
    const std::error_code result1 = convert_single_pusch_pdu_to_cplane(
            pdu1, DEFAULT_TEST_SLOT_TIMING, 4, tx_windows, create_30khz_numerology(), slot_data);
    ASSERT_FALSE(result1) << "Error: " << result1.message();
    EXPECT_EQ(slot_data.msg_infos.size(), 1U);

    const auto pdu2 = create_basic_pusch_pdu();
    const std::error_code result2 = convert_single_pusch_pdu_to_cplane(
            pdu2, DEFAULT_TEST_SLOT_TIMING, 4, tx_windows, create_30khz_numerology(), slot_data);
    ASSERT_FALSE(result2) << "Error: " << result2.message();
    EXPECT_EQ(slot_data.msg_infos.size(), 2U); // 2 templates, one per PDU
}

TEST(UlFapiToCPlane, UlTtiRequestClearsSlotData) {
    const auto request_buffer = create_ul_tti_request_with_pusch();
    const gsl_lite::not_null<const scf_fapi_ul_tti_req_t *> request{
            aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(request_buffer.data())};
    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    slot_data.msg_infos.resize(100);

    const std::size_t body_len = request_buffer.size() - sizeof(scf_fapi_body_header_t);
    const auto config = make_ul_test_config(TEST_NUM_ANTENNA_PORTS);
    const std::error_code ec = aerial::oran::convert_ul_tti_request_to_cplane(
            *request, body_len, config, aerial::oran::PrachConfig{}, slot_data);

    ASSERT_FALSE(ec) << "Error: " << ec.message();
    EXPECT_EQ(slot_data.msg_infos.size(), 1U);
}

// ============================================================================
// Comprehensive Field Validation Tests
// ============================================================================

TEST(UlFapiToCPlane, AllFieldsValidation) {
    auto pdu = create_basic_pusch_pdu();
    pdu.rb_start = 10;
    pdu.rb_size = 20;
    pdu.start_symbol_index = 2;
    pdu.num_of_symbols = 10;
    pdu.dmrs_ports = 0x0003;
    pdu.scid = 0;

    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const auto slot_timing =
            aerial::oran::OranSlotTiming{.frame_id = 42, .subframe_id = 5, .slot_id = 3};
    const auto tx_windows = create_test_tx_windows();

    const std::error_code result = convert_single_pusch_pdu_to_cplane(
            pdu, slot_timing, 8, tx_windows, create_30khz_numerology(), slot_data);

    ASSERT_FALSE(result) << "Error: " << result.message();
    // Single message template covers all 8 antenna ports via port_mask
    ASSERT_EQ(slot_data.msg_infos.size(), 1U);

    const auto &msg_info = slot_data.msg_infos.at(0);
    const auto &radio_hdr = msg_info.section_common_hdr.sect_1_common_hdr.radioAppHdr;
    EXPECT_EQ(radio_hdr.payloadVersion.get(), ORAN_DEF_PAYLOAD_VERSION);
    EXPECT_EQ(radio_hdr.filterIndex.get(), ORAN_DEF_FILTER_INDEX);
    EXPECT_EQ(radio_hdr.frameId, 42);
    EXPECT_EQ(radio_hdr.subframeId.get(), 5U);
    EXPECT_EQ(radio_hdr.slotId.get(), 3U);
    EXPECT_EQ(radio_hdr.startSymbolId.get(), 2U);
    EXPECT_EQ(radio_hdr.sectionType, ORAN_CMSG_SECTION_TYPE_1);
    EXPECT_EQ(radio_hdr.dataDirection.get(), static_cast<std::uint8_t>(DIRECTION_UPLINK));
    EXPECT_EQ(radio_hdr.numberOfSections, 1);

    EXPECT_EQ(msg_info.data_direction, DIRECTION_UPLINK);
    EXPECT_EQ(msg_info.section_ext_mask, aerial::oran::SectionExtMask::None);
    EXPECT_EQ(msg_info.num_sections, 1);
    EXPECT_EQ(msg_info.port_mask, 0x00FFULL); // All 8 antenna ports

    auto sections = slot_data.get_sections(msg_info);
    const auto &section = sections[0].sect_1;
    EXPECT_EQ(section.sectionId.get(), 0U);
    EXPECT_EQ(section.rb.get(), 0U);
    EXPECT_EQ(section.symInc.get(), 0U);
    EXPECT_EQ(section.startPrbc.get(), 10U);
    EXPECT_EQ(section.numPrbc.get(), 20U);
    EXPECT_EQ(section.reMask.get(), 0x0FFFU);
    EXPECT_EQ(section.numSymbol.get(), 10U);
    EXPECT_EQ(section.ef.get(), 0U);
    EXPECT_EQ(section.beamId.get(), 0U);
}

TEST(UlFapiToCPlane, AntennaPortMaskProgression) {
    auto pdu = create_basic_pusch_pdu();
    pdu.dmrs_ports = 0x000F;
    pdu.scid = 0;
    pdu.num_of_symbols = 2;

    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const auto tx_windows = create_test_tx_windows();

    const std::error_code result = convert_single_pusch_pdu_to_cplane(
            pdu, DEFAULT_TEST_SLOT_TIMING, 16, tx_windows, create_30khz_numerology(), slot_data);

    ASSERT_FALSE(result) << "Error: " << result.message();
    // Single message template covers all 16 antenna ports via port_mask
    ASSERT_EQ(slot_data.msg_infos.size(), 1U);

    const auto &msg = slot_data.msg_infos.at(0);
    const auto &radio_hdr = msg.section_common_hdr.sect_1_common_hdr.radioAppHdr;

    // All 16 antenna ports in port_mask
    EXPECT_EQ(msg.port_mask, 0xFFFFULL);
    EXPECT_EQ(radio_hdr.startSymbolId.get(), 0U);

    const std::uint64_t base_time = 1000000000ULL;
    EXPECT_EQ(msg.tx_window_start, base_time);
    EXPECT_EQ(msg.tx_window_bfw_start, 0U);
}

TEST(UlFapiToCPlane, BfwWindowIsSlotRelative) {
    auto pdu = create_basic_pusch_pdu();
    pdu.num_of_symbols = 3;
    pdu.dmrs_ports = 0x0001;
    pdu.scid = 0;

    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);

    aerial::oran::OranTxWindows tx_windows{};
    tx_windows.tx_window_start = 1000000000ULL;
    tx_windows.tx_window_bfw_start = 5000ULL;
    tx_windows.tx_window_end = 1000000000ULL + SYMBOL_DURATION_30_KHZ_NS;

    const std::error_code result = convert_single_pusch_pdu_to_cplane(
            pdu, DEFAULT_TEST_SLOT_TIMING, 1, tx_windows, create_30khz_numerology(), slot_data);

    ASSERT_FALSE(result) << "Error: " << result.message();
    ASSERT_EQ(slot_data.msg_infos.size(), 1U);

    EXPECT_EQ(slot_data.msg_infos.at(0).tx_window_bfw_start, 5000ULL);
    EXPECT_EQ(slot_data.msg_infos.at(0).tx_window_start, 1000000000ULL);
}

TEST(UlFapiToCPlane, SectionsHaveNoExtensions) {
    auto pdu = create_basic_pusch_pdu();
    pdu.dmrs_ports = 0x0003;
    pdu.scid = 0;
    pdu.num_of_symbols = 3;

    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const auto tx_windows = create_test_tx_windows();

    const std::error_code result = convert_single_pusch_pdu_to_cplane(
            pdu, DEFAULT_TEST_SLOT_TIMING, 16, tx_windows, create_30khz_numerology(), slot_data);

    ASSERT_FALSE(result) << "Error: " << result.message();
    ASSERT_EQ(slot_data.msg_infos.size(), 1U);

    const auto &msg = slot_data.msg_infos.at(0);
    EXPECT_EQ(msg.section_ext_mask, aerial::oran::SectionExtMask::None);
    EXPECT_EQ(msg.port_mask, 0xFFFFULL); // All 16 ports
    ASSERT_GT(msg.num_sections, 0U);

    auto sections = slot_data.get_sections(msg);
    for (std::uint8_t sect_idx = 0; sect_idx < msg.num_sections; ++sect_idx) {
        const auto &section = sections[sect_idx].sect_1;
        EXPECT_EQ(section.ef.get(), 0U);
    }
}

TEST(UlFapiToCPlane, BoundaryFrameNumbers) {
    const std::array<std::uint16_t, 3> frame_ids = {0, 512, 1023};

    for (const auto frame_id : frame_ids) {
        SCOPED_TRACE("FrameId: " + std::to_string(frame_id));

        auto pdu = create_basic_pusch_pdu();
        aerial::oran::CPlaneSlotData slot_data;
        reserve_test_slot_data(slot_data);

        const auto slot_timing = aerial::oran::OranSlotTiming{
                .frame_id = static_cast<std::uint8_t>(frame_id & 0xFFU),
                .subframe_id = 5,
                .slot_id = 3};
        const auto tx_windows = create_test_tx_windows();

        const std::error_code result = convert_single_pusch_pdu_to_cplane(
                pdu, slot_timing, 4, tx_windows, create_30khz_numerology(), slot_data);

        ASSERT_FALSE(result) << "Error: " << result.message();
        ASSERT_GE(slot_data.msg_infos.size(), 1U);

        const auto &radio_hdr =
                slot_data.msg_infos.at(0).section_common_hdr.sect_1_common_hdr.radioAppHdr;
        EXPECT_EQ(radio_hdr.frameId, static_cast<std::uint8_t>(frame_id & 0xFFU));
    }
}

// ============================================================================
// Section ID Tests
// ============================================================================

TEST(ConvertPrbChunksToCPlane, SectionIdDefaultStateProducesCorrectRanges) {
    // Default-constructed SectionIdState must assign SRS and PRACH section IDs
    // starting from their default ranges, not from 0.
    aerial::oran::SectionIdState section_ids{};

    std::vector<aerial::oran::PrbChunk> chunks{};
    reserve_test_chunks(chunks);

    aerial::oran::PrbChunk pusch_chunk{};
    pusch_chunk.rb_start = 0;
    pusch_chunk.rb_size = 50;
    pusch_chunk.start_symbol_index = 0;
    pusch_chunk.num_of_symbols = 14;
    pusch_chunk.channel_type = aerial::oran::ChannelType::Pusch;
    chunks.push_back(pusch_chunk);

    aerial::oran::PrbChunk srs_chunk{};
    srs_chunk.rb_start = 100;
    srs_chunk.rb_size = 4;
    srs_chunk.start_symbol_index = 13;
    srs_chunk.num_of_symbols = 1;
    srs_chunk.channel_type = aerial::oran::ChannelType::Srs;
    chunks.push_back(srs_chunk);

    // Two PRACH occasions with same symbol/filter → grouped into one message
    for (int i = 0; i < 2; ++i) {
        aerial::oran::PrbChunk prach_chunk{};
        prach_chunk.rb_start = static_cast<std::uint16_t>(i * 12);
        prach_chunk.rb_size = 12;
        prach_chunk.start_symbol_index = 0;
        prach_chunk.num_of_symbols = 6;
        prach_chunk.channel_type = aerial::oran::ChannelType::Prach;
        prach_chunk.prach_freq_offset = 100 + i * 12;
        prach_chunk.prach_filter_index = 1;
        chunks.push_back(prach_chunk);
    }

    const auto config = make_ul_test_config(TEST_NUM_ANTENNA_PORTS);

    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    auto prach_config = create_test_prach_config(1);
    const auto ec = aerial::oran::convert_prb_chunks_to_cplane(
            chunks, DEFAULT_TEST_SLOT_TIMING, config, prach_config, section_ids, slot_data);

    ASSERT_FALSE(ec) << "Error: " << ec.message();

    EXPECT_EQ(section_ids.section_id, 1);
    EXPECT_EQ(section_ids.section_id_srs, aerial::oran::DEFAULT_SECTION_ID_START_SRS + 1);
    EXPECT_EQ(section_ids.section_id_prach, aerial::oran::DEFAULT_SECTION_ID_START_PRACH + 2);

    // Verify every message's radio header numberOfSections matches num_sections.
    // Both Section Type 1 (sect_1_common_hdr) and Section Type 3 (sect_3_common_hdr)
    // share the same oran_cmsg_radio_app_hdr layout — use sect_1 accessor for both
    // since they're in a union at the same offset.
    // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
    bool found_prach = false;
    for (const auto &msg : slot_data.msg_infos) {
        const auto &radio_hdr = msg.section_common_hdr.sect_1_common_hdr.radioAppHdr;
        EXPECT_EQ(radio_hdr.numberOfSections, msg.num_sections)
                << "Radio header numberOfSections must match num_sections for "
                << wise_enum::to_string(msg.channel_type);

        if (msg.channel_type == aerial::oran::ChannelType::Prach) {
            found_prach = true;
            EXPECT_EQ(msg.num_sections, 2) << "Grouped PRACH should have 2 sections";

            // Full radio application header verification
            EXPECT_EQ(radio_hdr.dataDirection.get(), DIRECTION_UPLINK);
            EXPECT_EQ(radio_hdr.payloadVersion.get(), ORAN_DEF_PAYLOAD_VERSION);
            EXPECT_EQ(radio_hdr.filterIndex.get(), 1U);
            EXPECT_EQ(radio_hdr.frameId, DEFAULT_TEST_SLOT_TIMING.frame_id);
            EXPECT_EQ(radio_hdr.subframeId.get(), DEFAULT_TEST_SLOT_TIMING.subframe_id);
            EXPECT_EQ(radio_hdr.slotId.get(), DEFAULT_TEST_SLOT_TIMING.slot_id);
            EXPECT_EQ(radio_hdr.startSymbolId.get(), 0U);
            EXPECT_EQ(radio_hdr.sectionType, ORAN_CMSG_SECTION_TYPE_3);

            // Section Type 3 specific fields — read via memcpy to avoid UBSan
            // misaligned-access on packed struct uint16_t members
            const auto &sect3 = msg.section_common_hdr.sect_3_common_hdr;
            std::uint16_t actual_time_offset{};
            std::uint16_t actual_cp_length{};
            std::memcpy(&actual_time_offset, &sect3.timeOffset, sizeof(actual_time_offset));
            std::memcpy(&actual_cp_length, &sect3.cpLength, sizeof(actual_cp_length));
            EXPECT_EQ(actual_time_offset, prach_config.sect3_time_offset);
            EXPECT_EQ(sect3.frameStructure, prach_config.sect3_frame_structure);
            EXPECT_EQ(actual_cp_length, prach_config.sect3_cp_length);
            EXPECT_EQ(sect3.udCompHdr, 0U);
        }
    }
    // NOLINTEND(cppcoreguidelines-pro-type-union-access)
    EXPECT_TRUE(found_prach) << "Expected a PRACH message";
}

TEST(ConvertPrbChunksToCPlane, SectionIdContinuity) {
    // Verify section IDs increment correctly across multiple calls
    aerial::oran::SectionIdState section_ids{
            .section_id = 0,
            .section_id_srs = aerial::oran::DEFAULT_SECTION_ID_START_SRS,
            .section_id_prach = aerial::oran::DEFAULT_SECTION_ID_START_PRACH,
    };

    // First call - PUSCH chunk
    std::vector<aerial::oran::PrbChunk> chunks1{};
    reserve_test_chunks(chunks1);
    aerial::oran::PrbChunk chunk1{};
    chunk1.rb_start = 0;
    chunk1.rb_size = 50;
    chunk1.start_symbol_index = 0;
    chunk1.num_of_symbols = 14;
    chunk1.channel_type = aerial::oran::ChannelType::Pusch;
    chunks1.push_back(chunk1);

    const auto config = make_ul_test_config(TEST_NUM_ANTENNA_PORTS);

    aerial::oran::CPlaneSlotData slot_data1;
    reserve_test_slot_data(slot_data1);
    auto ec = aerial::oran::convert_prb_chunks_to_cplane(
            chunks1,
            DEFAULT_TEST_SLOT_TIMING,
            config,
            aerial::oran::PrachConfig{},
            section_ids,
            slot_data1);
    ASSERT_FALSE(ec) << "Error: " << ec.message();
    EXPECT_EQ(section_ids.section_id, 1); // Incremented by 1

    // Second call - another PUSCH chunk (same slot, different symbol group)
    std::vector<aerial::oran::PrbChunk> chunks2{};
    reserve_test_chunks(chunks2);
    aerial::oran::PrbChunk chunk2{};
    chunk2.rb_start = 100;
    chunk2.rb_size = 50;
    chunk2.start_symbol_index = 7;
    chunk2.num_of_symbols = 7;
    chunk2.channel_type = aerial::oran::ChannelType::Pusch;
    chunks2.push_back(chunk2);

    aerial::oran::CPlaneSlotData slot_data2;
    reserve_test_slot_data(slot_data2);
    ec = aerial::oran::convert_prb_chunks_to_cplane(
            chunks2,
            DEFAULT_TEST_SLOT_TIMING,
            config,
            aerial::oran::PrachConfig{},
            section_ids,
            slot_data2);
    ASSERT_FALSE(ec) << "Error: " << ec.message();
    EXPECT_EQ(section_ids.section_id, 2); // Continued from 1
}

TEST(ConvertPrbChunksToCPlane, SectionIdSeparateRanges) {
    // Verify PUSCH/PUCCH, SRS, and PRACH use separate counters
    aerial::oran::SectionIdState section_ids{
            .section_id = 0,
            .section_id_srs = aerial::oran::DEFAULT_SECTION_ID_START_SRS,
            .section_id_prach = aerial::oran::DEFAULT_SECTION_ID_START_PRACH,
    };

    // Create chunks for all channel types
    std::vector<aerial::oran::PrbChunk> chunks{};
    reserve_test_chunks(chunks);

    // PUSCH chunk
    aerial::oran::PrbChunk pusch_chunk{};
    pusch_chunk.rb_start = 0;
    pusch_chunk.rb_size = 50;
    pusch_chunk.start_symbol_index = 0;
    pusch_chunk.num_of_symbols = 14;
    pusch_chunk.channel_type = aerial::oran::ChannelType::Pusch;
    chunks.push_back(pusch_chunk);

    // PUCCH chunk
    aerial::oran::PrbChunk pucch_chunk{};
    pucch_chunk.rb_start = 60;
    pucch_chunk.rb_size = 1;
    pucch_chunk.start_symbol_index = 0;
    pucch_chunk.num_of_symbols = 14;
    pucch_chunk.channel_type = aerial::oran::ChannelType::Pucch;
    chunks.push_back(pucch_chunk);

    // SRS chunk
    aerial::oran::PrbChunk srs_chunk{};
    srs_chunk.rb_start = 100;
    srs_chunk.rb_size = 4;
    srs_chunk.start_symbol_index = 13;
    srs_chunk.num_of_symbols = 1;
    srs_chunk.channel_type = aerial::oran::ChannelType::Srs;
    chunks.push_back(srs_chunk);

    // PRACH chunk
    aerial::oran::PrbChunk prach_chunk{};
    prach_chunk.rb_start = 0;
    prach_chunk.rb_size = 12;
    prach_chunk.start_symbol_index = 0;
    prach_chunk.num_of_symbols = 6;
    prach_chunk.channel_type = aerial::oran::ChannelType::Prach;
    prach_chunk.prach_freq_offset = 100;
    prach_chunk.prach_filter_index = 1;
    chunks.push_back(prach_chunk);

    const auto config = make_ul_test_config(TEST_NUM_ANTENNA_PORTS);

    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    auto prach_config = create_test_prach_config(1);
    const auto ec = aerial::oran::convert_prb_chunks_to_cplane(
            chunks, DEFAULT_TEST_SLOT_TIMING, config, prach_config, section_ids, slot_data);

    ASSERT_FALSE(ec) << "Error: " << ec.message();

    // Verify separate counters were used
    EXPECT_EQ(section_ids.section_id, 2);          // PUSCH + PUCCH
    EXPECT_EQ(section_ids.section_id_srs, 1025);   // SRS (1024 + 1)
    EXPECT_EQ(section_ids.section_id_prach, 2049); // PRACH (2048 + 1)
}

TEST(ConvertPrbChunksToCPlane, SectionIdOverlapError) {
    // Configure tight ranges that will overlap
    aerial::oran::SectionIdState section_ids{
            .section_id = 0,
            .section_id_srs = 10, // Very low - will overlap with PUSCH/PUCCH
            .section_id_prach = 20,
            .section_id_start_srs = 10,
            .section_id_start_prach = 20,
    };

    // Create enough PUSCH chunks to overflow into SRS range
    std::vector<aerial::oran::PrbChunk> chunks{};
    reserve_test_chunks(chunks);
    for (int i = 0; i < 15; ++i) {
        aerial::oran::PrbChunk chunk{};
        chunk.rb_start = static_cast<std::uint16_t>(i * 10);
        chunk.rb_size = 10;
        chunk.start_symbol_index = 0;
        chunk.num_of_symbols = 14;
        chunk.channel_type = aerial::oran::ChannelType::Pusch;
        chunks.push_back(chunk);
    }

    const auto config = make_ul_test_config(1);

    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const auto ec = aerial::oran::convert_prb_chunks_to_cplane(
            chunks,
            DEFAULT_TEST_SLOT_TIMING,
            config,
            aerial::oran::PrachConfig{},
            section_ids,
            slot_data);

    EXPECT_EQ(ec, aerial::oran::OranErrc::SectionIdOverlap);
}

// ============================================================================
// End-to-End Integration Test
// ============================================================================

TEST(UlCplaneIntegration, EndToEndConversion) {
    // Build UL_TTI.request with all PDU types
    MixedPduRequestConfig req_cfg{};

    // Add PUSCH PDUs
    auto pusch1 = create_basic_pusch_pdu();
    pusch1.rb_start = 0;
    pusch1.rb_size = 50;
    pusch1.start_symbol_index = 0;
    pusch1.num_of_symbols = 14;
    req_cfg.pusch_pdus.push_back(pusch1);

    auto pusch2 = create_basic_pusch_pdu();
    pusch2.rb_start = 100;
    pusch2.rb_size = 50;
    pusch2.start_symbol_index = 0;
    pusch2.num_of_symbols = 14;
    req_cfg.pusch_pdus.push_back(pusch2);

    // Add PUCCH PDU
    const PucchPduConfig pucch_cfg{
            .bwp_start = 0,
            .prb_start = 200,
            .prb_size = 1,
            .start_symbol = 0,
            .num_symbols = 14,
            .freq_hop_flag = 0,
            .second_hop_prb = 0,
    };
    req_cfg.pucch_pdus.push_back(create_pucch_pdu(pucch_cfg));

    // Add SRS PDU
    const SrsPduConfig srs_cfg{
            .bwp_start = 0,
            .config_index = 0,
            .bandwidth_index = 0,
            .frequency_position = 0,
            .frequency_shift = 0,
            .time_start_position = 13,
            .num_symbols_idx = 0, // FAPI index: 0 → 1 symbol
            .frequency_hopping = 0,
    };
    req_cfg.srs_pdus.push_back(create_srs_pdu(srs_cfg));

    // Add PRACH PDU
    const PrachPduConfig prach_cfg{
            .prach_format = 4,
            .num_ra = 0,
            .prach_start_symbol = 0,
            .num_prach_ocas = 1,
    };
    req_cfg.prach_pdus.push_back(create_prach_pdu(prach_cfg));

    const auto buffer = create_ul_tti_request_mixed(req_cfg);
    const gsl_lite::not_null<const scf_fapi_ul_tti_req_t *> request{
            aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data())};
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);

    // Create PRACH config with custom sect3_* values to verify they flow through
    constexpr std::uint16_t TEST_TIME_OFFSET = 1024;
    constexpr std::uint32_t TEST_FFT_SIZE = 2048;
    constexpr std::uint16_t TEST_CP_LENGTH = 144;
    constexpr std::uint8_t TEST_MU = 1;
    const PrachConfigParams prach_params{
            .mu = TEST_MU,
            .time_offset = TEST_TIME_OFFSET,
            .fft_size = TEST_FFT_SIZE,
            .cp_length = TEST_CP_LENGTH,
    };
    const auto prach_config = create_test_prach_config(prach_params);

    // Extract PRB chunks
    std::vector<aerial::oran::PrbChunk> chunks{};
    reserve_test_chunks(chunks);
    auto ec = aerial::oran::find_contiguous_prb_chunks_ul(
            *request, body_len, aerial::oran::OranCPlaneConfig{}, prach_config, chunks);
    ASSERT_FALSE(ec) << "find_contiguous_prb_chunks_ul error: " << ec.message();

    // Verify chunks were extracted (PUSCH may merge, others separate)
    ASSERT_GE(chunks.size(), 4U); // At least 4 channel types

    // Convert to C-plane
    const auto config = make_ul_test_config(TEST_NUM_ANTENNA_PORTS);

    aerial::oran::SectionIdState section_ids{
            .section_id = 0,
            .section_id_srs = aerial::oran::DEFAULT_SECTION_ID_START_SRS,
            .section_id_prach = aerial::oran::DEFAULT_SECTION_ID_START_PRACH,
    };

    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    ec = aerial::oran::convert_prb_chunks_to_cplane(
            chunks, DEFAULT_TEST_SLOT_TIMING, config, prach_config, section_ids, slot_data);
    ASSERT_FALSE(ec) << "convert_prb_chunks_to_cplane error: " << ec.message();

    // Verify output structure
    EXPECT_FALSE(slot_data.msg_infos.empty());
    EXPECT_FALSE(slot_data.sections.empty());

    // Verify we have messages for multiple channel types
    bool has_section_type_1 = false;
    bool has_section_type_3 = false;
    bool has_pusch_or_pucch = false;
    bool has_srs = false;
    bool has_prach = false;

    for (const auto &msg_info : slot_data.msg_infos) {
        const auto section_type =
                msg_info.section_common_hdr.sect_1_common_hdr.radioAppHdr.sectionType;
        if (section_type == ORAN_CMSG_SECTION_TYPE_1) {
            has_section_type_1 = true;
        }
        if (section_type == ORAN_CMSG_SECTION_TYPE_3) {
            has_section_type_3 = true;
            // Section Type 3 must carry PRACH channel_type
            EXPECT_EQ(msg_info.channel_type, aerial::oran::ChannelType::Prach);

            // Verify Section Type 3 fields match prach_config (copy to aligned locals
            // to avoid UBSan misaligned reference from union member)
            const auto &sect3_hdr = msg_info.section_common_hdr.sect_3_common_hdr;
            std::uint16_t time_offset{};
            std::memcpy(&time_offset, &sect3_hdr.timeOffset, sizeof(time_offset));
            EXPECT_EQ(time_offset, TEST_TIME_OFFSET);
            std::uint8_t frame_structure_byte{};
            std::memcpy(
                    &frame_structure_byte,
                    &sect3_hdr.frameStructure,
                    sizeof(sect3_hdr.frameStructure));
            EXPECT_EQ(
                    frame_structure_byte,
                    aerial::oran::compute_frame_structure(TEST_FFT_SIZE, TEST_MU));
            std::uint16_t cp_length{};
            std::memcpy(&cp_length, &sect3_hdr.cpLength, sizeof(cp_length));
            EXPECT_EQ(cp_length, TEST_CP_LENGTH);
        }
        EXPECT_EQ(msg_info.data_direction, DIRECTION_UPLINK);

        // Track channel_type coverage
        if (msg_info.channel_type == aerial::oran::ChannelType::Pusch ||
            msg_info.channel_type == aerial::oran::ChannelType::Pucch) {
            has_pusch_or_pucch = true;
        } else if (msg_info.channel_type == aerial::oran::ChannelType::Srs) {
            has_srs = true;
        } else if (msg_info.channel_type == aerial::oran::ChannelType::Prach) {
            has_prach = true;
        }
    }

    // Should have both Section Type 1 (PUSCH/PUCCH/SRS) and Section Type 3 (PRACH)
    EXPECT_TRUE(has_section_type_1) << "Missing Section Type 1 messages";
    EXPECT_TRUE(has_section_type_3) << "Missing Section Type 3 messages (PRACH)";

    // Verify channel_type propagation from PrbChunk to OranCPlaneMsgInfo
    EXPECT_TRUE(has_pusch_or_pucch) << "Missing PUSCH/PUCCH channel_type in msg_infos";
    EXPECT_TRUE(has_srs) << "Missing SRS channel_type in msg_infos";
    EXPECT_TRUE(has_prach) << "Missing PRACH channel_type in msg_infos";

    // Verify section IDs were used
    EXPECT_GT(section_ids.section_id, 0U); // PUSCH/PUCCH used section IDs
    EXPECT_GT(section_ids.section_id_srs, aerial::oran::DEFAULT_SECTION_ID_START_SRS);
    EXPECT_GT(section_ids.section_id_prach, aerial::oran::DEFAULT_SECTION_ID_START_PRACH);
}

TEST(ConvertPrbChunksToCPlane, PrachGrouping) {
    struct PrachParams {
        std::uint16_t rb_start{};
        std::int32_t freq_offset{};
        std::uint8_t filter_idx{1};
        std::uint8_t sym{};
    };
    auto make_prach = [](const PrachParams &p) {
        aerial::oran::PrbChunk c{};
        c.channel_type = aerial::oran::ChannelType::Prach;
        c.start_symbol_index = p.sym;
        c.num_of_symbols = 6;
        c.rb_start = p.rb_start;
        c.rb_size = 12;
        c.port_mask = 0xF;
        c.prach_filter_index = p.filter_idx;
        c.prach_freq_offset = p.freq_offset;
        c.re_mask = 0xFFF;
        return c;
    };

    struct Case {
        std::string_view label;
        std::vector<aerial::oran::PrbChunk> chunks;
        std::size_t expected_prach_msgs;
        std::uint8_t expected_sections_per_msg;
    };
    // NOLINTBEGIN(cert-err58-cpp)
    const std::vector<Case> cases = {
            {"single PRACH", {make_prach({.rb_start = 0, .freq_offset = 0})}, 1, 1},
            {"2 PRACH same symbol+filter grouped",
             {make_prach({.rb_start = 0, .freq_offset = 0}),
              make_prach({.rb_start = 12, .freq_offset = 12})},
             1,
             2},
            {"2 PRACH different filter → separate messages",
             {make_prach({.rb_start = 0, .freq_offset = 0, .filter_idx = 1}),
              make_prach({.rb_start = 12, .freq_offset = 12, .filter_idx = 2})},
             2,
             1},
            {"2 PRACH different symbol → separate messages",
             {make_prach({.rb_start = 0, .freq_offset = 0, .filter_idx = 1, .sym = 0}),
              make_prach({.rb_start = 12, .freq_offset = 12, .filter_idx = 1, .sym = 7})},
             2,
             1},
            {"3 PRACH same symbol+filter grouped",
             {make_prach({.rb_start = 0, .freq_offset = 0}),
              make_prach({.rb_start = 12, .freq_offset = 12}),
              make_prach({.rb_start = 24, .freq_offset = 24})},
             1,
             3},
    };
    // NOLINTEND(cert-err58-cpp)

    for (const auto &tc : cases) {
        SCOPED_TRACE(tc.label);
        const auto config = make_ul_test_config(4);
        aerial::oran::SectionIdState section_ids{};
        aerial::oran::CPlaneSlotData slot_data;
        reserve_test_slot_data(slot_data);
        const auto ec = aerial::oran::convert_prb_chunks_to_cplane(
                tc.chunks, {}, config, aerial::oran::PrachConfig{}, section_ids, slot_data);
        ASSERT_FALSE(ec) << ec.message();

        std::size_t prach_msgs = 0;
        for (const auto &msg : slot_data.msg_infos) {
            if (msg.channel_type == aerial::oran::ChannelType::Prach) {
                EXPECT_EQ(msg.num_sections, tc.expected_sections_per_msg);
                ++prach_msgs;
            }
        }
        EXPECT_EQ(prach_msgs, tc.expected_prach_msgs);
    }
}

// ============================================================================
// Single Section Mode Tests
// ============================================================================

/// Test case for collapse_to_single_section_mode function
struct CollapseTestCase final {
    std::string_view description;
    std::vector<aerial::oran::PrbChunk> input_chunks;
    std::uint16_t bandwidth_prbs{};
    std::size_t expected_count{};
    std::uint16_t expected_rb_start{};
    std::uint16_t expected_rb_size{};
    std::uint8_t expected_start_symbol{};
    std::uint8_t expected_num_symbols{};
    std::size_t expected_prach_count{};
};

/// Symbol range for allocations
struct SymbolRange final {
    std::uint8_t start{};
    std::uint8_t count{};
};

/// Helper to create a non-PRACH chunk
[[nodiscard]] aerial::oran::PrbChunk
make_chunk(aerial::oran::ChannelType type, PrbRange prb, SymbolRange sym) {
    aerial::oran::PrbChunk chunk{};
    chunk.channel_type = type;
    chunk.rb_start = prb.rb_start;
    chunk.rb_size = prb.rb_size;
    chunk.start_symbol_index = sym.start;
    chunk.num_of_symbols = sym.count;
    chunk.re_mask = aerial::oran::RE_MASK_ALL_RES;
    return chunk;
}

/// Helper to create a PRACH chunk
[[nodiscard]] aerial::oran::PrbChunk
make_prach_chunk(PrbRange prb, SymbolRange sym, std::int32_t freq_offset = 100) {
    aerial::oran::PrbChunk chunk{};
    chunk.channel_type = aerial::oran::ChannelType::Prach;
    chunk.rb_start = prb.rb_start;
    chunk.rb_size = prb.rb_size;
    chunk.start_symbol_index = sym.start;
    chunk.num_of_symbols = sym.count;
    chunk.prach_freq_offset = freq_offset;
    chunk.prach_filter_index = 2;
    chunk.re_mask = aerial::oran::RE_MASK_ALL_RES;
    return chunk;
}

TEST(CollapseSingleSectionMode, TableDriven) {
    const std::vector<CollapseTestCase> test_cases = {
            // Empty input
            {"EmptyChunks", {}, 273, 0, 0, 0, 0, 0, 0},

            // Single non-PRACH chunk
            {"SinglePusch",
             {make_chunk(aerial::oran::ChannelType::Pusch, {10, 50}, {0, 14})},
             273,
             1,
             0,
             273,
             0,
             14,
             0},

            // Multiple non-PRACH chunks - symbol extent 0-14
            {"PuschAndPucch",
             {make_chunk(aerial::oran::ChannelType::Pusch, {0, 50}, {0, 12}),
              make_chunk(aerial::oran::ChannelType::Pucch, {200, 1}, {12, 2})},
             273,
             1,
             0,
             273,
             0,
             14,
             0},

            // PRACH only - preserved unchanged
            {"PrachOnly", {make_prach_chunk({0, 12}, {0, 6})}, 273, 1, 0, 12, 0, 6, 1},

            // Mixed: non-PRACH collapsed + PRACH preserved
            {"PuschAndPrach",
             {make_chunk(aerial::oran::ChannelType::Pusch, {0, 50}, {0, 12}),
              make_prach_chunk({0, 12}, {0, 6})},
             273,
             2,
             0,
             273,
             0,
             12,
             1},

            // Symbol extent: min=2, max=14, so num_symbols=12
            {"SymbolExtent_2to14",
             {make_chunk(aerial::oran::ChannelType::Pusch, {0, 50}, {2, 8}),
              make_chunk(aerial::oran::ChannelType::Pucch, {100, 50}, {10, 4})},
             273,
             1,
             0,
             273,
             2,
             12,
             0},

            // Different bandwidth
            {"Bandwidth100Prb",
             {make_chunk(aerial::oran::ChannelType::Pusch, {10, 50}, {0, 14})},
             100,
             1,
             0,
             100,
             0,
             14,
             0},
    };

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.description);

        // Copy input chunks (collapse modifies in-place)
        std::vector<aerial::oran::PrbChunk> chunks = tc.input_chunks;

        const auto result =
                aerial::oran::collapse_to_single_section_mode(chunks, tc.bandwidth_prbs);

        EXPECT_EQ(result, tc.expected_count);

        if (tc.expected_count > 0 && tc.expected_prach_count < tc.expected_count) {
            // Verify collapsed non-PRACH chunk at [0]
            EXPECT_EQ(chunks[0].rb_start, tc.expected_rb_start);
            EXPECT_EQ(chunks[0].rb_size, tc.expected_rb_size);
            EXPECT_EQ(chunks[0].start_symbol_index, tc.expected_start_symbol);
            EXPECT_EQ(chunks[0].num_of_symbols, tc.expected_num_symbols);
        }

        // Count PRACH chunks in result
        std::size_t prach_count = 0;
        for (std::size_t i = 0; i < result; ++i) {
            if (chunks[i].channel_type == aerial::oran::ChannelType::Prach) {
                ++prach_count;
            }
        }
        EXPECT_EQ(prach_count, tc.expected_prach_count);
    }
}

TEST(CollapseSingleSectionMode, ClampsSpanToSlot) {
    auto over = std::vector{make_chunk(aerial::oran::ChannelType::Pusch, {10, 50}, {2, 10})};
    auto result = aerial::oran::collapse_to_single_section_mode(
            over, 273, {.start_symbol = 12, .num_symbols = 8});
    ASSERT_EQ(result, 1U);
    EXPECT_EQ(over[0].start_symbol_index, 12);
    EXPECT_EQ(over[0].num_of_symbols, 2);

    // Invalid start falls back to a full-slot span.
    auto wrapped = std::vector{make_chunk(aerial::oran::ChannelType::Pusch, {10, 50}, {2, 10})};
    result = aerial::oran::collapse_to_single_section_mode(
            wrapped, 273, {.start_symbol = 255, .num_symbols = 14});
    ASSERT_EQ(result, 1U);
    EXPECT_EQ(wrapped[0].start_symbol_index, 0);
    EXPECT_EQ(wrapped[0].num_of_symbols, aerial::oran::MAX_SYMBOLS_PER_SLOT);
}

/// Test case for single section mode conversion
struct SingleSectionConversionTestCase final {
    std::string_view description;
    bool has_pusch{};
    bool has_pucch{};
    bool has_prach{};
    std::uint16_t bandwidth_prbs{};
    bool expect_error{};
    std::size_t expected_min_type1_msgs{};
    std::size_t expected_min_type3_msgs{};
};

TEST(ConvertUlTtiRequestSingleSectionMode, TableDriven) {
    const std::vector<SingleSectionConversionTestCase> test_cases = {
            // Basic PUSCH collapse
            {"SinglePusch", true, false, false, 273, false, 1, 0},

            // PUSCH + PUCCH collapsed together
            {"PuschAndPucch", true, true, false, 273, false, 1, 0},

            // PUSCH + PRACH: non-PRACH collapsed, PRACH preserved
            {"PuschAndPrach", true, false, true, 273, false, 1, 1},

            // All channels: non-PRACH collapsed, PRACH preserved
            {"AllChannels", true, true, true, 273, false, 1, 1},

            // Invalid bandwidth
            {"InvalidBandwidth", true, false, false, 0, true, 0, 0},

            // Different bandwidth
            {"Bandwidth100Prb", true, false, false, 100, false, 1, 0},
    };

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.description);

        MixedPduRequestConfig req_cfg{};

        if (tc.has_pusch) {
            auto pusch = create_basic_pusch_pdu();
            pusch.rb_start = 0;
            pusch.rb_size = 50;
            pusch.start_symbol_index = 0;
            pusch.num_of_symbols = 12;
            req_cfg.pusch_pdus.push_back(pusch);
        }

        if (tc.has_pucch) {
            const PucchPduConfig pucch_cfg{
                    .bwp_start = 0,
                    .prb_start = 200,
                    .prb_size = 1,
                    .start_symbol = 12,
                    .num_symbols = 2,
                    .freq_hop_flag = 0,
                    .second_hop_prb = 0,
            };
            req_cfg.pucch_pdus.push_back(create_pucch_pdu(pucch_cfg));
        }

        if (tc.has_prach) {
            const PrachPduConfig prach_cfg{
                    .prach_format = 0,
                    .num_ra = 0,
                    .prach_start_symbol = 0,
                    .num_prach_ocas = 1,
            };
            req_cfg.prach_pdus.push_back(create_prach_pdu(prach_cfg));
        }

        const auto buffer = create_ul_tti_request_mixed(req_cfg);
        const gsl_lite::not_null<const scf_fapi_ul_tti_req_t *> request{
                aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data())};
        const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);

        const auto prach_config = create_test_prach_config(0);
        auto config = make_ul_test_config(TEST_NUM_ANTENNA_PORTS);
        config.bandwidth_prbs = tc.bandwidth_prbs;
        config.ru_config.section_mode = aerial::oran::RuSectionMode::SingleSection;

        aerial::oran::CPlaneSlotData slot_data;
        reserve_test_slot_data(slot_data);
        const std::error_code ec = aerial::oran::convert_ul_tti_request_to_cplane(
                *request, body_len, config, prach_config, slot_data);

        if (tc.expect_error) {
            EXPECT_EQ(ec, aerial::oran::OranErrc::InvalidParameter);
            continue;
        }

        ASSERT_FALSE(ec) << "Conversion error: " << ec.message();

        // Count Section Type 1 and Section Type 3 messages
        std::size_t type1_count = 0;
        std::size_t type3_count = 0;
        for (const auto &msg : slot_data.msg_infos) {
            const auto section_type =
                    msg.section_common_hdr.sect_1_common_hdr.radioAppHdr.sectionType;
            if (section_type == ORAN_CMSG_SECTION_TYPE_1) {
                ++type1_count;
            } else if (section_type == ORAN_CMSG_SECTION_TYPE_3) {
                ++type3_count;
            }
        }

        EXPECT_GE(type1_count, tc.expected_min_type1_msgs);
        EXPECT_GE(type3_count, tc.expected_min_type3_msgs);

        // Verify non-PRACH section has startPrbc = 0
        if (tc.expected_min_type1_msgs > 0) {
            for (const auto &msg : slot_data.msg_infos) {
                if (msg.section_common_hdr.sect_1_common_hdr.radioAppHdr.sectionType ==
                    ORAN_CMSG_SECTION_TYPE_1) {
                    auto sections = slot_data.get_sections(msg);
                    ASSERT_GE(sections.size(), 1U);
                    EXPECT_EQ(sections[0].sect_1.startPrbc.get(), 0U);
                    break;
                }
            }
        }
    }
}

TEST(ConvertUlTtiRequestSingleSectionMode, TddSlotDetailSpan) {
    MixedPduRequestConfig req_cfg{};
    auto pusch = create_basic_pusch_pdu();
    pusch.rb_start = 0;
    pusch.rb_size = 50;
    pusch.start_symbol_index = 2;
    pusch.num_of_symbols = 12;
    req_cfg.pusch_pdus.push_back(pusch);

    const auto buffer = create_ul_tti_request_mixed(req_cfg);
    const gsl_lite::not_null<const scf_fapi_ul_tti_req_t *> request{
            aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data())};
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);

    auto config = make_ul_test_config(TEST_NUM_ANTENNA_PORTS);
    config.bandwidth_prbs = 273;
    config.ru_config.section_mode = aerial::oran::RuSectionMode::SingleSection;
    config.ru_config.section = {.start_symbol = 0, .num_symbols = 14};

    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const std::error_code ec = aerial::oran::convert_ul_tti_request_to_cplane(
            *request, body_len, config, aerial::oran::PrachConfig{}, slot_data);
    ASSERT_FALSE(ec) << ec.message();
    ASSERT_FALSE(slot_data.msg_infos.empty());

    const auto &msg = slot_data.msg_infos.front();
    EXPECT_EQ(msg.section_common_hdr.sect_1_common_hdr.radioAppHdr.startSymbolId.get(), 0U);
    auto sections = slot_data.get_sections(msg);
    ASSERT_GE(sections.size(), 1U);
    EXPECT_EQ(sections[0].sect_1.startPrbc.get(), 0U);
    EXPECT_EQ(sections[0].sect_1.numSymbol.get(), 14U);
}

TEST(ConvertUlTtiRequestSingleSectionMode, FapiEnvelopeWhenNumSymbolsZero) {
    MixedPduRequestConfig req_cfg{};
    auto pusch = create_basic_pusch_pdu();
    pusch.rb_start = 0;
    pusch.rb_size = 50;
    pusch.start_symbol_index = 2;
    pusch.num_of_symbols = 12;
    req_cfg.pusch_pdus.push_back(pusch);

    const auto buffer = create_ul_tti_request_mixed(req_cfg);
    const gsl_lite::not_null<const scf_fapi_ul_tti_req_t *> request{
            aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data())};
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);

    auto config = make_ul_test_config(TEST_NUM_ANTENNA_PORTS);
    config.bandwidth_prbs = 273;
    config.ru_config.section_mode = aerial::oran::RuSectionMode::SingleSection;
    config.ru_config.section = {
            .start_symbol = 0, .num_symbols = aerial::oran::FAPI_ENVELOPE_NUM_SYMBOLS};

    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const std::error_code ec = aerial::oran::convert_ul_tti_request_to_cplane(
            *request, body_len, config, aerial::oran::PrachConfig{}, slot_data);
    ASSERT_FALSE(ec) << ec.message();
    ASSERT_FALSE(slot_data.msg_infos.empty());

    const auto &msg = slot_data.msg_infos.front();
    EXPECT_EQ(msg.section_common_hdr.sect_1_common_hdr.radioAppHdr.startSymbolId.get(), 2U);
    auto sections = slot_data.get_sections(msg);
    ASSERT_GE(sections.size(), 1U);
    EXPECT_EQ(sections[0].sect_1.numSymbol.get(), 12U);
}

TEST(ConvertUlTtiRequestSingleSectionMode, TddSpecialSlotSpan) {
    MixedPduRequestConfig req_cfg{};
    auto pusch = create_basic_pusch_pdu();
    pusch.rb_start = 0;
    pusch.rb_size = 50;
    pusch.start_symbol_index = 2;
    pusch.num_of_symbols = 12;
    req_cfg.pusch_pdus.push_back(pusch);

    const auto buffer = create_ul_tti_request_mixed(req_cfg);
    const gsl_lite::not_null<const scf_fapi_ul_tti_req_t *> request{
            aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data())};
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);

    auto config = make_ul_test_config(TEST_NUM_ANTENNA_PORTS);
    config.bandwidth_prbs = 273;
    config.ru_config.section_mode = aerial::oran::RuSectionMode::SingleSection;
    config.ru_config.section = {.start_symbol = 10, .num_symbols = 4};

    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const std::error_code ec = aerial::oran::convert_ul_tti_request_to_cplane(
            *request, body_len, config, aerial::oran::PrachConfig{}, slot_data);
    ASSERT_FALSE(ec) << ec.message();
    ASSERT_FALSE(slot_data.msg_infos.empty());

    const auto &msg = slot_data.msg_infos.front();
    EXPECT_EQ(msg.section_common_hdr.sect_1_common_hdr.radioAppHdr.startSymbolId.get(), 10U);
    auto sections = slot_data.get_sections(msg);
    ASSERT_GE(sections.size(), 1U);
    EXPECT_EQ(sections[0].sect_1.numSymbol.get(), 4U);
}

TEST(ConvertUlTtiRequestSingleSectionMode, TddSpanPreservesPrach) {
    MixedPduRequestConfig req_cfg{};
    auto pusch = create_basic_pusch_pdu();
    pusch.rb_start = 0;
    pusch.rb_size = 50;
    pusch.start_symbol_index = 2;
    pusch.num_of_symbols = 12;
    req_cfg.pusch_pdus.push_back(pusch);
    const PrachPduConfig prach_cfg{
            .prach_format = 0,
            .num_ra = 0,
            .prach_start_symbol = 0,
            .num_prach_ocas = 1,
    };
    req_cfg.prach_pdus.push_back(create_prach_pdu(prach_cfg));

    const auto buffer = create_ul_tti_request_mixed(req_cfg);
    const gsl_lite::not_null<const scf_fapi_ul_tti_req_t *> request{
            aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data())};
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);

    auto config = make_ul_test_config(TEST_NUM_ANTENNA_PORTS);
    config.bandwidth_prbs = 273;
    config.ru_config.section_mode = aerial::oran::RuSectionMode::SingleSection;
    config.ru_config.section = {.start_symbol = 0, .num_symbols = 14};

    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const std::error_code ec = aerial::oran::convert_ul_tti_request_to_cplane(
            *request, body_len, config, create_test_prach_config(0), slot_data);
    ASSERT_FALSE(ec) << ec.message();

    bool saw_type1 = false;
    bool saw_type3 = false;
    for (const auto &msg : slot_data.msg_infos) {
        const auto section_type = msg.section_common_hdr.sect_1_common_hdr.radioAppHdr.sectionType;
        if (section_type == ORAN_CMSG_SECTION_TYPE_1) {
            saw_type1 = true;
            EXPECT_EQ(msg.section_common_hdr.sect_1_common_hdr.radioAppHdr.startSymbolId.get(), 0U);
            auto sections = slot_data.get_sections(msg);
            ASSERT_GE(sections.size(), 1U);
            EXPECT_EQ(sections[0].sect_1.numSymbol.get(), 14U);
        } else if (section_type == ORAN_CMSG_SECTION_TYPE_3) {
            saw_type3 = true;
        }
    }
    EXPECT_TRUE(saw_type1);
    EXPECT_TRUE(saw_type3);
}

TEST(UlFapiToCPlane, MultiPuschPduFreqMerge) {
    // UL PUSCH always uses PORT_MASK_ALL_PORTS (no per-PDU port mask).
    // Multiple PUSCH PDUs with identical allocations freq-merge into one chunk/message.
    struct Case final {
        std::string_view description;
        std::size_t num_pdus{};
        std::size_t expected_msgs{};
    };
    static constexpr std::array CASES = {
            Case{"single_pdu", 1, 1},
            Case{"two_identical_pdus_merge", 2, 1},
            Case{"three_identical_pdus_merge", 3, 1},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);

        MixedPduRequestConfig req_cfg{};
        for (std::size_t i = 0; i < tc.num_pdus; ++i) {
            req_cfg.pusch_pdus.push_back(create_basic_pusch_pdu());
        }

        const auto buffer = create_ul_tti_request_mixed(req_cfg);
        const gsl_lite::not_null<const scf_fapi_ul_tti_req_t *> request{
                aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data())};

        aerial::oran::CPlaneSlotData slot_data;
        reserve_test_slot_data(slot_data);
        const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
        const auto config = make_ul_test_config(TEST_NUM_ANTENNA_PORTS);

        const std::error_code ec = aerial::oran::convert_ul_tti_request_to_cplane(
                *request, body_len, config, aerial::oran::PrachConfig{}, slot_data);
        ASSERT_FALSE(ec) << ec.message();
        ASSERT_EQ(slot_data.msg_infos.size(), tc.expected_msgs);
        EXPECT_EQ(
                slot_data.msg_infos.at(0).port_mask,
                aerial::oran::port_mask_n_bits(TEST_NUM_ANTENNA_PORTS));
    }
}

TEST(UlFapiToCPlane, PuschMimoPortMaskTableDriven) {
    struct Case final {
        std::string_view description;
        MimoMode mode{};
        RuSectionMode section_mode{RuSectionMode::MultiSection};
        std::uint8_t dig_bf_interfaces{};
        std::uint16_t dmrs_ports{};
        std::uint8_t scid{};
        std::optional<std::uint64_t> expected_mask;
        std::optional<OranErrc> expected_error;
    };

    static constexpr std::array CASES = {
            Case{"regular_uses_all_ports",
                 MimoMode::Regular,
                 RuSectionMode::MultiSection,
                 2,
                 0x0001,
                 0,
                 0xF,
                 std::nullopt},
            Case{"mmimo_static_2_streams",
                 MimoMode::MassiveMimo,
                 RuSectionMode::MultiSection,
                 2,
                 0x0001,
                 0,
                 0x3,
                 std::nullopt},
            Case{"mmimo_dynamic_dmrs_ports_0_2",
                 MimoMode::MassiveMimo,
                 RuSectionMode::MultiSection,
                 0,
                 0x0005,
                 0,
                 0x5,
                 std::nullopt},
            Case{"mmimo_dynamic_scid1",
                 MimoMode::MassiveMimo,
                 RuSectionMode::MultiSection,
                 0,
                 0x0003,
                 1,
                 0x300,
                 std::nullopt},
            Case{"mmimo_dynamic_zero_dmrs_errors",
                 MimoMode::MassiveMimo,
                 RuSectionMode::MultiSection,
                 0,
                 0x0000,
                 0,
                 std::nullopt,
                 OranErrc::PortMaskZeroResult},
            Case{"mmimo_single_section_static_all_ports",
                 MimoMode::MassiveMimo,
                 RuSectionMode::SingleSection,
                 2,
                 0x0001,
                 0,
                 0xF,
                 std::nullopt},
            Case{"mmimo_single_section_dynamic_zero_dmrs_all_ports",
                 MimoMode::MassiveMimo,
                 RuSectionMode::SingleSection,
                 0,
                 0x0000,
                 0,
                 0xF,
                 std::nullopt},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);

        const auto buffer = create_ul_tti_request_with_pusch_payload(PuschPduConfig{
                .rb_start = 0,
                .rb_size = 50,
                .dmrs_ports = tc.dmrs_ports,
                .scid = tc.scid,
                .dig_bf_interfaces = tc.dig_bf_interfaces,
        });
        const auto *request =
                aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data());

        auto config = make_ul_test_config(TEST_NUM_ANTENNA_PORTS);
        config.port_mask_config.bf_enabled = true;
        config.port_mask_config.mimo_mode = tc.mode;
        config.ru_config.section_mode = tc.section_mode;

        aerial::oran::CPlaneSlotData slot_data;
        reserve_test_slot_data(slot_data);
        const auto body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
        const auto ec = aerial::oran::convert_ul_tti_request_to_cplane(
                *request, body_len, config, aerial::oran::PrachConfig{}, slot_data);

        if (tc.expected_error.has_value()) {
            EXPECT_EQ(ec, make_error_code(*tc.expected_error));
            continue;
        }

        ASSERT_FALSE(ec) << ec.message();
        ASSERT_EQ(slot_data.msg_infos.size(), 1U);
        EXPECT_EQ(slot_data.msg_infos.front().port_mask, tc.expected_mask.value_or(0U));
    }
}

enum class UlBfwRecordCase : std::uint8_t {
    Empty,
    Matching,
    MatchingSecondPuschOrdinal,
    MismatchedRntiUniqueUnclaimed,
    Mismatched,
    DuplicateMatch,
    MatchingAndMismatched,
};

/// One row of the PuschDynamicBfwRecordHandlingTableDriven table: inputs next to expectations.
struct UlBfwRecordTestCase final {
    std::string_view description;
    UlBfwRecordCase record_case{};
    std::optional<OranErrc> expected_error;
    std::uint16_t expected_static_prg_size{};
    bool expect_dynamic_source{};
    std::size_t expected_chunk_count{1};
    std::size_t expected_descriptor_count{};
    std::size_t expected_source_chunk_index{};
    std::uint16_t expected_source_index{};
    bool expect_per_port_sources{};
    const PuschPduConfig *expected_pusch{};
    const std::uint8_t *expected_bfw_storage{};
};

/// PUSCH allocations and BFW storage shared by all rows; rows point into this object.
struct UlBfwRecordInputs final {
    PuschPduConfig pusch{
            .rnti = 0x1234,
            .num_of_layers = 1,
            .rb_start = 0,
            .rb_size = 50,
            .dmrs_ports = 0x0001,
            .dig_bf_interfaces = 0,
    };
    PuschPduConfig second_pusch{
            .rnti = 0x2234,
            .num_of_layers = 1,
            .rb_start = 60,
            .rb_size = 24,
            .dmrs_ports = 0x0001,
            .dig_bf_interfaces = 0,
    };
    PuschPduConfig co_scheduled{
            .rnti = 0x2234,
            .num_of_layers = 1,
            .rb_start = 0,
            .rb_size = 50,
            .dmrs_ports = 0x0002,
            .dig_bf_interfaces = 0,
    };
    std::array<std::uint8_t, 4096> storage0{};
    std::array<std::uint8_t, 4096> storage1{};
};

/// Completion-record sets that the span in BfwSlotParams may point to.
struct UlBfwRecordSets final {
    std::array<aerial::oran::DynamicBfwCompletionRecord, 1> matching;
    std::array<aerial::oran::DynamicBfwCompletionRecord, 2> second_pusch;
    std::array<aerial::oran::DynamicBfwCompletionRecord, 2> mismatched_rnti;
    std::array<aerial::oran::DynamicBfwCompletionRecord, 1> mismatched;
    std::array<aerial::oran::DynamicBfwCompletionRecord, 2> duplicate;
};

[[nodiscard]] UlBfwRecordSets make_ul_bfw_record_sets(const UlBfwRecordInputs &inputs) {
    UlBfwRecordSets sets{
            .matching = {make_pusch_completion_record(inputs.pusch, inputs.storage0.data())},
            .second_pusch =
                    {make_pusch_completion_record(inputs.pusch, inputs.storage0.data(), 0),
                     make_pusch_completion_record(inputs.second_pusch, inputs.storage1.data(), 1)},
            // pduIndex 1 is the second PUSCH's ordinal, but that record's RNTI matches
            // the first PUSCH. The leftover RNTI sits at pduIndex 0.
            .mismatched_rnti =
                    {make_pusch_completion_record(
                             inputs.pusch, inputs.storage0.data(), /*target_pdu_index=*/1),
                     make_pusch_completion_record(
                             inputs.pusch, inputs.storage1.data(), /*target_pdu_index=*/0)},
            .mismatched = {aerial::oran::DynamicBfwCompletionRecord{
                    .target_pdu_index = 7,
                    .rnti = 0x2222,
                    .rb_start = 100,
                    .rb_size = 10,
            }},
            .duplicate = {
                    make_pusch_completion_record(inputs.pusch, inputs.storage0.data()),
                    make_pusch_completion_record(inputs.pusch, inputs.storage1.data())}};
    sets.mismatched_rnti[1].rnti = 0x4321;
    return sets;
}

[[nodiscard]] scf_fapi_pusch_pdu_t make_wire_pusch_pdu(const PuschPduConfig &cfg) {
    auto pdu = create_basic_pusch_pdu();
    pdu.rnti = cfg.rnti;
    pdu.num_of_layers = cfg.num_of_layers;
    pdu.rb_start = cfg.rb_start;
    pdu.rb_size = cfg.rb_size;
    pdu.start_symbol_index = cfg.start_symbol_index;
    pdu.num_of_symbols = cfg.num_of_symbols;
    pdu.dmrs_ports = cfg.dmrs_ports;
    return pdu;
}

[[nodiscard]] std::vector<std::uint8_t>
create_ul_bfw_record_request(const UlBfwRecordTestCase &tc, const UlBfwRecordInputs &inputs) {
    const auto mismatched_peer = make_wire_pusch_pdu(inputs.co_scheduled);
    // NOLINTBEGIN(readability-avoid-nested-conditional-operator) mirrors the record_case table
    // structure
    return (tc.record_case == UlBfwRecordCase::MatchingSecondPuschOrdinal ||
            tc.record_case == UlBfwRecordCase::MatchingAndMismatched)
                   ? aerial::oran::test::create_ul_tti_request_with_multiple_pusch(
                             {make_wire_pusch_pdu(inputs.pusch),
                              make_wire_pusch_pdu(inputs.second_pusch)})
           : (tc.record_case == UlBfwRecordCase::MismatchedRntiUniqueUnclaimed)
                   ? aerial::oran::test::create_ul_tti_request_with_multiple_pusch(
                             {make_wire_pusch_pdu(inputs.pusch), mismatched_peer})
                   : create_ul_tti_request_with_pusch_payload(inputs.pusch);
    // NOLINTEND(readability-avoid-nested-conditional-operator)
}

[[nodiscard]] std::span<const aerial::oran::DynamicBfwCompletionRecord>
select_ul_bfw_records(const UlBfwRecordCase record_case, const UlBfwRecordSets &sets) {
    if (record_case == UlBfwRecordCase::Matching ||
        // MatchingAndMismatched intentionally uses the same record set as Matching.
        record_case == UlBfwRecordCase::MatchingAndMismatched) {
        return std::span{sets.matching};
    }
    if (record_case == UlBfwRecordCase::MatchingSecondPuschOrdinal) {
        return std::span{sets.second_pusch};
    }
    if (record_case == UlBfwRecordCase::MismatchedRntiUniqueUnclaimed) {
        return std::span{sets.mismatched_rnti};
    }
    if (record_case == UlBfwRecordCase::Mismatched) {
        return std::span{sets.mismatched};
    }
    if (record_case == UlBfwRecordCase::DuplicateMatch) {
        return std::span{sets.duplicate};
    }
    return {};
}

/// Identify a chunk by the allocation itself (chunks are not in PDU/frequency order).
[[nodiscard]] auto find_ul_chunk_by_allocation(
        const aerial::oran::CPlaneSlotData &slot_data, const PuschPduConfig &pusch) {
    return std::ranges::find_if(slot_data.chunks, [&](const auto &chunk) {
        return chunk.rb_start == pusch.rb_start && chunk.rb_size == pusch.rb_size;
    });
}

void verify_ul_bfw_per_port_sources(
        const UlBfwRecordInputs &inputs,
        const aerial::oran::CPlaneSlotData &slot_data,
        const aerial::oran::PrbChunk &source_chunk) {
    EXPECT_EQ(source_chunk.bfw.dynamic_source_mode, aerial::oran::DynamicBfwSourceMode::PerPort);
    EXPECT_EQ(source_chunk.port_mask, 0x3U);
    EXPECT_EQ(source_chunk.beam_mapping.at(0), 0U);
    EXPECT_EQ(source_chunk.beam_mapping.at(1), 1U);
    ASSERT_EQ(slot_data.bfw.dynamic_source_descriptors.size(), 2U);
    EXPECT_EQ(slot_data.bfw.dynamic_source_descriptors[0].host_bfws, inputs.storage0.data());
    EXPECT_EQ(slot_data.bfw.dynamic_source_descriptors[1].host_bfws, inputs.storage1.data());
}

void verify_ul_bfw_scalar_source(
        const UlBfwRecordTestCase &tc,
        const aerial::oran::CPlaneSlotData &slot_data,
        const aerial::oran::PrbChunk &source_chunk) {
    EXPECT_EQ(source_chunk.bfw.dynamic_source_mode, aerial::oran::DynamicBfwSourceMode::Scalar);
    EXPECT_EQ(source_chunk.bfw.dynamic_source_index, tc.expected_source_index);

    const auto &src = slot_data.bfw.dynamic_source_descriptors[tc.expected_source_index];
    ASSERT_NE(tc.expected_pusch, nullptr);
    ASSERT_NE(tc.expected_bfw_storage, nullptr);
    EXPECT_EQ(src.start_prb, tc.expected_pusch->rb_start);
    EXPECT_EQ(src.num_prbs, tc.expected_pusch->rb_size);
    EXPECT_EQ(src.start_symbol, tc.expected_pusch->start_symbol_index);
    EXPECT_EQ(src.num_symbols, tc.expected_pusch->num_of_symbols);
    EXPECT_EQ(src.host_bfws, tc.expected_bfw_storage);
}

void verify_ul_bfw_unmatched_ue(
        const UlBfwRecordInputs &inputs, const aerial::oran::CPlaneSlotData &slot_data) {
    const auto unmatched = find_ul_chunk_by_allocation(slot_data, inputs.second_pusch);
    ASSERT_NE(unmatched, slot_data.chunks.end());
    EXPECT_FALSE(unmatched->bfw.has_dynamic_source());
    EXPECT_EQ(unmatched->bfw.static_prg_size, 0);
    EXPECT_EQ(unmatched->bfw.static_num_prgs, 0);
}

void verify_ul_bfw_converted_slot(
        const UlBfwRecordTestCase &tc,
        const UlBfwRecordInputs &inputs,
        const aerial::oran::CPlaneSlotData &slot_data) {
    SCOPED_TRACE(tc.description);
    // Sort keys BFW identity before rb_start, so mixed Scalar/None slots are
    // not in PDU/frequency order. Identify chunks by the allocation itself.
    const aerial::oran::PrbChunk *source_chunk = nullptr;
    if (tc.expected_pusch != nullptr) {
        const auto it = find_ul_chunk_by_allocation(slot_data, *tc.expected_pusch);
        ASSERT_NE(it, slot_data.chunks.end());
        source_chunk = &*it;
    } else {
        source_chunk = &slot_data.chunks.at(tc.expected_source_chunk_index);
    }

    EXPECT_EQ(source_chunk->bfw.static_prg_size, tc.expected_static_prg_size);
    ASSERT_EQ(slot_data.bfw.dynamic_source_descriptors.size(), tc.expected_descriptor_count);
    EXPECT_EQ(slot_data.has_dynamic_bfw(), tc.expected_descriptor_count != 0);

    if (tc.expect_per_port_sources) {
        ASSERT_NO_FATAL_FAILURE(verify_ul_bfw_per_port_sources(inputs, slot_data, *source_chunk));
    } else if (tc.expected_descriptor_count != 0) {
        ASSERT_NO_FATAL_FAILURE(verify_ul_bfw_scalar_source(tc, slot_data, *source_chunk));
    } else {
        EXPECT_EQ(source_chunk->bfw.has_dynamic_source(), tc.expect_dynamic_source);
    }
    if (tc.record_case == UlBfwRecordCase::MatchingAndMismatched) {
        ASSERT_NO_FATAL_FAILURE(verify_ul_bfw_unmatched_ue(inputs, slot_data));
    }
    ASSERT_FALSE(slot_data.msg_infos.empty());
    for (const auto &msg : slot_data.msg_infos) {
        EXPECT_EQ(msg.section_ext_mask, aerial::oran::SectionExtMask::None);
    }
}

void run_ul_bfw_record_case(const UlBfwRecordTestCase &tc, const UlBfwRecordInputs &inputs) {
    SCOPED_TRACE(tc.description);

    const auto buffer = create_ul_bfw_record_request(tc, inputs);
    const auto *request = aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data());

    auto config = make_ul_test_config(TEST_NUM_ANTENNA_PORTS);
    config.port_mask_config.bf_enabled = true;
    config.port_mask_config.mimo_mode = MimoMode::MassiveMimo;

    const UlBfwRecordSets record_sets = make_ul_bfw_record_sets(inputs);
    config.bfw_slot.completion_records = select_ul_bfw_records(tc.record_case, record_sets);

    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const auto body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    const auto ec = aerial::oran::convert_ul_tti_request_to_cplane(
            *request, body_len, config, aerial::oran::PrachConfig{}, slot_data);

    if (tc.expected_error.has_value()) {
        EXPECT_EQ(ec, make_error_code(*tc.expected_error));
        return;
    }

    ASSERT_FALSE(ec) << ec.message();
    ASSERT_EQ(slot_data.chunks.size(), tc.expected_chunk_count);
    ASSERT_NO_FATAL_FAILURE(verify_ul_bfw_converted_slot(tc, inputs, slot_data));
}

// Table-driven test: each row pairs its inputs with the expected record handling; the per-row
// body lives in run_ul_bfw_record_case().
TEST(UlFapiToCPlane, PuschDynamicBfwRecordHandlingTableDriven) {
    const UlBfwRecordInputs inputs{};

    const std::vector<UlBfwRecordTestCase> cases = {
            UlBfwRecordTestCase{
                    .description = "empty_previous_records_omits_ext11",
                    .record_case = UlBfwRecordCase::Empty,
                    .expected_error = std::nullopt,
                    .expected_static_prg_size = 0},
            UlBfwRecordTestCase{
                    .description = "matching_record_creates_descriptor",
                    .record_case = UlBfwRecordCase::Matching,
                    .expected_error = std::nullopt,
                    .expected_static_prg_size = aerial::oran::MAX_PRBS_FR1_100MHZ,
                    .expect_dynamic_source = true,
                    .expected_descriptor_count = 1,
                    .expected_source_index = 0,
                    .expected_pusch = &inputs.pusch,
                    .expected_bfw_storage = inputs.storage0.data()},
            UlBfwRecordTestCase{
                    .description = "matching_second_pusch_ordinal_keeps_source_indices_separate",
                    .record_case = UlBfwRecordCase::MatchingSecondPuschOrdinal,
                    .expected_error = std::nullopt,
                    .expected_static_prg_size = aerial::oran::MAX_PRBS_FR1_100MHZ,
                    .expect_dynamic_source = true,
                    .expected_chunk_count = 2,
                    .expected_descriptor_count = 2,
                    .expected_source_chunk_index = 1,
                    .expected_source_index = 1,
                    .expected_pusch = &inputs.second_pusch,
                    .expected_bfw_storage = inputs.storage1.data()},
            // Same PRBs and disjoint DMRS ports port-merge into one PerPort
            // chunk once the leftover RNTI also has a dynamic source.
            UlBfwRecordTestCase{
                    .description = "mismatched_rnti_uses_unique_unclaimed_record",
                    .record_case = UlBfwRecordCase::MismatchedRntiUniqueUnclaimed,
                    .expected_error = std::nullopt,
                    .expected_static_prg_size = aerial::oran::MAX_PRBS_FR1_100MHZ,
                    .expect_dynamic_source = true,
                    .expected_chunk_count = 1,
                    .expected_descriptor_count = 2,
                    .expected_source_index = 0,
                    .expect_per_port_sources = true,
                    .expected_pusch = &inputs.pusch,
                    .expected_bfw_storage = inputs.storage0.data()},
            UlBfwRecordTestCase{
                    .description = "mismatched_previous_record_omits_ext11",
                    .record_case = UlBfwRecordCase::Mismatched,
                    .expected_error = std::nullopt,
                    .expected_static_prg_size = 0},
            UlBfwRecordTestCase{
                    .description = "duplicate_matching_records_is_error",
                    .record_case = UlBfwRecordCase::DuplicateMatch,
                    .expected_error = OranErrc::InvalidParameter},
            UlBfwRecordTestCase{
                    .description = "unmatched_ue_omits_ext11_when_other_records_exist",
                    .record_case = UlBfwRecordCase::MatchingAndMismatched,
                    .expected_error = std::nullopt,
                    .expected_static_prg_size = aerial::oran::MAX_PRBS_FR1_100MHZ,
                    .expect_dynamic_source = true,
                    .expected_chunk_count = 2,
                    .expected_descriptor_count = 1,
                    .expected_source_chunk_index = 0,
                    .expected_source_index = 0,
                    .expected_pusch = &inputs.pusch,
                    .expected_bfw_storage = inputs.storage0.data()},
    };

    for (const auto &tc : cases) {
        ASSERT_NO_FATAL_FAILURE(run_ul_bfw_record_case(tc, inputs));
    }
}

TEST(UlFapiToCPlane, PucchMimoPortMaskTableDriven) {
    struct Case final {
        std::string_view description;
        MimoMode mode{};
        RuSectionMode section_mode{RuSectionMode::MultiSection};
        std::uint8_t dig_bf_interfaces{};
        std::uint8_t freq_hop_flag{};
        std::uint64_t expected_mask{};
        std::size_t expected_msgs{};
        std::optional<OranErrc> expected_error;
    };

    static constexpr std::array CASES = {
            Case{"regular_static_bf_still_all_ports",
                 MimoMode::Regular,
                 RuSectionMode::MultiSection,
                 2,
                 0,
                 0xF,
                 1,
                 std::nullopt},
            Case{"mmimo_static_2_streams",
                 MimoMode::MassiveMimo,
                 RuSectionMode::MultiSection,
                 2,
                 0,
                 0x3,
                 1,
                 std::nullopt},
            Case{"mmimo_dynamic_zero_streams_errors",
                 MimoMode::MassiveMimo,
                 RuSectionMode::MultiSection,
                 0,
                 0,
                 0,
                 0,
                 OranErrc::InvalidParameter},
            Case{"mmimo_static_freq_hop_both_hops",
                 MimoMode::MassiveMimo,
                 RuSectionMode::MultiSection,
                 2,
                 1,
                 0x3,
                 2,
                 std::nullopt},
            Case{"mmimo_single_section_static_all_ports",
                 MimoMode::MassiveMimo,
                 RuSectionMode::SingleSection,
                 2,
                 0,
                 0xF,
                 1,
                 std::nullopt},
            Case{"mmimo_single_section_zero_streams_all_ports",
                 MimoMode::MassiveMimo,
                 RuSectionMode::SingleSection,
                 0,
                 0,
                 0xF,
                 1,
                 std::nullopt},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);

        const auto buffer = create_ul_tti_request_with_pucch(PucchPduConfig{
                .bwp_start = 0,
                .prb_start = 10,
                .prb_size = 1,
                .start_symbol = 10,
                .num_symbols = 4,
                .freq_hop_flag = tc.freq_hop_flag,
                .second_hop_prb = 30,
                .dig_bf_interfaces = tc.dig_bf_interfaces,
        });
        const auto *request =
                aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data());

        auto config = make_ul_test_config(TEST_NUM_ANTENNA_PORTS);
        config.port_mask_config.bf_enabled = true;
        config.port_mask_config.mimo_mode = tc.mode;
        config.ru_config.section_mode = tc.section_mode;

        aerial::oran::CPlaneSlotData slot_data;
        reserve_test_slot_data(slot_data);
        const auto body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
        const auto ec = aerial::oran::convert_ul_tti_request_to_cplane(
                *request, body_len, config, aerial::oran::PrachConfig{}, slot_data);

        if (tc.expected_error.has_value()) {
            EXPECT_EQ(ec, make_error_code(*tc.expected_error));
            continue;
        }

        ASSERT_FALSE(ec) << ec.message();
        ASSERT_EQ(slot_data.msg_infos.size(), tc.expected_msgs);
        for (const auto &msg : slot_data.msg_infos) {
            SCOPED_TRACE(wise_enum::to_string(msg.channel_type));
            EXPECT_EQ(msg.channel_type, ChannelType::Pucch);
            EXPECT_EQ(msg.port_mask, tc.expected_mask);
        }
    }
}

TEST(UlFapiToCPlane, PrachMimoPortMaskTableDriven) {
    struct Case final {
        std::string_view description;
        MimoMode mode{};
        RuSectionMode section_mode{RuSectionMode::MultiSection};
        std::uint8_t dig_bf_interfaces{};
        std::uint64_t expected_mask{};
        std::optional<OranErrc> expected_error;
    };

    static constexpr std::array CASES = {
            Case{"regular_static_bf_still_all_ports",
                 MimoMode::Regular,
                 RuSectionMode::MultiSection,
                 2,
                 0xF,
                 std::nullopt},
            Case{"mmimo_static_2_streams",
                 MimoMode::MassiveMimo,
                 RuSectionMode::MultiSection,
                 2,
                 0x3,
                 std::nullopt},
            Case{"mmimo_dynamic_zero_streams_errors",
                 MimoMode::MassiveMimo,
                 RuSectionMode::MultiSection,
                 0,
                 0,
                 OranErrc::InvalidParameter},
            Case{"mmimo_single_section_static_all_ports",
                 MimoMode::MassiveMimo,
                 RuSectionMode::SingleSection,
                 2,
                 0xF,
                 std::nullopt},
            Case{"mmimo_single_section_zero_streams_all_ports",
                 MimoMode::MassiveMimo,
                 RuSectionMode::SingleSection,
                 0,
                 0xF,
                 std::nullopt},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);

        const auto buffer = create_ul_tti_request_with_prach(
                PrachPduConfig{.dig_bf_interfaces = tc.dig_bf_interfaces});
        const auto *request =
                aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data());

        auto config = make_ul_test_config(TEST_NUM_ANTENNA_PORTS);
        config.port_mask_config.bf_enabled = true;
        config.port_mask_config.mimo_mode = tc.mode;
        config.ru_config.section_mode = tc.section_mode;

        const auto prach_config = create_test_prach_config();
        aerial::oran::CPlaneSlotData slot_data;
        reserve_test_slot_data(slot_data);
        const auto body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
        const auto ec = aerial::oran::convert_ul_tti_request_to_cplane(
                *request, body_len, config, prach_config, slot_data);

        if (tc.expected_error.has_value()) {
            EXPECT_EQ(ec, make_error_code(*tc.expected_error));
            continue;
        }

        ASSERT_FALSE(ec) << ec.message();
        ASSERT_EQ(slot_data.msg_infos.size(), 1U);
        EXPECT_EQ(slot_data.msg_infos.front().channel_type, ChannelType::Prach);
        EXPECT_EQ(slot_data.msg_infos.front().port_mask, tc.expected_mask);
    }
}

TEST(UlFapiToCPlane, SrsPortMaskCounts) {
    struct Case final {
        std::string_view description;
        std::uint16_t num_srs_ports{};
        std::uint64_t expected_mask{};
    };
    static constexpr std::array CASES = {
            Case{"1_port", 1, 0x1ULL},
            Case{"4_ports", 4, 0xFULL},
            Case{"16_ports", 16, 0xFFFFULL},
            Case{"32_ports", 32, 0xFFFF'FFFFULL},
            Case{"64_ports", 64, ~std::uint64_t{0}},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);

        const SrsPduConfig srs_cfg{
                .bwp_start = 0,
                .config_index = 0,
                .bandwidth_index = 0,
                .time_start_position = 13,
                .num_symbols_idx = 0,
        };
        MixedPduRequestConfig req_cfg{};
        req_cfg.srs_pdus.push_back(create_srs_pdu(srs_cfg));

        const auto buffer = create_ul_tti_request_mixed(req_cfg);
        const gsl_lite::not_null<const scf_fapi_ul_tti_req_t *> request{
                aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data())};

        aerial::oran::CPlaneSlotData slot_data;
        reserve_test_slot_data(slot_data);
        const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
        auto config = make_ul_test_config(4);
        config.port_mask_config.num_srs_ports = tc.num_srs_ports;

        const std::error_code ec = aerial::oran::convert_ul_tti_request_to_cplane(
                *request, body_len, config, aerial::oran::PrachConfig{}, slot_data);
        ASSERT_FALSE(ec) << ec.message();

        const auto srs_it = std::ranges::find_if(slot_data.msg_infos, [](const auto &msg) {
            return msg.channel_type == aerial::oran::ChannelType::Srs;
        });
        ASSERT_NE(srs_it, slot_data.msg_infos.end()) << "No SRS message found";
        EXPECT_EQ(srs_it->port_mask, tc.expected_mask);
    }
}

TEST(UlFapiToCPlane, SrsFourSymbolsEmitsOneMessagePerSymbol) {
    // C_SRS=9 B_SRS=1 b_hop=0, aperiodic: F_b at b=1. 4 symbols, rep=1
    // hop 0/1/2/3 -> startPrbc 0, 16, 0, 16. A constant hop_index still
    // emits 4 messages, so startPrbc is what proves per-symbol allocation.
    const SrsPduConfig srs_cfg{
            .bwp_start = 0,
            .config_index = 9,
            .bandwidth_index = 1,
            .frequency_position = 0,
            .frequency_shift = 0,
            .time_start_position = 10,
            .num_symbols_idx = 2, // 4 symbols
            .num_repetitions_idx = 0,
            .frequency_hopping = 0,
            .resource_type = 0,
    };
    MixedPduRequestConfig req_cfg{};
    req_cfg.srs_pdus.push_back(create_srs_pdu(srs_cfg));

    const auto buffer = create_ul_tti_request_mixed(req_cfg);
    const gsl_lite::not_null<const scf_fapi_ul_tti_req_t *> request{
            aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data())};

    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    const auto config = make_ul_test_config(TEST_NUM_ANTENNA_PORTS);
    const std::error_code ec = aerial::oran::convert_ul_tti_request_to_cplane(
            *request, body_len, config, aerial::oran::PrachConfig{}, slot_data);
    ASSERT_FALSE(ec) << ec.message();

    ASSERT_EQ(slot_data.msg_infos.size(), 4U);
    static constexpr std::array<std::uint16_t, 4> HOP_START_PRBC{0, 16, 0, 16};
    for (std::size_t i = 0; i < slot_data.msg_infos.size(); ++i) {
        SCOPED_TRACE(i);
        const auto &msg = slot_data.msg_infos.at(i);
        EXPECT_EQ(msg.channel_type, aerial::oran::ChannelType::Srs);
        EXPECT_EQ(
                msg.section_common_hdr.sect_1_common_hdr.radioAppHdr.startSymbolId.get(),
                static_cast<std::uint8_t>(10 + i));
        ASSERT_EQ(msg.num_sections, 1U);
        const auto &section = slot_data.sections.at(msg.section_pool_offset).sect_1;
        EXPECT_EQ(section.numSymbol.get(), 1U);
        EXPECT_EQ(section.startPrbc.get(), HOP_START_PRBC.at(i));
        EXPECT_EQ(section.numPrbc.get(), 16U);
    }
}

TEST(UlFapiToCPlane, UlpiOneLayerOmitsSe10) {
    const auto config = make_ulpi_ul_test_config(TEST_NUM_ANTENNA_PORTS);
    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const auto ec = convert_ul_tti(
            create_ul_tti_request_with_pusch_payload({.rb_start = 0, .rb_size = 50}),
            config,
            slot_data);

    ASSERT_FALSE(ec) << ec.message();
    ASSERT_EQ(slot_data.msg_infos.size(), 1U);
    const auto &msg = slot_data.msg_infos.front();
    EXPECT_EQ(msg.channel_type, ChannelType::PuschUlpi);
    EXPECT_EQ(msg.port_mask, 0x1ULL);
    EXPECT_EQ(msg.section_ext_mask, aerial::oran::SectionExtMask::Ext24);
    EXPECT_FALSE(aerial::oran::has_ext(msg.section_ext_mask, aerial::oran::SectionExtMask::Ext10));
    EXPECT_FALSE(aerial::oran::has_ext(msg.section_ext_mask, aerial::oran::SectionExtMask::Ext11));

    const auto &radio_hdr = msg.section_common_hdr.sect_5_common_hdr.radioAppHdr;
    EXPECT_EQ(radio_hdr.sectionType, ORAN_CMSG_SECTION_TYPE_5);
    EXPECT_EQ(msg.section_common_hdr.sect_5_common_hdr.udCompHdr, 0x91U);

    const auto sections = slot_data.get_sections(msg);
    ASSERT_EQ(sections.size(), 1U);
    EXPECT_EQ(sections[0].sect_5.sectionId.get(), aerial::oran::DEFAULT_SECTION_ID_START_ULPI);
    EXPECT_EQ(sections[0].sect_5.rb.get(), 0U);
    EXPECT_EQ(sections[0].sect_5.symInc.get(), 0U);
    EXPECT_EQ(sections[0].sect_5.reMask.get(), 0xFFFU);
    EXPECT_EQ(sections[0].sect_5.ef.get(), 1U);
    EXPECT_EQ(sections[0].sect_5.ueId.get(), 0U);
    EXPECT_EQ(sections[0].ext_mask, aerial::oran::SectionExtMask::Ext24);
    EXPECT_EQ(sections[0].ext10_wire.size, 0U);
    EXPECT_NE(sections[0].ext24_wire.size, 0U);
    EXPECT_EQ(decode_ulpi_layers(sections[0]).num_layers, 1U);
}

TEST(UlFapiToCPlane, UlpiTwoLayersOneSt5DoesNotEmitUnusedYamlGroups) {
    const auto config = make_ulpi_ul_test_config(TEST_NUM_ANTENNA_PORTS, 4, 8);
    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const auto ec = convert_ul_tti(
            create_ul_tti_request_with_pusch_payload({
                    .num_of_layers = 2,
                    .rb_start = 0,
                    .rb_size = 50,
                    .dmrs_ports = 0x0003,
            }),
            config,
            slot_data);

    ASSERT_FALSE(ec) << ec.message();
    ASSERT_EQ(slot_data.msg_infos.size(), 1U) << "YAML groups 1-3 must not produce ST5 messages";
    const auto &msg = slot_data.msg_infos.front();
    EXPECT_EQ(msg.port_mask, 0x1ULL);
    EXPECT_TRUE(aerial::oran::has_ext(msg.section_ext_mask, aerial::oran::SectionExtMask::Ext10));
    EXPECT_TRUE(aerial::oran::has_ext(msg.section_ext_mask, aerial::oran::SectionExtMask::Ext24));

    const auto sections = slot_data.get_sections(msg);
    ASSERT_EQ(sections.size(), 1U);
    const auto layers = decode_ulpi_layers(sections[0]);
    EXPECT_EQ(layers.num_layers, 2U);
    EXPECT_EQ(layers.port_list_index.at(0), 1U);
    EXPECT_EQ(layers.port_list_index.at(1), 2U);

    oran_cmsg_sect_ext_type_10 common{};
    ASSERT_GE(sections[0].ext10_wire.size, sizeof(common));
    std::memcpy(&common, sections[0].ext10_wire.data.data(), sizeof(common));
    EXPECT_EQ(common.numPortc.get(), 2U);
}

TEST(UlFapiToCPlane, UlpiTwoUesSameTfOneGroup) {
    auto pdu0 = create_basic_pusch_pdu();
    auto pdu1 = create_basic_pusch_pdu();
    pdu1.rnti = 0x2345;
    pdu1.dmrs_ports = 0x0002;
    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const auto ec = convert_ul_tti(
            aerial::oran::test::create_ul_tti_request_with_multiple_pusch({pdu0, pdu1}),
            make_ulpi_ul_test_config(TEST_NUM_ANTENNA_PORTS),
            slot_data);

    ASSERT_FALSE(ec) << ec.message();
    ASSERT_EQ(slot_data.msg_infos.size(), 1U);
    const auto sections = slot_data.get_sections(slot_data.msg_infos.front());
    ASSERT_EQ(sections.size(), 1U);
    const auto layers = decode_ulpi_layers(sections[0]);
    EXPECT_EQ(layers.num_layers, 2U);
    EXPECT_EQ(layers.ue_id.at(0), 0U);
    EXPECT_EQ(layers.ue_id.at(1), 4U); // ordinal 1, L=2 → (1<<2)|0
}

// eAxC IDs are provisioned per spatial layer, not per UE. Two UEs multiplexed in frequency
// occupy disjoint PRB ranges of the same layers, so they share one eAxC group and are told
// apart by the section's PRB range: each gets its own ST5, both on the group-0 port mask.
TEST(UlFapiToCPlane, UlpiTwoUesDifferentPrbsShareOneEaxcGroup) {
    auto pdu0 = create_basic_pusch_pdu();
    auto pdu1 = create_basic_pusch_pdu();
    pdu1.rnti = 0x2345;
    pdu1.rb_start = 60;
    pdu1.rb_size = 20;
    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const auto ec = convert_ul_tti(
            aerial::oran::test::create_ul_tti_request_with_multiple_pusch({pdu0, pdu1}),
            make_ulpi_ul_test_config(TEST_NUM_ANTENNA_PORTS),
            slot_data);

    ASSERT_FALSE(ec) << ec.message();
    ASSERT_EQ(slot_data.msg_infos.size(), 2U);
    EXPECT_EQ(slot_data.msg_infos[0].port_mask, 0x1ULL);
    EXPECT_EQ(slot_data.msg_infos[1].port_mask, 0x1ULL);
    EXPECT_EQ(slot_data.get_sections(slot_data.msg_infos[0])[0].sect_5.startPrbc.get(), 0U);
    EXPECT_EQ(slot_data.get_sections(slot_data.msg_infos[1])[0].sect_5.startPrbc.get(), 60U);
}

// Same reasoning as the disjoint-PRB case: separating two UEs in time does not give them
// different layers, so they stay on the same eAxC group.
TEST(UlFapiToCPlane, UlpiDifferentStartSymbolsShareOneEaxcGroup) {
    auto pdu0 = create_basic_pusch_pdu();
    auto pdu1 = create_basic_pusch_pdu();
    pdu1.rnti = 0x2345;
    pdu1.start_symbol_index = 7;
    pdu1.num_of_symbols = 7;
    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const auto ec = convert_ul_tti(
            aerial::oran::test::create_ul_tti_request_with_multiple_pusch({pdu0, pdu1}),
            make_ulpi_ul_test_config(TEST_NUM_ANTENNA_PORTS),
            slot_data);

    ASSERT_FALSE(ec) << ec.message();
    ASSERT_EQ(slot_data.msg_infos.size(), 2U);
    EXPECT_EQ(slot_data.msg_infos[0].port_mask, 0x1ULL);
    EXPECT_EQ(slot_data.msg_infos[1].port_mask, 0x1ULL);
}

// Only SDMA groups consume an eAxC group, so exhausting a one-group profile takes two sets of
// UEs that each share a time-frequency allocation, not two UEs multiplexed in frequency.
TEST(UlFapiToCPlane, UlpiRejectsMoreSdmaGroupsThanYaml) {
    auto pdu0 = create_basic_pusch_pdu();
    auto pdu1 = create_basic_pusch_pdu();
    pdu1.rnti = 0x2345;
    pdu1.dmrs_ports = 0x0002;

    auto pdu2 = create_basic_pusch_pdu();
    auto pdu3 = create_basic_pusch_pdu();
    pdu2.rnti = 0x3456;
    pdu2.rb_start = 60;
    pdu3.rnti = 0x4567;
    pdu3.rb_start = 60;
    pdu3.dmrs_ports = 0x0002;

    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const auto ec = convert_ul_tti(
            aerial::oran::test::create_ul_tti_request_with_multiple_pusch({pdu0, pdu1, pdu2, pdu3}),
            make_ulpi_ul_test_config(TEST_NUM_ANTENNA_PORTS, 1, 8),
            slot_data);
    EXPECT_EQ(ec, aerial::oran::make_error_code(OranErrc::UnsupportedUlpiAContent));
}

TEST(UlFapiToCPlane, UlpiRejectsEmptyYamlGroups) {
    auto config = make_ul_test_config(TEST_NUM_ANTENNA_PORTS);
    config.ulpi = &aerial::oran::test::ulpi_enabled_no_groups_config();
    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const auto ec = convert_ul_tti(
            create_ul_tti_request_with_pusch_payload({.rb_start = 0, .rb_size = 50}),
            config,
            slot_data);
    EXPECT_EQ(ec, aerial::oran::make_error_code(OranErrc::UnsupportedUlpiAContent));
}

TEST(UlFapiToCPlane, UlpiRejectsMoreLayersThanYamlPortList) {
    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const auto ec = convert_ul_tti(
            create_ul_tti_request_with_pusch_payload({
                    .num_of_layers = 4,
                    .dmrs_ports = 0x000F,
            }),
            make_ulpi_ul_test_config(TEST_NUM_ANTENNA_PORTS, 1, 2),
            slot_data);
    EXPECT_EQ(ec, aerial::oran::make_error_code(OranErrc::UnsupportedUlpiAContent));
}

TEST(UlFapiToCPlane, UlpiRejectsMoreLayersThanUeIdLayerBits) {
    // L = ULPI_DEFAULT_UEID_LAYER_BITS = 2 reserves 4 layer values. A 5-layer PUSCH would
    // make layer 4 alias into the UE-ordinal bits and collide with the next UE's layer 0.
    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const auto ec = convert_ul_tti(
            create_ul_tti_request_with_pusch_payload({
                    .num_of_layers = 5,
                    .dmrs_ports = 0x001F,
            }),
            make_ulpi_ul_test_config(TEST_NUM_ANTENNA_PORTS),
            slot_data);
    EXPECT_EQ(ec, aerial::oran::make_error_code(OranErrc::UnsupportedUlpiAContent));
}

TEST(UlFapiToCPlane, UlpiRejectsMixedDmrsInUserGroup) {
    auto pdu0 = create_basic_pusch_pdu();
    auto pdu1 = create_basic_pusch_pdu();
    pdu1.ul_dmrs_scrambling_id = 1;
    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const auto ec = convert_ul_tti(
            aerial::oran::test::create_ul_tti_request_with_multiple_pusch({pdu0, pdu1}),
            make_ulpi_ul_test_config(TEST_NUM_ANTENNA_PORTS),
            slot_data);
    EXPECT_EQ(ec, aerial::oran::make_error_code(OranErrc::UnsupportedUlpiAContent));
}

TEST(UlFapiToCPlane, UlpiFullBandwidthEncodesNumPrbcZero) {
    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const auto ec = convert_ul_tti(
            create_ul_tti_request_with_pusch_payload(
                    {.rb_size = aerial::oran::MAX_PRBS_FR1_100MHZ}),
            make_ulpi_ul_test_config(TEST_NUM_ANTENNA_PORTS),
            slot_data);

    ASSERT_FALSE(ec) << ec.message();
    const auto *msg = find_ulpi_msg(slot_data);
    ASSERT_NE(msg, nullptr);
    const auto sections = slot_data.get_sections(*msg);
    ASSERT_EQ(sections.size(), 1U);
    EXPECT_EQ(sections[0].sect_5.numPrbc.get(), 0U);
}

TEST(UlFapiToCPlane, UlpiSplitsAndAttachesExtensionsOnEverySection) {
    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const auto ec = convert_ul_tti(
            create_ul_tti_request_with_pusch_payload({
                    .num_of_layers = 2,
                    .rb_size = 256,
                    .dmrs_ports = 0x0003,
            }),
            make_ulpi_ul_test_config(TEST_NUM_ANTENNA_PORTS),
            slot_data);

    ASSERT_FALSE(ec) << ec.message();
    const auto *msg = find_ulpi_msg(slot_data);
    ASSERT_NE(msg, nullptr);
    const auto sections = slot_data.get_sections(*msg);
    ASSERT_EQ(sections.size(), 2U);
    EXPECT_EQ(sections[0].sect_5.numPrbc.get(), 255U);
    EXPECT_EQ(sections[1].sect_5.startPrbc.get(), 255U);
    EXPECT_EQ(sections[1].sect_5.numPrbc.get(), 1U);
    EXPECT_EQ(sections[0].sect_5.sectionId.get(), aerial::oran::DEFAULT_SECTION_ID_START_ULPI);
    EXPECT_EQ(sections[1].sect_5.sectionId.get(), aerial::oran::DEFAULT_SECTION_ID_START_ULPI + 1U);
    for (const auto &section : sections) {
        EXPECT_TRUE(aerial::oran::has_ext(section.ext_mask, aerial::oran::SectionExtMask::Ext10));
        EXPECT_TRUE(aerial::oran::has_ext(section.ext_mask, aerial::oran::SectionExtMask::Ext24));
        EXPECT_NE(section.ext10_wire.size, 0U);
        EXPECT_NE(section.ext24_wire.size, 0U);
    }
}

TEST(UlFapiToCPlane, UlpiPuschSkipsExt11WhenBfwConfigured) {
    auto config = make_ulpi_ul_test_config(TEST_NUM_ANTENNA_PORTS);
    config.port_mask_config.bf_enabled = true;
    config.port_mask_config.mimo_mode = MimoMode::MassiveMimo;
    config.bfw = aerial::oran::BfwRuntimeConfig{};

    const PuschPduConfig pusch{.rb_start = 0, .rb_size = 50, .dig_bf_interfaces = 0};
    std::array<std::uint8_t, 64> bfw_storage{};
    std::array<aerial::oran::DynamicBfwCompletionRecord, 1> matching_records = {
            make_pusch_completion_record(pusch, bfw_storage.data())};
    config.bfw_slot.completion_records = std::span{matching_records};

    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const auto ec =
            convert_ul_tti(create_ul_tti_request_with_pusch_payload(pusch), config, slot_data);
    ASSERT_FALSE(ec) << ec.message();
    ASSERT_EQ(slot_data.msg_infos.size(), 1U);
    EXPECT_FALSE(aerial::oran::has_ext(
            slot_data.msg_infos.front().section_ext_mask, aerial::oran::SectionExtMask::Ext11));
    EXPECT_FALSE(slot_data.has_dynamic_bfw());
}

TEST(UlFapiToCPlane, UlpiOnLeavesPucchAsSectionType1) {
    MixedPduRequestConfig req_cfg{};
    req_cfg.pusch_pdus.push_back(create_basic_pusch_pdu());
    req_cfg.pucch_pdus.push_back(create_pucch_pdu({.prb_start = 60, .prb_size = 1}));

    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const auto ec = convert_ul_tti(
            create_ul_tti_request_mixed(req_cfg),
            make_ulpi_ul_test_config(TEST_NUM_ANTENNA_PORTS),
            slot_data);

    ASSERT_FALSE(ec) << ec.message();
    const auto ulpi = std::ranges::count_if(slot_data.msg_infos, [](const auto &msg) {
        return msg.channel_type == ChannelType::PuschUlpi;
    });
    const auto pucch = std::ranges::count_if(slot_data.msg_infos, [](const auto &msg) {
        return msg.channel_type == ChannelType::Pucch;
    });
    EXPECT_EQ(ulpi, 1);
    EXPECT_EQ(pucch, 1);
    for (const auto &msg : slot_data.msg_infos) {
        if (msg.channel_type == ChannelType::Pucch) {
            EXPECT_EQ(
                    msg.section_common_hdr.sect_1_common_hdr.radioAppHdr.sectionType,
                    ORAN_CMSG_SECTION_TYPE_1);
        }
        if (msg.channel_type == ChannelType::PuschUlpi) {
            EXPECT_EQ(
                    msg.section_common_hdr.sect_5_common_hdr.radioAppHdr.sectionType,
                    ORAN_CMSG_SECTION_TYPE_5);
        }
    }
}

// NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers,cppcoreguidelines-pro-type-union-access)

} // namespace

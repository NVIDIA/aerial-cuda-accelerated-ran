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
#include <iterator>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include <scf_5g_fapi.h>

#include <gsl-lite/gsl-lite.hpp>
#include <gtest/gtest.h>

#include "aerial/casts/casts.hpp"
#include "fapi_test_helpers.hpp"
#include "oran/bfw_store.hpp"
#include "oran/cplane_types.hpp"
#include "oran/csi_rs_utils.hpp"
#include "oran/fapi_to_cplane.hpp"
#include "oran/oran_errors.hpp"
#include "oran/pmi_beam_utils.hpp"
#include "oran/prach_utils.hpp"
#include "oran/ulpi_ext_utils.hpp"

namespace {

// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers,cppcoreguidelines-pro-type-union-access)

// Common test data from shared helpers
using aerial::oran::make_beam_mapping;
using aerial::oran::test::PduConfig;
// UL PDU parameter structs from shared helpers
using aerial::oran::test::MixedPduRequestConfig;
using aerial::oran::test::PrachConfigParams;
using aerial::oran::test::PrachPduConfig;
using aerial::oran::test::PucchPduConfig;
using aerial::oran::test::SrsPduConfig;

// Helper functions from shared helpers
using aerial::oran::test::create_basic_pusch_pdu;
using aerial::oran::test::create_prach_pdu;
using aerial::oran::test::create_pucch_pdu;
using aerial::oran::test::create_pusch_pdu_from_config;
using aerial::oran::test::create_srs_pdu;
using aerial::oran::test::create_test_prach_config;
using aerial::oran::test::create_ul_tti_request_mixed;
using aerial::oran::test::create_ul_tti_request_with_multiple_pusch;
using aerial::oran::test::create_ul_tti_request_with_pucch;
using aerial::oran::test::create_ul_tti_request_with_pusch_payload;
using aerial::oran::test::make_ul_test_config;
using aerial::oran::test::PuschPduConfig;
using aerial::oran::test::reserve_test_chunks;
using aerial::oran::test::set_ul_tti_pdu_counts;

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
// UL PRB Chunk Aggregation Tests
// ============================================================================

TEST(FindContiguousPrbChunksUl, EmptyRequest) {
    std::vector<std::uint8_t> buffer(sizeof(scf_fapi_ul_tti_req_t), 0);
    const gsl_lite::not_null<scf_fapi_ul_tti_req_t *> request{
            aerial::casts::assume_cast<scf_fapi_ul_tti_req_t>(buffer.data())};
    set_ul_tti_pdu_counts(*request, 0, 0, 0, 0);

    std::vector<aerial::oran::PrbChunk> chunks{};
    reserve_test_chunks(chunks);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_ul(
            *request,
            body_len,
            aerial::oran::OranCPlaneConfig{},
            aerial::oran::PrachConfig{},
            chunks);

    ASSERT_FALSE(ec) << "Error: " << ec.message();
    EXPECT_EQ(chunks.size(), 0U);
}

TEST(FindContiguousPrbChunksUl, MergingBehavior) {
    const std::vector<PrbChunkTestCase> test_cases = {
            {"SinglePdu", {{10, 20, 2, 12}}, {{10, 20, 2, 12}}},

            {"SinglePdu_BwpRelativeRbStart", {{10, 40, 2, 12, 50}}, {{60, 40, 2, 12}}},

            {"TwoContiguousPdus_Merge", {{10, 5, 2, 12}, {15, 10, 2, 12}}, {{10, 15, 2, 12}}},

            {"TwoNonContiguousPdus_NoMerge",
             {{10, 5, 2, 12}, {20, 10, 2, 12}},
             {{10, 5, 2, 12}, {20, 10, 2, 12}}},

            {"DifferentSymbolRanges_NoMerge",
             {{10, 8, 0, 2}, {10, 15, 2, 12}},
             {{10, 8, 0, 2}, {10, 15, 2, 12}}},

            {"ThreeContiguousPdus_MergeAll",
             {{10, 5, 2, 12}, {15, 10, 2, 12}, {25, 8, 2, 12}},
             {{10, 23, 2, 12}}},

            {"UnsortedInput_SortAndMerge",
             {{25, 5, 2, 12}, {10, 5, 2, 12}, {15, 10, 2, 12}},
             {{10, 20, 2, 12}}},

            {"SameStartDifferentSymbols_NoMerge",
             {{10, 20, 0, 7}, {10, 20, 7, 7}},
             {{10, 20, 0, 7}, {10, 20, 7, 7}}},
    };

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.description);

        std::vector<scf_fapi_pusch_pdu_t> pdus;
        pdus.reserve(tc.pdu_configs.size());
        for (const auto &cfg : tc.pdu_configs) {
            pdus.push_back(create_pusch_pdu_from_config(cfg));
        }

        const auto buffer = create_ul_tti_request_with_multiple_pusch(pdus);
        const gsl_lite::not_null<const scf_fapi_ul_tti_req_t *> request{
                aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data())};

        std::vector<aerial::oran::PrbChunk> chunks{};
        reserve_test_chunks(chunks);
        const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
        const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_ul(
                *request,
                body_len,
                aerial::oran::OranCPlaneConfig{},
                aerial::oran::PrachConfig{},
                chunks);

        ASSERT_FALSE(ec) << "Error: " << ec.message();
        ASSERT_EQ(chunks.size(), tc.expected_chunks.size());

        for (std::size_t i = 0; i < tc.expected_chunks.size(); ++i) {
            SCOPED_TRACE("Chunk " + std::to_string(i));
            EXPECT_EQ(chunks.at(i).rb_start, tc.expected_chunks[i].rb_start);
            EXPECT_EQ(chunks.at(i).rb_size, tc.expected_chunks[i].rb_size);
            EXPECT_EQ(chunks.at(i).start_symbol_index, tc.expected_chunks[i].start_symbol_index);
            EXPECT_EQ(chunks.at(i).num_of_symbols, tc.expected_chunks[i].num_of_symbols);
            EXPECT_EQ(chunks.at(i).bfw.static_prg_size, aerial::oran::MAX_PRBS_FR1_100MHZ);
            EXPECT_EQ(chunks.at(i).bfw.static_num_prgs, 1);
            EXPECT_FALSE(chunks.at(i).bfw.has_dynamic_source());
        }
    }
}

TEST(FindContiguousPrbChunksUl, ComplexMixedScenario) {
    const std::vector<PduConfig> pdu_configs = {
            {10, 5, 2, 12},
            {15, 10, 2, 12},
            {30, 5, 2, 12},
            {10, 8, 0, 2},
    };

    std::vector<scf_fapi_pusch_pdu_t> pdus;
    pdus.reserve(pdu_configs.size());
    for (const auto &cfg : pdu_configs) {
        pdus.push_back(create_pusch_pdu_from_config(cfg));
    }

    const auto buffer = create_ul_tti_request_with_multiple_pusch(pdus);
    const gsl_lite::not_null<const scf_fapi_ul_tti_req_t *> request{
            aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data())};

    std::vector<aerial::oran::PrbChunk> chunks{};
    reserve_test_chunks(chunks);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_ul(
            *request,
            body_len,
            aerial::oran::OranCPlaneConfig{},
            aerial::oran::PrachConfig{},
            chunks);

    ASSERT_FALSE(ec) << "Error: " << ec.message();
    ASSERT_EQ(chunks.size(), 3U);

    EXPECT_EQ(chunks.at(0).rb_start, 10);
    EXPECT_EQ(chunks.at(0).rb_size, 8);
    EXPECT_EQ(chunks.at(0).start_symbol_index, 0);

    EXPECT_EQ(chunks.at(1).rb_start, 10);
    EXPECT_EQ(chunks.at(1).rb_size, 15);
    EXPECT_EQ(chunks.at(1).start_symbol_index, 2);

    EXPECT_EQ(chunks.at(2).rb_start, 30);
    EXPECT_EQ(chunks.at(2).rb_size, 5);
}

TEST(FindContiguousPrbChunksUl, EdgeCases) {
    struct EdgeCaseTest {
        std::string_view description;
        PduConfig config;
    };

    const std::vector<EdgeCaseTest> test_cases = {
            {"MinimalAllocation_1PRB_1Symbol", {50, 1, 7, 1}},
            {"MaximalAllocation_273PRBs_14Symbols", {0, 273, 0, 14}},
    };

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.description);

        auto pdu = create_pusch_pdu_from_config(tc.config);
        pdu.bwp.bwp_size = 273;

        const std::vector<scf_fapi_pusch_pdu_t> pdus = {pdu};
        const auto buffer = create_ul_tti_request_with_multiple_pusch(pdus);
        const gsl_lite::not_null<const scf_fapi_ul_tti_req_t *> request{
                aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data())};

        std::vector<aerial::oran::PrbChunk> chunks{};
        reserve_test_chunks(chunks);
        const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
        const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_ul(
                *request,
                body_len,
                aerial::oran::OranCPlaneConfig{},
                aerial::oran::PrachConfig{},
                chunks);

        ASSERT_FALSE(ec) << "Error: " << ec.message();
        ASSERT_EQ(chunks.size(), 1U);
        EXPECT_EQ(chunks.at(0).rb_start, tc.config.rb_start);
        EXPECT_EQ(chunks.at(0).rb_size, tc.config.rb_size);
        EXPECT_EQ(chunks.at(0).start_symbol_index, tc.config.start_symbol_index);
        EXPECT_EQ(chunks.at(0).num_of_symbols, tc.config.num_of_symbols);
        EXPECT_EQ(chunks.at(0).bfw.static_prg_size, aerial::oran::MAX_PRBS_FR1_100MHZ);
        EXPECT_EQ(chunks.at(0).bfw.static_num_prgs, 1);
        EXPECT_FALSE(chunks.at(0).bfw.has_dynamic_source());
    }
}

TEST(FindContiguousPrbChunksUl, ClearsPreviousOutput) {
    auto pdu = create_pusch_pdu_from_config({10, 20, 2, 12});
    const std::vector<scf_fapi_pusch_pdu_t> pdus = {pdu};
    const auto buffer = create_ul_tti_request_with_multiple_pusch(pdus);
    const gsl_lite::not_null<const scf_fapi_ul_tti_req_t *> request{
            aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data())};

    std::vector<aerial::oran::PrbChunk> chunks{};
    reserve_test_chunks(chunks);
    aerial::oran::PrbChunk dummy{};
    dummy.rb_start = 999;
    chunks.push_back(dummy);
    chunks.push_back(dummy);
    EXPECT_EQ(chunks.size(), 2U);

    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_ul(
            *request,
            body_len,
            aerial::oran::OranCPlaneConfig{},
            aerial::oran::PrachConfig{},
            chunks);

    ASSERT_FALSE(ec) << "Error: " << ec.message();
    ASSERT_EQ(chunks.size(), 1U);
    EXPECT_EQ(chunks.at(0).rb_start, 10);
    EXPECT_EQ(chunks.at(0).bfw.static_prg_size, aerial::oran::MAX_PRBS_FR1_100MHZ);
    EXPECT_EQ(chunks.at(0).bfw.static_num_prgs, 1);
}

TEST(FindContiguousPrbChunksUl, ManyPdus) {
    std::vector<scf_fapi_pusch_pdu_t> pdus;
    for (std::size_t i = 0; i < 50; ++i) {
        auto pdu = create_basic_pusch_pdu();
        pdu.rb_start = static_cast<std::uint16_t>(i * 5);
        pdu.rb_size = 5;
        pdu.start_symbol_index = 2;
        pdu.num_of_symbols = 12;
        pdus.push_back(pdu);
    }

    const auto buffer = create_ul_tti_request_with_multiple_pusch(pdus);
    const gsl_lite::not_null<const scf_fapi_ul_tti_req_t *> request{
            aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data())};

    std::vector<aerial::oran::PrbChunk> chunks{};
    reserve_test_chunks(chunks);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_ul(
            *request,
            body_len,
            aerial::oran::OranCPlaneConfig{},
            aerial::oran::PrachConfig{},
            chunks);

    ASSERT_FALSE(ec) << "Error: " << ec.message();
    ASSERT_EQ(chunks.size(), 1U);
    EXPECT_EQ(chunks.at(0).rb_start, 0);
    EXPECT_EQ(chunks.at(0).rb_size, 250);
}

TEST(FindContiguousPrbChunksUl, PayloadBoundsChecking) {
    auto pdu = create_pusch_pdu_from_config({10, 20, 2, 12});
    const std::vector<scf_fapi_pusch_pdu_t> pdus = {pdu};
    const auto buffer = create_ul_tti_request_with_multiple_pusch(pdus);
    const gsl_lite::not_null<const scf_fapi_ul_tti_req_t *> request{
            aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data())};

    {
        std::vector<aerial::oran::PrbChunk> chunks;
        reserve_test_chunks(chunks);
        const std::size_t invalid_payload_size = 2;
        const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_ul(
                *request,
                invalid_payload_size,
                aerial::oran::OranCPlaneConfig{},
                aerial::oran::PrachConfig{},
                chunks);
        EXPECT_TRUE(ec);
        EXPECT_EQ(ec, aerial::oran::OranErrc::PduPayloadOutOfBounds);
    }

    {
        std::vector<aerial::oran::PrbChunk> chunks;
        reserve_test_chunks(chunks);
        const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
        const std::size_t bf_header_truncated_body_len = body_len - 1;
        const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_ul(
                *request,
                bf_header_truncated_body_len,
                aerial::oran::OranCPlaneConfig{},
                aerial::oran::PrachConfig{},
                chunks);
        EXPECT_TRUE(ec);
        EXPECT_EQ(ec, aerial::oran::OranErrc::PduPayloadOutOfBounds);
    }

    {
        std::vector<aerial::oran::PrbChunk> chunks;
        reserve_test_chunks(chunks);
        const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
        const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_ul(
                *request,
                body_len,
                aerial::oran::OranCPlaneConfig{},
                aerial::oran::PrachConfig{},
                chunks);
        ASSERT_FALSE(ec) << "Error: " << ec.message();
        EXPECT_EQ(chunks.size(), 1U);
    }
}

// ============================================================================
// PUSCH RA Type 1 (Contiguous Allocation) Tests
// ============================================================================

TEST(FindContiguousPrbChunksUl, PuschIgnoresBitmapAndUsesContiguousAllocation) {
    // PUSCH always uses RA Type 1 (contiguous rb_start/rb_size) — bitmap is ignored.
    std::vector<scf_fapi_pusch_pdu_t> pdus;

    // PDU with resource_alloc=1: contiguous at PRBs 0-49
    auto pusch_type1 = create_basic_pusch_pdu();
    pusch_type1.resource_alloc = 1;
    pusch_type1.rb_start = 0;
    pusch_type1.rb_size = 50;
    pusch_type1.start_symbol_index = 0;
    pusch_type1.num_of_symbols = 14;
    pdus.push_back(pusch_type1);

    // Type 0: bitmap with PRBs 96-99 and 104-107 (gap in middle) — bitmap must be ignored
    auto pusch_type0 = create_basic_pusch_pdu();
    pusch_type0.resource_alloc = 0;
    pusch_type0.rb_start = 60;
    pusch_type0.rb_size = 40;
    pusch_type0.start_symbol_index = 0;
    pusch_type0.num_of_symbols = 14;
    std::memset(&pusch_type0.rb_bitmap[0], 0, sizeof(pusch_type0.rb_bitmap));
    // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-constant-array-index)
    pusch_type0.rb_bitmap[12] = 0x0F; // PRBs 96-99
    // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-constant-array-index)
    pusch_type0.rb_bitmap[13] = 0x0F; // PRBs 104-107
    pdus.push_back(pusch_type0);

    const auto buffer = create_ul_tti_request_with_multiple_pusch(pdus);
    const gsl_lite::not_null<const scf_fapi_ul_tti_req_t *> request{
            aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data())};

    std::vector<aerial::oran::PrbChunk> chunks{};
    reserve_test_chunks(chunks);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_ul(
            *request,
            body_len,
            aerial::oran::OranCPlaneConfig{},
            aerial::oran::PrachConfig{},
            chunks);

    ASSERT_FALSE(ec) << "Error: " << ec.message();
    // Both PDUs produce contiguous allocations from rb_start/rb_size
    ASSERT_EQ(chunks.size(), 2U);
    EXPECT_EQ(chunks.at(0).rb_start, 0U);
    EXPECT_EQ(chunks.at(0).rb_size, 50U);
    EXPECT_EQ(chunks.at(1).rb_start, 60U);
    EXPECT_EQ(chunks.at(1).rb_size, 40U);
}

TEST(FindContiguousPrbChunksUl, PuschRaType0FieldIgnored_UsesContiguous) {
    // PUSCH forces RA Type 1 — resource_alloc=0 with empty bitmap still uses rb_start/rb_size
    auto pusch_pdu = create_basic_pusch_pdu();
    pusch_pdu.resource_alloc = 0;
    pusch_pdu.rb_start = 10;
    pusch_pdu.rb_size = 50;
    std::memset(&pusch_pdu.rb_bitmap[0], 0, sizeof(pusch_pdu.rb_bitmap));

    const std::vector<scf_fapi_pusch_pdu_t> pdus = {pusch_pdu};
    const auto buffer = create_ul_tti_request_with_multiple_pusch(pdus);
    const gsl_lite::not_null<const scf_fapi_ul_tti_req_t *> request{
            aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data())};

    std::vector<aerial::oran::PrbChunk> chunks{};
    reserve_test_chunks(chunks);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_ul(
            *request,
            body_len,
            aerial::oran::OranCPlaneConfig{},
            aerial::oran::PrachConfig{},
            chunks);

    ASSERT_FALSE(ec) << "Error: " << ec.message();
    ASSERT_EQ(chunks.size(), 1U);
    EXPECT_EQ(chunks.at(0).rb_start, 10U);
    EXPECT_EQ(chunks.at(0).rb_size, 50U);
}

// ============================================================================
// PUCCH Allocation Tests
// ============================================================================

TEST(FindContiguousPrbChunksUl, PucchAllocation) {
    struct ExpectedPucchChunk final {
        std::uint16_t rb_start{};
        std::uint16_t rb_size{};
        std::uint8_t start_symbol{};
        std::uint8_t num_symbols{};
        std::optional<std::uint64_t> port_mask;
        std::optional<aerial::oran::BeamMapping> beam_mapping;
    };

    struct PucchTestCase final {
        std::string_view description;
        std::vector<PucchPduConfig> pdu_configs;
        bool bf_enabled{};
        aerial::oran::MimoMode mimo_mode{aerial::oran::MimoMode::Regular};
        aerial::oran::RuSectionMode section_mode{aerial::oran::RuSectionMode::MultiSection};
        std::vector<ExpectedPucchChunk> expected_chunks;
    };

    const auto make_code_domain_pdus = [] {
        std::vector<PucchPduConfig> configs;
        configs.reserve(12);
        for (std::size_t i = 0; i < 12; ++i) {
            const auto beam_base = static_cast<std::uint16_t>(100 + 4 * i);
            configs.push_back(PucchPduConfig{
                    .bwp_start = 0,
                    .prb_start = 10,
                    .prb_size = 1,
                    .start_symbol = 0,
                    .num_symbols = 12,
                    .rnti = static_cast<std::uint16_t>(0x1200 + i),
                    .format_type = 1,
                    .initial_cyclic_shift = static_cast<std::uint16_t>(i),
                    .time_domain_occ_idx = 0,
                    .dig_bf_interfaces = 4,
                    .beam_ids = make_beam_mapping(
                            beam_base,
                            static_cast<std::uint16_t>(beam_base + 1),
                            static_cast<std::uint16_t>(beam_base + 2),
                            static_cast<std::uint16_t>(beam_base + 3)),
            });
        }
        return configs;
    };

    const std::vector<PucchTestCase> test_cases = {
            {
                    .description = "no_hopping_single_prb",
                    .pdu_configs = {PucchPduConfig{
                            .bwp_start = 0,
                            .prb_start = 10,
                            .prb_size = 1,
                            .start_symbol = 0,
                            .num_symbols = 14,
                            .freq_hop_flag = 0,
                            .second_hop_prb = 0,
                    }},
                    .expected_chunks =
                            {{.rb_start = 10,
                              .rb_size = 1,
                              .start_symbol = 0,
                              .num_symbols = 14,
                              .port_mask = std::nullopt,
                              .beam_mapping = std::nullopt}},
            },
            {
                    .description = "hopping_14_symbols",
                    .pdu_configs = {PucchPduConfig{
                            .bwp_start = 0,
                            .prb_start = 10,
                            .prb_size = 1,
                            .start_symbol = 0,
                            .num_symbols = 14,
                            .freq_hop_flag = 1,
                            .second_hop_prb = 50,
                    }},
                    .expected_chunks =
                            {{.rb_start = 10,
                              .rb_size = 1,
                              .start_symbol = 0,
                              .num_symbols = 7,
                              .port_mask = std::nullopt,
                              .beam_mapping = std::nullopt},
                             {.rb_start = 50,
                              .rb_size = 1,
                              .start_symbol = 7,
                              .num_symbols = 7,
                              .port_mask = std::nullopt,
                              .beam_mapping = std::nullopt}},
            },
            {
                    .description = "hopping_4_symbols",
                    .pdu_configs = {PucchPduConfig{
                            .bwp_start = 0,
                            .prb_start = 10,
                            .prb_size = 1,
                            .start_symbol = 0,
                            .num_symbols = 4,
                            .freq_hop_flag = 1,
                            .second_hop_prb = 50,
                    }},
                    .expected_chunks =
                            {{.rb_start = 10,
                              .rb_size = 1,
                              .start_symbol = 0,
                              .num_symbols = 2,
                              .port_mask = std::nullopt,
                              .beam_mapping = std::nullopt},
                             {.rb_start = 50,
                              .rb_size = 1,
                              .start_symbol = 2,
                              .num_symbols = 2,
                              .port_mask = std::nullopt,
                              .beam_mapping = std::nullopt}},
            },
            {
                    .description = "bwp_offset",
                    .pdu_configs = {PucchPduConfig{
                            .bwp_start = 100,
                            .prb_start = 10,
                            .prb_size = 4,
                            .start_symbol = 2,
                            .num_symbols = 10,
                            .freq_hop_flag = 0,
                            .second_hop_prb = 0,
                    }},
                    .expected_chunks =
                            {{.rb_start = 110,
                              .rb_size = 4,
                              .start_symbol = 2,
                              .num_symbols = 10,
                              .port_mask = std::nullopt,
                              .beam_mapping = std::nullopt}},
            },
            {
                    .description = "bwp_offset_with_hopping",
                    .pdu_configs = {PucchPduConfig{
                            .bwp_start = 50,
                            .prb_start = 5,
                            .prb_size = 2,
                            .start_symbol = 0,
                            .num_symbols = 10,
                            .freq_hop_flag = 1,
                            .second_hop_prb = 20,
                    }},
                    .expected_chunks =
                            {{.rb_start = 55,
                              .rb_size = 2,
                              .start_symbol = 0,
                              .num_symbols = 5,
                              .port_mask = std::nullopt,
                              .beam_mapping = std::nullopt},
                             {.rb_start = 70,
                              .rb_size = 2,
                              .start_symbol = 5,
                              .num_symbols = 5,
                              .port_mask = std::nullopt,
                              .beam_mapping = std::nullopt}},
            },
            {
                    .description = "code_domain_pdus_coalesce_by_physical_resource",
                    .pdu_configs = make_code_domain_pdus(),
                    .bf_enabled = true,
                    .mimo_mode = aerial::oran::MimoMode::MassiveMimo,
                    .expected_chunks =
                            {{.rb_start = 10,
                              .rb_size = 1,
                              .start_symbol = 0,
                              .num_symbols = 12,
                              .port_mask = 0xFU,
                              .beam_mapping = make_beam_mapping(100, 101, 102, 103)}},
            },
            {
                    .description = "different_symbol_resources_do_not_coalesce",
                    .pdu_configs =
                            {PucchPduConfig{
                                     .bwp_start = 0,
                                     .prb_start = 10,
                                     .prb_size = 1,
                                     .start_symbol = 0,
                                     .num_symbols = 4,
                                     .rnti = 0x1200,
                                     .format_type = 1,
                                     .initial_cyclic_shift = 0,
                                     .dig_bf_interfaces = 4,
                                     .beam_ids = make_beam_mapping(100, 101, 102, 103),
                             },
                             PucchPduConfig{
                                     .bwp_start = 0,
                                     .prb_start = 10,
                                     .prb_size = 1,
                                     .start_symbol = 4,
                                     .num_symbols = 4,
                                     .rnti = 0x1201,
                                     .format_type = 1,
                                     .initial_cyclic_shift = 1,
                                     .dig_bf_interfaces = 4,
                                     .beam_ids = make_beam_mapping(104, 105, 106, 107),
                             }},
                    .bf_enabled = true,
                    .mimo_mode = aerial::oran::MimoMode::MassiveMimo,
                    .expected_chunks =
                            {{.rb_start = 10,
                              .rb_size = 1,
                              .start_symbol = 0,
                              .num_symbols = 4,
                              .port_mask = 0xFU,
                              .beam_mapping = make_beam_mapping(100, 101, 102, 103)},
                             {.rb_start = 10,
                              .rb_size = 1,
                              .start_symbol = 4,
                              .num_symbols = 4,
                              .port_mask = 0xFU,
                              .beam_mapping = make_beam_mapping(104, 105, 106, 107)}},
            },
            {
                    .description = "different_port_masks_do_not_coalesce",
                    .pdu_configs =
                            {PucchPduConfig{
                                     .bwp_start = 0,
                                     .prb_start = 10,
                                     .prb_size = 1,
                                     .start_symbol = 0,
                                     .num_symbols = 12,
                                     .rnti = 0x1200,
                                     .format_type = 1,
                                     .initial_cyclic_shift = 0,
                                     .dig_bf_interfaces = 1,
                                     .beam_ids = make_beam_mapping(100, 101, 102, 103),
                             },
                             PucchPduConfig{
                                     .bwp_start = 0,
                                     .prb_start = 10,
                                     .prb_size = 1,
                                     .start_symbol = 0,
                                     .num_symbols = 12,
                                     .rnti = 0x1201,
                                     .format_type = 1,
                                     .initial_cyclic_shift = 1,
                                     .dig_bf_interfaces = 2,
                                     .beam_ids = make_beam_mapping(104, 105, 106, 107),
                             }},
                    .bf_enabled = true,
                    .mimo_mode = aerial::oran::MimoMode::MassiveMimo,
                    .expected_chunks =
                            {{.rb_start = 10,
                              .rb_size = 1,
                              .start_symbol = 0,
                              .num_symbols = 12,
                              .port_mask = 0x1U,
                              .beam_mapping = make_beam_mapping(100, 100, 100, 100)},
                             {.rb_start = 10,
                              .rb_size = 1,
                              .start_symbol = 0,
                              .num_symbols = 12,
                              .port_mask = 0x3U,
                              .beam_mapping = make_beam_mapping(104, 105, 104, 105)}},
            },
    };

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.description);

        const auto buffer = create_ul_tti_request_with_pucch(
                std::span<const PucchPduConfig>{tc.pdu_configs.data(), tc.pdu_configs.size()});
        const gsl_lite::not_null<const scf_fapi_ul_tti_req_t *> request{
                aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data())};

        auto config = make_ul_test_config(4);
        config.port_mask_config.bf_enabled = tc.bf_enabled;
        config.port_mask_config.mimo_mode = tc.mimo_mode;
        config.ru_config.section_mode = tc.section_mode;

        std::vector<aerial::oran::PrbChunk> chunks{};
        reserve_test_chunks(chunks);
        const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
        const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_ul(
                *request, body_len, config, aerial::oran::PrachConfig{}, chunks);

        ASSERT_FALSE(ec) << "Error: " << ec.message();
        ASSERT_EQ(chunks.size(), tc.expected_chunks.size());

        for (std::size_t i = 0; i < tc.expected_chunks.size(); ++i) {
            SCOPED_TRACE(i);
            const auto &expected = tc.expected_chunks.at(i);
            const auto &chunk = chunks.at(i);
            EXPECT_EQ(chunk.channel_type, aerial::oran::ChannelType::Pucch);
            EXPECT_EQ(chunk.rb_start, expected.rb_start);
            EXPECT_EQ(chunk.rb_size, expected.rb_size);
            EXPECT_EQ(chunk.start_symbol_index, expected.start_symbol);
            EXPECT_EQ(chunk.num_of_symbols, expected.num_symbols);
            if (expected.port_mask.has_value()) {
                EXPECT_EQ(chunk.port_mask, expected.port_mask.value());
            }
            if (expected.beam_mapping.has_value()) {
                EXPECT_EQ(chunk.beam_mapping, expected.beam_mapping.value());
            }
        }
    }
}

// ============================================================================
// SRS Allocation Tests
// ============================================================================

TEST(FindContiguousPrbChunksUl, SrsAllocation) {
    struct SrsTestCase final {
        std::string_view description;
        std::uint8_t config_index{};
        std::uint8_t bandwidth_index{};
        std::uint16_t expected_rb_size{};
    };

    const std::vector<SrsTestCase> test_cases = {
            {"C0B0_4PRBs", 0, 0, 4},
            {"C9B0_32PRBs", 9, 0, 32},
            {"C63B0_272PRBs", 63, 0, 272},
            {"C0B1_4PRBs", 0, 1, 4},
    };

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.description);

        const SrsPduConfig pdu_cfg{
                .bwp_start = 0,
                .config_index = tc.config_index,
                .bandwidth_index = tc.bandwidth_index,
                .frequency_position = 0,
                .frequency_shift = 0,
                .time_start_position = 13,
                .num_symbols_idx = 0, // FAPI index: 0 → 1 symbol
                .frequency_hopping = 0,
        };
        const auto srs_pdu = create_srs_pdu(pdu_cfg);

        MixedPduRequestConfig req_cfg{};
        req_cfg.srs_pdus.push_back(srs_pdu);

        const auto buffer = create_ul_tti_request_mixed(req_cfg);
        const gsl_lite::not_null<const scf_fapi_ul_tti_req_t *> request{
                aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data())};

        std::vector<aerial::oran::PrbChunk> chunks{};
        reserve_test_chunks(chunks);
        const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
        const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_ul(
                *request,
                body_len,
                aerial::oran::OranCPlaneConfig{},
                aerial::oran::PrachConfig{},
                chunks);

        ASSERT_FALSE(ec) << "Error: " << ec.message();
        ASSERT_EQ(chunks.size(), 1U);

        EXPECT_EQ(chunks.at(0).rb_size, tc.expected_rb_size);
        EXPECT_EQ(chunks.at(0).channel_type, aerial::oran::ChannelType::Srs);
        EXPECT_EQ(chunks.at(0).start_symbol_index, 13);
        EXPECT_EQ(chunks.at(0).num_of_symbols, 1);
        // SRS has no BF struct — bfw should be default
        EXPECT_EQ(chunks.at(0).bfw, aerial::oran::PrbChunk::BfwChunkState{});
    }
}

TEST(FindContiguousPrbChunksUl, DisabledSrsOnlyYieldsZeroChunks) {
    MixedPduRequestConfig req_cfg{};
    req_cfg.srs_pdus.push_back(create_srs_pdu(SrsPduConfig{
            .config_index = 0,
            .bandwidth_index = 0,
            .time_start_position = 13,
    }));
    const auto buffer = create_ul_tti_request_mixed(req_cfg);
    const gsl_lite::not_null<const scf_fapi_ul_tti_req_t *> request{
            aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data())};

    std::vector<aerial::oran::PrbChunk> chunks{};
    reserve_test_chunks(chunks);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    aerial::oran::OranCPlaneConfig config{};
    config.enable_srs = false;
    const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_ul(
            *request, body_len, config, aerial::oran::PrachConfig{}, chunks);

    ASSERT_FALSE(ec) << "Error: " << ec.message();
    EXPECT_EQ(chunks.size(), 0U);
}

#ifndef SCF_FAPI_10_04_SRS
TEST(FindContiguousPrbChunksUl, NoSrsExtensionSingleSectionBypassesSrs) {
    MixedPduRequestConfig req_cfg{};
    req_cfg.srs_pdus.push_back(create_srs_pdu(SrsPduConfig{
            .config_index = 0,
            .bandwidth_index = 0,
            .time_start_position = 13,
    }));
    const auto buffer = create_ul_tti_request_mixed(req_cfg);
    const gsl_lite::not_null<const scf_fapi_ul_tti_req_t *> request{
            aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data())};

    std::vector<aerial::oran::PrbChunk> chunks{};
    reserve_test_chunks(chunks);
    aerial::oran::OranCPlaneConfig config{};
    config.enable_srs = true;
    config.ru_config.section_mode = aerial::oran::RuSectionMode::SingleSection;
    const auto ec = aerial::oran::find_contiguous_prb_chunks_ul(
            *request,
            buffer.size() - sizeof(scf_fapi_body_header_t),
            config,
            aerial::oran::PrachConfig{},
            chunks);

    ASSERT_FALSE(ec) << "Error: " << ec.message();
    EXPECT_TRUE(chunks.empty());
}

TEST(FindContiguousPrbChunksUl, NoSrsExtensionSingleSectionKeepsPuschBesideSrs) {
    MixedPduRequestConfig req_cfg{};
    req_cfg.pusch_pdus.push_back(create_basic_pusch_pdu());
    req_cfg.srs_pdus.push_back(create_srs_pdu(SrsPduConfig{
            .config_index = 0,
            .bandwidth_index = 0,
            .time_start_position = 13,
    }));
    const auto buffer = create_ul_tti_request_mixed(req_cfg);
    const gsl_lite::not_null<const scf_fapi_ul_tti_req_t *> request{
            aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data())};

    std::vector<aerial::oran::PrbChunk> chunks{};
    reserve_test_chunks(chunks);
    aerial::oran::OranCPlaneConfig config{};
    config.enable_srs = true;
    config.ru_config.section_mode = aerial::oran::RuSectionMode::SingleSection;
    const auto ec = aerial::oran::find_contiguous_prb_chunks_ul(
            *request,
            buffer.size() - sizeof(scf_fapi_body_header_t),
            config,
            aerial::oran::PrachConfig{},
            chunks);

    ASSERT_FALSE(ec) << "Error: " << ec.message();
    ASSERT_EQ(chunks.size(), 1U);
    EXPECT_EQ(chunks.front().channel_type, aerial::oran::ChannelType::Pusch);
}
#endif

TEST(FindContiguousPrbChunksUl, DisabledUndersizedSrsDoesNotFailValidation) {
    constexpr std::size_t PDU_HEADER_BYTES = 2U * sizeof(std::uint16_t);
    constexpr auto CONFIG_BYTES = static_cast<std::uint16_t>(sizeof(scf_fapi_srs_pdu_t) - 1U);
    constexpr auto SRS_PDU_SIZE = static_cast<std::uint16_t>(PDU_HEADER_BYTES + CONFIG_BYTES);
    const std::size_t total = sizeof(scf_fapi_ul_tti_req_t) + SRS_PDU_SIZE;
    std::vector<std::uint8_t> buffer(total, 0);
    const gsl_lite::not_null<scf_fapi_ul_tti_req_t *> req{
            aerial::casts::assume_cast<scf_fapi_ul_tti_req_t>(buffer.data())};
    set_ul_tti_pdu_counts(*req, 1, 0, 0, 0, 1);
    // memcpy destination is the FAPI flexible-array payload member.
    // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-array-to-pointer-decay,hicpp-no-array-decay)
    auto *payload = req->payload;
    const auto pdu_type = static_cast<std::uint16_t>(UL_TTI_PDU_TYPE_SRS);
    std::memcpy(payload, &pdu_type, sizeof(pdu_type));
    std::memcpy(
            std::next(payload, static_cast<std::ptrdiff_t>(sizeof(pdu_type))),
            &SRS_PDU_SIZE,
            sizeof(SRS_PDU_SIZE));

    std::vector<aerial::oran::PrbChunk> chunks{};
    reserve_test_chunks(chunks);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    aerial::oran::OranCPlaneConfig disabled{};
    disabled.enable_srs = false;
    const std::error_code disabled_ec = aerial::oran::find_contiguous_prb_chunks_ul(
            *req, body_len, disabled, aerial::oran::PrachConfig{}, chunks);
    ASSERT_FALSE(disabled_ec) << "Error: " << disabled_ec.message();
    EXPECT_EQ(chunks.size(), 0U);

#ifndef SCF_FAPI_10_04_SRS
    aerial::oran::OranCPlaneConfig single_section{};
    single_section.enable_srs = true;
    single_section.ru_config.section_mode = aerial::oran::RuSectionMode::SingleSection;
    const auto single_section_ec = aerial::oran::find_contiguous_prb_chunks_ul(
            *req, body_len, single_section, aerial::oran::PrachConfig{}, chunks);
    ASSERT_FALSE(single_section_ec) << "Error: " << single_section_ec.message();
    EXPECT_TRUE(chunks.empty());
#endif

    aerial::oran::OranCPlaneConfig enabled{};
    enabled.enable_srs = true;
    enabled.ru_config.section_mode = aerial::oran::RuSectionMode::MultiSection;
    const std::error_code enabled_ec = aerial::oran::find_contiguous_prb_chunks_ul(
            *req, body_len, enabled, aerial::oran::PrachConfig{}, chunks);
    EXPECT_EQ(enabled_ec, aerial::oran::OranErrc::PduPayloadOutOfBounds);
}

TEST(FindContiguousPrbChunksUl, DisabledSrsPduSizeBelowHeaderIsRejected) {
    constexpr std::size_t PDU_HEADER_BYTES = 2U * sizeof(std::uint16_t);
    const std::array<std::uint16_t, 4> too_small{0, 1, 2, 3};

    for (const auto pdu_size : too_small) {
        SCOPED_TRACE(pdu_size);
        const std::size_t total = sizeof(scf_fapi_ul_tti_req_t) + PDU_HEADER_BYTES;
        std::vector<std::uint8_t> buffer(total, 0);
        const gsl_lite::not_null<scf_fapi_ul_tti_req_t *> req{
                aerial::casts::assume_cast<scf_fapi_ul_tti_req_t>(buffer.data())};
        set_ul_tti_pdu_counts(*req, 1, 0, 0, 0, 1);
        // memcpy destination is the FAPI flexible-array payload member.
        // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-array-to-pointer-decay,hicpp-no-array-decay)
        auto *payload = req->payload;
        const auto pdu_type = static_cast<std::uint16_t>(UL_TTI_PDU_TYPE_SRS);
        std::memcpy(payload, &pdu_type, sizeof(pdu_type));
        std::memcpy(
                std::next(payload, static_cast<std::ptrdiff_t>(sizeof(pdu_type))),
                &pdu_size,
                sizeof(pdu_size));

        std::vector<aerial::oran::PrbChunk> chunks{};
        reserve_test_chunks(chunks);
        const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
        aerial::oran::OranCPlaneConfig config{};
        config.enable_srs = false;
        const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_ul(
                *req, body_len, config, aerial::oran::PrachConfig{}, chunks);
        EXPECT_EQ(ec, aerial::oran::OranErrc::PduPayloadOutOfBounds);
        EXPECT_TRUE(chunks.empty());
    }
}

TEST(FindContiguousPrbChunksUl, DisabledSrsShortHeaderDoesNotDropLaterPuschSilently) {
    constexpr std::size_t PDU_HEADER_BYTES = 2U * sizeof(std::uint16_t);
    constexpr auto SHORT_SRS_SIZE = static_cast<std::uint16_t>(2);
    const auto pusch = create_basic_pusch_pdu();
    const auto pusch_pdu_size = static_cast<std::uint16_t>(PDU_HEADER_BYTES + sizeof(pusch));
    const std::size_t total = sizeof(scf_fapi_ul_tti_req_t) + PDU_HEADER_BYTES + pusch_pdu_size;
    std::vector<std::uint8_t> buffer(total, 0);
    const gsl_lite::not_null<scf_fapi_ul_tti_req_t *> req{
            aerial::casts::assume_cast<scf_fapi_ul_tti_req_t>(buffer.data())};
    set_ul_tti_pdu_counts(*req, 2, 0, 1, 0, 1);
    // memcpy destination is the FAPI flexible-array payload member.
    // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-array-to-pointer-decay,hicpp-no-array-decay)
    auto *payload = req->payload;
    const auto srs_type = static_cast<std::uint16_t>(UL_TTI_PDU_TYPE_SRS);
    std::memcpy(payload, &srs_type, sizeof(srs_type));
    std::memcpy(
            std::next(payload, static_cast<std::ptrdiff_t>(sizeof(srs_type))),
            &SHORT_SRS_SIZE,
            sizeof(SHORT_SRS_SIZE));
    auto *pusch_at = std::next(payload, static_cast<std::ptrdiff_t>(PDU_HEADER_BYTES));
    const auto pusch_type = static_cast<std::uint16_t>(UL_TTI_PDU_TYPE_PUSCH);
    std::memcpy(pusch_at, &pusch_type, sizeof(pusch_type));
    std::memcpy(
            std::next(pusch_at, static_cast<std::ptrdiff_t>(sizeof(pusch_type))),
            &pusch_pdu_size,
            sizeof(pusch_pdu_size));
    std::memcpy(
            std::next(pusch_at, static_cast<std::ptrdiff_t>(PDU_HEADER_BYTES)),
            &pusch,
            sizeof(pusch));

    std::vector<aerial::oran::PrbChunk> chunks{};
    reserve_test_chunks(chunks);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    aerial::oran::OranCPlaneConfig config{};
    config.enable_srs = false;
    const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_ul(
            *req, body_len, config, aerial::oran::PrachConfig{}, chunks);
    EXPECT_EQ(ec, aerial::oran::OranErrc::PduPayloadOutOfBounds);
}

TEST(FindContiguousPrbChunksUl, DisabledSrsMixedWithPuschAndPrachKeepsOthers) {
    MixedPduRequestConfig req_cfg{};
    req_cfg.pusch_pdus.push_back(create_basic_pusch_pdu());
    req_cfg.srs_pdus.push_back(create_srs_pdu(SrsPduConfig{
            .config_index = 0,
            .bandwidth_index = 0,
            .time_start_position = 13,
    }));
    req_cfg.prach_pdus.push_back(create_prach_pdu(PrachPduConfig{
            .prach_format = 0,
            .num_ra = 0,
            .prach_start_symbol = 0,
            .num_prach_ocas = 1,
    }));
    const auto buffer = create_ul_tti_request_mixed(req_cfg);
    const gsl_lite::not_null<const scf_fapi_ul_tti_req_t *> request{
            aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data())};

    std::vector<aerial::oran::PrbChunk> chunks{};
    reserve_test_chunks(chunks);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    aerial::oran::OranCPlaneConfig config{};
    config.enable_srs = false;
    auto prach_config = create_test_prach_config(PrachConfigParams{.mu = 0});
    const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_ul(
            *request, body_len, config, prach_config, chunks);

    ASSERT_FALSE(ec) << "Error: " << ec.message();
    ASSERT_EQ(chunks.size(), 2U);
    // sort_and_merge_prb_chunks reorders by RB/symbol; assert types, not PDU order.
    const auto has_type = [&chunks](aerial::oran::ChannelType type) {
        return std::any_of(
                chunks.begin(), chunks.end(), [type](const aerial::oran::PrbChunk &chunk) {
                    return chunk.channel_type == type;
                });
    };
    EXPECT_TRUE(has_type(aerial::oran::ChannelType::Pusch));
    EXPECT_TRUE(has_type(aerial::oran::ChannelType::Prach));
    EXPECT_FALSE(has_type(aerial::oran::ChannelType::Srs));
}

TEST(FindContiguousPrbChunksUl, EnabledSrsStillProducesSrsChunks) {
    MixedPduRequestConfig req_cfg{};
    req_cfg.srs_pdus.push_back(create_srs_pdu(SrsPduConfig{
            .config_index = 0,
            .bandwidth_index = 0,
            .time_start_position = 13,
    }));
    const auto buffer = create_ul_tti_request_mixed(req_cfg);
    const gsl_lite::not_null<const scf_fapi_ul_tti_req_t *> request{
            aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data())};

    std::vector<aerial::oran::PrbChunk> chunks{};
    reserve_test_chunks(chunks);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    aerial::oran::OranCPlaneConfig config{};
    config.enable_srs = true;
    config.ru_config.section_mode = aerial::oran::RuSectionMode::MultiSection;
    const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_ul(
            *request, body_len, config, aerial::oran::PrachConfig{}, chunks);

    ASSERT_FALSE(ec) << "Error: " << ec.message();
    ASSERT_EQ(chunks.size(), 1U);
    EXPECT_EQ(chunks.at(0).channel_type, aerial::oran::ChannelType::Srs);
}

TEST(FindContiguousPrbChunksUl, SrsWithBwpOffset) {
    const SrsPduConfig pdu_cfg{
            .bwp_start = 100,
            .config_index = 0,
            .bandwidth_index = 0,
            .frequency_position = 0,
            .frequency_shift = 0,
            .time_start_position = 12,
            .num_symbols_idx = 1, // FAPI index: 1 → 2 symbols
            .frequency_hopping = 0,
    };
    const auto srs_pdu = create_srs_pdu(pdu_cfg);

    MixedPduRequestConfig req_cfg{};
    req_cfg.srs_pdus.push_back(srs_pdu);

    const auto buffer = create_ul_tti_request_mixed(req_cfg);
    const gsl_lite::not_null<const scf_fapi_ul_tti_req_t *> request{
            aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data())};

    std::vector<aerial::oran::PrbChunk> chunks{};
    reserve_test_chunks(chunks);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_ul(
            *request,
            body_len,
            aerial::oran::OranCPlaneConfig{},
            aerial::oran::PrachConfig{},
            chunks);

    ASSERT_FALSE(ec) << "Error: " << ec.message();
    ASSERT_EQ(chunks.size(), 2U);

    // C_SRS=0 B_SRS=0: m_SRS=4, N_b=1. BWP offset is added to rb_start.
    // Multi-symbol SRS expands to one 1-symbol chunk per OFDM symbol.
    EXPECT_EQ(chunks.at(0).rb_start, 100);
    EXPECT_EQ(chunks.at(0).rb_size, 4);
    EXPECT_EQ(chunks.at(0).start_symbol_index, 12);
    EXPECT_EQ(chunks.at(0).num_of_symbols, 1);
    EXPECT_EQ(chunks.at(1).rb_start, 100);
    EXPECT_EQ(chunks.at(1).rb_size, 4);
    EXPECT_EQ(chunks.at(1).start_symbol_index, 13);
    EXPECT_EQ(chunks.at(1).num_of_symbols, 1);
}

TEST(FindContiguousPrbChunksUl, SrsFourSymbolsExpandsPerSymbol) {
    const SrsPduConfig pdu_cfg{
            .bwp_start = 0,
            .config_index = 63,
            .bandwidth_index = 0,
            .frequency_position = 0,
            .frequency_shift = 0,
            .time_start_position = 10,
            .num_symbols_idx = 2, // FAPI index: 2 → 4 symbols
            .frequency_hopping = 0,
    };
    MixedPduRequestConfig req_cfg{};
    req_cfg.srs_pdus.push_back(create_srs_pdu(pdu_cfg));

    const auto buffer = create_ul_tti_request_mixed(req_cfg);
    const gsl_lite::not_null<const scf_fapi_ul_tti_req_t *> request{
            aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data())};

    std::vector<aerial::oran::PrbChunk> chunks{};
    reserve_test_chunks(chunks);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_ul(
            *request,
            body_len,
            aerial::oran::OranCPlaneConfig{},
            aerial::oran::PrachConfig{},
            chunks);

    ASSERT_FALSE(ec) << "Error: " << ec.message();
    ASSERT_EQ(chunks.size(), 4U);
    for (std::uint8_t i = 0; i < 4; ++i) {
        SCOPED_TRACE(static_cast<int>(i));
        EXPECT_EQ(chunks.at(i).channel_type, aerial::oran::ChannelType::Srs);
        EXPECT_EQ(chunks.at(i).start_symbol_index, static_cast<std::uint8_t>(10 + i));
        EXPECT_EQ(chunks.at(i).num_of_symbols, 1);
        EXPECT_EQ(chunks.at(i).rb_size, 272);
    }
}

TEST(FindContiguousPrbChunksUl, SrsFrequencyHoppingUsesPerSymbolHopIndex) {
    // C_SRS=9 B_SRS=1 b_hop=0: F_b applies at b=1. Aperiodic => n_SRS = hop_idx.
    // 4 symbols, rep=1: hop 0/1/2/3 -> rb_start 0, 16, 0, 16.
    const SrsPduConfig pdu_cfg{
            .bwp_start = 0,
            .config_index = 9,
            .bandwidth_index = 1,
            .frequency_position = 0,
            .frequency_shift = 0,
            .time_start_position = 10,
            .num_symbols_idx = 2, // FAPI index: 2 → 4 symbols
            .num_repetitions_idx = 0,
            .frequency_hopping = 0,
            .resource_type = 0,
    };
    MixedPduRequestConfig req_cfg{};
    req_cfg.srs_pdus.push_back(create_srs_pdu(pdu_cfg));

    const auto buffer = create_ul_tti_request_mixed(req_cfg);
    const gsl_lite::not_null<const scf_fapi_ul_tti_req_t *> request{
            aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data())};

    std::vector<aerial::oran::PrbChunk> chunks{};
    reserve_test_chunks(chunks);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_ul(
            *request,
            body_len,
            aerial::oran::OranCPlaneConfig{},
            aerial::oran::PrachConfig{},
            chunks);

    ASSERT_FALSE(ec) << "Error: " << ec.message();
    ASSERT_EQ(chunks.size(), 4U);
    static constexpr std::array<std::uint16_t, 4> HOP_RB_START{0, 16, 0, 16};
    for (std::uint8_t i = 0; i < 4; ++i) {
        SCOPED_TRACE(static_cast<int>(i));
        EXPECT_EQ(chunks.at(i).channel_type, aerial::oran::ChannelType::Srs);
        EXPECT_EQ(chunks.at(i).start_symbol_index, static_cast<std::uint8_t>(10 + i));
        EXPECT_EQ(chunks.at(i).num_of_symbols, 1);
        EXPECT_EQ(chunks.at(i).rb_start, HOP_RB_START.at(i));
        EXPECT_EQ(chunks.at(i).rb_size, 16);
    }
}

TEST(FindContiguousPrbChunksUl, SrsNrSim90060EvenOddStartPrb) {
    // TVnr_8025/8034: C_SRS=3 B_SRS=2 n_RRC=20 n_shift=15 b_hop=0 Tsrs=20 Toffset=5
    // Nrep=2 nSym=4. Even slot-5 hop 0/1 -> 15/23; odd -> 19/27.
    const SrsPduConfig pdu_cfg{
            .bwp_start = 0,
            .config_index = 3,
            .bandwidth_index = 2,
            .frequency_position = 20,
            .frequency_shift = 15,
            .time_start_position = 9,
            .num_symbols_idx = 2,
            .num_repetitions_idx = 1,
            .frequency_hopping = 0,
            .resource_type = 1,
            .t_srs = 20,
            .t_offset = 5,
    };
    const auto prach_config = create_test_prach_config(1);

    struct FrameCase final {
        std::uint16_t sfn;
        std::array<std::uint16_t, 4> rb_start;
    };
    static constexpr std::array<FrameCase, 2> FRAME_CASES{{
            {0, {15, 15, 23, 23}},
            {1, {19, 19, 27, 27}},
    }};

    for (const auto &frame : FRAME_CASES) {
        SCOPED_TRACE(frame.sfn);
        MixedPduRequestConfig req_cfg{};
        req_cfg.sfn = frame.sfn;
        req_cfg.slot = 5;
        req_cfg.srs_pdus.push_back(create_srs_pdu(pdu_cfg));

        const auto buffer = create_ul_tti_request_mixed(req_cfg);
        const gsl_lite::not_null<const scf_fapi_ul_tti_req_t *> request{
                aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data())};

        std::vector<aerial::oran::PrbChunk> chunks{};
        reserve_test_chunks(chunks);
        const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
        const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_ul(
                *request, body_len, aerial::oran::OranCPlaneConfig{}, prach_config, chunks);

        ASSERT_FALSE(ec) << "Error: " << ec.message();
        ASSERT_EQ(chunks.size(), 4U);
        for (std::uint8_t i = 0; i < 4; ++i) {
            SCOPED_TRACE(static_cast<int>(i));
            EXPECT_EQ(chunks.at(i).channel_type, aerial::oran::ChannelType::Srs);
            EXPECT_EQ(chunks.at(i).start_symbol_index, static_cast<std::uint8_t>(9 + i));
            EXPECT_EQ(chunks.at(i).num_of_symbols, 1);
            EXPECT_EQ(chunks.at(i).rb_start, frame.rb_start.at(i));
            EXPECT_EQ(chunks.at(i).rb_size, 4);
        }
    }
}

TEST(FindContiguousPrbChunksUl, SrsMixedStartSymbols8411StyleMergesPerSymbol) {
    // nrSim 8411: 8 UEs, starts 10/10/10/11/11/12/12/13, nSym 1/2/4/1/2/1/2/1.
    static constexpr std::array<std::uint8_t, 8> START_SYMBOLS{10, 10, 10, 11, 11, 12, 12, 13};
    static constexpr std::array<std::uint8_t, 8> NUM_SYMBOLS_IDX{0, 1, 2, 0, 1, 0, 1, 0};

    MixedPduRequestConfig req_cfg{};
    for (std::size_t i = 0; i < START_SYMBOLS.size(); ++i) {
        req_cfg.srs_pdus.push_back(create_srs_pdu(SrsPduConfig{
                .bwp_start = 0,
                .config_index = 63,
                .bandwidth_index = 0,
                .frequency_position = 0,
                .frequency_shift = 0,
                .time_start_position = START_SYMBOLS.at(i),
                .num_symbols_idx = NUM_SYMBOLS_IDX.at(i),
                .frequency_hopping = 0,
        }));
    }

    const auto buffer = create_ul_tti_request_mixed(req_cfg);
    const gsl_lite::not_null<const scf_fapi_ul_tti_req_t *> request{
            aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data())};

    std::vector<aerial::oran::PrbChunk> chunks{};
    reserve_test_chunks(chunks);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_ul(
            *request,
            body_len,
            aerial::oran::OranCPlaneConfig{},
            aerial::oran::PrachConfig{},
            chunks);

    ASSERT_FALSE(ec) << "Error: " << ec.message();
    ASSERT_EQ(chunks.size(), 4U) << "overlapping full-band UEs must collapse to one chunk/symbol";
    for (std::uint8_t i = 0; i < 4; ++i) {
        SCOPED_TRACE(static_cast<int>(i));
        EXPECT_EQ(chunks.at(i).start_symbol_index, static_cast<std::uint8_t>(10 + i));
        EXPECT_EQ(chunks.at(i).num_of_symbols, 1);
        EXPECT_EQ(chunks.at(i).channel_type, aerial::oran::ChannelType::Srs);
        EXPECT_EQ(chunks.at(i).rb_start, 0);
        EXPECT_EQ(chunks.at(i).rb_size, 272);
    }
}

// ============================================================================
// PRACH Allocation Tests
// ============================================================================

TEST(FindContiguousPrbChunksUl, PrachPrbCalculation) {
    struct PrachTestCase final {
        std::string_view description;
        std::uint8_t prach_format{};
        std::uint8_t mu{};
        std::uint16_t expected_num_prbs{};
    };

    // Formula: ceil((L_RA / 12) * (delta_f_RA / delta_f))
    // Expected values validated against prach_utils_tests.cpp
    const std::vector<PrachTestCase> test_cases = {
            // Long format 0: L_RA=839, delta_f_RA=1250
            {"LongFormat0_Mu0", 0, 0, 6},
            {"LongFormat0_Mu1", 0, 1, 3},
            // Long format 3: L_RA=839, delta_f_RA=5000 (different SCS)
            {"LongFormat3_Mu0", 3, 0, 24},
            // Short format A1 (format 4): L_RA=139, delta_f_RA=15000
            {"ShortFormatA1_Mu0", 4, 0, 12},
            {"ShortFormatA1_Mu1", 4, 1, 6},
            // Short format B1 (format 7): L_RA=139, delta_f_RA=30000
            {"ShortFormatB1_Mu0", 7, 0, 24},
            {"ShortFormatB1_Mu1", 7, 1, 12},
    };

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.description);

        const PrachPduConfig pdu_cfg{
                .prach_format = tc.prach_format,
                .num_ra = 0,
                .prach_start_symbol = 0,
                .num_prach_ocas = 1,
        };
        const auto prach_pdu = create_prach_pdu(pdu_cfg);

        MixedPduRequestConfig req_cfg{};
        req_cfg.prach_pdus.push_back(prach_pdu);

        const auto buffer = create_ul_tti_request_mixed(req_cfg);
        const gsl_lite::not_null<const scf_fapi_ul_tti_req_t *> request{
                aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data())};

        std::vector<aerial::oran::PrbChunk> chunks{};
        reserve_test_chunks(chunks);
        const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);

        // Create PRACH config with the correct numerology
        auto prach_config = create_test_prach_config(PrachConfigParams{.mu = tc.mu});

        const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_ul(
                *request, body_len, aerial::oran::OranCPlaneConfig{}, prach_config, chunks);

        ASSERT_FALSE(ec) << "Error: " << ec.message();
        ASSERT_EQ(chunks.size(), 1U);

        EXPECT_EQ(chunks.at(0).rb_size, tc.expected_num_prbs);
        EXPECT_EQ(chunks.at(0).channel_type, aerial::oran::ChannelType::Prach);
        EXPECT_EQ(chunks.at(0).rb_start, 0); // PRACH always starts at 0
        EXPECT_TRUE(chunks.at(0).has_prach_info());
        EXPECT_EQ(chunks.at(0).bfw.static_prg_size, aerial::oran::MAX_PRBS_FR1_100MHZ);
        EXPECT_EQ(chunks.at(0).bfw.static_num_prgs, 1);
    }
}

TEST(FindContiguousPrbChunksUl, PrachStartPrbcZero) {
    // Verify PRACH always has rb_start=0
    const PrachPduConfig pdu_cfg{
            .prach_format = 4, // Short format A1
            .num_ra = 2,
            .prach_start_symbol = 5,
            .num_prach_ocas = 2,
    };
    const auto prach_pdu = create_prach_pdu(pdu_cfg);

    MixedPduRequestConfig req_cfg{};
    req_cfg.prach_pdus.push_back(prach_pdu);

    const auto buffer = create_ul_tti_request_mixed(req_cfg);
    const gsl_lite::not_null<const scf_fapi_ul_tti_req_t *> request{
            aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data())};

    std::vector<aerial::oran::PrbChunk> chunks{};
    reserve_test_chunks(chunks);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    auto prach_config = create_test_prach_config(1);

    const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_ul(
            *request, body_len, aerial::oran::OranCPlaneConfig{}, prach_config, chunks);

    ASSERT_FALSE(ec) << "Error: " << ec.message();
    ASSERT_EQ(chunks.size(), 1U);

    // PRACH always uses startPrbc=0 regardless of other parameters
    EXPECT_EQ(chunks.at(0).rb_start, 0);
    EXPECT_EQ(chunks.at(0).start_symbol_index, 5);

    // Verify PRACH info contains freqOffset from config
    ASSERT_TRUE(chunks.at(0).has_prach_info());
    EXPECT_EQ(chunks.at(0).prach_freq_offset, 300); // prach_freq_offsets[2]
}

TEST(FindContiguousPrbChunksUl, PrachFreqOffsetFromConfig) {
    // Verify freqOffset is correctly looked up from config based on num_ra
    // Test with 8 FD occasions including negative offsets
    const std::array<std::int32_t, aerial::oran::MAX_PRACH_FD_OCCASIONS> freq_offsets = {
            -500, -100, 0, 100, 200, 300, 400, 500};

    const PrachConfigParams params{
            .mu = 0,
            .num_fd_occasions = 8,
            .freq_offsets = freq_offsets,
    };
    const auto prach_config = create_test_prach_config(params);

    for (std::uint8_t fd_idx = 0; fd_idx < 8; ++fd_idx) {
        SCOPED_TRACE("FD occasion index: " + std::to_string(fd_idx));

        const PrachPduConfig pdu_cfg{
                .prach_format = 0,
                .num_ra = fd_idx,
                .prach_start_symbol = 0,
                .num_prach_ocas = 1,
        };
        const auto prach_pdu = create_prach_pdu(pdu_cfg);

        MixedPduRequestConfig req_cfg{};
        req_cfg.prach_pdus.push_back(prach_pdu);

        const auto buffer = create_ul_tti_request_mixed(req_cfg);
        const gsl_lite::not_null<const scf_fapi_ul_tti_req_t *> request{
                aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data())};

        std::vector<aerial::oran::PrbChunk> chunks{};
        reserve_test_chunks(chunks);
        const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);

        const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_ul(
                *request, body_len, aerial::oran::OranCPlaneConfig{}, prach_config, chunks);

        ASSERT_FALSE(ec) << "Error: " << ec.message();
        ASSERT_EQ(chunks.size(), 1U);

        ASSERT_TRUE(chunks.at(0).has_prach_info());
        EXPECT_EQ(chunks.at(0).prach_freq_offset, freq_offsets.at(fd_idx));
    }
}

// ============================================================================
// Mixed PDU Type Tests
// ============================================================================

TEST(FindContiguousPrbChunksUl, MixedPduTypes) {
    struct MixedPduTestCase final {
        std::string_view description;
        bool has_pusch{};
        bool has_pucch{};
        bool has_srs{};
        bool has_prach{};
        bool pucch_hopping{}; // If PUCCH is present, enable hopping
        std::size_t expected_num_chunks{};
    };

    const std::vector<MixedPduTestCase> test_cases = {
            {"pusch_only", true, false, false, false, false, 1},
            {"pucch_only_no_hop", false, true, false, false, false, 1},
            {"pucch_only_with_hop", false, true, false, false, true, 2},
            {"srs_only", false, false, true, false, false, 1},
            {"prach_only", false, false, false, true, false, 1},
            {"pusch_pucch", true, true, false, false, false, 2},
            {"pusch_srs", true, false, true, false, false, 2},
            {"pusch_prach", true, false, false, true, false, 2},
            {"all_channels_no_hop", true, true, true, true, false, 4},
            {"pucch_hopping_srs", false, true, true, false, true, 3}, // PUCCH hop = 2
    };

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.description);

        MixedPduRequestConfig req_cfg{};

        if (tc.has_pusch) {
            auto pusch_pdu = create_basic_pusch_pdu();
            pusch_pdu.rb_start = 0;
            pusch_pdu.rb_size = 50;
            pusch_pdu.start_symbol_index = 0;
            pusch_pdu.num_of_symbols = 14;
            req_cfg.pusch_pdus.push_back(pusch_pdu);
        }

        if (tc.has_pucch) {
            const PucchPduConfig pucch_cfg{
                    .bwp_start = 0,
                    .prb_start = 60,
                    .prb_size = 1,
                    .start_symbol = 0,
                    .num_symbols = 14,
                    .freq_hop_flag = tc.pucch_hopping ? static_cast<std::uint8_t>(1)
                                                      : static_cast<std::uint8_t>(0),
                    .second_hop_prb = 70,
            };
            req_cfg.pucch_pdus.push_back(create_pucch_pdu(pucch_cfg));
        }

        if (tc.has_srs) {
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

        std::vector<aerial::oran::PrbChunk> chunks{};
        reserve_test_chunks(chunks);
        const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
        auto prach_config = create_test_prach_config(0);

        const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_ul(
                *request, body_len, aerial::oran::OranCPlaneConfig{}, prach_config, chunks);

        ASSERT_FALSE(ec) << "Error: " << ec.message();
        EXPECT_EQ(chunks.size(), tc.expected_num_chunks);

        // Verify channel types are present as expected
        bool found_pusch = false;
        bool found_pucch = false;
        bool found_srs = false;
        bool found_prach = false;
        for (const auto &chunk : chunks) {
            switch (chunk.channel_type) {
            case aerial::oran::ChannelType::Pusch:
                found_pusch = true;
                break;
            case aerial::oran::ChannelType::Pucch:
                found_pucch = true;
                break;
            case aerial::oran::ChannelType::Srs:
                found_srs = true;
                break;
            case aerial::oran::ChannelType::Prach:
                found_prach = true;
                break;
            default:
                break;
            }
        }
        EXPECT_EQ(found_pusch, tc.has_pusch);
        EXPECT_EQ(found_pucch, tc.has_pucch);
        EXPECT_EQ(found_srs, tc.has_srs);
        EXPECT_EQ(found_prach, tc.has_prach);
    }
}

// ============================================================================
// Error Handling Tests
// ============================================================================

TEST(FindContiguousPrbChunksUl, PrachErrorHandling) {
    struct PrachErrorTestCase final {
        std::string_view description;
        std::uint8_t prach_format{};
        std::uint8_t num_ra{};
        std::uint8_t num_prach_fd_occasions{}; //!< 0 = use default test config
        aerial::oran::OranErrc expected_error{};
    };

    const std::vector<PrachErrorTestCase> test_cases = {
            {
                    .description = "FdOccasionOutOfBounds",
                    .prach_format = 0,
                    .num_ra = 5, // Out of range (config has 4 FD occasions)
                    .num_prach_fd_occasions = 4,
                    .expected_error = aerial::oran::OranErrc::InvalidParameter,
            },
            {
                    .description = "ZeroFdOccasionsConfig",
                    .prach_format = 0,
                    .num_ra = 0,
                    .num_prach_fd_occasions = 0, // Empty config
                    .expected_error = aerial::oran::OranErrc::InvalidParameter,
            },
            {
                    .description = "InvalidPrachFormat",
                    .prach_format = 99, // Invalid format
                    .num_ra = 0,
                    .num_prach_fd_occasions = 4,
                    .expected_error = aerial::oran::OranErrc::InvalidParameter,
            },
            {
                    .description = "FdOccasionAtBoundary",
                    .prach_format = 0,
                    .num_ra = 4, // Exactly at boundary (config has 4, so indices 0-3 valid)
                    .num_prach_fd_occasions = 4,
                    .expected_error = aerial::oran::OranErrc::InvalidParameter,
            },
    };

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.description);

        const PrachPduConfig pdu_cfg{
                .prach_format = tc.prach_format,
                .num_ra = tc.num_ra,
                .prach_start_symbol = 0,
                .num_prach_ocas = 1,
        };
        const auto prach_pdu = create_prach_pdu(pdu_cfg);

        MixedPduRequestConfig req_cfg{};
        req_cfg.prach_pdus.push_back(prach_pdu);

        const auto buffer = create_ul_tti_request_mixed(req_cfg);
        const gsl_lite::not_null<const scf_fapi_ul_tti_req_t *> request{
                aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data())};

        std::vector<aerial::oran::PrbChunk> chunks{};
        reserve_test_chunks(chunks);
        const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);

        aerial::oran::PrachConfig prach_config{};
        if (tc.num_prach_fd_occasions > 0) {
            prach_config = create_test_prach_config(0);
            prach_config.num_prach_fd_occasions = tc.num_prach_fd_occasions;
        }
        // else: use default empty config

        const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_ul(
                *request, body_len, aerial::oran::OranCPlaneConfig{}, prach_config, chunks);

        EXPECT_EQ(ec, tc.expected_error);
    }
}

// ============================================================================
// PUSCH Payload Walking Tests (compute_pusch_bf_offset)
// ============================================================================

TEST(PuschBfOffset, TableDriven) {
    struct Case {
        std::string_view label;
        std::uint16_t pdu_bitmap{};
        std::uint8_t transform_precoding{};
        std::uint8_t num_ptrs_ports{}; // only used when bitmap bit 2 is set
        std::size_t expected_offset{};
    };

    constexpr auto BASE = sizeof(scf_fapi_pusch_pdu_t);
    constexpr auto DATA = sizeof(scf_fapi_pusch_data_t);
    constexpr auto UCI = sizeof(scf_fapi_pusch_uci_t);
    constexpr auto DFT = sizeof(scf_fapi_pusch_dftsofdm_t);
    constexpr auto PTRS_HDR = sizeof(scf_fapi_pusch_ptrs_t);
    constexpr auto PTRS_PORT = sizeof(scf_fapi_pusch_ptrs_port_info_t);
    constexpr auto PTRS_END = sizeof(scf_fapi_pusch_ptrs_end_t);

    const auto ptrs = [](std::uint8_t n) { return PTRS_HDR + n * PTRS_PORT + PTRS_END; };

    const std::array cases = {
            // No optional sections
            Case{"bitmap=0 tp=1", 0x0, 1, 0, BASE},

            // Single bit set
            Case{"bit0 data only", 0x1, 1, 0, BASE + DATA},
            Case{"bit1 uci only", 0x2, 1, 0, BASE + UCI},
            Case{"bit3 dft tp=0 (active)", 0x8, 0, 0, BASE + DFT},
            Case{"bit3 dft tp=1 (gated off)", 0x8, 1, 0, BASE},

            // Two bits set
            Case{"bit0+bit1 data+uci", 0x3, 1, 0, BASE + DATA + UCI},
            Case{"bit0+bit3 data+dft tp=0", 0x9, 0, 0, BASE + DATA + DFT},
            Case{"bit1+bit3 uci+dft tp=0", 0xA, 0, 0, BASE + UCI + DFT},

            // All non-PTRS bits
            Case{"bit0+bit1+bit3 all three tp=0", 0xB, 0, 0, BASE + DATA + UCI + DFT},

            // PTRS cases (variable-length: reads num_ptrs_ports from payload)
            Case{"ptrs only 1 port", 0x4, 1, 1, BASE + ptrs(1)},
            Case{"ptrs only 2 ports", 0x4, 1, 2, BASE + ptrs(2)},
            Case{"data+ptrs 1 port", 0x5, 1, 1, BASE + DATA + ptrs(1)},
            Case{"data+uci+ptrs 2 ports", 0x7, 1, 2, BASE + DATA + UCI + ptrs(2)},
            Case{"all bits tp=0 1 port", 0xF, 0, 1, BASE + DATA + UCI + ptrs(1) + DFT},
            Case{"all bits tp=1 2 ports (dft gated)", 0xF, 1, 2, BASE + DATA + UCI + ptrs(2)},
    };

    for (const auto &tc : cases) {
        SCOPED_TRACE(tc.label);

        constexpr std::uint16_t BITMAP_DATA = 0x1U;
        constexpr std::uint16_t BITMAP_UCI = 0x2U;
        constexpr std::uint16_t BITMAP_PTRS = 0x4U;

        // PTRS path dereferences payload_ptr to read num_ptrs_ports, so build
        // a zeroed buffer with the PTRS header written at the correct offset.
        std::vector<std::uint8_t> payload(tc.expected_offset, 0);
        if ((tc.pdu_bitmap & BITMAP_PTRS) != 0U) {
            std::size_t ptrs_hdr_off = BASE;
            if ((tc.pdu_bitmap & BITMAP_DATA) != 0U) {
                ptrs_hdr_off += DATA;
            }
            if ((tc.pdu_bitmap & BITMAP_UCI) != 0U) {
                ptrs_hdr_off += UCI;
            }
            payload[ptrs_hdr_off] = tc.num_ptrs_ports;
        }

        EXPECT_EQ(
                aerial::oran::details::compute_pusch_bf_offset(
                        payload.data(), 0, tc.pdu_bitmap, tc.transform_precoding, payload.size()),
                tc.expected_offset);
    }
}

TEST(FindContiguousPrbChunksUl, PuschWithOptionalPayloadSections) {
    struct Case {
        std::string_view label;
        std::uint16_t pdu_bitmap{};
        std::uint8_t transform_precoding{};
        std::uint8_t num_ptrs_ports{};
    };

    const std::array cases = {
            Case{"data only (bitmap=0x1)", 0x1, 1, 0},
            Case{"data+uci (bitmap=0x3)", 0x3, 1, 0},
            Case{"all non-ptrs tp=0 (bitmap=0xB)", 0xB, 0, 0},
            Case{"dft bit set but tp=1 (bitmap=0x8)", 0x8, 1, 0},
            // PTRS cases: variable-length section parsed from real FAPI buffer
            Case{"ptrs only 1 port (bitmap=0x4)", 0x4, 1, 1},
            Case{"ptrs 2 ports (bitmap=0x4)", 0x4, 1, 2},
            Case{"data+ptrs 1 port (bitmap=0x5)", 0x5, 1, 1},
            Case{"data+uci+ptrs 2 ports (bitmap=0x7)", 0x7, 1, 2},
            Case{"all bits tp=0 2 ports (bitmap=0xF)", 0xF, 0, 2},
            Case{"all bits tp=1 1 port (bitmap=0xF)", 0xF, 1, 1},
    };

    constexpr std::uint16_t RB_START = 10;
    constexpr std::uint16_t RB_SIZE = 50;

    for (const auto &tc : cases) {
        SCOPED_TRACE(tc.label);

        const PuschPduConfig cfg{
                .rb_start = RB_START,
                .rb_size = RB_SIZE,
                .pdu_bitmap = tc.pdu_bitmap,
                .transform_precoding = tc.transform_precoding,
                .num_ptrs_ports = tc.num_ptrs_ports,
        };
        auto buffer = create_ul_tti_request_with_pusch_payload(cfg);

        const auto *request =
                aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data());

        std::vector<aerial::oran::PrbChunk> chunks;
        reserve_test_chunks(chunks);
        const auto ec = aerial::oran::find_contiguous_prb_chunks_ul(
                *request,
                buffer.size(),
                aerial::oran::OranCPlaneConfig{},
                aerial::oran::PrachConfig{},
                chunks);

        ASSERT_FALSE(ec) << ec.message();
        ASSERT_EQ(chunks.size(), 1U);

        EXPECT_EQ(chunks[0].rb_start, RB_START);
        EXPECT_EQ(chunks[0].rb_size, RB_SIZE);
        EXPECT_EQ(chunks[0].channel_type, aerial::oran::ChannelType::Pusch);
    }
}

TEST(FindContiguousPrbChunksUl, MixedRequestWithOversizedPusch) {
    // PUSCH with pdu_bitmap=0x3 (data+UCI) is larger than a plain PUSCH.
    // A PUCCH follows it. Verifies the outer loop handles the larger PUSCH
    // correctly and still finds the PUCCH at the right offset.
    constexpr std::uint16_t PUSCH_RB_START = 10;
    constexpr std::uint16_t PUSCH_RB_SIZE = 50;
    constexpr std::uint16_t PUCCH_PRB_START = 70;
    constexpr std::uint16_t PUCCH_PRB_SIZE = 1;

    // Build the oversized PUSCH as a single-PDU buffer, then append a PUCCH
    auto pusch_buf = create_ul_tti_request_with_pusch_payload({
            .rb_start = PUSCH_RB_START,
            .rb_size = PUSCH_RB_SIZE,
            .pdu_bitmap = 0x3,
    });
    MixedPduRequestConfig pucch_cfg{};
    pucch_cfg.pucch_pdus = {
            create_pucch_pdu({.prb_start = PUCCH_PRB_START, .prb_size = PUCCH_PRB_SIZE})};
    auto pucch_buf = create_ul_tti_request_mixed(pucch_cfg);

    // Combine: take the PUSCH request's header + payload, append PUCCH payload
    constexpr std::size_t HDR = sizeof(scf_fapi_ul_tti_req_t);
    const std::size_t pucch_payload_size = pucch_buf.size() - HDR;
    std::vector<std::uint8_t> buffer(pusch_buf.size() + pucch_payload_size, 0);
    std::memcpy(buffer.data(), pusch_buf.data(), pusch_buf.size());
    // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-pointer-arithmetic)
    std::memcpy(buffer.data() + pusch_buf.size(), pucch_buf.data() + HDR, pucch_payload_size);

    // Patch header: 2 PDUs, 1 PUCCH
    auto *request = aerial::casts::assume_cast<scf_fapi_ul_tti_req_t>(buffer.data());
    set_ul_tti_pdu_counts(*request, 2, 0, 1, 1);

    std::vector<aerial::oran::PrbChunk> chunks;
    reserve_test_chunks(chunks);
    const auto ec = aerial::oran::find_contiguous_prb_chunks_ul(
            *request,
            buffer.size(),
            aerial::oran::OranCPlaneConfig{},
            aerial::oran::PrachConfig{},
            chunks);

    ASSERT_FALSE(ec) << ec.message();
    ASSERT_EQ(chunks.size(), 2U);

    EXPECT_EQ(chunks[0].rb_start, PUSCH_RB_START);
    EXPECT_EQ(chunks[0].rb_size, PUSCH_RB_SIZE);
    EXPECT_EQ(chunks[0].channel_type, aerial::oran::ChannelType::Pusch);

    // PUCCH parsed correctly proves offset past oversized PUSCH was right
    EXPECT_EQ(chunks[1].rb_start, PUCCH_PRB_START);
    EXPECT_EQ(chunks[1].rb_size, PUCCH_PRB_SIZE);
    EXPECT_EQ(chunks[1].channel_type, aerial::oran::ChannelType::Pucch);
}

TEST(FindContiguousPrbChunksUl, UlpiOnAssignsPuschUlpiLeavesOtherChannels) {
    MixedPduRequestConfig req_cfg{};
    auto pusch_pdu = create_basic_pusch_pdu();
    pusch_pdu.rb_start = 0;
    pusch_pdu.rb_size = 50;
    pusch_pdu.start_symbol_index = 0;
    pusch_pdu.num_of_symbols = 14;
    req_cfg.pusch_pdus.push_back(pusch_pdu);
    req_cfg.pucch_pdus.push_back(create_pucch_pdu({.prb_start = 60, .prb_size = 1}));
    req_cfg.srs_pdus.push_back(create_srs_pdu({.time_start_position = 13}));
    req_cfg.prach_pdus.push_back(create_prach_pdu({.num_prach_ocas = 1}));

    const auto buffer = create_ul_tti_request_mixed(req_cfg);
    const gsl_lite::not_null<const scf_fapi_ul_tti_req_t *> request{
            aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data())};

    aerial::oran::OranCPlaneConfig config{};
    config.ulpi = &aerial::oran::test::ulpi_enabled_no_groups_config();

    std::vector<aerial::oran::PrbChunk> chunks{};
    reserve_test_chunks(chunks);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    auto prach_config = create_test_prach_config(0);
    const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_ul(
            *request, body_len, config, prach_config, chunks);

    ASSERT_FALSE(ec) << ec.message();
    ASSERT_EQ(chunks.size(), 4U);

    const auto find_ch = [&](const aerial::oran::ChannelType type) {
        return std::find_if(chunks.begin(), chunks.end(), [type](const auto &chunk) {
            return chunk.channel_type == type;
        });
    };
    const auto pusch = find_ch(aerial::oran::ChannelType::PuschUlpi);
    ASSERT_NE(pusch, chunks.end());
    EXPECT_EQ(pusch->ulpi.num_layers, 1U);
    EXPECT_EQ(pusch->ulpi.layers.at(0).port_list_index, 1U);
    EXPECT_EQ(pusch->ulpi.layers.at(0).dmrs_port_number, 0U);
    EXPECT_EQ(pusch->ulpi_pdu_ordinal, 1U);
    EXPECT_EQ(pusch->ulpi_ext24.dmrs_symbol_mask, 0x08U);
    EXPECT_EQ(pusch->bfw.static_prg_size, 0U);
    EXPECT_NE(find_ch(aerial::oran::ChannelType::Pucch), chunks.end());
    EXPECT_NE(find_ch(aerial::oran::ChannelType::Srs), chunks.end());
    EXPECT_NE(find_ch(aerial::oran::ChannelType::Prach), chunks.end());
}

TEST(FindContiguousPrbChunksUl, UlpiOnRejectsDftSOfdm) {
    auto buffer = create_ul_tti_request_with_pusch_payload({
            .rb_start = 10,
            .rb_size = 50,
            .transform_precoding = 0,
    });
    const auto *request = aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data());

    aerial::oran::OranCPlaneConfig config{};
    config.ulpi = &aerial::oran::test::ulpi_enabled_no_groups_config();

    std::vector<aerial::oran::PrbChunk> chunks;
    reserve_test_chunks(chunks);
    const auto ec = aerial::oran::find_contiguous_prb_chunks_ul(
            *request, buffer.size(), config, aerial::oran::PrachConfig{}, chunks);

    EXPECT_EQ(ec, aerial::oran::make_error_code(aerial::oran::OranErrc::UnsupportedUlpiAContent));
    EXPECT_TRUE(chunks.empty());
}

TEST(FindContiguousPrbChunksUl, UlpiOffKeepsPuschWithDftSOfdmEnabled) {
    auto buffer = create_ul_tti_request_with_pusch_payload({
            .rb_start = 10,
            .rb_size = 50,
            .transform_precoding = 0,
    });
    const auto *request = aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data());

    std::vector<aerial::oran::PrbChunk> chunks;
    reserve_test_chunks(chunks);
    const auto ec = aerial::oran::find_contiguous_prb_chunks_ul(
            *request,
            buffer.size(),
            aerial::oran::OranCPlaneConfig{},
            aerial::oran::PrachConfig{},
            chunks);

    ASSERT_FALSE(ec) << ec.message();
    ASSERT_EQ(chunks.size(), 1U);
    EXPECT_EQ(chunks[0].channel_type, aerial::oran::ChannelType::Pusch);
}

TEST(FindContiguousPrbChunksUl, UlpiOnRejectsType2Dmrs) {
    auto buffer = create_ul_tti_request_with_pusch_payload({
            .rb_start = 10,
            .rb_size = 50,
            .dmrs_config_type = 1,
    });
    const auto *request = aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data());

    aerial::oran::OranCPlaneConfig config{};
    config.ulpi = &aerial::oran::test::ulpi_enabled_no_groups_config();

    std::vector<aerial::oran::PrbChunk> chunks;
    reserve_test_chunks(chunks);
    const auto ec = aerial::oran::find_contiguous_prb_chunks_ul(
            *request, buffer.size(), config, aerial::oran::PrachConfig{}, chunks);

    EXPECT_EQ(ec, aerial::oran::make_error_code(aerial::oran::OranErrc::UnsupportedUlpiAContent));
}

TEST(FindContiguousPrbChunksUl, UlpiOnRejectsCdmGroupsNotTwo) {
    auto buffer = create_ul_tti_request_with_pusch_payload({
            .rb_start = 10,
            .rb_size = 50,
            .num_dmrs_cdm_groups_no_data = 1,
    });
    const auto *request = aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data());

    aerial::oran::OranCPlaneConfig config{};
    config.ulpi = &aerial::oran::test::ulpi_enabled_no_groups_config();

    std::vector<aerial::oran::PrbChunk> chunks;
    reserve_test_chunks(chunks);
    const auto ec = aerial::oran::find_contiguous_prb_chunks_ul(
            *request, buffer.size(), config, aerial::oran::PrachConfig{}, chunks);

    EXPECT_EQ(ec, aerial::oran::make_error_code(aerial::oran::OranErrc::UnsupportedUlpiAContent));
}

TEST(FindContiguousPrbChunksUl, UlpiOnDoesNotMergeMuMimoUes) {
    auto pdu0 = create_basic_pusch_pdu();
    auto pdu1 = create_basic_pusch_pdu();
    pdu1.rnti = 0x2345;
    pdu1.dmrs_ports = 0x0002;
    const auto buffer = create_ul_tti_request_with_multiple_pusch({pdu0, pdu1});
    const auto *request = aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data());

    aerial::oran::OranCPlaneConfig config{};
    config.ulpi = &aerial::oran::test::ulpi_enabled_no_groups_config();

    std::vector<aerial::oran::PrbChunk> chunks;
    reserve_test_chunks(chunks);
    const auto body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    const auto ec = aerial::oran::find_contiguous_prb_chunks_ul(
            *request, body_len, config, aerial::oran::PrachConfig{}, chunks);

    ASSERT_FALSE(ec) << ec.message();
    ASSERT_EQ(chunks.size(), 2U);
    EXPECT_EQ(chunks[0].channel_type, aerial::oran::ChannelType::PuschUlpi);
    EXPECT_EQ(chunks[1].channel_type, aerial::oran::ChannelType::PuschUlpi);
    EXPECT_EQ(chunks[0].ulpi_pdu_ordinal, 1U);
    EXPECT_EQ(chunks[1].ulpi_pdu_ordinal, 2U);
    EXPECT_EQ(chunks[0].ulpi.layers.at(0).dmrs_port_number, 0U);
    EXPECT_EQ(chunks[1].ulpi.layers.at(0).dmrs_port_number, 1U);
}

TEST(FindContiguousPrbChunksUl, UlpiOnFillsTwoLayerTable) {
    auto buffer = create_ul_tti_request_with_pusch_payload({
            .num_of_layers = 2,
            .rb_start = 0,
            .rb_size = 50,
            .dmrs_ports = 0x0005,
    });
    const auto *request = aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data());

    aerial::oran::OranCPlaneConfig config{};
    config.ulpi = &aerial::oran::test::ulpi_enabled_no_groups_config();

    std::vector<aerial::oran::PrbChunk> chunks;
    reserve_test_chunks(chunks);
    const auto body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    const auto ec = aerial::oran::find_contiguous_prb_chunks_ul(
            *request, body_len, config, aerial::oran::PrachConfig{}, chunks);

    ASSERT_FALSE(ec) << ec.message();
    ASSERT_EQ(chunks.size(), 1U);
    EXPECT_EQ(chunks[0].ulpi.num_layers, 2U);
    EXPECT_EQ(chunks[0].ulpi.layers.at(0).port_list_index, 1U);
    EXPECT_EQ(chunks[0].ulpi.layers.at(1).port_list_index, 2U);
    EXPECT_EQ(chunks[0].ulpi.layers.at(0).dmrs_port_number, 0U);
    EXPECT_EQ(chunks[0].ulpi.layers.at(1).dmrs_port_number, 2U);
    EXPECT_EQ(chunks[0].ulpi.layers.at(0).ue_id, 0U);
    EXPECT_EQ(chunks[0].ulpi.layers.at(1).ue_id, 1U);
}

// An SDMA user group is detected by adjacency after sorting. Two UEs on the same allocation
// must end up adjacent even when a UE with the same rb_start but a different rb_size has a
// PDU ordinal between them.
TEST(PrbChunkSort, UlpiIdenticalAllocationsSortAdjacently) {
    std::vector<aerial::oran::PrbChunk> chunks(3);
    const std::array<std::uint16_t, 3> sizes{50, 60, 50};
    for (std::size_t i = 0; i < chunks.size(); ++i) {
        chunks[i].channel_type = aerial::oran::ChannelType::PuschUlpi;
        chunks[i].rb_start = 0;
        chunks[i].rb_size = sizes.at(i);
        chunks[i].num_of_symbols = 12;
        chunks[i].ulpi_pdu_ordinal = static_cast<std::uint16_t>(i);
    }
    std::sort(chunks.begin(), chunks.end());
    EXPECT_EQ(chunks[0].rb_size, chunks[1].rb_size);
    EXPECT_EQ(chunks[0].rb_size, 50U);
    EXPECT_EQ(chunks[2].rb_size, 60U);
}

// NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers,cppcoreguidelines-pro-type-union-access)

} // namespace

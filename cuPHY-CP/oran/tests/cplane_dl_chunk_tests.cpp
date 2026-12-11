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
#include <ios>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <vector>

#include <scf_5g_fapi.h>

#include <fmt/format.h>
#include <gsl-lite/gsl-lite.hpp>
#include <gtest/gtest.h>
#include <tl/expected.hpp>

#include "aerial/casts/casts.hpp"
#include "fapi_test_helpers.hpp"
#include "oran/cplane_types.hpp"
#include "oran/csi_rs_utils.hpp"
#include "oran/fapi_to_cplane.hpp"
#include "oran/modcomp_utils.hpp"
#include "oran/numerology.hpp"
#include "oran/oran_errors.hpp"
#include "oran/ssb_utils.hpp"

namespace {

// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers,cppcoreguidelines-pro-type-union-access)

// Helper functions from shared helpers
using aerial::oran::MAX_PRBS_FR1_100MHZ;
using aerial::oran::test::create_basic_csirs_pdu;
using aerial::oran::test::create_basic_pdsch_pdu;
using aerial::oran::test::create_basic_ssb_pdu;
using aerial::oran::test::create_dl_tti_request_with_csirs;
using aerial::oran::test::create_dl_tti_request_with_pdcch;
using aerial::oran::test::create_dl_tti_request_with_pdsch;
using aerial::oran::test::create_dl_tti_request_with_ssb;
using aerial::oran::test::create_empty_dl_tti_request;
using aerial::oran::test::create_empty_ul_dci_request;
using aerial::oran::test::create_ul_dci_request_with_pdcch;
using aerial::oran::test::EmptyUlDci;
using aerial::oran::test::get_min_bf_size;
using aerial::oran::test::get_pdsch_pdu_total_size;
using aerial::oran::test::make_dl_bf_config;
using aerial::oran::test::make_dl_test_config;
using aerial::oran::test::reserve_test_chunks;
using aerial::oran::test::write_beamforming_struct;

// DL PDU parameter structs from shared helpers
using aerial::oran::test::CsiRsPduParams;
using aerial::oran::test::PdcchPduParams;
using aerial::oran::test::PdschPduParams;
using aerial::oran::test::SsbPduParams;

/// Default antenna port count used for DL chunk tests
constexpr std::uint16_t TEST_NUM_ANTENNA_PORTS = 4;

// ============================================================================
// DL-Specific Test Data Structures (remain in test file)
// ============================================================================

/// PDSCH test case
struct PdschTestCase final {
    std::string_view description;
    std::uint16_t rb_start{};
    std::uint16_t rb_size{};
    std::uint8_t start_sym_index{};
    std::uint8_t num_symbols{};
    bool expect_error{};
    std::uint16_t num_ports{};
    std::uint16_t dmrs_ports{};
    std::uint64_t expected_port_mask{};
    std::uint16_t bwp_start{}; //!< BWP start offset (rb_start is BWP-relative)
};

/// SSB test case
struct SsbTestCase final {
    std::string_view description;
    aerial::oran::SsbCase ssb_case{};
    aerial::oran::SubcarrierSpacing ssb_subcarrier_spacing{
            aerial::oran::SubcarrierSpacing::Scs30Khz};
    std::uint8_t ssb_block_index{};
    std::uint8_t l_max{};
    std::uint16_t ssb_offset_point_a{};
    std::uint8_t ssb_subcarrier_offset{};
    std::uint8_t dig_bf_interfaces{};
    bool bf_enabled{};
    std::uint8_t expected_start_symbol{};
    std::uint16_t expected_rb_start{};
    std::uint16_t expected_rb_size{20};
    aerial::oran::BeamMapping expected_beam_mapping{};
    bool expect_error{};
};

/// PDCCH test case
struct PdcchTestCase final {
    std::string_view description;
    std::array<std::uint8_t, 6> freq_domain_resource{};
    std::uint8_t start_sym_index{};
    std::uint8_t duration_sym{};
    std::uint16_t bwp_start{};
    std::uint16_t expected_rb_start{};
    std::uint16_t expected_rb_size{};
};

/// CSI-RS test case
struct CsiRsTestCase final {
    std::string_view description;
    std::uint8_t row{};
    std::uint16_t freq_domain{};
    std::uint8_t sym_l0{};
    std::uint8_t sym_l1{};
    std::uint16_t start_rb{};
    std::uint16_t num_of_rbs{};
    bool expect_error{};
};

/// DL direction test case
struct DlDirectionTestCase final {
    std::string_view description;
    std::uint16_t num_antenna_ports{};
    std::size_t expected_msg_count{};
};

// ============================================================================
// DL PRB Chunk Extraction Tests
// ============================================================================

TEST(FindContiguousPrbChunksDl, EmptyRequest) {
    const auto dl_buffer = create_empty_dl_tti_request();
    const auto *dl_request =
            aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(dl_buffer.data());
    const auto ul_dci_buffer = create_empty_ul_dci_request();
    const auto *ul_dci_request =
            aerial::casts::assume_cast<const scf_fapi_ul_dci_t>(ul_dci_buffer.data());

    std::vector<aerial::oran::PrbChunk> pdsch_chunks;
    reserve_test_chunks(pdsch_chunks);
    std::vector<aerial::oran::PrbChunk> chunks;
    reserve_test_chunks(chunks);
    const std::size_t dl_body_len = dl_buffer.size() - sizeof(scf_fapi_body_header_t);
    const std::size_t ul_dci_body_len = ul_dci_buffer.size() - sizeof(scf_fapi_body_header_t);
    // Use CaseB to vary SSB case coverage (doesn't affect empty request)
    const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_dl(
            *dl_request,
            dl_body_len,
            *ul_dci_request,
            ul_dci_body_len,
            make_dl_test_config(TEST_NUM_ANTENNA_PORTS),
            aerial::oran::SsbCase::CaseB,
            aerial::oran::SubcarrierSpacing::Scs30Khz,
            4,
            pdsch_chunks,
            chunks);

    ASSERT_FALSE(ec) << "Error: " << ec.message();
    EXPECT_EQ(chunks.size(), 0U);
}

TEST(FindContiguousPrbChunksDl, SinglePdschPdu) {
    const auto dl_buffer = create_dl_tti_request_with_pdsch(
            PdschPduParams{.rb_start = 0, .rb_size = 50, .start_sym_index = 0, .num_symbols = 14});
    const auto *dl_request =
            aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(dl_buffer.data());
    const auto ul_dci_buffer = create_empty_ul_dci_request();
    const auto *ul_dci_request =
            aerial::casts::assume_cast<const scf_fapi_ul_dci_t>(ul_dci_buffer.data());

    std::vector<aerial::oran::PrbChunk> pdsch_chunks;
    reserve_test_chunks(pdsch_chunks);
    std::vector<aerial::oran::PrbChunk> chunks;
    reserve_test_chunks(chunks);
    const std::size_t dl_body_len = dl_buffer.size() - sizeof(scf_fapi_body_header_t);
    const std::size_t ul_dci_body_len = ul_dci_buffer.size() - sizeof(scf_fapi_body_header_t);
    // Use CaseC to vary SSB case coverage (no SSB in this test, so case doesn't affect result)
    const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_dl(
            *dl_request,
            dl_body_len,
            *ul_dci_request,
            ul_dci_body_len,
            make_dl_test_config(TEST_NUM_ANTENNA_PORTS),
            aerial::oran::SsbCase::CaseC,
            aerial::oran::SubcarrierSpacing::Scs30Khz,
            8,
            pdsch_chunks,
            chunks);

    ASSERT_FALSE(ec) << "Error: " << ec.message();
    ASSERT_EQ(chunks.size(), 1U);
    EXPECT_EQ(chunks.at(0).rb_start, 0);
    EXPECT_EQ(chunks.at(0).rb_size, 50);
    EXPECT_EQ(chunks.at(0).start_symbol_index, 0);
    EXPECT_EQ(chunks.at(0).num_of_symbols, 14);
    EXPECT_EQ(chunks.at(0).channel_type, aerial::oran::ChannelType::Pdsch);
    EXPECT_EQ(chunks.at(0).re_mask, aerial::oran::RE_MASK_ALL_RES);
    // BF PDU: prg_size=273, num_prgs=1 (test helper defaults)
    EXPECT_EQ(chunks.at(0).bfw.static_prg_size, aerial::oran::MAX_PRBS_FR1_100MHZ);
    EXPECT_EQ(chunks.at(0).bfw.static_num_prgs, 1);
    EXPECT_FALSE(chunks.at(0).bfw.has_dynamic_source());
}

TEST(FindContiguousPrbChunksDl, PdschAllocationTableDriven) {
    const std::vector<PdschTestCase> test_cases = {
            {"BasicAllocation", 0, 50, 0, 14, false, 4, 0x000F, 0x000FULL},
            {"OffsetAllocation", 100, 73, 2, 12, false, 4, 0x000F, 0x000FULL},
            {"SinglePrb", 50, 1, 7, 1, false, 4, 0x000F, 0x000FULL},
            {"MaxAllocation_273PRBs", 0, 273, 0, 14, false, 4, 0x000F, 0x000FULL},
            {"InvalidZeroRbSize", 0, 0, 0, 14, true, 4, 0x000F, 0x000FULL},
            {"InvalidZeroSymbols", 0, 50, 0, 0, true, 4, 0x000F, 0x000FULL},
            {"16Ports", 0, 50, 0, 14, false, 16, 0xFFFF, 0x0FFF0000ULL},
            {"BwpRelativeRbStart", 7, 10, 1, 13, false, 4, 0x000F, 0x000FULL, 108},
    };

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.description);

        const auto buffer = create_dl_tti_request_with_pdsch(PdschPduParams{
                .bwp_start = tc.bwp_start,
                .rb_start = tc.rb_start,
                .rb_size = tc.rb_size,
                .start_sym_index = tc.start_sym_index,
                .num_symbols = tc.num_symbols,
                .dmrs_ports = tc.dmrs_ports});
        const auto *request =
                aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
        const EmptyUlDci empty_ul_dci{};

        std::vector<aerial::oran::PrbChunk> pdsch_chunks;
        reserve_test_chunks(pdsch_chunks);
        std::vector<aerial::oran::PrbChunk> chunks;
        reserve_test_chunks(chunks);
        const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
        const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_dl(
                *request,
                body_len,
                *empty_ul_dci.request,
                empty_ul_dci.body_len,
                make_dl_test_config(tc.num_ports),
                aerial::oran::SsbCase::CaseB,
                aerial::oran::SubcarrierSpacing::Scs30Khz,
                8,
                pdsch_chunks,
                chunks);

        if (tc.expect_error) {
            EXPECT_TRUE(ec) << "Expected error but got success";
        } else {
            ASSERT_FALSE(ec) << "Error: " << ec.message();
            ASSERT_EQ(chunks.size(), 1U);
            EXPECT_EQ(
                    chunks.at(0).rb_start, static_cast<std::uint16_t>(tc.bwp_start + tc.rb_start));
            EXPECT_EQ(chunks.at(0).rb_size, tc.rb_size);
            EXPECT_EQ(chunks.at(0).start_symbol_index, tc.start_sym_index);
            EXPECT_EQ(chunks.at(0).num_of_symbols, tc.num_symbols);
            EXPECT_EQ(chunks.at(0).port_mask, tc.expected_port_mask);
        }
    }
}

// ============================================================================
// PDSCH RA Type 0 (Bitmap) Tests
// ============================================================================

using aerial::oran::test::PrbRange;

/// RA Type 0 bitmap test case for PDSCH
struct PdschRaType0TestCase final {
    std::string_view description;
    std::array<std::uint8_t, 36> rb_bitmap{}; //!< PRB bitmap (36 bytes)
    std::uint16_t bwp_start{};
    std::uint16_t rb_start{}; //!< Fallback rb_start (used when bitmap empty)
    std::uint16_t rb_size{};  //!< Fallback rb_size (used when bitmap empty)
    std::uint8_t start_sym_index{};
    std::uint8_t num_symbols{};
    std::vector<PrbRange> expected_rb_ranges;
};

/// Create PDSCH PDU with RA Type 0 configuration
std::vector<std::uint8_t> create_dl_tti_request_with_pdsch_ra_type0(
        const PdschRaType0TestCase &tc, const std::uint8_t num_codewords = 1) {
    constexpr std::size_t HEADER_SIZE = sizeof(scf_fapi_dl_tti_req_t);
    constexpr std::size_t PDU_HEADER_SIZE = 2 * sizeof(std::uint16_t);
    const std::size_t pdu_config_size = get_pdsch_pdu_total_size(num_codewords);
    const std::size_t pdu_total_size = PDU_HEADER_SIZE + pdu_config_size;
    const std::size_t total_size = HEADER_SIZE + pdu_total_size;

    std::vector<std::uint8_t> buffer(total_size, 0);

    const gsl_lite::not_null<scf_fapi_dl_tti_req_t *> request{
            aerial::casts::assume_cast<scf_fapi_dl_tti_req_t>(buffer.data())};
    request->sfn = 100;
    request->slot = 5;
    request->num_pdus = 1;
    request->ngroup = 0;

    auto pdu_header = std::span{buffer}.subspan(HEADER_SIZE);
    const auto pdu_type = static_cast<std::uint16_t>(DL_TTI_PDU_TYPE_PDSCH);
    std::memcpy(pdu_header.data(), &pdu_type, sizeof(std::uint16_t));
    const auto pdu_size_field = static_cast<std::uint16_t>(pdu_total_size);
    std::memcpy(
            pdu_header.subspan(sizeof(std::uint16_t)).data(),
            &pdu_size_field,
            sizeof(std::uint16_t));

    // Fill base PDSCH PDU
    auto pdsch_span = std::span{buffer}.subspan(HEADER_SIZE + PDU_HEADER_SIZE);
    auto *pdsch_base = aerial::casts::assume_cast<scf_fapi_pdsch_pdu_t>(pdsch_span.data());
    std::memset(pdsch_base, 0, sizeof(scf_fapi_pdsch_pdu_t));
    pdsch_base->rnti = 0x1234;
    pdsch_base->pdu_index = 0;
    pdsch_base->bwp.bwp_size = MAX_PRBS_FR1_100MHZ;
    pdsch_base->bwp.bwp_start = tc.bwp_start;
    pdsch_base->bwp.scs = 1;
    pdsch_base->num_codewords = num_codewords;

    // Fill codewords
    const std::size_t codewords_offset = sizeof(scf_fapi_pdsch_pdu_t);
    for (std::uint8_t i = 0; i < num_codewords; ++i) {
        const std::size_t codeword_offset = codewords_offset + (static_cast<std::size_t>(i) *
                                                                sizeof(scf_fapi_pdsch_codeword_t));
        auto *codeword = aerial::casts::assume_cast<scf_fapi_pdsch_codeword_t>(
                pdsch_span.subspan(codeword_offset).data());
        std::memset(codeword, 0, sizeof(scf_fapi_pdsch_codeword_t));
        codeword->mcs_index = 10;
        codeword->tb_size = 1000;
    }

    // Fill PDSCH end structure with RA Type 0 configuration
    const std::size_t codewords_size =
            static_cast<std::size_t>(num_codewords) * sizeof(scf_fapi_pdsch_codeword_t);
    const std::size_t end_offset = codewords_offset + codewords_size;
    auto *pdsch_end = aerial::casts::assume_cast<scf_fapi_pdsch_pdu_end_t>(
            pdsch_span.subspan(end_offset).data());
    std::memset(pdsch_end, 0, sizeof(scf_fapi_pdsch_pdu_end_t));
    pdsch_end->resource_alloc = 0; // RA Type 0
    pdsch_end->rb_start = tc.rb_start;
    pdsch_end->rb_size = tc.rb_size;
    pdsch_end->start_sym_index = tc.start_sym_index;
    pdsch_end->num_symbols = tc.num_symbols;
    pdsch_end->dmrs_ports = 0x000F; // 4 DMRS ports for port mask calculation
    std::memcpy(&pdsch_end->rb_bitmap[0], tc.rb_bitmap.data(), sizeof(pdsch_end->rb_bitmap));

    // Write minimal beamforming struct after pdsch_end
    const std::size_t bf_offset = end_offset + sizeof(scf_fapi_pdsch_pdu_end_t);
    write_beamforming_struct(pdsch_span.subspan(bf_offset), 0, 0);

    return buffer;
}

TEST(FindContiguousPrbChunksDl, PdschRaType0BitmapTableDriven) {
    const std::vector<PdschRaType0TestCase> test_cases = {
            // Empty bitmap with fallback to rb_start/rb_size
            {.description = "EmptyBitmap_FallbackToContiguous",
             .rb_bitmap = {0},
             .bwp_start = 0,
             .rb_start = 20,
             .rb_size = 100,
             .start_sym_index = 0,
             .num_symbols = 14,
             .expected_rb_ranges = {{20, 100}}},

            // Empty Type 0 bitmap uses the same BWP-relative contiguous fallback as Type 1
            {.description = "EmptyBitmap_FallbackWithBwpOffset",
             .rb_bitmap = {0},
             .bwp_start = 50,
             .rb_start = 20,
             .rb_size = 100,
             .start_sym_index = 0,
             .num_symbols = 14,
             .expected_rb_ranges = {{70, 100}}},

            // Full first byte (8 contiguous PRBs)
            {.description = "FirstByte_0xFF_8PRBs",
             .rb_bitmap = {0xFF, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                           0,    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
             .bwp_start = 0,
             .rb_start = 0,
             .rb_size = 0,
             .start_sym_index = 0,
             .num_symbols = 14,
             .expected_rb_ranges = {{0, 8}}},

            // Gap in middle (two disjoint ranges)
            {.description = "Gap_TwoRanges",
             .rb_bitmap = {0x0F, 0xF0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                           0,    0,    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
             .bwp_start = 0,
             .rb_start = 0,
             .rb_size = 0,
             .start_sym_index = 0,
             .num_symbols = 14,
             .expected_rb_ranges = {{0, 4}, {12, 4}}},

            // With BWP offset
            {.description = "WithBwpOffset_100",
             .rb_bitmap = {0xFF, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                           0,    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
             .bwp_start = 100,
             .rb_start = 0,
             .rb_size = 0,
             .start_sym_index = 2,
             .num_symbols = 12,
             .expected_rb_ranges = {{100, 8}}},

            // Full 273 PRBs
            {.description = "Full273PRBs",
             .rb_bitmap = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
                           0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
                           0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x01, 0},
             .bwp_start = 0,
             .rb_start = 0,
             .rb_size = 0,
             .start_sym_index = 0,
             .num_symbols = 14,
             .expected_rb_ranges = {{0, 273}}},
    };

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.description);

        const auto buffer = create_dl_tti_request_with_pdsch_ra_type0(tc);
        const auto *request =
                aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
        const EmptyUlDci empty_ul_dci{};

        std::vector<aerial::oran::PrbChunk> pdsch_chunks;
        reserve_test_chunks(pdsch_chunks);
        std::vector<aerial::oran::PrbChunk> chunks;
        reserve_test_chunks(chunks);
        const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
        const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_dl(
                *request,
                body_len,
                *empty_ul_dci.request,
                empty_ul_dci.body_len,
                make_dl_test_config(TEST_NUM_ANTENNA_PORTS),
                aerial::oran::SsbCase::CaseB,
                aerial::oran::SubcarrierSpacing::Scs30Khz,
                8,
                pdsch_chunks,
                chunks);

        ASSERT_FALSE(ec) << "Error: " << ec.message();
        ASSERT_EQ(chunks.size(), tc.expected_rb_ranges.size());

        for (std::size_t i = 0; i < tc.expected_rb_ranges.size(); ++i) {
            SCOPED_TRACE("Chunk " + std::to_string(i));
            const auto &expected = tc.expected_rb_ranges[i];
            EXPECT_EQ(chunks.at(i).rb_start, expected.rb_start);
            EXPECT_EQ(chunks.at(i).rb_size, expected.rb_size);
            EXPECT_EQ(chunks.at(i).channel_type, aerial::oran::ChannelType::Pdsch);
        }
    }
}

TEST(FindContiguousPrbChunksDl, PdschRaType0_EmptyBitmapFallsBackToContiguous) {
    // Type 0 PDU with empty bitmap but valid rb_size falls back to contiguous allocation
    const PdschRaType0TestCase tc{
            .description = "EmptyBitmap_Fallback",
            .rb_bitmap = {0},
            .bwp_start = 0,
            .rb_start = 20,
            .rb_size = 100,
            .start_sym_index = 0,
            .num_symbols = 14,
            .expected_rb_ranges = {{20, 100}}};

    const auto buffer = create_dl_tti_request_with_pdsch_ra_type0(tc);
    const auto *request = aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
    const EmptyUlDci empty_ul_dci{};

    std::vector<aerial::oran::PrbChunk> pdsch_chunks;
    reserve_test_chunks(pdsch_chunks);
    std::vector<aerial::oran::PrbChunk> chunks;
    reserve_test_chunks(chunks);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_dl(
            *request,
            body_len,
            *empty_ul_dci.request,
            empty_ul_dci.body_len,
            make_dl_test_config(TEST_NUM_ANTENNA_PORTS),
            aerial::oran::SsbCase::CaseB,
            aerial::oran::SubcarrierSpacing::Scs30Khz,
            4,
            pdsch_chunks,
            chunks);

    ASSERT_FALSE(ec) << "Error: " << ec.message();
    ASSERT_EQ(chunks.size(), 1U);
    EXPECT_EQ(chunks.at(0).rb_start, 20U);
    EXPECT_EQ(chunks.at(0).rb_size, 100U);
}

TEST(FindContiguousPrbChunksDl, PdschRaType0_WithCsiRsOverlap) {
    // RA Type 0 PDSCH with CSI-RS overlapping - verifies bitmap + mux interaction
    std::array<std::uint8_t, 36> rb_bitmap{};
    for (std::size_t i = 0; i < 12; ++i) { // PRBs 0-95
        rb_bitmap.at(i) = 0xFF;
    }
    const PdschRaType0TestCase tc{
            .description = "RaType0_WithCsiRsOverlap",
            .rb_bitmap = rb_bitmap,
            .bwp_start = 0,
            .rb_start = 0,
            .rb_size = 96,
            .start_sym_index = 0,
            .num_symbols = 14,
            .expected_rb_ranges = {{0, 96}}};

    // Build RA Type 0 PDSCH, then append CSI-RS PDU
    auto buffer = create_dl_tti_request_with_pdsch_ra_type0(tc);
    constexpr std::size_t PDU_HEADER_SIZE = 2 * sizeof(std::uint16_t);
    constexpr std::size_t CSIRS_TOTAL_SIZE = PDU_HEADER_SIZE + sizeof(scf_fapi_csi_rsi_pdu_t);
    const std::size_t csirs_offset = buffer.size();
    buffer.resize(buffer.size() + CSIRS_TOTAL_SIZE);

    auto *request = aerial::casts::assume_cast<scf_fapi_dl_tti_req_t>(buffer.data());
    request->num_pdus = 2;

    auto pdu_span = std::span{buffer}.subspan(csirs_offset);
    auto pdu_type = static_cast<std::uint16_t>(DL_TTI_PDU_TYPE_CSI_RS);
    std::memcpy(pdu_span.data(), &pdu_type, sizeof(std::uint16_t));
    auto pdu_size = static_cast<std::uint16_t>(CSIRS_TOTAL_SIZE);
    std::memcpy(pdu_span.subspan(sizeof(std::uint16_t)).data(), &pdu_size, sizeof(std::uint16_t));
    const auto csirs_pdu = create_basic_csirs_pdu(CsiRsPduParams{
            .row = 4, .freq_domain = 0x0001, .sym_l0 = 4, .start_rb = 40, .num_of_rbs = 20});
    std::memcpy(
            pdu_span.subspan(PDU_HEADER_SIZE).data(), &csirs_pdu, sizeof(scf_fapi_csi_rsi_pdu_t));

    const EmptyUlDci empty_ul_dci{};
    std::vector<aerial::oran::PrbChunk> pdsch_chunks;
    reserve_test_chunks(pdsch_chunks);
    std::vector<aerial::oran::PrbChunk> chunks;
    reserve_test_chunks(chunks);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_dl(
            *request,
            body_len,
            *empty_ul_dci.request,
            empty_ul_dci.body_len,
            make_dl_test_config(TEST_NUM_ANTENNA_PORTS),
            aerial::oran::SsbCase::CaseB,
            aerial::oran::SubcarrierSpacing::Scs30Khz,
            8,
            pdsch_chunks,
            chunks);

    ASSERT_FALSE(ec) << "Error: " << ec.message();
    // Verify mux occurred
    bool found_mux = false;
    for (const auto &chunk : chunks) {
        if (chunk.pdsch_csi_mux_id != 0) {
            found_mux = true;
            break;
        }
    }
    EXPECT_TRUE(found_mux) << "RA Type 0 PDSCH should create mux with overlapping CSI-RS";
}

// ============================================================================
// SSB Extraction Tests
// ============================================================================

TEST(FindContiguousPrbChunksDl, SsbAllocationTableDriven) {
    // NOTE: expected_start_symbol is symbol_in_slot (0-13), not symbol_in_half_frame
    const std::vector<SsbTestCase> test_cases = {
            // Case A, L_max=4: symbols {2, 8, 16, 22} in half-frame -> slot symbols {2, 8, 2, 8}
            // beam_mapping=0 because bf_enabled=false in make_dl_test_config
            {.description = "CaseA_Block0_Lmax4",
             .ssb_case = aerial::oran::SsbCase::CaseA,
             .ssb_subcarrier_spacing = aerial::oran::SubcarrierSpacing::Scs15Khz,
             .ssb_block_index = 0,
             .l_max = 4,
             .expected_start_symbol = 2},
            {.description = "CaseA_Block1_Lmax4",
             .ssb_case = aerial::oran::SsbCase::CaseA,
             .ssb_subcarrier_spacing = aerial::oran::SubcarrierSpacing::Scs15Khz,
             .ssb_block_index = 1,
             .l_max = 4,
             .expected_start_symbol = 8},
            {.description = "CaseA_Block2_Lmax4",
             .ssb_case = aerial::oran::SsbCase::CaseA,
             .ssb_subcarrier_spacing = aerial::oran::SubcarrierSpacing::Scs15Khz,
             .ssb_block_index = 2,
             .l_max = 4,
             .expected_start_symbol = 2},
            {.description = "CaseA_Block3_Lmax4",
             .ssb_case = aerial::oran::SsbCase::CaseA,
             .ssb_subcarrier_spacing = aerial::oran::SubcarrierSpacing::Scs15Khz,
             .ssb_block_index = 3,
             .l_max = 4,
             .expected_start_symbol = 8},
            // Case B: symbols {4, 8, 16, 20} in half-frame -> slot symbols {4, 8, 2, 6}
            {.description = "CaseB_Block0_Lmax4",
             .ssb_case = aerial::oran::SsbCase::CaseB,
             .ssb_subcarrier_spacing = aerial::oran::SubcarrierSpacing::Scs30Khz,
             .ssb_block_index = 0,
             .l_max = 4,
             .expected_start_symbol = 4},
            {.description = "CaseB_Block1_Lmax4",
             .ssb_case = aerial::oran::SsbCase::CaseB,
             .ssb_subcarrier_spacing = aerial::oran::SubcarrierSpacing::Scs30Khz,
             .ssb_block_index = 1,
             .l_max = 4,
             .expected_start_symbol = 8},
            // Case C: symbols {2, 8, 16, 22} same as Case A
            {.description = "CaseC_Block0_Lmax4",
             .ssb_case = aerial::oran::SsbCase::CaseC,
             .ssb_subcarrier_spacing = aerial::oran::SubcarrierSpacing::Scs30Khz,
             .ssb_block_index = 0,
             .l_max = 4,
             .expected_start_symbol = 2},
            {.description = "CaseC_Scs30_OffsetPointA100_Kssb6",
             .ssb_case = aerial::oran::SsbCase::CaseC,
             .ssb_subcarrier_spacing = aerial::oran::SubcarrierSpacing::Scs30Khz,
             .ssb_block_index = 0,
             .l_max = 4,
             .ssb_offset_point_a = 100,
             .ssb_subcarrier_offset = 6,
             .expected_start_symbol = 2,
             .expected_rb_start = 50,
             .expected_rb_size = 21},
            {.description = "CaseA_Scs15_ConfigNumerologyStillScs30",
             .ssb_case = aerial::oran::SsbCase::CaseA,
             .ssb_subcarrier_spacing = aerial::oran::SubcarrierSpacing::Scs15Khz,
             .ssb_block_index = 0,
             .l_max = 4,
             .ssb_offset_point_a = 100,
             .ssb_subcarrier_offset = 5,
             .expected_start_symbol = 2,
             .expected_rb_start = 100,
             .expected_rb_size = 21},
            {.description = "CaseC_Scs30_BfEnabledUsesPrgSize",
             .ssb_case = aerial::oran::SsbCase::CaseC,
             .ssb_subcarrier_spacing = aerial::oran::SubcarrierSpacing::Scs30Khz,
             .ssb_block_index = 0,
             .l_max = 4,
             .ssb_offset_point_a = 100,
             .ssb_subcarrier_offset = 6,
             .dig_bf_interfaces = 1,
             .bf_enabled = true,
             .expected_start_symbol = 2,
             .expected_rb_start = 50,
             .expected_rb_size =
                     static_cast<std::uint16_t>(aerial::oran::MAX_PRBS_FR1_100MHZ + 1U)},
            // Error cases
            {.description = "InvalidBlockIndex_4_Lmax4",
             .ssb_case = aerial::oran::SsbCase::CaseA,
             .ssb_subcarrier_spacing = aerial::oran::SubcarrierSpacing::Scs15Khz,
             .ssb_block_index = 4,
             .l_max = 4,
             .expect_error = true},
            {.description = "InvalidBlockIndex_8_Lmax8",
             .ssb_case = aerial::oran::SsbCase::CaseA,
             .ssb_subcarrier_spacing = aerial::oran::SubcarrierSpacing::Scs15Khz,
             .ssb_block_index = 8,
             .l_max = 8,
             .expect_error = true},
    };

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.description);

        const auto buffer = create_dl_tti_request_with_ssb(SsbPduParams{
                .ssb_block_index = tc.ssb_block_index,
                .ssb_offset_point_a = tc.ssb_offset_point_a,
                .ssb_subcarrier_offset = tc.ssb_subcarrier_offset,
                .dig_bf_interfaces = tc.dig_bf_interfaces});
        const auto *request =
                aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
        const EmptyUlDci empty_ul_dci{};

        std::vector<aerial::oran::PrbChunk> pdsch_chunks;
        reserve_test_chunks(pdsch_chunks);
        std::vector<aerial::oran::PrbChunk> chunks;
        reserve_test_chunks(chunks);
        const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
        auto config = make_dl_test_config(TEST_NUM_ANTENNA_PORTS);
        config.port_mask_config.bf_enabled = tc.bf_enabled;
        const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_dl(
                *request,
                body_len,
                *empty_ul_dci.request,
                empty_ul_dci.body_len,
                config,
                tc.ssb_case,
                tc.ssb_subcarrier_spacing,
                tc.l_max,
                pdsch_chunks,
                chunks);

        if (tc.expect_error) {
            EXPECT_TRUE(ec) << "Expected error but got success";
            EXPECT_EQ(ec, aerial::oran::OranErrc::InvalidSsbBlockIndex);
        } else {
            ASSERT_FALSE(ec) << "Error: " << ec.message();
            ASSERT_EQ(chunks.size(), 1U);
            EXPECT_EQ(chunks.at(0).channel_type, aerial::oran::ChannelType::Ssb);
            EXPECT_EQ(chunks.at(0).start_symbol_index, tc.expected_start_symbol);
            EXPECT_EQ(chunks.at(0).beam_mapping, tc.expected_beam_mapping);
            EXPECT_EQ(chunks.at(0).rb_start, tc.expected_rb_start);
            EXPECT_EQ(chunks.at(0).rb_size, tc.expected_rb_size);
            EXPECT_EQ(chunks.at(0).num_of_symbols, 4); // SSB is always 4 symbols
            EXPECT_EQ(chunks.at(0).bfw.static_prg_size, aerial::oran::MAX_PRBS_FR1_100MHZ);
            EXPECT_EQ(chunks.at(0).bfw.static_num_prgs, 1);
        }
    }
}

// ============================================================================
// PDCCH/CORESET Extraction Tests
// ============================================================================

TEST(FindContiguousPrbChunksDl, PdcchCoresetAllocationTableDriven) {
    const std::vector<PdcchTestCase> test_cases = {
            // Single 6-RB group at start (bit 0 = MSB of byte 0)
            {"SingleRbGroup_Start", {0x80, 0, 0, 0, 0, 0}, 0, 3, 0, 0, 6},
            // Two contiguous 6-RB groups
            {"TwoRbGroups_Contiguous", {0xC0, 0, 0, 0, 0, 0}, 0, 2, 0, 0, 12},
            // Four 6-RB groups
            {"FourRbGroups", {0xF0, 0, 0, 0, 0, 0}, 0, 3, 0, 0, 24},
            // With BWP offset
            {"WithBwpOffset", {0x80, 0, 0, 0, 0, 0}, 0, 3, 50, 50, 6},
            // Different duration
            {"Duration1Symbol", {0x80, 0, 0, 0, 0, 0}, 2, 1, 0, 0, 6},
    };

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.description);

        const auto buffer = create_dl_tti_request_with_pdcch(PdcchPduParams{
                .freq_domain_resource = tc.freq_domain_resource,
                .start_sym_index = tc.start_sym_index,
                .duration_sym = tc.duration_sym,
                .bwp_start = tc.bwp_start});
        const auto *request =
                aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
        const EmptyUlDci empty_ul_dci{};

        std::vector<aerial::oran::PrbChunk> pdsch_chunks;
        reserve_test_chunks(pdsch_chunks);
        std::vector<aerial::oran::PrbChunk> chunks;
        reserve_test_chunks(chunks);
        const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
        // Use CaseC to vary SSB case coverage (no SSB in PDCCH tests)
        const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_dl(
                *request,
                body_len,
                *empty_ul_dci.request,
                empty_ul_dci.body_len,
                make_dl_test_config(TEST_NUM_ANTENNA_PORTS),
                aerial::oran::SsbCase::CaseC,
                aerial::oran::SubcarrierSpacing::Scs30Khz,
                4,
                pdsch_chunks,
                chunks);

        ASSERT_FALSE(ec) << "Error: " << ec.message();
        ASSERT_EQ(chunks.size(), 1U);
        EXPECT_EQ(chunks.at(0).channel_type, aerial::oran::ChannelType::Pdcch);
        EXPECT_EQ(chunks.at(0).rb_start, tc.expected_rb_start);
        EXPECT_EQ(chunks.at(0).rb_size, tc.expected_rb_size);
        EXPECT_EQ(chunks.at(0).start_symbol_index, tc.start_sym_index);
        EXPECT_EQ(chunks.at(0).num_of_symbols, tc.duration_sym);
        // No DCI in these test cases → no BF struct → default bfw
        EXPECT_EQ(chunks.at(0).bfw, aerial::oran::PrbChunk::BfwChunkState{});
    }
}

TEST(FindContiguousPrbChunksDl, PdcchNonBfDciUsesSinglePortMask) {
    const auto buffer = create_dl_tti_request_with_pdcch(PdcchPduParams{
            .freq_domain_resource = {0xF0, 0, 0, 0, 0, 0},
            .start_sym_index = 0,
            .duration_sym = 1,
            .num_dl_dci = 1});
    const auto *request = aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
    const EmptyUlDci empty_ul_dci{};

    std::vector<aerial::oran::PrbChunk> pdsch_chunks;
    reserve_test_chunks(pdsch_chunks);
    std::vector<aerial::oran::PrbChunk> chunks;
    reserve_test_chunks(chunks);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_dl(
            *request,
            body_len,
            *empty_ul_dci.request,
            empty_ul_dci.body_len,
            make_dl_test_config(TEST_NUM_ANTENNA_PORTS),
            aerial::oran::SsbCase::CaseC,
            aerial::oran::SubcarrierSpacing::Scs30Khz,
            4,
            pdsch_chunks,
            chunks);

    ASSERT_FALSE(ec) << "Error: " << ec.message();
    ASSERT_EQ(chunks.size(), 1U);
    EXPECT_EQ(chunks.at(0).channel_type, aerial::oran::ChannelType::Pdcch);
    EXPECT_EQ(chunks.at(0).port_mask, std::uint64_t{1});
}

TEST(FindContiguousPrbChunksDl, PdcchBfEnabledZeroStreamDciReturnsPortMaskError) {
    const auto buffer = create_dl_tti_request_with_pdcch(PdcchPduParams{
            .freq_domain_resource = {0xF0, 0, 0, 0, 0, 0},
            .start_sym_index = 0,
            .duration_sym = 1,
            .num_dl_dci = 1});
    const auto *request = aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
    const EmptyUlDci empty_ul_dci{};

    std::vector<aerial::oran::PrbChunk> pdsch_chunks;
    reserve_test_chunks(pdsch_chunks);
    std::vector<aerial::oran::PrbChunk> chunks;
    reserve_test_chunks(chunks);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_dl(
            *request,
            body_len,
            *empty_ul_dci.request,
            empty_ul_dci.body_len,
            make_dl_bf_config(TEST_NUM_ANTENNA_PORTS),
            aerial::oran::SsbCase::CaseC,
            aerial::oran::SubcarrierSpacing::Scs30Khz,
            4,
            pdsch_chunks,
            chunks);

    EXPECT_EQ(ec, aerial::oran::OranErrc::PortMaskDigBfStreamsZero);
}

TEST(FindContiguousPrbChunksDl, PdcchPartialDciParseIsRejected) {
    auto buffer = create_dl_tti_request_with_pdcch(PdcchPduParams{
            .freq_domain_resource = {0xF0, 0, 0, 0, 0, 0},
            .start_sym_index = 0,
            .duration_sym = 1,
            .num_dl_dci = 1});
    constexpr std::size_t PDCCH_OFF = sizeof(scf_fapi_dl_tti_req_t) + (2U * sizeof(std::uint16_t));
    auto *pdcch_pdu = aerial::casts::assume_cast<scf_fapi_pdcch_pdu_t>(
            std::span{buffer}.subspan(PDCCH_OFF).data());
    pdcch_pdu->num_dl_dci = 2;

    const auto *request = aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
    const EmptyUlDci empty_ul_dci{};

    std::vector<aerial::oran::PrbChunk> pdsch_chunks;
    reserve_test_chunks(pdsch_chunks);
    std::vector<aerial::oran::PrbChunk> chunks;
    reserve_test_chunks(chunks);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_dl(
            *request,
            body_len,
            *empty_ul_dci.request,
            empty_ul_dci.body_len,
            make_dl_test_config(TEST_NUM_ANTENNA_PORTS),
            aerial::oran::SsbCase::CaseC,
            aerial::oran::SubcarrierSpacing::Scs30Khz,
            4,
            pdsch_chunks,
            chunks);

    EXPECT_EQ(ec, aerial::oran::OranErrc::InvalidParameter);
}

// ============================================================================
// CSI-RS Extraction Tests
// ============================================================================

TEST(FindContiguousPrbChunksDl, CsiRsAllocationTableDriven) {
    const std::vector<CsiRsTestCase> test_cases = {
            // Row 1 (TRS pattern)
            {"Row1_TRS", 1, 0x0001, 4, 0, 0, 52, false},
            // Row 2 (1 port)
            {"Row2_SingleRe", 2, 0x0001, 6, 0, 0, 52, false},
            // Row 3 (2 ports, CDM2)
            {"Row3_CDM2", 3, 0x01, 5, 0, 0, 52, false},
            // Invalid row 0
            {"InvalidRow_0", 0, 0x01, 4, 0, 0, 52, true},
            // Invalid row 19
            {"InvalidRow_19", 19, 0x01, 4, 0, 0, 52, true},
    };

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.description);

        const auto buffer = create_dl_tti_request_with_csirs(CsiRsPduParams{
                .row = tc.row,
                .freq_domain = tc.freq_domain,
                .sym_l0 = tc.sym_l0,
                .sym_l1 = tc.sym_l1,
                .start_rb = tc.start_rb,
                .num_of_rbs = tc.num_of_rbs});
        const auto *request =
                aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
        const EmptyUlDci empty_ul_dci{};

        std::vector<aerial::oran::PrbChunk> pdsch_chunks;
        reserve_test_chunks(pdsch_chunks);
        std::vector<aerial::oran::PrbChunk> chunks;
        reserve_test_chunks(chunks);
        const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
        // Use CaseB with L_max=8 to vary SSB case coverage (no SSB in CSI-RS tests)
        const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_dl(
                *request,
                body_len,
                *empty_ul_dci.request,
                empty_ul_dci.body_len,
                make_dl_test_config(TEST_NUM_ANTENNA_PORTS),
                aerial::oran::SsbCase::CaseB,
                aerial::oran::SubcarrierSpacing::Scs30Khz,
                8,
                pdsch_chunks,
                chunks);

        if (tc.expect_error) {
            EXPECT_TRUE(ec) << "Expected error but got success";
            EXPECT_EQ(ec, aerial::oran::OranErrc::InvalidCsiRsConfig);
        } else {
            ASSERT_FALSE(ec) << "Error: " << ec.message();
            ASSERT_EQ(chunks.size(), 1U);
            EXPECT_EQ(chunks.at(0).channel_type, aerial::oran::ChannelType::CsiRs);
            EXPECT_EQ(chunks.at(0).rb_start, tc.start_rb);
            EXPECT_EQ(chunks.at(0).rb_size, tc.num_of_rbs);
        }
    }
}

// ============================================================================
// CSI-RS Alternate PRB (rb=1) Tests
// ============================================================================

/// CSI-RS alternate PRB test case for chunk extraction
struct CsiRsAlternatePrbChunkTestCase final {
    std::string_view description;
    aerial::oran::CsiRsFreqDensity csi_rs_density{};
    std::uint16_t start_rb{};
    std::uint16_t num_of_rbs{};
    std::uint8_t row{};
    bool expected_uses_alt_prb{};
};

TEST(FindContiguousPrbChunksDl, CsiRsAlternatePrbChunkExtractionTableDriven) {
    const std::vector<CsiRsAlternatePrbChunkTestCase> test_cases = {
            // Density 0.5 even PRBs - uses alternate PRB
            {"Density0.5Even_52PRB", aerial::oran::CsiRsFreqDensity::Dot5Even, 0, 52, 4, true},

            // Density 0.5 odd PRBs - uses alternate PRB
            {"Density0.5Odd_52PRB", aerial::oran::CsiRsFreqDensity::Dot5Odd, 0, 52, 4, true},

            // Density 1.0 (every PRB) - does NOT use alternate PRB
            {"Density1.0_52PRB", aerial::oran::CsiRsFreqDensity::One, 0, 52, 4, false},

            // Density 3.0 (TRS) - does NOT use alternate PRB
            {"Density3.0_TRS", aerial::oran::CsiRsFreqDensity::Three, 0, 52, 1, false},

            // With offset
            {"Density0.5Even_Offset100",
             aerial::oran::CsiRsFreqDensity::Dot5Even,
             100,
             50,
             4,
             true},
            {"Density1.0_Offset100", aerial::oran::CsiRsFreqDensity::One, 100, 50, 4, false},
    };

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.description);

        const auto buffer = create_dl_tti_request_with_csirs(CsiRsPduParams{
                .row = tc.row,
                .freq_domain = 0x0001,
                .sym_l0 = 4,
                .sym_l1 = 0,
                .start_rb = tc.start_rb,
                .num_of_rbs = tc.num_of_rbs,
                .csi_rs_density = tc.csi_rs_density});
        const auto *request =
                aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
        const EmptyUlDci empty_ul_dci{};

        std::vector<aerial::oran::PrbChunk> pdsch_chunks;
        reserve_test_chunks(pdsch_chunks);
        std::vector<aerial::oran::PrbChunk> chunks;
        reserve_test_chunks(chunks);
        const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
        const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_dl(
                *request,
                body_len,
                *empty_ul_dci.request,
                empty_ul_dci.body_len,
                make_dl_test_config(TEST_NUM_ANTENNA_PORTS),
                aerial::oran::SsbCase::CaseB,
                aerial::oran::SubcarrierSpacing::Scs30Khz,
                8,
                pdsch_chunks,
                chunks);

        ASSERT_FALSE(ec) << "Error: " << ec.message();
        ASSERT_GE(chunks.size(), 1U);

        // Verify freq_density was captured correctly on all per-port chunks
        for (const auto &chunk : chunks) {
            EXPECT_EQ(chunk.channel_type, aerial::oran::ChannelType::CsiRs);
            EXPECT_EQ(chunk.freq_density, tc.csi_rs_density);
            EXPECT_EQ(
                    aerial::oran::uses_alternate_prb(chunk.freq_density), tc.expected_uses_alt_prb);
        }
    }
}

TEST(FindContiguousPrbChunksDl, CsiRsDifferentDensitiesDoNotMerge) {
    // CSI-RS with different densities should not merge even if contiguous
    // This verifies the can_merge_chunks() check for freq_density

    // Create request with two CSI-RS PDUs: one density 1.0, one density 0.5
    // For simplicity, test by checking that chunks with different freq_density sort separately
    const auto buffer1 = create_dl_tti_request_with_csirs(CsiRsPduParams{
            .row = 4,
            .freq_domain = 0x0001,
            .sym_l0 = 4,
            .sym_l1 = 0,
            .start_rb = 0,
            .num_of_rbs = 50,
            .csi_rs_density = aerial::oran::CsiRsFreqDensity::One});
    const auto *request1 = aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer1.data());
    const EmptyUlDci empty_ul_dci{};

    std::vector<aerial::oran::PrbChunk> pdsch_chunks1;
    reserve_test_chunks(pdsch_chunks1);
    std::vector<aerial::oran::PrbChunk> chunks1;
    reserve_test_chunks(chunks1);
    const std::size_t body_len1 = buffer1.size() - sizeof(scf_fapi_body_header_t);
    auto ec = aerial::oran::find_contiguous_prb_chunks_dl(
            *request1,
            body_len1,
            *empty_ul_dci.request,
            empty_ul_dci.body_len,
            make_dl_test_config(TEST_NUM_ANTENNA_PORTS),
            aerial::oran::SsbCase::CaseB,
            aerial::oran::SubcarrierSpacing::Scs30Khz,
            8,
            pdsch_chunks1,
            chunks1);
    ASSERT_FALSE(ec);
    ASSERT_GE(chunks1.size(), 1U);
    EXPECT_EQ(chunks1.at(0).freq_density, aerial::oran::CsiRsFreqDensity::One);

    const auto buffer2 = create_dl_tti_request_with_csirs(CsiRsPduParams{
            .row = 4,
            .freq_domain = 0x0001,
            .sym_l0 = 4,
            .sym_l1 = 0,
            .start_rb = 50,
            .num_of_rbs = 50,
            .csi_rs_density = aerial::oran::CsiRsFreqDensity::Dot5Even});
    const auto *request2 = aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer2.data());

    std::vector<aerial::oran::PrbChunk> pdsch_chunks2;
    reserve_test_chunks(pdsch_chunks2);
    std::vector<aerial::oran::PrbChunk> chunks2;
    reserve_test_chunks(chunks2);
    const std::size_t body_len2 = buffer2.size() - sizeof(scf_fapi_body_header_t);
    ec = aerial::oran::find_contiguous_prb_chunks_dl(
            *request2,
            body_len2,
            *empty_ul_dci.request,
            empty_ul_dci.body_len,
            make_dl_test_config(TEST_NUM_ANTENNA_PORTS),
            aerial::oran::SsbCase::CaseB,
            aerial::oran::SubcarrierSpacing::Scs30Khz,
            8,
            pdsch_chunks2,
            chunks2);
    ASSERT_FALSE(ec);
    ASSERT_GE(chunks2.size(), 1U);
    EXPECT_EQ(chunks2.at(0).freq_density, aerial::oran::CsiRsFreqDensity::Dot5Even);

    // Verify the two chunks would NOT merge due to different freq_density
    // Create combined chunks and run merge (use first chunk from each as representative)
    std::vector<aerial::oran::PrbChunk> combined_chunks;
    reserve_test_chunks(combined_chunks);
    combined_chunks.push_back(chunks1.at(0));
    combined_chunks.push_back(chunks2.at(0));

    const auto merge_result = aerial::oran::sort_and_merge_prb_chunks(combined_chunks);
    ASSERT_TRUE(merge_result.has_value()) << merge_result.error().message();
    combined_chunks.resize(*merge_result);

    // Should remain 2 separate chunks (not merged)
    EXPECT_EQ(combined_chunks.size(), 2U) << "Chunks with different freq_density should not merge";
}

TEST(FindContiguousPrbChunksDl, NonCsiRsChannelsAlwaysUseDefaultDensity) {
    // Verify PDSCH, PDCCH, SSB always have default freq_density (One) which maps to rb=0

    // PDSCH
    {
        const auto buffer = create_dl_tti_request_with_pdsch(PdschPduParams{
                .rb_start = 0, .rb_size = 50, .start_sym_index = 0, .num_symbols = 14});
        const auto *request =
                aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
        const EmptyUlDci empty_ul_dci{};

        std::vector<aerial::oran::PrbChunk> pdsch_chunks;
        reserve_test_chunks(pdsch_chunks);
        std::vector<aerial::oran::PrbChunk> chunks;
        reserve_test_chunks(chunks);
        const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
        const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_dl(
                *request,
                body_len,
                *empty_ul_dci.request,
                empty_ul_dci.body_len,
                make_dl_test_config(TEST_NUM_ANTENNA_PORTS),
                aerial::oran::SsbCase::CaseB,
                aerial::oran::SubcarrierSpacing::Scs30Khz,
                8,
                pdsch_chunks,
                chunks);

        ASSERT_FALSE(ec);
        ASSERT_EQ(chunks.size(), 1U);
        EXPECT_EQ(chunks.at(0).freq_density, aerial::oran::CsiRsFreqDensity::One)
                << "PDSCH should have default density (One)";
        EXPECT_FALSE(aerial::oran::uses_alternate_prb(chunks.at(0).freq_density))
                << "PDSCH should never use alternate PRB";
    }

    // SSB
    {
        const auto buffer = create_dl_tti_request_with_ssb(
                SsbPduParams{.ssb_block_index = 0, .ssb_offset_point_a = 0});
        const auto *request =
                aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
        const EmptyUlDci empty_ul_dci{};

        std::vector<aerial::oran::PrbChunk> pdsch_chunks;
        reserve_test_chunks(pdsch_chunks);
        std::vector<aerial::oran::PrbChunk> chunks;
        reserve_test_chunks(chunks);
        const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
        const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_dl(
                *request,
                body_len,
                *empty_ul_dci.request,
                empty_ul_dci.body_len,
                make_dl_test_config(TEST_NUM_ANTENNA_PORTS),
                aerial::oran::SsbCase::CaseB,
                aerial::oran::SubcarrierSpacing::Scs30Khz,
                4,
                pdsch_chunks,
                chunks);

        ASSERT_FALSE(ec);
        ASSERT_EQ(chunks.size(), 1U);
        EXPECT_EQ(chunks.at(0).freq_density, aerial::oran::CsiRsFreqDensity::One)
                << "SSB should have default density (One)";
        EXPECT_FALSE(aerial::oran::uses_alternate_prb(chunks.at(0).freq_density))
                << "SSB should never use alternate PRB";
    }

    // PDCCH
    {
        const auto buffer = create_dl_tti_request_with_pdcch(PdcchPduParams{
                .freq_domain_resource = {0x80, 0, 0, 0, 0, 0},
                .start_sym_index = 0,
                .duration_sym = 3,
                .bwp_start = 0});
        const auto *request =
                aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
        const EmptyUlDci empty_ul_dci{};

        std::vector<aerial::oran::PrbChunk> pdsch_chunks;
        reserve_test_chunks(pdsch_chunks);
        std::vector<aerial::oran::PrbChunk> chunks;
        reserve_test_chunks(chunks);
        const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
        const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_dl(
                *request,
                body_len,
                *empty_ul_dci.request,
                empty_ul_dci.body_len,
                make_dl_test_config(TEST_NUM_ANTENNA_PORTS),
                aerial::oran::SsbCase::CaseB,
                aerial::oran::SubcarrierSpacing::Scs30Khz,
                8,
                pdsch_chunks,
                chunks);

        ASSERT_FALSE(ec);
        ASSERT_EQ(chunks.size(), 1U);
        EXPECT_EQ(chunks.at(0).freq_density, aerial::oran::CsiRsFreqDensity::One)
                << "PDCCH should have default density (One)";
        EXPECT_FALSE(aerial::oran::uses_alternate_prb(chunks.at(0).freq_density))
                << "PDCCH should never use alternate PRB";
    }
}

/// Create DL_TTI request with multiple PDSCH PDUs for merging tests
std::vector<std::uint8_t> create_dl_tti_request_with_multiple_pdsch(
        const std::vector<std::tuple<std::uint16_t, std::uint16_t, std::uint8_t, std::uint8_t>>
                &allocations) {
    constexpr std::size_t HEADER_SIZE = sizeof(scf_fapi_dl_tti_req_t);
    constexpr std::size_t PDU_HEADER_SIZE = 2 * sizeof(std::uint16_t);
    const std::size_t pdu_config_size = get_pdsch_pdu_total_size();
    const std::size_t pdu_total_size = PDU_HEADER_SIZE + pdu_config_size;
    const std::size_t total_pdu_payload = allocations.size() * pdu_total_size;
    const std::size_t total_size = HEADER_SIZE + total_pdu_payload;

    std::vector<std::uint8_t> buffer(total_size, 0);

    const gsl_lite::not_null<scf_fapi_dl_tti_req_t *> request{
            aerial::casts::assume_cast<scf_fapi_dl_tti_req_t>(buffer.data())};
    request->sfn = 100;
    request->slot = 5;
    request->num_pdus = static_cast<std::uint8_t>(allocations.size());
    request->ngroup = 0;

    std::size_t offset = HEADER_SIZE;
    for (const auto &[rb_start, rb_size, start_sym, num_sym] : allocations) {
        auto pdu_span = std::span{buffer}.subspan(offset);
        const auto pdu_type = static_cast<std::uint16_t>(DL_TTI_PDU_TYPE_PDSCH);
        std::memcpy(pdu_span.data(), &pdu_type, sizeof(std::uint16_t));
        const auto pdu_size_field = static_cast<std::uint16_t>(pdu_total_size);
        std::memcpy(
                pdu_span.subspan(sizeof(std::uint16_t)).data(),
                &pdu_size_field,
                sizeof(std::uint16_t));
        offset += PDU_HEADER_SIZE;

        create_basic_pdsch_pdu(
                std::span{buffer}.subspan(offset),
                PdschPduParams{
                        .rb_start = rb_start,
                        .rb_size = rb_size,
                        .start_sym_index = start_sym,
                        .num_symbols = num_sym});
        offset += pdu_config_size;
    }

    return buffer;
}

/// Multiple PDSCH test case for merging behavior
struct MultiplePdschTestCase final {
    std::string_view description;
    std::vector<std::tuple<std::uint16_t, std::uint16_t, std::uint8_t, std::uint8_t>> allocations;
    std::size_t expected_chunks{};
    std::vector<std::tuple<std::uint16_t, std::uint16_t>>
            expected_rb_ranges; //!< {rb_start, rb_size}
};

TEST(FindContiguousPrbChunksDl, MultiplePdschMergingTableDriven) {
    const std::vector<MultiplePdschTestCase> test_cases = {
            {"TwoContiguous_Merge", {{0, 50, 0, 14}, {50, 50, 0, 14}}, 1, {{0, 100}}},

            {"TwoNonContiguous_NoMerge",
             {{0, 50, 0, 14}, {100, 50, 0, 14}},
             2,
             {{0, 50}, {100, 50}}},

            {"ThreeContiguous_MergeAll",
             {{0, 30, 0, 14}, {30, 30, 0, 14}, {60, 30, 0, 14}},
             1,
             {{0, 90}}},

            {"DifferentSymbols_NoMerge", {{0, 50, 0, 7}, {0, 50, 7, 7}}, 2, {{0, 50}, {0, 50}}},

            {"UnsortedInput_SortAndMerge",
             {{100, 50, 0, 14}, {0, 50, 0, 14}, {50, 50, 0, 14}},
             1,
             {{0, 150}}},

            {"GapInMiddle_TwoChunks",
             {{0, 50, 0, 14}, {50, 50, 0, 14}, {150, 50, 0, 14}},
             2,
             {{0, 100}, {150, 50}}},

            // Overlapping allocations - same time/freq resources merge into one
            {"IdenticalAllocations_Merge", {{0, 50, 0, 14}, {0, 50, 0, 14}}, 1, {{0, 50}}},

            {"PartialOverlap_MergeUnion", {{0, 50, 0, 14}, {25, 50, 0, 14}}, 1, {{0, 75}}},

            {"FullyContained_MergeToLarger", {{0, 100, 0, 14}, {25, 50, 0, 14}}, 1, {{0, 100}}},
    };

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.description);

        const auto buffer = create_dl_tti_request_with_multiple_pdsch(tc.allocations);
        const auto *request =
                aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());

        const EmptyUlDci empty_ul_dci{};
        std::vector<aerial::oran::PrbChunk> pdsch_chunks;
        reserve_test_chunks(pdsch_chunks);
        std::vector<aerial::oran::PrbChunk> chunks;
        reserve_test_chunks(chunks);
        const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
        // Use CaseC to vary SSB case coverage (no SSB in PDSCH merging tests)
        const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_dl(
                *request,
                body_len,
                *empty_ul_dci.request,
                empty_ul_dci.body_len,
                make_dl_test_config(TEST_NUM_ANTENNA_PORTS),
                aerial::oran::SsbCase::CaseC,
                aerial::oran::SubcarrierSpacing::Scs30Khz,
                4,
                pdsch_chunks,
                chunks);

        ASSERT_FALSE(ec) << "Error: " << ec.message();
        ASSERT_EQ(chunks.size(), tc.expected_chunks);

        for (std::size_t i = 0; i < tc.expected_rb_ranges.size() && i < chunks.size(); ++i) {
            SCOPED_TRACE(fmt::format("Chunk {}", i));
            const auto &[expected_rb_start, expected_rb_size] = tc.expected_rb_ranges[i];
            EXPECT_EQ(chunks.at(i).rb_start, expected_rb_start);
            EXPECT_EQ(chunks.at(i).rb_size, expected_rb_size);
            EXPECT_EQ(chunks.at(i).channel_type, aerial::oran::ChannelType::Pdsch);
        }
    }
}

/// Mixed PDSCH + SSB request creation parameters
struct MixedPdschSsbParams final {
    PdschPduParams pdsch{};
    std::uint8_t ssb_block_index{};
};

/// Create DL_TTI request with mixed PDU types (PDSCH + SSB)
std::vector<std::uint8_t>
create_dl_tti_request_with_pdsch_and_ssb(const MixedPdschSsbParams &params) {
    constexpr std::size_t HEADER_SIZE = sizeof(scf_fapi_dl_tti_req_t);
    constexpr std::size_t PDU_HEADER_SIZE = 2 * sizeof(std::uint16_t);
    const std::size_t pdsch_config_size = get_pdsch_pdu_total_size();
    constexpr std::size_t SSB_CONFIG_SIZE = sizeof(scf_fapi_ssb_pdu_t);
    constexpr std::size_t SSB_BF_SIZE = get_min_bf_size(1);
    const std::size_t pdsch_total_size = PDU_HEADER_SIZE + pdsch_config_size;
    constexpr std::size_t SSB_TOTAL_SIZE = PDU_HEADER_SIZE + SSB_CONFIG_SIZE + SSB_BF_SIZE;
    const std::size_t total_size = HEADER_SIZE + pdsch_total_size + SSB_TOTAL_SIZE;

    std::vector<std::uint8_t> buffer(total_size, 0);

    const gsl_lite::not_null<scf_fapi_dl_tti_req_t *> request{
            aerial::casts::assume_cast<scf_fapi_dl_tti_req_t>(buffer.data())};
    request->sfn = 100;
    request->slot = 5;
    request->num_pdus = 2;
    request->ngroup = 0;

    std::size_t offset = HEADER_SIZE;

    auto pdu_span = std::span{buffer}.subspan(offset);
    auto pdu_type = static_cast<std::uint16_t>(DL_TTI_PDU_TYPE_PDSCH);
    std::memcpy(pdu_span.data(), &pdu_type, sizeof(std::uint16_t));
    auto pdu_size_field = static_cast<std::uint16_t>(pdsch_total_size);
    std::memcpy(
            pdu_span.subspan(sizeof(std::uint16_t)).data(), &pdu_size_field, sizeof(std::uint16_t));
    offset += PDU_HEADER_SIZE;
    create_basic_pdsch_pdu(std::span{buffer}.subspan(offset), params.pdsch);
    offset += pdsch_config_size;

    pdu_span = std::span{buffer}.subspan(offset);
    pdu_type = static_cast<std::uint16_t>(DL_TTI_PDU_TYPE_SSB);
    std::memcpy(pdu_span.data(), &pdu_type, sizeof(std::uint16_t));
    pdu_size_field = static_cast<std::uint16_t>(SSB_TOTAL_SIZE);
    std::memcpy(
            pdu_span.subspan(sizeof(std::uint16_t)).data(), &pdu_size_field, sizeof(std::uint16_t));
    offset += PDU_HEADER_SIZE;
    const auto ssb_pdu =
            create_basic_ssb_pdu(SsbPduParams{.ssb_block_index = params.ssb_block_index});
    std::memcpy(std::span{buffer}.subspan(offset).data(), &ssb_pdu, SSB_CONFIG_SIZE);
    write_beamforming_struct(std::span{buffer}.subspan(offset + SSB_CONFIG_SIZE), 1, 0);

    return buffer;
}

TEST(FindContiguousPrbChunksDl, MixedPdschAndSsb_NoMerge) {
    // PDSCH and SSB have different channel types and should not merge
    // Use CaseB to test SSB symbol calculation with different case
    const auto buffer = create_dl_tti_request_with_pdsch_and_ssb(MixedPdschSsbParams{
            .pdsch =
                    PdschPduParams{
                            .rb_start = 0, .rb_size = 50, .start_sym_index = 0, .num_symbols = 14},
            .ssb_block_index = 0});
    const auto *request = aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
    const EmptyUlDci empty_ul_dci{};

    std::vector<aerial::oran::PrbChunk> pdsch_chunks;
    reserve_test_chunks(pdsch_chunks);
    std::vector<aerial::oran::PrbChunk> chunks;
    reserve_test_chunks(chunks);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_dl(
            *request,
            body_len,
            *empty_ul_dci.request,
            empty_ul_dci.body_len,
            make_dl_test_config(TEST_NUM_ANTENNA_PORTS),
            aerial::oran::SsbCase::CaseB,
            aerial::oran::SubcarrierSpacing::Scs30Khz,
            4,
            pdsch_chunks,
            chunks);

    ASSERT_FALSE(ec) << "Error: " << ec.message();
    ASSERT_EQ(chunks.size(), 2U);

    // Verify both channel types are present
    bool has_pdsch = false;
    bool has_ssb = false;
    for (const auto &chunk : chunks) {
        if (chunk.channel_type == aerial::oran::ChannelType::Pdsch) {
            has_pdsch = true;
            EXPECT_EQ(chunk.rb_start, 0);
            EXPECT_EQ(chunk.rb_size, 50);
        } else if (chunk.channel_type == aerial::oran::ChannelType::Ssb) {
            has_ssb = true;
            EXPECT_EQ(chunk.rb_size, 20); // SSB is always 20 RBs
        }
    }
    EXPECT_TRUE(has_pdsch);
    EXPECT_TRUE(has_ssb);
}

/// Test data for channel type grouping (no merge across different types)
struct ChannelTypeGroupingTestCase final {
    std::string_view description;
    aerial::oran::ChannelType type1{};
    aerial::oran::ChannelType type2{};
    bool should_merge{};
};

TEST(FindContiguousPrbChunksDl, ChannelTypesDoNotMerge) {
    // Even if PDSCH allocations are contiguous with SSB's 20 RBs, they should not merge
    // because they have different channel types

    // Create PDSCH at RBs 0-19 (same as where SSB would be) and SSB block 0
    // Use CaseC with L_max=8 to test SSB symbol calculation with different case
    // PDSCH at symbol 2-5, SSB at symbol 2-5 (CaseC block 0 = sym 2)
    const auto buffer = create_dl_tti_request_with_pdsch_and_ssb(MixedPdschSsbParams{
            .pdsch =
                    PdschPduParams{
                            .rb_start = 0, .rb_size = 20, .start_sym_index = 2, .num_symbols = 4},
            .ssb_block_index = 0});
    const auto *request = aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
    const EmptyUlDci empty_ul_dci{};

    std::vector<aerial::oran::PrbChunk> pdsch_chunks;
    reserve_test_chunks(pdsch_chunks);
    std::vector<aerial::oran::PrbChunk> chunks;
    reserve_test_chunks(chunks);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_dl(
            *request,
            body_len,
            *empty_ul_dci.request,
            empty_ul_dci.body_len,
            make_dl_test_config(TEST_NUM_ANTENNA_PORTS),
            aerial::oran::SsbCase::CaseC,
            aerial::oran::SubcarrierSpacing::Scs30Khz,
            8,
            pdsch_chunks,
            chunks);

    ASSERT_FALSE(ec) << "Error: " << ec.message();
    // Should have 2 chunks even though same RB range, because different channel types
    EXPECT_EQ(chunks.size(), 2U);
}

// ============================================================================
// Error Handling Tests (Table-Driven)
// ============================================================================

/// PDU type for error test cases
enum class ErrorPduType { Pdsch, Ssb, CsiRs };

/// Comprehensive error test case structure
struct PrbAllocationErrorTestCase final {
    std::string_view description;
    ErrorPduType pdu_type{};
    // PDSCH parameters
    std::uint16_t rb_start{};
    std::uint16_t rb_size{};
    std::uint8_t start_sym{};
    std::uint8_t num_sym{};
    std::uint8_t num_codewords{1}; // For multiple codewords error testing
    // SSB parameters
    std::uint8_t ssb_block_index{};
    std::uint8_t l_max{4};
    aerial::oran::SsbCase ssb_case{aerial::oran::SsbCase::CaseA};
    aerial::oran::SubcarrierSpacing ssb_subcarrier_spacing{
            aerial::oran::SubcarrierSpacing::Scs15Khz};
    // CSI-RS parameters
    std::uint8_t csi_row{1};
    std::uint16_t csi_freq_domain{0x01};
    // Expected error
    aerial::oran::OranErrc expected_error{};
};

TEST(FindContiguousPrbChunksDl, ErrorHandlingTableDriven) {
    const std::vector<PrbAllocationErrorTestCase> test_cases = {
            // PDSCH allocation errors
            // PDSCH allocation errors (vary SSB case even though not used for PDSCH)
            {"PDSCH_ZeroRbSize",
             ErrorPduType::Pdsch,
             0,
             0,
             0,
             14,
             1,
             0,
             4,
             aerial::oran::SsbCase::CaseB,
             aerial::oran::SubcarrierSpacing::Scs30Khz,
             1,
             0x01,
             aerial::oran::OranErrc::InvalidPrbAllocationRbSizeZero},
            {"PDSCH_ZeroSymbols",
             ErrorPduType::Pdsch,
             0,
             50,
             0,
             0,
             1,
             0,
             8,
             aerial::oran::SsbCase::CaseC,
             aerial::oran::SubcarrierSpacing::Scs30Khz,
             1,
             0x01,
             aerial::oran::OranErrc::InvalidPrbAllocationNumSymbolsZero},
            {"PDSCH_SymbolOverflow_10plus5",
             ErrorPduType::Pdsch,
             0,
             50,
             10,
             5,
             1,
             0,
             4,
             aerial::oran::SsbCase::CaseB,
             aerial::oran::SubcarrierSpacing::Scs30Khz,
             1,
             0x01,
             aerial::oran::OranErrc::InvalidPrbAllocationExceedsSlot},
            {"PDSCH_SymbolOverflow_14plus1",
             ErrorPduType::Pdsch,
             0,
             50,
             14,
             1,
             1,
             0,
             8,
             aerial::oran::SsbCase::CaseC,
             aerial::oran::SubcarrierSpacing::Scs30Khz,
             1,
             0x01,
             aerial::oran::OranErrc::InvalidPrbAllocationExceedsSlot},

            // SSB block index errors - test different SSB cases
            {"SSB_Block4_Lmax4_CaseA",
             ErrorPduType::Ssb,
             0,
             0,
             0,
             0,
             1,
             4,
             4,
             aerial::oran::SsbCase::CaseA,
             aerial::oran::SubcarrierSpacing::Scs15Khz,
             1,
             0x01,
             aerial::oran::OranErrc::InvalidSsbBlockIndex},
            {"SSB_Block8_Lmax8_CaseB",
             ErrorPduType::Ssb,
             0,
             0,
             0,
             0,
             1,
             8,
             8,
             aerial::oran::SsbCase::CaseB,
             aerial::oran::SubcarrierSpacing::Scs30Khz,
             1,
             0x01,
             aerial::oran::OranErrc::InvalidSsbBlockIndex},
            {"SSB_Block64_Lmax64",
             ErrorPduType::Ssb,
             0,
             0,
             0,
             0,
             1,
             64,
             64,
             aerial::oran::SsbCase::CaseD,
             aerial::oran::SubcarrierSpacing::Scs120Khz,
             1,
             0x01,
             aerial::oran::OranErrc::InvalidSsbBlockIndex},

            // CSI-RS row errors (vary SSB case even though not used for CSI-RS)
            {"CsiRs_Row0_Invalid",
             ErrorPduType::CsiRs,
             0,
             0,
             0,
             0,
             1,
             0,
             4,
             aerial::oran::SsbCase::CaseB,
             aerial::oran::SubcarrierSpacing::Scs30Khz,
             0,
             0x01,
             aerial::oran::OranErrc::InvalidCsiRsConfig},
            {"CsiRs_Row19_Invalid",
             ErrorPduType::CsiRs,
             0,
             0,
             0,
             0,
             1,
             0,
             8,
             aerial::oran::SsbCase::CaseC,
             aerial::oran::SubcarrierSpacing::Scs30Khz,
             19,
             0x01,
             aerial::oran::OranErrc::InvalidCsiRsConfig},

            // Multiple codewords errors (vary SSB case)
            {"PDSCH_TwoCodewords_NotSupported",
             ErrorPduType::Pdsch,
             0,
             50,
             0,
             14,
             2, // 2 codewords
             0,
             4,
             aerial::oran::SsbCase::CaseB,
             aerial::oran::SubcarrierSpacing::Scs30Khz,
             1,
             0x01,
             aerial::oran::OranErrc::MultipleCodewordsNotSupported},
            {"PDSCH_ThreeCodewords_NotSupported",
             ErrorPduType::Pdsch,
             0,
             50,
             0,
             14,
             3, // 3 codewords
             0,
             8,
             aerial::oran::SsbCase::CaseC,
             aerial::oran::SubcarrierSpacing::Scs30Khz,
             1,
             0x01,
             aerial::oran::OranErrc::MultipleCodewordsNotSupported},
    };

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.description);

        std::vector<std::uint8_t> buffer;
        switch (tc.pdu_type) {
        case ErrorPduType::Pdsch:
            buffer = create_dl_tti_request_with_pdsch(PdschPduParams{
                    .rb_start = tc.rb_start,
                    .rb_size = tc.rb_size,
                    .start_sym_index = tc.start_sym,
                    .num_symbols = tc.num_sym,
                    .num_codewords = tc.num_codewords});
            break;
        case ErrorPduType::Ssb:
            buffer = create_dl_tti_request_with_ssb(
                    SsbPduParams{.ssb_block_index = tc.ssb_block_index, .ssb_offset_point_a = 0});
            break;
        case ErrorPduType::CsiRs:
            buffer = create_dl_tti_request_with_csirs(CsiRsPduParams{
                    .row = tc.csi_row,
                    .freq_domain = tc.csi_freq_domain,
                    .sym_l0 = 4,
                    .sym_l1 = 0,
                    .start_rb = 0,
                    .num_of_rbs = 52});
            break;
        }

        const auto *request =
                aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
        const EmptyUlDci empty_ul_dci{};

        std::vector<aerial::oran::PrbChunk> pdsch_chunks;
        reserve_test_chunks(pdsch_chunks);
        std::vector<aerial::oran::PrbChunk> chunks;
        reserve_test_chunks(chunks);
        const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
        const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_dl(
                *request,
                body_len,
                *empty_ul_dci.request,
                empty_ul_dci.body_len,
                make_dl_test_config(TEST_NUM_ANTENNA_PORTS),
                tc.ssb_case,
                tc.ssb_subcarrier_spacing,
                tc.l_max,
                pdsch_chunks,
                chunks);

        EXPECT_TRUE(ec) << "Expected error but got success";
        EXPECT_EQ(ec, tc.expected_error) << "Expected " << static_cast<int>(tc.expected_error)
                                         << " but got " << ec.message();
    }
}

TEST(FindContiguousPrbChunksDl, PayloadBoundsChecking) {
    // This test requires special setup (truncated payload), kept separate
    const auto buffer = create_dl_tti_request_with_pdsch(
            PdschPduParams{.rb_start = 0, .rb_size = 50, .start_sym_index = 0, .num_symbols = 14});
    const auto *request = aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
    const EmptyUlDci empty_ul_dci{};

    std::vector<aerial::oran::PrbChunk> pdsch_chunks;
    reserve_test_chunks(pdsch_chunks);
    std::vector<aerial::oran::PrbChunk> chunks;
    reserve_test_chunks(chunks);
    const std::size_t invalid_payload_size = 2; // Too small
    // Use CaseC to vary SSB case coverage
    const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_dl(
            *request,
            invalid_payload_size,
            *empty_ul_dci.request,
            empty_ul_dci.body_len,
            make_dl_test_config(TEST_NUM_ANTENNA_PORTS),
            aerial::oran::SsbCase::CaseC,
            aerial::oran::SubcarrierSpacing::Scs30Khz,
            8,
            pdsch_chunks,
            chunks);

    EXPECT_TRUE(ec);
    EXPECT_EQ(ec, aerial::oran::OranErrc::PduPayloadOutOfBounds);
}

/// UL_DCI combined request test case
struct UlDciCombinedTestCase final {
    std::string_view description;
    std::array<std::uint8_t, 6> dl_freq_domain{};     //!< DL PDCCH bitmap (0 = no DL PDCCH)
    std::array<std::uint8_t, 6> ul_dci_freq_domain{}; //!< UL_DCI PDCCH bitmap (0 = no UL_DCI PDCCH)
    std::uint8_t start_sym{};
    std::uint8_t duration{};
    std::size_t expected_chunk_count{};
    std::uint16_t expected_total_rb_size{};
};

TEST(FindContiguousPrbChunksDl, UlDciCombinedTableDriven) {
    const std::vector<UlDciCombinedTestCase> test_cases = {
            // Only UL_DCI has PDCCH
            {"UlDciOnly_SingleRbGroup", {0, 0, 0, 0, 0, 0}, {0x80, 0, 0, 0, 0, 0}, 0, 3, 1, 6},
            {"UlDciOnly_FourRbGroups", {0, 0, 0, 0, 0, 0}, {0xF0, 0, 0, 0, 0, 0}, 0, 3, 1, 24},
            // Only DL_TTI has PDCCH (UL_DCI empty)
            {"DlTtiOnly_SingleRbGroup", {0x80, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 3, 1, 6},
            // Both have contiguous PDCCH - should merge into single chunk
            {"Both_Contiguous_Merge", {0x80, 0, 0, 0, 0, 0}, {0x40, 0, 0, 0, 0, 0}, 0, 3, 1, 12},
            // Both have non-contiguous PDCCH - should not merge (2 separate chunks)
            {"Both_NonContiguous_NoMerge",
             {0x80, 0, 0, 0, 0, 0},
             {0x20, 0, 0, 0, 0, 0},
             0,
             3,
             2,
             12},
            // Both empty - no chunks
            {"BothEmpty_NoChunks", {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0},
    };

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.description);

        // Create DL_TTI request (with or without PDCCH)
        std::vector<std::uint8_t> dl_buffer;
        const bool dl_has_pdcch = std::any_of(
                tc.dl_freq_domain.begin(), tc.dl_freq_domain.end(), [](auto b) { return b != 0; });
        if (dl_has_pdcch) {
            dl_buffer = create_dl_tti_request_with_pdcch(PdcchPduParams{
                    .freq_domain_resource = tc.dl_freq_domain,
                    .start_sym_index = tc.start_sym,
                    .duration_sym = tc.duration,
                    .bwp_start = 0});
        } else {
            dl_buffer = create_empty_dl_tti_request();
        }
        const auto *dl_request =
                aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(dl_buffer.data());

        // Create UL_DCI request (with or without PDCCH)
        std::vector<std::uint8_t> ul_dci_buffer;
        const bool ul_dci_has_pdcch =
                std::any_of(tc.ul_dci_freq_domain.begin(), tc.ul_dci_freq_domain.end(), [](auto b) {
                    return b != 0;
                });
        if (ul_dci_has_pdcch) {
            ul_dci_buffer = create_ul_dci_request_with_pdcch(PdcchPduParams{
                    .freq_domain_resource = tc.ul_dci_freq_domain,
                    .start_sym_index = tc.start_sym,
                    .duration_sym = tc.duration,
                    .bwp_start = 0});
        } else {
            ul_dci_buffer = create_empty_ul_dci_request();
        }
        const auto *ul_dci_request =
                aerial::casts::assume_cast<const scf_fapi_ul_dci_t>(ul_dci_buffer.data());

        std::vector<aerial::oran::PrbChunk> pdsch_chunks;
        reserve_test_chunks(pdsch_chunks);
        std::vector<aerial::oran::PrbChunk> chunks;
        reserve_test_chunks(chunks);
        const std::size_t dl_body_len = dl_buffer.size() - sizeof(scf_fapi_body_header_t);
        const std::size_t ul_dci_body_len = ul_dci_buffer.size() - sizeof(scf_fapi_body_header_t);
        const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_dl(
                *dl_request,
                dl_body_len,
                *ul_dci_request,
                ul_dci_body_len,
                make_dl_test_config(TEST_NUM_ANTENNA_PORTS),
                aerial::oran::SsbCase::CaseB,
                aerial::oran::SubcarrierSpacing::Scs30Khz,
                8,
                pdsch_chunks,
                chunks);

        ASSERT_FALSE(ec) << "Error: " << ec.message();
        EXPECT_EQ(chunks.size(), tc.expected_chunk_count);

        if (tc.expected_chunk_count > 0) {
            std::uint16_t total_rb_size = 0;
            for (const auto &chunk : chunks) {
                EXPECT_EQ(chunk.channel_type, aerial::oran::ChannelType::Pdcch);
                total_rb_size += chunk.rb_size;
            }
            EXPECT_EQ(total_rb_size, tc.expected_total_rb_size);
        }
    }
}

/// Slot timing mismatch test case
struct SlotTimingMismatchTestCase final {
    std::string_view description;
    std::uint16_t dl_sfn{};
    std::uint16_t dl_slot{};
    std::uint16_t ul_dci_sfn{};
    std::uint16_t ul_dci_slot{};
};

TEST(FindContiguousPrbChunksDl, SlotTimingMismatchTableDriven) {
    const std::vector<SlotTimingMismatchTestCase> test_cases = {
            {"DifferentSfn", 100, 5, 101, 5},
            {"DifferentSlot", 100, 5, 100, 6},
            {"BothDifferent", 100, 5, 99, 3},
    };

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.description);

        auto dl_buffer = create_dl_tti_request_with_pdcch(PdcchPduParams{
                .freq_domain_resource = {0x80, 0, 0, 0, 0, 0},
                .start_sym_index = 0,
                .duration_sym = 3,
                .bwp_start = 0});
        auto *dl_request_mut = aerial::casts::assume_cast<scf_fapi_dl_tti_req_t>(dl_buffer.data());
        dl_request_mut->sfn = tc.dl_sfn;
        dl_request_mut->slot = tc.dl_slot;
        const auto *dl_request = dl_request_mut;

        const auto ul_dci_buffer = create_ul_dci_request_with_pdcch(
                PdcchPduParams{
                        .freq_domain_resource = {0x40, 0, 0, 0, 0, 0},
                        .start_sym_index = 0,
                        .duration_sym = 3,
                        .bwp_start = 0},
                tc.ul_dci_sfn,
                tc.ul_dci_slot);
        const auto *ul_dci_request =
                aerial::casts::assume_cast<const scf_fapi_ul_dci_t>(ul_dci_buffer.data());

        std::vector<aerial::oran::PrbChunk> pdsch_chunks;
        reserve_test_chunks(pdsch_chunks);
        std::vector<aerial::oran::PrbChunk> chunks;
        reserve_test_chunks(chunks);
        const std::size_t dl_body_len = dl_buffer.size() - sizeof(scf_fapi_body_header_t);
        const std::size_t ul_dci_body_len = ul_dci_buffer.size() - sizeof(scf_fapi_body_header_t);
        const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_dl(
                *dl_request,
                dl_body_len,
                *ul_dci_request,
                ul_dci_body_len,
                make_dl_test_config(TEST_NUM_ANTENNA_PORTS),
                aerial::oran::SsbCase::CaseB,
                aerial::oran::SubcarrierSpacing::Scs30Khz,
                8,
                pdsch_chunks,
                chunks);

        EXPECT_TRUE(ec) << "Expected SlotTimingMismatch error";
        EXPECT_EQ(ec, aerial::oran::OranErrc::SlotTimingMismatch);
    }
}

TEST(FindContiguousPrbChunksDl, UlDciPayloadBoundsError) {
    const auto dl_buffer = create_empty_dl_tti_request();
    const auto *dl_request =
            aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(dl_buffer.data());
    const auto ul_dci_buffer = create_ul_dci_request_with_pdcch(PdcchPduParams{
            .freq_domain_resource = {0x80, 0, 0, 0, 0, 0},
            .start_sym_index = 0,
            .duration_sym = 3,
            .bwp_start = 0});
    const auto *ul_dci_request =
            aerial::casts::assume_cast<const scf_fapi_ul_dci_t>(ul_dci_buffer.data());

    std::vector<aerial::oran::PrbChunk> pdsch_chunks;
    reserve_test_chunks(pdsch_chunks);
    std::vector<aerial::oran::PrbChunk> chunks;
    reserve_test_chunks(chunks);
    const std::size_t dl_body_len = dl_buffer.size() - sizeof(scf_fapi_body_header_t);
    const std::size_t invalid_ul_dci_body_len = 2; // Too small

    const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_dl(
            *dl_request,
            dl_body_len,
            *ul_dci_request,
            invalid_ul_dci_body_len,
            make_dl_test_config(TEST_NUM_ANTENNA_PORTS),
            aerial::oran::SsbCase::CaseB,
            aerial::oran::SubcarrierSpacing::Scs30Khz,
            8,
            pdsch_chunks,
            chunks);

    EXPECT_TRUE(ec);
    EXPECT_EQ(ec, aerial::oran::OranErrc::PduPayloadOutOfBounds);
}

TEST(FindContiguousPrbChunksDl, CsiRsPerPortChunkEmission) {
    struct ExpectedCsiRsChunk final {
        std::uint64_t port_mask{};
        std::uint16_t re_mask{};
        std::uint8_t start_symbol{};
    };

    struct CsiRsPerPortChunkCase final {
        std::string_view description;
        CsiRsPduParams pdu;
        std::uint16_t num_dl_ports;
        bool modcomp_enabled{};
        std::size_t expected_chunk_count{};
        std::vector<ExpectedCsiRsChunk> expected_chunks;
    };
    // BFP (modcomp_enabled=false): one section per occupied symbol, union remask
    // on standalone_port_mask (csirs_num_ports, clamped to num_dl_flows).
    // MODCOMP: one section per flow and symbol whose remask is the union of the CDM
    // groups folded onto that flow (see StandaloneCsiRsModcompEmitsPerCdmGroupNotBfUnion).
    const std::vector<CsiRsPerPortChunkCase> test_cases = {
            // Row 1: 1 port, TRS — 1 symbol, mask already a single group
            {"Row1_TRS_1port",
             {.row = 1, .freq_domain = 0x0001, .sym_l0 = 4, .start_rb = 0, .num_of_rbs = 52},
             16,
             false,
             1,
             {{.port_mask = 0x1, .re_mask = 0x888, .start_symbol = 4}}},

            // Row 3: 2 ports, one symbol — union port mask equals the CDM-group mask
            {"Row3_2port_1sym",
             {.row = 3, .freq_domain = 0x0001, .sym_l0 = 5, .start_rb = 0, .num_of_rbs = 52},
             16,
             false,
             1,
             {{.port_mask = 0x3, .re_mask = 0xC00, .start_symbol = 5}}},

            // Row 5: 4 ports, 2 l_bar, same remask. BFP puts all 4 ports on each symbol.
            {"Row5_4port_2lbar",
             {.row = 5,
              .freq_domain = 0x0004,
              .sym_l0 = 2,
              .sym_l1 = 3,
              .start_rb = 0,
              .num_of_rbs = 52},
             16,
             false,
             2,
             {{.port_mask = 0xF, .re_mask = 0x0C0, .start_symbol = 2},
              {.port_mask = 0xF, .re_mask = 0x0C0, .start_symbol = 3}}},

            // Same Row 5 under MODCOMP: ports 0,1 on sym 2, ports 2,3 on sym 3.
            {"Row5_4port_2lbar_modcomp",
             {.row = 5,
              .freq_domain = 0x0004,
              .sym_l0 = 2,
              .sym_l1 = 3,
              .start_rb = 0,
              .num_of_rbs = 52},
             16,
             true,
             2,
             {{.port_mask = 0x3, .re_mask = 0x0C0, .start_symbol = 2},
              {.port_mask = 0xC, .re_mask = 0x0C0, .start_symbol = 3}}},

            // Row 7: 8 ports, 2 CDM × 2 l_bar. BFP unions 0x00C|0x003 onto 0xFF.
            {"Row7_8port_2CDM_2lbar",
             {.row = 7,
              .freq_domain = 0x0030,
              .sym_l0 = 4,
              .sym_l1 = 5,
              .start_rb = 0,
              .num_of_rbs = 273},
             16,
             false,
             2,
             {{.port_mask = 0xFF, .re_mask = 0x00F, .start_symbol = 4},
              {.port_mask = 0xFF, .re_mask = 0x00F, .start_symbol = 5}}},

            // Same Row 7 under MODCOMP: one section per CDM group (folded logical ports).
            {"Row7_8port_2CDM_2lbar_modcomp",
             {.row = 7,
              .freq_domain = 0x0030,
              .sym_l0 = 4,
              .sym_l1 = 5,
              .start_rb = 0,
              .num_of_rbs = 273},
             16,
             true,
             4,
             {{.port_mask = 0x03, .re_mask = 0x00C, .start_symbol = 4},
              {.port_mask = 0x0C, .re_mask = 0x003, .start_symbol = 4},
              {.port_mask = 0x30, .re_mask = 0x00C, .start_symbol = 5},
              {.port_mask = 0xC0, .re_mask = 0x003, .start_symbol = 5}}},

            // Row 16: 32 ports, 4 CDM × 4 l_bar, clamped to 16 flows.
            // Per-symbol union remask is 0xC00|0x300|0x0C0|0x030.
            {"Row16_32port_striding",
             {.row = 16,
              .freq_domain = 0x003F,
              .sym_l0 = 2,
              .sym_l1 = 4,
              .start_rb = 0,
              .num_of_rbs = 273},
             16,
             false,
             4,
             {{.port_mask = 0xFFFF, .re_mask = 0xFF0, .start_symbol = 2},
              {.port_mask = 0xFFFF, .re_mask = 0xFF0, .start_symbol = 3},
              {.port_mask = 0xFFFF, .re_mask = 0xFF0, .start_symbol = 4},
              {.port_mask = 0xFFFF, .re_mask = 0xFF0, .start_symbol = 5}}},

            // Same Row 16 under MODCOMP: 4 CDM groups × 4 l_bar, port mask folded to 16 flows.
            {"Row16_32port_striding_modcomp",
             {.row = 16,
              .freq_domain = 0x003F,
              .sym_l0 = 2,
              .sym_l1 = 4,
              .start_rb = 0,
              .num_of_rbs = 273},
             16,
             true,
             16,
             {{.port_mask = 0x03, .re_mask = 0xC00, .start_symbol = 2},
              {.port_mask = 0x0C, .re_mask = 0x300, .start_symbol = 2},
              {.port_mask = 0x30, .re_mask = 0x0C0, .start_symbol = 2},
              {.port_mask = 0xC0, .re_mask = 0x030, .start_symbol = 2},
              {.port_mask = 0x300, .re_mask = 0xC00, .start_symbol = 3},
              {.port_mask = 0xC00, .re_mask = 0x300, .start_symbol = 3},
              {.port_mask = 0x3000, .re_mask = 0x0C0, .start_symbol = 3},
              {.port_mask = 0xC000, .re_mask = 0x030, .start_symbol = 3},
              {.port_mask = 0x03, .re_mask = 0xC00, .start_symbol = 4},
              {.port_mask = 0x0C, .re_mask = 0x300, .start_symbol = 4},
              {.port_mask = 0x30, .re_mask = 0x0C0, .start_symbol = 4},
              {.port_mask = 0xC0, .re_mask = 0x030, .start_symbol = 4},
              {.port_mask = 0x300, .re_mask = 0xC00, .start_symbol = 5},
              {.port_mask = 0xC00, .re_mask = 0x300, .start_symbol = 5},
              {.port_mask = 0x3000, .re_mask = 0x0C0, .start_symbol = 5},
              {.port_mask = 0xC000, .re_mask = 0x030, .start_symbol = 5}}},

            // Row 16 MODCOMP on 4 flows: each symbol has 8 ports, so ports p and p+4 share
            // flow p. Flows 0,1 carry CDM0|CDM2 (0xC00|0x0C0), flows 2,3 CDM1|CDM3
            // (0x300|0x030): one section per flow and symbol.
            {"Row16_32port_4flows_modcomp_unions_folded_ports",
             {.row = 16,
              .freq_domain = 0x003F,
              .sym_l0 = 2,
              .sym_l1 = 4,
              .start_rb = 0,
              .num_of_rbs = 273},
             4,
             true,
             8,
             {{.port_mask = 0x3, .re_mask = 0xCC0, .start_symbol = 2},
              {.port_mask = 0xC, .re_mask = 0x330, .start_symbol = 2},
              {.port_mask = 0x3, .re_mask = 0xCC0, .start_symbol = 3},
              {.port_mask = 0xC, .re_mask = 0x330, .start_symbol = 3},
              {.port_mask = 0x3, .re_mask = 0xCC0, .start_symbol = 4},
              {.port_mask = 0xC, .re_mask = 0x330, .start_symbol = 4},
              {.port_mask = 0x3, .re_mask = 0xCC0, .start_symbol = 5},
              {.port_mask = 0xC, .re_mask = 0x330, .start_symbol = 5}}},

            // Row 16 MODCOMP on 8 flows: each of a symbol's 8 ports has its own flow, so
            // every flow keeps a single CDM group.
            {"Row16_32port_8flows_modcomp",
             {.row = 16,
              .freq_domain = 0x003F,
              .sym_l0 = 2,
              .sym_l1 = 4,
              .start_rb = 0,
              .num_of_rbs = 273},
             8,
             true,
             16,
             {{.port_mask = 0x03, .re_mask = 0xC00, .start_symbol = 2},
              {.port_mask = 0x0C, .re_mask = 0x300, .start_symbol = 2},
              {.port_mask = 0x30, .re_mask = 0x0C0, .start_symbol = 2},
              {.port_mask = 0xC0, .re_mask = 0x030, .start_symbol = 2},
              {.port_mask = 0x03, .re_mask = 0xC00, .start_symbol = 3},
              {.port_mask = 0x0C, .re_mask = 0x300, .start_symbol = 3},
              {.port_mask = 0x30, .re_mask = 0x0C0, .start_symbol = 3},
              {.port_mask = 0xC0, .re_mask = 0x030, .start_symbol = 3},
              {.port_mask = 0x03, .re_mask = 0xC00, .start_symbol = 4},
              {.port_mask = 0x0C, .re_mask = 0x300, .start_symbol = 4},
              {.port_mask = 0x30, .re_mask = 0x0C0, .start_symbol = 4},
              {.port_mask = 0xC0, .re_mask = 0x030, .start_symbol = 4},
              {.port_mask = 0x03, .re_mask = 0xC00, .start_symbol = 5},
              {.port_mask = 0x0C, .re_mask = 0x300, .start_symbol = 5},
              {.port_mask = 0x30, .re_mask = 0x0C0, .start_symbol = 5},
              {.port_mask = 0xC0, .re_mask = 0x030, .start_symbol = 5}}},

            // Row 3 with modcomp: per-CDM-group emit; one group, plus beta/qam
            {"Row3_modcomp",
             {.row = 3,
              .freq_domain = 0x0001,
              .sym_l0 = 5,
              .start_rb = 0,
              .num_of_rbs = 52,
              .power_control_offset_ss = 1},
             16,
             true,
             1,
             {{.port_mask = 0x3, .re_mask = 0xC00, .start_symbol = 5}}},
    };

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.description);

        auto config = make_dl_test_config(tc.num_dl_ports);
        if (tc.modcomp_enabled) {
            config.ru_config.dl_compression_method =
                    aerial::oran::CompressionMethod::ModulationCompression;
        }

        const auto buffer = create_dl_tti_request_with_csirs(tc.pdu);
        const auto *request =
                aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
        const EmptyUlDci empty_ul_dci{};

        std::vector<aerial::oran::PrbChunk> pdsch_chunks;
        reserve_test_chunks(pdsch_chunks);
        std::vector<aerial::oran::PrbChunk> chunks;
        reserve_test_chunks(chunks);
        const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
        const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_dl(
                *request,
                body_len,
                *empty_ul_dci.request,
                empty_ul_dci.body_len,
                config,
                aerial::oran::SsbCase::CaseB,
                aerial::oran::SubcarrierSpacing::Scs30Khz,
                8,
                pdsch_chunks,
                chunks);
        ASSERT_FALSE(ec) << "Error: " << ec.message();
        EXPECT_EQ(chunks.size(), tc.expected_chunk_count)
                << "Unexpected standalone CSI-RS chunk count";

        // Verify expected chunks exist (spot-check after merge)
        for (const auto &exp : tc.expected_chunks) {
            SCOPED_TRACE(
                    "port_mask=0x" + std::to_string(exp.port_mask) +
                    " sym=" + std::to_string(exp.start_symbol));
            const auto it = std::find_if(
                    chunks.begin(),
                    chunks.end(),
                    [pm = exp.port_mask, re = exp.re_mask, sym = exp.start_symbol](
                            const aerial::oran::PrbChunk &c) {
                        return c.port_mask == pm && c.re_mask == re && c.start_symbol_index == sym;
                    });
            ASSERT_NE(it, chunks.end())
                    << "Missing chunk: port_mask=0x" << std::hex << exp.port_mask << " re_mask=0x"
                    << exp.re_mask << " sym=" << std::dec << static_cast<int>(exp.start_symbol);
            EXPECT_EQ(it->channel_type, aerial::oran::ChannelType::CsiRs);
            EXPECT_EQ(it->num_of_symbols, 1);
            EXPECT_EQ(it->pdsch_csi_mux_id, 0U);
            if (tc.modcomp_enabled) {
                EXPECT_EQ(it->qam_order, aerial::oran::QamOrder::Qpsk);
                EXPECT_GT(it->beta, 0.0F);
            }
        }
    }
}

// Row 9 (12 ports, six CDM2 groups, one symbol) on 7 flows: flow f carries
// ports f and f+7, so the symbol has 7 distinct flow RE masks. Each path keeps
// its usual shape: BFP one union section, ZP none, MODCOMP one section per flow.
TEST(FindContiguousPrbChunksDl, CsiRsRow9OnSevenFlows) {
    struct ExpectedCsiRsChunk final {
        std::uint64_t port_mask{}; //!< DL flows the CSI-RS section is sent on
        std::uint16_t re_mask{};   //!< RE mask of the section
    };
    struct Case final {
        std::string_view description; //!< Case name for SCOPED_TRACE
        std::uint8_t csi_type{};      //!< FAPI CSI-RS type: 0 = TRS, 1 = NZP, 2 = ZP
        bool modcomp_enabled{};       //!< DL modulation compression instead of BFP
        std::vector<ExpectedCsiRsChunk> expected_chunks; //!< CSI-RS sections expected on symbol 4
    };
    // CDM2 pairs on ki={0,2,4,6,8,10}: ports 0,1 0xC00; 2,3 0x300; 4,5 0x0C0;
    // 6,7 0x030; 8,9 0x00C; 10,11 0x003.
    const std::vector<Case> test_cases = {
            // BFP: the 12 logical ports clamped to 7 flows, union of all six pairs.
            {"NzpBfp", 1, false, {{.port_mask = 0x7F, .re_mask = 0xFFF}}},
            {"Zp", 2, false, {}},
            {"NzpModcomp",
             1,
             true,
             {{.port_mask = 0x01, .re_mask = 0xC30},
              {.port_mask = 0x02, .re_mask = 0xC0C},
              {.port_mask = 0x04, .re_mask = 0x30C},
              {.port_mask = 0x08, .re_mask = 0x303},
              {.port_mask = 0x10, .re_mask = 0x0C3},
              {.port_mask = 0x20, .re_mask = 0x0C0},
              {.port_mask = 0x40, .re_mask = 0x030}}},
    };

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.description);

        auto config = make_dl_test_config(7);
        if (tc.modcomp_enabled) {
            config.ru_config.dl_compression_method =
                    aerial::oran::CompressionMethod::ModulationCompression;
        }
        const auto buffer = create_dl_tti_request_with_csirs(CsiRsPduParams{
                .row = 9,
                .freq_domain = 0x003F,
                .sym_l0 = 4,
                .start_rb = 0,
                .num_of_rbs = 52,
                .csi_type = tc.csi_type});
        const auto *request =
                aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
        const EmptyUlDci empty_ul_dci{};

        std::vector<aerial::oran::PrbChunk> pdsch_chunks;
        reserve_test_chunks(pdsch_chunks);
        std::vector<aerial::oran::PrbChunk> chunks;
        reserve_test_chunks(chunks);
        const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
        const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_dl(
                *request,
                body_len,
                *empty_ul_dci.request,
                empty_ul_dci.body_len,
                config,
                aerial::oran::SsbCase::CaseB,
                aerial::oran::SubcarrierSpacing::Scs30Khz,
                8,
                pdsch_chunks,
                chunks);
        ASSERT_FALSE(ec) << "Error: " << ec.message();

        EXPECT_EQ(chunks.size(), tc.expected_chunks.size());
        for (const auto &exp : tc.expected_chunks) {
            const auto it = std::find_if(chunks.begin(), chunks.end(), [&exp](const auto &c) {
                return c.port_mask == exp.port_mask && c.re_mask == exp.re_mask;
            });
            ASSERT_NE(it, chunks.end()) << "Missing chunk: port_mask=0x" << std::hex
                                        << exp.port_mask << " re_mask=0x" << exp.re_mask;
            EXPECT_EQ(it->channel_type, aerial::oran::ChannelType::CsiRs);
            EXPECT_EQ(it->start_symbol_index, 4);
        }
    }
}

// Pattern 79 slot-23 shape: Row 7 NZP, 8 BF streams, MODCOMP. Must match
// (per-CDM-group remask + folded logical ports),
// not the BFP standalone union on standalone_port_mask (0xFF, remask 0x00F).
TEST(FindContiguousPrbChunksDl, StandaloneCsiRsModcompEmitsPerCdmGroupNotBfUnion) {
    auto config = make_dl_bf_config(16);
    config.port_mask_config.mimo_mode = aerial::oran::MimoMode::MassiveMimo;
    config.ru_config.dl_compression_method = aerial::oran::CompressionMethod::ModulationCompression;

    const auto buffer = create_dl_tti_request_with_csirs(CsiRsPduParams{
            .row = 7,
            .freq_domain = 0x0030,
            .sym_l0 = 4,
            .sym_l1 = 5,
            .start_rb = 0,
            .num_of_rbs = 273,
            .dig_bf_interfaces = 8,
            .csi_type = 1});
    const auto *request = aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
    const EmptyUlDci empty_ul_dci{};

    std::vector<aerial::oran::PrbChunk> pdsch_chunks;
    reserve_test_chunks(pdsch_chunks);
    std::vector<aerial::oran::PrbChunk> chunks;
    reserve_test_chunks(chunks);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_dl(
            *request,
            body_len,
            *empty_ul_dci.request,
            empty_ul_dci.body_len,
            config,
            aerial::oran::SsbCase::CaseB,
            aerial::oran::SubcarrierSpacing::Scs30Khz,
            8,
            pdsch_chunks,
            chunks);
    ASSERT_FALSE(ec) << "Error: " << ec.message();
    ASSERT_EQ(chunks.size(), 4U) << "MODCOMP standalone CSI-RS must emit one chunk per CDM group";

    const std::array<std::tuple<std::uint64_t, std::uint16_t, std::uint8_t>, 4> expected{{
            {0x03, 0x00C, 4},
            {0x0C, 0x003, 4},
            {0x30, 0x00C, 5},
            {0xC0, 0x003, 5},
    }};
    for (const auto &[port_mask, re_mask, start_symbol] : expected) {
        const auto it = std::find_if(
                chunks.begin(),
                chunks.end(),
                [port_mask, re_mask, start_symbol](const aerial::oran::PrbChunk &c) {
                    return c.port_mask == port_mask && c.re_mask == re_mask &&
                           c.start_symbol_index == start_symbol;
                });
        ASSERT_NE(it, chunks.end())
                << "Missing MODCOMP chunk: port_mask=0x" << std::hex << port_mask << " re_mask=0x"
                << re_mask << " sym=" << std::dec << static_cast<int>(start_symbol);
        EXPECT_EQ(it->channel_type, aerial::oran::ChannelType::CsiRs);
        EXPECT_EQ(it->num_of_symbols, 1);
        EXPECT_EQ(it->pdsch_csi_mux_id, 0U);
        EXPECT_EQ(it->qam_order, aerial::oran::QamOrder::Qpsk);
        EXPECT_GT(it->beta, 0.0F);
    }
}

TEST(SortAndMergePrbChunks, AbsorbsPrecodedPdschSupersetOverUnprecodedSubset) {
    // nrSim 3258: 2-layer codebook PDSCH on 0xF plus 1-layer unprecoded DMRS port 2
    // share the same 273x12 allocation. Overlapping masks cannot OR-merge.
    const aerial::oran::PrbChunk covering{
            .port_mask = 0x0F,
            .rb_start = 0,
            .rb_size = 273,
            .start_symbol_index = 2,
            .num_of_symbols = 12,
            .channel_type = aerial::oran::ChannelType::Pdsch};
    const aerial::oran::PrbChunk subset{
            .port_mask = 0x04,
            .rb_start = 0,
            .rb_size = 273,
            .start_symbol_index = 2,
            .num_of_symbols = 12,
            .channel_type = aerial::oran::ChannelType::Pdsch};

    for (const bool subset_first : {true, false}) {
        SCOPED_TRACE(subset_first ? "subset_first" : "covering_first");
        std::vector<aerial::oran::PrbChunk> chunks;
        reserve_test_chunks(chunks);
        if (subset_first) {
            chunks.push_back(subset);
            chunks.push_back(covering);
        } else {
            chunks.push_back(covering);
            chunks.push_back(subset);
        }
        const auto merge_result = aerial::oran::sort_and_merge_prb_chunks(chunks);
        ASSERT_TRUE(merge_result.has_value()) << merge_result.error().message();
        chunks.resize(*merge_result);
        ASSERT_EQ(chunks.size(), 1U);
        EXPECT_EQ(chunks.at(0).port_mask, 0x0FU);
        EXPECT_EQ(chunks.at(0).rb_start, 0);
        EXPECT_EQ(chunks.at(0).rb_size, 273);
        EXPECT_EQ(chunks.at(0).start_symbol_index, 2);
        EXPECT_EQ(chunks.at(0).num_of_symbols, 12);
    }
}

TEST(SortAndMergePrbChunks, DoesNotAbsorbNestedPortsWithDifferentBfwSource) {
    // Same nested 0x3/0x2 geometry as 3258, but distinct dynamic BFW sources.
    // Absorb would drop source 1; port-merge also refuses overlapping masks.
    const aerial::oran::PrbChunk covering{
            .port_mask = 0x03,
            .rb_start = 0,
            .rb_size = 100,
            .bfw = {.dynamic_source_mode = aerial::oran::DynamicBfwSourceMode::Scalar,
                    .dynamic_source_index = 0},
            .start_symbol_index = 0,
            .num_of_symbols = 14,
            .channel_type = aerial::oran::ChannelType::Pdsch};
    const aerial::oran::PrbChunk subset{
            .port_mask = 0x02,
            .rb_start = 0,
            .rb_size = 100,
            .bfw = {.dynamic_source_mode = aerial::oran::DynamicBfwSourceMode::Scalar,
                    .dynamic_source_index = 1},
            .start_symbol_index = 0,
            .num_of_symbols = 14,
            .channel_type = aerial::oran::ChannelType::Pdsch};
    std::vector<aerial::oran::PrbChunk> chunks;
    reserve_test_chunks(chunks);
    chunks.push_back(covering);
    chunks.push_back(subset);
    const auto merge_result = aerial::oran::sort_and_merge_prb_chunks(chunks);
    ASSERT_TRUE(merge_result.has_value()) << merge_result.error().message();
    chunks.resize(*merge_result);
    EXPECT_EQ(chunks.size(), 2U);
}

TEST(SortAndMergePrbChunks, DoesNotAbsorbNestedPortsWithDifferentPerPortBfwSources) {
    aerial::oran::PrbChunk covering{
            .port_mask = 0x03,
            .rb_start = 0,
            .rb_size = 100,
            .bfw = {.dynamic_source_mode = aerial::oran::DynamicBfwSourceMode::PerPort},
            .start_symbol_index = 0,
            .num_of_symbols = 14,
            .channel_type = aerial::oran::ChannelType::Pdsch};
    covering.beam_mapping[0] = 0;
    covering.beam_mapping[1] = 0;
    aerial::oran::PrbChunk subset{
            .port_mask = 0x02,
            .rb_start = 0,
            .rb_size = 100,
            .bfw = {.dynamic_source_mode = aerial::oran::DynamicBfwSourceMode::PerPort},
            .start_symbol_index = 0,
            .num_of_symbols = 14,
            .channel_type = aerial::oran::ChannelType::Pdsch};
    subset.beam_mapping[1] = 1;
    std::vector<aerial::oran::PrbChunk> chunks;
    reserve_test_chunks(chunks);
    chunks.push_back(covering);
    chunks.push_back(subset);
    const auto merge_result = aerial::oran::sort_and_merge_prb_chunks(chunks);
    ASSERT_TRUE(merge_result.has_value()) << merge_result.error().message();
    chunks.resize(*merge_result);
    EXPECT_EQ(chunks.size(), 2U);
}

TEST(SortAndMergePrbChunks, AbsorbsPerPortWhenOnlyCoveringInactivePortsDiffer) {
    // Covering AP0 source is unused by the subset. Shared AP1 matches, so
    // absorb must keep the covering section (full-array beam_mapping_eq would
    // reject and re-emit overlapping C-plane).
    aerial::oran::PrbChunk covering{
            .port_mask = 0x03,
            .rb_start = 0,
            .rb_size = 100,
            .bfw = {.dynamic_source_mode = aerial::oran::DynamicBfwSourceMode::PerPort},
            .start_symbol_index = 0,
            .num_of_symbols = 14,
            .channel_type = aerial::oran::ChannelType::Pdsch};
    covering.beam_mapping[0] = 5;
    covering.beam_mapping[1] = 0;
    aerial::oran::PrbChunk subset{
            .port_mask = 0x02,
            .rb_start = 0,
            .rb_size = 100,
            .bfw = {.dynamic_source_mode = aerial::oran::DynamicBfwSourceMode::PerPort},
            .start_symbol_index = 0,
            .num_of_symbols = 14,
            .channel_type = aerial::oran::ChannelType::Pdsch};
    subset.beam_mapping[1] = 0;
    std::vector<aerial::oran::PrbChunk> chunks;
    reserve_test_chunks(chunks);
    chunks.push_back(covering);
    chunks.push_back(subset);
    const auto merge_result = aerial::oran::sort_and_merge_prb_chunks(chunks);
    ASSERT_TRUE(merge_result.has_value()) << merge_result.error().message();
    chunks.resize(*merge_result);
    ASSERT_EQ(chunks.size(), 1U);
    EXPECT_EQ(chunks.at(0).port_mask, 0x03U);
    EXPECT_EQ(chunks.at(0).beam_mapping[0], 5U);
    EXPECT_EQ(chunks.at(0).beam_mapping[1], 0U);
}

TEST(SortAndMergePrbChunks, DoesNotAbsorbPartialPortOverlap) {
    const aerial::oran::PrbChunk a{
            .port_mask = 0x03,
            .rb_start = 0,
            .rb_size = 273,
            .start_symbol_index = 2,
            .num_of_symbols = 12,
            .channel_type = aerial::oran::ChannelType::Pdsch};
    const aerial::oran::PrbChunk b{
            .port_mask = 0x06,
            .rb_start = 0,
            .rb_size = 273,
            .start_symbol_index = 2,
            .num_of_symbols = 12,
            .channel_type = aerial::oran::ChannelType::Pdsch};
    std::vector<aerial::oran::PrbChunk> chunks;
    reserve_test_chunks(chunks);
    chunks.push_back(a);
    chunks.push_back(b);
    const auto merge_result = aerial::oran::sort_and_merge_prb_chunks(chunks);
    ASSERT_TRUE(merge_result.has_value()) << merge_result.error().message();
    chunks.resize(*merge_result);
    EXPECT_EQ(chunks.size(), 2U);
}

// NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers,cppcoreguidelines-pro-type-union-access)

} // namespace

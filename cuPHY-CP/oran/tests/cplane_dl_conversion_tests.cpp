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
#include <string_view>
#include <system_error>
#include <tuple>
#include <utility>
#include <vector>

#include <aerial-fh-driver/oran.hpp>
#include <scf_5g_fapi.h>

#include <fmt/format.h>
#include <gsl-lite/gsl-lite.hpp>
#include <gtest/gtest.h>

#include "aerial/casts/casts.hpp"
#include "fapi_test_helpers.hpp"
#include "oran/bfw_utils.hpp"
#include "oran/cplane_types.hpp"
#include "oran/csi_rs_utils.hpp"
#include "oran/fapi_to_cplane.hpp"
#include "oran/modcomp_utils.hpp"
#include "oran/numerology.hpp"
#include "oran/oran_errors.hpp"
#include "oran/pmi_beam_utils.hpp"
#include "oran/ssb_utils.hpp"

namespace {

// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers,cppcoreguidelines-pro-type-union-access)

// Helper functions from shared helpers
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
using aerial::oran::test::make_dl_test_config;
using aerial::oran::test::reserve_test_slot_data;
using aerial::oran::test::write_beamforming_struct;

// DL PDU parameter structs from shared helpers
using aerial::oran::test::create_dl_tti_request_multi_channel;
using aerial::oran::test::CsiRsPduParams;
using aerial::oran::test::make_dl_modcomp_config;
using aerial::oran::test::make_dl_precoding_config;
using aerial::oran::test::MultiChannelDlRequest;
using aerial::oran::test::PdcchPduParams;
using aerial::oran::test::PdschPduParams;
using aerial::oran::test::SsbPduParams;

/// Default antenna port count used for DL conversion tests
constexpr std::uint16_t TEST_NUM_ANTENNA_PORTS = 4;

[[nodiscard]] aerial::oran::DynamicBfwCompletionRecord make_pdsch_completion_record(
        const PdschPduParams &pdsch,
        const std::uint8_t *bfw_storage,
        const std::uint16_t target_pdu_index = 0) {
    aerial::oran::DynamicBfwCompletionRecord record{
            .target_pdu_index = target_pdu_index,
            .rnti = pdsch.rnti,
            .rb_start = pdsch.rb_start,
            .rb_size = pdsch.rb_size,
            .num_prgs = pdsch.num_prgs,
            .prg_size = pdsch.num_prgs == 0
                                ? pdsch.rb_size
                                : static_cast<std::uint16_t>(
                                          (pdsch.rb_size + pdsch.num_prgs - 1U) / pdsch.num_prgs),
            .ue_layer_indices = {},
            .layer_base = 0,
            .num_layers = pdsch.num_layers,
            .group_num_layers = pdsch.num_layers,
            .host_bfws = bfw_storage,
            .num_antenna_ports = TEST_NUM_ANTENNA_PORTS,
            .bfw_iq_bitwidth = 9,
    };
    std::iota(record.ue_layer_indices.begin(), record.ue_layer_indices.end(), std::uint8_t{0});
    return record;
}

// ============================================================================
// DL-Specific Test Data Structures (remain in test file)
// ============================================================================

/// DL direction test case
struct DlDirectionTestCase final {
    std::string_view description;
    std::uint16_t num_antenna_ports{};
    std::size_t expected_msg_count{};
    std::uint16_t dmrs_ports{};
    std::uint64_t expected_port_mask{};
    bool precoding_enabled{};
    std::uint8_t dig_bf_interfaces{};
    std::uint16_t pmi_idx{};
};

/// CSI-RS alternate PRB test case for full conversion (verifies rb field in section)
struct CsiRsAlternatePrbSectionTestCase final {
    std::string_view description;
    aerial::oran::CsiRsFreqDensity csi_rs_density{};
    std::uint16_t start_rb{};
    std::uint16_t num_of_rbs{};
    std::uint8_t row{};
    // Expected values in C-plane section
    std::uint8_t expected_rb{}; //!< 0 or 1
    std::uint16_t expected_start_prbc{};
    std::uint16_t expected_num_prbc{};
};

TEST(DlFapiToCPlane, CsiRsAlternatePrbSectionFieldTableDriven) {
    const std::vector<CsiRsAlternatePrbSectionTestCase> test_cases = {
            // Density 0.5 even PRBs - start_rb=0 (even), no startPrbc adjustment
            // rb=1, startPrbc=0, numPrbc=(52+1)/2=26
            {"Density0.5Even_StartEven",
             aerial::oran::CsiRsFreqDensity::Dot5Even,
             0,
             52,
             4,
             1,
             0,
             26},

            // Density 0.5 even PRBs - start_rb=1 (odd), adjust startPrbc to 2
            // rb=1, startPrbc=2, numPrbc=(51+1)/2=26
            {"Density0.5Even_StartOdd",
             aerial::oran::CsiRsFreqDensity::Dot5Even,
             1,
             52,
             4,
             1,
             2,
             26},

            // Density 0.5 odd PRBs - start_rb=0 (even), adjust startPrbc to 1
            // rb=1, startPrbc=1, numPrbc=(51+1)/2=26
            {"Density0.5Odd_StartEven",
             aerial::oran::CsiRsFreqDensity::Dot5Odd,
             0,
             52,
             4,
             1,
             1,
             26},

            // Density 0.5 odd PRBs - start_rb=1 (odd), no startPrbc adjustment
            // rb=1, startPrbc=1, numPrbc=(52+1)/2=26
            {"Density0.5Odd_StartOdd", aerial::oran::CsiRsFreqDensity::Dot5Odd, 1, 52, 4, 1, 1, 26},

            // Density 1.0 - no adjustment, rb=0
            {"Density1.0_NoAdjust", aerial::oran::CsiRsFreqDensity::One, 0, 52, 4, 0, 0, 52},

            // Density 1.0 with offset
            {"Density1.0_Offset100", aerial::oran::CsiRsFreqDensity::One, 100, 50, 4, 0, 100, 50},

            // Density 3.0 (TRS) - no adjustment, rb=0
            {"Density3.0_TRS", aerial::oran::CsiRsFreqDensity::Three, 0, 52, 1, 0, 0, 52},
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

        aerial::oran::CPlaneSlotData slot_data;
        reserve_test_slot_data(slot_data);
        const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
        const auto config = make_dl_test_config(TEST_NUM_ANTENNA_PORTS);

        const EmptyUlDci empty_ul_dci{};
        const std::error_code ec = aerial::oran::convert_dl_tti_request_to_cplane(
                *request,
                body_len,
                *empty_ul_dci.request,
                empty_ul_dci.body_len,
                config,
                aerial::oran::SsbCase::CaseB,
                aerial::oran::SubcarrierSpacing::Scs30Khz,
                8,
                slot_data);

        ASSERT_FALSE(ec) << "Error: " << ec.message();
        ASSERT_GE(slot_data.msg_infos.size(), 1U);

        // Verify rb, startPrbc, numPrbc in generated section
        auto sections = slot_data.get_sections(slot_data.msg_infos.at(0));
        ASSERT_GE(sections.size(), 1U);
        EXPECT_EQ(sections[0].sect_1.rb.get(), tc.expected_rb)
                << "rb field mismatch for " << tc.description;
        EXPECT_EQ(sections[0].sect_1.startPrbc.get(), tc.expected_start_prbc)
                << "startPrbc mismatch for " << tc.description;
        EXPECT_EQ(sections[0].sect_1.numPrbc.get(), tc.expected_num_prbc)
                << "numPrbc mismatch for " << tc.description;
    }
}

// ============================================================================
// DL Conversion Tests
// ============================================================================

TEST(DlFapiToCPlane, ConvertPdschBasic) {
    const auto buffer = create_dl_tti_request_with_pdsch(PdschPduParams{
            .rb_start = 0,
            .rb_size = 50,
            .start_sym_index = 0,
            .num_symbols = 14,
            .dmrs_ports = 0x000F});
    const auto *request = aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
    const EmptyUlDci empty_ul_dci{};

    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    const auto config = make_dl_test_config(TEST_NUM_ANTENNA_PORTS);

    // Use CaseC with L_max=8 to vary SSB case coverage (no SSB in this PDSCH-only test)
    const std::error_code ec = aerial::oran::convert_dl_tti_request_to_cplane(
            *request,
            body_len,
            *empty_ul_dci.request,
            empty_ul_dci.body_len,
            config,
            aerial::oran::SsbCase::CaseC,
            aerial::oran::SubcarrierSpacing::Scs30Khz,
            8,
            slot_data);

    ASSERT_FALSE(ec) << "Error: " << ec.message();
    // Single message template covers all antenna ports via port_mask
    ASSERT_EQ(slot_data.msg_infos.size(), 1U);

    const auto &msg_info = slot_data.msg_infos.at(0);
    EXPECT_EQ(msg_info.data_direction, DIRECTION_DOWNLINK);
    EXPECT_EQ(msg_info.port_mask, 0x000FULL); // 4 ports
    const auto &radio_hdr = msg_info.section_common_hdr.sect_1_common_hdr.radioAppHdr;
    EXPECT_EQ(radio_hdr.dataDirection.get(), static_cast<std::uint8_t>(DIRECTION_DOWNLINK));
}

TEST(DlFapiToCPlane, DownlinkDirectionTableDriven) {
    // PmiConfig with pmi_idx=1 -> 4 ports (used by precoding cases)
    aerial::oran::PmiConfig pmi;
    pmi.add_entry(1, 4);

    const std::vector<DlDirectionTestCase> test_cases = {
            {"SingleAntennaPort", 1, 1, 0x0001, 0x0001ULL},
            {"FourAntennaPorts", 4, 1, 0x000F, 0x000FULL},
            {"EightAntennaPorts", 8, 1, 0x00FF, 0x00FFULL},
            {"SixteenAntennaPorts", 16, 1, 0xFFFF, 0x0FFF0000ULL},
            // Precoding with dig_bf_interfaces=4, pmi_idx=1 -> 4 precoding ports
            {"Precoding_4ports", 4, 1, 0x0001, 0x000FULL, true, 4, 1},
            // Precoding enabled but dig_bf_interfaces=0 -> resolve_precoding_ports returns 0,
            // falls back to DMRS port mask
            {"Precoding_DigBfZero_DmrsFallback", 4, 1, 0x000F, 0x000FULL, true, 0, 1},
    };

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.description);

        const auto buffer = create_dl_tti_request_with_pdsch(PdschPduParams{
                .rb_start = 0,
                .rb_size = 50,
                .start_sym_index = 0,
                .num_symbols = 14,
                .dmrs_ports = tc.dmrs_ports,
                .dig_bf_interfaces = tc.dig_bf_interfaces,
                .pmi_idx = tc.pmi_idx});
        const auto *request =
                aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());

        aerial::oran::CPlaneSlotData slot_data;
        reserve_test_slot_data(slot_data);
        const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
        auto config = make_dl_test_config(tc.num_antenna_ports);
        config.port_mask_config.precoding_enabled = tc.precoding_enabled;
        config.pmi_config = tc.precoding_enabled ? &pmi : nullptr;

        const EmptyUlDci empty_ul_dci{};
        const std::error_code ec = aerial::oran::convert_dl_tti_request_to_cplane(
                *request,
                body_len,
                *empty_ul_dci.request,
                empty_ul_dci.body_len,
                config,
                aerial::oran::SsbCase::CaseB,
                aerial::oran::SubcarrierSpacing::Scs30Khz,
                8,
                slot_data);

        ASSERT_FALSE(ec) << "Error: " << ec.message();
        EXPECT_EQ(slot_data.msg_infos.size(), tc.expected_msg_count);

        const auto &msg_info = slot_data.msg_infos.at(0);
        EXPECT_EQ(msg_info.data_direction, DIRECTION_DOWNLINK);
        EXPECT_EQ(msg_info.port_mask, tc.expected_port_mask);
    }
}

enum class DlBfwRecordCase : std::uint8_t {
    Empty,
    Matching,
    MatchingSecondPdschOrdinal,
    MatchingWidePrg,
    Mismatched,
    DuplicateMatch,
    MatchingAndMismatched,
};

/// One row of the PdschDynamicBfwRecordHandlingTableDriven table: inputs next to expectations.
struct DlBfwRecordTestCase final {
    std::string_view description;
    DlBfwRecordCase record_case{};
    std::optional<aerial::oran::OranErrc> expected_error;
    std::uint16_t expected_static_prg_size{};
    bool expect_dynamic_source{};
    std::size_t expected_chunk_count{1};
    std::size_t expected_descriptor_count{};
    std::size_t expected_source_chunk_index{};
    std::uint16_t expected_source_index{};
    bool expect_section_limit_split{};
    const PdschPduParams *expected_pdsch{};
    const std::uint8_t *expected_bfw_storage{};
};

/// PDSCH allocations and BFW storage shared by all rows; rows point into this object.
struct DlBfwRecordInputs final {
    PdschPduParams pdsch{
            .rb_start = 0,
            .rb_size = 50,
            .start_sym_index = 0,
            .num_symbols = 14,
            .dmrs_ports = 0x0001,
            .num_layers = 1,
            .dig_bf_interfaces = 0,
    };
    PdschPduParams second_pdsch{
            .rb_start = 60,
            .rb_size = 24,
            .start_sym_index = 0,
            .num_symbols = 14,
            .rnti = 0x2234,
            .dmrs_ports = 0x0001,
            .num_layers = 1,
            .dig_bf_interfaces = 0,
    };
    PdschPduParams wide_pdsch{
            .rb_start = 0,
            .rb_size = 262,
            .start_sym_index = 0,
            .num_symbols = 14,
            .dmrs_ports = 0x0001,
            .num_layers = 1,
            .dig_bf_interfaces = 0,
            .num_prgs = 1,
    };
    std::array<std::uint8_t, 4096> storage0{};
    std::array<std::uint8_t, 4096> storage1{};
};

/// Completion-record sets that the span in BfwSlotParams may point to.
struct DlBfwRecordSets final {
    std::array<aerial::oran::DynamicBfwCompletionRecord, 1> matching;
    std::array<aerial::oran::DynamicBfwCompletionRecord, 1> wide;
    std::array<aerial::oran::DynamicBfwCompletionRecord, 2> second_pdsch;
    std::array<aerial::oran::DynamicBfwCompletionRecord, 1> mismatched;
    std::array<aerial::oran::DynamicBfwCompletionRecord, 2> duplicate;
};

[[nodiscard]] DlBfwRecordSets make_dl_bfw_record_sets(const DlBfwRecordInputs &inputs) {
    return DlBfwRecordSets{
            .matching = {make_pdsch_completion_record(inputs.pdsch, inputs.storage0.data())},
            .wide = {make_pdsch_completion_record(inputs.wide_pdsch, inputs.storage0.data())},
            .second_pdsch =
                    {make_pdsch_completion_record(inputs.pdsch, inputs.storage0.data(), 0),
                     make_pdsch_completion_record(inputs.second_pdsch, inputs.storage1.data(), 1)},
            .mismatched = {aerial::oran::DynamicBfwCompletionRecord{
                    .target_pdu_index = 7, .rnti = 0x2222, .rb_start = 100, .rb_size = 10}},
            .duplicate = {
                    make_pdsch_completion_record(inputs.pdsch, inputs.storage0.data()),
                    make_pdsch_completion_record(inputs.pdsch, inputs.storage1.data())}};
}

[[nodiscard]] std::vector<std::uint8_t>
create_dl_bfw_record_request(const DlBfwRecordTestCase &tc, const DlBfwRecordInputs &inputs) {
    // Mirrors the record_case table structure.
    // NOLINTBEGIN(readability-avoid-nested-conditional-operator)
    return (tc.record_case == DlBfwRecordCase::MatchingSecondPdschOrdinal ||
            tc.record_case == DlBfwRecordCase::MatchingAndMismatched)
                   ? aerial::oran::test::create_dl_tti_request_with_multiple_pdsch(
                             {inputs.pdsch, inputs.second_pdsch})
           : tc.record_case == DlBfwRecordCase::MatchingWidePrg
                   ? create_dl_tti_request_with_pdsch(inputs.wide_pdsch)
                   : create_dl_tti_request_with_pdsch(inputs.pdsch);
    // NOLINTEND(readability-avoid-nested-conditional-operator)
}

[[nodiscard]] std::span<const aerial::oran::DynamicBfwCompletionRecord>
select_dl_bfw_records(const DlBfwRecordCase record_case, const DlBfwRecordSets &sets) {
    if (record_case == DlBfwRecordCase::Matching ||
        // MatchingAndMismatched intentionally uses the same record set as Matching.
        record_case == DlBfwRecordCase::MatchingAndMismatched) {
        return std::span{sets.matching};
    }
    if (record_case == DlBfwRecordCase::MatchingWidePrg) {
        return std::span{sets.wide};
    }
    if (record_case == DlBfwRecordCase::MatchingSecondPdschOrdinal) {
        return std::span{sets.second_pdsch};
    }
    if (record_case == DlBfwRecordCase::Mismatched) {
        return std::span{sets.mismatched};
    }
    if (record_case == DlBfwRecordCase::DuplicateMatch) {
        return std::span{sets.duplicate};
    }
    return {};
}

/// Identify a chunk by the allocation itself (chunks are not in PDU/frequency order).
[[nodiscard]] auto find_dl_chunk_by_allocation(
        const aerial::oran::CPlaneSlotData &slot_data, const PdschPduParams &pdsch) {
    return std::ranges::find_if(slot_data.chunks, [&](const auto &chunk) {
        return chunk.rb_start == pdsch.rb_start && chunk.rb_size == pdsch.rb_size;
    });
}

void verify_dl_bfw_section_limit_split(
        const aerial::oran::DynamicBfwSource &src, const aerial::oran::CPlaneSlotData &slot_data) {
    EXPECT_EQ(src.prg_size, 262U);
    EXPECT_EQ(src.num_prgs, 1U);
    ASSERT_GE(slot_data.sections.size(), 2U);
    const auto &first = slot_data.sections.at(0);
    const auto &continuation = slot_data.sections.at(1);
    EXPECT_EQ(first.sect_1.startPrbc.get(), 0U);
    EXPECT_EQ(first.sect_1.numPrbc.get(), 255U);
    EXPECT_EQ(continuation.sect_1.startPrbc.get(), 255U);
    EXPECT_EQ(continuation.sect_1.numPrbc.get(), 7U);
    EXPECT_EQ(first.dynamic_bfw_source_mode, aerial::oran::DynamicBfwSourceMode::Scalar);
    EXPECT_EQ(continuation.dynamic_bfw_source_mode, aerial::oran::DynamicBfwSourceMode::Scalar);
    ASSERT_TRUE(first.ext11_wire.bfw_source_index.has_value());
    ASSERT_TRUE(continuation.ext11_wire.bfw_source_index.has_value());
    EXPECT_EQ(first.ext11_wire.bfw_source_index, 0U);
    EXPECT_EQ(continuation.ext11_wire.bfw_source_index, 0U);
}

void verify_dl_bfw_dynamic_source(
        const DlBfwRecordTestCase &tc,
        const aerial::oran::CPlaneSlotData &slot_data,
        const aerial::oran::PrbChunk &source_chunk) {
    SCOPED_TRACE(tc.description);
    EXPECT_EQ(source_chunk.bfw.dynamic_source_mode, aerial::oran::DynamicBfwSourceMode::Scalar);
    EXPECT_EQ(source_chunk.bfw.dynamic_source_index, tc.expected_source_index);

    const auto &src = slot_data.bfw.dynamic_source_descriptors[tc.expected_source_index];
    ASSERT_NE(tc.expected_pdsch, nullptr);
    ASSERT_NE(tc.expected_bfw_storage, nullptr);
    EXPECT_EQ(src.start_prb, tc.expected_pdsch->rb_start);
    EXPECT_EQ(src.num_prbs, tc.expected_pdsch->rb_size);
    EXPECT_EQ(src.start_symbol, tc.expected_pdsch->start_sym_index);
    EXPECT_EQ(src.num_symbols, tc.expected_pdsch->num_symbols);
    EXPECT_EQ(src.host_bfws, tc.expected_bfw_storage);
    if (tc.expect_section_limit_split) {
        ASSERT_NO_FATAL_FAILURE(verify_dl_bfw_section_limit_split(src, slot_data));
    }
}

void verify_dl_bfw_unmatched_ue(
        const DlBfwRecordInputs &inputs, const aerial::oran::CPlaneSlotData &slot_data) {
    const auto unmatched = find_dl_chunk_by_allocation(slot_data, inputs.second_pdsch);
    ASSERT_NE(unmatched, slot_data.chunks.end());
    EXPECT_FALSE(unmatched->bfw.has_dynamic_source());
    EXPECT_EQ(unmatched->bfw.static_prg_size, 0);
    EXPECT_EQ(unmatched->bfw.static_num_prgs, 0);
}

void verify_dl_bfw_converted_slot(
        const DlBfwRecordTestCase &tc,
        const DlBfwRecordInputs &inputs,
        const aerial::oran::CPlaneSlotData &slot_data) {
    SCOPED_TRACE(tc.description);
    // Sort keys BFW identity before rb_start, so mixed Scalar/None slots are
    // not in PDU/frequency order. Identify chunks by the allocation itself.
    const aerial::oran::PrbChunk *source_chunk = nullptr;
    if (tc.expected_pdsch != nullptr) {
        const auto it = find_dl_chunk_by_allocation(slot_data, *tc.expected_pdsch);
        ASSERT_NE(it, slot_data.chunks.end());
        source_chunk = &*it;
    } else {
        source_chunk = &slot_data.chunks.at(tc.expected_source_chunk_index);
    }

    EXPECT_EQ(source_chunk->bfw.static_prg_size, tc.expected_static_prg_size);
    ASSERT_EQ(slot_data.bfw.dynamic_source_descriptors.size(), tc.expected_descriptor_count);
    EXPECT_EQ(slot_data.has_dynamic_bfw(), tc.expected_descriptor_count != 0);

    if (tc.expected_descriptor_count != 0) {
        ASSERT_NO_FATAL_FAILURE(verify_dl_bfw_dynamic_source(tc, slot_data, *source_chunk));
    } else {
        EXPECT_EQ(source_chunk->bfw.has_dynamic_source(), tc.expect_dynamic_source);
    }
    if (tc.record_case == DlBfwRecordCase::MatchingAndMismatched) {
        ASSERT_NO_FATAL_FAILURE(verify_dl_bfw_unmatched_ue(inputs, slot_data));
    }
    ASSERT_FALSE(slot_data.msg_infos.empty());
    for (const auto &msg : slot_data.msg_infos) {
        EXPECT_EQ(msg.section_ext_mask, aerial::oran::SectionExtMask::None);
    }
}

void run_dl_bfw_record_case(const DlBfwRecordTestCase &tc, const DlBfwRecordInputs &inputs) {
    SCOPED_TRACE(tc.description);

    const auto buffer = create_dl_bfw_record_request(tc, inputs);
    const auto *request = aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());

    auto config = make_dl_test_config(TEST_NUM_ANTENNA_PORTS);
    config.port_mask_config.bf_enabled = true;
    config.port_mask_config.mimo_mode = aerial::oran::MimoMode::MassiveMimo;

    const DlBfwRecordSets record_sets = make_dl_bfw_record_sets(inputs);
    config.bfw_slot.completion_records = select_dl_bfw_records(tc.record_case, record_sets);

    const EmptyUlDci empty_ul_dci{};
    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    const std::error_code ec = aerial::oran::convert_dl_tti_request_to_cplane(
            *request,
            body_len,
            *empty_ul_dci.request,
            empty_ul_dci.body_len,
            config,
            aerial::oran::SsbCase::CaseB,
            aerial::oran::SubcarrierSpacing::Scs30Khz,
            8,
            slot_data);

    if (tc.expected_error.has_value()) {
        EXPECT_EQ(ec, make_error_code(*tc.expected_error));
        return;
    }

    ASSERT_FALSE(ec) << ec.message();
    ASSERT_EQ(slot_data.chunks.size(), tc.expected_chunk_count);
    ASSERT_NO_FATAL_FAILURE(verify_dl_bfw_converted_slot(tc, inputs, slot_data));
}

// Table-driven test: each row pairs its inputs with the expected record handling; the per-row
// body lives in run_dl_bfw_record_case().
TEST(DlFapiToCPlane, PdschDynamicBfwRecordHandlingTableDriven) {
    const DlBfwRecordInputs inputs{};

    const std::vector<DlBfwRecordTestCase> cases = {
            DlBfwRecordTestCase{
                    .description = "empty_previous_records_omits_ext11",
                    .record_case = DlBfwRecordCase::Empty,
                    .expected_error = std::nullopt,
                    .expected_static_prg_size = 0},
            DlBfwRecordTestCase{
                    .description = "matching_record_creates_descriptor",
                    .record_case = DlBfwRecordCase::Matching,
                    .expected_error = std::nullopt,
                    .expected_static_prg_size = aerial::oran::MAX_PRBS_FR1_100MHZ,
                    .expect_dynamic_source = true,
                    .expected_descriptor_count = 1,
                    .expected_source_index = 0,
                    .expected_pdsch = &inputs.pdsch,
                    .expected_bfw_storage = inputs.storage0.data()},
            DlBfwRecordTestCase{
                    .description = "matching_second_pdsch_ordinal_keeps_source_indices_separate",
                    .record_case = DlBfwRecordCase::MatchingSecondPdschOrdinal,
                    .expected_error = std::nullopt,
                    .expected_static_prg_size = aerial::oran::MAX_PRBS_FR1_100MHZ,
                    .expect_dynamic_source = true,
                    .expected_chunk_count = 2,
                    .expected_descriptor_count = 2,
                    .expected_source_chunk_index = 1,
                    .expected_source_index = 1,
                    .expected_pdsch = &inputs.second_pdsch,
                    .expected_bfw_storage = inputs.storage1.data()},
            DlBfwRecordTestCase{
                    .description = "matching_wide_prg_splits_at_section_limit",
                    .record_case = DlBfwRecordCase::MatchingWidePrg,
                    .expected_error = std::nullopt,
                    .expected_static_prg_size = aerial::oran::MAX_PRBS_FR1_100MHZ,
                    .expect_dynamic_source = true,
                    .expected_descriptor_count = 1,
                    .expected_source_index = 0,
                    .expect_section_limit_split = true,
                    .expected_pdsch = &inputs.wide_pdsch,
                    .expected_bfw_storage = inputs.storage0.data()},
            DlBfwRecordTestCase{
                    .description = "mismatched_previous_record_omits_ext11",
                    .record_case = DlBfwRecordCase::Mismatched,
                    .expected_error = std::nullopt,
                    .expected_static_prg_size = 0},
            DlBfwRecordTestCase{
                    .description = "duplicate_matching_records_is_error",
                    .record_case = DlBfwRecordCase::DuplicateMatch,
                    .expected_error = aerial::oran::OranErrc::InvalidParameter},
            DlBfwRecordTestCase{
                    .description = "unmatched_ue_omits_ext11_when_other_records_exist",
                    .record_case = DlBfwRecordCase::MatchingAndMismatched,
                    .expected_error = std::nullopt,
                    .expected_static_prg_size = aerial::oran::MAX_PRBS_FR1_100MHZ,
                    .expect_dynamic_source = true,
                    .expected_chunk_count = 2,
                    .expected_descriptor_count = 1,
                    .expected_source_chunk_index = 0,
                    .expected_source_index = 0,
                    .expected_pdsch = &inputs.pdsch,
                    .expected_bfw_storage = inputs.storage0.data()},
    };

    for (const auto &tc : cases) {
        ASSERT_NO_FATAL_FAILURE(run_dl_bfw_record_case(tc, inputs));
    }
}

// nrSim 90153: previous-slot BFW CVI stores FAPI BFW pduIndex in UE-group order
// (RNTI 8 is group index 6), while convert_dl walks PDSCH-only ordinals (RNTI 8
// is ordinal 0 here). Binding must use RNTI + covering RB.
TEST(DlFapiToCPlane, DynamicBfwMatchesByRntiWhenBfwPduIndexDiffersFromPdschOrdinal) {
    const PdschPduParams pdsch{
            .rb_start = 0,
            .rb_size = 50,
            .start_sym_index = 0,
            .num_symbols = 14,
            .rnti = 8,
            .dmrs_ports = 0x0001,
            .num_layers = 1,
            .dig_bf_interfaces = 0,
    };

    const auto buffer = create_dl_tti_request_with_pdsch(pdsch);
    const auto *request = aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());

    std::array<std::uint8_t, 4096> storage{};
    std::array<aerial::oran::DynamicBfwCompletionRecord, 1> records = {
            make_pdsch_completion_record(pdsch, storage.data(), /*target_pdu_index=*/6),
    };

    auto config = make_dl_test_config(TEST_NUM_ANTENNA_PORTS);
    config.port_mask_config.bf_enabled = true;
    config.port_mask_config.mimo_mode = aerial::oran::MimoMode::MassiveMimo;
    config.bfw_slot.completion_records = std::span{records};

    const EmptyUlDci empty_ul_dci{};
    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    const std::error_code ec = aerial::oran::convert_dl_tti_request_to_cplane(
            *request,
            body_len,
            *empty_ul_dci.request,
            empty_ul_dci.body_len,
            config,
            aerial::oran::SsbCase::CaseB,
            aerial::oran::SubcarrierSpacing::Scs30Khz,
            8,
            slot_data);

    ASSERT_FALSE(ec) << ec.message();
    ASSERT_EQ(slot_data.bfw.dynamic_source_descriptors.size(), 1U);
    EXPECT_EQ(slot_data.bfw.dynamic_source_descriptors.front().host_bfws, storage.data());
    ASSERT_EQ(slot_data.chunks.size(), 1U);
    EXPECT_EQ(slot_data.chunks.front().bfw.dynamic_source_index, 0);
}

// Shared BFW buffer, CVI layer_base in BFW UE-group order (RNTI 8 at 6), PDSCH
// walk order RNTI 7 then 8. Ext11 must use TTI-order bases 0 then 2 so RU IQ
// compare (active_eaxc_ids in PDSCH DMRS walk order) matches the C-plane TB.
TEST(DlFapiToCPlane, DynamicBfwLayerBaseFollowsPdschWalkNotBfwGroupOrder) {
    const PdschPduParams first_pdsch{
            .rb_start = 0,
            .rb_size = 50,
            .start_sym_index = 0,
            .num_symbols = 14,
            .rnti = 7,
            .dmrs_ports = 0x0003,
            .num_layers = 2,
            .dig_bf_interfaces = 0,
    };
    const PdschPduParams second_pdsch{
            .rb_start = 0,
            .rb_size = 50,
            .start_sym_index = 0,
            .num_symbols = 14,
            .rnti = 8,
            .dmrs_ports = 0x0004,
            .num_layers = 1,
            .dig_bf_interfaces = 0,
    };

    const auto buffer = aerial::oran::test::create_dl_tti_request_with_multiple_pdsch(
            {first_pdsch, second_pdsch});
    const auto *request = aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());

    std::array<std::uint8_t, 4096> storage{};
    auto rec7 = make_pdsch_completion_record(first_pdsch, storage.data(), /*target_pdu_index=*/0);
    rec7.group_num_layers = 16;
    rec7.layer_base = 0;
    auto rec8 = make_pdsch_completion_record(second_pdsch, storage.data(), /*target_pdu_index=*/6);
    rec8.group_num_layers = 16;
    rec8.layer_base = 6;
    std::array records{rec7, rec8};

    auto config = make_dl_test_config(TEST_NUM_ANTENNA_PORTS);
    config.port_mask_config.bf_enabled = true;
    config.port_mask_config.mimo_mode = aerial::oran::MimoMode::MassiveMimo;
    config.bfw_slot.completion_records = std::span{records};

    const EmptyUlDci empty_ul_dci{};
    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    const std::error_code ec = aerial::oran::convert_dl_tti_request_to_cplane(
            *request,
            body_len,
            *empty_ul_dci.request,
            empty_ul_dci.body_len,
            config,
            aerial::oran::SsbCase::CaseB,
            aerial::oran::SubcarrierSpacing::Scs30Khz,
            8,
            slot_data);

    ASSERT_FALSE(ec) << ec.message();
    ASSERT_EQ(slot_data.bfw.dynamic_source_descriptors.size(), 2U);
    EXPECT_EQ(slot_data.bfw.dynamic_source_descriptors[0].layer_base, 0);
    EXPECT_EQ(slot_data.bfw.dynamic_source_descriptors[1].layer_base, 2);
}

TEST(DlFapiToCPlane, Nrsim90612SecondUeCviAntCountNeedNotMatchPdschLayers) {
    const PdschPduParams first_pdsch{
            .rb_start = 0,
            .rb_size = 50,
            .start_sym_index = 0,
            .num_symbols = 14,
            .rnti = 7,
            .dmrs_ports = 0x0001,
            .num_layers = 1,
            .dig_bf_interfaces = 0,
    };
    const PdschPduParams second_pdsch{
            .rb_start = 0,
            .rb_size = 50,
            .start_sym_index = 0,
            .num_symbols = 14,
            .rnti = 8,
            .dmrs_ports = 0x0002,
            .num_layers = 1,
            .dig_bf_interfaces = 0,
    };

    const auto buffer = aerial::oran::test::create_dl_tti_request_with_multiple_pdsch(
            {first_pdsch, second_pdsch});
    const auto *request = aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());

    std::array<std::uint8_t, 4096> storage{};
    auto rec7 = make_pdsch_completion_record(first_pdsch, storage.data(), /*target_pdu_index=*/0);
    rec7.group_num_layers = 16;
    rec7.layer_base = 0;
    auto rec8 = make_pdsch_completion_record(second_pdsch, storage.data(), /*target_pdu_index=*/1);
    rec8.group_num_layers = 16;
    rec8.layer_base = 1;
    rec8.num_layers = 2;
    rec8.ue_layer_indices = {1, 0, 2, 3};
    std::array records{rec7, rec8};

    auto config = make_dl_test_config(TEST_NUM_ANTENNA_PORTS);
    config.port_mask_config.bf_enabled = true;
    config.port_mask_config.mimo_mode = aerial::oran::MimoMode::MassiveMimo;
    config.bfw_slot.completion_records = std::span{records};

    const EmptyUlDci empty_ul_dci{};
    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    const std::error_code ec = aerial::oran::convert_dl_tti_request_to_cplane(
            *request,
            body_len,
            *empty_ul_dci.request,
            empty_ul_dci.body_len,
            config,
            aerial::oran::SsbCase::CaseB,
            aerial::oran::SubcarrierSpacing::Scs30Khz,
            8,
            slot_data);

    ASSERT_FALSE(ec) << ec.message();
    ASSERT_EQ(slot_data.bfw.dynamic_source_descriptors.size(), 2U);
    EXPECT_EQ(slot_data.bfw.dynamic_source_descriptors[0].layer_base, 0);
    EXPECT_EQ(slot_data.bfw.dynamic_source_descriptors[1].layer_base, 1);
    EXPECT_EQ(slot_data.bfw.dynamic_source_descriptors[1].layer_order.num_layers(), 1);
    EXPECT_EQ(slot_data.bfw.dynamic_source_descriptors[1].layer_order.layer_for_port(1), 0);
}

TEST(DlFapiToCPlane, SsbBeamMappingZeroWhenBfDisabled) {
    // With bf_enabled=false, SSB beam_mapping must be 0 regardless of ssb_block_index
    struct SsbBeamTestCase final {
        aerial::oran::SsbCase ssb_case{};
        aerial::oran::SubcarrierSpacing ssb_subcarrier_spacing{};
        std::uint8_t l_max{};
        std::uint8_t max_block_idx{};
    };

    const std::array test_cases = {
            SsbBeamTestCase{
                    aerial::oran::SsbCase::CaseA, aerial::oran::SubcarrierSpacing::Scs15Khz, 4, 4},
            SsbBeamTestCase{
                    aerial::oran::SsbCase::CaseB, aerial::oran::SubcarrierSpacing::Scs30Khz, 4, 4},
            SsbBeamTestCase{
                    aerial::oran::SsbCase::CaseC, aerial::oran::SubcarrierSpacing::Scs30Khz, 8, 8},
    };

    for (const auto &tc : test_cases) {
        for (std::uint8_t block_idx = 0; block_idx < tc.max_block_idx; ++block_idx) {
            SCOPED_TRACE(fmt::format(
                    "SSB Case: {}, Block index: {}", static_cast<int>(tc.ssb_case), block_idx));

            const auto buffer = create_dl_tti_request_with_ssb(
                    SsbPduParams{.ssb_block_index = block_idx, .ssb_offset_point_a = 0});
            const auto *request =
                    aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());

            aerial::oran::CPlaneSlotData slot_data;
            reserve_test_slot_data(slot_data);
            const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
            const auto config = make_dl_test_config(TEST_NUM_ANTENNA_PORTS);

            const EmptyUlDci empty_ul_dci{};
            const std::error_code ec = aerial::oran::convert_dl_tti_request_to_cplane(
                    *request,
                    body_len,
                    *empty_ul_dci.request,
                    empty_ul_dci.body_len,
                    config,
                    tc.ssb_case,
                    tc.ssb_subcarrier_spacing,
                    tc.l_max,
                    slot_data);

            ASSERT_FALSE(ec) << "Error: " << ec.message();
            ASSERT_GE(slot_data.msg_infos.size(), 1U);

            // bf_enabled=false → beam_mapping=0, beamId=0 in section pool
            auto sections = slot_data.get_sections(slot_data.msg_infos.at(0));
            EXPECT_EQ(sections[0].beam_mapping, aerial::oran::BeamMapping{});
            EXPECT_EQ(sections[0].sect_1.beamId.get(), 0U);
        }
    }
}

TEST(DlFapiToCPlane, DlTtiRequestClearsVector) {
    const auto buffer = create_dl_tti_request_with_pdsch(
            PdschPduParams{.rb_start = 0, .rb_size = 50, .start_sym_index = 0, .num_symbols = 14});
    const auto *request = aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());

    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    slot_data.msg_infos.resize(100); // Pre-fill with dummy data

    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    const auto config = make_dl_test_config(TEST_NUM_ANTENNA_PORTS);

    const EmptyUlDci empty_ul_dci{};
    // Use CaseB to vary SSB case coverage (no SSB in this PDSCH-only test)
    const std::error_code ec = aerial::oran::convert_dl_tti_request_to_cplane(
            *request,
            body_len,
            *empty_ul_dci.request,
            empty_ul_dci.body_len,
            config,
            aerial::oran::SsbCase::CaseB,
            aerial::oran::SubcarrierSpacing::Scs30Khz,
            4,
            slot_data);

    ASSERT_FALSE(ec) << "Error: " << ec.message();
    EXPECT_EQ(slot_data.msg_infos.size(), 1U); // Should be cleared and have only new messages
}

TEST(DlFapiToCPlane, TimingExtraction) {
    const auto buffer = create_dl_tti_request_with_pdsch(
            PdschPduParams{.rb_start = 0, .rb_size = 50, .start_sym_index = 0, .num_symbols = 14});
    const auto *request = aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
    const EmptyUlDci empty_ul_dci{};

    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    const auto config = make_dl_test_config(TEST_NUM_ANTENNA_PORTS);

    // Use CaseC with L_max=8 to vary SSB case coverage (no SSB in this PDSCH-only test)
    const std::error_code ec = aerial::oran::convert_dl_tti_request_to_cplane(
            *request,
            body_len,
            *empty_ul_dci.request,
            empty_ul_dci.body_len,
            config,
            aerial::oran::SsbCase::CaseC,
            aerial::oran::SubcarrierSpacing::Scs30Khz,
            8,
            slot_data);

    ASSERT_FALSE(ec) << "Error: " << ec.message();
    ASSERT_GE(slot_data.msg_infos.size(), 1U);

    // Request has sfn=100, slot=5
    // For 30 kHz (2 slots per subframe): subframe_id = 5/2 = 2, slot_id = 5%2 = 1
    const auto &radio_hdr =
            slot_data.msg_infos.at(0).section_common_hdr.sect_1_common_hdr.radioAppHdr;
    EXPECT_EQ(radio_hdr.frameId, 100);
    EXPECT_EQ(radio_hdr.subframeId.get(), 2U);
    EXPECT_EQ(radio_hdr.slotId.get(), 1U);
}

// ============================================================================
// Mixed PDU and Multiple PDU Tests
// ============================================================================

/// Create DL_TTI request with multiple PDSCH PDUs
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
                        .num_symbols = num_sym,
                        .dmrs_ports = 0x000F});
        offset += pdu_config_size;
    }

    return buffer;
}

/// Parameters for mixed PDSCH + SSB test requests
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

// ============================================================================
// Full Conversion Tests with Mixed PDU Types
// ============================================================================

TEST(DlFapiToCPlane, ConvertMixedPdschAndSsb) {
    // Test full conversion pipeline with PDSCH + SSB using CaseB
    const auto buffer = create_dl_tti_request_with_pdsch_and_ssb(MixedPdschSsbParams{
            .pdsch =
                    PdschPduParams{
                            .rb_start = 0, .rb_size = 50, .start_sym_index = 0, .num_symbols = 14},
            .ssb_block_index = 0});
    const auto *request = aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
    const EmptyUlDci empty_ul_dci{};

    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    const auto config = make_dl_test_config(TEST_NUM_ANTENNA_PORTS);

    const std::error_code ec = aerial::oran::convert_dl_tti_request_to_cplane(
            *request,
            body_len,
            *empty_ul_dci.request,
            empty_ul_dci.body_len,
            config,
            aerial::oran::SsbCase::CaseB,
            aerial::oran::SubcarrierSpacing::Scs30Khz,
            4,
            slot_data);

    ASSERT_FALSE(ec) << "Error: " << ec.message();
    // Should have at least 1 message template (PDSCH + SSB may have different templates)
    EXPECT_GE(slot_data.msg_infos.size(), 1U);

    // All messages should be downlink direction
    for (const auto &msg_info : slot_data.msg_infos) {
        EXPECT_EQ(msg_info.data_direction, DIRECTION_DOWNLINK);
    }
}

TEST(DlFapiToCPlane, ConvertMultiplePdschMerged) {
    // Test conversion with multiple PDSCH PDUs that should merge
    const auto buffer = create_dl_tti_request_with_multiple_pdsch(
            {{0, 50, 0, 14}, {50, 50, 0, 14}}); // Contiguous, should merge
    const auto *request = aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
    const EmptyUlDci empty_ul_dci{};

    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    const auto config = make_dl_test_config(TEST_NUM_ANTENNA_PORTS);

    // Use CaseC with L_max=8 to vary SSB case coverage (no SSB in PDSCH merging tests)
    const std::error_code ec = aerial::oran::convert_dl_tti_request_to_cplane(
            *request,
            body_len,
            *empty_ul_dci.request,
            empty_ul_dci.body_len,
            config,
            aerial::oran::SsbCase::CaseC,
            aerial::oran::SubcarrierSpacing::Scs30Khz,
            8,
            slot_data);

    ASSERT_FALSE(ec) << "Error: " << ec.message();
    // Single message template covers all antenna ports via port_mask
    EXPECT_EQ(slot_data.msg_infos.size(), 1U);

    // Verify merged allocation (100 RBs total)
    const auto &msg_info = slot_data.msg_infos.at(0);
    EXPECT_EQ(msg_info.port_mask, 0x000FULL); // 4 ports
    auto sections = slot_data.get_sections(msg_info);
    ASSERT_GE(sections.size(), 1U);
    // Section should cover the merged 100 RBs
    std::uint16_t total_rbs = 0;
    for (const auto &section : sections) {
        total_rbs += static_cast<std::uint16_t>(section.sect_1.numPrbc.get());
    }
    EXPECT_EQ(total_rbs, 100);
}

TEST(DlFapiToCPlane, ConvertMultiplePdschNonContiguous) {
    // Test conversion with non-contiguous PDSCH PDUs (should not merge PRBs)
    const auto buffer = create_dl_tti_request_with_multiple_pdsch(
            {{0, 50, 0, 14}, {100, 50, 0, 14}}); // Gap between allocations
    const auto *request = aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());

    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    const auto config = make_dl_test_config(TEST_NUM_ANTENNA_PORTS);

    const EmptyUlDci empty_ul_dci{};
    // Use CaseB to vary SSB case coverage (no SSB in PDSCH non-contiguous tests)
    const std::error_code ec = aerial::oran::convert_dl_tti_request_to_cplane(
            *request,
            body_len,
            *empty_ul_dci.request,
            empty_ul_dci.body_len,
            config,
            aerial::oran::SsbCase::CaseB,
            aerial::oran::SubcarrierSpacing::Scs30Khz,
            4,
            slot_data);

    ASSERT_FALSE(ec) << "Error: " << ec.message();
    // Single message template covers all antenna ports via port_mask
    EXPECT_EQ(slot_data.msg_infos.size(), 1U);

    // Verify total RBs across all sections in the message covers the full allocation
    const auto &msg_info = slot_data.msg_infos.at(0);
    EXPECT_EQ(msg_info.port_mask, 0x000FULL); // 4 ports
    auto sections = slot_data.get_sections(msg_info);
    EXPECT_GE(sections.size(), 2U) << "Expected at least 2 sections";

    std::uint16_t total_rbs = 0;
    for (const auto &section : sections) {
        total_rbs += static_cast<std::uint16_t>(section.sect_1.numPrbc.get());
    }
    EXPECT_EQ(total_rbs, 100); // 50 + 50 RBs total
    EXPECT_EQ(msg_info.data_direction, DIRECTION_DOWNLINK);
}

/// Test case for mixed PDU conversion with varying SSB cases
struct MixedPduConversionTestCase final {
    std::string_view description;
    std::uint16_t pdsch_rb_start{};
    std::uint16_t pdsch_rb_size{};
    std::uint8_t pdsch_start_sym{};
    std::uint8_t pdsch_num_sym{};
    std::uint8_t ssb_block_index{};
    aerial::oran::SsbCase ssb_case{};
    aerial::oran::SubcarrierSpacing ssb_subcarrier_spacing{};
    std::uint8_t l_max{};
    std::uint16_t num_antenna_ports{};
    std::size_t min_expected_messages{};
};

TEST(DlFapiToCPlane, MixedPduConversionTableDriven) {
    // PDSCH and SSB produce separate message templates (2 msg_infos minimum)
    const std::vector<MixedPduConversionTestCase> test_cases = {
            // CaseA with L_max=4
            {"PDSCH_50RB_SSB_Block0_CaseA_4Ports",
             0,
             50,
             0,
             14,
             0,
             aerial::oran::SsbCase::CaseA,
             aerial::oran::SubcarrierSpacing::Scs15Khz,
             4,
             4,
             2}, // PDSCH + SSB templates
            // CaseB with L_max=4 (30 kHz TDD)
            {"PDSCH_100RB_SSB_Block1_CaseB_4Ports",
             50,
             100,
             0,
             14,
             1,
             aerial::oran::SsbCase::CaseB,
             aerial::oran::SubcarrierSpacing::Scs30Khz,
             4,
             4,
             2},
            // CaseC with L_max=8 (30 kHz FDD, higher frequency)
            {"PDSCH_273RB_SSB_Block2_CaseC_8Ports",
             0,
             273,
             0,
             14,
             2,
             aerial::oran::SsbCase::CaseC,
             aerial::oran::SubcarrierSpacing::Scs30Khz,
             8,
             8,
             2},
            // CaseB with L_max=8 (30 kHz TDD, higher frequency)
            {"PDSCH_Small_SSB_Block3_CaseB_1Port",
             0,
             10,
             0,
             7,
             3,
             aerial::oran::SsbCase::CaseB,
             aerial::oran::SubcarrierSpacing::Scs30Khz,
             8,
             1,
             2},
    };

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.description);

        const auto buffer = create_dl_tti_request_with_pdsch_and_ssb(MixedPdschSsbParams{
                .pdsch =
                        PdschPduParams{
                                .rb_start = tc.pdsch_rb_start,
                                .rb_size = tc.pdsch_rb_size,
                                .start_sym_index = tc.pdsch_start_sym,
                                .num_symbols = tc.pdsch_num_sym},
                .ssb_block_index = tc.ssb_block_index});
        const auto *request =
                aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());

        aerial::oran::CPlaneSlotData slot_data;
        reserve_test_slot_data(slot_data);
        const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
        const auto config = make_dl_test_config(tc.num_antenna_ports);

        const EmptyUlDci empty_ul_dci{};
        const std::error_code ec = aerial::oran::convert_dl_tti_request_to_cplane(
                *request,
                body_len,
                *empty_ul_dci.request,
                empty_ul_dci.body_len,
                config,
                tc.ssb_case,
                tc.ssb_subcarrier_spacing,
                tc.l_max,
                slot_data);

        ASSERT_FALSE(ec) << "Error: " << ec.message();
        EXPECT_GE(slot_data.msg_infos.size(), tc.min_expected_messages);

        // Verify all messages have correct direction
        for (const auto &msg_info : slot_data.msg_infos) {
            EXPECT_EQ(msg_info.data_direction, DIRECTION_DOWNLINK);
        }
    }
}

// ============================================================================

/// UL_DCI conversion test case
struct UlDciConversionTestCase final {
    std::string_view description;
    bool has_dl_pdsch{};                  //!< Include PDSCH in DL_TTI
    bool has_dl_pdcch{};                  //!< Include PDCCH in DL_TTI
    bool has_ul_dci_pdcch{};              //!< Include PDCCH in UL_DCI
    std::uint16_t num_antenna_ports{4};   //!< Number of antenna ports
    std::size_t expected_min_msg_count{}; //!< Minimum expected C-plane messages
};

TEST(DlFapiToCPlane, ConvertUlDciTableDriven) {
    // Expected message counts: chunks with same start_symbol group into 1 message (multiple
    // sections) PDSCH (start_sym=2) and PDCCH (start_sym=0) have different start symbols → separate
    // messages Multiple PDCCH with same start_sym but different num_symbols → 1 message, multiple
    // sections
    const std::vector<UlDciConversionTestCase> test_cases = {
            {"UlDciOnly_Pdcch", false, false, true, 4, 1},
            {"DlTti_Pdsch_Only", true, false, false, 4, 1},
            {"DlTti_Pdsch_Plus_UlDci_Pdcch", true, false, true, 4, 2},
            {"DlTti_Pdcch_Plus_UlDci_Pdcch", false, true, true, 4, 1}, // Same start_sym → 1 msg
            {"BothEmpty_NoMessages", false, false, false, 4, 0},
    };

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.description);

        // Create DL_TTI request based on test case
        std::vector<std::uint8_t> dl_buffer;
        if (tc.has_dl_pdsch) {
            dl_buffer = create_dl_tti_request_with_pdsch(PdschPduParams{
                    .rb_start = 50, .rb_size = 100, .start_sym_index = 2, .num_symbols = 12});
        } else if (tc.has_dl_pdcch) {
            dl_buffer = create_dl_tti_request_with_pdcch(PdcchPduParams{
                    .freq_domain_resource = {0x80, 0, 0, 0, 0, 0},
                    .start_sym_index = 0,
                    .duration_sym = 3,
                    .bwp_start = 0});
        } else {
            dl_buffer = create_empty_dl_tti_request();
        }
        const auto *dl_request =
                aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(dl_buffer.data());

        // Create UL_DCI request based on test case
        // Use {0x0F} (RB groups 4-7) to avoid overlap with DL_TTI PDCCH {0x80} (RB group 0)
        std::vector<std::uint8_t> ul_dci_buffer;
        if (tc.has_ul_dci_pdcch) {
            ul_dci_buffer = create_ul_dci_request_with_pdcch(PdcchPduParams{
                    .freq_domain_resource = {0x0F, 0, 0, 0, 0, 0},
                    .start_sym_index = 0,
                    .duration_sym = 2,
                    .bwp_start = 0});
        } else {
            ul_dci_buffer = create_empty_ul_dci_request();
        }
        const auto *ul_dci_request =
                aerial::casts::assume_cast<const scf_fapi_ul_dci_t>(ul_dci_buffer.data());

        const auto config = make_dl_test_config(tc.num_antenna_ports);
        aerial::oran::CPlaneSlotData slot_data{};
        reserve_test_slot_data(slot_data);

        const std::size_t dl_body_len = dl_buffer.size() - sizeof(scf_fapi_body_header_t);
        const std::size_t ul_dci_body_len = ul_dci_buffer.size() - sizeof(scf_fapi_body_header_t);
        const std::error_code ec = aerial::oran::convert_dl_tti_request_to_cplane(
                *dl_request,
                dl_body_len,
                *ul_dci_request,
                ul_dci_body_len,
                config,
                aerial::oran::SsbCase::CaseB,
                aerial::oran::SubcarrierSpacing::Scs30Khz,
                8,
                slot_data);

        ASSERT_FALSE(ec) << "Error: " << ec.message();

        if (tc.expected_min_msg_count == 0) {
            EXPECT_TRUE(slot_data.msg_infos.empty());
        } else {
            EXPECT_GE(slot_data.msg_infos.size(), tc.expected_min_msg_count)
                    << "Expected at least " << tc.expected_min_msg_count << " messages";
        }
    }
}

// ============================================================================
// Single Section Mode Tests (DL)
// ============================================================================

/// Test case for DL single section mode conversion
struct DlSingleSectionTestCase final {
    std::string_view description;
    bool has_pdsch{};
    bool has_csirs{};
    std::uint16_t bandwidth_prbs{};
    bool expect_error{};
    std::size_t expected_min_msgs{};
};

TEST(ConvertDlTtiRequestSingleSectionMode, TableDriven) {
    const std::vector<DlSingleSectionTestCase> test_cases = {
            // Basic PDSCH collapse
            {"SinglePdsch", true, false, 273, false, 1},

            // PDSCH + CSI-RS collapsed together
            {"PdschAndCsirs", true, true, 273, false, 1},

            // Invalid bandwidth
            {"InvalidBandwidth", true, false, 0, true, 0},

            // Different bandwidth
            {"Bandwidth100Prb", true, false, 100, false, 1},
    };

    constexpr std::size_t HEADER_SIZE = sizeof(scf_fapi_dl_tti_req_t);
    constexpr std::size_t PDU_HEADER_SIZE = 2 * sizeof(std::uint16_t);
    const std::size_t pdsch_config_size = get_pdsch_pdu_total_size();
    constexpr std::size_t CSIRS_CONFIG_SIZE = sizeof(scf_fapi_csi_rsi_pdu_t);
    const std::size_t pdsch_total_size = PDU_HEADER_SIZE + pdsch_config_size;
    constexpr std::size_t CSIRS_TOTAL_SIZE = PDU_HEADER_SIZE + CSIRS_CONFIG_SIZE;

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.description);

        // Calculate buffer size
        std::size_t total_size = HEADER_SIZE;
        std::uint8_t num_pdus = 0;
        if (tc.has_pdsch) {
            total_size += pdsch_total_size;
            ++num_pdus;
        }
        if (tc.has_csirs) {
            total_size += CSIRS_TOTAL_SIZE;
            ++num_pdus;
        }

        std::vector<std::uint8_t> buffer(total_size, 0);
        const gsl_lite::not_null<scf_fapi_dl_tti_req_t *> request{
                aerial::casts::assume_cast<scf_fapi_dl_tti_req_t>(buffer.data())};
        request->sfn = 100;
        request->slot = 5;
        request->num_pdus = num_pdus;
        request->ngroup = 0;

        std::size_t offset = HEADER_SIZE;

        // Add PDSCH if needed
        if (tc.has_pdsch) {
            auto pdu_span = std::span{buffer}.subspan(offset);
            auto pdu_type = static_cast<std::uint16_t>(DL_TTI_PDU_TYPE_PDSCH);
            std::memcpy(pdu_span.data(), &pdu_type, sizeof(std::uint16_t));
            auto pdu_size_field = static_cast<std::uint16_t>(pdsch_total_size);
            std::memcpy(
                    pdu_span.subspan(sizeof(std::uint16_t)).data(),
                    &pdu_size_field,
                    sizeof(std::uint16_t));
            offset += PDU_HEADER_SIZE;
            create_basic_pdsch_pdu(
                    std::span{buffer}.subspan(offset),
                    PdschPduParams{
                            .rb_start = 10,
                            .rb_size = 50,
                            .start_sym_index = 2,
                            .num_symbols = 12});
            offset += pdsch_config_size;
        }

        // Add CSI-RS if needed
        if (tc.has_csirs) {
            auto pdu_span = std::span{buffer}.subspan(offset);
            auto pdu_type = static_cast<std::uint16_t>(DL_TTI_PDU_TYPE_CSI_RS);
            std::memcpy(pdu_span.data(), &pdu_type, sizeof(std::uint16_t));
            auto pdu_size_field = static_cast<std::uint16_t>(CSIRS_TOTAL_SIZE);
            std::memcpy(
                    pdu_span.subspan(sizeof(std::uint16_t)).data(),
                    &pdu_size_field,
                    sizeof(std::uint16_t));
            offset += PDU_HEADER_SIZE;
            const auto csirs_pdu = create_basic_csirs_pdu(CsiRsPduParams{
                    .row = 4,
                    .freq_domain = 0x0001,
                    .sym_l0 = 0,
                    .sym_l1 = 0,
                    .start_rb = 150,
                    .num_of_rbs = 50});
            std::memcpy(std::span{buffer}.subspan(offset).data(), &csirs_pdu, CSIRS_CONFIG_SIZE);
        }

        const EmptyUlDci empty_ul_dci{};

        auto config = make_dl_test_config(TEST_NUM_ANTENNA_PORTS);
        config.bandwidth_prbs = tc.bandwidth_prbs;
        config.ru_config.section_mode = aerial::oran::RuSectionMode::SingleSection;

        aerial::oran::CPlaneSlotData slot_data{};
        reserve_test_slot_data(slot_data);
        const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);

        const std::error_code ec = aerial::oran::convert_dl_tti_request_to_cplane(
                *request,
                body_len,
                *empty_ul_dci.request,
                empty_ul_dci.body_len,
                config,
                aerial::oran::SsbCase::CaseB,
                aerial::oran::SubcarrierSpacing::Scs30Khz,
                8,
                slot_data);

        if (tc.expect_error) {
            EXPECT_EQ(ec, aerial::oran::OranErrc::InvalidParameter);
            continue;
        }

        ASSERT_FALSE(ec) << "Conversion error: " << ec.message();
        EXPECT_GE(slot_data.msg_infos.size(), tc.expected_min_msgs);

        // Verify section has startPrbc = 0 (collapsed to full bandwidth)
        if (tc.expected_min_msgs > 0) {
            const auto &msg = slot_data.msg_infos.at(0);
            auto sections = slot_data.get_sections(msg);
            ASSERT_GE(sections.size(), 1U);
            EXPECT_EQ(sections[0].sect_1.startPrbc.get(), 0U);
        }
    }
}

TEST(ConvertDlTtiRequestSingleSectionMode, ConfiguredRegionControlsSsbTimingOnly) {
    const auto buffer = create_dl_tti_request_with_ssb(
            SsbPduParams{.ssb_block_index = 1, .ssb_offset_point_a = 0});
    const auto *request = aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
    const EmptyUlDci empty_ul_dci{};

    auto config = make_dl_test_config(TEST_NUM_ANTENNA_PORTS);
    config.bandwidth_prbs = 273;
    config.ru_config.section_mode = aerial::oran::RuSectionMode::SingleSection;
    config.ru_config.section = {.start_symbol = 0, .num_symbols = 14};

    aerial::oran::CPlaneSlotData slot_data{};
    reserve_test_slot_data(slot_data);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);

    const std::error_code ec = aerial::oran::convert_dl_tti_request_to_cplane(
            *request,
            body_len,
            *empty_ul_dci.request,
            empty_ul_dci.body_len,
            config,
            aerial::oran::SsbCase::CaseB,
            aerial::oran::SubcarrierSpacing::Scs30Khz,
            4,
            slot_data);

    ASSERT_FALSE(ec) << "Conversion error: " << ec.message();
    ASSERT_EQ(slot_data.msg_infos.size(), 1U);

    const auto &msg = slot_data.msg_infos.front();
    const auto sections = slot_data.get_sections(msg);
    ASSERT_EQ(sections.size(), 1U);
    EXPECT_EQ(msg.section_common_hdr.sect_1_common_hdr.radioAppHdr.startSymbolId.get(), 8U);
    EXPECT_EQ(sections.front().sect_1.numSymbol.get(), 4U);
    EXPECT_EQ(msg.tx_window_start, config.tx_windows.tx_window_start);
}

// ============================================================================
// Channel Type Propagation Tests
// ============================================================================

TEST(DlFapiToCPlane, MsgInfoCarriesChannelType) {
    // PDSCH + CSI-RS multi-channel request
    const auto buffer = create_dl_tti_request_multi_channel(MultiChannelDlRequest{
            .pdsch =
                    PdschPduParams{
                            .rb_start = 0,
                            .rb_size = 100,
                            .num_symbols = 14,
                            .dmrs_ports = 0x000F,
                            .dig_bf_interfaces = 4},
            .pdcch = std::nullopt,
            .ssb = std::nullopt,
            .csirs = CsiRsPduParams{
                    .row = 4,
                    .freq_domain = 0x0001,
                    .sym_l0 = 4,
                    .start_rb = 40,
                    .num_of_rbs = 20}});

    const auto *request = aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
    const EmptyUlDci empty_ul_dci{};

    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    const auto config = make_dl_test_config(TEST_NUM_ANTENNA_PORTS);

    const std::error_code ec = aerial::oran::convert_dl_tti_request_to_cplane(
            *request,
            body_len,
            *empty_ul_dci.request,
            empty_ul_dci.body_len,
            config,
            aerial::oran::SsbCase::CaseB,
            aerial::oran::SubcarrierSpacing::Scs30Khz,
            8,
            slot_data);

    ASSERT_FALSE(ec) << "Error: " << ec.message();
    ASSERT_GE(slot_data.msg_infos.size(), 1U);

    // Verify channel_type propagation: mux-paired CSI-RS sections are in
    // PDSCH-typed messages. Standalone CSI-RS messages may also appear for
    // ports not carrying PDSCH. Every msg_info must be Pdsch or CsiRs.
    bool has_pdsch = false;
    for (const auto &msg : slot_data.msg_infos) {
        EXPECT_EQ(msg.data_direction, DIRECTION_DOWNLINK);
        if (msg.channel_type == aerial::oran::ChannelType::Pdsch) {
            has_pdsch = true;
        } else if (msg.channel_type == aerial::oran::ChannelType::CsiRs) {
            // CSI-RS-only messages may appear for ports not in PDSCH
        } else {
            ADD_FAILURE() << "Unexpected channel_type in DL PDSCH+CSI-RS request";
        }
    }
    EXPECT_TRUE(has_pdsch) << "Expected PDSCH channel_type in msg_infos";
}

// ============================================================================
// Modulation Compression End-to-End DL Conversion Tests
// ============================================================================

template <typename Pred>
bool any_section(const aerial::oran::CPlaneSlotData &slot_data, Pred pred) {
    return std::ranges::any_of(slot_data.msg_infos, [&slot_data, &pred](const auto &msg) {
        const auto sections = slot_data.get_sections(msg);
        return std::ranges::any_of(sections, pred);
    });
}

/// Find the first modcomp PDSCH data message with iq_width >= min_iq_width.
/// Skips DMRS-only messages. Returns nullptr if not found.
[[nodiscard]] const aerial::oran::OranCPlaneMsgInfo *find_modcomp_data_msg(
        const aerial::oran::CPlaneSlotData &slot_data, const std::uint8_t min_iq_width) {
    for (const auto &msg : slot_data.msg_infos) {
        if (msg.channel_type == aerial::oran::ChannelType::PdschDmrs) {
            continue;
        }
        // Modcomp width is internal metadata; DL wire udCompHdr is 0.
        if (msg.modcomp_iq_width >= min_iq_width && msg.modcomp_iq_width > 0) {
            return &msg;
        }
    }
    return nullptr;
}

[[nodiscard]] std::vector<const aerial::oran::OranCPlaneMsgInfo *>
collect_modcomp_pdsch_msgs(const aerial::oran::CPlaneSlotData &slot_data) {
    std::vector<const aerial::oran::OranCPlaneMsgInfo *> out;
    for (const auto &msg : slot_data.msg_infos) {
        if (msg.channel_type != aerial::oran::ChannelType::Pdsch) {
            continue;
        }
        // Modcomp width is internal metadata; DL wire udCompHdr is 0.
        if (msg.modcomp_iq_width > 0) {
            out.push_back(&msg);
        }
    }
    return out;
}

std::uint8_t get_type1_message_start_symbol(const aerial::oran::OranCPlaneMsgInfo &msg_info) {
    return static_cast<std::uint8_t>(
            msg_info.section_common_hdr.sect_1_common_hdr.radioAppHdr.startSymbolId.get());
}

void expect_messages_sorted_by_tx_window(const aerial::oran::CPlaneSlotData &slot_data) {
    for (std::size_t i = 1; i < slot_data.msg_infos.size(); ++i) {
        SCOPED_TRACE(fmt::format("msg {}", i));
        EXPECT_LE(
                slot_data.msg_infos[i - 1].tx_window_start, slot_data.msg_infos[i].tx_window_start)
                << "C-plane messages must be emitted in transmit-window order";
    }
}

void expect_section_num_symbols_with_zero_sym_inc(
        const aerial::oran::CPlaneSlotData &slot_data,
        const std::vector<std::uint8_t> &expected_num_symbols) {
    ASSERT_EQ(slot_data.sections.size(), expected_num_symbols.size());

    for (std::size_t i = 0; i < slot_data.sections.size(); ++i) {
        SCOPED_TRACE(fmt::format("section {}", i));
        EXPECT_EQ(slot_data.sections[i].sect_1.numSymbol.get(), expected_num_symbols.at(i));
        EXPECT_EQ(slot_data.sections[i].sect_1.symInc.get(), 0U);
    }
}

void expect_muxed_pdsch_ext5_primary_re_masks_match_section_headers(
        const aerial::oran::CPlaneSlotData &slot_data) {
    bool checked = false;
    for (std::size_t section_idx = 0; section_idx < slot_data.sections.size(); ++section_idx) {
        const auto &csirs_section = slot_data.sections[section_idx];
        if (!csirs_section.csirs_of_multiplex_pdsch_csirs) {
            continue;
        }

        ASSERT_GT(csirs_section.section_id_lookback_index, 0U);
        ASSERT_GE(section_idx, csirs_section.section_id_lookback_index);
        const auto &pdsch_section =
                slot_data.sections[section_idx - csirs_section.section_id_lookback_index];
        ASSERT_TRUE(
                aerial::oran::has_ext(pdsch_section.ext_mask, aerial::oran::SectionExtMask::Ext5));

        const auto ext5 = pdsch_section.ext5_wire.extract();
        EXPECT_EQ(ext5.first.re_mask, pdsch_section.sect_1.reMask.get())
                << "Muxed PDSCH Ext5 primary mask must match PDSCH section header";
        checked = true;
    }
    EXPECT_TRUE(checked) << "Expected at least one muxed CSI-RS section";
}

void expect_modcomp_section_re_mask_on_symbol(
        const aerial::oran::CPlaneSlotData &slot_data,
        const std::uint8_t symbol,
        const std::uint16_t expected_re_mask) {
    bool found = false;
    for (const auto &msg : slot_data.msg_infos) {
        if (msg.channel_type != aerial::oran::ChannelType::Pdsch &&
            msg.channel_type != aerial::oran::ChannelType::PdschDmrs) {
            continue;
        }
        if (get_type1_message_start_symbol(msg) != symbol) {
            continue;
        }
        for (const auto &section : slot_data.get_sections(msg)) {
            if (!section.modcomp_scaling.has_value()) {
                continue;
            }
            if (section.sect_1.reMask.get() != expected_re_mask) {
                continue;
            }
            const auto ext5 = section.ext5_wire.extract();
            EXPECT_EQ(ext5.first.re_mask, expected_re_mask)
                    << "Ext5 primary mask must match the rate-matched section header";
            found = true;
        }
    }
    EXPECT_TRUE(found) << "Expected a modcomp section with the requested symbol and RE mask";
}

TEST(DlFapiToCPlane, ModcompPdschQamVariants) {
    struct TestCase final {
        std::string_view description;
        std::uint8_t qam_mod_order{};
        std::uint8_t power_control_offset{};
        std::uint8_t power_control_offset_ss{};
        std::uint8_t expected_min_iq_width{};
    };

    const std::vector<TestCase> test_cases = {
            {"Qpsk_0dB", 2, 8, 1, 1},
            {"16Qam_0dB", 4, 8, 1, 2},
            {"64Qam_0dB", 6, 8, 1, 3},
            {"256Qam_0dB", 8, 8, 1, 4},
            {"64Qam_3dB", 6, 8, 2, 3},
    };

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.description);

        const auto buffer = create_dl_tti_request_with_pdsch(PdschPduParams{
                .rb_start = 0,
                .rb_size = 50,
                .start_sym_index = 2,
                .num_symbols = 12,
                .dmrs_ports = 0x0001,
                .qam_mod_order = tc.qam_mod_order,
                .num_dmrs_cdm_grps_no_data = 2,
                .dl_dmrs_sym_pos = 0x0004,
                .power_control_offset = tc.power_control_offset,
                .power_control_offset_ss = tc.power_control_offset_ss});
        const auto *request =
                aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
        const EmptyUlDci empty_ul_dci{};

        aerial::oran::CPlaneSlotData slot_data;
        reserve_test_slot_data(slot_data);
        const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
        const auto config = make_dl_modcomp_config(TEST_NUM_ANTENNA_PORTS);

        const std::error_code ec = aerial::oran::convert_dl_tti_request_to_cplane(
                *request,
                body_len,
                *empty_ul_dci.request,
                empty_ul_dci.body_len,
                config,
                aerial::oran::SsbCase::CaseB,
                aerial::oran::SubcarrierSpacing::Scs30Khz,
                8,
                slot_data);

        ASSERT_FALSE(ec) << "Error: " << ec.message();
        ASSERT_GE(slot_data.msg_infos.size(), 1U);

        // With deferred DMRS splitting, the data message may not be first
        const auto *data_msg = find_modcomp_data_msg(slot_data, tc.expected_min_iq_width);
        ASSERT_NE(data_msg, nullptr)
                << "No data message with iq_width >= " << +tc.expected_min_iq_width;
        EXPECT_TRUE(aerial::oran::has_ext(
                data_msg->section_ext_mask, aerial::oran::SectionExtMask::Ext5));

        const auto sections = slot_data.get_sections(*data_msg);
        ASSERT_GE(sections.size(), 1U);
        for (std::size_t i = 0; i < sections.size(); ++i) {
            SCOPED_TRACE(fmt::format("section {}", i));
            ASSERT_TRUE(sections[i].modcomp_scaling.has_value());
            // NOLINTNEXTLINE(bugprone-unchecked-optional-access)
            EXPECT_GT(sections[i].modcomp_scaling->scaling_value_0, 0.0F);
            // NOLINTNEXTLINE(bugprone-unchecked-optional-access)
            EXPECT_GT(sections[i].modcomp_scaling->iq_width, 0);
            EXPECT_EQ(sections[i].sect_1.ef.get(), 1U);
        }

        const auto expected_w = tc.expected_min_iq_width;
        EXPECT_TRUE(std::ranges::any_of(
                sections,
                [expected_w](const auto &s) {
                    return s.modcomp_scaling.has_value() && s.modcomp_scaling->num_sections == 1 &&
                           s.modcomp_scaling->iq_width == expected_w;
                }))
                << "No data section with expected iq_width=" << +expected_w;
    }
}

TEST(DlFapiToCPlane, ModcompNonMuxedDmrsSplit) {
    struct TestCase final {
        std::string_view description;
        std::uint16_t rb_size{};
        std::uint16_t dmrs_bitmap{};
        std::vector<std::uint8_t> expected_num_symbols;
    };

    const std::vector<TestCase> cases = {
            {.description = "single DMRS symbol",
             .rb_size = 50,
             .dmrs_bitmap = 0x0004,
             .expected_num_symbols = {2, 1, 11}},
            {.description = "two separated DMRS symbols",
             .rb_size = 50,
             .dmrs_bitmap = 0x0804,
             .expected_num_symbols = {2, 1, 8, 1, 2}},
            {.description = "consecutive DMRS symbols collapse to one region",
             .rb_size = 50,
             .dmrs_bitmap = 0x000C,
             .expected_num_symbols = {2, 2, 10}},
            {.description = "large allocation splits each region by PRB",
             .rb_size = 270,
             .dmrs_bitmap = 0x0004,
             .expected_num_symbols = {2, 2, 1, 1, 11, 11}},
    };

    for (const auto &tc : cases) {
        SCOPED_TRACE(tc.description);

        const auto buffer = create_dl_tti_request_with_pdsch(PdschPduParams{
                .rb_start = 0,
                .rb_size = tc.rb_size,
                .start_sym_index = 0,
                .num_symbols = 14,
                .dmrs_ports = 0x0001,
                .qam_mod_order = 6,
                .num_dmrs_cdm_grps_no_data = 2,
                .dl_dmrs_sym_pos = tc.dmrs_bitmap,
                .power_control_offset = 8,
                .power_control_offset_ss = 1});
        const auto *request =
                aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
        const EmptyUlDci empty_ul_dci{};

        aerial::oran::CPlaneSlotData slot_data;
        reserve_test_slot_data(slot_data);
        const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
        const auto config = make_dl_modcomp_config(TEST_NUM_ANTENNA_PORTS);

        const std::error_code ec = aerial::oran::convert_dl_tti_request_to_cplane(
                *request,
                body_len,
                *empty_ul_dci.request,
                empty_ul_dci.body_len,
                config,
                aerial::oran::SsbCase::CaseB,
                aerial::oran::SubcarrierSpacing::Scs30Khz,
                8,
                slot_data);

        ASSERT_FALSE(ec) << "Error: " << ec.message();

        expect_section_num_symbols_with_zero_sym_inc(slot_data, tc.expected_num_symbols);

        EXPECT_TRUE(any_section(slot_data, [](const auto &s) {
            return s.modcomp_scaling.has_value() &&
                   s.modcomp_scaling->qam_order == aerial::oran::QamOrder::Qpsk &&
                   s.modcomp_scaling->num_sections == 1 && s.modcomp_scaling->iq_width == 1;
        })) << "Missing PdschDmrs section (QPSK, iq_width=1)";

        EXPECT_TRUE(any_section(slot_data, [](const auto &s) {
            return s.modcomp_scaling.has_value() &&
                   s.modcomp_scaling->qam_order == aerial::oran::QamOrder::Qam64 &&
                   s.modcomp_scaling->num_sections == 1 && s.modcomp_scaling->iq_width == 3;
        })) << "Missing data section (64QAM, iq_width=3)";
    }
}

TEST(DlFapiToCPlane, ModcompNonMuxedDmrsSplitRejectsTooManySections) {
    constexpr std::size_t TOO_MANY_SECTION_PDUS = 128;
    constexpr std::uint16_t TWO_SECTION_ALLOCATION_PRBS = 270;
    constexpr std::uint16_t UNIQUE_BEAM_ID_BASE = 100;
    std::vector<PdschPduParams> pdsch_pdus;
    pdsch_pdus.reserve(TOO_MANY_SECTION_PDUS);
    for (std::uint16_t i = 0; i < TOO_MANY_SECTION_PDUS; ++i) {
        pdsch_pdus.push_back(PdschPduParams{
                .rb_start = 0,
                .rb_size = TWO_SECTION_ALLOCATION_PRBS,
                .start_sym_index = 0,
                .num_symbols = 14,
                .dmrs_ports = 0x0001,
                .dig_bf_interfaces = 1,
                .beam_ids = aerial::oran::test::make_sequential_beam_mapping(
                        static_cast<std::uint16_t>(UNIQUE_BEAM_ID_BASE + i)),
                .qam_mod_order = 6,
                .num_dmrs_cdm_grps_no_data = 2,
                .dl_dmrs_sym_pos = 0x0804,
                .power_control_offset = 8,
                .power_control_offset_ss = 1});
    }

    const auto buffer = aerial::oran::test::create_dl_tti_request_with_multiple_pdsch(pdsch_pdus);
    const auto *request = aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
    const EmptyUlDci empty_ul_dci{};

    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    auto config = make_dl_modcomp_config(TEST_NUM_ANTENNA_PORTS);
    config.port_mask_config.bf_enabled = true;

    const std::error_code ec = aerial::oran::convert_dl_tti_request_to_cplane(
            *request,
            body_len,
            *empty_ul_dci.request,
            empty_ul_dci.body_len,
            config,
            aerial::oran::SsbCase::CaseB,
            aerial::oran::SubcarrierSpacing::Scs30Khz,
            8,
            slot_data);

    EXPECT_EQ(ec, aerial::oran::OranErrc::TooManySectionsPerMessage);
}

TEST(DlFapiToCPlane, ModcompMuxedDmrsDualSection) {
    const auto buffer = create_dl_tti_request_with_pdsch(PdschPduParams{
            .rb_start = 0,
            .rb_size = 50,
            .start_sym_index = 2,
            .num_symbols = 12,
            .dmrs_ports = 0x0001,
            .qam_mod_order = 6,
            .num_dmrs_cdm_grps_no_data = 1,
            .dl_dmrs_sym_pos = 0x0004,
            .power_control_offset = 8,
            .power_control_offset_ss = 1});
    const auto *request = aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
    const EmptyUlDci empty_ul_dci{};

    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    const auto config = make_dl_modcomp_config(TEST_NUM_ANTENNA_PORTS);

    const std::error_code ec = aerial::oran::convert_dl_tti_request_to_cplane(
            *request,
            body_len,
            *empty_ul_dci.request,
            empty_ul_dci.body_len,
            config,
            aerial::oran::SsbCase::CaseB,
            aerial::oran::SubcarrierSpacing::Scs30Khz,
            8,
            slot_data);

    ASSERT_FALSE(ec) << "Error: " << ec.message();

    expect_section_num_symbols_with_zero_sym_inc(slot_data, {1, 11});

    EXPECT_TRUE(any_section(slot_data, [](const auto &s) {
        return s.modcomp_scaling.has_value() && s.modcomp_scaling->num_sections == 2 &&
               s.modcomp_scaling->scaling_value_0 > 0.0F &&
               s.modcomp_scaling->scaling_value_1.value_or(0.0F) > 0.0F;
    })) << "Missing dual-section ext5 for muxed DMRS symbol";

    EXPECT_TRUE(any_section(slot_data, [](const auto &s) {
        return s.modcomp_scaling.has_value() && s.modcomp_scaling->num_sections == 1;
    })) << "Missing single-section ext5 for data-only symbol";
}

TEST(DlFapiToCPlane, ModcompMultiPdschNoMerge) {
    struct TestCase final {
        std::string_view description;
        std::uint8_t second_qam_mod_order{};
        std::uint16_t second_dmrs_bitmap{};
        std::uint8_t second_power_control_offset{};
        std::size_t expected_modcomp_pdsch_msgs{};
        bool expect_qam256{};
    };

    const std::array cases = {
            TestCase{
                    .description = "different QAM can share collapsed message",
                    .second_qam_mod_order = 8,
                    .second_dmrs_bitmap = 0x0004,
                    .second_power_control_offset = 11,
                    .expected_modcomp_pdsch_msgs = 1,
                    .expect_qam256 = true},
            TestCase{
                    .description = "different DMRS bitmap stays separate",
                    .second_qam_mod_order = 6,
                    .second_dmrs_bitmap = 0x0008,
                    .second_power_control_offset = 8,
                    .expected_modcomp_pdsch_msgs = 3,
                    .expect_qam256 = false},
    };

    for (const auto &tc : cases) {
        SCOPED_TRACE(tc.description);

        const auto buffer = aerial::oran::test::create_dl_tti_request_with_multiple_pdsch({
                PdschPduParams{
                        .rb_start = 0,
                        .rb_size = 50,
                        .start_sym_index = 2,
                        .num_symbols = 12,
                        .dmrs_ports = 0x0001,
                        .qam_mod_order = 6,
                        .num_dmrs_cdm_grps_no_data = 2,
                        .dl_dmrs_sym_pos = 0x0004,
                        .power_control_offset = 8,
                        .power_control_offset_ss = 1},
                PdschPduParams{
                        .rb_start = 50,
                        .rb_size = 50,
                        .start_sym_index = 2,
                        .num_symbols = 12,
                        .dmrs_ports = 0x0001,
                        .qam_mod_order = tc.second_qam_mod_order,
                        .num_dmrs_cdm_grps_no_data = 2,
                        .dl_dmrs_sym_pos = tc.second_dmrs_bitmap,
                        .power_control_offset = tc.second_power_control_offset,
                        .power_control_offset_ss = 1},
        });
        const auto *request =
                aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
        const EmptyUlDci empty_ul_dci{};

        aerial::oran::CPlaneSlotData slot_data;
        reserve_test_slot_data(slot_data);
        const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
        const auto config = make_dl_modcomp_config(TEST_NUM_ANTENNA_PORTS);

        const std::error_code ec = aerial::oran::convert_dl_tti_request_to_cplane(
                *request,
                body_len,
                *empty_ul_dci.request,
                empty_ul_dci.body_len,
                config,
                aerial::oran::SsbCase::CaseB,
                aerial::oran::SubcarrierSpacing::Scs30Khz,
                8,
                slot_data);

        ASSERT_FALSE(ec) << "Error: " << ec.message();
        expect_messages_sorted_by_tx_window(slot_data);

        const auto modcomp_pdsch_msgs = collect_modcomp_pdsch_msgs(slot_data);
        EXPECT_EQ(modcomp_pdsch_msgs.size(), tc.expected_modcomp_pdsch_msgs);

        EXPECT_TRUE(any_section(slot_data, [](const auto &s) {
            return s.modcomp_scaling.has_value() &&
                   s.modcomp_scaling->qam_order == aerial::oran::QamOrder::Qam64;
        })) << "Missing 64QAM section from first PDSCH PDU";

        EXPECT_EQ(
                any_section(
                        slot_data,
                        [](const auto &s) {
                            return s.modcomp_scaling.has_value() &&
                                   s.modcomp_scaling->qam_order == aerial::oran::QamOrder::Qam256;
                        }),
                tc.expect_qam256)
                << "Unexpected 256QAM section presence";
    }
}

TEST(DlFapiToCPlane, ModcompPdschCsiRsOverlap) {
    struct TestCase final {
        std::string_view description;
        std::uint8_t csirs_sym_l0{};
        std::size_t expected_pdsch_dmrs_msgs{}; //!< PdschDmrs messages in output
    };

    static const std::array cases = {
            // dmrs_ports=0xF spans common (0x3) and non-common (0xC) DMRS groups,
            // which use complementary remasks and must be separate messages.
            TestCase{"CsiRsOnDataSymbol", 4, 2}, // 2 DMRS msgs: common + non-common groups
            TestCase{
                    "CsiRsOnDmrsSymbol",
                    2,
                    4}, // 4 DMRS msgs: those two groups × (non-overlap + mux-region)
    };

    constexpr std::uint16_t MODCOMP_NUM_AP = 4;

    for (const auto &tc : cases) {
        SCOPED_TRACE(tc.description);

        const auto buffer = create_dl_tti_request_multi_channel(MultiChannelDlRequest{
                .pdsch =
                        PdschPduParams{
                                .rb_start = 0,
                                .rb_size = 100,
                                .start_sym_index = 0,
                                .num_symbols = 14,
                                .dmrs_ports = 0x000F,
                                .dig_bf_interfaces = 4,
                                .qam_mod_order = 6,
                                .num_dmrs_cdm_grps_no_data = 2,
                                .dl_dmrs_sym_pos = 0x0004, // DMRS on symbol 2
                                .power_control_offset = 8,
                                .power_control_offset_ss = 1},
                .pdcch = std::nullopt,
                .ssb = std::nullopt,
                .csirs = CsiRsPduParams{
                        .row = 4,
                        .freq_domain = 0x0001,
                        .sym_l0 = tc.csirs_sym_l0,
                        .start_rb = 40,
                        .num_of_rbs = 20}});
        const auto *request =
                aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
        const EmptyUlDci empty_ul_dci{};

        aerial::oran::CPlaneSlotData slot_data;
        reserve_test_slot_data(slot_data);
        const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
        const auto config = make_dl_modcomp_config(MODCOMP_NUM_AP);

        const std::error_code ec = aerial::oran::convert_dl_tti_request_to_cplane(
                *request,
                body_len,
                *empty_ul_dci.request,
                empty_ul_dci.body_len,
                config,
                aerial::oran::SsbCase::CaseC,
                aerial::oran::SubcarrierSpacing::Scs30Khz,
                8,
                slot_data);

        ASSERT_FALSE(ec) << "Error: " << ec.message();
        expect_messages_sorted_by_tx_window(slot_data);

        // The muxed CSI-RS path keeps each wire SE5 single-group, but carries
        // the paired CSI-RS group in PDSCH GPU metadata for U-plane folding.
        EXPECT_TRUE(any_section(slot_data, [](const auto &s) {
            return s.modcomp_scaling.has_value() && !s.csirs_of_multiplex_pdsch_csirs;
        })) << "scenario must produce non-CSI-RS modcomp sections";
        EXPECT_TRUE(any_section(slot_data, [](const auto &s) {
            return s.modcomp_scaling.has_value() && s.modcomp_scaling->num_sections == 2 &&
                   s.modcomp_scaling->scaling_value_1.has_value() &&
                   !s.csirs_of_multiplex_pdsch_csirs;
        })) << "paired PDSCH GPU metadata must carry the CSI-RS scaling group";

        EXPECT_TRUE(any_section(slot_data, [](const auto &s) {
            return s.csirs_of_multiplex_pdsch_csirs &&
                   aerial::oran::has_ext(s.ext_mask, aerial::oran::SectionExtMask::Ext5) &&
                   s.modcomp_scaling.has_value() && s.modcomp_scaling->num_sections == 1;
        })) << "Muxed CSI-RS section must carry its own modcomp ext5";

        expect_muxed_pdsch_ext5_primary_re_masks_match_section_headers(slot_data);

        // Verify emit_overlap_symbol preserves PdschDmrs channel type on
        // non-overlap sub-chunks when CSI-RS overlaps a DMRS symbol.
        const auto dmrs_msg_count = static_cast<std::size_t>(
                std::ranges::count_if(slot_data.msg_infos, [](const auto &msg) {
                    return msg.channel_type == aerial::oran::ChannelType::PdschDmrs;
                }));
        EXPECT_EQ(dmrs_msg_count, tc.expected_pdsch_dmrs_msgs);
    }
}

TEST(DlFapiToCPlane, ModcompMixedDmrsPortsSplitByComplementaryReMask) {
    // Pattern 90190: one MU-MIMO PDU with dmrs_ports=0xF contains both common
    // (0x33) and non-common DMRS ports. Complementary remasks 0xAAA / 0x555
    // cannot share a single Ext5, so the PDU is split before section emit.
    const auto buffer = create_dl_tti_request_with_pdsch(PdschPduParams{
            .rb_start = 0,
            .rb_size = 50,
            .start_sym_index = 0,
            .num_symbols = 14,
            .dmrs_ports = 0x000F,
            .dig_bf_interfaces = 4,
            .qam_mod_order = 6,
            .num_dmrs_cdm_grps_no_data = 1,
            .dl_dmrs_sym_pos = 0x0004});
    const auto *request = aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
    const EmptyUlDci empty_ul_dci{};

    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    const auto config = make_dl_modcomp_config(TEST_NUM_ANTENNA_PORTS);

    const std::error_code ec = aerial::oran::convert_dl_tti_request_to_cplane(
            *request,
            body_len,
            *empty_ul_dci.request,
            empty_ul_dci.body_len,
            config,
            aerial::oran::SsbCase::CaseC,
            aerial::oran::SubcarrierSpacing::Scs30Khz,
            8,
            slot_data);
    ASSERT_FALSE(ec) << "Error: " << ec.message();

    std::uint64_t common_ports{};
    std::uint64_t non_common_ports{};
    for (const auto &msg : slot_data.msg_infos) {
        if (msg.channel_type != aerial::oran::ChannelType::Pdsch) {
            continue;
        }
        for (const auto &section : slot_data.get_sections(msg)) {
            const auto remask = section.sect_1.reMask.get();
            if (remask ==
                aerial::oran::get_dmrs_re_mask(aerial::oran::DmrsModcompConfig::MuxedCommon)) {
                common_ports |= msg.port_mask;
            }
            if (remask ==
                aerial::oran::get_dmrs_re_mask(aerial::oran::DmrsModcompConfig::MuxedNonCommon)) {
                non_common_ports |= msg.port_mask;
            }
        }
    }
    EXPECT_EQ(common_ports, 0x3ULL) << "DMRS common ports 0,1 must carry remask 0xAAA";
    EXPECT_EQ(non_common_ports, 0xCULL) << "DMRS non-common ports 2,3 must carry remask 0x555";
    EXPECT_EQ(common_ports & non_common_ports, 0ULL)
            << "Common and non-common DMRS remasks must not share a port";
}

TEST(DlFapiToCPlane, ModcompZpCsiRsDmrsSplitPreservesRateMatchMask) {
    constexpr std::uint16_t CSIRS_ROW4_RE_MASK = 0x0F00;
    constexpr auto PDSCH_COMPLEMENT_RE_MASK = static_cast<std::uint16_t>(
            static_cast<unsigned>(aerial::oran::RE_MASK_ALL_RES) &
            ~static_cast<unsigned>(CSIRS_ROW4_RE_MASK));
    constexpr auto EXPECTED_DMRS_RATE_MATCH_RE_MASK = static_cast<std::uint16_t>(
            static_cast<unsigned>(aerial::oran::get_dmrs_re_mask(
                    aerial::oran::DmrsModcompConfig::NonMuxedCommon)) &
            static_cast<unsigned>(PDSCH_COMPLEMENT_RE_MASK));

    const auto buffer = create_dl_tti_request_multi_channel(MultiChannelDlRequest{
            .pdsch =
                    PdschPduParams{
                            .rb_start = 0,
                            .rb_size = 100,
                            .start_sym_index = 0,
                            .num_symbols = 14,
                            .dmrs_ports = 0x000F,
                            .dig_bf_interfaces = 4,
                            .qam_mod_order = 6,
                            .num_dmrs_cdm_grps_no_data = 2,
                            .dl_dmrs_sym_pos = 0x0004,
                            .power_control_offset = 8,
                            .power_control_offset_ss = 1},
            .pdcch = std::nullopt,
            .ssb = std::nullopt,
            .csirs = CsiRsPduParams{
                    .row = 4,
                    .freq_domain = 0x0001,
                    .sym_l0 = 2,
                    .start_rb = 40,
                    .num_of_rbs = 20,
                    .csi_type = 2}});
    const auto *request = aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
    const EmptyUlDci empty_ul_dci{};

    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    const auto config = make_dl_modcomp_config(TEST_NUM_ANTENNA_PORTS);

    const std::error_code ec = aerial::oran::convert_dl_tti_request_to_cplane(
            *request,
            body_len,
            *empty_ul_dci.request,
            empty_ul_dci.body_len,
            config,
            aerial::oran::SsbCase::CaseC,
            aerial::oran::SubcarrierSpacing::Scs30Khz,
            8,
            slot_data);

    ASSERT_FALSE(ec) << "Error: " << ec.message();
    expect_messages_sorted_by_tx_window(slot_data);

    EXPECT_FALSE(any_section(slot_data, [](const auto &s) {
        return s.csirs_of_multiplex_pdsch_csirs;
    })) << "ZP CSI-RS should not emit CSI-RS signal sections";

    expect_modcomp_section_re_mask_on_symbol(slot_data, 2, EXPECTED_DMRS_RATE_MATCH_RE_MASK);
}

TEST(DlFapiToCPlane, ModcompSsbAndPdcchWithDci) {
    const auto buffer = create_dl_tti_request_multi_channel(MultiChannelDlRequest{
            .pdsch = std::nullopt,
            .pdcch =
                    PdcchPduParams{
                            .freq_domain_resource = {0xFF, 0, 0, 0, 0, 0},
                            .start_sym_index = 0,
                            .duration_sym = 2,
                            .power_control_offset_ss = 2,
                            .num_dl_dci = 1},
            .ssb = SsbPduParams{.ssb_block_index = 0, .beta_pss = 1},
            .csirs = std::nullopt});
    const auto *request = aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
    const EmptyUlDci empty_ul_dci{};

    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    const auto config = make_dl_modcomp_config(TEST_NUM_ANTENNA_PORTS);

    const std::error_code ec = aerial::oran::convert_dl_tti_request_to_cplane(
            *request,
            body_len,
            *empty_ul_dci.request,
            empty_ul_dci.body_len,
            config,
            aerial::oran::SsbCase::CaseB,
            aerial::oran::SubcarrierSpacing::Scs30Khz,
            8,
            slot_data);

    ASSERT_FALSE(ec) << "Error: " << ec.message();
    ASSERT_GE(slot_data.msg_infos.size(), 2U);

    bool found_ssb_bpsk = false;
    bool found_qpsk = false;
    for (const auto &msg : slot_data.msg_infos) {
        // Modcomp width is internal metadata; DL wire udCompHdr is 0.
        const auto iq_width = msg.modcomp_iq_width;
        EXPECT_EQ(msg.section_common_hdr.sect_1_common_hdr.udCompHdr, 0);
        EXPECT_TRUE(iq_width == 1 || iq_width == 2)
                << "SSB emits BPSK and QPSK regions; PDCCH is QPSK";
        EXPECT_TRUE(
                aerial::oran::has_ext(msg.section_ext_mask, aerial::oran::SectionExtMask::Ext5));

        for (const auto &s : slot_data.get_sections(msg)) {
            ASSERT_TRUE(s.modcomp_scaling.has_value());
            // NOLINTBEGIN(bugprone-unchecked-optional-access)
            if (msg.channel_type == aerial::oran::ChannelType::Ssb) {
                EXPECT_TRUE(
                        s.modcomp_scaling->qam_order == aerial::oran::QamOrder::Bpsk ||
                        s.modcomp_scaling->qam_order == aerial::oran::QamOrder::Qpsk);
                found_ssb_bpsk |= s.modcomp_scaling->qam_order == aerial::oran::QamOrder::Bpsk;
            } else {
                EXPECT_EQ(s.modcomp_scaling->qam_order, aerial::oran::QamOrder::Qpsk);
            }
            found_qpsk |= s.modcomp_scaling->qam_order == aerial::oran::QamOrder::Qpsk;
            // PDCCH splits CORESET into DMRS/data RE groups -> dual-section SE5;
            // SSB is single-section.
            EXPECT_EQ(
                    s.modcomp_scaling->num_sections,
                    msg.channel_type == aerial::oran::ChannelType::Pdcch ? 2 : 1);
            EXPECT_GT(s.modcomp_scaling->scaling_value_0, 0.0F);
            // NOLINTEND(bugprone-unchecked-optional-access)
        }
    }
    EXPECT_TRUE(found_ssb_bpsk);
    EXPECT_TRUE(found_qpsk);
}

TEST(DlFapiToCPlane, ModcompDisabledNoSideEffects) {
    const auto buffer = create_dl_tti_request_with_pdsch(PdschPduParams{
            .rb_start = 0,
            .rb_size = 50,
            .start_sym_index = 2,
            .num_symbols = 12,
            .dmrs_ports = 0x0001,
            .qam_mod_order = 6,
            .num_dmrs_cdm_grps_no_data = 2,
            .dl_dmrs_sym_pos = 0x0004,
            .power_control_offset = 8,
            .power_control_offset_ss = 1});
    const auto *request = aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
    const EmptyUlDci empty_ul_dci{};

    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    const auto config = aerial::oran::test::make_dl_test_config(TEST_NUM_ANTENNA_PORTS);

    const std::error_code ec = aerial::oran::convert_dl_tti_request_to_cplane(
            *request,
            body_len,
            *empty_ul_dci.request,
            empty_ul_dci.body_len,
            config,
            aerial::oran::SsbCase::CaseB,
            aerial::oran::SubcarrierSpacing::Scs30Khz,
            8,
            slot_data);

    ASSERT_FALSE(ec) << "Error: " << ec.message();
    ASSERT_GE(slot_data.msg_infos.size(), 1U);

    const auto &msg = slot_data.msg_infos.at(0);
    EXPECT_EQ(msg.section_common_hdr.sect_1_common_hdr.udCompHdr, 0);

    for (const auto &s : slot_data.get_sections(msg)) {
        EXPECT_FALSE(s.modcomp_scaling.has_value());
    }
}

TEST(DlFapiToCPlane, ModcompInvalidQamOrderReturnsError) {
    const auto buffer = create_dl_tti_request_with_pdsch(PdschPduParams{
            .rb_start = 0,
            .rb_size = 50,
            .start_sym_index = 2,
            .num_symbols = 12,
            .dmrs_ports = 0x0001,
            .qam_mod_order = 3,
            .num_dmrs_cdm_grps_no_data = 2,
            .dl_dmrs_sym_pos = 0x0004,
            .power_control_offset = 8,
            .power_control_offset_ss = 1});
    const auto *request = aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
    const EmptyUlDci empty_ul_dci{};

    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    const auto config = make_dl_modcomp_config(TEST_NUM_ANTENNA_PORTS);

    const std::error_code ec = aerial::oran::convert_dl_tti_request_to_cplane(
            *request,
            body_len,
            *empty_ul_dci.request,
            empty_ul_dci.body_len,
            config,
            aerial::oran::SsbCase::CaseB,
            aerial::oran::SubcarrierSpacing::Scs30Khz,
            8,
            slot_data);

    EXPECT_EQ(ec, aerial::oran::OranErrc::InvalidQamModOrder);
}

TEST(DlFapiToCPlane, MuMimoUnprecodedUeAbsorbedIntoPrecodedCoveringPorts) {
    // nrSim 3258: UE0 codebook-precoded onto 4 APs, UE1 unprecoded on DMRS port 2,
    // same 273 PRBs / symbols 2-13. C-plane must be one 4-port antenna-domain
    // allocation matching mixed X_tf, not a second overlapping section on AP2.
    aerial::oran::PmiConfig pmi;
    pmi.add_entry(8, 4);

    const auto buf_ue0 = create_dl_tti_request_with_pdsch(PdschPduParams{
            .rb_start = 0,
            .rb_size = 273,
            .start_sym_index = 2,
            .num_symbols = 12,
            .dmrs_ports = 0x0003,
            .num_layers = 2,
            .dig_bf_interfaces = 4,
            .pmi_idx = 8,
            .beam_ids = {1, 2, 3, 4}});
    const auto buf_ue1 = create_dl_tti_request_with_pdsch(PdschPduParams{
            .rb_start = 0,
            .rb_size = 273,
            .start_sym_index = 2,
            .num_symbols = 12,
            .dmrs_ports = 0x0004,
            .num_layers = 1,
            .dig_bf_interfaces = 1,
            .pmi_idx = 0,
            .beam_ids = {1}});

    constexpr std::size_t HEADER_SIZE = sizeof(scf_fapi_dl_tti_req_t);
    gsl_Expects(buf_ue0.size() >= HEADER_SIZE);
    gsl_Expects(buf_ue1.size() >= HEADER_SIZE);
    const std::size_t pdu0_size = buf_ue0.size() - HEADER_SIZE;
    const std::size_t pdu1_size = buf_ue1.size() - HEADER_SIZE;
    std::vector<std::uint8_t> combined(HEADER_SIZE + pdu0_size + pdu1_size, 0);

    auto *req = aerial::casts::assume_cast<scf_fapi_dl_tti_req_t>(combined.data());
    gsl_Expects(req != nullptr);
    req->sfn = 0;
    req->slot = 0;
    req->num_pdus = 2;
    req->ngroup = 0;
    const auto dest = std::span{combined}.subspan(HEADER_SIZE);
    std::copy_n(std::span{buf_ue0}.subspan(HEADER_SIZE).data(), pdu0_size, dest.data());
    std::copy_n(
            std::span{buf_ue1}.subspan(HEADER_SIZE).data(),
            pdu1_size,
            dest.subspan(pdu0_size).data());

    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const std::size_t body_len = combined.size() - sizeof(scf_fapi_body_header_t);
    const auto config = make_dl_precoding_config(TEST_NUM_ANTENNA_PORTS, &pmi);
    const EmptyUlDci empty_ul_dci{};

    const std::error_code ec = aerial::oran::convert_dl_tti_request_to_cplane(
            *req,
            body_len,
            *empty_ul_dci.request,
            empty_ul_dci.body_len,
            config,
            aerial::oran::SsbCase::CaseB,
            aerial::oran::SubcarrierSpacing::Scs30Khz,
            8,
            slot_data);
    ASSERT_FALSE(ec) << "Error: " << ec.message();
    ASSERT_FALSE(slot_data.msg_infos.empty());

    std::size_t covering_msgs{};
    std::size_t subset_msgs{};
    for (const auto &msg : slot_data.msg_infos) {
        EXPECT_EQ(msg.channel_type, aerial::oran::ChannelType::Pdsch);
        if (msg.port_mask == 0x0FU) {
            ++covering_msgs;
        }
        if (msg.port_mask == 0x04U) {
            ++subset_msgs;
        }
    }
    EXPECT_GE(covering_msgs, 1U);
    EXPECT_EQ(subset_msgs, 0U) << "unprecoded AP2 section must be absorbed into the 4-port PDSCH";
}

// NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers,cppcoreguidelines-pro-type-union-access)

} // namespace

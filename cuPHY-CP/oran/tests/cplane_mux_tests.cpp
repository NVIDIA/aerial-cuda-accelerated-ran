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
#include <optional>
#include <span>
#include <string_view>
#include <system_error>
#include <vector>

#include <aerial-fh-driver/oran.hpp>
#include <scf_5g_fapi.h>

#include <gsl-lite/gsl-lite.hpp>
#include <gtest/gtest.h>

#include "aerial/casts/casts.hpp"
#include "fapi_test_helpers.hpp"
#include "oran/bfw_store.hpp"
#include "oran/bfw_utils.hpp"
#include "oran/cplane_types.hpp"
#include "oran/csi_rs_utils.hpp"
#include "oran/fapi_to_cplane.hpp"
#include "oran/modcomp_utils.hpp"
#include "oran/numerology.hpp"
#include "oran/prach_utils.hpp"
#include "oran/ssb_utils.hpp"

namespace {

// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers,cppcoreguidelines-pro-type-union-access)

using aerial::oran::test::create_30khz_numerology;
using aerial::oran::test::create_basic_csirs_pdu;
using aerial::oran::test::create_basic_pdsch_pdu;
using aerial::oran::test::create_dl_tti_request_with_csirs;
using aerial::oran::test::CsiRsPduParams;
using aerial::oran::test::EmptyUlDci;
using aerial::oran::test::get_pdsch_pdu_total_size;
using aerial::oran::test::make_dl_bf_config;
using aerial::oran::test::make_dl_modcomp_config;
using aerial::oran::test::make_dl_test_config;
using aerial::oran::test::make_test_dbt_config;
using aerial::oran::test::PdschPduParams;
using aerial::oran::test::reserve_test_chunks;
using aerial::oran::test::reserve_test_slot_data;

/// Default antenna port count used for mux tests
constexpr std::uint16_t TEST_NUM_ANTENNA_PORTS = 4;

constexpr std::size_t DL_TTI_PDU_HEADER_SIZE = 2 * sizeof(std::uint16_t);
constexpr std::size_t CSIRS_STRUCT_SIZE = sizeof(scf_fapi_csi_rsi_pdu_t);

[[nodiscard]] std::size_t get_csirs_bf_extra_size(const std::uint8_t dig_bf_interfaces) noexcept {
    if (dig_bf_interfaces == 0) {
        return 0;
    }
    return static_cast<std::size_t>(1 + dig_bf_interfaces) * sizeof(std::uint16_t);
}

[[nodiscard]] std::size_t get_csirs_pdu_total_size(const CsiRsPduParams &params) noexcept {
    return DL_TTI_PDU_HEADER_SIZE + CSIRS_STRUCT_SIZE +
           get_csirs_bf_extra_size(params.dig_bf_interfaces);
}

void write_csirs_bf_extra(
        std::span<std::uint8_t> buffer,
        const std::size_t fixed_pdu_offset,
        const CsiRsPduParams &params) {
    if (params.dig_bf_interfaces == 0) {
        return;
    }

    const std::size_t bf_data_offset = fixed_pdu_offset + CSIRS_STRUCT_SIZE;
    std::memcpy(buffer.subspan(bf_data_offset).data(), &params.pmi_idx, sizeof(std::uint16_t));

    const auto beam_span = std::span<const std::uint16_t>{params.beam_ids};
    for (std::uint8_t i = 0; i < params.dig_bf_interfaces && i < beam_span.size(); ++i) {
        const auto beam = beam_span[i];
        std::memcpy(
                buffer.subspan(
                              bf_data_offset + sizeof(std::uint16_t) +
                              static_cast<std::size_t>(i) * sizeof(std::uint16_t))
                        .data(),
                &beam,
                sizeof(std::uint16_t));
    }
}

/// Run full DL pipeline (chunk extraction + section generation + post-pass).
aerial::oran::CPlaneSlotData run_cplane_pipeline(
        const std::vector<std::uint8_t> &buffer, aerial::oran::OranCPlaneConfig &config) {
    const auto *request = aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
    const EmptyUlDci empty_ul_dci{};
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
    EXPECT_FALSE(ec) << "Pipeline error: " << ec.message();
    return slot_data;
}

// ============================================================================
// PDSCH/CSI-RS Multiplexing Test Data Structures
// ============================================================================

/// Expected chunk for PDSCH/CSI-RS multiplexing tests
struct ExpectedMuxChunk final {
    aerial::oran::ChannelType channel_type{};
    std::uint16_t rb_start{};
    std::uint16_t rb_size{};
    std::uint8_t start_symbol_index{};
    std::uint8_t num_of_symbols{};
    std::uint16_t re_mask{aerial::oran::RE_MASK_ALL_RES};
    bool is_mux{}; //!< true if pdsch_csi_mux_id should be non-zero
};

/// PDSCH/CSI-RS overlap test case
struct PdschCsirsMuxTestCase final {
    std::string_view description;

    // PDSCH allocation
    std::uint16_t pdsch_rb_start{};
    std::uint16_t pdsch_rb_size{};
    std::uint8_t pdsch_sym_start{};
    std::uint8_t pdsch_num_sym{};
    std::uint16_t pdsch_dmrs_ports{0x0001};

    // CSI-RS allocation
    std::uint16_t csirs_rb_start{};
    std::uint16_t csirs_rb_size{};
    std::uint8_t csirs_row{};
    std::uint16_t csirs_freq_domain{};
    std::uint8_t csirs_sym_l0{};
    std::uint8_t csirs_sym_l1{};
    aerial::oran::CsiRsFreqDensity csirs_density{aerial::oran::CsiRsFreqDensity::One};

    // BF / modcomp
    std::uint8_t pdsch_dig_bf_interfaces{};
    std::uint8_t csirs_dig_bf_interfaces{};
    std::uint8_t csirs_power_control_offset_ss{1}; //!< 1 = 0dB (beta=1.0)
    bool modcomp_enabled{};
    aerial::oran::BeamMapping pdsch_beam_ids{};
    aerial::oran::BeamMapping csirs_beam_ids{};

    // Expected output chunk count (for validation - not full chunk details)
    std::size_t min_expected_chunks{};
    bool has_overlap{};
};

// ============================================================================
// PDSCH/CSI-RS Multiplexing Test Helpers
// ============================================================================

/// Create DL_TTI request with PDSCH and CSI-RS PDUs for multiplexing tests
std::vector<std::uint8_t>
create_dl_tti_request_with_pdsch_and_csirs_mux(const PdschCsirsMuxTestCase &tc) {
    constexpr std::size_t HEADER_SIZE = sizeof(scf_fapi_dl_tti_req_t);
    const std::size_t pdsch_config_size =
            get_pdsch_pdu_total_size(1, tc.pdsch_dig_bf_interfaces, 0, 1);
    const std::size_t pdsch_total_size = DL_TTI_PDU_HEADER_SIZE + pdsch_config_size;
    const CsiRsPduParams csirs_params{
            .row = tc.csirs_row,
            .freq_domain = tc.csirs_freq_domain,
            .sym_l0 = tc.csirs_sym_l0,
            .sym_l1 = tc.csirs_sym_l1,
            .start_rb = tc.csirs_rb_start,
            .num_of_rbs = tc.csirs_rb_size,
            .csi_rs_density = tc.csirs_density,
            .dig_bf_interfaces = tc.csirs_dig_bf_interfaces,
            .beam_ids = tc.csirs_beam_ids,
            .power_control_offset_ss = tc.csirs_power_control_offset_ss};
    const std::size_t csirs_total_size = get_csirs_pdu_total_size(csirs_params);
    const std::size_t total_size = HEADER_SIZE + pdsch_total_size + csirs_total_size;

    std::vector<std::uint8_t> buffer(total_size, 0);

    const gsl_lite::not_null<scf_fapi_dl_tti_req_t *> request{
            aerial::casts::assume_cast<scf_fapi_dl_tti_req_t>(buffer.data())};
    request->sfn = 100;
    request->slot = 5;
    request->num_pdus = 2;
    request->ngroup = 0;

    std::size_t offset = HEADER_SIZE;

    // Add PDSCH PDU
    auto pdu_span = std::span{buffer}.subspan(offset);
    auto pdu_type = static_cast<std::uint16_t>(DL_TTI_PDU_TYPE_PDSCH);
    std::memcpy(pdu_span.data(), &pdu_type, sizeof(std::uint16_t));
    auto pdu_size_field = static_cast<std::uint16_t>(pdsch_total_size);
    std::memcpy(
            pdu_span.subspan(sizeof(std::uint16_t)).data(), &pdu_size_field, sizeof(std::uint16_t));
    offset += DL_TTI_PDU_HEADER_SIZE;
    create_basic_pdsch_pdu(
            std::span{buffer}.subspan(offset),
            PdschPduParams{
                    .rb_start = tc.pdsch_rb_start,
                    .rb_size = tc.pdsch_rb_size,
                    .start_sym_index = tc.pdsch_sym_start,
                    .num_symbols = tc.pdsch_num_sym,
                    .dmrs_ports = tc.pdsch_dmrs_ports,
                    .dig_bf_interfaces = tc.pdsch_dig_bf_interfaces,
                    .beam_ids = tc.pdsch_beam_ids});
    offset += pdsch_config_size;

    // Add CSI-RS PDU
    pdu_span = std::span{buffer}.subspan(offset);
    pdu_type = static_cast<std::uint16_t>(DL_TTI_PDU_TYPE_CSI_RS);
    std::memcpy(pdu_span.data(), &pdu_type, sizeof(std::uint16_t));
    pdu_size_field = static_cast<std::uint16_t>(csirs_total_size);
    std::memcpy(
            pdu_span.subspan(sizeof(std::uint16_t)).data(), &pdu_size_field, sizeof(std::uint16_t));
    offset += DL_TTI_PDU_HEADER_SIZE;
    const auto csirs_pdu = create_basic_csirs_pdu(csirs_params);
    std::memcpy(std::span{buffer}.subspan(offset).data(), &csirs_pdu, CSIRS_STRUCT_SIZE);
    write_csirs_bf_extra(buffer, offset, csirs_params);

    return buffer;
}

/// Create DL_TTI request with PDSCH and multiple CSI-RS PDUs (for TRS tests)
std::vector<std::uint8_t> create_dl_tti_request_with_pdsch_and_multiple_csirs(
        const PdschPduParams &pdsch_params, const std::vector<CsiRsPduParams> &csirs_params) {
    constexpr std::size_t HEADER_SIZE = sizeof(scf_fapi_dl_tti_req_t);
    const std::size_t pdsch_config_size = get_pdsch_pdu_total_size();
    const std::size_t pdsch_total_size = DL_TTI_PDU_HEADER_SIZE + pdsch_config_size;

    std::size_t total_csirs_size = 0;
    for (const auto &csirs_param : csirs_params) {
        total_csirs_size += get_csirs_pdu_total_size(csirs_param);
    }
    const std::size_t total_size = HEADER_SIZE + pdsch_total_size + total_csirs_size;

    std::vector<std::uint8_t> buffer(total_size, 0);

    const gsl_lite::not_null<scf_fapi_dl_tti_req_t *> request{
            aerial::casts::assume_cast<scf_fapi_dl_tti_req_t>(buffer.data())};
    request->sfn = 100;
    request->slot = 5;
    request->num_pdus = static_cast<std::uint8_t>(1 + csirs_params.size());
    request->ngroup = 0;

    std::size_t offset = HEADER_SIZE;

    // Add PDSCH PDU
    auto pdu_span = std::span{buffer}.subspan(offset);
    auto pdu_type = static_cast<std::uint16_t>(DL_TTI_PDU_TYPE_PDSCH);
    std::memcpy(pdu_span.data(), &pdu_type, sizeof(std::uint16_t));
    auto pdu_size_field = static_cast<std::uint16_t>(pdsch_total_size);
    std::memcpy(
            pdu_span.subspan(sizeof(std::uint16_t)).data(), &pdu_size_field, sizeof(std::uint16_t));
    offset += DL_TTI_PDU_HEADER_SIZE;
    create_basic_pdsch_pdu(std::span{buffer}.subspan(offset), pdsch_params);
    offset += pdsch_config_size;

    // Add CSI-RS PDUs
    for (const auto &csirs_param : csirs_params) {
        pdu_span = std::span{buffer}.subspan(offset);
        pdu_type = static_cast<std::uint16_t>(DL_TTI_PDU_TYPE_CSI_RS);
        std::memcpy(pdu_span.data(), &pdu_type, sizeof(std::uint16_t));
        pdu_size_field = static_cast<std::uint16_t>(get_csirs_pdu_total_size(csirs_param));
        std::memcpy(
                pdu_span.subspan(sizeof(std::uint16_t)).data(),
                &pdu_size_field,
                sizeof(std::uint16_t));
        offset += DL_TTI_PDU_HEADER_SIZE;
        const auto csirs_pdu = create_basic_csirs_pdu(csirs_param);
        std::memcpy(std::span{buffer}.subspan(offset).data(), &csirs_pdu, CSIRS_STRUCT_SIZE);
        write_csirs_bf_extra(buffer, offset, csirs_param);
        offset += static_cast<std::size_t>(pdu_size_field) - DL_TTI_PDU_HEADER_SIZE;
    }

    return buffer;
}

std::vector<std::uint8_t> create_dl_tti_request_with_multiple_pdsch_and_csirs(
        const std::vector<PdschPduParams> &pdsch_params, const CsiRsPduParams &csirs_params) {
    constexpr std::size_t HEADER_SIZE = sizeof(scf_fapi_dl_tti_req_t);
    const std::size_t csirs_total_size = get_csirs_pdu_total_size(csirs_params);

    std::vector<std::size_t> pdsch_config_sizes;
    pdsch_config_sizes.reserve(pdsch_params.size());
    std::size_t total_pdsch_size = 0;
    for (const auto &pdsch : pdsch_params) {
        const auto config_size = get_pdsch_pdu_total_size(
                pdsch.num_codewords, pdsch.dig_bf_interfaces, pdsch.pdu_bitmap, pdsch.num_prgs);
        pdsch_config_sizes.push_back(config_size);
        total_pdsch_size += DL_TTI_PDU_HEADER_SIZE + config_size;
    }

    std::vector<std::uint8_t> buffer(HEADER_SIZE + total_pdsch_size + csirs_total_size, 0);

    auto *request = aerial::casts::assume_cast<scf_fapi_dl_tti_req_t>(buffer.data());
    gsl_Expects(request != nullptr);
    request->sfn = 100;
    request->slot = 5;
    request->num_pdus = static_cast<std::uint8_t>(pdsch_params.size() + 1U);
    request->ngroup = 0;

    std::size_t offset = HEADER_SIZE;
    for (std::size_t i = 0; i < pdsch_params.size(); ++i) {
        auto pdu_span = std::span{buffer}.subspan(offset);
        auto pdu_type = static_cast<std::uint16_t>(DL_TTI_PDU_TYPE_PDSCH);
        std::memcpy(pdu_span.data(), &pdu_type, sizeof(std::uint16_t));
        auto pdu_size =
                static_cast<std::uint16_t>(DL_TTI_PDU_HEADER_SIZE + pdsch_config_sizes.at(i));
        std::memcpy(
                pdu_span.subspan(sizeof(std::uint16_t)).data(), &pdu_size, sizeof(std::uint16_t));
        offset += DL_TTI_PDU_HEADER_SIZE;
        create_basic_pdsch_pdu(std::span{buffer}.subspan(offset), pdsch_params.at(i));
        offset += pdsch_config_sizes.at(i);
    }

    auto pdu_span = std::span{buffer}.subspan(offset);
    auto pdu_type = static_cast<std::uint16_t>(DL_TTI_PDU_TYPE_CSI_RS);
    std::memcpy(pdu_span.data(), &pdu_type, sizeof(std::uint16_t));
    auto pdu_size = static_cast<std::uint16_t>(csirs_total_size);
    std::memcpy(pdu_span.subspan(sizeof(std::uint16_t)).data(), &pdu_size, sizeof(std::uint16_t));
    offset += DL_TTI_PDU_HEADER_SIZE;
    const auto csirs_pdu = create_basic_csirs_pdu(csirs_params);
    std::memcpy(std::span{buffer}.subspan(offset).data(), &csirs_pdu, CSIRS_STRUCT_SIZE);
    write_csirs_bf_extra(buffer, offset, csirs_params);

    return buffer;
}

// ============================================================================
// Mux Pipeline Test Helpers
// ============================================================================

/// Run full C-plane conversion pipeline. Returns slot_data; asserts no error.
aerial::oran::CPlaneSlotData run_cplane_pipeline(const std::vector<std::uint8_t> &buffer) {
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

    EXPECT_FALSE(ec) << "Pipeline error: " << ec.message();
    return slot_data;
}

/// Run chunk-level pipeline. Returns PRB chunks; asserts no error.
std::vector<aerial::oran::PrbChunk> run_chunk_pipeline(
        const std::vector<std::uint8_t> &buffer, const aerial::oran::OranCPlaneConfig &config) {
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

    EXPECT_FALSE(ec) << "Chunk pipeline error: " << ec.message();
    return chunks;
}

std::vector<aerial::oran::PrbChunk> run_chunk_pipeline(const std::vector<std::uint8_t> &buffer) {
    return run_chunk_pipeline(buffer, make_dl_test_config(TEST_NUM_ANTENNA_PORTS));
}

/// Check if a message contains at least one mux CSI-RS section
bool is_mux_message(
        const aerial::oran::CPlaneSlotData &slot_data,
        const aerial::oran::OranCPlaneMsgInfo &msg_info) {
    const auto sections = slot_data.get_sections(msg_info);
    return std::any_of(sections.begin(), sections.end(), [](const auto &s) {
        return s.csirs_of_multiplex_pdsch_csirs;
    });
}

/// Count messages containing at least one mux CSI-RS section
std::size_t count_mux_messages(const aerial::oran::CPlaneSlotData &slot_data) {
    return static_cast<std::size_t>(std::count_if(
            slot_data.msg_infos.begin(), slot_data.msg_infos.end(), [&slot_data](const auto &msg) {
                return is_mux_message(slot_data, msg);
            }));
}

std::uint8_t get_message_start_symbol(const aerial::oran::OranCPlaneMsgInfo &msg_info) {
    // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
    const auto sym = static_cast<std::uint8_t>(
            msg_info.section_common_hdr.sect_1_common_hdr.radioAppHdr.startSymbolId.get());
    // NOLINTEND(cppcoreguidelines-pro-type-union-access)
    return sym;
}

/// Verify mux message structure: min 2 sections, valid lookback, shared sectionIds.
/// Skips non-mux messages.
void verify_mux_message_structure(
        const aerial::oran::CPlaneSlotData &slot_data,
        const aerial::oran::OranCPlaneMsgInfo &msg_info) {
    if (!is_mux_message(slot_data, msg_info)) {
        return;
    }
    auto sections = slot_data.get_sections(msg_info);
    ASSERT_GE(sections.size(), 2U) << "Mux message needs at least PDSCH + CSI-RS";

    for (std::size_t i = 0; i < sections.size(); ++i) {
        if (!sections[i].csirs_of_multiplex_pdsch_csirs) {
            continue;
        }
        const auto lookback = sections[i].section_id_lookback_index;
        EXPECT_GT(lookback, 0U) << "Mux CSI-RS lookback should be non-zero";
        ASSERT_LE(lookback, i) << "Lookback must resolve within this message's sections";

        const auto ref_idx = i - lookback;
        EXPECT_EQ(sections[i].sect_1.sectionId.get(), sections[ref_idx].sect_1.sectionId.get())
                << "Muxed CSI-RS should share section ID with referenced PDSCH";
    }
}

void verify_mux_message_structures(
        const aerial::oran::CPlaneSlotData &slot_data, const bool expect_multiple_mux_messages) {
    for (const auto &msg : slot_data.msg_infos) {
        verify_mux_message_structure(slot_data, msg);
    }
    if (expect_multiple_mux_messages) {
        EXPECT_GT(count_mux_messages(slot_data), 1U)
                << "Mux case should exercise per-message mux registry reset";
    }
}

/**
 * Expect each eAxC to carry at most one CSI-RS mux section per symbol and PRB.
 *
 * @param[in] chunks PRB chunks of one slot, as produced by the DL C-plane path.
 */
void expect_one_mux_csirs_section_per_flow(std::span<const aerial::oran::PrbChunk> chunks) {
    const auto is_mux_csirs = [](const aerial::oran::PrbChunk &chunk) {
        return chunk.channel_type == aerial::oran::ChannelType::CsiRs &&
               chunk.pdsch_csi_mux_id != 0;
    };
    for (std::size_t i = 0; i < chunks.size(); ++i) {
        const auto &lhs = chunks[i];
        if (!is_mux_csirs(lhs)) {
            continue;
        }
        for (const auto &rhs : chunks.subspan(i + 1)) {
            if (!is_mux_csirs(rhs) || rhs.start_symbol_index != lhs.start_symbol_index) {
                continue;
            }
            const bool prbs_overlap = rhs.rb_start < lhs.rb_start + lhs.rb_size &&
                                      lhs.rb_start < rhs.rb_start + rhs.rb_size;
            EXPECT_FALSE(prbs_overlap && (lhs.port_mask & rhs.port_mask) != 0)
                    << "Symbol " << static_cast<int>(lhs.start_symbol_index) << " flows 0x"
                    << std::hex << (lhs.port_mask & rhs.port_mask)
                    << " carry two CSI-RS mux sections (re_mask 0x" << lhs.re_mask << " and 0x"
                    << rhs.re_mask << ")";
        }
    }
}

// ============================================================================
// PDSCH/CSI-RS Multiplexing Tests - Overlap Detection
// ============================================================================

TEST(PdschCsirsMux, NoOverlap_DifferentPrbs) {
    const auto buffer = create_dl_tti_request_with_pdsch_and_csirs_mux(PdschCsirsMuxTestCase{
            .description = "NoOverlap_DifferentPRBs",
            .pdsch_rb_start = 0,
            .pdsch_rb_size = 50,
            .pdsch_sym_start = 0,
            .pdsch_num_sym = 14,
            .csirs_rb_start = 100,
            .csirs_rb_size = 25,
            .csirs_row = 4,
            .csirs_freq_domain = 0x0001,
            .csirs_sym_l0 = 4,
            .csirs_sym_l1 = 0,
            .min_expected_chunks = 2,
            .has_overlap = false});

    const auto chunks = run_chunk_pipeline(buffer);
    EXPECT_GE(chunks.size(), 2U);
    for (const auto &chunk : chunks) {
        EXPECT_EQ(chunk.pdsch_csi_mux_id, 0) << "No mux ID expected when no overlap";
    }
}

TEST(PdschCsirsMux, NoOverlap_DifferentSymbols) {
    const auto buffer = create_dl_tti_request_with_pdsch_and_csirs_mux(PdschCsirsMuxTestCase{
            .description = "NoOverlap_DifferentSymbols",
            .pdsch_rb_start = 0,
            .pdsch_rb_size = 100,
            .pdsch_sym_start = 0,
            .pdsch_num_sym = 4, // Symbols 0-3
            .csirs_rb_start = 50,
            .csirs_rb_size = 25,
            .csirs_row = 4,
            .csirs_freq_domain = 0x0001,
            .csirs_sym_l0 = 8, // Symbol 8 - no overlap
            .csirs_sym_l1 = 0,
            .min_expected_chunks = 2,
            .has_overlap = false});

    const auto chunks = run_chunk_pipeline(buffer);
    EXPECT_GE(chunks.size(), 2U);
    for (const auto &chunk : chunks) {
        EXPECT_EQ(chunk.pdsch_csi_mux_id, 0) << "No mux ID expected when no symbol overlap";
    }
}

TEST(PdschCsirsMux, FullOverlap_SingleSymbol) {
    const auto buffer = create_dl_tti_request_with_pdsch_and_csirs_mux(PdschCsirsMuxTestCase{
            .description = "FullOverlap_SingleSymbol",
            .pdsch_rb_start = 0,
            .pdsch_rb_size = 100,
            .pdsch_sym_start = 0,
            .pdsch_num_sym = 14,
            .csirs_rb_start = 50,
            .csirs_rb_size = 25,
            .csirs_row = 4,
            .csirs_freq_domain = 0x0001,
            .csirs_sym_l0 = 4,
            .csirs_sym_l1 = 0,
            .min_expected_chunks = 3,
            .has_overlap = true});

    const auto chunks = run_chunk_pipeline(buffer);
    EXPECT_GE(chunks.size(), 3U);

    bool found_mux_pdsch = false;
    bool found_mux_csirs = false;
    std::uint16_t mux_id = 0;

    for (const auto &chunk : chunks) {
        if (chunk.pdsch_csi_mux_id != 0) {
            if (chunk.channel_type == aerial::oran::ChannelType::Pdsch) {
                found_mux_pdsch = true;
                mux_id = chunk.pdsch_csi_mux_id;
            } else if (chunk.channel_type == aerial::oran::ChannelType::CsiRs) {
                found_mux_csirs = true;
                EXPECT_EQ(chunk.pdsch_csi_mux_id, mux_id)
                        << "CSI-RS should share mux_id with PDSCH";
            }
        }
    }

    EXPECT_TRUE(found_mux_pdsch) << "Expected muxed PDSCH chunk";
    EXPECT_TRUE(found_mux_csirs) << "Expected muxed CSI-RS chunk";

    // CSI-RS fully within PDSCH — no standalone head or tail outside overlap
    for (const auto &chunk : chunks) {
        if (chunk.channel_type == aerial::oran::ChannelType::CsiRs && chunk.pdsch_csi_mux_id == 0) {
            // Standalone CSI-RS should not exist outside the overlap region.
            // CSI-RS-only-port chunks within the overlap region are expected.
            EXPECT_GE(chunk.rb_start, 50U)
                    << "No standalone CSI-RS head expected (fully within PDSCH)";
            EXPECT_LE(static_cast<std::uint16_t>(chunk.rb_start + chunk.rb_size), 75U)
                    << "No standalone CSI-RS tail expected (fully within PDSCH)";
        }
    }
}

TEST(PdschCsirsMux, PartialPrbOverlap) {
    const auto buffer = create_dl_tti_request_with_pdsch_and_csirs_mux(PdschCsirsMuxTestCase{
            .description = "PartialPrbOverlap",
            .pdsch_rb_start = 40,
            .pdsch_rb_size = 30, // PRBs 40-69
            .pdsch_sym_start = 0,
            .pdsch_num_sym = 14,
            .csirs_rb_start = 50,
            .csirs_rb_size = 50, // PRBs 50-99, overlap is 50-69
            .csirs_row = 4,
            .csirs_freq_domain = 0x0001,
            .csirs_sym_l0 = 4,
            .csirs_sym_l1 = 0,
            .min_expected_chunks = 2,
            .has_overlap = true});

    const auto chunks = run_chunk_pipeline(buffer);
    EXPECT_GE(chunks.size(), 2U);

    std::uint16_t mux_count = 0;
    for (const auto &chunk : chunks) {
        if (chunk.pdsch_csi_mux_id != 0) {
            ++mux_count;
        }
    }
    EXPECT_GE(mux_count, 2U) << "Expected at least one mux pair (PDSCH + CSI-RS)";

    // CSI-RS extends beyond PDSCH (PRBs 70-99) — tail should be standalone
    bool found_tail = false;
    for (const auto &chunk : chunks) {
        if (chunk.pdsch_csi_mux_id == 0 && chunk.channel_type == aerial::oran::ChannelType::CsiRs &&
            chunk.rb_start >= 70) {
            found_tail = true;
            EXPECT_LE(chunk.rb_start + chunk.rb_size, 100U)
                    << "Tail CSI-RS should not exceed CSI-RS allocation end";
        }
    }
    EXPECT_TRUE(found_tail) << "Expected standalone CSI-RS tail for PRBs beyond PDSCH coverage";
}

TEST(PdschCsirsMux, CsiRsHeadBeforePdsch) {
    const auto buffer = create_dl_tti_request_with_pdsch_and_csirs_mux(PdschCsirsMuxTestCase{
            .description = "CsiRsHeadBeforePdsch",
            .pdsch_rb_start = 50,
            .pdsch_rb_size = 50,
            .pdsch_sym_start = 0,
            .pdsch_num_sym = 14,
            .csirs_rb_start = 30,
            .csirs_rb_size = 50,
            .csirs_row = 2,
            .csirs_freq_domain = 0x0001,
            .csirs_sym_l0 = 4,
            .csirs_sym_l1 = 0,
            .min_expected_chunks = 3,
            .has_overlap = true});

    const auto chunks = run_chunk_pipeline(buffer);

    bool found_head = false;
    bool found_mux = false;
    for (const auto &chunk : chunks) {
        if (chunk.pdsch_csi_mux_id != 0 && chunk.channel_type == aerial::oran::ChannelType::CsiRs) {
            found_mux = true;
        }
        if (chunk.pdsch_csi_mux_id == 0 && chunk.channel_type == aerial::oran::ChannelType::CsiRs &&
            chunk.rb_start < 50) {
            found_head = true;
            EXPECT_GE(chunk.rb_start, 30U);
            EXPECT_LE(chunk.rb_start + chunk.rb_size, 50U)
                    << "Head CSI-RS should end at PDSCH start";
        }
    }
    EXPECT_TRUE(found_mux) << "Expected mux CSI-RS in overlap region";
    EXPECT_TRUE(found_head) << "Expected standalone CSI-RS head for PRBs before PDSCH";
}

// ============================================================================
// PDSCH/CSI-RS Multiplexing Tests - RE Mask
// ============================================================================

TEST(PdschCsirsMux, ReMask_ComplementaryMasks) {
    const auto buffer = create_dl_tti_request_with_pdsch_and_csirs_mux(PdschCsirsMuxTestCase{
            .description = "ReMask_Complementary",
            .pdsch_rb_start = 0,
            .pdsch_rb_size = 100,
            .pdsch_sym_start = 0,
            .pdsch_num_sym = 14,
            .csirs_rb_start = 50,
            .csirs_rb_size = 25,
            .csirs_row = 4,
            .csirs_freq_domain = 0x0001,
            .csirs_sym_l0 = 4,
            .csirs_sym_l1 = 0,
            .min_expected_chunks = 3,
            .has_overlap = true});

    const auto chunks = run_chunk_pipeline(buffer);

    // Collect RE masks from all overlap-region chunks.
    // With per-CDM splitting, the PDSCH complement covers ~(combined CSI-RS mask),
    // while each CSI-RS chunk (mux or standalone) carries one CDM group's REs.
    std::uint16_t pdsch_mux_re_mask = 0;
    std::uint16_t all_csirs_re_mask = 0;

    for (const auto &chunk : chunks) {
        if (chunk.pdsch_csi_mux_id != 0 && chunk.channel_type == aerial::oran::ChannelType::Pdsch) {
            pdsch_mux_re_mask |= chunk.re_mask;
        }
        if (chunk.channel_type == aerial::oran::ChannelType::CsiRs) {
            all_csirs_re_mask |= chunk.re_mask;
        }
    }

    // Verify: PDSCH complement + all CSI-RS (mux + standalone) covers all REs
    ASSERT_NE(pdsch_mux_re_mask, 0) << "Expected at least one mux PDSCH chunk";
    ASSERT_NE(all_csirs_re_mask, 0) << "Expected at least one CSI-RS chunk";
    const auto combined = static_cast<std::uint16_t>(
            static_cast<unsigned>(pdsch_mux_re_mask) | static_cast<unsigned>(all_csirs_re_mask));
    EXPECT_EQ(combined, aerial::oran::RE_MASK_ALL_RES)
            << "PDSCH complement + all CSI-RS RE masks should cover all REs";
    // PDSCH complement and CSI-RS masks should not overlap
    const auto overlap = static_cast<std::uint16_t>(
            static_cast<unsigned>(pdsch_mux_re_mask) & static_cast<unsigned>(all_csirs_re_mask));
    EXPECT_EQ(overlap, 0) << "PDSCH and CSI-RS RE masks should not overlap";
}

// ============================================================================
// PDSCH/CSI-RS Multiplexing Tests - TRS (Multiple CSI-RS)
// ============================================================================

TEST(PdschCsirsMux, TRS_TwoSymbols) {
    // TRS: two CSI-RS on different symbols (4 and 8)
    const auto buffer = create_dl_tti_request_with_pdsch_and_multiple_csirs(
            PdschPduParams{.rb_start = 0, .rb_size = 100, .start_sym_index = 2, .num_symbols = 12},
            {CsiRsPduParams{
                     .row = 4,
                     .freq_domain = 0x0001,
                     .sym_l0 = 4,
                     .start_rb = 50,
                     .num_of_rbs = 25},
             CsiRsPduParams{
                     .row = 4,
                     .freq_domain = 0x0001,
                     .sym_l0 = 8,
                     .start_rb = 50,
                     .num_of_rbs = 25}});

    const auto chunks = run_chunk_pipeline(buffer);

    std::size_t mux_pdsch_count = 0;
    std::size_t mux_csirs_count = 0;
    for (const auto &chunk : chunks) {
        if (chunk.pdsch_csi_mux_id != 0) {
            if (chunk.channel_type == aerial::oran::ChannelType::Pdsch) {
                ++mux_pdsch_count;
            } else if (chunk.channel_type == aerial::oran::ChannelType::CsiRs) {
                ++mux_csirs_count;
            }
        }
    }

    EXPECT_GE(mux_pdsch_count, 2U) << "Expected mux PDSCH chunks for both TRS symbols";
    EXPECT_GE(mux_csirs_count, 2U) << "Expected mux CSI-RS chunks for both TRS symbols";

    // Verify ALL messages appear in non-decreasing symbol order.
    // Without fix: mux messages for sym 4/8 sort after non-mux sym 13 → fails.
    const auto slot_data = run_cplane_pipeline(buffer);
    ASSERT_FALSE(slot_data.msg_infos.empty());

    std::uint8_t prev_sym = 0;
    for (const auto &msg_info : slot_data.msg_infos) {
        // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
        const auto sym = static_cast<std::uint8_t>(
                msg_info.section_common_hdr.sect_1_common_hdr.radioAppHdr.startSymbolId.get());
        // NOLINTEND(cppcoreguidelines-pro-type-union-access)
        EXPECT_GE(sym, prev_sym) << "All messages should appear in non-decreasing symbol order";
        prev_sym = sym;
    }
}

TEST(PdschCsirsMux, TRS_SameSymbolDifferentREs) {
    // Two CSI-RS on same symbol, different RE positions - RE masks should merge.
    // Row 4 freq_domain=0x0001 -> 0x0F00, freq_domain=0x0002 -> 0x00F0, combined: 0x0FF0
    const auto buffer = create_dl_tti_request_with_pdsch_and_multiple_csirs(
            PdschPduParams{.rb_start = 0, .rb_size = 100, .start_sym_index = 2, .num_symbols = 12},
            {CsiRsPduParams{
                     .row = 4,
                     .freq_domain = 0x0001,
                     .sym_l0 = 4,
                     .start_rb = 50,
                     .num_of_rbs = 25},
             CsiRsPduParams{
                     .row = 4,
                     .freq_domain = 0x0002,
                     .sym_l0 = 4,
                     .start_rb = 50,
                     .num_of_rbs = 25}});

    const auto chunks = run_chunk_pipeline(buffer);

    std::uint16_t combined_csirs_mask = 0;
    std::size_t csirs_chunks = 0;
    for (const auto &chunk : chunks) {
        if (chunk.channel_type == aerial::oran::ChannelType::CsiRs &&
            chunk.start_symbol_index == 4) {
            combined_csirs_mask |= chunk.re_mask;
            ++csirs_chunks;
        }
    }

    ASSERT_NE(combined_csirs_mask, 0U) << "Expected CSI-RS chunks on symbol 4";
    EXPECT_EQ(combined_csirs_mask, 0x0FF0U) << "Combined CSI-RS RE mask should cover both configs";
    EXPECT_EQ(combined_csirs_mask & 0x0F00U, 0x0F00U);
    EXPECT_EQ(combined_csirs_mask & 0x00F0U, 0x00F0U);
    EXPECT_GE(csirs_chunks, 2U) << "Each overlapping CSI-RS identity should emit its own REs";
}

TEST(PdschCsirsMux, SameSymbolAdjacentCsirsDifferentBetaDoesNotMerge) {
    // Adjacent CSI-RS overlaps with different beta must not be represented by
    // one CSI-RS identity; otherwise the second region inherits the first
    // region's modcomp scaling.
    const auto buffer = create_dl_tti_request_with_pdsch_and_multiple_csirs(
            PdschPduParams{.rb_start = 0, .rb_size = 100, .start_sym_index = 2, .num_symbols = 12},
            {CsiRsPduParams{
                     .row = 4,
                     .freq_domain = 0x0001,
                     .sym_l0 = 4,
                     .start_rb = 50,
                     .num_of_rbs = 10,
                     .power_control_offset_ss = 1},
             CsiRsPduParams{
                     .row = 4,
                     .freq_domain = 0x0002,
                     .sym_l0 = 4,
                     .start_rb = 60,
                     .num_of_rbs = 10,
                     .power_control_offset_ss = 2}});

    auto config = make_dl_test_config(TEST_NUM_ANTENNA_PORTS);
    config.ru_config.dl_compression_method = aerial::oran::CompressionMethod::ModulationCompression;

    const auto chunks = run_chunk_pipeline(buffer, config);
    const auto beta_0db = aerial::oran::compute_csirs_beta(1);
    const auto beta_3db = aerial::oran::compute_csirs_beta(2);

    bool found_first = false;
    bool found_second = false;
    std::size_t mux_csirs_count = 0;

    for (const auto &chunk : chunks) {
        if (chunk.channel_type != aerial::oran::ChannelType::CsiRs || chunk.pdsch_csi_mux_id == 0 ||
            chunk.start_symbol_index != 4) {
            continue;
        }

        ++mux_csirs_count;
        if (chunk.rb_start == 50 && chunk.rb_size == 10) {
            found_first = true;
            EXPECT_FLOAT_EQ(chunk.beta, beta_0db);
        } else if (chunk.rb_start == 60 && chunk.rb_size == 10) {
            found_second = true;
            EXPECT_FLOAT_EQ(chunk.beta, beta_3db);
        }
    }

    EXPECT_EQ(mux_csirs_count, 2U);
    EXPECT_TRUE(found_first);
    EXPECT_TRUE(found_second);
}

// ============================================================================
// PDSCH/CSI-RS Multiplexing Tests - Section Generation
// ============================================================================

TEST(PdschCsirsMux, SectionGeneration_LookbackIndex) {
    const auto buffer = create_dl_tti_request_with_pdsch_and_csirs_mux(PdschCsirsMuxTestCase{
            .description = "SectionGeneration_LookbackIndex",
            .pdsch_rb_start = 0,
            .pdsch_rb_size = 100,
            .pdsch_sym_start = 0,
            .pdsch_num_sym = 14,
            .csirs_rb_start = 50,
            .csirs_rb_size = 25,
            .csirs_row = 4,
            .csirs_freq_domain = 0x0001,
            .csirs_sym_l0 = 4,
            .csirs_sym_l1 = 0,
            .min_expected_chunks = 3,
            .has_overlap = true});

    const auto slot_data = run_cplane_pipeline(buffer);
    ASSERT_FALSE(slot_data.msg_infos.empty());

    EXPECT_GE(count_mux_messages(slot_data), 1U) << "Expected at least one mux message";
    for (const auto &msg_info : slot_data.msg_infos) {
        verify_mux_message_structure(slot_data, msg_info);
    }
}

TEST(PdschCsirsMux, SectionGeneration_SharedSectionId) {
    const auto buffer = create_dl_tti_request_with_pdsch_and_csirs_mux(PdschCsirsMuxTestCase{
            .description = "SectionGeneration_SharedSectionId",
            .pdsch_rb_start = 0,
            .pdsch_rb_size = 100,
            .pdsch_sym_start = 0,
            .pdsch_num_sym = 14,
            .csirs_rb_start = 50,
            .csirs_rb_size = 25,
            .csirs_row = 4,
            .csirs_freq_domain = 0x0001,
            .csirs_sym_l0 = 4,
            .csirs_sym_l1 = 0,
            .min_expected_chunks = 3,
            .has_overlap = true});

    const auto slot_data = run_cplane_pipeline(buffer);
    ASSERT_FALSE(slot_data.msg_infos.empty());

    EXPECT_GE(count_mux_messages(slot_data), 1U) << "Expected at least one mux message";
    for (const auto &msg_info : slot_data.msg_infos) {
        verify_mux_message_structure(slot_data, msg_info);
    }
}

// ============================================================================
// PDSCH/CSI-RS Multiplexing Tests - Standalone CSI-RS (No Overlap)
// ============================================================================

TEST(PdschCsirsMux, StandaloneCsiRs_NoPdsch) {
    // CSI-RS without any PDSCH - should not have mux flag
    const auto buffer = create_dl_tti_request_with_csirs(CsiRsPduParams{
            .row = 4,
            .freq_domain = 0x0001,
            .sym_l0 = 4,
            .sym_l1 = 0,
            .start_rb = 50,
            .num_of_rbs = 25});

    const auto slot_data = run_cplane_pipeline(buffer);
    ASSERT_FALSE(slot_data.msg_infos.empty());

    EXPECT_EQ(count_mux_messages(slot_data), 0U) << "Standalone CSI-RS should have no mux messages";
    for (const auto &msg_info : slot_data.msg_infos) {
        for (const auto &section : slot_data.get_sections(msg_info)) {
            EXPECT_FALSE(section.csirs_of_multiplex_pdsch_csirs)
                    << "Standalone CSI-RS should not have mux flag";
            EXPECT_EQ(section.section_id_lookback_index, 0)
                    << "Standalone CSI-RS should have zero lookback";
        }
    }
}

// ZP CSI-RS transmits no signal, so no standalone CSI-RS chunk is emitted —
// but its RE positions must still rate-match PDSCH. The pipeline splits a
// single CSI-RS PDU across CDM groups, so each chunk carries a subset of the
// row's full RE mask; we assert the OR-union matches the expected full mask.
TEST(PdschCsirsMux, ZpCsiRsRateMatchesPdsch) {
    // Row 4 RE masks: freq_domain=0x0001 → 0x0F00, 0x0002 → 0x00F0
    // (see TRS_SameSymbolDifferentREs in this file). PDSCH carves exactly
    // those bits out of ALL_RES (0x0FFF).
    static constexpr std::uint16_t CSIRS_RE_MASK_FD1 = 0x0F00U;
    static constexpr std::uint16_t CARVED_UNION_FD1 = 0x0F00U;
    static constexpr std::uint16_t CARVED_UNION_FD1_FD2 = 0x0FF0U;

    struct Case final {
        std::string_view description;
        std::vector<CsiRsPduParams> csirs_params;
        bool expect_standalone_csirs{};            //!< TRS/NZP: true; ZP: false
        std::uint16_t expected_csirs_mask_union{}; //!< OR of all CSI-RS chunk re_masks (0 when no
                                                   //!< standalone)
        std::uint16_t
                expected_pdsch_carved_union{}; //!< OR of (ALL_RES & ~pdsch.re_mask) across PDSCH
        std::size_t expected_csirs_chunks{};
        std::size_t expected_punctured_pdsch_chunks{};
    };

    // NOLINTBEGIN(cert-err58-cpp)
    const std::vector<Case> test_cases = {
            {"TRS (csi_type=0) — standalone + PDSCH puncturing",
             {CsiRsPduParams{
                     .row = 4,
                     .freq_domain = 0x0001,
                     .sym_l0 = 4,
                     .start_rb = 50,
                     .num_of_rbs = 25,
                     .csi_type = 0}},
             true,
             CSIRS_RE_MASK_FD1,
             CARVED_UNION_FD1,
             3,
             1},
            {"NZP (csi_type=1) — standalone + PDSCH puncturing",
             {CsiRsPduParams{
                     .row = 4,
                     .freq_domain = 0x0001,
                     .sym_l0 = 4,
                     .start_rb = 50,
                     .num_of_rbs = 25,
                     .csi_type = 1}},
             true,
             CSIRS_RE_MASK_FD1,
             CARVED_UNION_FD1,
             3,
             1},
            {"ZP (csi_type=2) — no standalone, still punctures PDSCH",
             {CsiRsPduParams{
                     .row = 4,
                     .freq_domain = 0x0001,
                     .sym_l0 = 4,
                     .start_rb = 50,
                     .num_of_rbs = 25,
                     .csi_type = 2}},
             false,
             0U,
             CARVED_UNION_FD1,
             0,
             1},
            {"ZP + NZP on different symbols — NZP emits standalone; PDSCH carves both",
             {CsiRsPduParams{
                      .row = 4,
                      .freq_domain = 0x0001,
                      .sym_l0 = 4,
                      .start_rb = 50,
                      .num_of_rbs = 25,
                      .csi_type = 1},
              CsiRsPduParams{
                      .row = 4,
                      .freq_domain = 0x0002,
                      .sym_l0 = 10,
                      .start_rb = 50,
                      .num_of_rbs = 25,
                      .csi_type = 2}},
             true,
             CSIRS_RE_MASK_FD1,
             CARVED_UNION_FD1_FD2,
             3,
             2},
    };
    // NOLINTEND(cert-err58-cpp)

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.description);

        const auto buffer = create_dl_tti_request_with_pdsch_and_multiple_csirs(
                PdschPduParams{
                        .rb_start = 0, .rb_size = 100, .start_sym_index = 0, .num_symbols = 14},
                tc.csirs_params);

        const auto chunks = run_chunk_pipeline(buffer);
        ASSERT_GE(chunks.size(), 1U);

        std::size_t csirs_count = 0;
        std::size_t punctured_pdsch_count = 0;
        std::uint16_t csirs_mask_union = 0;
        std::uint16_t pdsch_carved_union = 0;
        for (const auto &chunk : chunks) {
            if (chunk.channel_type == aerial::oran::ChannelType::CsiRs) {
                ++csirs_count;
                csirs_mask_union = static_cast<std::uint16_t>(csirs_mask_union | chunk.re_mask);
            } else if (
                    chunk.channel_type == aerial::oran::ChannelType::Pdsch &&
                    chunk.re_mask != aerial::oran::RE_MASK_ALL_RES) {
                ++punctured_pdsch_count;
                const std::uint16_t carved =
                        aerial::oran::RE_MASK_ALL_RES & static_cast<std::uint16_t>(~chunk.re_mask);
                pdsch_carved_union = static_cast<std::uint16_t>(pdsch_carved_union | carved);
            }
        }

        if (tc.expect_standalone_csirs) {
            EXPECT_GE(csirs_count, 1U) << "Expected at least one standalone CSI-RS chunk";
        } else {
            EXPECT_EQ(csirs_count, 0U) << "ZP must not emit any standalone CSI-RS chunk";
        }
        EXPECT_EQ(csirs_count, tc.expected_csirs_chunks) << "Unexpected number of CSI-RS chunks";
        EXPECT_EQ(csirs_mask_union, tc.expected_csirs_mask_union)
                << "OR-union of CSI-RS chunk re_masks mismatch";
        EXPECT_EQ(punctured_pdsch_count, tc.expected_punctured_pdsch_chunks)
                << "Unexpected number of rate-matched PDSCH chunks";
        EXPECT_EQ(pdsch_carved_union, tc.expected_pdsch_carved_union)
                << "OR-union of PDSCH carved bits mismatch";
    }
}

// 90601/90603: TRS row 1 on symbol 10 (0x222) plus ZP row 5 starting at
// symbol 9 (occupies 9 and 10, 0xC00). TV occupancy Xtf_remap is 0xE22.
// PDSCH remask is the complement (rate-match). CSI-RS section remask is
// TRS-only: ZP has no U-plane IQ, so those bits must not be claimed there.
TEST(PdschCsirsMux, SameSymbolZpAndTrsUnionsPdschPuncture) {
    static constexpr std::uint16_t TRS_RE_MASK = 0x0222U;
    static constexpr std::uint16_t ZP_RE_MASK = 0x0C00U;
    static constexpr auto UNION_RE_MASK = static_cast<std::uint16_t>(TRS_RE_MASK | ZP_RE_MASK);
    // RE masks are bit patterns; the complement intentionally operates on the
    // (signed, after promotion) RE_MASK constant before narrowing back to u16.
    static constexpr auto PDSCH_SYM10_RE_MASK =
            // NOLINTNEXTLINE(hicpp-signed-bitwise)
            static_cast<std::uint16_t>(aerial::oran::RE_MASK_ALL_RES & ~UNION_RE_MASK);
    static constexpr auto PDSCH_SYM9_RE_MASK =
            // NOLINTNEXTLINE(hicpp-signed-bitwise)
            static_cast<std::uint16_t>(aerial::oran::RE_MASK_ALL_RES & ~ZP_RE_MASK);

    const auto buffer = create_dl_tti_request_with_pdsch_and_multiple_csirs(
            PdschPduParams{.rb_start = 0, .rb_size = 100, .start_sym_index = 0, .num_symbols = 14},
            {CsiRsPduParams{
                     .row = 1,
                     .freq_domain = 4,
                     .sym_l0 = 10,
                     .start_rb = 0,
                     .num_of_rbs = 100,
                     .csi_rs_density = aerial::oran::CsiRsFreqDensity::Three,
                     .csi_type = 0},
             CsiRsPduParams{
                     .row = 5,
                     .freq_domain = 4095,
                     .sym_l0 = 9,
                     .start_rb = 0,
                     .num_of_rbs = 100,
                     .csi_rs_density = aerial::oran::CsiRsFreqDensity::One,
                     .csi_type = 2}});

    const auto chunks = run_chunk_pipeline(buffer);

    bool found_sym10_pdsch = false;
    bool found_sym10_csirs = false;
    bool found_sym9_pdsch = false;
    for (const auto &chunk : chunks) {
        if (chunk.start_symbol_index == 10 &&
            chunk.channel_type == aerial::oran::ChannelType::Pdsch) {
            EXPECT_EQ(chunk.re_mask, PDSCH_SYM10_RE_MASK) << "symbol 10 PDSCH remask";
            found_sym10_pdsch = true;
        }
        if (chunk.start_symbol_index == 10 &&
            chunk.channel_type == aerial::oran::ChannelType::CsiRs) {
            EXPECT_EQ(chunk.re_mask, TRS_RE_MASK) << "symbol 10 CSI-RS remask";
            found_sym10_csirs = true;
        }
        if (chunk.start_symbol_index == 9 &&
            chunk.channel_type == aerial::oran::ChannelType::CsiRs) {
            ADD_FAILURE() << "ZP must not emit a CSI-RS section on symbol 9";
        }
        if (chunk.start_symbol_index == 9 &&
            chunk.channel_type == aerial::oran::ChannelType::Pdsch &&
            chunk.re_mask != aerial::oran::RE_MASK_ALL_RES) {
            EXPECT_EQ(chunk.re_mask, PDSCH_SYM9_RE_MASK) << "symbol 9 ZP-only PDSCH remask";
            found_sym9_pdsch = true;
        }
    }
    EXPECT_TRUE(found_sym10_pdsch);
    EXPECT_TRUE(found_sym10_csirs);
    EXPECT_TRUE(found_sym9_pdsch);
}

// 90612: mMIMO TRS row 1 on one CSI-RS flow, 4-layer PDSCH. Extra PDSCH eAxCs
// are pdsch_section_only in legacy fh.cpp (remask 0xFFF). Muxed flow 0 still
// takes the TRS complement.
TEST(PdschCsirsMux, MassiveMimoPdschOnlyPortsKeepFullRemask) {
    const auto buffer = create_dl_tti_request_with_multiple_pdsch_and_csirs(
            {PdschPduParams{
                    .rb_start = 20,
                    .rb_size = 100,
                    .start_sym_index = 0,
                    .num_symbols = 14,
                    .dmrs_ports = 0x000F,
                    .num_layers = 4,
                    .dig_bf_interfaces = 4,
                    .beam_ids = {10, 11, 12, 13}}},
            CsiRsPduParams{
                    .row = 1,
                    .freq_domain = 1,
                    .sym_l0 = 6,
                    .start_rb = 0,
                    .num_of_rbs = 273,
                    .csi_rs_density = aerial::oran::CsiRsFreqDensity::Three,
                    .dig_bf_interfaces = 1,
                    .beam_ids = {60},
                    .csi_type = 0});

    auto config = make_dl_bf_config(TEST_NUM_ANTENNA_PORTS);
    config.port_mask_config.mimo_mode = aerial::oran::MimoMode::MassiveMimo;
    const auto chunks = run_chunk_pipeline(buffer, config);

    bool found_mux_pdsch = false;
    bool found_pdsch_only = false;
    bool found_mux_csirs = false;
    for (const auto &chunk : chunks) {
        if (chunk.start_symbol_index != 6) {
            continue;
        }
        const auto rb_end = static_cast<std::uint16_t>(chunk.rb_start + chunk.rb_size);
        if (rb_end <= 20 || chunk.rb_start >= 120) {
            continue;
        }
        if (chunk.channel_type == aerial::oran::ChannelType::Pdsch && chunk.pdsch_csi_mux_id != 0) {
            EXPECT_EQ(chunk.port_mask, std::uint64_t{0x1}) << "mux PDSCH should pair with TRS flow";
            EXPECT_NE(chunk.re_mask, aerial::oran::RE_MASK_ALL_RES) << "mux PDSCH remask";
            found_mux_pdsch = true;
        }
        if (chunk.channel_type == aerial::oran::ChannelType::Pdsch && chunk.pdsch_csi_mux_id == 0) {
            EXPECT_EQ(chunk.port_mask, std::uint64_t{0xE}) << "PDSCH-only extra eAxCs";
            EXPECT_EQ(chunk.re_mask, aerial::oran::RE_MASK_ALL_RES)
                    << "mMIMO extra PDSCH ports must keep a full remask";
            found_pdsch_only = true;
        }
        if (chunk.channel_type == aerial::oran::ChannelType::CsiRs && chunk.pdsch_csi_mux_id != 0) {
            found_mux_csirs = true;
        }
    }
    EXPECT_TRUE(found_mux_pdsch);
    EXPECT_TRUE(found_pdsch_only);
    EXPECT_TRUE(found_mux_csirs);
}

// mMIMO MODCOMP mux case: only chunks on the CSI-RS symbol that overlap the
// PDSCH RB window [20, 120) are relevant to the expectations below.
constexpr std::uint16_t MMIMO_MUX_SYMBOL = 6;
constexpr std::uint16_t MMIMO_PDSCH_RB_BEGIN = 20;
constexpr std::uint16_t MMIMO_PDSCH_RB_END = 120;

struct MmimoModcompMuxSummary final {
    std::uint16_t trs_re_mask{};
    std::uint64_t extra_port_union{};
    bool found_mux_pdsch{};
    bool found_mux_csirs{};
};

[[nodiscard]] bool is_mmimo_mux_window_chunk(const aerial::oran::PrbChunk &chunk) {
    if (chunk.start_symbol_index != MMIMO_MUX_SYMBOL) {
        return false;
    }
    const auto rb_end = static_cast<std::uint16_t>(chunk.rb_start + chunk.rb_size);
    return rb_end > MMIMO_PDSCH_RB_BEGIN && chunk.rb_start < MMIMO_PDSCH_RB_END;
}

// Checks per-chunk expectations for muxed and PDSCH-only flows and records
// what was seen so the caller can assert on the aggregate.
[[nodiscard]] MmimoModcompMuxSummary
check_mmimo_modcomp_window_chunks(const std::vector<aerial::oran::PrbChunk> &chunks) {
    SCOPED_TRACE("MODCOMP mMIMO symbol 6 mux/PDSCH-only chunk tally");
    MmimoModcompMuxSummary summary{};
    for (const auto &chunk : chunks) {
        if (!is_mmimo_mux_window_chunk(chunk)) {
            continue;
        }
        const bool is_mux = chunk.pdsch_csi_mux_id != 0;
        if (chunk.channel_type == aerial::oran::ChannelType::CsiRs && is_mux) {
            summary.trs_re_mask = chunk.re_mask;
            summary.found_mux_csirs = true;
        }
        if (chunk.channel_type != aerial::oran::ChannelType::Pdsch) {
            continue;
        }
        if (is_mux) {
            EXPECT_EQ(chunk.port_mask, std::uint64_t{0x1}) << "mux PDSCH should pair with TRS flow";
            EXPECT_NE(chunk.re_mask, aerial::oran::RE_MASK_ALL_RES) << "mux PDSCH remask";
            summary.found_mux_pdsch = true;
        } else {
            summary.extra_port_union |= chunk.port_mask;
            EXPECT_NE(chunk.re_mask, aerial::oran::RE_MASK_ALL_RES)
                    << "MODCOMP extra PDSCH ports must stay punctured";
        }
    }
    return summary;
}

// Extra (PDSCH-only) ports must carry the complement of the TRS remask.
void expect_mmimo_extra_ports_punctured_by_trs(
        const std::vector<aerial::oran::PrbChunk> &chunks, const std::uint16_t trs_re_mask) {
    SCOPED_TRACE("MODCOMP extra-port remask equals TRS complement");
    const auto expected_punctured = static_cast<std::uint16_t>(
            (~static_cast<unsigned>(trs_re_mask)) & aerial::oran::RE_MASK_ALL_RES);
    for (const auto &chunk : chunks) {
        if (!is_mmimo_mux_window_chunk(chunk) ||
            chunk.channel_type != aerial::oran::ChannelType::Pdsch || chunk.pdsch_csi_mux_id != 0) {
            continue;
        }
        EXPECT_EQ(chunk.re_mask, expected_punctured) << "MODCOMP extra-port remask";
    }
}

// Same extra-eAxC layout as 90612, but MODCOMP. Extra ports keep the TRS
// complement so the RU can look up a TV MSG by remask (legacy Ext4 nSections=1
// still uses punctured PDSCH scale; the C-plane TB keys on section remask).
TEST(PdschCsirsMux, MassiveMimoModcompPdschOnlyPortsStayPunctured) {
    const auto buffer = create_dl_tti_request_with_multiple_pdsch_and_csirs(
            {PdschPduParams{
                    .rb_start = 20,
                    .rb_size = 100,
                    .start_sym_index = 0,
                    .num_symbols = 14,
                    .dmrs_ports = 0x000F,
                    .num_layers = 4,
                    .dig_bf_interfaces = 4,
                    .beam_ids = {10, 11, 12, 13},
                    .qam_mod_order = 6}},
            CsiRsPduParams{
                    .row = 1,
                    .freq_domain = 1,
                    .sym_l0 = 6,
                    .start_rb = 0,
                    .num_of_rbs = 273,
                    .csi_rs_density = aerial::oran::CsiRsFreqDensity::Three,
                    .dig_bf_interfaces = 1,
                    .beam_ids = {60},
                    .csi_type = 0});

    auto config = make_dl_modcomp_config(TEST_NUM_ANTENNA_PORTS);
    config.port_mask_config.bf_enabled = true;
    const auto chunks = run_chunk_pipeline(buffer, config);

    const auto summary = check_mmimo_modcomp_window_chunks(chunks);
    EXPECT_TRUE(summary.found_mux_pdsch);
    EXPECT_TRUE(summary.found_mux_csirs);
    EXPECT_EQ(summary.extra_port_union, std::uint64_t{0xE}) << "PDSCH-only extra eAxCs";
    if (summary.trs_re_mask != 0) {
        expect_mmimo_extra_ports_punctured_by_trs(chunks, summary.trs_re_mask);
    }
}

// ============================================================================
// PDSCH/CSI-RS Multiplexing Tests - Alternate PRB (Dot5)
// ============================================================================

TEST(PdschCsirsMux, AlternatePrb_Dot5Even) {
    const auto buffer = create_dl_tti_request_with_pdsch_and_csirs_mux(PdschCsirsMuxTestCase{
            .description = "AlternatePrb_Dot5Even",
            .pdsch_rb_start = 0,
            .pdsch_rb_size = 100,
            .pdsch_sym_start = 0,
            .pdsch_num_sym = 14,
            .csirs_rb_start = 50,
            .csirs_rb_size = 25,
            .csirs_row = 4,
            .csirs_freq_domain = 0x0001,
            .csirs_sym_l0 = 4,
            .csirs_sym_l1 = 0,
            .csirs_density = aerial::oran::CsiRsFreqDensity::Dot5Even,
            .min_expected_chunks = 3,
            .has_overlap = true});

    const auto chunks = run_chunk_pipeline(buffer);
    std::size_t csirs_chunks{};
    for (const auto &chunk : chunks) {
        if (chunk.channel_type == aerial::oran::ChannelType::CsiRs) {
            ++csirs_chunks;
            EXPECT_EQ(chunk.freq_density, aerial::oran::CsiRsFreqDensity::Dot5Even)
                    << "CSI-RS should preserve Dot5Even density";
            EXPECT_EQ(chunk.rb_start, 50U);
            EXPECT_EQ(chunk.rb_size, 25U) << "Density 0.5 must collapse to one alternate-PRB span";
        }
    }
    EXPECT_GE(csirs_chunks, 1U);
    EXPECT_LT(csirs_chunks, 10U) << "Must not emit one CSI-RS chunk per occupied PRB";
}

TEST(PdschCsirsMux, AlternatePrb_Dot5Odd) {
    const auto buffer = create_dl_tti_request_with_pdsch_and_csirs_mux(PdschCsirsMuxTestCase{
            .description = "AlternatePrb_Dot5Odd",
            .pdsch_rb_start = 0,
            .pdsch_rb_size = 100,
            .pdsch_sym_start = 0,
            .pdsch_num_sym = 14,
            .csirs_rb_start = 50,
            .csirs_rb_size = 25,
            .csirs_row = 4,
            .csirs_freq_domain = 0x0001,
            .csirs_sym_l0 = 4,
            .csirs_sym_l1 = 0,
            .csirs_density = aerial::oran::CsiRsFreqDensity::Dot5Odd,
            .min_expected_chunks = 3,
            .has_overlap = true});

    const auto chunks = run_chunk_pipeline(buffer);
    std::size_t csirs_chunks{};
    for (const auto &chunk : chunks) {
        if (chunk.channel_type == aerial::oran::ChannelType::CsiRs) {
            ++csirs_chunks;
            EXPECT_EQ(chunk.freq_density, aerial::oran::CsiRsFreqDensity::Dot5Odd)
                    << "CSI-RS should preserve Dot5Odd density";
            EXPECT_EQ(chunk.rb_start, 50U);
            EXPECT_EQ(chunk.rb_size, 25U) << "Density 0.5 must collapse to one alternate-PRB span";
        }
    }
    EXPECT_GE(csirs_chunks, 1U);
    EXPECT_LT(csirs_chunks, 10U) << "Must not emit one CSI-RS chunk per occupied PRB";
}

// ============================================================================
// PDSCH/CSI-RS Multiplexing Tests - Per-CDM-Group Messages
// ============================================================================

TEST(PdschCsirsMux, PerCdmGroupMessages) {
    // Full pipeline: verify each CDM group produces its own mux message with correct
    // lookback, shared sectionId, and CDM-group-specific port/RE masks.
    struct ExpectedMuxPair final {
        std::uint8_t symbol{};
        std::uint64_t port_mask{};
        std::uint16_t csirs_re_mask{};
        std::uint16_t pdsch_re_mask{};
    };

    struct Case {
        std::string_view description;
        std::uint8_t csirs_row{};
        std::uint16_t csirs_freq_domain{};
        std::uint8_t csirs_sym_l0{4};
        std::uint8_t csirs_sym_l1{};
        std::uint16_t pdsch_dmrs_ports{0x0001};
        std::uint8_t expected_mux_messages{}; // one per symbol-local CDM group overlapping PDSCH
        std::vector<std::uint8_t> expected_mux_symbols;
        std::vector<ExpectedMuxPair> expected_mux_pairs;
    };

    // CSI-RS ports fold into TEST_NUM_ANTENNA_PORTS eAxC flows. Only symbol-local
    // groups whose folded ports overlap the PDSCH port mask produce mux pairs.
    const std::vector<Case> test_cases = {
            {"RowTwoOnePortOneGroup", 2, 0x0001, 4, 0, 0x0001, 1, {4}, {}},
            {"RowFourFourPortTwoGroupsCdmZeroOnly",
             4,
             0x0001,
             4,
             0,
             0x0001,
             1,
             {4},
             {{.symbol = 4, .port_mask = 0x1, .csirs_re_mask = 0x0C00, .pdsch_re_mask = 0x00FF}}},
            {"RowFourFourPortTwoGroupsAllPorts",
             4,
             0x0001,
             4,
             0,
             0x000F,
             2,
             {4},
             {{.symbol = 4, .port_mask = 0x3, .csirs_re_mask = 0x0C00, .pdsch_re_mask = 0x00FF},
              {.symbol = 4, .port_mask = 0xC, .csirs_re_mask = 0x0300, .pdsch_re_mask = 0x00FF}}},
            {"RowSevenEightPortTwoSymbolsFoldedPortZero",
             7,
             0x0030,
             4,
             5,
             0x0001,
             2,
             {4, 5},
             {{.symbol = 4, .port_mask = 0x1, .csirs_re_mask = 0x00C, .pdsch_re_mask = 0x0FF0},
              {.symbol = 5, .port_mask = 0x1, .csirs_re_mask = 0x00C, .pdsch_re_mask = 0x0FF0}}},
            {"RowSevenEightPortTwoSymbolsAllFlows",
             7,
             0x0030,
             4,
             5,
             0x000F,
             4,
             {4, 5},
             {{.symbol = 4, .port_mask = 0x3, .csirs_re_mask = 0x00C, .pdsch_re_mask = 0x0FF0},
              {.symbol = 4, .port_mask = 0xC, .csirs_re_mask = 0x003, .pdsch_re_mask = 0x0FF0},
              {.symbol = 5, .port_mask = 0x3, .csirs_re_mask = 0x00C, .pdsch_re_mask = 0x0FF0},
              {.symbol = 5, .port_mask = 0xC, .csirs_re_mask = 0x003, .pdsch_re_mask = 0x0FF0}}},
            // Row 16 (32 ports, ki={0,2,4,6}) has 8 ports per symbol on 4 flows, so
            // ports p and p+4 share flow p: flows 0,1 carry 0xC00|0x0C0 and flows 2,3
            // carry 0x300|0x030, one mux pair per flow and symbol.
            {"RowSixteenThirtyTwoPortFourFlowsUnionsFoldedPorts",
             16,
             0x003F,
             4,
             8,
             0x000F,
             8,
             {4, 5, 8, 9},
             {{.symbol = 4, .port_mask = 0x3, .csirs_re_mask = 0xCC0, .pdsch_re_mask = 0x00F},
              {.symbol = 4, .port_mask = 0xC, .csirs_re_mask = 0x330, .pdsch_re_mask = 0x00F},
              {.symbol = 5, .port_mask = 0x3, .csirs_re_mask = 0xCC0, .pdsch_re_mask = 0x00F},
              {.symbol = 5, .port_mask = 0xC, .csirs_re_mask = 0x330, .pdsch_re_mask = 0x00F},
              {.symbol = 8, .port_mask = 0x3, .csirs_re_mask = 0xCC0, .pdsch_re_mask = 0x00F},
              {.symbol = 8, .port_mask = 0xC, .csirs_re_mask = 0x330, .pdsch_re_mask = 0x00F},
              {.symbol = 9, .port_mask = 0x3, .csirs_re_mask = 0xCC0, .pdsch_re_mask = 0x00F},
              {.symbol = 9, .port_mask = 0xC, .csirs_re_mask = 0x330, .pdsch_re_mask = 0x00F}}},
            {"RowSixteenThirtyTwoPortFourFlowsPortZeroOnly",
             16,
             0x003F,
             4,
             8,
             0x0001,
             4,
             {4, 5, 8, 9},
             {{.symbol = 4, .port_mask = 0x1, .csirs_re_mask = 0xCC0, .pdsch_re_mask = 0x00F},
              {.symbol = 5, .port_mask = 0x1, .csirs_re_mask = 0xCC0, .pdsch_re_mask = 0x00F},
              {.symbol = 8, .port_mask = 0x1, .csirs_re_mask = 0xCC0, .pdsch_re_mask = 0x00F},
              {.symbol = 9, .port_mask = 0x1, .csirs_re_mask = 0xCC0, .pdsch_re_mask = 0x00F}}},
    };

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.description);

        const auto buffer = create_dl_tti_request_with_pdsch_and_csirs_mux(PdschCsirsMuxTestCase{
                .description = tc.description,
                .pdsch_rb_start = 0,
                .pdsch_rb_size = 100,
                .pdsch_sym_start = 0,
                .pdsch_num_sym = 14,
                .pdsch_dmrs_ports = tc.pdsch_dmrs_ports,
                .csirs_rb_start = 50,
                .csirs_rb_size = 25,
                .csirs_row = tc.csirs_row,
                .csirs_freq_domain = tc.csirs_freq_domain,
                .csirs_sym_l0 = tc.csirs_sym_l0,
                .csirs_sym_l1 = tc.csirs_sym_l1,
                .min_expected_chunks = 3,
                .has_overlap = true});

        const auto slot_data = run_cplane_pipeline(buffer);
        ASSERT_FALSE(slot_data.msg_infos.empty());

        std::array<std::size_t, 14> mux_messages_by_symbol{};
        for (const auto &msg_info : slot_data.msg_infos) {
            if (!is_mux_message(slot_data, msg_info)) {
                continue;
            }
            ++mux_messages_by_symbol.at(get_message_start_symbol(msg_info));
        }

        EXPECT_EQ(count_mux_messages(slot_data), tc.expected_mux_messages)
                << "Unexpected number of mux message(s)";
        for (const auto expected_symbol : tc.expected_mux_symbols) {
            EXPECT_GT(mux_messages_by_symbol.at(expected_symbol), 0U)
                    << "Expected mux message on CSI-RS symbol";
        }

        verify_mux_message_structures(slot_data, tc.expected_mux_messages > 1);

        const auto chunks = run_chunk_pipeline(buffer);
        expect_one_mux_csirs_section_per_flow(chunks);
        for (const auto &exp : tc.expected_mux_pairs) {
            const auto pdsch_it =
                    std::find_if(chunks.begin(), chunks.end(), [&exp](const auto &chunk) {
                        return chunk.channel_type == aerial::oran::ChannelType::Pdsch &&
                               chunk.pdsch_csi_mux_id != 0 &&
                               chunk.start_symbol_index == exp.symbol &&
                               chunk.port_mask == exp.port_mask &&
                               chunk.re_mask == exp.pdsch_re_mask;
                    });
            ASSERT_NE(pdsch_it, chunks.end()) << "Missing mux PDSCH chunk";

            const auto csirs_it = std::find_if(
                    chunks.begin(),
                    chunks.end(),
                    [&exp, mux_id = pdsch_it->pdsch_csi_mux_id](const auto &chunk) {
                        return chunk.channel_type == aerial::oran::ChannelType::CsiRs &&
                               chunk.pdsch_csi_mux_id == mux_id &&
                               chunk.start_symbol_index == exp.symbol &&
                               chunk.port_mask == exp.port_mask &&
                               chunk.re_mask == exp.csirs_re_mask;
                    });
            ASSERT_NE(csirs_it, chunks.end()) << "Missing mux CSI-RS chunk";
        }
    }
}

// Row 9 (12 ports) on 7 flows: flow f carries ports f and f+7, so every flow has
// its own RE mask. PDSCH on flow 0 pairs with flow 0's mask (mux); flows 1..6
// carry no PDSCH there and get their own CSI-RS sections on the same PRBs.
TEST(PdschCsirsMux, RowNineOnSevenFlowsKeepsPerFlowMasks) {
    // CDM2 pairs on ki={0,2,4,6,8,10}: ports 0,1 0xC00; 2,3 0x300; 4,5 0x0C0;
    // 6,7 0x030; 8,9 0x00C; 10,11 0x003.
    constexpr std::array<std::uint16_t, 7> EXPECTED_FLOW_RE_MASK{
            0xC30, 0xC0C, 0x30C, 0x303, 0x0C3, 0x0C0, 0x030};
    constexpr auto NUM_FLOWS = static_cast<std::uint16_t>(EXPECTED_FLOW_RE_MASK.size());
    constexpr std::uint8_t CSIRS_SYMBOL = 4;

    const auto buffer = create_dl_tti_request_with_pdsch_and_csirs_mux(PdschCsirsMuxTestCase{
            .description = "RowNineOnSevenFlowsKeepsPerFlowMasks",
            .pdsch_rb_start = 0,
            .pdsch_rb_size = 100,
            .pdsch_sym_start = 0,
            .pdsch_num_sym = 14,
            .csirs_rb_start = 50,
            .csirs_rb_size = 25,
            .csirs_row = 9,
            .csirs_freq_domain = 0x003F,
            .csirs_sym_l0 = CSIRS_SYMBOL,
            .has_overlap = true});

    struct ConfigCase final {
        std::string_view description;          //!< Case name for SCOPED_TRACE
        aerial::oran::OranCPlaneConfig config; //!< 7-flow DL config (BFP or MODCOMP)
    };
    const std::array<ConfigCase, 2> config_cases{{
            {"Bfp", make_dl_test_config(NUM_FLOWS)},
            {"Modcomp", make_dl_modcomp_config(NUM_FLOWS)},
    }};

    for (const auto &cc : config_cases) {
        SCOPED_TRACE(cc.description);
        const auto chunks = run_chunk_pipeline(buffer, cc.config);
        expect_one_mux_csirs_section_per_flow(chunks);

        for (std::size_t flow = 0; flow < EXPECTED_FLOW_RE_MASK.size(); ++flow) {
            SCOPED_TRACE("flow " + std::to_string(flow));
            const auto flow_bit = std::uint64_t{1} << flow;
            std::size_t sections{};
            for (const auto &chunk : chunks) {
                if (chunk.channel_type != aerial::oran::ChannelType::CsiRs ||
                    chunk.start_symbol_index != CSIRS_SYMBOL || (chunk.port_mask & flow_bit) == 0) {
                    continue;
                }
                ++sections;
                EXPECT_EQ(chunk.re_mask, EXPECTED_FLOW_RE_MASK.at(flow));
                EXPECT_EQ(chunk.pdsch_csi_mux_id != 0, flow == 0) << "only flow 0 has PDSCH";
                EXPECT_EQ(chunk.rb_start, 50);
                EXPECT_EQ(chunk.rb_size, 25);
            }
            EXPECT_EQ(sections, 1U);
        }
    }
}

TEST(PdschCsirsMux, FullBandwidthSplit273Prb) {
    // 273 PRBs = full bandwidth (config default) → numPrbc=0 per ORAN spec.
    // Single section per channel: 1 PDSCH + 1 CSI-RS, lookback=1.
    const auto buffer = create_dl_tti_request_with_pdsch_and_csirs_mux(PdschCsirsMuxTestCase{
            .description = "FullBandwidthSplit273Prb",
            .pdsch_rb_start = 0,
            .pdsch_rb_size = 273,
            .pdsch_sym_start = 0,
            .pdsch_num_sym = 14,
            .csirs_rb_start = 0,
            .csirs_rb_size = 273,
            .csirs_row = 2,
            .csirs_freq_domain = 0x0001,
            .csirs_sym_l0 = 4,
            .csirs_sym_l1 = 0,
            .min_expected_chunks = 3,
            .has_overlap = true});

    const auto slot_data = run_cplane_pipeline(buffer);
    ASSERT_FALSE(slot_data.msg_infos.empty());

    for (const auto &msg_info : slot_data.msg_infos) {
        if (!is_mux_message(slot_data, msg_info)) {
            continue;
        }
        verify_mux_message_structure(slot_data, msg_info);

        auto sections = slot_data.get_sections(msg_info);
        ASSERT_GE(sections.size(), 2U) << "273-PRB mux: 1 PDSCH + 1 CSI-RS (numPrbc=0)";

        // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
        for (const auto &section : sections) {
            EXPECT_EQ(section.sect_1.numPrbc.get(), 0U) << "Full bandwidth should encode numPrbc=0";
        }
        // NOLINTEND(cppcoreguidelines-pro-type-union-access)

        std::size_t csirs_count = 0;
        for (const auto &section : sections) {
            if (section.csirs_of_multiplex_pdsch_csirs) {
                ++csirs_count;
                EXPECT_EQ(section.section_id_lookback_index, 1U)
                        << "CSI-RS lookback=1 for single-section mux";
            }
        }
        EXPECT_EQ(csirs_count, 1U);
    }
}

// One expectation row for the full-BW alternate-PRB mux test: the CSI-RS density under test and the
// (startPrbc, numPrbc) of the rb=1 mux grid and of the complementary rb=1 PDSCH grid.
struct AlternatePrbFullBwCase final {
    std::string_view description;
    aerial::oran::CsiRsFreqDensity density{};
    std::uint16_t expected_mux_start_prbc{};
    std::uint8_t expected_mux_num_prbc{};
    std::uint16_t expected_comp_start_prbc{};
    std::uint8_t expected_comp_num_prbc{};
};

constexpr std::uint16_t ALT_PRB_FULL_BW = aerial::oran::MAX_PRBS_FR1_100MHZ;
constexpr std::uint8_t ALT_PRB_CSIRS_SYMBOL = 13;

/// Counters gathered over all rb=1 sections of one slot.
struct AlternatePrbGridStats final {
    bool saw_mux_grid{};
    bool saw_comp_grid{};
    std::size_t alt_one_prb_sections{};
    std::size_t rb1_sections{};
};

/// Every CSI-RS chunk must carry the case density and cover the full band on the CSI-RS symbol.
void verify_alt_prb_full_bw_csirs_chunks(
        const std::vector<aerial::oran::PrbChunk> &chunks, const AlternatePrbFullBwCase &tc) {
    SCOPED_TRACE(tc.description);
    std::size_t csirs_chunks{};
    for (const auto &chunk : chunks) {
        if (chunk.channel_type != aerial::oran::ChannelType::CsiRs) {
            continue;
        }
        ++csirs_chunks;
        EXPECT_EQ(chunk.freq_density, tc.density);
        EXPECT_EQ(chunk.rb_start, 0U);
        EXPECT_EQ(chunk.rb_size, ALT_PRB_FULL_BW);
        EXPECT_EQ(chunk.start_symbol_index, ALT_PRB_CSIRS_SYMBOL);
    }
    EXPECT_GE(csirs_chunks, 1U);
    EXPECT_LT(csirs_chunks, 8U);
}

/// Tally the rb=1 sections of one message against the expected mux / complementary grids.
void tally_alt_prb_full_bw_rb1_sections(
        const aerial::oran::CPlaneSlotData &slot_data,
        const aerial::oran::OranCPlaneMsgInfo &msg_info,
        const AlternatePrbFullBwCase &tc,
        AlternatePrbGridStats &stats) {
    SCOPED_TRACE(tc.description);
    // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
    for (const auto &section : slot_data.get_sections(msg_info)) {
        const auto rb = static_cast<std::uint8_t>(section.sect_1.rb.get());
        const auto start_prbc = static_cast<std::uint16_t>(section.sect_1.startPrbc.get());
        const auto num_prbc = static_cast<std::uint8_t>(section.sect_1.numPrbc.get());
        if (rb != 1U) {
            continue;
        }
        ++stats.rb1_sections;
        if (num_prbc == 1U) {
            ++stats.alt_one_prb_sections;
        }
        if (start_prbc == tc.expected_mux_start_prbc && num_prbc == tc.expected_mux_num_prbc) {
            stats.saw_mux_grid = true;
            if (section.csirs_of_multiplex_pdsch_csirs) {
                EXPECT_GT(section.section_id_lookback_index, 0U);
            }
        }
        if (start_prbc == tc.expected_comp_start_prbc && num_prbc == tc.expected_comp_num_prbc) {
            stats.saw_comp_grid = true;
        }
    }
    // NOLINTEND(cppcoreguidelines-pro-type-union-access)
}

/// Build, convert and check one full-BW alternate-PRB case. Uses ASSERT_* for the non-empty guards,
/// so callers must wrap it in ASSERT_NO_FATAL_FAILURE.
void check_alt_prb_full_bw_case(const AlternatePrbFullBwCase &tc) {
    SCOPED_TRACE(tc.description);

    const auto buffer = create_dl_tti_request_with_pdsch_and_csirs_mux(PdschCsirsMuxTestCase{
            .description = tc.description,
            .pdsch_rb_start = 0,
            .pdsch_rb_size = ALT_PRB_FULL_BW,
            .pdsch_sym_start = 0,
            .pdsch_num_sym = 14,
            .csirs_rb_start = 0,
            .csirs_rb_size = ALT_PRB_FULL_BW,
            .csirs_row = 2,
            .csirs_freq_domain = 0x0001,
            .csirs_sym_l0 = ALT_PRB_CSIRS_SYMBOL,
            .csirs_sym_l1 = 0,
            .csirs_density = tc.density,
            .min_expected_chunks = 3,
            .has_overlap = true});

    verify_alt_prb_full_bw_csirs_chunks(run_chunk_pipeline(buffer), tc);

    const auto slot_data = run_cplane_pipeline(buffer);
    ASSERT_FALSE(slot_data.msg_infos.empty());
    ASSERT_FALSE(slot_data.sections.empty());
    EXPECT_LT(slot_data.sections.size(), 32U)
            << "Density 0.5 must not emit hundreds of one-PRB sections";

    AlternatePrbGridStats stats;
    for (const auto &msg_info : slot_data.msg_infos) {
        EXPECT_LE(msg_info.num_sections, aerial::oran::MAX_SECTIONS_PER_CPLANE_MESSAGE);
        verify_mux_message_structure(slot_data, msg_info);
        tally_alt_prb_full_bw_rb1_sections(slot_data, msg_info, tc, stats);
    }

    EXPECT_TRUE(stats.saw_mux_grid) << "Missing rb=1 mux grid (startPrbc/numPrbc)";
    EXPECT_TRUE(stats.saw_comp_grid) << "Missing rb=1 complementary PDSCH grid";
    EXPECT_EQ(stats.alt_one_prb_sections, 0U) << "Alternate PRB must not encode 1-PRB sections";
    EXPECT_GE(stats.rb1_sections, 2U);
    EXPECT_LT(stats.rb1_sections, 16U);
    EXPECT_GE(count_mux_messages(slot_data), 1U);
}

TEST(PdschCsirsMux, AlternatePrb_FullBw273MuxUsesRb1) {
    // TC 3332/3333-shaped: full-BW PDSCH + density-0.5 CSI-RS on symbol 13.
    // rb=1 encodes every other PRB; must not explode into ~273 one-PRB ST1 sections.
    using Case = AlternatePrbFullBwCase;

    // NOLINTBEGIN(readability-identifier-naming) - surrounding test file convention names local
    // constant CASES in upper snake case
    const std::array CASES = {
            Case{"Dot5Even_3332", aerial::oran::CsiRsFreqDensity::Dot5Even, 0, 137, 1, 136},
            Case{"Dot5Odd_3333shape", aerial::oran::CsiRsFreqDensity::Dot5Odd, 1, 136, 0, 137},
    };
    // NOLINTEND(readability-identifier-naming)

    for (const auto &tc : CASES) {
        ASSERT_NO_FATAL_FAILURE(check_alt_prb_full_bw_case(tc));
    }
}

TEST(PdschCsirsMux, NumPrbcEdgeCases) {
    struct Case final {
        std::string_view description;
        std::uint16_t rb_size{};
        std::uint16_t bandwidth_prbs{};
        std::uint8_t expected_sections{};
        std::uint8_t expected_first_num_prbc{}; //!< 0 means "all remaining PRBs"
    };

    constexpr std::array CASES = {
            // bandwidth_prbs==0 guard prevents numPrbc=0; normal splitting
            Case{"BandwidthZero273PrbSplits", 273, 0, 2, 255},
            // 255 PRBs — exactly MAX_PRBS_PER_SECTION, single section
            Case{"ExactMax255Prb", 255, 273, 1, 255},
            // 256 PRBs — one over MAX, splits into 255+1
            Case{"Split256Prb", 256, 273, 2, 255},
            // 273 PRBs full BW → numPrbc=0
            Case{"FullBw273Prb", 273, 273, 1, 0},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);

        const std::vector<aerial::oran::PrbChunk> chunks{aerial::oran::PrbChunk{
                .port_mask = 0x1,
                .rb_start = 0,
                .rb_size = tc.rb_size,
                .start_symbol_index = 0,
                .num_of_symbols = 14,
                .channel_type = aerial::oran::ChannelType::Pdsch}};

        aerial::oran::OranCPlaneConfig config{};
        config.bandwidth_prbs = tc.bandwidth_prbs;
        config.port_mask_config = aerial::oran::make_uniform_port_mask_config(1);
        config.direction = DIRECTION_DOWNLINK;
        config.numerology = create_30khz_numerology();

        aerial::oran::SectionIdState section_ids{};
        aerial::oran::CPlaneSlotData slot_data{};
        reserve_test_slot_data(slot_data);

        const std::error_code ec = aerial::oran::convert_prb_chunks_to_cplane(
                chunks,
                aerial::oran::OranSlotTiming{},
                config,
                aerial::oran::PrachConfig{},
                section_ids,
                slot_data);
        ASSERT_FALSE(ec) << ec.message();
        ASSERT_GE(slot_data.msg_infos.size(), 1U);
        EXPECT_EQ(slot_data.msg_infos.at(0).num_sections, tc.expected_sections);

        auto sections = slot_data.get_sections(slot_data.msg_infos.at(0));
        EXPECT_EQ(sections[0].sect_1.numPrbc.get(), tc.expected_first_num_prbc);
    }
}

TEST(PdschCsirsMux, MuxNonMuxBoundaryGuard) {
    // Standalone CSI-RS (no PDSCH overlap, mux_id=0) must not be grouped
    // with mux chunks (mux_id>0) even when they share symbol and port mask.
    // PDSCH at PRBs 0-99, CSI-RS #1 at PRBs 50-74 (overlaps → mux),
    // CSI-RS #2 at PRBs 200-224 (no PDSCH overlap → standalone).
    const auto buffer = create_dl_tti_request_with_pdsch_and_multiple_csirs(
            PdschPduParams{.rb_start = 0, .rb_size = 100, .start_sym_index = 0, .num_symbols = 14},
            {CsiRsPduParams{
                     .row = 2,
                     .freq_domain = 0x0001,
                     .sym_l0 = 4,
                     .start_rb = 50,
                     .num_of_rbs = 25},
             CsiRsPduParams{
                     .row = 2,
                     .freq_domain = 0x0001,
                     .sym_l0 = 4,
                     .start_rb = 200,
                     .num_of_rbs = 25}});

    const auto slot_data = run_cplane_pipeline(buffer);
    ASSERT_FALSE(slot_data.msg_infos.empty());

    // Verify: no message mixes mux and non-mux sections
    bool found_standalone_csirs_msg = false;
    for (const auto &msg_info : slot_data.msg_infos) {
        const bool is_mux = is_mux_message(slot_data, msg_info);

        if (is_mux) {
            EXPECT_EQ(msg_info.channel_type, aerial::oran::ChannelType::Pdsch)
                    << "Mux message should have PDSCH channel type";
        }

        if (msg_info.channel_type == aerial::oran::ChannelType::CsiRs) {
            found_standalone_csirs_msg = true;
            EXPECT_FALSE(is_mux) << "Standalone CSI-RS message should not contain mux sections";
        }
    }

    EXPECT_TRUE(found_standalone_csirs_msg)
            << "Expected standalone CSI-RS message for non-overlapping PRBs";
}

TEST(PdschCsirsMux, NonOverlapPortHandling) {
    // Verify PDSCH-only and CSI-RS-only port handling at overlap PRBs.
    // Default PDSCH (dmrs_ports=0x0001) → port mask 0x1, CSI-RS Row 4 → 4 ports 0xF.
    // CDM0 (ports 0,1): PDSCH port 0 overlaps → mux pair with port 0x1
    // CDM1 (ports 2,3): no PDSCH overlap → standalone CSI-RS with port 0xC
    // CSI-RS-only ports: 0xF & ~0x1 = 0xE (CDM0 port 1 + CDM1 ports 2,3)
    const auto buffer = create_dl_tti_request_with_pdsch_and_csirs_mux(PdschCsirsMuxTestCase{
            .description = "NonOverlapPortHandling",
            .pdsch_rb_start = 0,
            .pdsch_rb_size = 100,
            .pdsch_sym_start = 0,
            .pdsch_num_sym = 14,
            .csirs_rb_start = 50,
            .csirs_rb_size = 25,
            .csirs_row = 4,
            .csirs_freq_domain = 0x0001,
            .csirs_sym_l0 = 4,
            .csirs_sym_l1 = 0,
            .min_expected_chunks = 3,
            .has_overlap = true});

    const auto chunks = run_chunk_pipeline(buffer);

    // Filter overlap-region chunks (CSI-RS rb_start=50, rb_size=25)
    constexpr std::uint16_t OVL_START = 50;
    constexpr std::uint16_t OVL_END = 75;

    // Mux pairs: PDSCH + CSI-RS with mux_id != 0
    std::size_t mux_pdsch_count = 0;
    std::size_t mux_csirs_count = 0;
    // Standalone CSI-RS: mux_id == 0, CsiRs channel, in overlap region
    std::size_t standalone_csirs_count = 0;
    std::uint64_t standalone_csirs_ports = 0;
    std::uint16_t standalone_csirs_re_union = 0;

    for (const auto &chunk : chunks) {
        const bool in_overlap = chunk.rb_start >= OVL_START && chunk.rb_start < OVL_END;
        if (!in_overlap) {
            continue;
        }

        if (chunk.pdsch_csi_mux_id != 0) {
            if (chunk.channel_type == aerial::oran::ChannelType::Pdsch) {
                ++mux_pdsch_count;
            } else if (chunk.channel_type == aerial::oran::ChannelType::CsiRs) {
                ++mux_csirs_count;
            }
        } else if (chunk.channel_type == aerial::oran::ChannelType::CsiRs) {
            ++standalone_csirs_count;
            standalone_csirs_ports |= chunk.port_mask;
            standalone_csirs_re_union =
                    static_cast<std::uint16_t>(standalone_csirs_re_union | chunk.re_mask);
            // Standalone CSI-RS should have no mux pairing
            EXPECT_EQ(chunk.pdsch_csi_mux_id, 0U) << "CSI-RS-only chunk should not be mux-paired";
        }
    }

    // Exactly one mux pair (CDM0 overlapping PDSCH port 0)
    EXPECT_EQ(mux_pdsch_count, 1U) << "Expected mux PDSCH chunk for overlapping CDM group";
    EXPECT_EQ(mux_csirs_count, 1U) << "Expected mux CSI-RS chunk for overlapping CDM group";

    // One standalone chunk for CDM0 port 1 and one for CDM1 ports 2-3.
    EXPECT_EQ(standalone_csirs_count, 2U)
            << "Expected standalone CSI-RS chunks for non-overlapping CSI-RS ports";

    EXPECT_EQ(standalone_csirs_ports, 0xEU)
            << "Standalone CSI-RS should include only CSI-RS ports not present in PDSCH";
    EXPECT_EQ(standalone_csirs_re_union, 0x0F00U)
            << "Standalone CSI-RS chunks should preserve the row 4 CDM RE-mask union";
}

TEST(PdschCsirsMux, SharedCsiRsPortIsNotStandaloneForOtherPdschPorts) {
    aerial::oran::BeamMapping pdsch0_beams{};
    pdsch0_beams.at(0) = 100;
    aerial::oran::BeamMapping pdsch1_beams{};
    pdsch1_beams.at(0) = 101;
    aerial::oran::BeamMapping csirs_beams{};
    csirs_beams.at(0) = 200;

    const auto buffer = create_dl_tti_request_with_multiple_pdsch_and_csirs(
            {
                    PdschPduParams{
                            .rb_start = 0,
                            .rb_size = 273,
                            .start_sym_index = 1,
                            .num_symbols = 13,
                            .dmrs_ports = 0x0001,
                            .dig_bf_interfaces = 1,
                            .beam_ids = pdsch0_beams,
                            .qam_mod_order = 8,
                            .dl_dmrs_sym_pos = 0x0C0C},
                    PdschPduParams{
                            .rb_start = 0,
                            .rb_size = 273,
                            .start_sym_index = 1,
                            .num_symbols = 13,
                            .dmrs_ports = 0x0002,
                            .dig_bf_interfaces = 1,
                            .beam_ids = pdsch1_beams,
                            .qam_mod_order = 8,
                            .dl_dmrs_sym_pos = 0x0C0C},
            },
            CsiRsPduParams{
                    .row = 1,
                    .freq_domain = 0x0001,
                    .sym_l0 = 5,
                    .start_rb = 0,
                    .num_of_rbs = 273,
                    .dig_bf_interfaces = 1,
                    .beam_ids = csirs_beams});

    auto config = make_dl_modcomp_config(TEST_NUM_ANTENNA_PORTS);
    config.port_mask_config.bf_enabled = true;
    const auto chunks = run_chunk_pipeline(buffer, config);

    auto is_overlap_flow0_csirs = [](const auto &chunk) {
        return chunk.channel_type == aerial::oran::ChannelType::CsiRs &&
               chunk.start_symbol_index == 5 && chunk.rb_start == 0 && chunk.rb_size == 273 &&
               (chunk.port_mask & 0x1U) != 0;
    };
    const auto standalone_overlap_csirs_count = static_cast<std::size_t>(
            std::count_if(chunks.begin(), chunks.end(), [&](const auto &chunk) {
                return is_overlap_flow0_csirs(chunk) && chunk.pdsch_csi_mux_id == 0;
            }));
    const bool found_muxed_overlap_csirs =
            std::any_of(chunks.begin(), chunks.end(), [&](const auto &chunk) {
                return is_overlap_flow0_csirs(chunk) && chunk.pdsch_csi_mux_id != 0;
            });

    EXPECT_EQ(standalone_overlap_csirs_count, 0U)
            << "CSI-RS flow 0 is muxed with PDSCH flow 0 and must not be re-emitted as "
               "standalone while processing another PDSCH flow";
    EXPECT_TRUE(found_muxed_overlap_csirs) << "Expected the CSI-RS flow 0 mux chunk to remain";
}

TEST(PdschCsirsMux, ModcompMuxPairsSurviveDifferentDmrsBitmaps) {
    // Pattern 89: MU-MIMO UEs share CSI-RS on a data symbol but not DMRS
    // positions (0xc0c vs 0x804). DMRS-collapse grouping must not split the
    // muxed PDSCH partners into separate messages, or CSI-RS at the later
    // PRBs looks up an empty MuxRegistry.
    const auto buffer = create_dl_tti_request_with_multiple_pdsch_and_csirs(
            {
                    PdschPduParams{
                            .rb_start = 0,
                            .rb_size = 96,
                            .start_sym_index = 1,
                            .num_symbols = 13,
                            .rnti = 7,
                            .dmrs_ports = 0x0003,
                            .num_layers = 2,
                            .dig_bf_interfaces = 2,
                            .qam_mod_order = 6,
                            .num_dmrs_cdm_grps_no_data = 2,
                            .dl_dmrs_sym_pos = 0x0C0C},
                    PdschPduParams{
                            .rb_start = 176,
                            .rb_size = 24,
                            .start_sym_index = 1,
                            .num_symbols = 13,
                            .rnti = 23,
                            .dmrs_ports = 0x0003,
                            .num_layers = 2,
                            .dig_bf_interfaces = 2,
                            .qam_mod_order = 2,
                            .num_dmrs_cdm_grps_no_data = 2,
                            .dl_dmrs_sym_pos = 0x0804},
            },
            CsiRsPduParams{
                    .row = 1,
                    .freq_domain = 0x0004,
                    .sym_l0 = 5,
                    .start_rb = 0,
                    .num_of_rbs = 273});

    const auto *request = aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
    const EmptyUlDci empty_ul_dci{};
    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const auto config = make_dl_modcomp_config(TEST_NUM_ANTENNA_PORTS);
    const std::error_code ec = aerial::oran::convert_dl_tti_request_to_cplane(
            *request,
            buffer.size() - sizeof(scf_fapi_body_header_t),
            *empty_ul_dci.request,
            empty_ul_dci.body_len,
            config,
            aerial::oran::SsbCase::CaseC,
            aerial::oran::SubcarrierSpacing::Scs30Khz,
            8,
            slot_data);
    ASSERT_FALSE(ec) << "Pattern-89 mux pairing failed: " << ec.message();

    bool found_muxed_csirs_at_176 = false;
    std::size_t mux_csirs_sections = 0;
    for (std::size_t i = 0; i < slot_data.sections.size(); ++i) {
        const auto &section = slot_data.sections[i];
        if (!section.csirs_of_multiplex_pdsch_csirs) {
            continue;
        }
        ++mux_csirs_sections;
        EXPECT_EQ(section.section_id_lookback_index, 1U)
                << "Mux CSI-RS at PRB " << section.sect_1.startPrbc.get()
                << " must sit immediately after its PDSCH partner so the RU "
                   "same-section-id skip fires";
        ASSERT_GT(i, 0U);
        const auto &partner = slot_data.sections[i - 1];
        EXPECT_FALSE(partner.csirs_of_multiplex_pdsch_csirs);
        EXPECT_EQ(partner.sect_1.sectionId.get(), section.sect_1.sectionId.get());
        EXPECT_EQ(partner.sect_1.startPrbc.get(), section.sect_1.startPrbc.get());
        if (section.sect_1.startPrbc.get() == 176) {
            found_muxed_csirs_at_176 = true;
        }
    }
    EXPECT_GE(mux_csirs_sections, 2U)
            << "Pattern 89 has more than one mux PRB fragment; a single pair "
               "would not catch all-PDSCH-then-all-CSI-RS ordering";
    EXPECT_TRUE(found_muxed_csirs_at_176) << "Expected a muxed CSI-RS section starting at PRB 176";
}

// ============================================================================
// BFW and modcomp field propagation through mux chunks
// ============================================================================

struct MuxBfwModcompCase final {
    std::string_view description;
    std::uint8_t pdsch_dig_bf{};
    std::uint8_t csirs_dig_bf{};
    std::uint8_t csirs_pco_ss{1};
    bool modcomp{};
    bool use_dynamic_source{};
    bool verify_sections{};
    bool use_static_store{};
    bool expect_pdsch_ext11{};
    bool expect_csirs_ext11{};
    std::size_t expected_pdsch_ext11_count{};
    std::size_t expected_csirs_ext11_count{};
    aerial::oran::BeamMapping pdsch_beam_ids{};
    aerial::oran::BeamMapping csirs_beam_ids{};
    aerial::oran::PrbChunk::BfwChunkState expected_pdsch_bfw{};
    aerial::oran::PrbChunk::BfwChunkState expected_csirs_bfw{};
    float expected_csirs_beta{};
};

void verify_mux_sections(
        const MuxBfwModcompCase &tc,
        const std::vector<std::uint8_t> &buffer,
        aerial::oran::OranCPlaneConfig config) {
    std::optional<aerial::oran::BfwStore> store;
    config.port_mask_config.bf_enabled = true;
    if (tc.use_static_store) {
        const aerial::oran::BfwConfig bfw_cfg{
                .static_beam_id_start = 1,
                .static_beam_id_end = 32,
                .dynamic_beam_id_start = 0,
                .send_once_per_beam = false};
        store.emplace();
        store->register_cells(1, bfw_cfg);
        ASSERT_FALSE(
                store->store_dbt_config(0, make_test_dbt_config(1, TEST_NUM_ANTENNA_PORTS, 1)));
        config.bfw = aerial::oran::BfwRuntimeConfig{
                .config = bfw_cfg, .store = &*store, .cell_index = 0};
    }

    const auto slot_data = run_cplane_pipeline(buffer, config);
    verify_mux_message_structures(slot_data, false);

    std::size_t pdsch_ext11_count = 0;
    std::size_t pdsch_dynamic_count = 0;
    std::size_t csirs_ext11_count = 0;
    std::size_t csirs_static_count = 0;

    for (const auto &msg : slot_data.msg_infos) {
        for (const auto &sec : slot_data.get_sections(msg)) {
            const bool has_ext11 =
                    aerial::oran::has_ext(sec.ext_mask, aerial::oran::SectionExtMask::Ext11);
            if (!has_ext11) {
                continue;
            }

            if (sec.csirs_of_multiplex_pdsch_csirs) {
                ++csirs_ext11_count;
                if (sec.ext11_wire.static_bfw) {
                    ++csirs_static_count;
                }
            } else {
                ++pdsch_ext11_count;
                if (!sec.ext11_wire.static_bfw &&
                    sec.dynamic_bfw_source_mode != aerial::oran::DynamicBfwSourceMode::None) {
                    ++pdsch_dynamic_count;
                }
            }
        }
    }

    EXPECT_EQ(pdsch_ext11_count > 0, tc.expect_pdsch_ext11) << "PDSCH ext11 section presence";
    EXPECT_EQ(csirs_ext11_count > 0, tc.expect_csirs_ext11) << "CSI-RS mux ext11 section presence";

    if (tc.expected_pdsch_ext11_count > 0) {
        EXPECT_EQ(pdsch_ext11_count, tc.expected_pdsch_ext11_count) << "PDSCH ext11 section count";
    }
    if (tc.expected_csirs_ext11_count > 0) {
        EXPECT_EQ(csirs_ext11_count, tc.expected_csirs_ext11_count) << "CSI-RS ext11 section count";
    }

    if (tc.expect_csirs_ext11) {
        EXPECT_EQ(csirs_static_count, csirs_ext11_count)
                << "All muxed CSI-RS ext11 sections should be static";
    }
    if (tc.use_dynamic_source && tc.expect_pdsch_ext11) {
        EXPECT_GT(pdsch_dynamic_count, 0U) << "Expected at least one dynamic PDSCH ext11 section";
    }
}

TEST(PdschCsirsMux, BfwAndModcompPropagation) {
    static constexpr std::uint16_t DEFAULT_PRG_SIZE = aerial::oran::MAX_PRBS_FR1_100MHZ;
    static constexpr std::uint16_t DEFAULT_NUM_PRGS = 1;

    aerial::oran::DynamicBfwSource dyn_source{};
    dyn_source.start_prb = 0;
    dyn_source.num_prbs = 100;
    dyn_source.start_symbol = 0;
    dyn_source.num_symbols = 14;
    dyn_source.prg_size = 4;
    dyn_source.num_prgs = 25;
    dyn_source.bfw_iq_size = 9;
    dyn_source.bfw_iq_bitwidth = 9;
    dyn_source.num_antenna_ports = TEST_NUM_ANTENNA_PORTS;
    dyn_source.group_num_layers = 1;
    std::array<std::uint8_t, 4096> dyn_storage{};
    dyn_source.host_bfws = dyn_storage.data();
    const std::array<std::uint8_t, 1> dynamic_layers{0};
    dyn_source.layer_order = aerial::oran::LayerOrder(dynamic_layers);

    const float beta_3db = aerial::oran::compute_csirs_beta(2);
    const float beta_neg3db = aerial::oran::compute_csirs_beta(0);

    using Bfw = aerial::oran::PrbChunk::BfwChunkState;
    // Test helpers always write prg_size=273, num_prgs=1 into the BF PDU,
    // so all chunks carry those regardless of dig_bf_interfaces.
    const Bfw pdsch_default_bfw{
            .static_prg_size = DEFAULT_PRG_SIZE, .static_num_prgs = DEFAULT_NUM_PRGS};

    const std::vector<MuxBfwModcompCase> cases = {
            // PDSCH 14 symbols × 100 PRBs, CSI-RS on symbol 4 PRBs 50–75:
            // symbols 0–3 (full PRB run), symbol 4 left / mux / right, symbols 5–13.
            {.description = "StaticBfw_BothChannels",
             .pdsch_dig_bf = 1,
             .csirs_dig_bf = 1,
             .verify_sections = true,
             .use_static_store = true,
             .expect_pdsch_ext11 = true,
             .expect_csirs_ext11 = true,
             .expected_pdsch_ext11_count = 5,
             .expected_csirs_ext11_count = 1,
             .pdsch_beam_ids =
                     [] {
                         aerial::oran::BeamMapping b{};
                         b[0] = 1;
                         return b;
                     }(),
             .csirs_beam_ids =
                     [] {
                         aerial::oran::BeamMapping b{};
                         b[0] = 1;
                         return b;
                     }(),
             .expected_pdsch_bfw = pdsch_default_bfw,
             .expected_csirs_bfw = pdsch_default_bfw},

            {.description = "StaticBfw_PdschOnly",
             .pdsch_dig_bf = 1,
             .expected_pdsch_bfw = pdsch_default_bfw,
             .expected_csirs_bfw = pdsch_default_bfw},

            {.description = "NoBfw_DigBfZero",
             .expected_pdsch_bfw = pdsch_default_bfw,
             .expected_csirs_bfw = pdsch_default_bfw},

            {.description = "DynamicPdsch_StaticCsirs",
             .csirs_dig_bf = 1,
             .use_dynamic_source = true,
             .verify_sections = true,
             .use_static_store = true,
             .expect_pdsch_ext11 = true,
             .expect_csirs_ext11 = true,
             .expected_pdsch_ext11_count = 5,
             .expected_csirs_ext11_count = 1,
             .pdsch_beam_ids =
                     [] {
                         aerial::oran::BeamMapping b{};
                         b[0] = 200;
                         return b;
                     }(),
             .csirs_beam_ids =
                     [] {
                         aerial::oran::BeamMapping b{};
                         b[0] = 1;
                         return b;
                     }(),
             .expected_pdsch_bfw =
                     {.dynamic_source_mode = aerial::oran::DynamicBfwSourceMode::Scalar,
                      .dynamic_bfw_iq_bitwidth = 9,
                      .dynamic_source_index = 0,
                      .dynamic_prg_size = dyn_source.prg_size,
                      .dynamic_bfw_iq_size = dyn_source.bfw_iq_size,
                      .static_prg_size = DEFAULT_PRG_SIZE,
                      .static_num_prgs = DEFAULT_NUM_PRGS},
             .expected_csirs_bfw = pdsch_default_bfw},

            {.description = "Modcomp_CsirsBeta3dB",
             .pdsch_dig_bf = 1,
             .csirs_dig_bf = 1,
             .csirs_pco_ss = 2,
             .modcomp = true,
             .expected_pdsch_bfw = pdsch_default_bfw,
             .expected_csirs_bfw = pdsch_default_bfw,
             .expected_csirs_beta = beta_3db},

            {.description = "Modcomp_CsirsBetaNeg3dB",
             .csirs_pco_ss = 0,
             .modcomp = true,
             .expected_pdsch_bfw = pdsch_default_bfw,
             .expected_csirs_bfw = pdsch_default_bfw,
             .expected_csirs_beta = beta_neg3db},

            {.description = "StaticBfw_Modcomp_Combined",
             .pdsch_dig_bf = 1,
             .csirs_dig_bf = 1,
             .csirs_pco_ss = 0,
             .modcomp = true,
             .expected_pdsch_bfw = pdsch_default_bfw,
             .expected_csirs_bfw = pdsch_default_bfw,
             .expected_csirs_beta = beta_neg3db},
    };

    for (const auto &tc : cases) {
        SCOPED_TRACE(tc.description);

        const auto buffer = create_dl_tti_request_with_pdsch_and_csirs_mux(PdschCsirsMuxTestCase{
                .description = tc.description,
                .pdsch_rb_start = 0,
                .pdsch_rb_size = 100,
                .pdsch_sym_start = 0,
                .pdsch_num_sym = 14,
                .csirs_rb_start = 50,
                .csirs_rb_size = 25,
                .csirs_row = 4,
                .csirs_freq_domain = 0x0001,
                .csirs_sym_l0 = 4,
                .csirs_sym_l1 = 0,
                .pdsch_dig_bf_interfaces = tc.pdsch_dig_bf,
                .csirs_dig_bf_interfaces = tc.csirs_dig_bf,
                .csirs_power_control_offset_ss = tc.csirs_pco_ss,
                .modcomp_enabled = tc.modcomp,
                .pdsch_beam_ids = tc.pdsch_beam_ids,
                .csirs_beam_ids = tc.csirs_beam_ids,
                .min_expected_chunks = 3,
                .has_overlap = true});

        auto config = make_dl_test_config(TEST_NUM_ANTENNA_PORTS);
        if (tc.use_dynamic_source) {
            config.port_mask_config.bf_enabled = true;
            config.port_mask_config.mimo_mode = aerial::oran::MimoMode::MassiveMimo;
        }
        if (tc.modcomp) {
            config.ru_config.dl_compression_method =
                    aerial::oran::CompressionMethod::ModulationCompression;
        }
        std::optional<aerial::oran::DynamicBfwCompletionRecord> record;
        if (tc.use_dynamic_source) {
            record = aerial::oran::test::make_identity_completion_record_from_source(
                    dyn_source, /*target_pdu_index=*/0, /*rnti=*/0x1234, /*num_layers=*/1);
            config.bfw_slot.completion_records = std::span{&*record, 1};
        }

        const auto chunks = run_chunk_pipeline(buffer, config);
        ASSERT_GE(chunks.size(), 3U) << "Expected at least 3 chunks for overlap";

        for (const auto &chunk : chunks) {
            if (chunk.channel_type == aerial::oran::ChannelType::Pdsch) {
                EXPECT_EQ(chunk.bfw, tc.expected_pdsch_bfw) << "PDSCH chunk bfw mismatch";
            } else if (chunk.channel_type == aerial::oran::ChannelType::CsiRs) {
                EXPECT_EQ(chunk.bfw, tc.expected_csirs_bfw) << "CSI-RS chunk bfw mismatch";

                if (tc.expected_csirs_beta != 0.0F) {
                    EXPECT_FLOAT_EQ(chunk.beta, tc.expected_csirs_beta) << "CSI-RS chunk beta";
                    EXPECT_EQ(chunk.qam_order, aerial::oran::QamOrder::Qpsk)
                            << "CSI-RS should be QPSK";
                }
            }
        }

        if (tc.verify_sections) {
            verify_mux_sections(tc, buffer, config);
        }
    }
}

// NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers,cppcoreguidelines-pro-type-union-access)

} // namespace

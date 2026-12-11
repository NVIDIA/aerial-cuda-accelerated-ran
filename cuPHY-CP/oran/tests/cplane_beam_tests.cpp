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
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include <aerial-fh-driver/oran.hpp>
#include <scf_5g_fapi.h>

#include <gsl-lite/gsl-lite.hpp>
#include <gtest/gtest.h>
#include <tl/expected.hpp>

#include "aerial/casts/casts.hpp"
#include "cplane_test_helpers.hpp"
#include "fapi_test_helpers.hpp"
#include "oran/bfw_store.hpp"
#include "oran/cplane_message.hpp"
#include "oran/cplane_types.hpp"
#include "oran/cplane_utils.hpp"
#include "oran/csi_rs_utils.hpp"
#include "oran/fapi_to_cplane.hpp"
#include "oran/modcomp_utils.hpp"
#include "oran/numerology.hpp"
#include "oran/oran_buf.hpp"
#include "oran/pmi_beam_utils.hpp"
#include "oran/prach_utils.hpp"
#include "oran/ssb_utils.hpp"
#include "oran/vec_buf.hpp"

namespace {

using aerial::oran::BeamMapping;
using aerial::oran::ChannelType;
using aerial::oran::make_beam_mapping;
using aerial::oran::test::create_basic_cplane_msg;
using aerial::oran::test::create_dl_tti_request_multi_channel;
using aerial::oran::test::create_dl_tti_request_with_csirs;
using aerial::oran::test::create_dl_tti_request_with_pdsch;
using aerial::oran::test::create_dl_tti_request_with_ssb;
using aerial::oran::test::create_srs_pdu;
using aerial::oran::test::create_test_prach_config;
using aerial::oran::test::create_ul_tti_request_mixed;
using aerial::oran::test::create_ul_tti_request_with_prach;
using aerial::oran::test::create_ul_tti_request_with_pucch;
using aerial::oran::test::create_ul_tti_request_with_pusch_payload;
using aerial::oran::test::CsiRsPduParams;
using aerial::oran::test::EmptyUlDci;
using aerial::oran::test::make_dl_bf_config;
using aerial::oran::test::make_dl_test_config;
using aerial::oran::test::make_sequential_beam_mapping;
using aerial::oran::test::make_ul_bf_config;
using aerial::oran::test::make_ul_test_config;
using aerial::oran::test::MixedPduRequestConfig;
using aerial::oran::test::MultiChannelDlRequest;
using aerial::oran::test::PdcchPduParams;
using aerial::oran::test::PdschPduParams;
using aerial::oran::test::PrachPduConfig;
using aerial::oran::test::PrgBeamConfig;
using aerial::oran::test::PucchPduConfig;
using aerial::oran::test::PuschPduConfig;
using aerial::oran::test::reserve_test_chunks;
using aerial::oran::test::reserve_test_slot_data;
using aerial::oran::test::SrsPduConfig;
using aerial::oran::test::SsbPduParams;
using aerial::oran::test::TestContext;

constexpr std::uint16_t TEST_NUM_ANTENNA_PORTS = 4;

// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers,cppcoreguidelines-pro-type-union-access)

// ============================================================================
// Beam ID patching tests
// ============================================================================

/// Read beamId from the first section in a packet buffer, dispatching by section type.
[[nodiscard]] std::uint16_t read_beam_id_from_buffer(
        const aerial::oran::VecBuf &buf,
        const std::uint8_t section_type,
        const std::size_t section_index = 0) {
    const std::size_t base = sizeof(aerial::oran::PacketHeaderTemplate) +
                             aerial::oran::get_cmsg_common_hdr_size(section_type).value();
    const auto offset =
            base + section_index * aerial::oran::get_cmsg_section_size(section_type).value();
    if (section_type == ORAN_CMSG_SECTION_TYPE_3) {
        return aerial::oran::data_at_offset<oran_cmsg_sect3>(buf, offset)->beamId.get();
    }
    return aerial::oran::data_at_offset<oran_cmsg_sect1>(buf, offset)->beamId.get();
}

// Per-port beam patching across section types and port indices
TEST(CPlaneMessage, BeamIdPatchedPerPortTableDriven) {
    struct Case {
        std::string_view label;
        std::uint8_t section_type{};
        oran_pkt_dir direction{};
        std::uint8_t ap_idx{};
        BeamMapping beam_mapping{};
        std::uint16_t expected_beam_id{};
    };
    const std::array cases = {
            // Section type 1 — DL
            Case{"sect1 port0",
                 ORAN_CMSG_SECTION_TYPE_1,
                 DIRECTION_DOWNLINK,
                 0,
                 make_beam_mapping(10, 11, 12, 13),
                 10},
            Case{"sect1 port1",
                 ORAN_CMSG_SECTION_TYPE_1,
                 DIRECTION_DOWNLINK,
                 1,
                 make_beam_mapping(10, 11, 12, 13),
                 11},
            Case{"sect1 port2",
                 ORAN_CMSG_SECTION_TYPE_1,
                 DIRECTION_DOWNLINK,
                 2,
                 make_beam_mapping(10, 11, 12, 13),
                 12},
            Case{"sect1 port3",
                 ORAN_CMSG_SECTION_TYPE_1,
                 DIRECTION_DOWNLINK,
                 3,
                 make_beam_mapping(10, 11, 12, 13),
                 13},
            Case{"sect1 all same",
                 ORAN_CMSG_SECTION_TYPE_1,
                 DIRECTION_DOWNLINK,
                 0,
                 make_beam_mapping(42, 42, 42, 42),
                 42},
            Case{"sect1 max id",
                 ORAN_CMSG_SECTION_TYPE_1,
                 DIRECTION_DOWNLINK,
                 3,
                 make_beam_mapping(0, 0, 0, 0x7FFF),
                 0x7FFF},
            // Section type 1 — per-port mapping [10,20,30,40]
            Case{"sect1 map port0",
                 ORAN_CMSG_SECTION_TYPE_1,
                 DIRECTION_DOWNLINK,
                 0,
                 make_beam_mapping(10, 20, 30, 40),
                 10},
            Case{"sect1 map port1",
                 ORAN_CMSG_SECTION_TYPE_1,
                 DIRECTION_DOWNLINK,
                 1,
                 make_beam_mapping(10, 20, 30, 40),
                 20},
            Case{"sect1 map port2",
                 ORAN_CMSG_SECTION_TYPE_1,
                 DIRECTION_DOWNLINK,
                 2,
                 make_beam_mapping(10, 20, 30, 40),
                 30},
            Case{"sect1 map port3",
                 ORAN_CMSG_SECTION_TYPE_1,
                 DIRECTION_DOWNLINK,
                 3,
                 make_beam_mapping(10, 20, 30, 40),
                 40},
            // Section type 3 — UL (PRACH)
            Case{"sect3 port0",
                 ORAN_CMSG_SECTION_TYPE_3,
                 DIRECTION_UPLINK,
                 0,
                 make_beam_mapping(50, 51, 52, 53),
                 50},
            Case{"sect3 port2",
                 ORAN_CMSG_SECTION_TYPE_3,
                 DIRECTION_UPLINK,
                 2,
                 make_beam_mapping(50, 51, 52, 53),
                 52},
            Case{"sect3 port3",
                 ORAN_CMSG_SECTION_TYPE_3,
                 DIRECTION_UPLINK,
                 3,
                 make_beam_mapping(50, 51, 52, 53),
                 53},
            // 16-port cases (ports beyond index 3)
            Case{"sect1 16port port4",
                 ORAN_CMSG_SECTION_TYPE_1,
                 DIRECTION_DOWNLINK,
                 4,
                 make_sequential_beam_mapping(100),
                 104},
            Case{"sect1 16port port7",
                 ORAN_CMSG_SECTION_TYPE_1,
                 DIRECTION_DOWNLINK,
                 7,
                 make_sequential_beam_mapping(100),
                 107},
            Case{"sect1 16port port11",
                 ORAN_CMSG_SECTION_TYPE_1,
                 DIRECTION_DOWNLINK,
                 11,
                 make_sequential_beam_mapping(100),
                 111},
            Case{"sect1 16port port15",
                 ORAN_CMSG_SECTION_TYPE_1,
                 DIRECTION_DOWNLINK,
                 15,
                 make_sequential_beam_mapping(100),
                 115},
            Case{"sect3 16port port8",
                 ORAN_CMSG_SECTION_TYPE_3,
                 DIRECTION_UPLINK,
                 8,
                 make_sequential_beam_mapping(200),
                 208},
            Case{"sect3 16port port15",
                 ORAN_CMSG_SECTION_TYPE_3,
                 DIRECTION_UPLINK,
                 15,
                 make_sequential_beam_mapping(200),
                 215},
    };
    for (const auto &tc : cases) {
        SCOPED_TRACE(tc.label);
        TestContext ctx(tc.ap_idx);
        constexpr std::uint16_t TEST_MTU = 1500;
        auto slot_data = create_basic_cplane_msg(tc.section_type, 1, false, tc.direction);
        auto &msg_info = slot_data.msg_infos.at(0);
        slot_data.sections[0].beam_mapping = tc.beam_mapping;

        auto sections = slot_data.get_sections(msg_info);
        const auto result = aerial::oran::prepare_cplane_message(
                msg_info,
                sections,
                ctx.flow,
                ctx.peer,
                std::span<aerial::oran::VecBuf>{ctx.test_buffers},
                TEST_MTU);
        ASSERT_TRUE(result.has_value()) << result.error().message();
        const auto packet_count = *result;

        ASSERT_EQ(packet_count, 1);
        EXPECT_EQ(
                read_beam_id_from_buffer(ctx.test_buffers[0], tc.section_type),
                tc.expected_beam_id);
    }
}

// Cases where beam patching must be skipped
TEST(CPlaneMessage, BeamPatchingSkippedTableDriven) {
    struct Case {
        std::string_view label;
        std::uint8_t section_type{};
        std::uint8_t ap_idx{};
        BeamMapping beam_mapping{};
        std::uint16_t pre_set_beam_id{};
        std::uint16_t expected_beam_id{};
    };
    const std::array cases = {
            // Zero beam_mapping → beamId preserved as-is
            Case{"zero mapping sect1", ORAN_CMSG_SECTION_TYPE_1, 2, BeamMapping{}, 99, 99},
            // Section type 0 has no beamId — must not crash (just check packet produced)
            Case{"sect0 no crash",
                 ORAN_CMSG_SECTION_TYPE_0,
                 1,
                 aerial::oran::make_beam_mapping(10, 11, 12, 13),
                 0,
                 0},
    };
    for (const auto &tc : cases) {
        SCOPED_TRACE(tc.label);
        TestContext ctx(tc.ap_idx);
        constexpr std::uint16_t TEST_MTU = 1500;
        auto slot_data = create_basic_cplane_msg(tc.section_type, 1);
        auto &msg_info = slot_data.msg_infos.at(0);
        slot_data.sections[0].beam_mapping = tc.beam_mapping;
        slot_data.sections[0].sect_1.beamId = tc.pre_set_beam_id;

        auto sections = slot_data.get_sections(msg_info);
        const auto result = aerial::oran::prepare_cplane_message(
                msg_info,
                sections,
                ctx.flow,
                ctx.peer,
                std::span<aerial::oran::VecBuf>{ctx.test_buffers},
                TEST_MTU);
        ASSERT_TRUE(result.has_value()) << result.error().message();
        const auto packet_count = *result;
        ASSERT_GE(packet_count, 1);

        if (tc.section_type == ORAN_CMSG_SECTION_TYPE_1) {
            EXPECT_EQ(
                    read_beam_id_from_buffer(ctx.test_buffers[0], tc.section_type),
                    tc.expected_beam_id);
        }
    }
}

// Multiple sections: each gets the correct per-port beam ID, including mixed zero/populated
TEST(CPlaneMessage, MultipleSectionsBeamPatchingTableDriven) {
    struct SectionSetup {
        BeamMapping beam_mapping{};
        std::uint16_t pre_set_beam_id{};
        std::uint16_t expected_beam_id{};
    };
    struct Case {
        std::string_view label;
        std::uint8_t ap_idx{};
        std::vector<SectionSetup> sections;
    };
    const std::array cases = {
            Case{"all patched, port 1",
                 1,
                 {{aerial::oran::make_beam_mapping(10, 11, 12, 13), 0, 11},
                  {aerial::oran::make_beam_mapping(20, 21, 22, 23), 0, 21},
                  {aerial::oran::make_beam_mapping(30, 31, 32, 33), 0, 31}}},
            Case{"mixed: patched / zero / patched, port 1",
                 1,
                 {{aerial::oran::make_beam_mapping(10, 11, 12, 13), 0, 11},
                  {BeamMapping{}, 77, 77},
                  {aerial::oran::make_beam_mapping(30, 31, 32, 33), 0, 31}}},
    };
    for (const auto &tc : cases) {
        SCOPED_TRACE(tc.label);
        TestContext ctx(tc.ap_idx);
        constexpr std::uint16_t TEST_MTU = 1500;
        const auto num_sections = static_cast<std::uint8_t>(tc.sections.size());
        auto slot_data = create_basic_cplane_msg(ORAN_CMSG_SECTION_TYPE_1, num_sections);
        auto &msg_info = slot_data.msg_infos.at(0);

        for (std::uint8_t i = 0; i < num_sections; ++i) {
            slot_data.sections[i].beam_mapping = tc.sections[i].beam_mapping;
            slot_data.sections[i].sect_1.beamId = tc.sections[i].pre_set_beam_id;
        }

        auto sections = slot_data.get_sections(msg_info);
        const auto result = aerial::oran::prepare_cplane_message(
                msg_info,
                sections,
                ctx.flow,
                ctx.peer,
                std::span<aerial::oran::VecBuf>{ctx.test_buffers},
                TEST_MTU);
        ASSERT_TRUE(result.has_value()) << result.error().message();
        const auto packet_count = *result;
        ASSERT_EQ(packet_count, 1);

        for (std::uint8_t i = 0; i < num_sections; ++i) {
            SCOPED_TRACE(i);
            EXPECT_EQ(
                    read_beam_id_from_buffer(ctx.test_buffers[0], ORAN_CMSG_SECTION_TYPE_1, i),
                    tc.sections[i].expected_beam_id);
        }
    }
}

// Beam IDs survive packet fragmentation
TEST(CPlaneMessage, BeamIdSurvivesFragmentation) {
    constexpr std::uint8_t AP_IDX = 3;
    TestContext ctx(AP_IDX);
    constexpr std::uint16_t SMALL_MTU = 80;
    constexpr std::uint8_t NUM_SECTIONS = 10;
    auto slot_data = create_basic_cplane_msg(ORAN_CMSG_SECTION_TYPE_1, NUM_SECTIONS);
    auto &msg_info = slot_data.msg_infos.at(0);

    slot_data.sections[0].beam_mapping = aerial::oran::make_beam_mapping(10, 11, 12, 13);
    slot_data.sections[NUM_SECTIONS - 1].beam_mapping =
            aerial::oran::make_beam_mapping(20, 21, 22, 23);

    auto sections = slot_data.get_sections(msg_info);
    const auto result = aerial::oran::prepare_cplane_message(
            msg_info,
            sections,
            ctx.flow,
            ctx.peer,
            std::span<aerial::oran::VecBuf>{ctx.test_buffers},
            SMALL_MTU);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    const auto packet_count = *result;

    ASSERT_GE(packet_count, 2);

    // First packet, first section: port 3 → beam 13
    EXPECT_EQ(read_beam_id_from_buffer(ctx.test_buffers[0], ORAN_CMSG_SECTION_TYPE_1), 13U);

    // Last packet, last section: port 3 → beam 23
    const auto last_pkt = static_cast<std::uint16_t>(packet_count - 1);
    const auto *radio_hdr = aerial::oran::data_at_offset<oran_cmsg_radio_app_hdr>(
            ctx.test_buffers.at(last_pkt), sizeof(aerial::oran::PacketHeaderTemplate));
    const auto sections_in_last = static_cast<std::size_t>(radio_hdr->numberOfSections);
    EXPECT_EQ(
            read_beam_id_from_buffer(
                    ctx.test_buffers.at(last_pkt), ORAN_CMSG_SECTION_TYPE_1, sections_in_last - 1),
            23U);
}

// Section pool must not be mutated by prepare_cplane_message
TEST(CPlaneMessage, BeamPatchingDoesNotModifySectionPool) {
    TestContext ctx(/*antenna_port_index=*/2);
    constexpr std::uint16_t TEST_MTU = 1500;
    auto slot_data = create_basic_cplane_msg(ORAN_CMSG_SECTION_TYPE_1, 1);
    auto &msg_info = slot_data.msg_infos.at(0);

    slot_data.sections[0].beam_mapping = aerial::oran::make_beam_mapping(10, 11, 12, 13);
    slot_data.sections[0].sect_1.beamId = 0;

    auto sections = slot_data.get_sections(msg_info);
    const auto ignore_result = aerial::oran::prepare_cplane_message(
            msg_info,
            sections,
            ctx.flow,
            ctx.peer,
            std::span<aerial::oran::VecBuf>{ctx.test_buffers},
            TEST_MTU);
    ASSERT_TRUE(ignore_result.has_value()) << ignore_result.error().message();

    EXPECT_EQ(slot_data.sections[0].sect_1.beamId.get(), 0U)
            << "Section pool must not be mutated by prepare_cplane_message";
    EXPECT_EQ(slot_data.sections[0].beam_mapping, aerial::oran::make_beam_mapping(10, 11, 12, 13))
            << "beam_mapping on section must be preserved";
}

// Extension code path still patches beamId correctly
TEST(CPlaneMessage, BeamIdCorrectWithExtension) {
    TestContext ctx(/*antenna_port_index=*/2);
    constexpr std::uint16_t TEST_MTU = 1500;
    auto slot_data = create_basic_cplane_msg(ORAN_CMSG_SECTION_TYPE_1, 1, true);
    auto &msg_info = slot_data.msg_infos.at(0);

    slot_data.sections[0].beam_mapping = aerial::oran::make_beam_mapping(10, 11, 12, 13);

    slot_data.sections[0].ext5_hdr.extType = ORAN_CMSG_SECTION_EXT_TYPE_5;
    slot_data.sections[0].ext5_hdr.ef = 0;
    slot_data.sections[0].ext5_wire.ext_len = (aerial::oran::ModCompExt5Wire::SIZE + 3) / 4;
    slot_data.sections[0].ext_mask |= aerial::oran::SectionExtMask::Ext5;

    auto sections = slot_data.get_sections(msg_info);
    const auto result = aerial::oran::prepare_cplane_message(
            msg_info,
            sections,
            ctx.flow,
            ctx.peer,
            std::span<aerial::oran::VecBuf>{ctx.test_buffers},
            TEST_MTU);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    const auto packet_count = *result;

    ASSERT_GE(packet_count, 1);
    EXPECT_EQ(read_beam_id_from_buffer(ctx.test_buffers[0], ORAN_CMSG_SECTION_TYPE_1), 12U);
}

// ============================================================================
// DL Beam Extraction Tests
// ============================================================================

/// Convert DL request buffer -> chunks (convenience)
[[nodiscard]] tl::expected<std::vector<aerial::oran::PrbChunk>, std::error_code> dl_to_chunks(
        const std::vector<std::uint8_t> &buffer,
        const aerial::oran::OranCPlaneConfig &config,
        aerial::oran::SsbCase ssb_case = aerial::oran::SsbCase::CaseB,
        aerial::oran::SubcarrierSpacing ssb_subcarrier_spacing =
                aerial::oran::SubcarrierSpacing::Scs30Khz,
        std::uint8_t l_max = 8) {
    const auto *request = aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
    const EmptyUlDci empty_ul_dci{};
    std::vector<aerial::oran::PrbChunk> pdsch_chunks;
    reserve_test_chunks(pdsch_chunks);
    std::vector<aerial::oran::PrbChunk> chunks;
    reserve_test_chunks(chunks);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    if (const auto ec = aerial::oran::find_contiguous_prb_chunks_dl(
                *request,
                body_len,
                *empty_ul_dci.request,
                empty_ul_dci.body_len,
                config,
                ssb_case,
                ssb_subcarrier_spacing,
                l_max,
                pdsch_chunks,
                chunks)) {
        return tl::unexpected(ec);
    }
    return chunks;
}

/// Convert DL request buffer -> full slot_data (convenience)
[[nodiscard]] tl::expected<aerial::oran::CPlaneSlotData, std::error_code> dl_to_slot_data(
        const std::vector<std::uint8_t> &buffer,
        const aerial::oran::OranCPlaneConfig &config,
        aerial::oran::SsbCase ssb_case = aerial::oran::SsbCase::CaseB,
        aerial::oran::SubcarrierSpacing ssb_subcarrier_spacing =
                aerial::oran::SubcarrierSpacing::Scs30Khz,
        std::uint8_t l_max = 8) {
    const auto *request = aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
    const EmptyUlDci empty_ul_dci{};
    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    if (const auto ec = aerial::oran::convert_dl_tti_request_to_cplane(
                *request,
                body_len,
                *empty_ul_dci.request,
                empty_ul_dci.body_len,
                config,
                ssb_case,
                ssb_subcarrier_spacing,
                l_max,
                slot_data)) {
        return tl::unexpected(ec);
    }
    return slot_data;
}

TEST(DlBeamExtraction, PerAntennaPath) {
    struct Case {
        std::string_view label;
        ChannelType expected_channel{};
        std::uint8_t dig_bf_interfaces{};
        BeamMapping beam_ids{};
        BeamMapping expected_mapping{};
        std::uint16_t dmrs_ports{0x000F}; //!< Only used for PDSCH
        std::uint16_t num_ports{TEST_NUM_ANTENNA_PORTS};
    };
    const std::array cases = {
            Case{"PDSCH 4 beams",
                 ChannelType::Pdsch,
                 4,
                 {10, 11, 12, 13},
                 make_beam_mapping(10, 11, 12, 13)},
            Case{"PDSCH 1 beam broadcast",
                 ChannelType::Pdsch,
                 1,
                 {10, 0, 0, 0},
                 make_beam_mapping(10, 10, 10, 10)},
            Case{"PDSCH non-contiguous mask 0xA",
                 ChannelType::Pdsch,
                 4,
                 {10, 11, 12, 13},
                 make_beam_mapping(0, 11, 0, 12),
                 0x000A},
            Case{"SSB from BF struct",
                 ChannelType::Ssb,
                 4,
                 {20, 21, 22, 23},
                 make_beam_mapping(20, 21, 22, 23)},
            Case{"PDCCH from DCI",
                 ChannelType::Pdcch,
                 4,
                 {50, 51, 52, 53},
                 make_beam_mapping(50, 51, 52, 53)},
            Case{"SSB 16 beams 16 ports",
                 ChannelType::Ssb,
                 16,
                 make_sequential_beam_mapping(100),
                 make_sequential_beam_mapping(100),
                 0x000F,
                 16},
    };
    for (const auto &tc : cases) {
        SCOPED_TRACE(tc.label);
        const auto config = make_dl_bf_config(tc.num_ports);

        std::vector<std::uint8_t> buffer;
        if (tc.expected_channel == ChannelType::Pdsch) {
            buffer = create_dl_tti_request_with_pdsch(PdschPduParams{
                    .rb_start = 0,
                    .rb_size = 50,
                    .start_sym_index = 0,
                    .num_symbols = 14,
                    .dmrs_ports = tc.dmrs_ports,
                    .dig_bf_interfaces = tc.dig_bf_interfaces,
                    .beam_ids = tc.beam_ids});
        } else if (tc.expected_channel == ChannelType::Ssb) {
            buffer = create_dl_tti_request_with_ssb(SsbPduParams{
                    .ssb_block_index = 0,
                    .ssb_offset_point_a = 0,
                    .dig_bf_interfaces = tc.dig_bf_interfaces,
                    .beam_ids = tc.beam_ids});
        } else if (tc.expected_channel == ChannelType::Pdcch) {
            buffer = create_dl_tti_request_multi_channel(MultiChannelDlRequest{
                    .pdsch = std::nullopt,
                    .pdcch =
                            PdcchPduParams{
                                    .freq_domain_resource = {0x80, 0, 0, 0, 0, 0},
                                    .start_sym_index = 0,
                                    .duration_sym = 2,
                                    .dig_bf_interfaces = tc.dig_bf_interfaces,
                                    .beam_ids = tc.beam_ids},
                    .ssb = std::nullopt,
                    .csirs = std::nullopt});
        }

        const auto chunks_result = dl_to_chunks(buffer, config);
        ASSERT_TRUE(chunks_result.has_value()) << chunks_result.error().message();
        const auto &chunks = *chunks_result;
        bool found = false;
        for (const auto &c : chunks) {
            if (c.channel_type == tc.expected_channel) {
                EXPECT_EQ(c.beam_mapping, tc.expected_mapping);
                found = true;
                break;
            }
        }
        EXPECT_TRUE(found) << "Expected channel type not found in chunks";
    }
}

TEST(DlBeamExtraction, PdschRaType0AllChunksSameBeam) {
    // PDSCH with RA Type 0 bitmap producing 2 non-contiguous ranges
    PdschPduParams params{
            .rb_start = 0,
            .rb_size = 100,
            .start_sym_index = 0,
            .num_symbols = 14,
            .dmrs_ports = 0x000F,
            .resource_alloc = 0,
            .dig_bf_interfaces = 4,
            .beam_ids = {10, 11, 12, 13}};
    // Set bits for PRBs 0-9 and 20-29 (two disjoint groups)
    params.rb_bitmap[0] = 0xFF; // PRBs 0-7
    params.rb_bitmap[1] = 0x03; // PRBs 8-9
    params.rb_bitmap[2] = 0xF0; // PRBs 20-23
    params.rb_bitmap[3] = 0x3F; // PRBs 24-29

    const auto buffer = create_dl_tti_request_with_pdsch(params);
    const auto chunks_result = dl_to_chunks(buffer, make_dl_bf_config(TEST_NUM_ANTENNA_PORTS));
    ASSERT_TRUE(chunks_result.has_value()) << chunks_result.error().message();
    const auto &chunks = *chunks_result;

    // All PDSCH chunks must carry the same beam_mapping
    std::size_t pdsch_count{};
    for (const auto &c : chunks) {
        if (c.channel_type == ChannelType::Pdsch) {
            EXPECT_EQ(c.beam_mapping, make_beam_mapping(10, 11, 12, 13));
            ++pdsch_count;
        }
    }
    EXPECT_GE(pdsch_count, 2U) << "RA Type 0 should produce multiple PDSCH chunks";
}

TEST(DlBeamExtraction, CsiRsPath) {
    struct Case {
        std::string_view label;
        std::uint8_t dig_bf_interfaces{};
        BeamMapping beam_ids{};
        BeamMapping expected_mapping{};
    };
    const std::array cases = {
            // Standalone CSI-RS resolves its mask through calculate_port_mask, so with
            // beamforming it spans dig_bf_interfaces flows and each carries its own beam.
            Case{"4 beams contiguous", 4, {60, 61, 62, 63}, make_beam_mapping(60, 61, 62, 63)},
            Case{"1 beam port0 only", 1, {60, 0, 0, 0}, make_beam_mapping(60, 0, 0, 0)},
            Case{"2 beams ports 0-1", 2, {60, 61, 0, 0}, make_beam_mapping(60, 61, 0, 0)},
    };
    for (const auto &tc : cases) {
        SCOPED_TRACE(tc.label);
        const auto buffer = create_dl_tti_request_with_csirs(CsiRsPduParams{
                .row = 1,
                .freq_domain = 1,
                .sym_l0 = 6,
                .start_rb = 0,
                .num_of_rbs = 50,
                .dig_bf_interfaces = tc.dig_bf_interfaces,
                .beam_ids = tc.beam_ids});
        const auto chunks_result = dl_to_chunks(buffer, make_dl_bf_config(TEST_NUM_ANTENNA_PORTS));
        ASSERT_TRUE(chunks_result.has_value()) << chunks_result.error().message();
        const auto &chunks = *chunks_result;

        bool found = false;
        for (const auto &c : chunks) {
            if (c.channel_type == ChannelType::CsiRs) {
                EXPECT_EQ(c.beam_mapping, tc.expected_mapping);
                found = true;
                break;
            }
        }
        EXPECT_TRUE(found) << "CSI-RS chunk not found";
    }
}

TEST(DlBeamExtraction, EdgeCases) {
    struct Case {
        std::string_view label;
        bool bf_enabled{};
        std::uint8_t dig_bf_interfaces{};
        ChannelType channel{};
        BeamMapping beam_ids{};
        BeamMapping expected_mapping{};
    };
    const std::array cases = {
            Case{"PDSCH bf disabled",
                 false,
                 4,
                 ChannelType::Pdsch,
                 {10, 11, 12, 13},
                 BeamMapping{}},
            Case{"SSB bf disabled", false, 4, ChannelType::Ssb, {20, 21, 22, 23}, BeamMapping{}},
            Case{"PDCCH bf disabled",
                 false,
                 4,
                 ChannelType::Pdcch,
                 {50, 51, 52, 53},
                 BeamMapping{}},
            Case{"CSI-RS bf disabled",
                 false,
                 4,
                 ChannelType::CsiRs,
                 {60, 61, 62, 63},
                 BeamMapping{}},
            Case{"PDSCH dig_bf_interfaces=0",
                 true,
                 0,
                 ChannelType::Pdsch,
                 {0, 0, 0, 0},
                 BeamMapping{}},
            Case{"max beam id",
                 true,
                 4,
                 ChannelType::Pdsch,
                 {0x7FFF, 0x7FFF, 0x7FFF, 0x7FFF},
                 make_beam_mapping(0x7FFF, 0x7FFF, 0x7FFF, 0x7FFF)},
            Case{"PDSCH with PTRS",
                 true,
                 4,
                 ChannelType::Pdsch,
                 {10, 11, 12, 13},
                 make_beam_mapping(10, 11, 12, 13)},
    };
    for (const auto &tc : cases) {
        SCOPED_TRACE(tc.label);
        const auto config = tc.bf_enabled ? make_dl_bf_config(TEST_NUM_ANTENNA_PORTS)
                                          : make_dl_test_config(TEST_NUM_ANTENNA_PORTS);

        std::vector<std::uint8_t> buffer;
        if (tc.channel == ChannelType::Pdsch) {
            const std::uint16_t pdu_bitmap =
                    (tc.label == "PDSCH with PTRS") ? std::uint16_t{1} : std::uint16_t{0};
            buffer = create_dl_tti_request_with_pdsch(PdschPduParams{
                    .rb_start = 0,
                    .rb_size = 50,
                    .start_sym_index = 0,
                    .num_symbols = 14,
                    .dmrs_ports = 0x000F,
                    .pdu_bitmap = pdu_bitmap,
                    .dig_bf_interfaces = tc.dig_bf_interfaces,
                    .beam_ids = tc.beam_ids});
        } else if (tc.channel == ChannelType::Ssb) {
            buffer = create_dl_tti_request_with_ssb(SsbPduParams{
                    .ssb_block_index = 0,
                    .ssb_offset_point_a = 0,
                    .dig_bf_interfaces = tc.dig_bf_interfaces,
                    .beam_ids = tc.beam_ids});
        } else if (tc.channel == ChannelType::Pdcch) {
            buffer = create_dl_tti_request_multi_channel(MultiChannelDlRequest{
                    .pdsch = std::nullopt,
                    .pdcch =
                            PdcchPduParams{
                                    .freq_domain_resource = {0x80, 0, 0, 0, 0, 0},
                                    .start_sym_index = 0,
                                    .duration_sym = 2,
                                    .dig_bf_interfaces = tc.dig_bf_interfaces,
                                    .beam_ids = tc.beam_ids},
                    .ssb = std::nullopt,
                    .csirs = std::nullopt});
        } else if (tc.channel == ChannelType::CsiRs) {
            buffer = create_dl_tti_request_with_csirs(CsiRsPduParams{
                    .row = 1,
                    .freq_domain = 1,
                    .sym_l0 = 6,
                    .start_rb = 0,
                    .num_of_rbs = 50,
                    .dig_bf_interfaces = tc.dig_bf_interfaces,
                    .beam_ids = tc.beam_ids});
        }

        const auto chunks_result = dl_to_chunks(buffer, config);
        ASSERT_TRUE(chunks_result.has_value()) << chunks_result.error().message();
        const auto &chunks = *chunks_result;
        for (const auto &c : chunks) {
            if (c.channel_type == tc.channel) {
                EXPECT_EQ(c.beam_mapping, tc.expected_mapping);
                break;
            }
        }
    }
}

TEST(DlBeamExtraction, SsbBeamFromBfStructNotBlockIndex) {
    const auto buffer = create_dl_tti_request_with_ssb(SsbPduParams{
            .ssb_block_index = 5,
            .ssb_offset_point_a = 0,
            .dig_bf_interfaces = 4,
            .beam_ids = {20, 21, 22, 23}});
    const auto chunks_result = dl_to_chunks(buffer, make_dl_bf_config(TEST_NUM_ANTENNA_PORTS));
    ASSERT_TRUE(chunks_result.has_value()) << chunks_result.error().message();
    const auto &chunks = *chunks_result;

    ASSERT_FALSE(chunks.empty());
    const auto &ssb = chunks.front();
    EXPECT_EQ(ssb.channel_type, ChannelType::Ssb);
    EXPECT_EQ(ssb.beam_mapping, make_beam_mapping(20, 21, 22, 23));
    EXPECT_NE(ssb.beam_mapping, make_beam_mapping(5, 5, 5, 5));
}

TEST(DlBeamExtraction, PdschCsiRsMuxBeamMappings) {
    // PDSCH beams=[10,11,12,13], CSI-RS beams=[60,61,62,63]
    const auto buffer = create_dl_tti_request_multi_channel(MultiChannelDlRequest{
            .pdsch =
                    PdschPduParams{
                            .rb_start = 0,
                            .rb_size = 50,
                            .start_sym_index = 0,
                            .num_symbols = 14,
                            .dmrs_ports = 0x000F,
                            .dig_bf_interfaces = 4,
                            .beam_ids = {10, 11, 12, 13}},
            .pdcch = std::nullopt,
            .ssb = std::nullopt,
            .csirs = CsiRsPduParams{
                    .row = 1,
                    .freq_domain = 1,
                    .sym_l0 = 6,
                    .start_rb = 0,
                    .num_of_rbs = 50,
                    .dig_bf_interfaces = 4,
                    .beam_ids = {60, 61, 62, 63}}});

    const auto chunks_result = dl_to_chunks(buffer, make_dl_bf_config(TEST_NUM_ANTENNA_PORTS));
    ASSERT_TRUE(chunks_result.has_value()) << chunks_result.error().message();
    const auto &chunks = *chunks_result;
    bool found_pdsch{};
    bool found_mux_pdsch{};
    bool found_pdsch_only_puncture{};
    bool found_mux_csirs{};
    for (const auto &c : chunks) {
        if (c.channel_type == ChannelType::Pdsch && c.beam_mapping != BeamMapping{}) {
            EXPECT_EQ(c.beam_mapping, make_beam_mapping(10, 11, 12, 13));
            found_pdsch = true;
        }
        if (c.pdsch_csi_mux_id != 0 && c.channel_type == ChannelType::CsiRs) {
            // Mux CSI-RS keeps the folded logical-port mask so the PDSCH puncture split
            // is unchanged; only flows in port_mask are serialized, so eAxC 0 emits beam 60.
            EXPECT_EQ(c.beam_mapping, make_beam_mapping(60, 61, 62, 63));
            EXPECT_EQ(c.port_mask, std::uint64_t{0x1})
                    << "Row 1 mux CSI-RS should only go to eAxC 0";
            found_mux_csirs = true;
        }
        if (c.pdsch_csi_mux_id != 0 && c.channel_type == ChannelType::Pdsch) {
            EXPECT_EQ(c.port_mask, std::uint64_t{0x1})
                    << "Row 1 mux PDSCH should pair with the CSI-RS flow";
            found_mux_pdsch = true;
        }
        if (c.pdsch_csi_mux_id == 0 && c.channel_type == ChannelType::Pdsch &&
            c.start_symbol_index == 6 && c.re_mask != aerial::oran::RE_MASK_ALL_RES) {
            EXPECT_EQ(c.port_mask, std::uint64_t{0xE})
                    << "PDSCH-only ports should carry the punctured RE mask separately";
            found_pdsch_only_puncture = true;
        }
    }
    EXPECT_TRUE(found_pdsch) << "PDSCH chunk with beams not found";
    EXPECT_TRUE(found_mux_pdsch) << "Mux PDSCH chunk not found";
    EXPECT_TRUE(found_pdsch_only_puncture) << "PDSCH-only puncture chunk not found";
    EXPECT_TRUE(found_mux_csirs) << "Mux CSI-RS chunk not found";
}

TEST(DlBeamExtraction, StandaloneCsiRsBeamPropagation) {
    // CSI-RS PDU that does NOT overlap any PDSCH (standalone path)
    const auto buffer = create_dl_tti_request_with_csirs(CsiRsPduParams{
            .row = 1,
            .freq_domain = 1,
            .sym_l0 = 6,
            .start_rb = 100,
            .num_of_rbs = 50,
            .dig_bf_interfaces = 4,
            .beam_ids = {60, 61, 62, 63}});

    const auto chunks_result = dl_to_chunks(buffer, make_dl_bf_config(TEST_NUM_ANTENNA_PORTS));
    ASSERT_TRUE(chunks_result.has_value()) << chunks_result.error().message();
    const auto &chunks = *chunks_result;
    bool found = false;
    for (const auto &c : chunks) {
        if (c.channel_type == ChannelType::CsiRs) {
            // Standalone CSI-RS reaches every digital BF interface, each with its own beam
            EXPECT_EQ(c.beam_mapping, make_beam_mapping(60, 61, 62, 63));
            EXPECT_EQ(c.port_mask, std::uint64_t{0xF})
                    << "Standalone CSI-RS must reach every digital BF interface";
            found = true;
        }
    }
    EXPECT_TRUE(found) << "Standalone CSI-RS chunk not found";
}

TEST(DlBeamExtraction, MultiPrgBeamFlattening) {
    // num_prgs=2, dig_bf_interfaces=2
    //   PRG 0: [pmi, 10, 11]   PRG 1: [pmi, 12, 13]
    //   Flattened beams: [10, 11, 12, 13]
    //   Per-antenna path (PDSCH, mask 0xF, 4 ports): make_beam_mapping(10, 11, 12, 13)
    const auto buffer = create_dl_tti_request_with_pdsch(PdschPduParams{
            .rb_start = 0,
            .rb_size = 50,
            .start_sym_index = 0,
            .num_symbols = 14,
            .dmrs_ports = 0x000F,
            .dig_bf_interfaces = 2,
            .num_prgs = 2,
            .prgs = {
                    PrgBeamConfig{.pmi_idx = 0, .beam_ids = {10, 11}},
                    PrgBeamConfig{.pmi_idx = 0, .beam_ids = {12, 13}}}});
    const auto chunks_result = dl_to_chunks(buffer, make_dl_bf_config(TEST_NUM_ANTENNA_PORTS));
    ASSERT_TRUE(chunks_result.has_value()) << chunks_result.error().message();
    const auto &chunks = *chunks_result;
    bool found = false;
    for (const auto &c : chunks) {
        if (c.channel_type == ChannelType::Pdsch) {
            EXPECT_EQ(c.beam_mapping, make_beam_mapping(10, 11, 12, 13));
            found = true;
            break;
        }
    }
    EXPECT_TRUE(found) << "PDSCH chunk not found";
}

TEST(DlBeamExtraction, BeamMappingPropagatedToSections) {
    const auto buffer = create_dl_tti_request_with_pdsch(PdschPduParams{
            .rb_start = 0,
            .rb_size = 50,
            .start_sym_index = 0,
            .num_symbols = 14,
            .dmrs_ports = 0x000F,
            .dig_bf_interfaces = 4,
            .beam_ids = {10, 11, 12, 13}});
    const auto slot_data_result =
            dl_to_slot_data(buffer, make_dl_bf_config(TEST_NUM_ANTENNA_PORTS));
    ASSERT_TRUE(slot_data_result.has_value()) << slot_data_result.error().message();
    const auto &slot_data = *slot_data_result;

    ASSERT_FALSE(slot_data.msg_infos.empty());
    auto sections = slot_data.get_sections(slot_data.msg_infos.at(0));
    ASSERT_FALSE(sections.empty());
    EXPECT_EQ(sections[0].beam_mapping, make_beam_mapping(10, 11, 12, 13));
    EXPECT_EQ(sections[0].sect_1.beamId.get(), 0U);
}

// ============================================================================
// UL Beam Extraction Tests
// ============================================================================

/// Convert UL request buffer -> slot_data (convenience)
[[nodiscard]] tl::expected<aerial::oran::CPlaneSlotData, std::error_code> ul_to_slot_data(
        const std::vector<std::uint8_t> &buffer,
        const aerial::oran::OranCPlaneConfig &config,
        const aerial::oran::PrachConfig &prach_config = {}) {
    const auto *request = aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data());
    aerial::oran::CPlaneSlotData slot_data;
    reserve_test_slot_data(slot_data);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    if (const auto ec = aerial::oran::convert_ul_tti_request_to_cplane(
                *request, body_len, config, prach_config, slot_data)) {
        return tl::unexpected(ec);
    }
    return slot_data;
}

/// Convert UL request buffer -> chunks (convenience)
[[nodiscard]] tl::expected<std::vector<aerial::oran::PrbChunk>, std::error_code> ul_to_chunks(
        const std::vector<std::uint8_t> &buffer,
        const aerial::oran::PortMaskConfig &port_config,
        const aerial::oran::PrachConfig &prach_config = {}) {
    const auto *request = aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data());
    std::vector<aerial::oran::PrbChunk> chunks;
    reserve_test_chunks(chunks);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    aerial::oran::OranCPlaneConfig config{};
    config.port_mask_config = port_config;
    if (const auto ec = aerial::oran::find_contiguous_prb_chunks_ul(
                *request, body_len, config, prach_config, chunks)) {
        return tl::unexpected(ec);
    }
    return chunks;
}

struct FreqHopRbs final {
    std::uint16_t first_rb{};
    std::uint16_t second_rb{};
};

/// Extract first two RB starts for a given channel from a chunk list
[[nodiscard]] FreqHopRbs
extract_freq_hop_rbs(std::span<const aerial::oran::PrbChunk> chunks, ChannelType channel) {
    FreqHopRbs result;
    std::size_t idx{};
    for (const auto &c : chunks) {
        if (c.channel_type != channel) {
            continue;
        }
        if (idx == 0) {
            result.first_rb = c.rb_start;
        } else {
            result.second_rb = c.rb_start;
            break;
        }
        ++idx;
    }
    return result;
}

TEST(UlBeamExtraction, GroupedPath) {
    struct Case {
        std::string_view label;
        ChannelType channel{};
        std::uint8_t num_beams{};
        BeamMapping beam_ids{};
        BeamMapping expected_mapping{};
        bool freq_hop{};
        std::size_t expected_chunks{};
        std::uint16_t num_ports{TEST_NUM_ANTENNA_PORTS};
    };
    const std::array cases = {
            Case{"PUSCH 2 beams round-robin",
                 ChannelType::Pusch,
                 2,
                 {100, 200, 0, 0},
                 make_beam_mapping(100, 200, 100, 200),
                 false,
                 1},
            Case{"PUSCH 4 beams 1:1",
                 ChannelType::Pusch,
                 4,
                 {10, 11, 12, 13},
                 make_beam_mapping(10, 11, 12, 13),
                 false,
                 1},
            Case{"PUSCH 3 beams modulo wrap",
                 ChannelType::Pusch,
                 3,
                 {10, 11, 12, 0},
                 make_beam_mapping(10, 11, 12, 10),
                 false,
                 1},
            Case{"PUSCH 1 beam broadcast",
                 ChannelType::Pusch,
                 1,
                 {42, 0, 0, 0},
                 make_beam_mapping(42, 42, 42, 42),
                 false,
                 1},
            Case{"PUCCH non-hop 4 beams",
                 ChannelType::Pucch,
                 4,
                 {50, 51, 52, 53},
                 make_beam_mapping(50, 51, 52, 53),
                 false,
                 1},
            Case{"PUCCH non-hop 1 beam broadcast",
                 ChannelType::Pucch,
                 1,
                 {70, 0, 0, 0},
                 make_beam_mapping(70, 70, 70, 70),
                 false,
                 1},
            Case{"PUCCH non-hop 2 beams round-robin",
                 ChannelType::Pucch,
                 2,
                 {50, 51, 0, 0},
                 make_beam_mapping(50, 51, 50, 51),
                 false,
                 1},
            Case{"PUCCH freq-hop same mapping",
                 ChannelType::Pucch,
                 2,
                 {50, 51, 0, 0},
                 make_beam_mapping(50, 51, 50, 51),
                 true,
                 2},
            Case{"PUCCH freq-hop 4 beams",
                 ChannelType::Pucch,
                 4,
                 {50, 51, 52, 53},
                 make_beam_mapping(50, 51, 52, 53),
                 true,
                 2},
            Case{"PUSCH 16 beams 16 ports",
                 ChannelType::Pusch,
                 16,
                 make_sequential_beam_mapping(200),
                 make_sequential_beam_mapping(200),
                 false,
                 1,
                 16},
    };
    for (const auto &tc : cases) {
        SCOPED_TRACE(tc.label);
        const auto config = make_ul_bf_config(tc.num_ports);

        std::vector<std::uint8_t> buffer;
        if (tc.channel == ChannelType::Pusch) {
            buffer = create_ul_tti_request_with_pusch_payload(PuschPduConfig{
                    .rb_start = 0,
                    .rb_size = 50,
                    .dig_bf_interfaces = tc.num_beams,
                    .beam_ids = tc.beam_ids});
        } else {
            buffer = create_ul_tti_request_with_pucch(PucchPduConfig{
                    .prb_start = 10,
                    .prb_size = 5,
                    .num_symbols = 14,
                    .freq_hop_flag = tc.freq_hop ? std::uint8_t{1} : std::uint8_t{0},
                    .second_hop_prb = tc.freq_hop ? std::uint16_t{50} : std::uint16_t{0},
                    .dig_bf_interfaces = tc.num_beams,
                    .beam_ids = tc.beam_ids});
        }

        const auto chunks_result = ul_to_chunks(buffer, config.port_mask_config);
        ASSERT_TRUE(chunks_result.has_value()) << chunks_result.error().message();
        const auto &chunks = *chunks_result;
        std::size_t matched{};
        for (const auto &c : chunks) {
            if (c.channel_type == tc.channel) {
                EXPECT_EQ(c.beam_mapping, tc.expected_mapping);
                ++matched;
            }
        }
        EXPECT_EQ(matched, tc.expected_chunks) << "Unexpected chunk count for " << tc.label;
        if (!tc.freq_hop || matched < 2) {
            continue;
        }
        const auto [first_rb, second_rb] = extract_freq_hop_rbs(chunks, tc.channel);
        EXPECT_NE(first_rb, second_rb);
    }
}

TEST(UlBeamExtraction, PrachPerAntennaPath) {
    struct Case {
        std::string_view label;
        std::uint8_t num_beams{};
        BeamMapping beam_ids{};
        BeamMapping expected_mapping{};
    };
    const std::array cases = {
            Case{"4 distinct beams", 4, {30, 31, 32, 33}, make_beam_mapping(30, 31, 32, 33)},
            Case{"1 beam broadcast", 1, {42, 0, 0, 0}, make_beam_mapping(42, 42, 42, 42)},
            Case{"2 beams wrap", 2, {10, 20, 0, 0}, make_beam_mapping(10, 20, 10, 20)},
    };
    for (const auto &tc : cases) {
        SCOPED_TRACE(tc.label);
        const auto config = make_ul_bf_config(TEST_NUM_ANTENNA_PORTS);
        const auto prach_config = create_test_prach_config(1);

        const auto buffer = create_ul_tti_request_with_prach(
                PrachPduConfig{.dig_bf_interfaces = tc.num_beams, .beam_ids = tc.beam_ids});

        const auto chunks_result = ul_to_chunks(buffer, config.port_mask_config, prach_config);
        ASSERT_TRUE(chunks_result.has_value()) << chunks_result.error().message();
        const auto &chunks = *chunks_result;
        bool found = false;
        for (const auto &c : chunks) {
            if (c.channel_type == ChannelType::Prach) {
                EXPECT_EQ(c.beam_mapping, tc.expected_mapping);
                found = true;
                break;
            }
        }
        EXPECT_TRUE(found) << "PRACH chunk not found";
    }
}

TEST(UlBeamExtraction, EdgeCases) {
    struct Case {
        std::string_view label;
        bool bf_enabled{};
        std::uint8_t dig_bf_interfaces{};
        ChannelType channel{};
        BeamMapping beam_ids{};
        BeamMapping expected_mapping{};
    };
    const std::array cases = {
            Case{"PUSCH bf disabled",
                 false,
                 4,
                 ChannelType::Pusch,
                 {10, 11, 12, 13},
                 BeamMapping{}},
            Case{"PUCCH bf disabled",
                 false,
                 4,
                 ChannelType::Pucch,
                 {50, 51, 52, 53},
                 BeamMapping{}},
            Case{"PRACH bf disabled",
                 false,
                 4,
                 ChannelType::Prach,
                 {30, 31, 32, 33},
                 BeamMapping{}},
            Case{"PUSCH dig_bf_interfaces=0",
                 true,
                 0,
                 ChannelType::Pusch,
                 {0, 0, 0, 0},
                 BeamMapping{}},
            Case{"SRS always zero", true, 0, ChannelType::Srs, {0, 0, 0, 0}, BeamMapping{}},
    };
    for (const auto &tc : cases) {
        SCOPED_TRACE(tc.label);
        const auto config = tc.bf_enabled ? make_ul_bf_config(TEST_NUM_ANTENNA_PORTS)
                                          : make_ul_test_config(TEST_NUM_ANTENNA_PORTS);
        const auto prach_config = create_test_prach_config(1);

        std::vector<std::uint8_t> buffer;
        if (tc.channel == ChannelType::Pusch) {
            buffer = create_ul_tti_request_with_pusch_payload(PuschPduConfig{
                    .rb_start = 0,
                    .rb_size = 50,
                    .dig_bf_interfaces = tc.dig_bf_interfaces,
                    .beam_ids = tc.beam_ids});
        } else if (tc.channel == ChannelType::Pucch) {
            buffer = create_ul_tti_request_with_pucch(PucchPduConfig{
                    .prb_start = 10,
                    .prb_size = 5,
                    .num_symbols = 14,
                    .dig_bf_interfaces = tc.dig_bf_interfaces,
                    .beam_ids = tc.beam_ids});
        } else if (tc.channel == ChannelType::Prach) {
            buffer = create_ul_tti_request_with_prach(PrachPduConfig{
                    .dig_bf_interfaces = tc.dig_bf_interfaces, .beam_ids = tc.beam_ids});
        } else if (tc.channel == ChannelType::Srs) {
            auto srs_pdu = create_srs_pdu(SrsPduConfig{.bwp_start = 0, .num_symbols_idx = 0});
            buffer = create_ul_tti_request_mixed(MixedPduRequestConfig{
                    .pusch_pdus = {}, .pucch_pdus = {}, .srs_pdus = {srs_pdu}, .prach_pdus = {}});
        }

        const auto chunks_result = ul_to_chunks(buffer, config.port_mask_config, prach_config);
        ASSERT_TRUE(chunks_result.has_value()) << chunks_result.error().message();
        const auto &chunks = *chunks_result;
        for (const auto &c : chunks) {
            if (c.channel_type == tc.channel) {
                EXPECT_EQ(c.beam_mapping, tc.expected_mapping);
                break;
            }
        }
    }
}

TEST(UlBeamExtraction, PortMaskAllPortsSentinelBeamResolution) {
    // PUSCH PDU with beams [100, 200], bf_enabled=true, num_antenna_ports=4
    const auto buffer = create_ul_tti_request_with_pusch_payload(PuschPduConfig{
            .rb_start = 0, .rb_size = 50, .dig_bf_interfaces = 2, .beam_ids = {100, 200, 0, 0}});

    const auto config = make_ul_bf_config(TEST_NUM_ANTENNA_PORTS);
    const auto chunks_result = ul_to_chunks(buffer, config.port_mask_config);
    ASSERT_TRUE(chunks_result.has_value()) << chunks_result.error().message();
    const auto &chunks = *chunks_result;

    ASSERT_FALSE(chunks.empty());
    // Round-robin: p0=100, p1=200, p2=100, p3=200
    EXPECT_EQ(chunks.front().beam_mapping, make_beam_mapping(100, 200, 100, 200));
}

TEST(UlBeamExtraction, PrachBeamMappingInSection) {
    const auto buffer = create_ul_tti_request_with_prach(
            PrachPduConfig{.dig_bf_interfaces = 4, .beam_ids = {30, 31, 32, 33}});

    const auto config = make_ul_bf_config(TEST_NUM_ANTENNA_PORTS);
    const auto prach_config = create_test_prach_config(1);
    const auto slot_data_result = ul_to_slot_data(buffer, config, prach_config);
    ASSERT_TRUE(slot_data_result.has_value()) << slot_data_result.error().message();
    const auto &slot_data = *slot_data_result;

    bool found = false;
    for (const auto &msg : slot_data.msg_infos) {
        if (msg.channel_type == ChannelType::Prach) {
            auto sections = slot_data.get_sections(msg);
            ASSERT_FALSE(sections.empty());
            EXPECT_EQ(sections[0].beam_mapping, make_beam_mapping(30, 31, 32, 33));
            EXPECT_EQ(sections[0].sect_3.beamId.get(), 0U);
            found = true;
            break;
        }
    }
    EXPECT_TRUE(found) << "PRACH section not found";
}

TEST(UlBeamExtraction, PuschBeamMappingInSection) {
    const auto buffer = create_ul_tti_request_with_pusch_payload(PuschPduConfig{
            .rb_start = 0, .rb_size = 50, .dig_bf_interfaces = 2, .beam_ids = {100, 200, 0, 0}});

    const auto config = make_ul_bf_config(TEST_NUM_ANTENNA_PORTS);
    const auto slot_data_result = ul_to_slot_data(buffer, config);
    ASSERT_TRUE(slot_data_result.has_value()) << slot_data_result.error().message();
    const auto &slot_data = *slot_data_result;

    ASSERT_FALSE(slot_data.msg_infos.empty());
    auto sections = slot_data.get_sections(slot_data.msg_infos.at(0));
    ASSERT_FALSE(sections.empty());
    EXPECT_EQ(sections[0].beam_mapping, make_beam_mapping(100, 200, 100, 200));
    EXPECT_EQ(sections[0].sect_1.beamId.get(), 0U);
}

// ============================================================================
// Sort/Merge Tests
// ============================================================================

TEST(BeamMappingSortMerge, SortOrder) {
    struct Case {
        std::string_view label;
        BeamMapping mapping_a{};
        BeamMapping mapping_b{};
        bool a_less_than_b{};
    };
    const std::array cases = {
            Case{"different mappings sorted",
                 make_beam_mapping(1, 2, 3, 4),
                 make_beam_mapping(5, 6, 7, 8),
                 true},
            Case{"equal mappings",
                 make_beam_mapping(1, 2, 3, 4),
                 make_beam_mapping(1, 2, 3, 4),
                 false},
            Case{"zero vs populated", BeamMapping{}, make_beam_mapping(1, 0, 0, 0), true},
    };
    for (const auto &tc : cases) {
        SCOPED_TRACE(tc.label);
        const aerial::oran::PrbChunk a{.beam_mapping = tc.mapping_a};
        const aerial::oran::PrbChunk b{.beam_mapping = tc.mapping_b};
        EXPECT_EQ(a < b, tc.a_less_than_b);
    }
}

TEST(BeamMappingSortMerge, MergeBehavior) {
    struct Case {
        std::string_view label;
        BeamMapping beams_a{};
        BeamMapping beams_b{};
        std::uint16_t rb_start_a{};
        std::uint16_t rb_size_a{};
        std::uint16_t rb_start_b{};
        std::uint16_t rb_size_b{};
        std::size_t expected_section_count{};
    };
    const std::array cases = {
            Case{"same beams merge", {10, 11, 12, 13}, {10, 11, 12, 13}, 0, 50, 50, 50, 1},
            Case{"different beams no merge", {10, 11, 12, 13}, {20, 21, 22, 23}, 0, 50, 50, 50, 2},
            Case{"same beams non-adjacent", {10, 11, 12, 13}, {10, 11, 12, 13}, 0, 50, 100, 50, 2},
    };
    for (const auto &tc : cases) {
        SCOPED_TRACE(tc.label);

        // Build two PDSCH PDUs in one DL_TTI_REQ by serializing manually
        const auto buf_a = create_dl_tti_request_with_pdsch(PdschPduParams{
                .rb_start = tc.rb_start_a,
                .rb_size = tc.rb_size_a,
                .start_sym_index = 0,
                .num_symbols = 14,
                .dig_bf_interfaces = 4,
                .beam_ids = tc.beams_a});

        const auto buf_b = create_dl_tti_request_with_pdsch(PdschPduParams{
                .rb_start = tc.rb_start_b,
                .rb_size = tc.rb_size_b,
                .start_sym_index = 0,
                .num_symbols = 14,
                .dig_bf_interfaces = 4,
                .beam_ids = tc.beams_b});

        // Combine into a single request with 2 PDUs
        constexpr std::size_t HEADER_SIZE = sizeof(scf_fapi_dl_tti_req_t);
        gsl_Expects(buf_a.size() >= HEADER_SIZE);
        gsl_Expects(buf_b.size() >= HEADER_SIZE);
        const std::size_t pdu_a_size = buf_a.size() - HEADER_SIZE;
        const std::size_t pdu_b_size = buf_b.size() - HEADER_SIZE;
        std::vector<std::uint8_t> combined(HEADER_SIZE + pdu_a_size + pdu_b_size, 0);

        auto *req = aerial::casts::assume_cast<scf_fapi_dl_tti_req_t>(combined.data());
        gsl_Expects(req != nullptr);
        req->sfn = 100;
        req->slot = 5;
        req->num_pdus = 2;
        req->ngroup = 0;
        const auto dest = std::span{combined}.subspan(HEADER_SIZE);
        std::copy_n(std::span{buf_a}.subspan(HEADER_SIZE).data(), pdu_a_size, dest.data());
        std::copy_n(
                std::span{buf_b}.subspan(HEADER_SIZE).data(),
                pdu_b_size,
                dest.subspan(pdu_a_size).data());

        const auto slot_data_result =
                dl_to_slot_data(combined, make_dl_bf_config(TEST_NUM_ANTENNA_PORTS));
        ASSERT_TRUE(slot_data_result.has_value()) << slot_data_result.error().message();
        const auto &slot_data = *slot_data_result;

        // Count PDSCH sections across all messages
        std::size_t pdsch_section_count{};
        for (const auto &msg : slot_data.msg_infos) {
            auto sections = slot_data.get_sections(msg);
            for (const auto &s : sections) {
                // All sections in DL are PDSCH for this test
                (void)s;
                ++pdsch_section_count;
            }
        }
        EXPECT_EQ(pdsch_section_count, tc.expected_section_count);
    }
}

// NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers,cppcoreguidelines-pro-type-union-access)

} // namespace

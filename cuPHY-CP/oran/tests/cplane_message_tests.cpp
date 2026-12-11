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
#include <bit>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <span>
#include <string_view>
#include <system_error>
#include <tuple>
#include <utility>
#include <vector>

#include <aerial-fh-driver/oran.hpp>

#include <gtest/gtest.h>
#include <tl/expected.hpp>

#include "cplane_test_helpers.hpp"
#include "oran/bfw_utils.hpp"
#include "oran/cplane_message.hpp"
#include "oran/cplane_types.hpp"
#include "oran/cplane_utils.hpp"
#include "oran/modcomp_utils.hpp"
#include "oran/oran_buf.hpp"
#include "oran/oran_errors.hpp"
#include "oran/ulpi_ext_utils.hpp"
#include "oran/vec_buf.hpp"

namespace {

using aerial::oran::ChannelType;
using aerial::oran::CompressionMethod;
using aerial::oran::configure_ulpi_ext_headers;
using aerial::oran::DynamicBfwSourceMode;
using aerial::oran::encode_ud_comp_hdr;
using aerial::oran::make_error_code;
using aerial::oran::OranErrc;
using aerial::oran::padded_extension_bytes;
using aerial::oran::populate_se10;
using aerial::oran::populate_se24;
using aerial::oran::se24_unpadded_bytes;
using aerial::oran::SectionExtMask;
using aerial::oran::ULPI_UDCOMP_IQ_WIDTH;
using aerial::oran::UlpiExt24Config;
using aerial::oran::UlpiLayerTable;
using aerial::oran::test::create_basic_cplane_msg;
using aerial::oran::test::create_cplane_msg_with_extensions;
using aerial::oran::test::TestContext;

// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers,cppcoreguidelines-pro-type-union-access)

[[nodiscard]] UlpiLayerTable make_ulpi_test_layers(const std::uint8_t num_layers) {
    UlpiLayerTable table{};
    table.num_layers = num_layers;
    for (std::uint8_t i = 0; i < num_layers; ++i) {
        table.layers.at(i).ue_id = static_cast<std::uint16_t>(0x10U + i);
        table.layers.at(i).port_list_index = static_cast<std::uint8_t>(i + 1U);
        table.layers.at(i).dmrs_port_number = i;
    }
    return table;
}

[[nodiscard]] bool attach_ulpi_test_extensions(
        aerial::oran::OranCPlaneSectionInfo &section, const UlpiLayerTable &layers) {
    const bool has_se10 = layers.num_layers >= 2U;
    configure_ulpi_ext_headers(section.ext10_hdr, section.ext24_hdr, has_se10);
    if (has_se10) {
        if (!populate_se10(section.ext10_wire, layers).has_value()) {
            return false;
        }
        section.ext_mask |= SectionExtMask::Ext10;
    }
    const UlpiExt24Config dmrs{
            .dmrs_symbol_mask = 0x0008,
            .scrambling = 0x1234,
            .nscid = 0,
            .first_prb = 0,
            .last_prb = 49};
    if (!populate_se24(section.ext24_wire, layers, dmrs).has_value()) {
        return false;
    }
    section.ext_mask |= SectionExtMask::Ext24;
    return true;
}

[[nodiscard]] aerial::oran::CPlaneSlotData
make_ulpi_st5_slot(const std::uint8_t num_layers, const std::uint8_t num_sections = 1) {
    aerial::oran::CPlaneSlotData slot_data;
    const auto layers = make_ulpi_test_layers(num_layers);
    const bool has_se10 = num_layers >= 2U;

    for (std::uint8_t i = 0; i < num_sections; ++i) {
        aerial::oran::OranCPlaneSectionInfo section{};
        auto &sect = section.sect_5;
        sect.sectionId = static_cast<std::uint16_t>(3072U + i);
        sect.rb = 0;
        sect.symInc = 0;
        sect.startPrbc = 0;
        sect.numPrbc = 50;
        sect.reMask = 0xFFF;
        sect.numSymbol = 14;
        sect.ef = 1;
        sect.ueId = layers.layers.at(0).ue_id;
        EXPECT_TRUE(attach_ulpi_test_extensions(section, layers))
                << "failed to populate ULPI-A SE10/SE24 for " << static_cast<int>(num_layers)
                << " layers";
        slot_data.sections.push_back(section);
    }

    aerial::oran::OranCPlaneMsgInfo info{};
    auto &hdr = info.section_common_hdr.sect_5_common_hdr;
    auto &radio = hdr.radioAppHdr;
    radio.filterIndex = 0;
    radio.frameId = 42;
    radio.subframeId = 5;
    radio.slotId = 3;
    radio.startSymbolId = 2;
    radio.numberOfSections = num_sections;
    radio.sectionType = ORAN_CMSG_SECTION_TYPE_5;
    radio.payloadVersion = 1;
    radio.dataDirection = DIRECTION_UPLINK;
    hdr.udCompHdr = encode_ud_comp_hdr(ULPI_UDCOMP_IQ_WIDTH, CompressionMethod::BlockFloatingPoint);
    hdr.reserved = 0;

    info.data_direction = DIRECTION_UPLINK;
    info.channel_type = ChannelType::PuschUlpi;
    info.section_ext_mask =
            has_se10 ? (SectionExtMask::Ext10 | SectionExtMask::Ext24) : SectionExtMask::Ext24;
    info.num_sections = num_sections;
    info.section_pool_offset = 0;
    info.tx_window_start = 1000000ULL;
    info.port_mask = 1;
    slot_data.msg_infos.push_back(info);
    return slot_data;
}

[[nodiscard]] std::size_t st5_section_offset() {
    return sizeof(aerial::oran::PacketHeaderTemplate) +
           aerial::oran::get_cmsg_common_hdr_size(ORAN_CMSG_SECTION_TYPE_5).value();
}

[[nodiscard]] std::size_t st5_first_ext_offset() {
    return st5_section_offset() +
           aerial::oran::get_cmsg_section_size(ORAN_CMSG_SECTION_TYPE_5).value();
}

// Basic functionality tests
TEST(CPlaneMessage, PrepareBasicMessage) {
    TestContext ctx;
    constexpr std::uint16_t TEST_MTU = 1500;

    // Create basic message with single section
    auto slot_data = create_basic_cplane_msg();
    auto &msg_info = slot_data.msg_infos.at(0);
    auto sections = slot_data.get_sections_mut(msg_info);

    // Prepare the message
    const auto result = aerial::oran::prepare_cplane_message(
            msg_info,
            sections,
            ctx.flow,
            ctx.peer,
            std::span<aerial::oran::VecBuf>{ctx.test_buffers},
            TEST_MTU);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    const auto packet_count = *result;

    // Should create exactly one packet
    EXPECT_EQ(packet_count, 1);

    // Verify buffer was used
    EXPECT_GT(ctx.test_buffers[0].size(), 0);

    // Verify packet structure
    const auto *data =
            aerial::oran::data_as<aerial::oran::PacketHeaderTemplate>(ctx.test_buffers[0]);
    EXPECT_EQ(data->ecpri.ecpriMessage, ECPRI_MSG_TYPE_RTC);

    // Verify sequence ID was set
    EXPECT_EQ(data->ecpri.ecpriSeqid, 1); // First downlink packet

    // Verify eCPRI payload length is set correctly (stored in big endian)
    const auto expected_payload_len = static_cast<std::uint16_t>(
            ctx.test_buffers[0].size() - sizeof(aerial::oran::PacketHeaderTemplate) + 4);
    EXPECT_EQ(aerial::oran::cpu_to_be_16(expected_payload_len), data->ecpri.ecpriPayload);

    // Verify C-plane radio app header content
    const auto *radio_hdr = aerial::oran::data_at_offset<oran_cmsg_radio_app_hdr>(
            ctx.test_buffers[0], sizeof(aerial::oran::PacketHeaderTemplate));
    EXPECT_EQ(radio_hdr->frameId, 42);
    EXPECT_EQ(radio_hdr->subframeId.get(), 5U);
    EXPECT_EQ(radio_hdr->slotId.get(), 3U);
    EXPECT_EQ(radio_hdr->startSymbolId.get(), 2U);
    EXPECT_EQ(radio_hdr->numberOfSections, 1);
    EXPECT_EQ(radio_hdr->sectionType, ORAN_CMSG_SECTION_TYPE_1);
    EXPECT_EQ(radio_hdr->dataDirection.get(), static_cast<std::uint8_t>(DIRECTION_DOWNLINK));

    // Verify section content
    const std::size_t section_offset =
            sizeof(aerial::oran::PacketHeaderTemplate) +
            aerial::oran::get_cmsg_common_hdr_size(ORAN_CMSG_SECTION_TYPE_1).value();
    const auto *section =
            aerial::oran::data_at_offset<oran_cmsg_sect1>(ctx.test_buffers[0], section_offset);
    EXPECT_EQ(section->sectionId.get(), 1U);
    EXPECT_EQ(section->startPrbc.get(), 0U);
    EXPECT_EQ(section->numPrbc.get(), 10U);
    EXPECT_EQ(section->beamId.get(), 0U);
}

TEST(CPlaneMessage, PrepareUplinkMessage) {
    TestContext ctx;
    constexpr std::uint16_t TEST_MTU = 1500;

    // Create uplink message
    auto slot_data = create_basic_cplane_msg(ORAN_CMSG_SECTION_TYPE_1, 1, false, DIRECTION_UPLINK);
    auto &msg_info = slot_data.msg_infos.at(0);
    auto sections = slot_data.get_sections_mut(msg_info);

    // Prepare the message
    const auto result = aerial::oran::prepare_cplane_message(
            msg_info,
            sections,
            ctx.flow,
            ctx.peer,
            std::span<aerial::oran::VecBuf>{ctx.test_buffers},
            TEST_MTU);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    const auto packet_count = *result;

    EXPECT_EQ(packet_count, 1);

    // Verify uplink sequence ID was used
    const auto *data =
            aerial::oran::data_as<aerial::oran::PacketHeaderTemplate>(ctx.test_buffers[0]);
    EXPECT_EQ(data->ecpri.ecpriSeqid, 1); // First uplink packet

    // Verify direction in radio header
    const auto *radio_hdr = aerial::oran::data_at_offset<oran_cmsg_radio_app_hdr>(
            ctx.test_buffers[0], sizeof(aerial::oran::PacketHeaderTemplate));
    EXPECT_EQ(radio_hdr->dataDirection.get(), static_cast<std::uint8_t>(DIRECTION_UPLINK));
}

TEST(CPlaneMessage, PrepareMultipleSections) {
    TestContext ctx;
    constexpr std::uint16_t TEST_MTU = 1500;

    // Create message with multiple sections
    auto slot_data = create_basic_cplane_msg(ORAN_CMSG_SECTION_TYPE_1, 5);
    auto &msg_info = slot_data.msg_infos.at(0);
    auto sections = slot_data.get_sections_mut(msg_info);

    const auto result = aerial::oran::prepare_cplane_message(
            msg_info,
            sections,
            ctx.flow,
            ctx.peer,
            std::span<aerial::oran::VecBuf>{ctx.test_buffers},
            TEST_MTU);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    const auto packet_count = *result;

    // Should fit in one packet for normal MTU
    EXPECT_EQ(packet_count, 1);
    EXPECT_GT(ctx.test_buffers[0].size(), 0);

    // Verify all 5 sections are present
    const auto *radio_hdr = aerial::oran::data_at_offset<oran_cmsg_radio_app_hdr>(
            ctx.test_buffers[0], sizeof(aerial::oran::PacketHeaderTemplate));
    EXPECT_EQ(radio_hdr->numberOfSections, 5);

    // Verify first and last sections
    const std::size_t first_section_offset =
            sizeof(aerial::oran::PacketHeaderTemplate) +
            aerial::oran::get_cmsg_common_hdr_size(ORAN_CMSG_SECTION_TYPE_1).value();
    const auto *first_section = aerial::oran::data_at_offset<oran_cmsg_sect1>(
            ctx.test_buffers[0], first_section_offset);
    EXPECT_EQ(first_section->sectionId.get(), 1U);
    EXPECT_EQ(first_section->startPrbc.get(), 0U);

    const std::size_t last_section_offset = first_section_offset + 4 * sizeof(oran_cmsg_sect1);
    const auto *last_section =
            aerial::oran::data_at_offset<oran_cmsg_sect1>(ctx.test_buffers[0], last_section_offset);
    EXPECT_EQ(last_section->sectionId.get(), 5U);
    EXPECT_EQ(last_section->startPrbc.get(), 40U); // 4 * 10
}

TEST(CPlaneMessage, PrepareMessageWithExtensions) {
    TestContext ctx;
    constexpr std::uint16_t TEST_MTU = 1500;

    // Create message with section extensions
    auto slot_data = create_cplane_msg_with_extensions();
    auto &msg_info = slot_data.msg_infos.at(0);
    auto sections = slot_data.get_sections_mut(msg_info);

    const auto result = aerial::oran::prepare_cplane_message(
            msg_info,
            sections,
            ctx.flow,
            ctx.peer,
            std::span<aerial::oran::VecBuf>{ctx.test_buffers},
            TEST_MTU);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    const auto packet_count = *result;

    EXPECT_EQ(packet_count, 1);
    EXPECT_GT(ctx.test_buffers[0].size(), 0);

    // Verify extensions were included in packet size (ext5 on second section)
    const std::size_t expected_min_size =
            sizeof(aerial::oran::PacketHeaderTemplate) +
            aerial::oran::get_cmsg_common_hdr_size(ORAN_CMSG_SECTION_TYPE_1).value() +
            static_cast<std::size_t>(2) *
                    aerial::oran::get_cmsg_section_size(ORAN_CMSG_SECTION_TYPE_1).value() +
            sizeof(oran_cmsg_ext_hdr) + aerial::oran::ModCompExt5Wire::SIZE;

    EXPECT_GE(ctx.test_buffers[0].size(), expected_min_size);

    // Verify second section has extension flag set (ext5 is on section[1])
    const std::size_t section1_offset =
            sizeof(aerial::oran::PacketHeaderTemplate) +
            aerial::oran::get_cmsg_common_hdr_size(ORAN_CMSG_SECTION_TYPE_1).value() +
            aerial::oran::get_cmsg_section_size(ORAN_CMSG_SECTION_TYPE_1).value();
    const auto *section =
            aerial::oran::data_at_offset<oran_cmsg_sect1>(ctx.test_buffers[0], section1_offset);
    EXPECT_EQ(section->ef.get(), 1U);

    // Verify extension type 5 header is present after second section
    const std::size_t ext5_offset = section1_offset + sizeof(oran_cmsg_sect1);
    const auto *ext5_hdr =
            aerial::oran::data_at_offset<oran_cmsg_ext_hdr>(ctx.test_buffers[0], ext5_offset);
    EXPECT_EQ(ext5_hdr->extType.get(), static_cast<std::uint8_t>(ORAN_CMSG_SECTION_EXT_TYPE_5));
}

TEST(CPlaneMessage, FragmentationSmallMTU) {
    TestContext ctx;

    // Create message with multiple sections
    auto slot_data = create_basic_cplane_msg(ORAN_CMSG_SECTION_TYPE_1, 10);
    auto &msg_info = slot_data.msg_infos.at(0);
    auto sections = slot_data.get_sections_mut(msg_info);

    // Use very small MTU to force fragmentation
    constexpr std::uint16_t SMALL_MTU = 80;

    const auto result = aerial::oran::prepare_cplane_message(
            msg_info,
            sections,
            ctx.flow,
            ctx.peer,
            std::span<aerial::oran::VecBuf>{ctx.test_buffers},
            SMALL_MTU);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    const auto packet_count = *result;

    // Should create multiple packets
    EXPECT_GT(packet_count, 1);

    // Verify all used packets have data and respect MTU
    std::uint8_t total_sections = 0;
    for (std::uint16_t i = 0; i < packet_count; ++i) {
        EXPECT_GT(ctx.test_buffers.at(i).size(), 0);
        EXPECT_LE(ctx.test_buffers.at(i).size(), SMALL_MTU);

        // Count sections in this packet
        const auto *radio_hdr = aerial::oran::data_at_offset<oran_cmsg_radio_app_hdr>(
                ctx.test_buffers.at(i), sizeof(aerial::oran::PacketHeaderTemplate));
        total_sections += radio_hdr->numberOfSections;
    }

    // All sections should be accounted for
    EXPECT_EQ(total_sections, 10);
}

TEST(CPlaneMessage, TimestampHandlingTableDriven) {
    enum class BfwSectionState : std::uint8_t {
        None,
        StaticBfw,
        DisableBfws,
    };

    struct TestCase final {
        std::string_view description;
        std::uint64_t initial_regular_last{};
        std::uint64_t initial_bfw_last{};
        std::uint64_t tx_window_start{};
        std::uint64_t tx_window_bfw_start{};
        bool carries_bfw_payload{};
        BfwSectionState section_state{BfwSectionState::None};
        std::uint64_t expected_packet_timestamp{};
        std::uint64_t expected_regular_last{};
        std::uint64_t expected_bfw_last{};
    };

    static constexpr std::array TEST_CASES = {
            TestCase{
                    "regular_first_message_stamps_requested_time",
                    0,
                    0,
                    2'000'000,
                    0,
                    false,
                    BfwSectionState::None,
                    2'000'000,
                    2'000'000,
                    0},
            TestCase{
                    "regular_equal_timestamp_still_stamps_packet",
                    2'000'000,
                    900'000,
                    2'000'000,
                    0,
                    false,
                    BfwSectionState::None,
                    2'000'000,
                    2'000'000,
                    900'000},
            TestCase{
                    "regular_older_timestamp_clamps_to_regular_last",
                    2'000'000,
                    900'000,
                    1'999'000,
                    0,
                    false,
                    BfwSectionState::None,
                    2'000'000,
                    2'000'000,
                    900'000},
            TestCase{
                    "regular_newer_timestamp_advances_regular_last",
                    2'000'000,
                    900'000,
                    2'005'000,
                    0,
                    false,
                    BfwSectionState::None,
                    2'005'000,
                    2'005'000,
                    900'000},
            TestCase{
                    "message_flag_without_ext11_uses_regular_window",
                    0,
                    900'000,
                    2'000'000,
                    1'000'000,
                    true,
                    BfwSectionState::None,
                    2'000'000,
                    2'000'000,
                    900'000},
            TestCase{
                    "ext11_bfw_payload_uses_bfw_window",
                    2'000'000,
                    0,
                    2'000'000,
                    1'000'000,
                    true,
                    BfwSectionState::StaticBfw,
                    1'000'000,
                    2'000'000,
                    1'000'000},
            TestCase{
                    "bfw_payload_falls_back_without_bfw_window",
                    2'000'000,
                    0,
                    2'100'000,
                    0,
                    true,
                    BfwSectionState::StaticBfw,
                    2'100'000,
                    2'000'000,
                    2'100'000},
            TestCase{
                    "disable_bfws_ext11_uses_regular_window",
                    0,
                    900'000,
                    2'000'000,
                    1'000'000,
                    true,
                    BfwSectionState::DisableBfws,
                    2'000'000,
                    2'000'000,
                    900'000},
            TestCase{
                    "bfw_window_regression_clamps_to_bfw_last",
                    2'000'000,
                    1'500'000,
                    2'000'000,
                    1'000'000,
                    true,
                    BfwSectionState::StaticBfw,
                    1'500'000,
                    2'000'000,
                    1'500'000},
            TestCase{
                    "bfw_equal_timestamp_still_stamps_packet",
                    2'000'000,
                    1'500'000,
                    2'000'000,
                    1'500'000,
                    true,
                    BfwSectionState::StaticBfw,
                    1'500'000,
                    2'000'000,
                    1'500'000},
    };

    for (const auto &tc : TEST_CASES) {
        SCOPED_TRACE(tc.description);

        TestContext ctx;
        ctx.peer.get_last_dl_timestamp() = tc.initial_regular_last;
        ctx.peer.get_last_dl_bfw_timestamp() = tc.initial_bfw_last;
        auto slot_data = create_basic_cplane_msg();
        auto &msg_info = slot_data.msg_infos.at(0);
        auto sections = slot_data.get_sections_mut(msg_info);

        msg_info.tx_window_start = tc.tx_window_start;
        msg_info.tx_window_bfw_start = tc.tx_window_bfw_start;
        msg_info.carries_bfw_payload = tc.carries_bfw_payload;

        std::array<std::uint8_t, 16> static_bfw{};
        if (tc.section_state != BfwSectionState::None) {
            auto &section = sections[0];
            section.sect_1.ef = 1;
            section.sect_1.numPrbc = 1;
            section.sect_1.beamId = 0x7FFF;
            section.ext_mask |= aerial::oran::SectionExtMask::Ext11;
            msg_info.section_ext_mask = aerial::oran::SectionExtMask::Ext11;

            if (tc.section_state == BfwSectionState::StaticBfw) {
                static_bfw.fill(0x42);
                const auto bfw_iq_size = static_cast<std::uint16_t>(static_bfw.size());
                ASSERT_FALSE(section.ext11_wire.populate_static(1, 1, 9, bfw_iq_size));
                section.bfw_port_info.at(0).bfw_iq = static_bfw.data();
                section.bfw_port_info.at(0).bfw_iq_size = bfw_iq_size;
                section.bfw_port_info.at(0).bundle_beam_id = 0;
                section.bfw_port_info.at(0).disable_bfws = false;
            } else {
                section.ext11_wire.populate_dynamic(1, 1, 9, 1, 1, 0);
                section.bfw_port_info.at(0).bundle_beam_id = 0;
                section.bfw_port_info.at(0).disable_bfws = true;
            }
        }

        const auto result = aerial::oran::prepare_cplane_message(
                msg_info,
                sections,
                ctx.flow,
                ctx.peer,
                std::span<aerial::oran::VecBuf>{ctx.test_buffers},
                1500);

        ASSERT_TRUE(result.has_value()) << result.error().message();
        ASSERT_EQ(*result, 1U);
        EXPECT_TRUE(ctx.test_buffers.front().has_timestamp());
        EXPECT_EQ(ctx.test_buffers.front().get_timestamp(), tc.expected_packet_timestamp);
        EXPECT_EQ(ctx.peer.get_last_dl_timestamp(), tc.expected_regular_last);
        EXPECT_EQ(ctx.peer.get_last_dl_bfw_timestamp(), tc.expected_bfw_last);
    }
}

TEST(CPlaneMessage, TimestampRegularAndBfwGuardsIndependentSequence) {
    struct Step final {
        std::string_view description;
        std::uint64_t tx_window_start{};
        std::uint64_t tx_window_bfw_start{};
        bool carries_bfw_payload{};
        std::uint64_t expected_packet_timestamp{};
        std::uint64_t expected_regular_last{};
        std::uint64_t expected_bfw_last{};
    };

    const auto add_static_bfw_payload = [](aerial::oran::OranCPlaneMsgInfo &msg_info,
                                           std::span<aerial::oran::OranCPlaneSectionInfo> sections,
                                           std::array<std::uint8_t, 16> &static_bfw) {
        auto &section = sections[0];
        section.sect_1.ef = 1;
        section.sect_1.numPrbc = 1;
        section.sect_1.beamId = 0x7FFF;
        section.ext_mask |= aerial::oran::SectionExtMask::Ext11;
        msg_info.section_ext_mask = aerial::oran::SectionExtMask::Ext11;
        static_bfw.fill(0x42);
        const auto bfw_iq_size = static_cast<std::uint16_t>(static_bfw.size());
        ASSERT_FALSE(section.ext11_wire.populate_static(1, 1, 9, bfw_iq_size));
        section.bfw_port_info.at(0).bfw_iq = static_bfw.data();
        section.bfw_port_info.at(0).bfw_iq_size = bfw_iq_size;
        section.bfw_port_info.at(0).bundle_beam_id = 0;
        section.bfw_port_info.at(0).disable_bfws = false;
    };

    const auto run_sequence = [&](std::string_view description, std::span<const Step> steps) {
        SCOPED_TRACE(description);

        TestContext ctx;
        for (const auto &step : steps) {
            SCOPED_TRACE(step.description);

            auto slot_data = create_basic_cplane_msg();
            auto &msg_info = slot_data.msg_infos.at(0);
            auto sections = slot_data.get_sections_mut(msg_info);

            msg_info.tx_window_start = step.tx_window_start;
            msg_info.tx_window_bfw_start = step.tx_window_bfw_start;
            msg_info.carries_bfw_payload = step.carries_bfw_payload;

            std::array<std::uint8_t, 16> static_bfw{};
            if (step.carries_bfw_payload) {
                add_static_bfw_payload(msg_info, sections, static_bfw);
            }

            const auto result = aerial::oran::prepare_cplane_message(
                    msg_info,
                    sections,
                    ctx.flow,
                    ctx.peer,
                    std::span<aerial::oran::VecBuf>{ctx.test_buffers},
                    1500);

            ASSERT_TRUE(result.has_value()) << result.error().message();
            ASSERT_EQ(*result, 1U);
            EXPECT_TRUE(ctx.test_buffers.front().has_timestamp());
            EXPECT_EQ(ctx.test_buffers.front().get_timestamp(), step.expected_packet_timestamp);
            EXPECT_EQ(ctx.peer.get_last_dl_timestamp(), step.expected_regular_last);
            EXPECT_EQ(ctx.peer.get_last_dl_bfw_timestamp(), step.expected_bfw_last);
            ctx.test_buffers.front().set_size(0);
            ctx.test_buffers.front().clear_flags();
        }
    };

    const std::array bfw_then_regular = {
            Step{.description = "bfw_sets_bfw_guard",
                 .tx_window_start = 1'000'000,
                 .tx_window_bfw_start = 3'000'000,
                 .carries_bfw_payload = true,
                 .expected_packet_timestamp = 3'000'000,
                 .expected_regular_last = 0,
                 .expected_bfw_last = 3'000'000},
            Step{.description = "regular_is_not_clamped_by_bfw_guard",
                 .tx_window_start = 2'000'000,
                 .tx_window_bfw_start = 0,
                 .carries_bfw_payload = false,
                 .expected_packet_timestamp = 2'000'000,
                 .expected_regular_last = 2'000'000,
                 .expected_bfw_last = 3'000'000},
    };
    run_sequence("bfw_then_regular", bfw_then_regular);

    const std::array regular_then_bfw = {
            Step{.description = "regular_sets_regular_guard",
                 .tx_window_start = 4'000'000,
                 .tx_window_bfw_start = 0,
                 .carries_bfw_payload = false,
                 .expected_packet_timestamp = 4'000'000,
                 .expected_regular_last = 4'000'000,
                 .expected_bfw_last = 0},
            Step{.description = "bfw_is_not_clamped_by_regular_guard",
                 .tx_window_start = 4'000'000,
                 .tx_window_bfw_start = 3'000'000,
                 .carries_bfw_payload = true,
                 .expected_packet_timestamp = 3'000'000,
                 .expected_regular_last = 4'000'000,
                 .expected_bfw_last = 3'000'000},
            Step{.description = "bfw_equality_still_stamps",
                 .tx_window_start = 5'000'000,
                 .tx_window_bfw_start = 3'000'000,
                 .carries_bfw_payload = true,
                 .expected_packet_timestamp = 3'000'000,
                 .expected_regular_last = 4'000'000,
                 .expected_bfw_last = 3'000'000},
    };
    run_sequence("regular_then_bfw", regular_then_bfw);
}

TEST(CPlaneMessage, TimestampUlRegularAndBfwGuardsIndependentSequence) {
    struct Step final {
        std::string_view description;
        std::uint64_t tx_window_start{};
        std::uint64_t tx_window_bfw_start{};
        bool carries_bfw_payload{};
        std::uint64_t expected_packet_timestamp{};
        std::uint64_t expected_ul_regular_last{};
        std::uint64_t expected_ul_bfw_last{};
    };

    static constexpr std::array STEPS = {
            Step{.description = "ul_bfw_sets_bfw_guard",
                 .tx_window_start = 1'000'000,
                 .tx_window_bfw_start = 3'000'000,
                 .carries_bfw_payload = true,
                 .expected_packet_timestamp = 3'000'000,
                 .expected_ul_regular_last = 0,
                 .expected_ul_bfw_last = 3'000'000},
            Step{.description = "ul_regular_is_not_clamped_by_bfw_guard",
                 .tx_window_start = 2'000'000,
                 .tx_window_bfw_start = 0,
                 .carries_bfw_payload = false,
                 .expected_packet_timestamp = 2'000'000,
                 .expected_ul_regular_last = 2'000'000,
                 .expected_ul_bfw_last = 3'000'000},
            Step{.description = "ul_bfw_regression_clamps_to_bfw_guard_only",
                 .tx_window_start = 4'000'000,
                 .tx_window_bfw_start = 2'500'000,
                 .carries_bfw_payload = true,
                 .expected_packet_timestamp = 3'000'000,
                 .expected_ul_regular_last = 2'000'000,
                 .expected_ul_bfw_last = 3'000'000},
    };

    TestContext ctx;
    for (const auto &step : STEPS) {
        SCOPED_TRACE(step.description);

        auto slot_data =
                create_basic_cplane_msg(ORAN_CMSG_SECTION_TYPE_1, 1, false, DIRECTION_UPLINK);
        auto &msg_info = slot_data.msg_infos.at(0);
        auto sections = slot_data.get_sections_mut(msg_info);

        msg_info.tx_window_start = step.tx_window_start;
        msg_info.tx_window_bfw_start = step.tx_window_bfw_start;
        msg_info.carries_bfw_payload = step.carries_bfw_payload;

        std::array<std::uint8_t, 16> static_bfw{};
        if (step.carries_bfw_payload) {
            auto &section = sections[0];
            section.sect_1.ef = 1;
            section.sect_1.numPrbc = 1;
            section.sect_1.beamId = 0x7FFF;
            section.ext_mask |= aerial::oran::SectionExtMask::Ext11;
            msg_info.section_ext_mask = aerial::oran::SectionExtMask::Ext11;
            static_bfw.fill(0x42);
            const auto bfw_iq_size = static_cast<std::uint16_t>(static_bfw.size());
            ASSERT_FALSE(section.ext11_wire.populate_static(1, 1, 9, bfw_iq_size));
            section.bfw_port_info.at(0).bfw_iq = static_bfw.data();
            section.bfw_port_info.at(0).bfw_iq_size = bfw_iq_size;
            section.bfw_port_info.at(0).bundle_beam_id = 0;
            section.bfw_port_info.at(0).disable_bfws = false;
        }

        const auto result = aerial::oran::prepare_cplane_message(
                msg_info,
                sections,
                ctx.flow,
                ctx.peer,
                std::span<aerial::oran::VecBuf>{ctx.test_buffers},
                1500);

        ASSERT_TRUE(result.has_value()) << result.error().message();
        ASSERT_EQ(*result, 1U);
        EXPECT_TRUE(ctx.test_buffers.front().has_timestamp());
        EXPECT_EQ(ctx.test_buffers.front().get_timestamp(), step.expected_packet_timestamp);
        EXPECT_EQ(ctx.peer.get_last_ul_timestamp(), step.expected_ul_regular_last);
        EXPECT_EQ(ctx.peer.get_last_ul_bfw_timestamp(), step.expected_ul_bfw_last);
        EXPECT_EQ(ctx.peer.get_last_dl_timestamp(), 0U);
        EXPECT_EQ(ctx.peer.get_last_dl_bfw_timestamp(), 0U);
        ctx.test_buffers.front().set_size(0);
        ctx.test_buffers.front().clear_flags();
    }
}

// Packet counting tests - table driven
TEST(CPlaneMessage, CountPacketsBasicTableDriven) {
    struct CountBasicTestCase final {
        std::string_view description;
        std::uint8_t num_sections{};
        std::uint16_t mtu{};
        bool use_extensions_helper{};
        std::size_t expected_count{};
        bool expect_greater_than{}; // If true, use EXPECT_GT
    };

    static constexpr std::array TEST_CASES = {
            CountBasicTestCase{"BasicSingleSection", 1, 1500, false, 1, false},
            CountBasicTestCase{"WithExtensions", 0, 1500, true, 1, false},
            CountBasicTestCase{"Fragmented", 20, 100, false, 1, true},
    };

    for (const auto &tc : TEST_CASES) {
        SCOPED_TRACE(tc.description);

        aerial::oran::CPlaneSlotData slot_data;
        if (tc.use_extensions_helper) {
            slot_data = create_cplane_msg_with_extensions();
        } else {
            slot_data = create_basic_cplane_msg(ORAN_CMSG_SECTION_TYPE_1, tc.num_sections);
        }

        const auto count_result = aerial::oran::count_cplane_packets(slot_data, tc.mtu);
        ASSERT_TRUE(count_result.has_value()) << count_result.error().message();
        const auto count = count_result->num_packets;

        if (tc.expect_greater_than) {
            EXPECT_GT(count, tc.expected_count);
        } else {
            EXPECT_EQ(count, tc.expected_count);
        }
    }
}

TEST(CPlaneMessage, CountMultipleMessages) {
    // This test requires special setup (adding a second message)
    constexpr std::uint16_t TEST_MTU = 1500;
    auto slot_data = create_basic_cplane_msg(ORAN_CMSG_SECTION_TYPE_1, 3);

    auto &msg2 = slot_data.msg_infos.emplace_back();
    msg2 = slot_data.msg_infos.at(0);
    msg2.num_sections = 2;
    msg2.section_pool_offset = static_cast<std::uint32_t>(slot_data.sections.size());
    for (int i = 0; i < 2; ++i) {
        slot_data.sections.push_back(slot_data.sections.at(0));
    }

    const auto count_result = aerial::oran::count_cplane_packets(slot_data, TEST_MTU);
    ASSERT_TRUE(count_result.has_value()) << count_result.error().message();
    const auto count = count_result->num_packets;
    EXPECT_EQ(count, 2);
}

// Edge case and error handling tests - table driven
TEST(CPlaneMessage, PrepareErrorsTableDriven) {
    /// Ext11-specific serializer guards exercised by this table:
    /// - missing bfw_source_index on the wire (nullopt)
    /// - source_index out of bounds vs the dynamic_bfw span
    /// - DynamicBfwSource::prg_size == 0
    /// - DynamicBfwSource::host_bfws == nullptr (inline dynamic path)
    enum class Ext11ErrorSetup : std::uint8_t {
        None,
        MissingSourceIndex,
        SourceIndexOutOfRange,
        ZeroPrgSize,
        NullHostBfws,
    };

    struct PrepareErrorTestCase final {
        std::string_view description;
        std::uint8_t num_sections{};
        std::uint16_t mtu{};
        bool use_empty_buffers{};
        bool set_invalid_section_type{};
        std::size_t buffer_limit{}; // 0 = use all buffers
        aerial::oran::OranErrc expected_errc{};
        Ext11ErrorSetup ext11_setup{Ext11ErrorSetup::None};
    };

    static constexpr std::array TEST_CASES = {
            PrepareErrorTestCase{
                    .description = "EmptyBufferArray",
                    .num_sections = 1,
                    .mtu = 1500,
                    .use_empty_buffers = true,
                    .expected_errc = aerial::oran::OranErrc::InvalidBufferArray},
            PrepareErrorTestCase{
                    .description = "UnsupportedSectionType",
                    .num_sections = 1,
                    .mtu = 1500,
                    .set_invalid_section_type = true,
                    .expected_errc = aerial::oran::OranErrc::UnsupportedSectionType},
            PrepareErrorTestCase{
                    .description = "InsufficientBuffers",
                    .num_sections = 50,
                    .mtu = 100,
                    .buffer_limit = 2,
                    .expected_errc = aerial::oran::OranErrc::InsufficientBuffers},
            PrepareErrorTestCase{
                    .description = "Ext11MissingSourceIndex",
                    .num_sections = 1,
                    .mtu = 1500,
                    .expected_errc = aerial::oran::OranErrc::InvalidParameter,
                    .ext11_setup = Ext11ErrorSetup::MissingSourceIndex},
            PrepareErrorTestCase{
                    .description = "Ext11SourceIndexOutOfRange",
                    .num_sections = 1,
                    .mtu = 1500,
                    .expected_errc = aerial::oran::OranErrc::InvalidParameter,
                    .ext11_setup = Ext11ErrorSetup::SourceIndexOutOfRange},
            PrepareErrorTestCase{
                    .description = "Ext11ZeroPrgSize",
                    .num_sections = 1,
                    .mtu = 1500,
                    .expected_errc = aerial::oran::OranErrc::InvalidParameter,
                    .ext11_setup = Ext11ErrorSetup::ZeroPrgSize},
            PrepareErrorTestCase{
                    .description = "Ext11NullHostBfws",
                    .num_sections = 1,
                    .mtu = 1500,
                    .expected_errc = aerial::oran::OranErrc::Ext11BfwIqNotInitialized,
                    .ext11_setup = Ext11ErrorSetup::NullHostBfws},
    };

    for (const auto &tc : TEST_CASES) {
        SCOPED_TRACE(tc.description);

        TestContext ctx;
        auto slot_data = create_basic_cplane_msg(ORAN_CMSG_SECTION_TYPE_1, tc.num_sections);
        auto &msg_info = slot_data.msg_infos.at(0);
        auto sections = slot_data.get_sections_mut(msg_info);

        if (tc.set_invalid_section_type) {
            msg_info.section_common_hdr.sect_1_common_hdr.radioAppHdr.sectionType = 99;
        }

        // Build a known-good ext11 section + source span, then introduce the
        // configured error. Source lives on the stack so it outlives prepare.
        constexpr std::uint8_t EXT11_IQ_SIZE = 8;
        std::vector<std::uint8_t> host_bfws(EXT11_IQ_SIZE + 1, 0x42);
        aerial::oran::DynamicBfwSource source{};
        source.start_prb = 0;
        source.num_prbs = 1;
        source.num_prgs = 1;
        source.prg_size = 1;
        source.bfw_iq_size = EXT11_IQ_SIZE;
        source.bfw_iq_bitwidth = 9;
        source.num_antenna_ports = 1;
        source.host_bfws = host_bfws.data();
        const std::array<std::uint8_t, 1> layers = {0};
        source.layer_order = aerial::oran::LayerOrder(layers);
        std::array<aerial::oran::DynamicBfwSource, 1> sources_array = {source};
        std::span<const aerial::oran::DynamicBfwSource> sources;

        if (tc.ext11_setup != Ext11ErrorSetup::None) {
            auto &section = sections[0];
            section.ext_mask |= aerial::oran::SectionExtMask::Ext11;
            section.sect_1.ef = 1;
            section.sect_1.startPrbc = 0;
            section.sect_1.numPrbc = 1;
            section.ext11_wire.populate_dynamic(1, 1, 9, EXT11_IQ_SIZE, 1, 0);
            section.ext11_wire.bfw_source_index = 0;
            section.dynamic_bfw_source_mode = DynamicBfwSourceMode::Scalar;
            section.bfw_port_info.at(0) = {
                    .bundle_beam_id = 0, .layer_index = 0, .disable_bfws = false};
            msg_info.section_ext_mask = aerial::oran::SectionExtMask::Ext11;
            sources = sources_array;

            switch (tc.ext11_setup) {
            case Ext11ErrorSetup::MissingSourceIndex:
                section.ext11_wire.bfw_source_index.reset();
                break;
            case Ext11ErrorSetup::SourceIndexOutOfRange:
                section.ext11_wire.bfw_source_index = 9;
                break;
            case Ext11ErrorSetup::ZeroPrgSize:
                sources_array[0].prg_size = 0;
                break;
            case Ext11ErrorSetup::NullHostBfws:
                sources_array[0].host_bfws = nullptr;
                break;
            case Ext11ErrorSetup::None:
                break;
            }
        }

        std::vector<aerial::oran::VecBuf> empty_buffers;
        auto get_buffer_span = [&tc, &empty_buffers, &ctx]() -> std::span<aerial::oran::VecBuf> {
            if (tc.use_empty_buffers) {
                return {empty_buffers};
            }
            if (tc.buffer_limit > 0) {
                return std::span<aerial::oran::VecBuf>{ctx.test_buffers}.subspan(
                        0, tc.buffer_limit);
            }
            return {ctx.test_buffers};
        };
        auto buffer_span = get_buffer_span();

        const auto result = aerial::oran::prepare_cplane_message(
                msg_info,
                sections,
                ctx.flow,
                ctx.peer,
                buffer_span,
                tc.mtu,
                aerial::oran::BfwSerializeContext{.sources = sources});
        ASSERT_FALSE(result.has_value()) << "Expected error for case: " << tc.description;
        EXPECT_EQ(result.error(), make_error_code(tc.expected_errc));
    }
}

TEST(CPlaneMessage, ZeroSections) {
    TestContext ctx;
    constexpr std::uint16_t TEST_MTU = 1500;

    auto slot_data = create_basic_cplane_msg();
    auto &msg_info = slot_data.msg_infos.at(0);
    auto sections = slot_data.get_sections_mut(msg_info);
    msg_info.num_sections = 0;
    msg_info.section_common_hdr.sect_1_common_hdr.radioAppHdr.numberOfSections = 0;

    const auto result = aerial::oran::prepare_cplane_message(
            msg_info,
            sections,
            ctx.flow,
            ctx.peer,
            std::span<aerial::oran::VecBuf>{ctx.test_buffers},
            TEST_MTU);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    const auto packet_count = *result;

    // Should still create one packet with just headers
    EXPECT_EQ(packet_count, 1);
    EXPECT_GT(ctx.test_buffers[0].size(), 0);

    // Verify no sections in packet
    const auto *radio_hdr = aerial::oran::data_at_offset<oran_cmsg_radio_app_hdr>(
            ctx.test_buffers[0], sizeof(aerial::oran::PacketHeaderTemplate));
    EXPECT_EQ(radio_hdr->numberOfSections, 0);
}

// Section type specific tests - table driven
TEST(CPlaneMessage, SectionTypesTableDriven) {
    struct SectionTypeTestCase final {
        std::string_view description;
        std::uint8_t section_type{};
    };

    static constexpr std::array TEST_CASES = {
            SectionTypeTestCase{"SectionType0", ORAN_CMSG_SECTION_TYPE_0},
            SectionTypeTestCase{"SectionType3", ORAN_CMSG_SECTION_TYPE_3},
            SectionTypeTestCase{"SectionType5", ORAN_CMSG_SECTION_TYPE_5},
    };

    constexpr std::uint16_t TEST_MTU = 1500;

    for (const auto &tc : TEST_CASES) {
        SCOPED_TRACE(tc.description);

        TestContext ctx;
        auto slot_data = create_basic_cplane_msg(tc.section_type, 1);
        auto &msg_info = slot_data.msg_infos.at(0);
        auto sections = slot_data.get_sections_mut(msg_info);

        // Initialize section-specific fields based on type
        auto &section = sections[0];
        if (tc.section_type == ORAN_CMSG_SECTION_TYPE_0) {
            section.sect_0.sectionId = 1;
            section.sect_0.rb = 0;
            section.sect_0.symInc = 1;
            section.sect_0.startPrbc = 0;
            section.sect_0.numPrbc = 10;
        } else if (tc.section_type == ORAN_CMSG_SECTION_TYPE_3) {
            section.sect_3.sectionId = 1;
            section.sect_3.rb = 0;
            section.sect_3.symInc = 1;
            section.sect_3.startPrbc = 0;
            section.sect_3.numPrbc = 10;
            section.sect_3.reMask = 0xFFF;
            section.sect_3.numSymbol = 1;
            section.sect_3.ef = 0;
            section.sect_3.beamId = 0;
            section.sect_3.freqOffset = 0x123456;
        } else if (tc.section_type == ORAN_CMSG_SECTION_TYPE_5) {
            section.sect_5.sectionId = 1;
            section.sect_5.rb = 0;
            section.sect_5.symInc = 1;
            section.sect_5.startPrbc = 0;
            section.sect_5.numPrbc = 10;
            section.sect_5.reMask = 0xFFF;
            section.sect_5.numSymbol = 1;
            section.sect_5.ef = 0;
            section.sect_5.ueId = 0x1234;
        }

        const auto result = aerial::oran::prepare_cplane_message(
                msg_info,
                sections,
                ctx.flow,
                ctx.peer,
                std::span<aerial::oran::VecBuf>{ctx.test_buffers},
                TEST_MTU);
        ASSERT_TRUE(result.has_value()) << result.error().message();
        const auto packet_count = *result;

        EXPECT_EQ(packet_count, 1);
        EXPECT_GT(ctx.test_buffers[0].size(), 0);

        // Verify section type in header
        const auto *radio_hdr = aerial::oran::data_at_offset<oran_cmsg_radio_app_hdr>(
                ctx.test_buffers[0], sizeof(aerial::oran::PacketHeaderTemplate));
        EXPECT_EQ(radio_hdr->sectionType, tc.section_type);

        // Verify section content based on type
        const std::size_t section_offset =
                sizeof(aerial::oran::PacketHeaderTemplate) +
                aerial::oran::get_cmsg_common_hdr_size(tc.section_type).value();

        if (tc.section_type == ORAN_CMSG_SECTION_TYPE_0) {
            const auto *sect0 = aerial::oran::data_at_offset<oran_cmsg_sect0>(
                    ctx.test_buffers[0], section_offset);
            EXPECT_EQ(sect0->sectionId.get(), 1U);
            EXPECT_EQ(sect0->rb.get(), 0U);
            EXPECT_EQ(sect0->symInc.get(), 1U);
            EXPECT_EQ(sect0->startPrbc.get(), 0U);
            EXPECT_EQ(sect0->numPrbc.get(), 10U);
        } else if (tc.section_type == ORAN_CMSG_SECTION_TYPE_3) {
            const auto *sect3 = aerial::oran::data_at_offset<oran_cmsg_sect3>(
                    ctx.test_buffers[0], section_offset);
            EXPECT_EQ(sect3->sectionId.get(), 1U);
            EXPECT_EQ(sect3->freqOffset.get(), 0x123456U);
        } else if (tc.section_type == ORAN_CMSG_SECTION_TYPE_5) {
            const auto *sect5 = aerial::oran::data_at_offset<oran_cmsg_sect5>(
                    ctx.test_buffers[0], section_offset);
            EXPECT_EQ(sect5->sectionId.get(), 1U);
            EXPECT_EQ(sect5->ueId.get(), 0x1234U);
        }
    }
}

// Performance and stress tests
TEST(CPlaneMessage, ConsistentPacketCounting) {
    TestContext ctx;
    constexpr std::uint16_t TEST_MTU = 1500;

    // Verify that count_cplane_packets matches actual packet generation
    auto slot_data = create_basic_cplane_msg(ORAN_CMSG_SECTION_TYPE_1, 15);
    auto &msg_info = slot_data.msg_infos.at(0);
    auto sections = slot_data.get_sections_mut(msg_info);

    const auto count_result = aerial::oran::count_cplane_packets(slot_data, TEST_MTU);
    ASSERT_TRUE(count_result.has_value()) << count_result.error().message();
    const auto predicted_count = count_result->num_packets;

    const auto prep_result = aerial::oran::prepare_cplane_message(
            msg_info,
            sections,
            ctx.flow,
            ctx.peer,
            std::span<aerial::oran::VecBuf>{ctx.test_buffers},
            TEST_MTU);
    ASSERT_TRUE(prep_result.has_value()) << prep_result.error().message();
    const auto actual_count = *prep_result;

    EXPECT_EQ(predicted_count, actual_count);
}

// Byte order conversion utility function tests - table driven
TEST(CPlaneUtils, ByteOrderConversion16) {
    static_assert(
            std::endian::native == std::endian::little || std::endian::native == std::endian::big,
            "Mixed endian systems not supported");

    struct ByteOrder16TestCase final {
        std::string_view description;
        std::uint16_t input{};
    };

    static constexpr std::array TEST_CASES = {
            ByteOrder16TestCase{"BasicValue", 0x1234},
            ByteOrder16TestCase{"Zero", 0x0000},
            ByteOrder16TestCase{"AllOnes", 0xFFFF},
            ByteOrder16TestCase{"LowByte", 0x0001},
            ByteOrder16TestCase{"HighByte", 0xFF00},
    };

    for (const auto &tc : TEST_CASES) {
        SCOPED_TRACE(tc.description);
        const auto result = aerial::oran::cpu_to_be_16(tc.input);
        if constexpr (std::endian::native == std::endian::little) {
            // On little endian, bytes should be swapped
            const auto expected = static_cast<std::uint16_t>(
                    (static_cast<unsigned>(tc.input) >> 8U) |
                    ((static_cast<unsigned>(tc.input) & 0xFFU) << 8U));
            EXPECT_EQ(result, expected);
        } else {
            EXPECT_EQ(result, tc.input);
        }
    }
}

TEST(CPlaneUtils, ByteOrderConversion64) {
    struct ByteOrder64TestCase final {
        std::string_view description;
        std::uint64_t input{};
    };

    static constexpr std::array TEST_CASES = {
            ByteOrder64TestCase{"BasicValue", 0x123456789ABCDEF0ULL},
            ByteOrder64TestCase{"Zero", 0x0000000000000000ULL},
            ByteOrder64TestCase{"AllOnes", 0xFFFFFFFFFFFFFFFFULL},
    };

    for (const auto &tc : TEST_CASES) {
        SCOPED_TRACE(tc.description);
        const auto result = aerial::oran::cpu_to_be_64(tc.input);
        if constexpr (std::endian::native == std::endian::little) {
            // On little endian, bytes should be swapped
            const auto expected = ((tc.input & 0x00000000000000FFULL) << 56U) |
                                  ((tc.input & 0x000000000000FF00ULL) << 40U) |
                                  ((tc.input & 0x0000000000FF0000ULL) << 24U) |
                                  ((tc.input & 0x00000000FF000000ULL) << 8U) |
                                  ((tc.input & 0x000000FF00000000ULL) >> 8U) |
                                  ((tc.input & 0x0000FF0000000000ULL) >> 24U) |
                                  ((tc.input & 0x00FF000000000000ULL) >> 40U) |
                                  ((tc.input & 0xFF00000000000000ULL) >> 56U);
            EXPECT_EQ(result, expected);
        } else {
            EXPECT_EQ(result, tc.input);
        }
    }
}

TEST(CPlaneUtils, ByteOrderRoundTrip) {
    struct RoundTripTestCase final {
        std::string_view description;
        std::uint16_t value_16{};
        std::uint64_t value_64{};
    };

    static constexpr std::array TEST_CASES = {
            RoundTripTestCase{"BasicValues", 0xABCD, 0xFEDCBA9876543210ULL},
            RoundTripTestCase{"Zero", 0x0000, 0x0000000000000000ULL},
            RoundTripTestCase{"AllOnes", 0xFFFF, 0xFFFFFFFFFFFFFFFFULL},
    };

    for (const auto &tc : TEST_CASES) {
        SCOPED_TRACE(tc.description);
        EXPECT_EQ(aerial::oran::cpu_to_be_16(aerial::oran::cpu_to_be_16(tc.value_16)), tc.value_16);
        EXPECT_EQ(aerial::oran::cpu_to_be_64(aerial::oran::cpu_to_be_64(tc.value_64)), tc.value_64);
    }
}

// Section Type 6, 7, and invalid types - table driven error handling
TEST(CPlaneMessage, UnsupportedSectionTypesTableDriven) {
    struct UnsupportedSectionTypeCase final {
        std::string_view description;
        std::uint8_t section_type{};
        bool modify_after_create{};
    };

    static constexpr std::array TEST_CASES = {
            UnsupportedSectionTypeCase{"SectionType6", ORAN_CMSG_SECTION_TYPE_6, false},
            UnsupportedSectionTypeCase{"SectionType7", ORAN_CMSG_SECTION_TYPE_7, false},
            UnsupportedSectionTypeCase{"InvalidType99", ORAN_CMSG_SECTION_TYPE_1, true},
    };

    constexpr std::uint16_t TEST_MTU = 1500;

    for (const auto &tc : TEST_CASES) {
        SCOPED_TRACE(tc.description);

        TestContext ctx;
        auto slot_data = create_basic_cplane_msg(tc.section_type, 1);
        auto &msg_info = slot_data.msg_infos.at(0);
        auto sections = slot_data.get_sections_mut(msg_info);

        if (tc.modify_after_create) {
            msg_info.section_common_hdr.sect_1_common_hdr.radioAppHdr.sectionType = 99;
        }

        const auto result = aerial::oran::prepare_cplane_message(
                msg_info,
                sections,
                ctx.flow,
                ctx.peer,
                std::span<aerial::oran::VecBuf>{ctx.test_buffers},
                TEST_MTU);
        ASSERT_FALSE(result.has_value());
        EXPECT_EQ(result.error(), make_error_code(aerial::oran::OranErrc::UnsupportedSectionType));
    }
}

// Error boundary conditions testing
TEST(CPlaneMessage, ErrorBoundaryConditions) {
    TestContext ctx;

    // Test with maximum number of sections
    {
        constexpr std::uint16_t TEST_MTU = 9000; // Jumbo frame to fit all sections

        // Use a large but reasonable number of sections (32 instead of 64)
        constexpr std::uint8_t LARGE_SECTION_COUNT = 32;
        auto slot_data = create_basic_cplane_msg(ORAN_CMSG_SECTION_TYPE_1, LARGE_SECTION_COUNT);
        auto &msg_info = slot_data.msg_infos.at(0);
        auto sections = slot_data.get_sections_mut(msg_info);

        // Should succeed with large MTU
        const auto result = aerial::oran::prepare_cplane_message(
                msg_info,
                sections,
                ctx.flow,
                ctx.peer,
                std::span<aerial::oran::VecBuf>{ctx.test_buffers},
                TEST_MTU);
        ASSERT_TRUE(result.has_value());
        EXPECT_GT(*result, 0);
    }

    // Test with zero MTU - should fail
    {
        auto slot_data = create_basic_cplane_msg();
        auto &msg_info = slot_data.msg_infos.at(0);
        auto sections = slot_data.get_sections_mut(msg_info);
        const auto result = aerial::oran::prepare_cplane_message(
                msg_info,
                sections,
                ctx.flow,
                ctx.peer,
                std::span<aerial::oran::VecBuf>{ctx.test_buffers},
                0);
        ASSERT_FALSE(result.has_value());
        EXPECT_EQ(result.error(), make_error_code(aerial::oran::OranErrc::MtuCannotBeZero));
    }

    // Note: Small MTU values like 10 are handled gracefully by the implementation
    // and don't throw exceptions, so we don't test for that case

    // Test with extremely large section extensions — dynamic BFW, 10 bundles of 24B IQ.
    {
        constexpr std::uint16_t TEST_MTU = 1500;
        constexpr std::uint16_t NUM_BUNDLES = 10;
        constexpr std::uint8_t NUM_BUND_PRB = 1;
        constexpr std::uint8_t IQ_SIZE = 24;
        constexpr std::size_t STRIDE = IQ_SIZE + 1;

        auto slot_data = create_basic_cplane_msg(ORAN_CMSG_SECTION_TYPE_1, 1, true);
        auto &msg_info = slot_data.msg_infos.at(0);
        auto sections = slot_data.get_sections_mut(msg_info);

        auto &section = sections[0];
        section.sect_1.ef = 1;
        section.sect_1.startPrbc = 0;
        section.sect_1.numPrbc = NUM_BUNDLES * NUM_BUND_PRB;
        section.sect_1.beamId = 0x7FFF;
        section.ext_mask |= aerial::oran::SectionExtMask::Ext11;

        std::vector<std::uint8_t> host_bfws(NUM_BUNDLES * STRIDE, 0x55);
        for (std::uint16_t i = 0; i < NUM_BUNDLES; ++i) {
            host_bfws[i * STRIDE] = 5;
        }

        aerial::oran::DynamicBfwSource source{};
        source.start_prb = 0;
        source.num_prbs = NUM_BUNDLES * NUM_BUND_PRB;
        source.num_prgs = NUM_BUNDLES;
        source.prg_size = NUM_BUND_PRB;
        source.bfw_iq_size = IQ_SIZE;
        source.bfw_iq_bitwidth = 14;
        source.num_antenna_ports = 1;
        source.host_bfws = host_bfws.data();
        source.layer_order = aerial::oran::LayerOrder(std::array<std::uint8_t, 1>{0});
        std::array<aerial::oran::DynamicBfwSource, 1> sources = {source};

        section.ext11_wire.populate_dynamic(
                NUM_BUNDLES * NUM_BUND_PRB, NUM_BUND_PRB, 14, IQ_SIZE, NUM_BUNDLES, 0);
        section.ext11_wire.bfw_source_index = 0;
        section.dynamic_bfw_source_mode = DynamicBfwSourceMode::Scalar;
        section.bfw_port_info[0] = {.bundle_beam_id = 0, .layer_index = 0, .disable_bfws = false};

        const auto result = aerial::oran::prepare_cplane_message(
                msg_info,
                sections,
                ctx.flow,
                ctx.peer,
                std::span<aerial::oran::VecBuf>{ctx.test_buffers},
                TEST_MTU,
                aerial::oran::BfwSerializeContext{.sources = sources});
        ASSERT_TRUE(result.has_value()) << result.error().message();
        EXPECT_GE(*result, 1);
    }
}

// Flow interface edge cases
TEST(CPlaneMessage, FlowInterfaceEdgeCases) {
    TestContext ctx;
    constexpr std::uint16_t TEST_MTU = 1500;

    // Test sequence ID rollover
    {
        auto slot_data =
                create_basic_cplane_msg(ORAN_CMSG_SECTION_TYPE_1, 1, false, DIRECTION_DOWNLINK);
        auto &msg_info = slot_data.msg_infos.at(0);
        auto sections = slot_data.get_sections_mut(msg_info);

        // Set sequence IDs to near maximum
        for (int i = 0; i < 10; ++i) {
            std::ignore = ctx.flow.next_sequence_id_downlink();
        }

        const auto result = aerial::oran::prepare_cplane_message(
                msg_info,
                sections,
                ctx.flow,
                ctx.peer,
                std::span<aerial::oran::VecBuf>{ctx.test_buffers},
                TEST_MTU);
        ASSERT_TRUE(result.has_value()) << result.error().message();
        const auto packet_count = *result;

        EXPECT_EQ(packet_count, 1);

        // Verify sequence ID was set
        const auto *data =
                aerial::oran::data_as<aerial::oran::PacketHeaderTemplate>(ctx.test_buffers[0]);
        EXPECT_GT(data->ecpri.ecpriSeqid, 10);
    }

    // Test timestamp comparison edge cases
    {
        TestContext ctx2; // Fresh context
        auto slot_data = create_basic_cplane_msg();
        auto &msg_info = slot_data.msg_infos.at(0);
        auto sections = slot_data.get_sections_mut(msg_info);

        // Set initial timestamp
        msg_info.tx_window_start = 1000000ULL;
        const auto result = aerial::oran::prepare_cplane_message(
                msg_info,
                sections,
                ctx2.flow,
                ctx2.peer,
                std::span<aerial::oran::VecBuf>{ctx2.test_buffers},
                TEST_MTU);
        ASSERT_TRUE(result.has_value()) << result.error().message();

        // Reset buffer for next test
        TestContext ctx3;

        // Test with same timestamp (should not update)
        msg_info.tx_window_start = 1000000ULL;
        const auto result3 = aerial::oran::prepare_cplane_message(
                msg_info,
                sections,
                ctx3.flow,
                ctx3.peer,
                std::span<aerial::oran::VecBuf>{ctx3.test_buffers},
                TEST_MTU);
        ASSERT_TRUE(result3.has_value()) << result3.error().message();
        const auto packet_count = *result3;

        EXPECT_EQ(packet_count, 1);

        // Test with older timestamp (should not update)
        TestContext ctx4;
        msg_info.tx_window_start = 999999ULL;
        const auto result4 = aerial::oran::prepare_cplane_message(
                msg_info,
                sections,
                ctx4.flow,
                ctx4.peer,
                std::span<aerial::oran::VecBuf>{ctx4.test_buffers},
                TEST_MTU);
        ASSERT_TRUE(result4.has_value()) << result4.error().message();
        const auto packet_count2 = *result4;

        EXPECT_EQ(packet_count2, 1);
    }

    // Test flow state persistence across multiple messages
    {
        TestContext ctx_fresh; // Use fresh context to start with sequence ID 1
        auto slot_data1 =
                create_basic_cplane_msg(ORAN_CMSG_SECTION_TYPE_1, 1, false, DIRECTION_DOWNLINK);
        auto &msg_info1 = slot_data1.msg_infos.at(0);
        auto sections1 = slot_data1.get_sections_mut(msg_info1);
        auto slot_data2 =
                create_basic_cplane_msg(ORAN_CMSG_SECTION_TYPE_1, 1, false, DIRECTION_UPLINK);
        auto &msg_info2 = slot_data2.msg_infos.at(0);
        auto sections2 = slot_data2.get_sections_mut(msg_info2);

        msg_info1.tx_window_start = 2000000ULL;
        msg_info2.tx_window_start = 2000001ULL;

        // Prepare first message
        const auto result1 = aerial::oran::prepare_cplane_message(
                msg_info1,
                sections1,
                ctx_fresh.flow,
                ctx_fresh.peer,
                std::span<aerial::oran::VecBuf>{ctx_fresh.test_buffers},
                TEST_MTU);
        ASSERT_TRUE(result1.has_value()) << result1.error().message();
        const auto count1 = *result1;
        EXPECT_EQ(count1, 1);

        // Reset buffers for second message
        TestContext ctx2;

        // Prepare second message - should have different sequence IDs
        const auto result2 = aerial::oran::prepare_cplane_message(
                msg_info2,
                sections2,
                ctx2.flow,
                ctx2.peer,
                std::span<aerial::oran::VecBuf>{ctx2.test_buffers},
                TEST_MTU);
        ASSERT_TRUE(result2.has_value()) << result2.error().message();
        const auto count2 = *result2;
        EXPECT_EQ(count2, 1);

        // Verify different sequence IDs were used
        const auto *data1 = aerial::oran::data_as<aerial::oran::PacketHeaderTemplate>(
                ctx_fresh.test_buffers[0]);
        const auto *data2 =
                aerial::oran::data_as<aerial::oran::PacketHeaderTemplate>(ctx2.test_buffers[0]);

        // Note: Since we're using different contexts, sequence IDs will both start
        // from 1 In a real scenario with persistent flow, they would be different
        EXPECT_EQ(data1->ecpri.ecpriSeqid, 1); // First downlink
        EXPECT_EQ(data2->ecpri.ecpriSeqid, 1); // First uplink
    }
}

// Additional count_cplane_packets test coverage

// Count packets error handling - table driven
TEST(CPlaneMessage, CountPacketsErrorsTableDriven) {
    struct CountErrorTestCase final {
        std::string_view description;
        std::uint8_t section_type{};
        std::uint16_t mtu{};
        bool modify_section_type{};
        bool setup_ext11{};
        aerial::oran::OranErrc expected_errc{};
    };

    static constexpr std::array TEST_CASES = {
            CountErrorTestCase{
                    .description = "UnsupportedSectionType",
                    .section_type = ORAN_CMSG_SECTION_TYPE_1,
                    .mtu = 1500,
                    .modify_section_type = true,
                    .expected_errc = aerial::oran::OranErrc::UnsupportedSectionType},
            CountErrorTestCase{
                    .description = "MTUTooSmall",
                    .section_type = ORAN_CMSG_SECTION_TYPE_1,
                    .mtu = 41,
                    .expected_errc = aerial::oran::OranErrc::MtuTooSmallForSectionHeader},
            CountErrorTestCase{// section(8)+ext11_hdr(6)+one bundle(11) = 25; room at
                               // MTU=60 is 60-26-8 = 26. Set MTU so room < 25: MTU=58
                               // → room=24 → ext11 minimum doesn't fit.
                               .description = "Ext11MtuTooSmallForOneBundle",
                               .section_type = ORAN_CMSG_SECTION_TYPE_1,
                               .mtu = 58,
                               .setup_ext11 = true,
                               .expected_errc = aerial::oran::OranErrc::MtuTooSmallForExt11},
    };

    for (const auto &tc : TEST_CASES) {
        SCOPED_TRACE(tc.description);

        auto slot_data = create_basic_cplane_msg(tc.section_type, 1, true);

        if (tc.modify_section_type) {
            auto &msg_info = slot_data.msg_infos.at(0);
            msg_info.section_common_hdr.sect_1_common_hdr.radioAppHdr.sectionType = 99;
        }

        if (tc.setup_ext11) {
            auto &section = slot_data.sections[0];
            section.sect_1.ef = 1;
            section.sect_1.numPrbc = 1;
            section.ext_mask |= aerial::oran::SectionExtMask::Ext11;
            // bundle_size = 3 (bfp hdr) + 8 (iq) = 11.
            section.ext11_wire.populate_dynamic(1, 1, 9, /*iq_size=*/8, 1, 0);
            section.ext11_wire.bfw_source_index = 0;
            section.dynamic_bfw_source_mode = DynamicBfwSourceMode::Scalar;
            section.bfw_port_info.at(0) = {
                    .bundle_beam_id = 0, .layer_index = 0, .disable_bfws = false};
        }

        const auto result = aerial::oran::count_cplane_packets(slot_data, tc.mtu);
        ASSERT_FALSE(result.has_value()) << "Expected error for case: " << tc.description;
        EXPECT_EQ(result.error(), make_error_code(tc.expected_errc));
    }
}

// Section type coverage tests
TEST(CPlaneMessage, CountPacketsDifferentSectionTypes) {
    constexpr std::uint16_t TEST_MTU = 1500;

    // Test each supported section type
    for (auto section_type :
         {ORAN_CMSG_SECTION_TYPE_0,
          ORAN_CMSG_SECTION_TYPE_1,
          ORAN_CMSG_SECTION_TYPE_3,
          ORAN_CMSG_SECTION_TYPE_5}) {
        auto slot_data = create_basic_cplane_msg(section_type, 5);

        const auto count_result = aerial::oran::count_cplane_packets(slot_data, TEST_MTU);
        ASSERT_TRUE(count_result.has_value()) << count_result.error().message();
        const auto count = count_result->num_packets;
        EXPECT_GE(count, 1) << "Section type " << static_cast<int>(section_type);
    }
}

// Edge case count tests - table driven
TEST(CPlaneMessage, CountPacketsEdgeCasesTableDriven) {
    struct CountEdgeCaseTestCase final {
        std::string_view description;
        std::uint8_t num_sections{};
        std::uint16_t mtu{};
        bool use_empty_slot_data{};
        bool set_zero_sections_after{};
        std::size_t expected_count{};
        bool expect_at_least{}; // If true, use EXPECT_GE instead of EXPECT_EQ
    };

    static constexpr std::array TEST_CASES = {
            CountEdgeCaseTestCase{"ZeroSections", 1, 1500, false, true, 1, false},
            CountEdgeCaseTestCase{"EmptySlotData", 0, 1500, true, false, 0, false},
            CountEdgeCaseTestCase{"MaxSections", 64, 9000, false, false, 1, true},
    };

    for (const auto &tc : TEST_CASES) {
        SCOPED_TRACE(tc.description);

        aerial::oran::CPlaneSlotData slot_data;
        if (!tc.use_empty_slot_data) {
            slot_data = create_basic_cplane_msg(ORAN_CMSG_SECTION_TYPE_1, tc.num_sections);
        }

        if (tc.set_zero_sections_after) {
            auto &msg_info = slot_data.msg_infos.at(0);
            msg_info.num_sections = 0;
            msg_info.section_common_hdr.sect_1_common_hdr.radioAppHdr.numberOfSections = 0;
        }

        const auto count_result = aerial::oran::count_cplane_packets(slot_data, tc.mtu);
        ASSERT_TRUE(count_result.has_value()) << count_result.error().message();
        const auto count = count_result->num_packets;

        if (tc.expect_at_least) {
            EXPECT_GE(count, tc.expected_count);
        } else {
            EXPECT_EQ(count, tc.expected_count);
        }
    }
}

// Boundary condition tests
TEST(CPlaneMessage, CountPacketsMTUBoundaries) {
    auto slot_data = create_basic_cplane_msg(ORAN_CMSG_SECTION_TYPE_1, 5);

    // Test various MTU sizes
    const std::vector<std::uint16_t> test_mtus = {128, 256, 512, 1024, 1500, 9000};
    std::size_t prev_count = 0;

    for (auto mtu : test_mtus) {
        const auto count_result = aerial::oran::count_cplane_packets(slot_data, mtu);
        ASSERT_TRUE(count_result.has_value()) << count_result.error().message();
        const auto count = count_result->num_packets;
        EXPECT_GE(count, 1) << "MTU: " << mtu;

        // Larger MTU should generally result in same or fewer packets
        if (prev_count > 0) {
            EXPECT_LE(count, prev_count) << "MTU: " << mtu << " should not increase packet count";
        }
        prev_count = count;
    }
}

// Test consistency between count and actual generation for various scenarios
TEST(CPlaneMessage, CountPacketsConsistencyExtended) {
    constexpr std::uint16_t TEST_MTU = 1500;

    // Test scenarios with different section counts and types
    const std::vector<std::pair<std::uint8_t, std::uint8_t>> test_cases = {
            {ORAN_CMSG_SECTION_TYPE_0, 3},
            {ORAN_CMSG_SECTION_TYPE_1, 10},
            {ORAN_CMSG_SECTION_TYPE_3, 7},
            {ORAN_CMSG_SECTION_TYPE_5, 5}};

    for (const auto &[section_type, num_sections] : test_cases) {
        auto slot_data = create_basic_cplane_msg(section_type, num_sections);
        auto &msg_info = slot_data.msg_infos.at(0);
        auto sections = slot_data.get_sections_mut(msg_info);

        const auto count_result = aerial::oran::count_cplane_packets(slot_data, TEST_MTU);
        ASSERT_TRUE(count_result.has_value()) << count_result.error().message();
        const auto predicted_count = count_result->num_packets;

        // Reset buffers for actual generation
        TestContext fresh_ctx;
        const auto prep_result = aerial::oran::prepare_cplane_message(
                msg_info,
                sections,
                fresh_ctx.flow,
                fresh_ctx.peer,
                std::span<aerial::oran::VecBuf>{fresh_ctx.test_buffers},
                TEST_MTU);
        ASSERT_TRUE(prep_result.has_value()) << prep_result.error().message();
        const auto actual_count = *prep_result;

        EXPECT_EQ(predicted_count, actual_count)
                << "Section type " << static_cast<int>(section_type) << " with "
                << static_cast<int>(num_sections) << " sections";
    }
}

// Count vs prepare consistency tests - table driven
TEST(CPlaneMessage, CountPrepareConsistencyTableDriven) {
    struct ConsistencyTestCase final {
        std::string_view description;
        std::uint8_t num_sections{};
        std::uint16_t mtu{};
        bool use_extensions_helper{};
        bool expect_fragmentation{};
    };

    static constexpr std::array TEST_CASES = {
            ConsistencyTestCase{"Fragmentation", 30, 100, false, true},
            ConsistencyTestCase{"WithExtensions", 2, 1500, true, false},
    };

    for (const auto &tc : TEST_CASES) {
        SCOPED_TRACE(tc.description);

        aerial::oran::CPlaneSlotData slot_data;
        if (tc.use_extensions_helper) {
            slot_data = create_cplane_msg_with_extensions();
        } else {
            slot_data = create_basic_cplane_msg(ORAN_CMSG_SECTION_TYPE_1, tc.num_sections);
        }

        auto &msg_info = slot_data.msg_infos.at(0);
        auto sections = slot_data.get_sections_mut(msg_info);

        const auto count_result = aerial::oran::count_cplane_packets(slot_data, tc.mtu);
        ASSERT_TRUE(count_result.has_value()) << count_result.error().message();
        const auto predicted_count = count_result->num_packets;

        TestContext fresh_ctx;
        const auto prep_result = aerial::oran::prepare_cplane_message(
                msg_info,
                sections,
                fresh_ctx.flow,
                fresh_ctx.peer,
                std::span<aerial::oran::VecBuf>{fresh_ctx.test_buffers},
                tc.mtu);
        ASSERT_TRUE(prep_result.has_value()) << prep_result.error().message();
        const auto actual_count = *prep_result;

        EXPECT_EQ(predicted_count, actual_count) << "Count vs prepare mismatch";

        if (tc.expect_fragmentation) {
            EXPECT_GT(actual_count, 1) << "Should fragment";
        }
    }
}

TEST(CPlaneMessage, PrepareUlpiSt5OneLayerSe24Only) {
    TestContext ctx;
    constexpr std::uint16_t TEST_MTU = 1500;

    auto slot_data = make_ulpi_st5_slot(1);
    auto &msg_info = slot_data.msg_infos.at(0);
    auto sections = slot_data.get_sections_mut(msg_info);

    const auto count_result = aerial::oran::count_cplane_packets(slot_data, TEST_MTU);
    ASSERT_TRUE(count_result.has_value()) << count_result.error().message();

    const auto result = aerial::oran::prepare_cplane_message(
            msg_info,
            sections,
            ctx.flow,
            ctx.peer,
            std::span<aerial::oran::VecBuf>{ctx.test_buffers},
            TEST_MTU);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    EXPECT_EQ(*result, 1);
    EXPECT_EQ(count_result->num_packets, static_cast<std::size_t>(*result));

    const auto *radio_hdr = aerial::oran::data_at_offset<oran_cmsg_sect5_common_hdr>(
            ctx.test_buffers[0], sizeof(aerial::oran::PacketHeaderTemplate));
    EXPECT_EQ(radio_hdr->radioAppHdr.sectionType, ORAN_CMSG_SECTION_TYPE_5);
    EXPECT_EQ(radio_hdr->radioAppHdr.numberOfSections, 1);
    EXPECT_EQ(radio_hdr->udCompHdr, 0x91U);

    const auto *section = aerial::oran::data_at_offset<oran_cmsg_sect5>(
            ctx.test_buffers[0], st5_section_offset());
    EXPECT_EQ(section->sectionId.get(), 3072U);
    EXPECT_EQ(section->ef.get(), 1U);
    EXPECT_EQ(section->ueId.get(), 0x10U);

    const auto *ext_hdr = aerial::oran::data_at_offset<oran_cmsg_ext_hdr>(
            ctx.test_buffers[0], st5_first_ext_offset());
    EXPECT_EQ(ext_hdr->extType.get(), static_cast<std::uint8_t>(ORAN_CMSG_SECTION_EXT_TYPE_24));
    EXPECT_EQ(ext_hdr->ef.get(), 0U);

    const auto se24_bytes = padded_extension_bytes(se24_unpadded_bytes(1));
    const auto common_hdr_size =
            aerial::oran::get_cmsg_common_hdr_size(ORAN_CMSG_SECTION_TYPE_5).value();
    const auto section_size = aerial::oran::get_cmsg_section_size(ORAN_CMSG_SECTION_TYPE_5).value();
    const auto expected_min_size = sizeof(aerial::oran::PacketHeaderTemplate) + common_hdr_size +
                                   section_size + se24_bytes;
    EXPECT_GE(ctx.test_buffers[0].size(), expected_min_size);
}

TEST(CPlaneMessage, PrepareUlpiSt5TwoLayerSe10ThenSe24) {
    TestContext ctx;
    constexpr std::uint16_t TEST_MTU = 1500;

    auto slot_data = make_ulpi_st5_slot(2);
    auto &msg_info = slot_data.msg_infos.at(0);
    auto sections = slot_data.get_sections_mut(msg_info);
    ASSERT_FALSE(sections.empty());
    const auto se10_bytes =
            sizeof(oran_cmsg_ext_hdr) + static_cast<std::size_t>(sections[0].ext10_wire.size);

    const auto result = aerial::oran::prepare_cplane_message(
            msg_info,
            sections,
            ctx.flow,
            ctx.peer,
            std::span<aerial::oran::VecBuf>{ctx.test_buffers},
            TEST_MTU);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    EXPECT_EQ(*result, 1);

    const auto *se10_hdr = aerial::oran::data_at_offset<oran_cmsg_ext_hdr>(
            ctx.test_buffers[0], st5_first_ext_offset());
    EXPECT_EQ(se10_hdr->extType.get(), static_cast<std::uint8_t>(ORAN_CMSG_SECTION_EXT_TYPE_10));
    EXPECT_EQ(se10_hdr->ef.get(), 1U);

    const auto *se10_body = aerial::oran::data_at_offset<oran_cmsg_sect_ext_type_10>(
            ctx.test_buffers[0], st5_first_ext_offset() + sizeof(oran_cmsg_ext_hdr));
    EXPECT_EQ(se10_body->numPortc.get(), 2U);
    EXPECT_EQ(
            se10_body->beamGroupType.get(),
            static_cast<std::uint8_t>(ORAN_CMSG_SECT_EXT_TYPE_10_BEAM_GROUP_TYPE_11));

    const auto *se24_hdr = aerial::oran::data_at_offset<oran_cmsg_ext_hdr>(
            ctx.test_buffers[0], st5_first_ext_offset() + se10_bytes);
    EXPECT_EQ(se24_hdr->extType.get(), static_cast<std::uint8_t>(ORAN_CMSG_SECTION_EXT_TYPE_24));
    EXPECT_EQ(se24_hdr->ef.get(), 0U);
}

TEST(CPlaneMessage, CountMatchesPrepareUlpiSt5TightMtu) {
    auto slot_data = make_ulpi_st5_slot(1, 2);
    auto &msg_info = slot_data.msg_infos.at(0);
    auto sections = slot_data.get_sections_mut(msg_info);
    ASSERT_EQ(sections.size(), 2U);

    const auto common_hdr_size =
            aerial::oran::get_cmsg_common_hdr_size(ORAN_CMSG_SECTION_TYPE_5).value();
    const auto section_size = aerial::oran::get_cmsg_section_size(ORAN_CMSG_SECTION_TYPE_5).value();
    const auto ulpi_bytes =
            sizeof(oran_cmsg_ext_hdr) + static_cast<std::size_t>(sections[0].ext24_wire.size);
    const auto one_section = static_cast<std::uint16_t>(section_size + ulpi_bytes);
    const auto tight_mtu =
            static_cast<std::uint16_t>(ORAN_CMSG_HDR_OFFSET + common_hdr_size + one_section);

    const auto count_result = aerial::oran::count_cplane_packets(slot_data, tight_mtu);
    ASSERT_TRUE(count_result.has_value()) << count_result.error().message();

    TestContext ctx;
    const auto prep_result = aerial::oran::prepare_cplane_message(
            msg_info,
            sections,
            ctx.flow,
            ctx.peer,
            std::span<aerial::oran::VecBuf>{ctx.test_buffers},
            tight_mtu);
    ASSERT_TRUE(prep_result.has_value()) << prep_result.error().message();

    EXPECT_EQ(count_result->num_packets, static_cast<std::size_t>(*prep_result));
    EXPECT_EQ(*prep_result, 2);

    for (std::uint16_t i = 0; i < *prep_result; ++i) {
        const auto *radio_hdr = aerial::oran::data_at_offset<oran_cmsg_radio_app_hdr>(
                ctx.test_buffers.at(i), sizeof(aerial::oran::PacketHeaderTemplate));
        EXPECT_EQ(radio_hdr->numberOfSections, 1);
        EXPECT_EQ(radio_hdr->sectionType, ORAN_CMSG_SECTION_TYPE_5);
        EXPECT_LE(ctx.test_buffers.at(i).size(), tight_mtu);
    }
}

TEST(CPlaneMessage, PrepareUlpiSt5EmptyExt10Fails) {
    TestContext ctx;
    auto slot_data = make_ulpi_st5_slot(2);
    auto &msg_info = slot_data.msg_infos.at(0);
    auto sections = slot_data.get_sections_mut(msg_info);
    ASSERT_FALSE(sections.empty());
    sections[0].ext10_wire = {};

    const auto result = aerial::oran::prepare_cplane_message(
            msg_info,
            sections,
            ctx.flow,
            ctx.peer,
            std::span<aerial::oran::VecBuf>{ctx.test_buffers},
            1500);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error(), make_error_code(OranErrc::Ext10BuildFailed));
}

// NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers,cppcoreguidelines-pro-type-union-access)

} // namespace

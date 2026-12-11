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

/**
 * @file oran_sample_tests.cpp
 * @brief Sample tests for ORAN library documentation
 */

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <system_error>
#include <vector>

#include <aerial-fh-driver/oran.hpp>

#include <gtest/gtest.h>
#include <tl/expected.hpp>

#include "oran/bfw_utils.hpp"
#include "oran/cplane_message.hpp"
#include "oran/cplane_types.hpp"
#include "oran/numerology.hpp"
#include "oran/vec_buf.hpp"

// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers,cppcoreguidelines-pro-type-union-access)

namespace {

TEST(OranSampleTests, BasicNumerology) {
    // example-begin basic-numerology-1
    // Create numerology from subcarrier spacing
    const auto numerology = aerial::oran::from_scs(aerial::oran::SubcarrierSpacing::Scs30Khz);

    // Access timing parameters derived from SCS
    const auto scs = numerology.subcarrier_spacing;
    const auto slots = numerology.slots_per_subframe; // 30 kHz SCS = 2 slots per 1ms subframe
    // example-end basic-numerology-1

    EXPECT_EQ(scs, aerial::oran::SubcarrierSpacing::Scs30Khz);
    EXPECT_EQ(slots, 2U);
}

TEST(OranSampleTests, SlotTimingCalculation) {
    // example-begin slot-timing-1
    const auto numerology = aerial::oran::from_scs(aerial::oran::SubcarrierSpacing::Scs30Khz);

    // Calculate timing for absolute slot number
    constexpr std::uint64_t ABSOLUTE_SLOT = 100;
    const auto timing = numerology.calculate_slot_timing(ABSOLUTE_SLOT);

    // Timing decomposed into frame, subframe, and slot
    const auto frame = timing.frame_id;
    const auto subframe = timing.subframe_id;
    const auto slot = timing.slot_id;
    // example-end slot-timing-1

    EXPECT_EQ(frame, 5U);
    EXPECT_EQ(subframe, 0U);
    EXPECT_EQ(slot, 0U);
}

TEST(OranSampleTests, SlotTimestamp) {
    // example-begin slot-timestamp-1
    const auto numerology = aerial::oran::from_scs(aerial::oran::SubcarrierSpacing::Scs30Khz);

    // Create timing for frame 10, subframe 5, slot 1
    aerial::oran::OranSlotTiming timing{};
    timing.frame_id = 10;
    timing.subframe_id = 5;
    timing.slot_id = 1;

    // Calculate absolute timestamp in nanoseconds
    const auto timestamp_ns = numerology.calculate_slot_timestamp(timing);
    // example-end slot-timestamp-1

    EXPECT_GT(timestamp_ns, 0U);
}

TEST(OranSampleTests, SubcarrierSpacingConversion) {
    // example-begin scs-conversion-1
    // Convert from kHz value
    const auto scs = aerial::oran::from_khz(60);

    // Convert to kHz value
    const auto khz = aerial::oran::to_khz(aerial::oran::SubcarrierSpacing::Scs60Khz);
    // example-end scs-conversion-1

    ASSERT_TRUE(scs.has_value());
    // NOLINTNEXTLINE(bugprone-unchecked-optional-access)
    EXPECT_EQ(*scs, aerial::oran::SubcarrierSpacing::Scs60Khz);
    EXPECT_EQ(khz, 60U);
}

TEST(OranSampleTests, BasicCPlaneMessage) {

    // example-begin basic-cplane-1
    // Create slot data container with message and sections
    aerial::oran::CPlaneSlotData slot_data{};

    // Add a section
    aerial::oran::OranCPlaneSectionInfo section{};
    section.sect_1.sectionId = 1;
    section.sect_1.startPrbc = 0;
    section.sect_1.numPrbc = 10;
    section.sect_1.beamId = 0;
    slot_data.sections.push_back(section);

    // Create message info
    aerial::oran::OranCPlaneMsgInfo msg_info{};

    // Set up radio application header
    auto &radio_hdr = msg_info.section_common_hdr.sect_1_common_hdr.radioAppHdr;
    radio_hdr.frameId = 10;
    radio_hdr.subframeId = 5;
    radio_hdr.slotId = 3;
    radio_hdr.startSymbolId = 0;
    radio_hdr.numberOfSections = 1;
    radio_hdr.sectionType = ORAN_CMSG_SECTION_TYPE_1;
    radio_hdr.dataDirection = DIRECTION_DOWNLINK;

    // Configure message properties
    msg_info.data_direction = DIRECTION_DOWNLINK;
    msg_info.num_sections = 1;
    msg_info.section_pool_offset = 0;
    msg_info.tx_window_start = 1000000ULL;
    slot_data.msg_infos.push_back(msg_info);
    // example-end basic-cplane-1

    EXPECT_EQ(slot_data.msg_infos[0].num_sections, 1);
}

TEST(OranSampleTests, CPlaneMessagePacketCreation) {
    // example-begin cplane-packets-1
    // Create slot data container
    aerial::oran::CPlaneSlotData slot_data{};

    // Add a section
    slot_data.sections.emplace_back();

    // Create message information
    aerial::oran::OranCPlaneMsgInfo msg_info{};
    msg_info.section_common_hdr.sect_1_common_hdr.radioAppHdr.sectionType =
            ORAN_CMSG_SECTION_TYPE_1;
    msg_info.section_common_hdr.sect_1_common_hdr.radioAppHdr.numberOfSections = 1;
    msg_info.section_common_hdr.sect_1_common_hdr.radioAppHdr.dataDirection = DIRECTION_DOWNLINK;
    msg_info.data_direction = DIRECTION_DOWNLINK;
    msg_info.num_sections = 1;
    msg_info.section_pool_offset = 0;
    slot_data.msg_infos.push_back(msg_info);

    // Set up flow and peer for packet generation
    aerial::oran::PacketHeaderTemplate header_template{};
    header_template.ecpri.ecpriVersion = ORAN_DEF_ECPRI_VERSION;
    header_template.ecpri.ecpriMessage = ECPRI_MSG_TYPE_RTC;

    aerial::oran::OranFlow flow(header_template, /*antenna_port_index=*/0);
    aerial::oran::OranPeer peer;

    // Allocate output buffers
    std::vector<aerial::oran::VecBuf> buffers(5, aerial::oran::VecBuf(1500));
    constexpr std::uint16_t MTU = 1500;

    // Get message and sections
    auto &first_msg = slot_data.msg_infos[0];
    auto sections = slot_data.get_sections(first_msg);

    // Create C-plane packets
    const auto result = aerial::oran::prepare_cplane_message(
            first_msg, sections, flow, peer, std::span<aerial::oran::VecBuf>{buffers}, MTU);
    // example-end cplane-packets-1
    ASSERT_TRUE(result.has_value()) << result.error().message();
    const auto packet_count = *result;

    EXPECT_EQ(packet_count, 1);
    EXPECT_GT(buffers[0].size(), 0);
}

TEST(OranSampleTests, CountCPlanePackets) {
    // example-begin count-packets-1
    // Create slot data container
    aerial::oran::CPlaneSlotData slot_data{};

    // Add 5 sections
    for (int i = 0; i < 5; ++i) {
        slot_data.sections.emplace_back();
    }

    // Create message information
    aerial::oran::OranCPlaneMsgInfo msg_info{};
    msg_info.section_common_hdr.sect_1_common_hdr.radioAppHdr.sectionType =
            ORAN_CMSG_SECTION_TYPE_1;
    msg_info.section_common_hdr.sect_1_common_hdr.radioAppHdr.numberOfSections = 5;
    msg_info.num_sections = 5;
    msg_info.section_pool_offset = 0;
    msg_info.port_mask = 1; // Single antenna port
    slot_data.msg_infos.push_back(msg_info);

    // Predict packet count before allocation
    constexpr std::uint16_t MTU = 1500;

    const auto count_result = aerial::oran::count_cplane_packets(slot_data, MTU);
    // example-end count-packets-1
    ASSERT_TRUE(count_result.has_value()) << count_result.error().message();
    const auto predicted_count = count_result->num_packets;

    EXPECT_GE(predicted_count, 1);
}

TEST(OranSampleTests, VecBufUsage) {
    // example-begin vec-buf-1
    // Create a vector-based buffer
    constexpr std::size_t BUFFER_SIZE = 1500;
    aerial::oran::VecBuf buffer(BUFFER_SIZE);

    // Access buffer properties
    const auto capacity = buffer.capacity();
    const auto initial_size = buffer.size();

    // Set data size
    buffer.set_size(100);
    const auto new_size = buffer.size();

    // Access buffer data
    auto *data_ptr = buffer.data();
    // example-end vec-buf-1

    EXPECT_EQ(capacity, BUFFER_SIZE);
    EXPECT_EQ(initial_size, 0);
    EXPECT_EQ(new_size, 100);
    EXPECT_NE(data_ptr, nullptr);
}

TEST(OranSampleTests, BufferTimestamp) {
    // example-begin buffer-timestamp-1
    aerial::oran::VecBuf buffer(1500);

    // Set timestamp on buffer
    constexpr std::uint64_t TIMESTAMP = 1234567890ULL;
    buffer.set_timestamp(TIMESTAMP);

    // Check timestamp was set
    const auto has_timestamp = buffer.has_timestamp();
    const auto timestamp_value = buffer.get_timestamp();
    // example-end buffer-timestamp-1

    EXPECT_TRUE(has_timestamp);
    EXPECT_EQ(timestamp_value, TIMESTAMP);
}

} // namespace

// NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers,cppcoreguidelines-pro-type-union-access)

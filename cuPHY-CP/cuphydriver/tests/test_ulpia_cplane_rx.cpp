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

// The O-RU's uplink C-plane in the ULPI-A RX queue: packet classification and counter choice.
//
// The frames are written byte by byte from the eCPRI common header and the O-RAN CUS radio
// application common header (Tables 7.4.11-1 and 7.4.12-1), so they share no layout code with
// oran.hpp.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

#include "ulpi_profile.hpp"
#include "ulpia_cplane_rx.hpp"

namespace {

// Frame offsets: Ethernet header (14) and VLAN tag (4), then the eCPRI common header: revision
// and concatenation (1), message type (1), payload size (2, big endian). Then RTC ID (2) and
// sequence ID (2), then the radio application common header: dataDirection, payloadVersion and
// filterIndex (1), frameId (1), subframeId, slotId and startSymbolId (2), numberOfSections (1),
// sectionType (1).
constexpr std::size_t kEcpriOffset       = 18;
constexpr std::size_t kMsgTypeOffset     = kEcpriOffset + 1;
constexpr std::size_t kPayloadSizeOffset = kEcpriOffset + 2;
constexpr std::size_t kRadioHdrOffset    = kEcpriOffset + 8;
constexpr std::size_t kSectionTypeOffset = kRadioHdrOffset + 5;
constexpr std::size_t kFrameBytes        = 64;

// eCPRI message types.
constexpr uint8_t kIqData         = 0x00;
constexpr uint8_t kBitSequence    = 0x01;
constexpr uint8_t kRealTimeCtrl   = 0x02;
constexpr uint8_t kOneWayDelayMsr = 0x05;

using Frame = std::array<uint8_t, kFrameBytes>;

Frame make_frame(const uint8_t msg_type, const uint16_t ecpri_payload, const uint8_t section_type)
{
    Frame frame{};
    frame[kEcpriOffset]           = 0x10;  // eCPRI revision 1, no concatenation
    frame[kMsgTypeOffset]         = msg_type;
    frame[kPayloadSizeOffset]     = static_cast<uint8_t>(ecpri_payload >> 8U);
    frame[kPayloadSizeOffset + 1] = static_cast<uint8_t>(ecpri_payload & 0xFFU);
    frame[kRadioHdrOffset]        = 0x10;  // uplink, payloadVersion 1, filterIndex 0
    frame[kSectionTypeOffset]     = section_type;
    return frame;
}

struct ClassifyCase
{
    const char*       name;
    uint8_t           msg_type;
    uint16_t          ecpri_payload;
    uint8_t           section_type;
    ulpia_rx_msg_kind expected;
};

class UlpiaClassifyRxMsg : public ::testing::TestWithParam<ClassifyCase>
{
};

TEST_P(UlpiaClassifyRxMsg, KindFromEcpriTypeAndSectionType)
{
    const ClassifyCase& c     = GetParam();
    Frame               frame = make_frame(c.msg_type, c.ecpri_payload, c.section_type);
    EXPECT_EQ(ulpia_classify_rx_msg(frame.data()), c.expected);
}

// The minimum C-plane payload is RTC ID (2) + sequence ID (2) + the common header through
// sectionType (6) = 10 bytes.
INSTANTIATE_TEST_SUITE_P(
    WireCases, UlpiaClassifyRxMsg,
    ::testing::Values(
        // U-plane: the byte at the C-plane sectionType offset is IQ data and is not read.
        ClassifyCase{"IqDataIsUplane", kIqData, 1000, 9, ulpia_rx_msg_kind::uplane},
        ClassifyCase{"Section9", kRealTimeCtrl, 30, 9, ulpia_rx_msg_kind::st9},
        ClassifyCase{"Section10", kRealTimeCtrl, 52, 10, ulpia_rx_msg_kind::st10},
        ClassifyCase{"Section10MinimumPayload", kRealTimeCtrl, 10, 10, ulpia_rx_msg_kind::st10},
        ClassifyCase{"Section9OneByteShort", kRealTimeCtrl, 9, 9, ulpia_rx_msg_kind::other},
        ClassifyCase{"Section9EmptyPayload", kRealTimeCtrl, 0, 9, ulpia_rx_msg_kind::other},
        // Section types the O-DU sends, never the O-RU.
        ClassifyCase{"Section1", kRealTimeCtrl, 30, 1, ulpia_rx_msg_kind::other},
        ClassifyCase{"Section5", kRealTimeCtrl, 30, 5, ulpia_rx_msg_kind::other},
        ClassifyCase{"BitSequence", kBitSequence, 30, 9, ulpia_rx_msg_kind::other},
        ClassifyCase{"OneWayDelayMeasurement", kOneWayDelayMsr, 30, 10, ulpia_rx_msg_kind::other}),
    [](const ::testing::TestParamInfo<ClassifyCase>& param_info) { return std::string(param_info.param.name); });

struct CounterCase
{
    const char*             name;
    ulpia_rx_msg_kind       kind;
    int32_t                 slot_diff;
    ulpia_cplane_rx_counter expected;
};

class UlpiaCplaneRxCounter : public ::testing::TestWithParam<CounterCase>
{
};

TEST_P(UlpiaCplaneRxCounter, CounterFromKindAndSlot)
{
    const CounterCase& c = GetParam();
    EXPECT_EQ(ulpia_cplane_rx_counter_for(c.kind, c.slot_diff), c.expected);
}

INSTANTIATE_TEST_SUITE_P(
    SlotCases, UlpiaCplaneRxCounter,
    ::testing::Values(
        CounterCase{"Section9ThisSlot", ulpia_rx_msg_kind::st9, 0, ulpia_cplane_rx_counter::st9},
        CounterCase{"Section10ThisSlot", ulpia_rx_msg_kind::st10, 0, ulpia_cplane_rx_counter::st10},
        CounterCase{"Section9NextSlot", ulpia_rx_msg_kind::st9, 1, ulpia_cplane_rx_counter::next_slot_st9},
        CounterCase{"Section10TwoSlotsAhead", ulpia_rx_msg_kind::st10, 2, ulpia_cplane_rx_counter::next_slot_st10},
        CounterCase{"Section9EarlierSlot", ulpia_rx_msg_kind::st9, -1, ulpia_cplane_rx_counter::dropped},
        CounterCase{"Section10EarlierSlot", ulpia_rx_msg_kind::st10, -1, ulpia_cplane_rx_counter::dropped},
        CounterCase{"OtherThisSlot", ulpia_rx_msg_kind::other, 0, ulpia_cplane_rx_counter::dropped},
        CounterCase{"OtherNextSlot", ulpia_rx_msg_kind::other, 1, ulpia_cplane_rx_counter::dropped},
        CounterCase{"UplaneIsNotCounted", ulpia_rx_msg_kind::uplane, 0, ulpia_cplane_rx_counter::dropped}),
    [](const ::testing::TestParamInfo<CounterCase>& param_info) { return std::string(param_info.param.name); });

static_assert(ulpia_cplane_rx_counter_for(ulpia_rx_msg_kind::st9, 0) == ulpia_cplane_rx_counter::st9,
              "the counter choice must stay usable in constant expressions");

TEST(UlpiaCplaneRx, OnlyALaterSlotsReportHoldsTheRxBatch)
{
    EXPECT_FALSE(ulpia_cplane_rx_is_later_slot(ulpia_cplane_rx_counter::st9));
    EXPECT_FALSE(ulpia_cplane_rx_is_later_slot(ulpia_cplane_rx_counter::st10));
    EXPECT_TRUE(ulpia_cplane_rx_is_later_slot(ulpia_cplane_rx_counter::next_slot_st9));
    EXPECT_TRUE(ulpia_cplane_rx_is_later_slot(ulpia_cplane_rx_counter::next_slot_st10));
    EXPECT_FALSE(ulpia_cplane_rx_is_later_slot(ulpia_cplane_rx_counter::dropped));
}

// The kernel takes a C-plane message's slot from the U-plane accessors. Both common headers start
// with the same fields: dataDirection, payloadVersion and filterIndex (1), frameId (1), then
// subframeId (4 bits), slotId (6 bits) and the symbol (6 bits).
TEST(UlpiaCplaneRx, UplaneAccessorsReadTheCplaneFrameSubframeAndSlot)
{
    Frame frame                = make_frame(kRealTimeCtrl, 30, 9);
    frame[kRadioHdrOffset + 1] = 0xA5;  // frameId 165
    frame[kRadioHdrOffset + 2] = 0x78;  // subframeId 7 (0111), slotId 33 (10 0001), startSymbolId 2 (00 0010):
    frame[kRadioHdrOffset + 3] = 0x42;  // 0111 1000 0100 0010
    EXPECT_EQ(oran_umsg_get_frame_id(frame.data()), 165);
    EXPECT_EQ(oran_umsg_get_subframe_id(frame.data()), 7);
    EXPECT_EQ(oran_umsg_get_slot_id(frame.data()), 33);
}

TEST(UlpiaCplaneRx, OruSendsUplinkCplaneWhenSinrOrRrmReportsAreEnabled)
{
    ulpi_profile_config profile{};
    EXPECT_FALSE(profile.oru_sends_uplink_cplane());

    profile.sinr_reporting_enabled = true;
    EXPECT_TRUE(profile.oru_sends_uplink_cplane());

    profile.sinr_reporting_enabled = false;
    profile.rrm_meas_enabled       = {ulpi_rrm_meas::ue_tae};
    EXPECT_TRUE(profile.oru_sends_uplink_cplane());

    profile.sinr_reporting_enabled = true;
    EXPECT_TRUE(profile.oru_sends_uplink_cplane());
}

} // namespace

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

// Section Type 9 (post-equalization SINR) and Section Type 10 (RRM measurement) wire format.
//
// The golden byte arrays are written by hand from the O-RAN CUS tables (Table 7.4.11-1 for ST9,
// Tables 7.4.12-1 to 7.4.12-4 for ST10), so they do not share any layout code with oran.hpp.
// Decode tests read them through the oran.hpp structs and read helpers; encode tests build them
// with the pack helpers and compare the bytes.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "aerial-fh-driver/oran.hpp"

namespace {

// Copy wire bytes into a packed wire struct for decoding (no pointer punning in the test).
template <typename T>
T load(const uint8_t* bytes)
{
    T value{};
    std::memcpy(&value, bytes, sizeof(T));
    return value;
}

// ST9 message, eCPRI transport header excluded. Two sections, one SINR value per PRB
// (numSinrPerPrb code 0), uncompressed 16-bit values.
constexpr std::array<uint8_t, 26> kSt9Message{
    // Common header
    0x11,       // dataDirection 0 (UL), payloadVersion 1, filterIndex 1
    0x2A,       // frameId 42
    0x34, 0x40, // subframeId 3, slotId 17, symbolId 0
    0x02,       // numberOfSections 2
    0x09,       // sectionType 9
    0x00,       // numSinrPerPrb code 0 (one value per PRB), oruControlSinrSlotMaskId 0
    0x00,       // reserved
    // Section A: sectionId 0x123, rb 0, symInc 0, startPrbu 21, numPrbu 2
    0x12, 0x30, 0x15, 0x02,
    0x0F, 0xA0, // PRB 21: 4000
    0xFF, 0x38, // PRB 22: -200
    // Section B: sectionId 0x124, rb 0, symInc 0, startPrbu 0, numPrbu 0 (all PRBs of the carrier)
    0x12, 0x40, 0x00, 0x00,
    0x00, 0x01, // PRB 0: 1
    0x7F, 0xFF, // PRB 1: 32767
    0x80, 0x00, // PRB 2: 0x8000
};
constexpr uint16_t kSt9CarrierPrbs = 3; // Small carrier so section B stays short

// ST10 message, eCPRI transport header excluded. One section with three chained reports.
constexpr std::array<uint8_t, 40> kSt10Message{
    // Common header
    0x10,       // dataDirection 0 (UL), payloadVersion 1, reserved 0
    0x2A,       // frameId 42
    0x34, 0x42, // subframeId 3, slotId 17, startSymbolId 2
    0x01,       // numberOfSections 1
    0x0A,       // sectionType 10
    0x00, 0x00, // reserved
    // Section: sectionId 0x123, rb 0, reserved 0, startPrbc 21, numPrbc 31
    0x12, 0x30, 0x15, 0x1F,
    0xFF, 0xFC, // reMask 0xFFF, numSymbol 12
    0x00, 0x08, // ef 0, ueId 8
    // Report 1: mf 1, MEAS_UE_TAE, measDataSize 2 words
    0x81, 0x00, 0x00, 0x02,
    0xFF, 0xFD, // ueTae -3
    0x00, 0x00, // reserved
    // Report 2: mf 1, MEAS_UE_LAYER_POWER, measDataSize 2 words (two layers)
    0x82, 0x00, 0x00, 0x02,
    0xFE, 0x38, // layer 0: -456 (-45.6 dBm/PRB)
    0x80, 0x00, // layer 1: invalid measurement result
    // Report 3: mf 0, MEAS_UE_FREQ_OFFSET, measDataSize 2 words
    0x03, 0x00, 0x00, 0x02,
    0x75, 0x30, // ueFreqOffset +30000
    0x8A, 0xD0, // currUeFreqOffset -30000
};

// Section fields with every field non-zero, so a swapped or truncated field shows up:
// sectionId 0xABC, rb 1, symInc 1 (ST9) / reserved 0 (ST10), startPrbu/startPrbc 677 (uses bits 9:8),
// numPrbu/numPrbc 90; ST10 also reMask 0xA5A, numSymbol 3, ef 1, ueId 0x1234.
constexpr std::array<uint8_t, 4> kSt9SectionAllFields{0xAB, 0xCE, 0xA5, 0x5A};
constexpr std::array<uint8_t, 8> kSt10SectionAllFields{0xAB, 0xCA, 0xA5, 0x5A, 0xA5, 0xA3, 0x92, 0x34};

constexpr std::size_t kCommonHdrBytes = 8;

// The numSinrPerPrb code table (O-RAN CUS Table 7.5.2.19-1), checked at compile time.
static_assert(oran_cmsg_sect9_sinr_values_per_prb(0) == 1);
static_assert(oran_cmsg_sect9_sinr_values_per_prb(1) == 2);
static_assert(oran_cmsg_sect9_sinr_values_per_prb(2) == 3);
static_assert(oran_cmsg_sect9_sinr_values_per_prb(3) == 4);
static_assert(oran_cmsg_sect9_sinr_values_per_prb(4) == 6);
static_assert(oran_cmsg_sect9_sinr_values_per_prb(5) == 12);
static_assert(oran_cmsg_sect9_sinr_values_per_prb(6) == 0);
static_assert(oran_cmsg_sect9_sinr_values_per_prb(7) == 0);

TEST(OranSt9, CommonHeaderDecode)
{
    const auto hdr = load<oran_cmsg_sect9_common_hdr>(kSt9Message.data());
    EXPECT_EQ(hdr.radioAppHdr.frameId, 42U);
    EXPECT_EQ(hdr.radioAppHdr.numberOfSections, 2U);
    EXPECT_EQ(hdr.radioAppHdr.sectionType, uint8_t{ORAN_CMSG_SECTION_TYPE_9});
    EXPECT_EQ(hdr.numSinrPerPrb.get(), 0U);
    EXPECT_EQ(hdr.oruControlSinrSlotMaskId.get(), 0U);
}

TEST(OranSt9, NumSinrPerPrbAndSlotMaskShareOneOctet)
{
    // numSinrPerPrb code 5 (12 values per PRB) in the top 3 bits, oruControlSinrSlotMaskId 3 below.
    constexpr std::array<uint8_t, 8> bytes{0x11, 0x2A, 0x34, 0x40, 0x01, 0x09, 0xA3, 0x00};
    const auto hdr = load<oran_cmsg_sect9_common_hdr>(bytes.data());
    EXPECT_EQ(hdr.numSinrPerPrb.get(), 5U);
    EXPECT_EQ(hdr.oruControlSinrSlotMaskId.get(), 3U);
}

TEST(OranSt9, SectionsAndSinrValuesDecode)
{
    const uint8_t* msg = kSt9Message.data();
    const auto     hdr = load<oran_cmsg_sect9_common_hdr>(msg);
    const uint8_t  per_prb = oran_cmsg_sect9_sinr_values_per_prb(hdr.numSinrPerPrb.get());
    ASSERT_EQ(per_prb, 1U);

    std::size_t offset = kCommonHdrBytes;

    const auto a = load<oran_cmsg_sect9>(msg + offset);
    EXPECT_EQ(a.sectionId.get(), 0x123U);
    EXPECT_EQ(a.rb.get(), 0U);
    EXPECT_EQ(a.symInc.get(), 0U);
    EXPECT_EQ(a.startPrbu.get(), 21U);
    const uint16_t a_prbs = oran_cmsg_sect9_num_prb(static_cast<uint8_t>(a.numPrbu.get()), kSt9CarrierPrbs);
    ASSERT_EQ(a_prbs, 2U);
    EXPECT_EQ(oran_cmsg_get_meas_value(msg + offset + 4), 4000);
    EXPECT_EQ(oran_cmsg_get_meas_value(msg + offset + 6), -200);
    offset += oran_cmsg_sect9_section_size_uncompressed(a_prbs, per_prb);
    ASSERT_EQ(offset, 16U);

    const auto b = load<oran_cmsg_sect9>(msg + offset);
    EXPECT_EQ(b.sectionId.get(), 0x124U);
    EXPECT_EQ(b.startPrbu.get(), 0U);
    const uint16_t b_prbs = oran_cmsg_sect9_num_prb(static_cast<uint8_t>(b.numPrbu.get()), kSt9CarrierPrbs);
    ASSERT_EQ(b_prbs, kSt9CarrierPrbs);
    EXPECT_EQ(oran_cmsg_get_meas_value(msg + offset + 4), 1);
    EXPECT_EQ(oran_cmsg_get_meas_value(msg + offset + 6), 32767);
    EXPECT_EQ(oran_cmsg_get_meas_value(msg + offset + 8), -32768);
    offset += oran_cmsg_sect9_section_size_uncompressed(b_prbs, per_prb);

    // No padding between sections: the last one ends exactly at the end of the message.
    EXPECT_EQ(offset, kSt9Message.size());
}

TEST(OranSt9, SectionDecodeAllFieldsNonZero)
{
    const auto s = load<oran_cmsg_sect9>(kSt9SectionAllFields.data());
    EXPECT_EQ(s.sectionId.get(), 0xABCU);
    EXPECT_EQ(s.rb.get(), 1U);
    EXPECT_EQ(s.symInc.get(), 1U);
    EXPECT_EQ(s.startPrbu.get(), 677U);
    EXPECT_EQ(s.numPrbu.get(), 90U);
}

TEST(OranSt9, SectionDecodeSingleBits)
{
    constexpr std::array<uint8_t, 4> rb_only{0x00, 0x08, 0x00, 0x00};
    constexpr std::array<uint8_t, 4> sym_inc_only{0x00, 0x04, 0x00, 0x00};
    const auto rb = load<oran_cmsg_sect9>(rb_only.data());
    EXPECT_EQ(rb.rb.get(), 1U);
    EXPECT_EQ(rb.symInc.get(), 0U);
    EXPECT_EQ(rb.startPrbu.get(), 0U);
    const auto sym_inc = load<oran_cmsg_sect9>(sym_inc_only.data());
    EXPECT_EQ(sym_inc.rb.get(), 0U);
    EXPECT_EQ(sym_inc.symInc.get(), 1U);
    EXPECT_EQ(sym_inc.startPrbu.get(), 0U);
}

TEST(OranSt9, SectionPackMatchesWire)
{
    std::array<uint8_t, 4> bytes{};
    oran_cmsg_sect9_pack({.sectionId = 0x123, .rb = 0, .symInc = 0, .startPrbu = 21, .numPrbu = 2}, bytes.data());
    EXPECT_EQ(bytes, (std::array<uint8_t, 4>{0x12, 0x30, 0x15, 0x02}));

    oran_cmsg_sect9_pack({.sectionId = 0xABC, .rb = 1, .symInc = 1, .startPrbu = 677, .numPrbu = 90}, bytes.data());
    EXPECT_EQ(bytes, kSt9SectionAllFields);
}

TEST(OranSt9, CommonHeaderPackMatchesWire)
{
    std::array<uint8_t, 8> bytes{};
    oran_cmsg_sect9_common_hdr_pack(
        {.filterIndex = 1, .frameId = 0x2A, .subframeId = 3, .slotId = 17, .startSymbolId = 0, .numberOfSections = 1},
        5, 3, bytes.data());
    EXPECT_EQ(bytes, (std::array<uint8_t, 8>{0x11, 0x2A, 0x34, 0x40, 0x01, 0x09, 0xA3, 0x00}));
}

TEST(OranSt9, WholeMessagePackMatchesWire)
{
    // The header and both sections built in one function: the pattern that a Bitfield-based
    // encoder gets wrong under strict aliasing.
    std::array<uint8_t, kSt9Message.size()> msg{};
    oran_cmsg_sect9_common_hdr_pack(
        {.filterIndex = 1, .frameId = 0x2A, .subframeId = 3, .slotId = 17, .startSymbolId = 0, .numberOfSections = 2},
        0, 0, msg.data());
    oran_cmsg_sect9_pack({.sectionId = 0x123, .rb = 0, .symInc = 0, .startPrbu = 21, .numPrbu = 2}, msg.data() + 8);
    oran_put_be16(msg.data() + 12, 4000);
    oran_put_be16(msg.data() + 14, static_cast<uint16_t>(-200));
    oran_cmsg_sect9_pack({.sectionId = 0x124, .rb = 0, .symInc = 0, .startPrbu = 0, .numPrbu = 0}, msg.data() + 16);
    oran_put_be16(msg.data() + 20, 1);
    oran_put_be16(msg.data() + 22, 32767);
    oran_put_be16(msg.data() + 24, 0x8000);
    EXPECT_EQ(msg, kSt9Message);
}

TEST(OranSt9, NumPrbZeroMeansWholeCarrier)
{
    EXPECT_EQ(oran_cmsg_sect9_num_prb(0, 273), 273U);
    EXPECT_EQ(oran_cmsg_sect9_num_prb(255, 273), 255U);
    EXPECT_EQ(oran_cmsg_sect9_num_prb(1, 273), 1U);
}

TEST(OranSt9, UncompressedSectionSize)
{
    EXPECT_EQ(oran_cmsg_sect9_section_size_uncompressed(2, 1), 8U);
    EXPECT_EQ(oran_cmsg_sect9_section_size_uncompressed(273, 1), 550U);
    EXPECT_EQ(oran_cmsg_sect9_section_size_uncompressed(2, 12), 52U);
}

TEST(OranSt9, SectionSizeIsZeroWithoutPerPrbLayout)
{
    // numSinrPerPrb code 6 (one value per section) and code 7 (reserved) have no per-PRB layout.
    EXPECT_EQ(oran_cmsg_sect9_section_size_uncompressed(2, oran_cmsg_sect9_sinr_values_per_prb(6)), 0U);
    EXPECT_EQ(oran_cmsg_sect9_section_size_uncompressed(2, oran_cmsg_sect9_sinr_values_per_prb(7)), 0U);
}

TEST(OranSt9, FieldsOffsetFollowsCplaneHeader)
{
    // A full packet: Ethernet + VLAN + eCPRI transport header, then the ST9 message.
    std::array<uint8_t, ORAN_CMSG_HDR_OFFSET + kSt9Message.size()> pkt{};
    std::memcpy(pkt.data() + ORAN_CMSG_HDR_OFFSET, kSt9Message.data(), kSt9Message.size());

    EXPECT_EQ(oran_cmsg_get_section_type(pkt.data()), uint8_t{ORAN_CMSG_SECTION_TYPE_9});
    EXPECT_EQ(oran_cmsg_get_frame_id(pkt.data()), 42U);
    EXPECT_EQ(oran_cmsg_get_subframe_id(pkt.data()), 3U);
    EXPECT_EQ(oran_cmsg_get_slot_id(pkt.data()), 17U);
    EXPECT_EQ(ORAN_CMSG_SECT9_FIELDS_OFFSET, ORAN_CMSG_HDR_OFFSET + kCommonHdrBytes);
    const auto first = load<oran_cmsg_sect9>(pkt.data() + ORAN_CMSG_SECT9_FIELDS_OFFSET);
    EXPECT_EQ(first.sectionId.get(), 0x123U);
}

TEST(OranSt10, SectionDecode)
{
    const auto hdr = load<oran_cmsg_sect10_common_hdr>(kSt10Message.data());
    EXPECT_EQ(hdr.radioAppHdr.sectionType, uint8_t{ORAN_CMSG_SECTION_TYPE_10});
    EXPECT_EQ(hdr.radioAppHdr.startSymbolId.get(), 2U);
    EXPECT_EQ(hdr.radioAppHdr.numberOfSections, 1U);

    const auto s = load<oran_cmsg_sect10>(kSt10Message.data() + kCommonHdrBytes);
    EXPECT_EQ(s.sectionId.get(), 0x123U);
    EXPECT_EQ(s.rb.get(), 0U);
    EXPECT_EQ(s.startPrbc.get(), 21U);
    EXPECT_EQ(s.numPrbc.get(), 31U);
    EXPECT_EQ(s.reMask.get(), 0xFFFU);
    EXPECT_EQ(s.numSymbol.get(), 12U);
    EXPECT_EQ(s.ef.get(), 0U);
    EXPECT_EQ(s.ueId.get(), 8U);
}

TEST(OranSt10, SectionDecodeAllFieldsNonZero)
{
    const auto s = load<oran_cmsg_sect10>(kSt10SectionAllFields.data());
    EXPECT_EQ(s.sectionId.get(), 0xABCU);
    EXPECT_EQ(s.rb.get(), 1U);
    EXPECT_EQ(s.reserved.get(), 0U);
    EXPECT_EQ(s.startPrbc.get(), 677U);
    EXPECT_EQ(s.numPrbc.get(), 90U);
    EXPECT_EQ(s.reMask.get(), 0xA5AU);
    EXPECT_EQ(s.numSymbol.get(), 3U);
    EXPECT_EQ(s.ef.get(), 1U);
    EXPECT_EQ(s.ueId.get(), 0x1234U);
}

TEST(OranSt10, ReservedBitDecodesAlone)
{
    constexpr std::array<uint8_t, 8> reserved_only{0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
    const auto s = load<oran_cmsg_sect10>(reserved_only.data());
    EXPECT_EQ(s.reserved.get(), 1U);
    EXPECT_EQ(s.rb.get(), 0U);
    EXPECT_EQ(s.startPrbc.get(), 0U);
}

TEST(OranSt10, SectionPackMatchesWire)
{
    std::array<uint8_t, 8> bytes{};
    oran_cmsg_sect10_pack({.sectionId = 0x123, .rb = 0, .startPrbc = 21, .numPrbc = 31, .reMask = 0xFFF,
                           .numSymbol = 12, .ef = 0, .ueId = 8},
                          bytes.data());
    EXPECT_EQ(bytes, (std::array<uint8_t, 8>{0x12, 0x30, 0x15, 0x1F, 0xFF, 0xFC, 0x00, 0x08}));

    oran_cmsg_sect10_pack({.sectionId = 0xABC, .rb = 1, .startPrbc = 677, .numPrbc = 90, .reMask = 0xA5A,
                           .numSymbol = 3, .ef = 1, .ueId = 0x1234},
                          bytes.data());
    EXPECT_EQ(bytes, kSt10SectionAllFields);
}

TEST(OranSt10, CommonHeaderPackClearsFilterIndex)
{
    // filterIndex is reserved in Section Type 10: the packer writes 0 for any value the caller sets.
    std::array<uint8_t, 8> bytes{};
    oran_cmsg_sect10_common_hdr_pack(
        {.filterIndex = 0xF, .frameId = 0x2A, .subframeId = 3, .slotId = 17, .startSymbolId = 2, .numberOfSections = 1},
        bytes.data());
    EXPECT_EQ(bytes, (std::array<uint8_t, 8>{0x10, 0x2A, 0x34, 0x42, 0x01, 0x0A, 0x00, 0x00}));
}

TEST(OranSt10, WholeMessagePackMatchesWire)
{
    std::array<uint8_t, kSt10Message.size()> msg{};
    oran_cmsg_sect10_common_hdr_pack(
        {.filterIndex = 0, .frameId = 0x2A, .subframeId = 3, .slotId = 17, .startSymbolId = 2, .numberOfSections = 1},
        msg.data());
    oran_cmsg_sect10_pack({.sectionId = 0x123, .rb = 0, .startPrbc = 21, .numPrbc = 31, .reMask = 0xFFF,
                           .numSymbol = 12, .ef = 0, .ueId = 8},
                          msg.data() + 8);
    oran_cmsg_sect10_meas_hdr_pack(ORAN_CMSG_MEAS_TYPE_UE_TAE, true, 2, msg.data() + 16);
    oran_put_be16(msg.data() + 20, static_cast<uint16_t>(-3));
    oran_cmsg_sect10_meas_hdr_pack(ORAN_CMSG_MEAS_TYPE_UE_LAYER_POWER, true, 2, msg.data() + 24);
    oran_put_be16(msg.data() + 28, static_cast<uint16_t>(-456));
    oran_put_be16(msg.data() + 30, 0x8000);
    oran_cmsg_sect10_meas_hdr_pack(ORAN_CMSG_MEAS_TYPE_UE_FREQ_OFFSET, false, 2, msg.data() + 32);
    oran_put_be16(msg.data() + 36, 30000);
    oran_put_be16(msg.data() + 38, static_cast<uint16_t>(-30000));
    EXPECT_EQ(msg, kSt10Message);
}

TEST(OranSt10, ChainedReportsDecode)
{
    const uint8_t* report = kSt10Message.data() + kCommonHdrBytes + sizeof(oran_cmsg_sect10);

    // Report 1: UE timing advance error.
    EXPECT_EQ(oran_cmsg_sect10_meas_type(report), uint8_t{ORAN_CMSG_MEAS_TYPE_UE_TAE});
    EXPECT_TRUE(oran_cmsg_sect10_meas_more(report));
    ASSERT_EQ(oran_cmsg_sect10_meas_size_bytes(report), 8U);
    EXPECT_EQ(oran_cmsg_get_meas_value(oran_cmsg_sect10_meas_data(report)), -3);
    report += oran_cmsg_sect10_meas_size_bytes(report);

    // Report 2: one power value per layer; layer 1 is the invalid-result value.
    EXPECT_EQ(oran_cmsg_sect10_meas_type(report), uint8_t{ORAN_CMSG_MEAS_TYPE_UE_LAYER_POWER});
    EXPECT_TRUE(oran_cmsg_sect10_meas_more(report));
    ASSERT_EQ(oran_cmsg_sect10_meas_size_bytes(report), 8U);
    const int16_t layer0 = oran_cmsg_get_meas_value(oran_cmsg_sect10_meas_data(report));
    const int16_t layer1 = oran_cmsg_get_meas_value(oran_cmsg_sect10_meas_data(report) + 2);
    EXPECT_EQ(layer0, -456);
    EXPECT_TRUE(oran_cmsg_meas_value_is_valid(layer0));
    EXPECT_FALSE(oran_cmsg_meas_value_is_valid(layer1));
    report += oran_cmsg_sect10_meas_size_bytes(report);

    // Report 3: UE frequency offset, the last report (mf = 0).
    EXPECT_EQ(oran_cmsg_sect10_meas_type(report), uint8_t{ORAN_CMSG_MEAS_TYPE_UE_FREQ_OFFSET});
    EXPECT_FALSE(oran_cmsg_sect10_meas_more(report));
    ASSERT_EQ(oran_cmsg_sect10_meas_size_bytes(report), 8U);
    EXPECT_EQ(oran_cmsg_get_meas_value(oran_cmsg_sect10_meas_data(report)), 30000);
    EXPECT_EQ(oran_cmsg_get_meas_value(oran_cmsg_sect10_meas_data(report) + 2), -30000);
    report += oran_cmsg_sect10_meas_size_bytes(report);

    EXPECT_EQ(report, kSt10Message.data() + kSt10Message.size());
}

TEST(OranSt10, ReportSizeIncludesPadding)
{
    // Three layers: 4-byte header + 3 x 2 bytes = 10 bytes, padded to 3 words.
    constexpr std::array<uint8_t, 4> hdr{0x02, 0x00, 0x00, 0x03};
    EXPECT_EQ(oran_cmsg_sect10_meas_size_bytes(hdr.data()), 12U);
    EXPECT_FALSE(oran_cmsg_sect10_meas_more(hdr.data()));
}

TEST(OranSt10, ReservedReportSizeIsZero)
{
    // measDataSize 0 and 0x4000 or more are reserved; 0x3FFF is the largest report.
    constexpr std::array<uint8_t, 4> size_zero{0x81, 0x00, 0x00, 0x00};
    constexpr std::array<uint8_t, 4> size_0x4000{0x81, 0x00, 0x40, 0x00};
    constexpr std::array<uint8_t, 4> size_max{0x81, 0x00, 0x3F, 0xFF};
    EXPECT_EQ(oran_cmsg_sect10_meas_size_bytes(size_zero.data()), 0U);
    EXPECT_EQ(oran_cmsg_sect10_meas_size_bytes(size_0x4000.data()), 0U);
    EXPECT_EQ(oran_cmsg_sect10_meas_size_bytes(size_max.data()), 65532U);
}

TEST(OranSt10, ReportHeaderPackMatchesWire)
{
    std::array<uint8_t, 4> bytes{};
    oran_cmsg_sect10_meas_hdr_pack(ORAN_CMSG_MEAS_TYPE_UE_LAYER_POWER, true, 2, bytes.data());
    EXPECT_EQ(bytes, (std::array<uint8_t, 4>{0x82, 0x00, 0x00, 0x02}));
}

TEST(OranMeasValue, TwosComplementAndInvalidValue)
{
    constexpr std::array<uint8_t, 2> minus_one{0xFF, 0xFF};
    constexpr std::array<uint8_t, 2> max_value{0x7F, 0xFF};
    constexpr std::array<uint8_t, 2> invalid{0x80, 0x00};
    EXPECT_EQ(oran_cmsg_get_meas_value(minus_one.data()), -1);
    EXPECT_EQ(oran_cmsg_get_meas_value(max_value.data()), 32767);
    EXPECT_EQ(oran_cmsg_get_meas_value(invalid.data()), -32768);
    EXPECT_TRUE(oran_cmsg_meas_value_is_valid(0));
    EXPECT_TRUE(oran_cmsg_meas_value_is_valid(-1));
    EXPECT_FALSE(oran_cmsg_meas_value_is_valid(oran_cmsg_get_meas_value(invalid.data())));
}

TEST(OranBe16, NetworkByteOrder)
{
    constexpr std::array<uint8_t, 2> bytes{0x12, 0x34};
    EXPECT_EQ(oran_get_be16(bytes.data()), 0x1234U);
    std::array<uint8_t, 2> out{};
    oran_put_be16(out.data(), 0x1234);
    EXPECT_EQ(out, bytes);
}

} // namespace

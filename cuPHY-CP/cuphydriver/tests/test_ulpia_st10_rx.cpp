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

// Section Type 10 decode for the ULPI-A order kernel: one section per UE, chained reports.
//
// The frames are written byte by byte from O-RAN CUS Tables 7.4.12-1 to 7.4.12-4 (common header,
// section fields, measurement report header and data), so they share no layout code with oran.hpp.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "ulpi_profile.hpp"
#include "ulpia_st10_rx.hpp"

namespace {

// Frame offsets: Ethernet (14) + VLAN (4); eCPRI common header (4) + RTC ID (2) + sequence ID (2);
// ST10 common header (8); then the section (8) and its reports.
constexpr std::size_t kEcpriOffset    = 18;
constexpr std::size_t kRadioHdrOffset = kEcpriOffset + 8;
constexpr std::size_t kSectionOffset  = kRadioHdrOffset + 8;
constexpr std::size_t kFrameBytes     = 256;
constexpr uint8_t     kLayerBits      = 2;

struct WireReport
{
    uint8_t              meas_type_id;
    bool                 more;
    std::vector<int16_t> values;             // padded with zeros to 4 bytes after the header
    bool                 zero_size = false;  // send the reserved measDataSize 0
};

struct WireSection
{
    uint16_t                ue_id;
    std::vector<WireReport> reports;
};

// Builds an ST10 frame. payload_cut shortens the declared eCPRI payload.
std::array<uint8_t, kFrameBytes> make_st10_sections(const std::vector<WireSection>& sections, const bool ef = false,
                                                    const uint16_t payload_cut = 0)
{
    std::array<uint8_t, kFrameBytes> f{};
    f[kEcpriOffset]        = 0x10;
    f[kEcpriOffset + 1]    = 0x02;  // real-time control
    f[kRadioHdrOffset]     = 0x10;  // uplink, payloadVersion 1
    f[kRadioHdrOffset + 4] = static_cast<uint8_t>(sections.size());  // numberOfSections
    f[kRadioHdrOffset + 5] = 10;    // sectionType
    std::size_t off        = kSectionOffset;
    for (const auto& section : sections)
    {
    // sectionId 1, rb 0, startPrbc 0, numPrbc 10
    f[off]     = 0x00;
    f[off + 1] = 0x10;
    f[off + 2] = 0x00;
    f[off + 3] = 10;
    f[off + 4] = 0xFF;  // reMask 0xFFF, numSymbol 14
    f[off + 5] = 0xFE;
    f[off + 6] = static_cast<uint8_t>((ef ? 0x80U : 0U) | (section.ue_id >> 8U));
    f[off + 7] = static_cast<uint8_t>(section.ue_id & 0xFFU);
    off += 8;
    for (const auto& r : section.reports)
    {
        const std::size_t data_bytes = ((r.values.size() * 2U) + 3U) / 4U * 4U;
        const auto        words      = r.zero_size ? uint16_t{0} : static_cast<uint16_t>((4U + data_bytes) / 4U);
        f[off]     = static_cast<uint8_t>((r.more ? 0x80U : 0U) | r.meas_type_id);
        f[off + 2] = static_cast<uint8_t>(words >> 8U);
        f[off + 3] = static_cast<uint8_t>(words & 0xFFU);
        for (std::size_t i = 0; i < r.values.size(); ++i)
        {
            f[off + 4 + 2 * i]     = static_cast<uint8_t>(static_cast<uint16_t>(r.values[i]) >> 8U);
            f[off + 4 + 2 * i + 1] = static_cast<uint8_t>(static_cast<uint16_t>(r.values[i]) & 0xFFU);
        }
        off += 4U + data_bytes;
    }
    }
    const auto payload  = static_cast<uint16_t>(off - kRadioHdrOffset + 4U - payload_cut);
    f[kEcpriOffset + 2] = static_cast<uint8_t>(payload >> 8U);
    f[kEcpriOffset + 3] = static_cast<uint8_t>(payload & 0xFFU);
    return f;
}

std::array<uint8_t, kFrameBytes> make_st10(const uint16_t ue_id, const std::vector<WireReport>& reports,
                                           const bool ef = false, const uint16_t payload_cut = 0)
{
    return make_st10_sections({{ue_id, reports}}, ef, payload_cut);
}

TEST(UlpiaSt10Rx, LayoutMatchesTheSpec)
{
    EXPECT_EQ(ULPIA_ST10_FIRST_SECTION_OFFSET, kSectionOffset);
    EXPECT_EQ(ULPIA_ST10_SECTION_BYTES, sizeof(struct oran_cmsg_sect10));
    EXPECT_EQ(ULPIA_ST10_REPORT_HDR_BYTES, sizeof(struct oran_cmsg_sect10_meas_hdr));
}

TEST(UlpiaSt10Rx, ThreeReportsDecode)
{
    // UE ordinal 3, layer 1: ueId = (3 << 2) | 1. TAE 1966 (1 us at 30 kHz), two layers at
    // -31.9 dBm/PRB, frequency offset 200 (+100 Hz at 30 kHz) with currUeFreqOffset 0.
    auto frame = make_st10(13, {{1, true, {1966, 0}}, {2, true, {-319, -319}}, {3, false, {200, 0}}});
    uint32_t           ue_index    = 0;
    uint32_t           next_offset = 0;
    ulpia_st10_ue_meas meas{};
    ASSERT_TRUE(ulpia_st10_read_section(frame.data(), ULPIA_ST10_FIRST_SECTION_OFFSET, kLayerBits, kFrameBytes, ue_index, meas,
                                        next_offset));
    EXPECT_EQ(ue_index, 3U);
    EXPECT_EQ(meas.reports, (1U << 1U) | (1U << 2U) | (1U << 3U));
    EXPECT_EQ(meas.ue_tae, 1966);
    EXPECT_EQ(meas.ue_freq_offset, 200);
    ASSERT_EQ(meas.num_layer_power, 2);
    EXPECT_EQ(meas.layer_power[0], -319);
    EXPECT_EQ(meas.layer_power[1], -319);
    EXPECT_EQ(next_offset, kSectionOffset + 8 + 8 + 8 + 8);
}

TEST(UlpiaSt10Rx, InvalidValueAndPaddingAreKept)
{
    // Three layers: the report pads to 4 bytes, so 4 values arrive and the driver takes the first 3.
    auto frame = make_st10(4, {{1, true, {INT16_MIN, 0}}, {2, false, {-100, -101, -102}}});
    uint32_t           ue_index    = 0;
    uint32_t           next_offset = 0;
    ulpia_st10_ue_meas meas{};
    ASSERT_TRUE(ulpia_st10_read_section(frame.data(), ULPIA_ST10_FIRST_SECTION_OFFSET, kLayerBits, kFrameBytes, ue_index, meas,
                                        next_offset));
    EXPECT_EQ(ue_index, 1U);
    EXPECT_EQ(meas.ue_tae, INT16_MIN);  // 0x8000: invalid, passed on as is
    EXPECT_EQ(meas.num_layer_power, 4);
    EXPECT_EQ(meas.layer_power[2], -102);
    EXPECT_EQ(meas.layer_power[3], 0);
    EXPECT_EQ(meas.reports & (1U << 3U), 0U);  // no frequency offset report
}

TEST(UlpiaSt10Rx, UnknownReportIsSkipped)
{
    auto frame = make_st10(0, {{4, true, {5, 6, 7, 8}}, {1, false, {10, 0}}});  // IpN allocated, then TAE
    uint32_t           ue_index    = 0;
    uint32_t           next_offset = 0;
    ulpia_st10_ue_meas meas{};
    ASSERT_TRUE(ulpia_st10_read_section(frame.data(), ULPIA_ST10_FIRST_SECTION_OFFSET, kLayerBits, kFrameBytes, ue_index, meas,
                                        next_offset));
    EXPECT_EQ(meas.reports, 1U << 1U);
    EXPECT_EQ(meas.ue_tae, 10);
}

TEST(UlpiaSt10Rx, EmptyLayerPowerReportIsSkipped)
{
    // measDataSize 1: the layer-power report holds only its 4-byte header, so it carries no value.
    auto frame = make_st10(4, {{2, false, {}}});
    uint32_t           ue_index    = 0;
    uint32_t           next_offset = 0;
    ulpia_st10_ue_meas meas{};
    ASSERT_TRUE(ulpia_st10_read_section(frame.data(), ULPIA_ST10_FIRST_SECTION_OFFSET, kLayerBits, kFrameBytes,
                                        ue_index, meas, next_offset));
    EXPECT_EQ(ue_index, 1U);
    EXPECT_EQ(meas.reports, 0U);
    EXPECT_EQ(meas.num_layer_power, 0);
    EXPECT_EQ(next_offset, kSectionOffset + 8 + 4);
}

TEST(UlpiaSt10Rx, TwoSectionsChain)
{
    // Two UEs in one message: ordinals 2 and 5.
    auto frame = make_st10_sections({{8, {{1, false, {11, 0}}}}, {20, {{1, false, {22, 0}}}}});
    uint32_t           ue_index    = 0;
    uint32_t           next_offset = 0;
    ulpia_st10_ue_meas meas{};
    ASSERT_TRUE(ulpia_st10_read_section(frame.data(), ULPIA_ST10_FIRST_SECTION_OFFSET, kLayerBits, kFrameBytes,
                                        ue_index, meas, next_offset));
    EXPECT_EQ(ue_index, 2U);
    EXPECT_EQ(meas.ue_tae, 11);
    ASSERT_TRUE(ulpia_st10_read_section(frame.data(), next_offset, kLayerBits, kFrameBytes, ue_index, meas, next_offset));
    EXPECT_EQ(ue_index, 5U);
    EXPECT_EQ(meas.ue_tae, 22);
}

TEST(UlpiaSt10Rx, LayerPowersPastTheTensorAreDropped)
{
    auto frame = make_st10(0, {{2, false, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}}});
    uint32_t           ue_index    = 0;
    uint32_t           next_offset = 0;
    ulpia_st10_ue_meas meas{};
    ASSERT_TRUE(ulpia_st10_read_section(frame.data(), ULPIA_ST10_FIRST_SECTION_OFFSET, kLayerBits, kFrameBytes,
                                        ue_index, meas, next_offset));
    EXPECT_EQ(meas.num_layer_power, ULPIA_ST10_MAX_LAYERS);
    EXPECT_EQ(meas.layer_power[7], 8);
}

TEST(UlpiaSt10Rx, WireLengthIsCappedAtTheRxBuffer)
{
    auto           frame      = make_st10(4, {{1, false, {1, 0}}});
    const uint32_t buffer_end = static_cast<uint32_t>(kSectionOffset + 8 + 4);  // report data outside the buffer
    uint32_t           ue_index    = 0;
    uint32_t           next_offset = 0;
    ulpia_st10_ue_meas meas{};
    EXPECT_FALSE(ulpia_st10_read_section(frame.data(), ULPIA_ST10_FIRST_SECTION_OFFSET, kLayerBits, buffer_end,
                                         ue_index, meas, next_offset));
}

TEST(UlpiaSt10Rx, LayerBitsZeroSelectsTheDefault)
{
    EXPECT_EQ(resolve_ulpi_ueid_layer_bits(0), ULPI_DEFAULT_UEID_LAYER_BITS);
    EXPECT_EQ(resolve_ulpi_ueid_layer_bits(3), 3);
}

struct BadSt10Case
{
    const char*             name;
    uint16_t                ue_id;
    std::vector<WireReport> reports;
    bool                    ef;
    uint16_t                payload_cut;
};

class UlpiaSt10BadSection : public ::testing::TestWithParam<BadSt10Case>
{
};

TEST_P(UlpiaSt10BadSection, IsRejected)
{
    const BadSt10Case& c     = GetParam();
    auto               frame = make_st10(c.ue_id, c.reports, c.ef, c.payload_cut);
    uint32_t           ue_index    = 0;
    uint32_t           next_offset = 0;
    ulpia_st10_ue_meas meas{};
    EXPECT_FALSE(ulpia_st10_read_section(frame.data(), ULPIA_ST10_FIRST_SECTION_OFFSET, kLayerBits, kFrameBytes, ue_index, meas,
                                         next_offset));
}

INSTANTIATE_TEST_SUITE_P(
    WireCases, UlpiaSt10BadSection,
    ::testing::Values(
        BadSt10Case{"NonUeReport", 0x7FFF, {{1, false, {1, 0}}}, false, 0},
        BadSt10Case{"SectionExtensions", 4, {{1, false, {1, 0}}}, true, 0},
        BadSt10Case{"MoreFlagWithoutReport", 4, {{1, true, {1, 0}}}, false, 0},
        BadSt10Case{"ReportCut", 4, {{1, false, {1, 0}}}, false, 2},
        BadSt10Case{"SectionCut", 4, {}, false, 2},
        BadSt10Case{"NoReport", 4, {}, false, 0},
        BadSt10Case{"ReservedZeroSize", 4, {{1, false, {1, 0}, true}}, false, 0}),
    [](const ::testing::TestParamInfo<BadSt10Case>& param_info) { return std::string(param_info.param.name); });

} // namespace

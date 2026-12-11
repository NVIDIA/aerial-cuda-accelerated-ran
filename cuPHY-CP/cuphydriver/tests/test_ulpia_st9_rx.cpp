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

// Section Type 9 decode for the ULPI-A order kernel: header and section checks, the sinrValue to
// 1/Ree conversion, the 1/Ree tensor index, the expected coverage and the exit gate.
//
// The frames are written byte by byte from O-RAN CUS Table 7.4.11-1 (ST9 common header and
// section fields), so they share no layout code with oran.hpp.

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "ulpia_st9_rx.hpp"

namespace {

// Frame offsets: Ethernet (14) + VLAN (4); eCPRI common header (4) + RTC ID (2) + sequence ID (2);
// ST9 common header: dataDirection/payloadVersion/filterIndex (1), frameId (1), subframeId,
// slotId and symbolId (2), numberOfSections (1), sectionType (1), numSinrPerPrb and
// oruControlSinrSlotMaskId (1), reserved (1); then the sections.
constexpr std::size_t ECPRI_OFFSET        = 18;
constexpr std::size_t RADIO_HDR_OFFSET    = ECPRI_OFFSET + 8;
constexpr std::size_t FIRST_SECTION       = RADIO_HDR_OFFSET + 8;
constexpr std::size_t FRAME_BYTES         = 640;
constexpr uint16_t    RTC_ID_SEQ_ID_BYTES = 4;
constexpr uint16_t    COMMON_HDR_BYTES    = 8;
constexpr uint16_t    CARRIER_PRBS        = 273;  // 100 MHz at 30 kHz
constexpr uint16_t    CARRIER_PRBS_40MHZ  = 106;  // 40 MHz at 30 kHz

struct WireSection
{
    uint16_t             start_prb;
    uint8_t              num_prbu;  // 0: all PRBs
    std::vector<int16_t> values;
};

// Builds an ST9 frame. ecpri_payload_cut shortens the declared eCPRI payload by that many bytes.
std::array<uint8_t, FRAME_BYTES> make_st9(const std::vector<WireSection>& sections, const uint8_t num_sinr_per_prb_code = 0,
                                          const uint8_t symbol = 2, const uint16_t ecpri_payload_cut = 0)
{
    std::array<uint8_t, FRAME_BYTES> f{};
    f[ECPRI_OFFSET]     = 0x10;
    f[ECPRI_OFFSET + 1] = 0x02;  // real-time control
    f[RADIO_HDR_OFFSET]  = 0x10;  // uplink, payloadVersion 1
    // subframeId 0, slotId 1, symbolId: 0000 000001 ssssss
    const uint16_t sf_slot_sym = static_cast<uint16_t>((1U << 6U) | symbol);
    f[RADIO_HDR_OFFSET + 2]     = static_cast<uint8_t>(sf_slot_sym >> 8U);
    f[RADIO_HDR_OFFSET + 3]     = static_cast<uint8_t>(sf_slot_sym & 0xFFU);
    f[RADIO_HDR_OFFSET + 4]     = static_cast<uint8_t>(sections.size());
    f[RADIO_HDR_OFFSET + 5]     = 9;
    f[RADIO_HDR_OFFSET + 6]     = static_cast<uint8_t>(num_sinr_per_prb_code << 5U);  // slot mask id 0
    std::size_t off            = FIRST_SECTION;
    for (const auto& s : sections)
    {
        // sectionId 1 (12) | rb 0 | symInc 0 | startPrbu (10) | numPrbu (8), big endian
        const uint32_t word = (1U << 20U) | (static_cast<uint32_t>(s.start_prb) << 8U) | s.num_prbu;
        f[off]     = static_cast<uint8_t>(word >> 24U);
        f[off + 1] = static_cast<uint8_t>(word >> 16U);
        f[off + 2] = static_cast<uint8_t>(word >> 8U);
        f[off + 3] = static_cast<uint8_t>(word);
        off += 4;
        for (const int16_t v : s.values)
        {
            f[off]     = static_cast<uint8_t>(static_cast<uint16_t>(v) >> 8U);
            f[off + 1] = static_cast<uint8_t>(static_cast<uint16_t>(v) & 0xFFU);
            off += 2;
        }
    }
    const auto payload = static_cast<uint16_t>(off - RADIO_HDR_OFFSET + RTC_ID_SEQ_ID_BYTES - ecpri_payload_cut);
    f[ECPRI_OFFSET + 2] = static_cast<uint8_t>(payload >> 8U);
    f[ECPRI_OFFSET + 3] = static_cast<uint8_t>(payload & 0xFFU);
    return f;
}

TEST(UlpiaSt9Rx, SeedIsTheReferenceValue)
{
    EXPECT_EQ(std::bit_cast<float>(ULPIA_REEINV_SEED_BITS), 10000.0F);
    EXPECT_EQ(ULPIA_ST9_FIRST_SECTION_OFFSET, FIRST_SECTION);
    EXPECT_EQ(COMMON_HDR_BYTES, sizeof(struct oran_cmsg_sect9_common_hdr));
}

TEST(UlpiaSt9Rx, ReeInvIndexIsPackedTight)
{
    // (N_SC 12, N_LAYERS, N_PRB 273, NH): sc + 12 * (layer + L * (prb + 273 * h))
    EXPECT_EQ(ulpia_reeinv_index(0, 0, 0, 0, 2), 0U);
    EXPECT_EQ(ulpia_reeinv_index(11, 0, 0, 0, 2), 11U);
    EXPECT_EQ(ulpia_reeinv_index(0, 1, 0, 0, 2), 12U);
    EXPECT_EQ(ulpia_reeinv_index(0, 0, 1, 0, 2), 24U);
    EXPECT_EQ(ulpia_reeinv_index(5, 1, 2, 1, 2), 6617U);
    EXPECT_EQ(ulpia_reeinv_index(0, 0, 0, 1, 4), 13104U);
}

TEST(UlpiaSt9Rx, SinrValueToReeInv)
{
    EXPECT_EQ(ulpia_st9_reeinv(10000, 1.0F), 10000.0F);  // reference level 0 dB: 40 dB
    EXPECT_EQ(ulpia_st9_reeinv(100, 10.0F), 1000.0F);    // reference level 10 dB
    EXPECT_EQ(ulpia_st9_reeinv(32767, 1.0F), 32767.0F);
    EXPECT_EQ(ulpia_st9_reeinv(0, 1.0F), 0.0F);
    EXPECT_EQ(ulpia_st9_reeinv(-5, 1.0F), 0.0F);
}

TEST(UlpiaSt9Rx, SinrValueIsBigEndianTwosComplement)
{
    const std::array<uint8_t, 4> bytes{0x27, 0x10, 0xFF, 0xFE};
    EXPECT_EQ(ulpia_st9_sinr_value(bytes.data(), 0), 10000);
    EXPECT_EQ(ulpia_st9_sinr_value(bytes.data(), 2), -2);
}

TEST(UlpiaSt9Rx, OneSectionDecodes)
{
    auto frame = make_st9({{10, 3, {100, 200, 300}}});
    ASSERT_EQ(ulpia_st9_num_sections(frame.data(), FRAME_BYTES), 1U);
    ulpia_st9_section section{};
    ASSERT_TRUE(ulpia_st9_read_section(frame.data(), ULPIA_ST9_FIRST_SECTION_OFFSET, CARRIER_PRBS, FRAME_BYTES, section));
    EXPECT_EQ(section.start_prb, 10);
    EXPECT_EQ(section.num_prb, 3);
    EXPECT_EQ(section.sinr_offset, FIRST_SECTION + 4);
    EXPECT_EQ(section.next_offset, FIRST_SECTION + 4 + 6);
    EXPECT_EQ(ulpia_st9_sinr_value(frame.data(), section.sinr_offset + 4), 300);
}

TEST(UlpiaSt9Rx, TwoSectionsChain)
{
    auto frame = make_st9({{0, 2, {1, 2}}, {44, 1, {7}}});
    ASSERT_EQ(ulpia_st9_num_sections(frame.data(), FRAME_BYTES), 2U);
    ulpia_st9_section first{};
    ulpia_st9_section second{};
    ASSERT_TRUE(ulpia_st9_read_section(frame.data(), ULPIA_ST9_FIRST_SECTION_OFFSET, CARRIER_PRBS, FRAME_BYTES, first));
    ASSERT_TRUE(ulpia_st9_read_section(frame.data(), first.next_offset, CARRIER_PRBS, FRAME_BYTES, second));
    EXPECT_EQ(second.start_prb, 44);
    EXPECT_EQ(ulpia_st9_sinr_value(frame.data(), second.sinr_offset), 7);
}

TEST(UlpiaSt9Rx, NumPrbuZeroMeansTheWholeCarrier)
{
    auto frame = make_st9({{5, 0, std::vector<int16_t>(CARRIER_PRBS, 50)}});
    ulpia_st9_section section{};
    ASSERT_TRUE(ulpia_st9_read_section(frame.data(), ULPIA_ST9_FIRST_SECTION_OFFSET, CARRIER_PRBS, FRAME_BYTES, section));
    EXPECT_EQ(section.start_prb, 0);  // startPrbu is ignored
    EXPECT_EQ(section.num_prb, CARRIER_PRBS);
}

TEST(UlpiaSt9Rx, NumPrbuZeroFollowsTheCellsCarrier)
{
    // A 40 MHz carrier at 30 kHz has 106 PRBs; the O-RU then sends 106 values.
    auto              frame = make_st9({{0, 0, std::vector<int16_t>(CARRIER_PRBS_40MHZ, 50)}});
    ulpia_st9_section section{};
    ASSERT_TRUE(ulpia_st9_read_section(frame.data(), ULPIA_ST9_FIRST_SECTION_OFFSET, CARRIER_PRBS_40MHZ, FRAME_BYTES, section));
    EXPECT_EQ(section.num_prb, CARRIER_PRBS_40MHZ);
    EXPECT_FALSE(ulpia_st9_read_section(frame.data(), ULPIA_ST9_FIRST_SECTION_OFFSET, CARRIER_PRBS, FRAME_BYTES, section));
}

TEST(UlpiaSt9Rx, SecondSectionBadStopsAfterTheFirst)
{
    auto frame = make_st9({{0, 2, {1, 2}}, {44, 3, {7, 8, 9}}}, 0, 2, 2);  // last value cut
    ulpia_st9_section first{};
    ulpia_st9_section second{};
    ASSERT_TRUE(ulpia_st9_read_section(frame.data(), ULPIA_ST9_FIRST_SECTION_OFFSET, CARRIER_PRBS, FRAME_BYTES, first));
    EXPECT_FALSE(ulpia_st9_read_section(frame.data(), first.next_offset, CARRIER_PRBS, FRAME_BYTES, second));
}

TEST(UlpiaSt9Rx, WireLengthIsCappedAtTheRxBuffer)
{
    // The eCPRI payload declares all three values, but the RX buffer ends after two of them.
    auto              frame = make_st9({{10, 3, {1, 2, 3}}});
    ulpia_st9_section section{};
    const uint32_t    buffer_end = static_cast<uint32_t>(FIRST_SECTION + 4 + 4);
    EXPECT_FALSE(ulpia_st9_read_section(frame.data(), ULPIA_ST9_FIRST_SECTION_OFFSET, CARRIER_PRBS, buffer_end, section));
    EXPECT_EQ(ulpia_st9_num_sections(frame.data(), static_cast<uint32_t>(FIRST_SECTION - 1)), 0U);
    EXPECT_EQ(ulpia_cplane_msg_end(frame.data(), buffer_end), buffer_end);
}

TEST(UlpiaSt9Rx, LayoutMustFitTheTensor)
{
    EXPECT_TRUE(ulpia_reeinv_layout_fits(1, 1));
    EXPECT_TRUE(ulpia_reeinv_layout_fits(8, 4));
    EXPECT_FALSE(ulpia_reeinv_layout_fits(9, 2));
    EXPECT_FALSE(ulpia_reeinv_layout_fits(2, 5));  // FAPI allows more DMRS symbols than the tensor holds
    EXPECT_FALSE(ulpia_reeinv_layout_fits(0, 2));
    EXPECT_FALSE(ulpia_reeinv_layout_fits(2, 0));
}

struct BadSectionCase
{
    const char*              name;
    std::vector<WireSection> sections;
    uint16_t                 payload_cut;
    uint16_t                 carrier_num_prb{CARRIER_PRBS};
};

class UlpiaSt9BadSection : public ::testing::TestWithParam<BadSectionCase>
{
};

TEST_P(UlpiaSt9BadSection, IsRejected)
{
    const BadSectionCase& c     = GetParam();
    auto                  frame = make_st9(c.sections, 0, 2, c.payload_cut);
    ulpia_st9_section     section{};
    EXPECT_FALSE(ulpia_st9_read_section(frame.data(), ULPIA_ST9_FIRST_SECTION_OFFSET, c.carrier_num_prb, FRAME_BYTES, section));
}

INSTANTIATE_TEST_SUITE_P(
    WireCases, UlpiaSt9BadSection,
    ::testing::Values(
        BadSectionCase{"LastValueMissing", {{10, 3, {1, 2, 3}}}, 2},
        BadSectionCase{"SectionFieldsMissing", {{10, 0, {}}}, 4},
        BadSectionCase{"PrbsPastTheTensor", {{272, 2, {1, 2}}}, 0},
        BadSectionCase{"PrbsPastTheCarrier", {{CARRIER_PRBS_40MHZ - 1, 2, {1, 2}}}, 0, CARRIER_PRBS_40MHZ},
        BadSectionCase{"DeclaresMorePrbsThanSent", {{10, 4, {1, 2, 3}}}, 0}),
    [](const ::testing::TestParamInfo<BadSectionCase>& param_info) { return std::string(param_info.param.name); });

TEST(UlpiaSt9Rx, HeaderTheOduCannotDecodeHasNoSections)
{
    auto two_values_per_prb = make_st9({{10, 1, {1, 2}}}, 1);
    EXPECT_EQ(ulpia_st9_num_sections(two_values_per_prb.data(), FRAME_BYTES), 0U);

    auto symbol_past_slot = make_st9({{10, 1, {1}}}, 0, 14);
    EXPECT_EQ(ulpia_st9_num_sections(symbol_past_slot.data(), FRAME_BYTES), 0U);

    auto no_sections = make_st9({});
    EXPECT_EQ(ulpia_st9_num_sections(no_sections.data(), FRAME_BYTES), 0U);

    auto short_header = make_st9({}, 0, 2, 2);  // common header cut by 2 bytes
    EXPECT_EQ(ulpia_st9_num_sections(short_header.data(), FRAME_BYTES), 0U);
}

TEST(UlpiaSt9Rx, ExpectedCoverageCountsUniqueLayerPrbPairs)
{
    const std::array<ulpia_st9_range, 1> one{{{10, 20, 2, 0}}};
    EXPECT_EQ(ulpia_st9_expected_prbs(one.data(), 1), 40U);

    // A UE in two PDUs over overlapping PRBs: PRBs 10-29 and 20-39 -> 30 PRBs x 2 layers.
    const std::array<ulpia_st9_range, 2> overlap{{{10, 20, 2, 0}, {20, 20, 2, 0}}};
    EXPECT_EQ(ulpia_st9_expected_prbs(overlap.data(), 2), 60U);

    // Different layer counts per range: 10 PRBs x 1 layer + 10 PRBs x 4 layers.
    const std::array<ulpia_st9_range, 2> mixed{{{0, 10, 1, 0}, {100, 10, 4, 0}}};
    EXPECT_EQ(ulpia_st9_expected_prbs(mixed.data(), 2), 50U);

    // Past the tensor: PRBs 270-272 only; more than 8 layers counts 8.
    const std::array<ulpia_st9_range, 2> edges{{{270, 10, 1, 0}, {0, 1, 12, 0}}};
    EXPECT_EQ(ulpia_st9_expected_prbs(edges.data(), 2), 3U + 8U);

    EXPECT_EQ(ulpia_st9_expected_prbs(nullptr, 0), 0U);
}

TEST(UlpiaSt9Rx, SlotCompletesOnUplaneSt9AndSt10)
{
    EXPECT_TRUE(ulpia_slot_complete(100, 100, 40, 40, 2, 2));
    EXPECT_FALSE(ulpia_slot_complete(100, 100, 39, 40, 2, 2));
    EXPECT_FALSE(ulpia_slot_complete(99, 100, 40, 40, 2, 2));
    EXPECT_FALSE(ulpia_slot_complete(100, 100, 40, 40, 1, 2));
    EXPECT_TRUE(ulpia_slot_complete(100, 100, 0, 0, 0, 0));  // the cell decodes neither
}

TEST(UlpiaSt9Rx, SectionMapsToTheUeGroupThatHoldsIt)
{
    // Two UE groups of a cell: PRBs 21-47 with 2 layers (group 4), PRBs 48-78 with 1 layer (group 9).
    const std::array<ulpia_st9_range, 2> ranges{{{21, 27, 2, 4}, {48, 31, 1, 9}}};
    EXPECT_EQ(ulpia_st9_range_of(ranges.data(), 2, 21, 27, 0), 0);
    EXPECT_EQ(ulpia_st9_range_of(ranges.data(), 2, 30, 5, 1), 0);    // part of the group, layer 1
    EXPECT_EQ(ulpia_st9_range_of(ranges.data(), 2, 48, 31, 0), 1);
    EXPECT_EQ(ulpia_st9_range_of(ranges.data(), 2, 48, 31, 1), -1);  // the group has 1 layer
    EXPECT_EQ(ulpia_st9_range_of(ranges.data(), 2, 40, 20, 0), -1);  // spans both groups
    EXPECT_EQ(ulpia_st9_range_of(ranges.data(), 2, 0, 10, 0), -1);   // in no group
    EXPECT_EQ(ulpia_st9_range_of(nullptr, 0, 21, 27, 0), -1);
}

TEST(UlpiaSt9Rx, PostEqNoiseIsTheInverseOfTheMeanReeInv)
{
    // The TV's 1/Ree of 10000 on every (layer, PRB) gives 1e-4 (-40 dB), cuPHY's 7.2a formula.
    const uint32_t n = 27U * 2U;
    EXPECT_FLOAT_EQ(ulpia_post_eq_noise_var(n, 10000.0F * static_cast<float>(n)), 1.0e-4F);
    EXPECT_FLOAT_EQ(ulpia_post_eq_noise_var(2, 100.0F + 300.0F), 2.0F / 400.0F);
    // No value, or only 1/Ree of 0 (sinrValue <= 0): no noise value, so the DTX gate stays closed.
    EXPECT_EQ(ulpia_post_eq_noise_var(0, 0.0F), 0.0F);
    EXPECT_EQ(ulpia_post_eq_noise_var(5, 0.0F), 0.0F);
}

} // namespace

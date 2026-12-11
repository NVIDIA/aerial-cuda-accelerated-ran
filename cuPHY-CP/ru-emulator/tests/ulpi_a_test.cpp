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
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include "ulpi_a.hpp"

namespace {

constexpr uint16_t REP_EAXC_0             = 96;
constexpr uint16_t MEMBER_EAXC_0          = 97;
constexpr uint16_t MEMBER_EAXC_1          = 98;
constexpr uint16_t MEMBER_EAXC_2          = 99;
constexpr uint16_t UNKNOWN_EAXC           = 100;
constexpr uint16_t REP_EAXC_1             = 104;
constexpr uint16_t MEMBER_EAXC_1A         = 105;
constexpr uint16_t MEMBER_EAXC_1B         = 106;

constexpr uint8_t  LAYER_BITS             = 2;
constexpr uint8_t  NUM_PORTC              = 2;
constexpr uint8_t  FIRST_PLI              = 1;
constexpr uint8_t  MEMBER_PLI             = 2;
constexpr uint8_t  INVALID_MEMBER_PLI     = 9;
constexpr uint8_t  CONT_PORT              = 1;
constexpr uint8_t  SECTION_EF             = 1;
constexpr uint16_t SECTION_ID             = 42;
constexpr uint16_t START_PRBC             = 0;
constexpr uint16_t NUM_PRBC               = 11;
constexpr uint8_t  START_SYM              = 0;
constexpr uint8_t  NUM_SYMBOL             = 14;
constexpr uint8_t  RB                     = 0;
constexpr uint8_t  SYM_INC                = 0;
constexpr uint16_t SCRAMBLING             = 0x1234;
constexpr uint16_t DMRS_SYMBOL_MASK       = 0x0005;
constexpr uint16_t LAST_PRB               = 10;
constexpr uint8_t  NON_ZERO_USER_GROUP_ID = 5;
constexpr uint16_t UE_INDEX               = 7;
constexpr uint8_t  LAYER                  = 1;

constexpr int      TXQ_CAP                = 128;  // aerial-fh kMaxTxqUplanePerPeer
constexpr int      LEGACY_TXQS            = 28;   // two banks of 14
constexpr int      MMIMO_SRS_TXQS         = 32;   // split SRS queues with the phase-4 mMIMO SRS pacing
constexpr int      ULPI_BANK_TXQS         = 14;   // one queue per symbol

struct Se10Bgt11BodyConfig final
{
    uint8_t  num_portc{};
    uint8_t  first_pli{};
    uint16_t member_ue_id{};
    uint8_t  member_pli{};
};

ru_ulpi_eaxc_group make_group_4()
{
    return ru_ulpi_eaxc_group{REP_EAXC_0, {MEMBER_EAXC_0, MEMBER_EAXC_1, MEMBER_EAXC_2}};
}

// Build an SE10 beamGroupType=11b body: common fields + firstPortListIndex +
// (numPortc - 1) members. Wire encoding 0 means 64 ports.
std::vector<uint8_t> build_se10_bgt11_body(const Se10Bgt11BodyConfig& cfg)
{
    const uint8_t num_ports = (cfg.num_portc == 0) ? 64 : cfg.num_portc;
    const size_t extra =
        (num_ports > 0) ? static_cast<size_t>(num_ports - 1U) : 0U;
    std::vector<uint8_t> body(sizeof(oran_cmsg_sect_ext_type_10) +
                                  sizeof(oran_cmsg_sect_ext_type_10_bgt11) +
                                  extra * sizeof(oran_cmsg_sect_ext_type_10_bgt11_member),
                              0);
    auto* se10 = reinterpret_cast<oran_cmsg_sect_ext_type_10*>(body.data());
    se10->extLen = 2; // placeholder; decode uses body length
    se10->beamGroupType = ORAN_CMSG_SECT_EXT_TYPE_10_BEAM_GROUP_TYPE_11;
    se10->numPortc = cfg.num_portc;
    auto* bgt = reinterpret_cast<oran_cmsg_sect_ext_type_10_bgt11*>(se10->body);
    bgt->firstPortListIndex = cfg.first_pli;
    if(extra > 0)
    {
        auto* members = bgt->members;
        members[0].beamIdOrUeId = cfg.member_ue_id;
        members[0].portListIndex = cfg.member_pli;
    }
    return body;
}

std::vector<uint8_t> build_se24_lead2_cont0(uint8_t cont_port)
{
    std::vector<uint8_t> body(sizeof(oran_cmsg_sect_ext_type_24) +
                              sizeof(oran_cmsg_sect_ext_type_24_entry_type_2) +
                              sizeof(oran_cmsg_sect_ext_type_24_entry_type_0_1), 0);
    auto* hdr = reinterpret_cast<oran_cmsg_sect_ext_type_24*>(body.data());
    hdr->extLen = 4;
    hdr->userGroupSize = 0;
    hdr->userGroupId = 0;
    hdr->aIpnPerSym = 0;
    hdr->antDmrsSnr = 0;

    auto* e2 = reinterpret_cast<oran_cmsg_sect_ext_type_24_entry_type_2*>(hdr->body);
    e2->entryType = ORAN_CMSG_SECT_EXT_TYPE_24_ENTRY_TYPE_2;
    e2->dmrsPortNumber = 0;
    e2->ueIdReset = 1;
    e2->posMeas = 0;
    e2->dmrsSymbolMask = DMRS_SYMBOL_MASK; // symbols 0 and 2
    // SE24 scrambling is a plain uint16_t, so the O-DU encoder byte-swaps it on the way out.
    // Write it in wire order here: building the buffer in host order round-trips a value the
    // wire never carries, and would pass against a decoder that forgets the swap.
    e2->scrambling = static_cast<uint16_t>((static_cast<uint32_t>(SCRAMBLING) >> 8U) |
                                           (static_cast<uint32_t>(SCRAMBLING) << 8U));
    e2->nscid = 0;
    e2->dType = 0;
    e2->cdmWithoutData = 1;
    e2->lambda = 0;
    e2->firstPrb = 0;
    e2->lastPrbHigh = 0;
    e2->lastPrbLow = static_cast<uint8_t>(LAST_PRB);
    e2->numUeSym = NUM_SYMBOL;

    auto* e01 = reinterpret_cast<oran_cmsg_sect_ext_type_24_entry_type_0_1*>(
        hdr->body + sizeof(oran_cmsg_sect_ext_type_24_entry_type_2));
    e01->entryType = ORAN_CMSG_SECT_EXT_TYPE_24_ENTRY_TYPE_0;
    e01->dmrsPortNumber = cont_port;
    return body;
}

} // namespace

TEST(UlpiATest, DecodeUeIdLayerBits)
{
    uint16_t ue_index = 0;
    uint8_t layer = 0;
    // L=2: ueId = (ue_index << 2) | layer
    const uint16_t ue_id = ulpi_encode_ue_id(/*ue_index*/ UE_INDEX, /*layer*/ LAYER, /*L*/ LAYER_BITS);
    ulpi_decode_ue_id(ue_id, LAYER_BITS, ue_index, layer);
    EXPECT_EQ(ue_index, UE_INDEX);
    EXPECT_EQ(layer, LAYER);
    EXPECT_EQ(ue_id, static_cast<uint16_t>((UE_INDEX << LAYER_BITS) | LAYER));
}

TEST(UlpiATest, GoldenSe10Se24Contract)
{
    const auto group = make_group_4();
    const uint16_t rep_ue = ulpi_encode_ue_id(3, 0, LAYER_BITS);
    const uint16_t mem_ue = ulpi_encode_ue_id(3, 1, LAYER_BITS);

    auto se10_body = build_se10_bgt11_body({
        .num_portc = NUM_PORTC,
        .first_pli = FIRST_PLI,
        .member_ue_id = mem_ue,
        .member_pli = MEMBER_PLI,
    });
    auto se24_body = build_se24_lead2_cont0(CONT_PORT);

    ulpi_a_diag_counters diags{};
    ulpi_se10_decoded se10{};
    ulpi_se24_decoded se24{};
    ASSERT_EQ(ulpi_decode_se10(se10_body.data(), se10_body.size(), rep_ue, group, LAYER_BITS, se10, &diags), 0);
    ASSERT_EQ(ulpi_decode_se24(se24_body.data(), se24_body.size(), se24, &diags), 0);
    ASSERT_EQ(ulpi_validate_odu_contract(rep_ue, SECTION_EF, se10, se24, group, LAYER_BITS, &diags), 0);

    EXPECT_EQ(se10.beam_group_type, ORAN_CMSG_SECT_EXT_TYPE_10_BEAM_GROUP_TYPE_11);
    EXPECT_EQ(se10.members.size(), 2U);
    EXPECT_EQ(se10.members[0].eaxc_id, REP_EAXC_0);
    EXPECT_EQ(se10.members[1].eaxc_id, MEMBER_EAXC_0);
    EXPECT_EQ(se10.members[0].ue_id, rep_ue);
    EXPECT_EQ(se10.members[1].ue_id, mem_ue);
    EXPECT_NE(se10.members[0].eaxc_id, se10.members[1].eaxc_id);

    EXPECT_EQ(se24.user_group_id, 0);
    EXPECT_EQ(se24.user_group_size, 0);
    EXPECT_EQ(se24.entries.size(), 2U);
    EXPECT_EQ(se24.entries[0].entry_type, ORAN_CMSG_SECT_EXT_TYPE_24_ENTRY_TYPE_2);
    EXPECT_EQ(se24.entries[0].ue_id_reset, 1);
    EXPECT_EQ(se24.entries[1].entry_type, ORAN_CMSG_SECT_EXT_TYPE_24_ENTRY_TYPE_0);

    std::vector<ulpi_layer_assoc> layers;
    ASSERT_EQ(ulpi_build_layer_assoc(SECTION_ID, START_PRBC, NUM_PRBC, START_SYM, NUM_SYMBOL, RB, SYM_INC,
                                     se10, se24, LAYER_BITS, layers, &diags), 0);
    ASSERT_EQ(layers.size(), 2U);
    EXPECT_EQ(layers[0].layer, 0);
    EXPECT_EQ(layers[1].layer, 1);
    EXPECT_EQ(layers[0].ue_index, 3);
    EXPECT_EQ(layers[1].ue_index, 3);
    EXPECT_EQ(layers[0].scrambling, SCRAMBLING);
    EXPECT_EQ(layers[1].scrambling, SCRAMBLING); // inherited from lead
}

TEST(UlpiATest, NegativeRejectSe24MeasFields)
{
    auto se24_body = build_se24_lead2_cont0(CONT_PORT);
    auto* hdr = reinterpret_cast<oran_cmsg_sect_ext_type_24*>(se24_body.data());
    hdr->antDmrsSnr = 1;

    ulpi_a_diag_counters diags{};
    ulpi_se24_decoded se24{};
    EXPECT_NE(ulpi_decode_se24(se24_body.data(), se24_body.size(), se24, &diags), 0);
    EXPECT_EQ(diags.rejected_se24_meas_fields, 1U);
}

TEST(UlpiATest, NegativeRejectNonZeroUserGroup)
{
    const auto group = make_group_4();
    const uint16_t rep_ue = ulpi_encode_ue_id(1, 0, LAYER_BITS);
    const uint16_t mem_ue = ulpi_encode_ue_id(1, 1, LAYER_BITS);
    auto se10_body = build_se10_bgt11_body({
        .num_portc = NUM_PORTC,
        .first_pli = FIRST_PLI,
        .member_ue_id = mem_ue,
        .member_pli = MEMBER_PLI,
    });
    auto se24_body = build_se24_lead2_cont0(CONT_PORT);
    reinterpret_cast<oran_cmsg_sect_ext_type_24*>(se24_body.data())->userGroupId = NON_ZERO_USER_GROUP_ID;

    ulpi_se10_decoded se10{};
    ulpi_se24_decoded se24{};
    ulpi_a_diag_counters diags{};
    ASSERT_EQ(ulpi_decode_se10(se10_body.data(), se10_body.size(), rep_ue, group, LAYER_BITS, se10, &diags), 0);
    ASSERT_EQ(ulpi_decode_se24(se24_body.data(), se24_body.size(), se24, &diags), 0);
    EXPECT_NE(ulpi_validate_odu_contract(rep_ue, SECTION_EF, se10, se24, group, LAYER_BITS, &diags), 0);
}

TEST(UlpiATest, NegativeInvalidPortListIndex)
{
    const auto group = make_group_4();
    const uint16_t rep_ue = ulpi_encode_ue_id(1, 0, LAYER_BITS);
    const uint16_t mem_ue = ulpi_encode_ue_id(1, 1, LAYER_BITS);
    // member portListIndex 9 is out of range for a 4-entry group
    auto se10_body = build_se10_bgt11_body({
        .num_portc = NUM_PORTC,
        .first_pli = FIRST_PLI,
        .member_ue_id = mem_ue,
        .member_pli = INVALID_MEMBER_PLI,
    });
    ulpi_a_diag_counters diags{};
    ulpi_se10_decoded se10{};
    EXPECT_NE(ulpi_decode_se10(se10_body.data(), se10_body.size(), rep_ue, group, LAYER_BITS, se10, &diags), 0);
    EXPECT_EQ(diags.invalid_port_list_index, 1U);
}

TEST(UlpiATest, UniqueEaxcPerLayer)
{
    ru_ulpi_a_config cfg{};
    cfg.rx_eaxc_id_groups.push_back(make_group_4());
    EXPECT_TRUE(ulpi_eaxc_in_port_lists(cfg, REP_EAXC_0));
    EXPECT_TRUE(ulpi_eaxc_in_port_lists(cfg, MEMBER_EAXC_2));
    EXPECT_FALSE(ulpi_eaxc_in_port_lists(cfg, UNKNOWN_EAXC));
    EXPECT_NE(ulpi_find_group_by_representative(cfg, REP_EAXC_0), nullptr);
    EXPECT_EQ(ulpi_find_group_by_representative(cfg, MEMBER_EAXC_0), nullptr);
}

namespace {

// ST9 (O-RAN CUS 7.4.11), one section of three PRBs with SINR 1, 100 and 10000 at reference level
// 0 dB. Written byte by byte from the spec tables, not from the builder.
constexpr std::array<uint8_t, 18> kSt9Message{
    0x11,        // dataDirection 0 | payloadVersion 1 | filterIndex 1
    0x12,        // frameId
    0x31, 0x42,  // subframeId 3 | slotId 5 | symbolId 2
    0x01,        // numberOfSections
    0x09,        // sectionType 9
    0x00,        // numSinrPerPrb 0 (one value per PRB) | oruControlSinrSlotMaskId 0
    0x00,        // reserved
    0xAB, 0xC0, 0x14, 0x03,  // sectionId 0xABC | rb 0 | symInc 0 | startPrbu 20 | numPrbu 3
    0x00, 0x01,  // sinrValue 1
    0x00, 0x64,  // sinrValue 100
    0x27, 0x10,  // sinrValue 10000
};
constexpr std::array<float, 3> kSt9Sinr{1.F, 100.F, 10000.F};
constexpr float kRefLevel0Db = 0.F;

oran_cmsg_ul_radio_hdr_fields st9_hdr()
{
    oran_cmsg_ul_radio_hdr_fields hdr{};
    hdr.filterIndex      = 1;
    hdr.frameId          = 0x12;
    hdr.subframeId       = 3;
    hdr.slotId           = 5;
    hdr.startSymbolId    = 2;
    hdr.numberOfSections = 1;
    return hdr;
}

oran_cmsg_sect9_fields st9_section(uint8_t num_prbu)
{
    oran_cmsg_sect9_fields section{};
    section.sectionId = 0xABC;
    section.startPrbu = 20;
    section.numPrbu   = num_prbu;
    return section;
}

} // namespace

TEST(UlpiATest, St9MessageGoldenBytes)
{
    std::array<uint8_t, RU_ULPI_ST9_MAX_MESSAGE_BYTES> out{};
    const size_t n = ulpi_build_st9_message(st9_hdr(), st9_section(3), kSt9Sinr,
                                            ulpi_st9_sinr_scale(kRefLevel0Db), out);
    ASSERT_EQ(n, kSt9Message.size());
    EXPECT_TRUE(std::equal(kSt9Message.begin(), kSt9Message.end(), out.begin()));
}

TEST(UlpiATest, St9MessageAllPrbs)
{
    // numPrbu 0: all 273 PRBs of the carrier, 8 + 4 + 273 x 2 octets.
    static_assert(RU_ULPI_ST9_MAX_MESSAGE_BYTES == 558);
    const std::vector<float> sinr(std::size_t{ORAN_MAX_PRB_X_SLOT}, 2.F);
    std::array<uint8_t, RU_ULPI_ST9_MAX_MESSAGE_BYTES> out{};
    ASSERT_EQ(ulpi_build_st9_message(st9_hdr(), st9_section(0), sinr, ulpi_st9_sinr_scale(kRefLevel0Db), out),
              558U);
    EXPECT_EQ(out[11], 0x00);  // numPrbu 0
    EXPECT_EQ(out[556], 0x00);  // last sinrValue 2
    EXPECT_EQ(out[557], 0x02);
}

TEST(UlpiATest, St9MessageRejectsBadInput)
{
    const float scale = ulpi_st9_sinr_scale(kRefLevel0Db);
    std::array<uint8_t, RU_ULPI_ST9_MAX_MESSAGE_BYTES> out{};

    auto two_sections             = st9_hdr();
    two_sections.numberOfSections = 2;
    EXPECT_EQ(ulpi_build_st9_message(two_sections, st9_section(3), kSt9Sinr, scale, out), 0U);
    EXPECT_EQ(ulpi_build_st9_message(st9_hdr(), st9_section(3), std::span<const float>{}, scale, out), 0U);
    EXPECT_EQ(ulpi_build_st9_message(st9_hdr(), st9_section(4), kSt9Sinr, scale, out), 0U);  // numPrbu != values

    std::array<uint8_t, 17> short_out{};  // one octet short of the 18-octet message
    EXPECT_EQ(ulpi_build_st9_message(st9_hdr(), st9_section(3), kSt9Sinr, scale, short_out), 0U);

    const std::vector<float> too_many(std::size_t{ORAN_MAX_PRB_X_SLOT} + 1U, 1.F);
    std::array<uint8_t, RU_ULPI_ST9_MAX_MESSAGE_BYTES + 2> big_out{};
    EXPECT_EQ(ulpi_build_st9_message(st9_hdr(), st9_section(0), too_many, scale, big_out), 0U);
}

namespace {

struct St9SinrValueCase final
{
    float   sinr_linear{};
    float   reference_level_db{};
    int16_t expected{};
};

class UlpiASt9SinrValueTest : public ::testing::TestWithParam<St9SinrValueCase>
{
};

} // namespace

TEST_P(UlpiASt9SinrValueTest, Encodes)
{
    const auto& c = GetParam();
    EXPECT_EQ(ulpi_st9_sinr_value(c.sinr_linear, ulpi_st9_sinr_scale(c.reference_level_db)), c.expected);
}

// 10^(-sinr-reference-level-used / 10) x SINR, rounded; the SINR at the reference level is 1.
INSTANTIATE_TEST_SUITE_P(
    UlpiATest, UlpiASt9SinrValueTest,
    ::testing::Values(St9SinrValueCase{10000.F, 0.F, 10000},  // 40 dB at 0 dB reference
                      St9SinrValueCase{1.F, 0.F, 1},          // reference level
                      St9SinrValueCase{10.F, 10.F, 1},        // reference level, 10 dB
                      St9SinrValueCase{0.1F, -10.F, 1},       // reference level, -10 dB
                      St9SinrValueCase{2.5F, -10.F, 25},
                      St9SinrValueCase{0.4F, 0.F, 0},         // rounds down
                      St9SinrValueCase{0.5F, 0.F, 1},         // half rounds away from zero
                      St9SinrValueCase{1.5F, 0.F, 2},
                      St9SinrValueCase{32767.F, 0.F, 32767},
                      St9SinrValueCase{40000.F, 0.F, 32767},  // clamped to INT16_MAX
                      St9SinrValueCase{std::numeric_limits<float>::infinity(), 0.F, 32767},
                      St9SinrValueCase{-1.F, 0.F, 0},
                      St9SinrValueCase{std::numeric_limits<float>::quiet_NaN(), 0.F, 0}));

namespace {

// 1/Ree tensor [dmrs_pos][prb][layer][re] with 3 PRBs and 2 layers. The REs of each
// (position, PRB, layer) alternate x - 1 and x + 1, where x is 100 + 10 x prb + layer at position 0
// and 300 + 10 x prb + layer at position 1. Position 2, when present, is zero-filled, as the TV
// writer leaves the positions above a PDU's DMRS count. With 2 or 3 positions the PRB value is
// 200 + 10 x prb + layer; with 1 position it is 100 + 10 x prb + layer.
constexpr std::size_t kReeInvPrb    = 3;
constexpr std::size_t kReeInvLayers = 2;
constexpr std::array<std::size_t, 4> kReeInvDims2Pos{2, kReeInvPrb, kReeInvLayers, 12};
constexpr std::array<std::size_t, 4> kReeInvDims3Pos{3, kReeInvPrb, kReeInvLayers, 12};
constexpr std::array<std::size_t, 3> kReeInvDims1Pos{kReeInvPrb, kReeInvLayers, 12};

std::vector<float> ree_inv_tensor(std::size_t num_pos)
{
    constexpr std::size_t kPrb = kReeInvPrb, kLayers = kReeInvLayers, kRe = ulpi_st9_sinr_table::RE_PER_PRB;
    std::vector<float> t(num_pos * kPrb * kLayers * kRe);
    for(std::size_t pos = 0; pos < std::min<std::size_t>(num_pos, 2); ++pos)
    {
        for(std::size_t prb = 0; prb < kPrb; ++prb)
        {
            for(std::size_t layer = 0; layer < kLayers; ++layer)
            {
                const float x = static_cast<float>((pos == 0 ? 100U : 300U) + (10U * prb) + layer);
                for(std::size_t re = 0; re < kRe; ++re)
                {
                    t[(((pos * kPrb) + prb) * kLayers + layer) * kRe + re] = (re % 2U == 0U) ? x - 1.F : x + 1.F;
                }
            }
        }
    }
    return t;
}

} // namespace

TEST(UlpiATest, St9SinrTableAveragesReeInvPerPrb)
{
    const auto table = ulpi_st9_sinr_table::from_ree_inv(ree_inv_tensor(2), kReeInvDims2Pos);
    ASSERT_FALSE(table.empty());

    const auto layer1 = table.prbs(1, 0, 3);
    ASSERT_EQ(layer1.size(), 3U);
    EXPECT_FLOAT_EQ(layer1[0], 201.F);
    EXPECT_FLOAT_EQ(layer1[1], 211.F);
    EXPECT_FLOAT_EQ(layer1[2], 221.F);

    const auto layer0 = table.prbs(0, 1, 2);
    ASSERT_EQ(layer0.size(), 2U);
    EXPECT_FLOAT_EQ(layer0[0], 210.F);
    EXPECT_FLOAT_EQ(layer0[1], 220.F);
}

TEST(UlpiATest, St9SinrTableSkipsZeroFilledDmrsPositions)
{
    // Position 2 is zero-filled: the mean is over positions 0 and 1 only.
    const auto table = ulpi_st9_sinr_table::from_ree_inv(ree_inv_tensor(3), kReeInvDims3Pos);
    const auto layer1 = table.prbs(1, 0, 3);
    ASSERT_EQ(layer1.size(), 3U);
    EXPECT_FLOAT_EQ(layer1[0], 201.F);
    EXPECT_FLOAT_EQ(layer1[1], 211.F);
    EXPECT_FLOAT_EQ(layer1[2], 221.F);
}

TEST(UlpiATest, St9SinrTableReadsOneDmrsPositionTensor)
{
    // One DMRS position: the TV holds [prb][layer][re].
    const auto table = ulpi_st9_sinr_table::from_ree_inv(ree_inv_tensor(1), kReeInvDims1Pos);
    const auto layer1 = table.prbs(1, 0, 3);
    ASSERT_EQ(layer1.size(), 3U);
    EXPECT_FLOAT_EQ(layer1[0], 101.F);
    EXPECT_FLOAT_EQ(layer1[1], 111.F);
    EXPECT_FLOAT_EQ(layer1[2], 121.F);
}

TEST(UlpiATest, St9SinrTableRejectsBadRangesAndShapes)
{
    const auto table = ulpi_st9_sinr_table::from_ree_inv(ree_inv_tensor(2), kReeInvDims2Pos);
    EXPECT_TRUE(table.prbs(2, 0, 1).empty());  // no layer 2
    EXPECT_TRUE(table.prbs(0, 3, 1).empty());  // no PRB 3
    EXPECT_TRUE(table.prbs(0, 2, 2).empty());  // PRB 3 is past the end
    EXPECT_TRUE(table.prbs(0, 0, 0).empty());

    constexpr std::array<std::size_t, 4> kTooManyLayers{2, kReeInvPrb, 3, 12};
    constexpr std::array<std::size_t, 4> kNotTwelveRes{2, kReeInvPrb, kReeInvLayers * 2, 6};
    constexpr std::array<std::size_t, 2> kRankTwo{kReeInvPrb * kReeInvLayers * 2, 12};
    constexpr std::array<std::size_t, 4> kNoPositions{0, kReeInvPrb, kReeInvLayers, 12};
    EXPECT_TRUE(ulpi_st9_sinr_table::from_ree_inv(ree_inv_tensor(2), kTooManyLayers).empty());  // size mismatch
    EXPECT_TRUE(ulpi_st9_sinr_table::from_ree_inv(ree_inv_tensor(2), kNotTwelveRes).empty());
    EXPECT_TRUE(ulpi_st9_sinr_table::from_ree_inv(ree_inv_tensor(2), kRankTwo).empty());
    EXPECT_TRUE(ulpi_st9_sinr_table::from_ree_inv({}, kNoPositions).empty());
    EXPECT_TRUE(ulpi_st9_sinr_table{}.empty());
}

TEST(UlpiATest, CplaneFilterIndexIsLowNibble)
{
    // dataDirection (1 bit) | payloadVersion (3 bits) | filterIndex (4 bits)
    EXPECT_EQ(ulpi_cplane_filter_index(0x10), 0);
    EXPECT_EQ(ulpi_cplane_filter_index(0x93), 3);
    EXPECT_EQ(ulpi_cplane_filter_index(0x1F), 15);
}

TEST(UlpiATest, TransformPrecodingFlagFromTvFapiValue)
{
    // TV/FAPI TransformPrecoding 0 = enabled; the SE24 entryType 3 match compares 1 = enabled.
    EXPECT_EQ(ulpi_transform_precoding_flag(0), 1);
    EXPECT_EQ(ulpi_transform_precoding_flag(1), 0);
}

TEST(UlpiATest, CollectRepresentativeEaxcs)
{
    ru_ulpi_a_config cfg{};
    cfg.rx_eaxc_id_groups.push_back(make_group_4());
    const ru_ulpi_eaxc_group g2{REP_EAXC_1, {MEMBER_EAXC_1A, MEMBER_EAXC_1B}};
    cfg.rx_eaxc_id_groups.push_back(g2);

    const auto reps = ulpi_collect_representative_eaxcs(cfg);
    ASSERT_EQ(reps.size(), 2U);
    EXPECT_EQ(reps[0], REP_EAXC_0);
    EXPECT_EQ(reps[1], REP_EAXC_1);
    // Members must not appear in the representative-only list.
    EXPECT_TRUE(std::find(reps.begin(), reps.end(), MEMBER_EAXC_0) == reps.end());
}

TEST(UlpiATest, CollectPortListEaxcs)
{
    ru_ulpi_a_config cfg{};
    cfg.rx_eaxc_id_groups.push_back(make_group_4());
    // REP_EAXC_0 is already in group 0, so it should appear once.
    const ru_ulpi_eaxc_group g2{REP_EAXC_1, {MEMBER_EAXC_1A, REP_EAXC_0}};
    cfg.rx_eaxc_id_groups.push_back(g2);

    const auto ids = ulpi_collect_port_list_eaxcs(cfg);
    EXPECT_EQ(ids.size(), 6U); // 96,97,98,99,104,105
    EXPECT_EQ(ids[0], REP_EAXC_0);
    EXPECT_EQ(ids[1], MEMBER_EAXC_0);
    EXPECT_EQ(ids[4], REP_EAXC_1);
    EXPECT_EQ(ids[5], MEMBER_EAXC_1A);
    EXPECT_TRUE(ulpi_eaxc_in_port_lists(cfg, MEMBER_EAXC_1A));
}

TEST(UlpiATest, AbsSymToEqDataIdx)
{
    // Allocation symbols 2..5 with DMRS on symbol 2 and 3 -> data at 4,5 -> packed 0,1
    const uint16_t dmrs = (1U << 2) | (1U << 3);
    EXPECT_EQ(ulpi_abs_sym_to_eq_data_idx(2, 2, 4, dmrs), -1);
    EXPECT_EQ(ulpi_abs_sym_to_eq_data_idx(3, 2, 4, dmrs), -1);
    EXPECT_EQ(ulpi_abs_sym_to_eq_data_idx(4, 2, 4, dmrs), 0);
    EXPECT_EQ(ulpi_abs_sym_to_eq_data_idx(5, 2, 4, dmrs), 1);
    EXPECT_EQ(ulpi_abs_sym_to_eq_data_idx(1, 2, 4, dmrs), -1);
    EXPECT_EQ(ulpi_abs_sym_to_eq_data_idx(6, 2, 4, dmrs), -1);
}

namespace {

// ST10 (O-RAN CUS 7.4.12) for one UE with 2 layers and all three reports: TAE 1966 (1 us at mu 1),
// layer power -319 (-31.9 dBm/PRB) per layer, frequency offset 200 (100 Hz at mu 1). Written byte by
// byte from the spec tables, not from the builder.
constexpr std::array<uint8_t, 40> kSt10Message{
    0x10,        // dataDirection 0 | payloadVersion 1 | reserved 0
    0x2A,        // frameId 42
    0x34, 0x40,  // subframeId 3 | slotId 17 | startSymbolId 0
    0x01,        // numberOfSections
    0x0A,        // sectionType 10
    0x00, 0x00,  // reserved
    0x12, 0x30, 0x15, 0x1F,  // sectionId 0x123 | rb 0 | reserved 0 | startPrbc 21 | numPrbc 31
    0xFF, 0xFE,  // reMask 0xFFF | numSymbol 14
    0x00, 0x1D,  // ef 0 | ueId 29
    0x81, 0x00, 0x00, 0x02,  // mf 1 | MEAS_UE_TAE, reserved, measDataSize 2
    0x07, 0xAE, 0x00, 0x00,  // ueTae 1966, reserved
    0x82, 0x00, 0x00, 0x02,  // mf 1 | MEAS_UE_LAYER_POWER, reserved, measDataSize 2
    0xFE, 0xC1, 0xFE, 0xC1,  // ueLayerPower -319 for each of 2 layers
    0x03, 0x00, 0x00, 0x02,  // mf 0 | MEAS_UE_FREQ_OFFSET, reserved, measDataSize 2
    0x00, 0xC8, 0x00, 0x00,  // ueFreqOffset 200, currUeFreqOffset 0
};

oran_cmsg_ul_radio_hdr_fields st10_hdr()
{
    oran_cmsg_ul_radio_hdr_fields hdr{};
    hdr.frameId          = 42;
    hdr.subframeId       = 3;
    hdr.slotId           = 17;
    hdr.numberOfSections = 1;
    return hdr;
}

oran_cmsg_sect10_fields st10_section()
{
    oran_cmsg_sect10_fields section{};
    section.sectionId = 0x123;
    section.startPrbc = 21;
    section.numPrbc   = 31;
    section.reMask    = 0xFFF;
    section.numSymbol = RU_ULPI_ST10_NUM_SYMBOL;
    section.ueId      = 29;
    return section;
}

constexpr ulpi_st10_reports kAllSt10Reports{true, true, true};
constexpr ulpi_st10_ue_values kSt10Values{1966, -319, 200};

} // namespace

TEST(UlpiATest, St10MessageGoldenBytes)
{
    std::array<uint8_t, RU_ULPI_ST10_MAX_MESSAGE_BYTES> out{};
    const size_t n = ulpi_build_st10_message(st10_hdr(), st10_section(), kAllSt10Reports, kSt10Values, 2, out);
    ASSERT_EQ(n, kSt10Message.size());
    EXPECT_TRUE(std::equal(kSt10Message.begin(), kSt10Message.end(), out.begin()));
}

TEST(UlpiATest, St10MessageLayerPowerPadding)
{
    // Only MEAS_UE_LAYER_POWER, 3 layers: 4 + 3 x 2 = 10 octets, padded to 12 (measDataSize 3).
    constexpr ulpi_st10_reports kPowerOnly{false, true, false};
    std::array<uint8_t, RU_ULPI_ST10_MAX_MESSAGE_BYTES> out{};
    out.fill(0xEE);
    ASSERT_EQ(ulpi_build_st10_message(st10_hdr(), st10_section(), kPowerOnly, kSt10Values, 3, out), 28U);
    const std::array<uint8_t, 12> kReport{0x02, 0x00, 0x00, 0x03,  // mf 0 | MEAS_UE_LAYER_POWER, measDataSize 3
                                          0xFE, 0xC1, 0xFE, 0xC1, 0xFE, 0xC1,
                                          0x00, 0x00};  // zero padding
    EXPECT_TRUE(std::equal(kReport.begin(), kReport.end(), out.begin() + 16));
}

TEST(UlpiATest, St10MessageInvalidValues)
{
    // A UE without TV values reports 0x8000 ("invalid measurement result").
    constexpr ulpi_st10_reports kTaeOnly{true, false, false};
    std::array<uint8_t, RU_ULPI_ST10_MAX_MESSAGE_BYTES> out{};
    ASSERT_EQ(ulpi_build_st10_message(st10_hdr(), st10_section(), kTaeOnly, ulpi_st10_ue_values{}, 1, out), 24U);
    EXPECT_EQ(out[16], 0x01);  // mf 0 | MEAS_UE_TAE
    EXPECT_EQ(out[20], 0x80);
    EXPECT_EQ(out[21], 0x00);
}

TEST(UlpiATest, St10MessageRejectsBadInput)
{
    std::array<uint8_t, RU_ULPI_ST10_MAX_MESSAGE_BYTES> out{};
    auto two_sections             = st10_hdr();
    two_sections.numberOfSections = 2;
    EXPECT_EQ(ulpi_build_st10_message(two_sections, st10_section(), kAllSt10Reports, kSt10Values, 2, out), 0U);
    EXPECT_EQ(ulpi_build_st10_message(st10_hdr(), st10_section(), ulpi_st10_reports{}, kSt10Values, 2, out), 0U);
    EXPECT_EQ(ulpi_build_st10_message(st10_hdr(), st10_section(), kAllSt10Reports, kSt10Values, 0, out), 0U);
    EXPECT_EQ(ulpi_build_st10_message(st10_hdr(), st10_section(), kAllSt10Reports, kSt10Values,
                                      RU_MAX_ULPI_LAYERS + 1, out), 0U);
    std::array<uint8_t, 39> short_out{};  // one octet short of the 40-octet message
    EXPECT_EQ(ulpi_build_st10_message(st10_hdr(), st10_section(), kAllSt10Reports, kSt10Values, 2, short_out), 0U);
    static_assert(RU_ULPI_ST10_MAX_MESSAGE_BYTES == 52);  // 8 + 8 + 8 + (4 + 8 x 2) + 8
}

namespace {

struct St10EncodeCase final
{
    float   input{};
    uint8_t mu{};
    int16_t expected{};
};

class UlpiASt10TaeTest : public ::testing::TestWithParam<St10EncodeCase>
{
};
class UlpiASt10FreqOffsetTest : public ::testing::TestWithParam<St10EncodeCase>
{
};
class UlpiASt10LayerPowerTest : public ::testing::TestWithParam<St10EncodeCase>
{
};

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
constexpr int16_t kInvalid = -32768;  // 0x8000

} // namespace

TEST_P(UlpiASt10TaeTest, Encodes)
{
    EXPECT_EQ(ulpi_st10_ue_tae(GetParam().input, GetParam().mu), GetParam().expected);
}

// One step is 2^(1 - mu) x Tc, Tc = 1 / (480 kHz x 4096): 1966.08 steps per us at mu 1.
INSTANTIATE_TEST_SUITE_P(UlpiATest, UlpiASt10TaeTest,
                         ::testing::Values(St10EncodeCase{1.F, 1, 1966}, St10EncodeCase{-1.F, 1, -1966},
                                           St10EncodeCase{1.F, 0, 983},    // 983.04
                                           St10EncodeCase{1.F, 2, 3932},   // 3932.16
                                           St10EncodeCase{0.F, 1, 0},
                                           St10EncodeCase{16.7F, 1, 32767},  // beyond +0.5 symbol (16.67 us)
                                           St10EncodeCase{-16.7F, 1, -32767},
                                           St10EncodeCase{kNaN, 1, kInvalid},
                                           St10EncodeCase{1.F, 7, kInvalid}));

TEST_P(UlpiASt10FreqOffsetTest, Encodes)
{
    EXPECT_EQ(ulpi_st10_ue_freq_offset(GetParam().input, GetParam().mu), GetParam().expected);
}

// One step is 2^(mu - 2) Hz: 0.5 Hz at mu 1.
INSTANTIATE_TEST_SUITE_P(UlpiATest, UlpiASt10FreqOffsetTest,
                         ::testing::Values(St10EncodeCase{100.F, 1, 200}, St10EncodeCase{100.F, 0, 400},
                                           St10EncodeCase{100.F, 2, 100}, St10EncodeCase{-0.108F, 1, 0},
                                           St10EncodeCase{15000.F, 1, 30000},  // +0.5 subcarrier at 30 kHz
                                           St10EncodeCase{15001.F, 1, 30000},
                                           St10EncodeCase{-20000.F, 1, -30000},
                                           St10EncodeCase{kNaN, 1, kInvalid},
                                           St10EncodeCase{100.F, 7, kInvalid}));

TEST_P(UlpiASt10LayerPowerTest, Encodes)
{
    EXPECT_EQ(ulpi_st10_ue_layer_power(GetParam().input), GetParam().expected);
}

// One step is 0.1 dBm/PRB; the range is [-204.8, 204.7] dBm/PRB.
INSTANTIATE_TEST_SUITE_P(UlpiATest, UlpiASt10LayerPowerTest,
                         ::testing::Values(St10EncodeCase{-31.873F, 0, -319}, St10EncodeCase{0.F, 0, 0},
                                           St10EncodeCase{0.04F, 0, 0}, St10EncodeCase{204.7F, 0, 2047},
                                           St10EncodeCase{300.F, 0, 2047}, St10EncodeCase{-204.8F, 0, -2048},
                                           St10EncodeCase{-300.F, 0, -2048},
                                           St10EncodeCase{kNaN, 0, kInvalid}));

TEST(UlpiATest, St10LayerPowerFromTvRsrp)
{
    // TV 8712 UE: rsrpdB 3.005, ul_gain_calibration 48.68, 4 Rx antennas, 2 layers:
    // 3.005 - 48.68 + 10 log10(12 x 4 / 2) = 3.005 - 48.68 + 13.80211 = -31.87289 dBm/PRB.
    EXPECT_NEAR(ulpi_st10_layer_power_dbm_per_prb(3.005F, 48.68F, 4, 2), -31.87289F, 1.0e-4F);
    EXPECT_TRUE(std::isnan(ulpi_st10_layer_power_dbm_per_prb(3.005F, 48.68F, 0, 2)));
    EXPECT_TRUE(std::isnan(ulpi_st10_layer_power_dbm_per_prb(3.005F, 48.68F, 4, 0)));
}

TEST(UlpiATest, St10ValuesFromTv)
{
    ulpi_st10_tv_inputs tv{};
    tv.timing_offset_us       = 1.F;
    tv.freq_offset_hz         = 100.F;
    tv.rsrp_db                = 3.005F;
    tv.ul_gain_calibration_db = 48.68F;
    tv.num_layers             = 2;
    tv.num_rx_ant             = 4;
    tv.mu                     = 1;
    const auto values = ulpi_st10_values_from_tv(tv);
    EXPECT_EQ(values.ue_tae, 1966);
    EXPECT_EQ(values.ue_layer_power, -319);
    EXPECT_EQ(values.ue_freq_offset, 200);

    // A missing input gives the invalid value for its report only.
    tv.ul_gain_calibration_db.reset();
    tv.timing_offset_us.reset();
    const auto partial = ulpi_st10_values_from_tv(tv);
    EXPECT_EQ(partial.ue_tae, kInvalid);
    EXPECT_EQ(partial.ue_layer_power, kInvalid);
    EXPECT_EQ(partial.ue_freq_offset, 200);
}

TEST(UlpiATest, MatchLayerToTvRecordsPduIndex)
{
    // The layer matches the second expect, which belongs to PDU 7 of the TV.
    ulpi_pusch_tv_layer_expect other{};
    other.ue_index  = 3;
    other.pdu_index = 4;
    ulpi_pusch_tv_layer_expect mine{};
    mine.ue_index  = UE_INDEX;
    mine.layer     = LAYER;
    mine.num_prb   = NUM_PRBC;
    mine.num_sym   = NUM_SYMBOL;
    mine.pdu_index = 7;
    const std::vector<ulpi_pusch_tv_layer_expect> expects{other, mine};

    ulpi_layer_assoc layer{};
    layer.ue_index   = UE_INDEX;
    layer.layer      = LAYER;
    layer.num_prbc   = NUM_PRBC;
    layer.num_symbol = NUM_SYMBOL;
    ASSERT_EQ(ulpi_match_layer_to_tv(layer, expects, nullptr), 0);
    EXPECT_TRUE(layer.matched);
    EXPECT_EQ(layer.pdu_index, 7);
}

TEST(UlpiATest, PduLayerExpectsUseOduLayerNumbering)
{
    // The O-DU numbers a UE's layers 0, 1, ... in DMRS port order: ports 2 and 3 are layers 0 and 1.
    ulpi_pusch_tv_layer_expect pdu{};
    pdu.ue_index   = 5;
    pdu.dmrs_ports = 0b1100;
    pdu.pdu_index  = 5;
    std::vector<ulpi_pusch_tv_layer_expect> expects;
    ulpi_append_pdu_layer_expects(pdu, expects);
    ASSERT_EQ(expects.size(), 2U);
    EXPECT_EQ(expects[0].layer, 0);
    EXPECT_EQ(expects[1].layer, 1);
    EXPECT_EQ(expects[1].ue_index, 5);
    EXPECT_EQ(expects[1].pdu_index, 5);
}

TEST(UlpiATest, MatchLayerToTvAcceptsMuMimoPortsAndSplitGrants)
{
    // UE 1 has DMRS ports 2 and 3 and a 300-PRB grant, which the O-DU sends as two sections:
    // PRBs 0-254 and 255-299.
    ulpi_pusch_tv_layer_expect pdu{};
    pdu.ue_index   = 1;
    pdu.num_prb    = 300;
    pdu.num_sym    = NUM_SYMBOL;
    pdu.dmrs_ports = 0b1100;
    pdu.pdu_index  = 1;
    std::vector<ulpi_pusch_tv_layer_expect> expects;
    ulpi_append_pdu_layer_expects(pdu, expects);

    const auto layer_in = [](uint16_t start_prbc, uint16_t num_prbc) {
        ulpi_layer_assoc l{};
        l.ue_index         = 1;
        l.layer            = 1;  // the UE's second layer ...
        l.dmrs_port_number = 3;  // ... on DMRS port 3
        l.start_prbc       = start_prbc;
        l.num_prbc         = num_prbc;
        l.num_symbol       = NUM_SYMBOL;
        return l;
    };
    auto first = layer_in(0, 255);
    auto second = layer_in(255, 45);
    EXPECT_EQ(ulpi_match_layer_to_tv(first, expects, nullptr), 0);
    EXPECT_EQ(ulpi_match_layer_to_tv(second, expects, nullptr), 0);
    EXPECT_EQ(second.pdu_index, 1);

    auto outside = layer_in(255, 46);  // PRB 300 is past the grant
    EXPECT_EQ(ulpi_match_layer_to_tv(outside, expects, nullptr), -1);
    EXPECT_FALSE(outside.matched);
}

TEST(UlpiATest, MatchLayerToTvAllPrbsSectionMustNotStartAfterGrant)
{
    // UE 2: one layer on DMRS port 0, a full-band grant of PRBs 0-272.
    ulpi_pusch_tv_layer_expect pdu{};
    pdu.ue_index   = 2;
    pdu.num_prb    = 273;
    pdu.num_sym    = NUM_SYMBOL;
    pdu.dmrs_ports = 0b1;
    pdu.pdu_index  = 2;
    std::vector<ulpi_pusch_tv_layer_expect> expects;
    ulpi_append_pdu_layer_expects(pdu, expects);

    const auto all_prbs_from = [](uint16_t start_prbc) {
        ulpi_layer_assoc l{};
        l.ue_index   = 2;
        l.start_prbc = start_prbc;
        l.num_prbc   = 0;  // all PRBs
        l.num_symbol = NUM_SYMBOL;
        return l;
    };
    auto full = all_prbs_from(0);
    EXPECT_EQ(ulpi_match_layer_to_tv(full, expects, nullptr), 0);
    EXPECT_EQ(full.pdu_index, 2);

    auto late = all_prbs_from(10);  // starts after the grant
    EXPECT_EQ(ulpi_match_layer_to_tv(late, expects, nullptr), -1);
    EXPECT_FALSE(late.matched);
}

TEST(UlpiATest, GroupLayerSeparatesSdmaUes)
{
    // SDMA group of two one-layer UEs: UE 0 on portListIndex 1, UE 1 on portListIndex 2. Both
    // have layer 0 in their ueId; the TV layer must come from the portListIndex.
    const auto group = make_group_4();
    const uint16_t rep_ue = ulpi_encode_ue_id(0, 0, LAYER_BITS);
    const uint16_t mem_ue = ulpi_encode_ue_id(1, 0, LAYER_BITS);
    auto se10_body = build_se10_bgt11_body({
        .num_portc = NUM_PORTC,
        .first_pli = FIRST_PLI,
        .member_ue_id = mem_ue,
        .member_pli = MEMBER_PLI,
    });
    auto se24_body = build_se24_lead2_cont0(CONT_PORT);

    ulpi_se10_decoded se10{};
    ulpi_se24_decoded se24{};
    ASSERT_EQ(ulpi_decode_se10(se10_body.data(), se10_body.size(), rep_ue, group, LAYER_BITS, se10, nullptr), 0);
    ASSERT_EQ(ulpi_decode_se24(se24_body.data(), se24_body.size(), se24, nullptr), 0);
    std::vector<ulpi_layer_assoc> layers;
    ASSERT_EQ(ulpi_build_layer_assoc(SECTION_ID, START_PRBC, NUM_PRBC, START_SYM, NUM_SYMBOL, RB, SYM_INC,
                                     se10, se24, LAYER_BITS, layers, nullptr), 0);
    ASSERT_EQ(layers.size(), 2U);
    EXPECT_EQ(layers[0].layer, 0);
    EXPECT_EQ(layers[1].layer, 0);
    EXPECT_EQ(ulpi_group_layer(layers[0]), 0);
    EXPECT_EQ(ulpi_group_layer(layers[1]), 1);
}

TEST(UlpiATest, GroupLayerOfOneUeIsItsLayer)
{
    // One UE with two layers on portListIndex 1 and 2: the group layer is the UE's layer.
    ulpi_layer_assoc first{};
    first.layer           = 0;
    first.port_list_index = 1;
    ulpi_layer_assoc second{};
    second.layer           = 1;
    second.port_list_index = 2;
    EXPECT_EQ(ulpi_group_layer(first), first.layer);
    EXPECT_EQ(ulpi_group_layer(second), second.layer);

    const ulpi_layer_assoc unset{};  // portListIndex 0 is rejected at decode
    EXPECT_EQ(ulpi_group_layer(unset), 0);
}

TEST(UlpiATest, TxqCountTwoBanksWhenTheyFit)
{
    // mMIMO: 28 + 32 + 28 = 88 queues fit under the cap.
    EXPECT_EQ(ulpi_num_txqs(LEGACY_TXQS + MMIMO_SRS_TXQS, TXQ_CAP), 2 * ULPI_BANK_TXQS);
    EXPECT_EQ(ulpi_num_txqs(TXQ_CAP - 2 * ULPI_BANK_TXQS, TXQ_CAP), 2 * ULPI_BANK_TXQS);  // exactly full
}

TEST(UlpiATest, TxqCountOneBankWhenOnlyOneFits)
{
    EXPECT_EQ(ulpi_num_txqs(TXQ_CAP - 2 * ULPI_BANK_TXQS + 1, TXQ_CAP), ULPI_BANK_TXQS);
    EXPECT_EQ(ulpi_num_txqs(TXQ_CAP - ULPI_BANK_TXQS, TXQ_CAP), ULPI_BANK_TXQS);  // exactly full
}

TEST(UlpiATest, TxqCountNoneWhenNoBankFits)
{
    // The former 64-queue cap with mMIMO: 28 + 32 leaves 4 queues, fewer than one bank.
    constexpr int FORMER_TXQ_CAP = 64;
    EXPECT_FALSE(ulpi_num_txqs(LEGACY_TXQS + MMIMO_SRS_TXQS, FORMER_TXQ_CAP).has_value());
    EXPECT_FALSE(ulpi_num_txqs(TXQ_CAP - ULPI_BANK_TXQS + 1, TXQ_CAP).has_value());
}

TEST(UlpiATest, UserGroupLayersPerUe)
{
    // Interleaved layers of two UEs: [UE 0 L0, UE 1 L0, UE 0 L1, UE 1 L1].
    ulpi_user_group_assoc assoc{};
    for(const int ue : {0, 1, 0, 1})
    {
        ulpi_layer_assoc l{};
        l.ue_index = static_cast<uint16_t>(ue);
        assoc.layers.push_back(l);
    }
    EXPECT_TRUE(assoc.is_first_layer_of_ue(0));
    EXPECT_TRUE(assoc.is_first_layer_of_ue(1));
    EXPECT_FALSE(assoc.is_first_layer_of_ue(2));
    EXPECT_FALSE(assoc.is_first_layer_of_ue(3));
    EXPECT_FALSE(assoc.is_first_layer_of_ue(4));  // no layer 4
    EXPECT_EQ(assoc.num_layers_of_ue(0), 2U);
    EXPECT_EQ(assoc.num_layers_of_ue(1), 2U);
    EXPECT_EQ(assoc.num_layers_of_ue(2), 0U);
}

TEST(UlpiATest, St10ReportsFromMeasTypeIds)
{
    ulpi_st10_reports reports{};
    EXPECT_FALSE(reports.any());
    EXPECT_TRUE(reports.add(1));   // MEAS_UE_TAE
    EXPECT_TRUE(reports.add(3));   // MEAS_UE_FREQ_OFFSET
    EXPECT_TRUE(reports.ue_tae);
    EXPECT_FALSE(reports.ue_layer_power);
    EXPECT_TRUE(reports.ue_freq_offset);
    EXPECT_TRUE(reports.add(2));   // MEAS_UE_LAYER_POWER
    EXPECT_TRUE(reports.ue_layer_power);
    EXPECT_FALSE(reports.add(0));  // reserved
    EXPECT_FALSE(reports.add(4));  // MEAS_IPN_ALLOC: not sent by the RU emulator
    EXPECT_FALSE(reports.add(5));  // MEAS_IPN_UNALLOC

    ulpi_st10_reports other{};
    EXPECT_TRUE(other.add(2));
    ulpi_st10_reports all{};
    all.include(reports);
    all.include(other);
    EXPECT_TRUE(all.ue_tae && all.ue_layer_power && all.ue_freq_offset);
}

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}

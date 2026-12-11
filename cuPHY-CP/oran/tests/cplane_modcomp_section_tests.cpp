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
#include <numbers>
#include <optional>
#include <string_view>
#include <system_error>
#include <vector>

#include <aerial-fh-driver/oran.hpp>

#include <gtest/gtest.h>
#include <tl/expected.hpp>

#include "cplane_test_helpers.hpp"
#include "fapi_test_helpers.hpp"
#include "oran/bfw_store.hpp"
#include "oran/bfw_utils.hpp"
#include "oran/cplane_types.hpp"
#include "oran/fapi_to_cplane.hpp"
#include "oran/modcomp_utils.hpp"
#include "oran/numerology.hpp"
#include "oran/oran_errors.hpp"
#include "oran/prach_utils.hpp"

// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers,cppcoreguidelines-pro-type-union-access)
namespace {

using aerial::oran::build_modcomp_ext5;
using aerial::oran::calculate_bandwidth_scaler;
using aerial::oran::ChannelType;
using aerial::oran::CompressionMethod;
using aerial::oran::compute_modcomp_section;
using aerial::oran::convert_prb_chunks_to_cplane;
using aerial::oran::CPlaneSlotData;
using aerial::oran::DEFAULT_CSF;
using aerial::oran::DmrsModcompConfig;
using aerial::oran::DynamicBfwSource;
using aerial::oran::DynamicBfwSourceMode;
using aerial::oran::encode_modcomp_scaler;
using aerial::oran::get_qam_constellation_scaler;
using aerial::oran::has_ext;
using aerial::oran::OranCPlaneConfig;
using aerial::oran::OranCPlaneSectionInfo;
using aerial::oran::OranErrc;
using aerial::oran::OranSlotTiming;
using aerial::oran::PrachConfig;
using aerial::oran::PrbChunk;
using aerial::oran::QamOrder;
using aerial::oran::SectionExtMask;
using aerial::oran::SectionIdState;
using aerial::oran::test::create_30khz_numerology;
using aerial::oran::test::expect_section_eq;
using aerial::oran::test::ExpectedSectionBuilder;
using aerial::oran::test::reserve_test_slot_data;

inline constexpr std::uint16_t RE_MASK_ALL_RES = aerial::oran::RE_MASK_ALL_RES;

TEST(BuildModcompExt5, SingleSectionDataOnly) {
    struct TestCase final {
        std::string_view description;
        ChannelType channel_type{};
        QamOrder qam_order{};
        float beta{};
        std::uint16_t re_mask{};
        DmrsModcompConfig dmrs_config{};
        std::uint16_t bandwidth_prbs{};
        std::uint8_t expected_num_sections{1};
        QamOrder expected_scaling_qam{};
    };

    static constexpr std::array CASES = {
            TestCase{
                    "Pdsch_64Qam_0dB_50prb",
                    ChannelType::Pdsch,
                    QamOrder::Qam64,
                    1.0F,
                    RE_MASK_ALL_RES,
                    DmrsModcompConfig::None,
                    50,
                    1,
                    QamOrder::Qam64},
            TestCase{
                    "Pdsch_256Qam_3dB_273prb",
                    ChannelType::Pdsch,
                    QamOrder::Qam256,
                    1.4125F,
                    RE_MASK_ALL_RES,
                    DmrsModcompConfig::None,
                    273,
                    1,
                    QamOrder::Qam256},
            TestCase{
                    "Pdsch_Qpsk_Minus3dB_100prb",
                    ChannelType::Pdsch,
                    QamOrder::Qpsk,
                    0.7079F,
                    RE_MASK_ALL_RES,
                    DmrsModcompConfig::None,
                    100,
                    1,
                    QamOrder::Qpsk},
            TestCase{
                    "Ssb_0dB_20prb",
                    ChannelType::Ssb,
                    QamOrder::Qpsk,
                    1.0F,
                    RE_MASK_ALL_RES,
                    DmrsModcompConfig::None,
                    20,
                    1,
                    QamOrder::Qpsk},
            TestCase{
                    "Ssb_3dB_20prb",
                    ChannelType::Ssb,
                    QamOrder::Qpsk,
                    1.4125F,
                    RE_MASK_ALL_RES,
                    DmrsModcompConfig::None,
                    20,
                    1,
                    QamOrder::Qpsk},
            TestCase{
                    "Pdcch_0dB_48prb",
                    ChannelType::Pdcch,
                    QamOrder::Qpsk,
                    1.0F,
                    RE_MASK_ALL_RES,
                    DmrsModcompConfig::None,
                    48,
                    1,
                    QamOrder::Qpsk},
            TestCase{
                    "CsiRs_0dB_52prb",
                    ChannelType::CsiRs,
                    QamOrder::Qpsk,
                    1.0F,
                    RE_MASK_ALL_RES,
                    DmrsModcompConfig::None,
                    52,
                    1,
                    QamOrder::Qpsk},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);

        const PrbChunk chunk{
                .rb_start = 0,
                .rb_size = tc.bandwidth_prbs,
                .re_mask = tc.re_mask,
                .start_symbol_index = 0,
                .num_of_symbols = 14,
                .channel_type = tc.channel_type,
                .qam_order = tc.qam_order,
                .beta = tc.beta,
                .dmrs_config = tc.dmrs_config,
        };

        const float bw_scaler = calculate_bandwidth_scaler(tc.bandwidth_prbs);
        const auto result = build_modcomp_ext5(chunk, bw_scaler);
        ASSERT_TRUE(result.has_value()) << result.error().message();

        EXPECT_EQ(result->scaling.qam_order, tc.expected_scaling_qam);
        EXPECT_GT(result->scaling.scaling_value_0, 0.0F);
        EXPECT_GT(result->scaling.iq_width, 0);

        const auto [s1, s2] = result->ext5_wire.extract();

        if (tc.channel_type == ChannelType::Pdcch) {
            // PDCCH modcomp splits the CORESET into DMRS (0x444) and data (0xBBB)
            // RE groups (both QPSK), so SE5 carries two sections.
            constexpr std::uint16_t PDCCH_DMRS_RE_MASK = 0x0444;
            constexpr std::uint16_t PDCCH_DATA_RE_MASK = 0x0BBB;
            EXPECT_EQ(result->scaling.num_sections, 2);
            EXPECT_TRUE(result->scaling.scaling_value_1.has_value());
            EXPECT_EQ(s1.re_mask, PDCCH_DMRS_RE_MASK);
            EXPECT_GT(s1.scale_offset, 0);
            EXPECT_EQ(s1.csf, DEFAULT_CSF);
            EXPECT_EQ(s2.re_mask, PDCCH_DATA_RE_MASK);
            EXPECT_GT(s2.scale_offset, 0);
            EXPECT_EQ(s2.csf, DEFAULT_CSF);
        } else {
            EXPECT_EQ(result->scaling.num_sections, 1);
            EXPECT_FALSE(result->scaling.scaling_value_1.has_value());
            EXPECT_EQ(s1.re_mask, tc.re_mask);
            EXPECT_GT(s1.scale_offset, 0);
            EXPECT_EQ(s1.csf, DEFAULT_CSF);
            EXPECT_EQ(s2.re_mask, 0);
            EXPECT_EQ(s2.scale_offset, 0);
        }

        EXPECT_EQ(result->ext5_hdr.extType.get(), ORAN_CMSG_SECTION_EXT_TYPE_5);
        EXPECT_EQ(result->ext5_hdr.ef.get(), 0);
    }
}

TEST(BuildModcompExt5, NonMuxedDmrs) {
    struct TestCase final {
        std::string_view description;
        float beta{};
        std::uint16_t re_mask{};
        std::uint16_t bandwidth_prbs{};
    };

    static constexpr std::array CASES = {
            TestCase{"Common_0dB_50prb", 1.0F, 0x0AAA, 50},
            TestCase{"Common_3dB_273prb", 1.4125F, 0x0AAA, 273},
            TestCase{"NonCommon_0dB_100prb", 1.0F, 0x0555, 100},
            TestCase{"Common_3dB_1prb", 1.4125F, 0x0AAA, 1},
    };

    static constexpr float SQRT_2 = std::numbers::sqrt2_v<float>;

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);

        const PrbChunk chunk{
                .rb_start = 0,
                .rb_size = tc.bandwidth_prbs,
                .re_mask = tc.re_mask,
                .start_symbol_index = 2,
                .num_of_symbols = 1,
                .channel_type = ChannelType::PdschDmrs,
                .qam_order = QamOrder::Qpsk,
                .beta = tc.beta,
                .dmrs_config = DmrsModcompConfig::NonMuxedCommon,
        };

        const float bw_scaler = calculate_bandwidth_scaler(tc.bandwidth_prbs);
        const auto result = build_modcomp_ext5(chunk, bw_scaler);
        ASSERT_TRUE(result.has_value()) << result.error().message();

        EXPECT_EQ(result->scaling.num_sections, 1);
        EXPECT_EQ(result->scaling.qam_order, QamOrder::Qpsk);

        const auto expected_section =
                compute_modcomp_section(tc.beta * SQRT_2, QamOrder::Qpsk, bw_scaler);
        ASSERT_TRUE(expected_section.has_value());
        EXPECT_FLOAT_EQ(result->scaling.scaling_value_0, expected_section->scaling_value);
        EXPECT_EQ(result->scaling.iq_width, expected_section->iq_width);

        const auto [s1, s2] = result->ext5_wire.extract();
        EXPECT_EQ(s1.re_mask, tc.re_mask);
        EXPECT_EQ(s2.re_mask, 0);
    }
}

TEST(BuildModcompExt5, MuxedDmrsDualSection) {
    struct TestCase final {
        std::string_view description;
        QamOrder qam_order{};
        float beta{};
        std::uint16_t dmrs_re_mask{};
        DmrsModcompConfig dmrs_config{};
        std::uint16_t bandwidth_prbs{};
    };

    static const std::array cases = {
            TestCase{
                    "64Qam_MuxedCommon_0dB_50prb",
                    QamOrder::Qam64,
                    1.0F,
                    0x0AAA,
                    DmrsModcompConfig::MuxedCommon,
                    50},
            TestCase{
                    "256Qam_MuxedNonCommon_3dB_273prb",
                    QamOrder::Qam256,
                    1.4125F,
                    0x0555,
                    DmrsModcompConfig::MuxedNonCommon,
                    273},
            TestCase{
                    "16Qam_MuxedCommon_0dB_132prb",
                    QamOrder::Qam16,
                    1.0F,
                    0x0AAA,
                    DmrsModcompConfig::MuxedCommon,
                    132},
            TestCase{
                    "Qpsk_MuxedCommon_0dB_50prb",
                    QamOrder::Qpsk,
                    1.0F,
                    0x0AAA,
                    DmrsModcompConfig::MuxedCommon,
                    50},
    };

    for (const auto &tc : cases) {
        SCOPED_TRACE(tc.description);

        const PrbChunk chunk{
                .rb_start = 0,
                .rb_size = tc.bandwidth_prbs,
                .re_mask = tc.dmrs_re_mask,
                .start_symbol_index = 2,
                .num_of_symbols = 1,
                .channel_type = ChannelType::Pdsch,
                .qam_order = tc.qam_order,
                .beta = tc.beta,
                .dmrs_config = tc.dmrs_config,
        };

        const float bw_scaler = calculate_bandwidth_scaler(tc.bandwidth_prbs);
        const auto result = build_modcomp_ext5(chunk, bw_scaler);
        ASSERT_TRUE(result.has_value()) << result.error().message();

        EXPECT_EQ(result->scaling.num_sections, 2);
        EXPECT_EQ(result->scaling.qam_order, tc.qam_order);

        const auto dmrs_section = compute_modcomp_section(tc.beta, QamOrder::Qpsk, bw_scaler);
        ASSERT_TRUE(dmrs_section.has_value());
        EXPECT_FLOAT_EQ(result->scaling.scaling_value_0, dmrs_section->scaling_value);

        const auto data_section = compute_modcomp_section(tc.beta, tc.qam_order, bw_scaler);
        ASSERT_TRUE(data_section.has_value());
        ASSERT_TRUE(result->scaling.scaling_value_1.has_value());
        EXPECT_FLOAT_EQ(
                result->scaling.scaling_value_1.value_or(0.0F), data_section->scaling_value);

        EXPECT_EQ(
                result->scaling.iq_width, std::max(dmrs_section->iq_width, data_section->iq_width));

        const auto [s1, s2] = result->ext5_wire.extract();
        EXPECT_EQ(s1.re_mask, tc.dmrs_re_mask);
        EXPECT_EQ(
                s2.re_mask,
                static_cast<std::uint16_t>(~static_cast<unsigned>(tc.dmrs_re_mask) & 0x0FFFU));

        if (tc.qam_order != QamOrder::Qpsk) {
            EXPECT_EQ(s2.csf, 1);
        }
    }
}

TEST(BuildModcompExt5, ErrorCases) {
    struct TestCase final {
        std::string_view description;
        ChannelType channel_type{};
        QamOrder qam_order{};
        float beta{};
        DmrsModcompConfig dmrs_config{};
        std::uint16_t bandwidth_prbs{};
    };

    static constexpr std::array CASES = {
            TestCase{
                    "ExtremelyHighBeta_Overflow",
                    ChannelType::Pdsch,
                    QamOrder::Qam256,
                    100.0F,
                    DmrsModcompConfig::None,
                    1},
            TestCase{
                    "NonMuxedDmrs_HighBeta_Overflow",
                    ChannelType::PdschDmrs,
                    QamOrder::Qpsk,
                    50.0F,
                    DmrsModcompConfig::NonMuxedCommon,
                    1},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);

        const PrbChunk chunk{
                .rb_start = 0,
                .rb_size = tc.bandwidth_prbs,
                .re_mask = RE_MASK_ALL_RES,
                .channel_type = tc.channel_type,
                .qam_order = tc.qam_order,
                .beta = tc.beta,
                .dmrs_config = tc.dmrs_config,
        };

        const float bw_scaler = calculate_bandwidth_scaler(tc.bandwidth_prbs);
        const auto result = build_modcomp_ext5(chunk, bw_scaler);
        ASSERT_FALSE(result.has_value());
        EXPECT_EQ(result.error(), make_error_code(OranErrc::ModCompScalerEncodingFailed));
    }
}

TEST(ProcessChunksIntoSections, ModcompExt5Attached) {
    struct TestCase final {
        std::string_view description;
        PrbChunk input_chunk;
        CompressionMethod compression{};
        std::uint16_t bandwidth_prbs{50};
        ExpectedSectionBuilder expected;
    };

    static constexpr std::uint16_t BW = 50;
    const float bw_scaler = calculate_bandwidth_scaler(BW);

    const float qam64_sv = get_qam_constellation_scaler(QamOrder::Qam64);
    const auto qam64_wire = encode_modcomp_scaler(qam64_sv * bw_scaler);
    ASSERT_TRUE(qam64_wire.has_value());

    const float qpsk_sv = get_qam_constellation_scaler(QamOrder::Qpsk);
    const auto qpsk_wire = encode_modcomp_scaler(qpsk_sv * bw_scaler);
    ASSERT_TRUE(qpsk_wire.has_value());

    static constexpr float SQRT_2 = std::numbers::sqrt2_v<float>;
    const float dmrs_sv = SQRT_2;
    const auto dmrs_wire = encode_modcomp_scaler(dmrs_sv * bw_scaler);
    ASSERT_TRUE(dmrs_wire.has_value());

    static const std::array cases = {
            TestCase{
                    "Pdsch_DataOnly_64Qam_0dB",
                    PrbChunk{
                            .port_mask = 0x1,
                            .rb_start = 0,
                            .rb_size = BW,
                            .re_mask = RE_MASK_ALL_RES,
                            .start_symbol_index = 0,
                            .num_of_symbols = 14,
                            .channel_type = ChannelType::Pdsch,
                            .qam_order = QamOrder::Qam64,
                            .beta = 1.0F,
                            .dmrs_config = DmrsModcompConfig::None},
                    CompressionMethod::ModulationCompression,
                    BW,
                    ExpectedSectionBuilder{
                            .num_prbc = 0, // full BW → numPrbc=0
                            .re_mask = RE_MASK_ALL_RES,
                            .ef = 1,
                            .ext5 =
                                    {{.s1_re_mask = RE_MASK_ALL_RES,
                                      .s1_scale_offset = *qam64_wire,
                                      .s1_csf = 1}},
                            .scaling =
                                    {{.scaling_value_0 = qam64_sv,
                                      .scaling_value_1 = std::nullopt,
                                      .csf_1 = std::nullopt,
                                      .re_mask_1 = std::nullopt,
                                      .iq_width = 3,
                                      .num_sections = 1,
                                      .qam_order = QamOrder::Qam64}}}},
            TestCase{
                    "PdschDmrs_NonMuxed_0dB",
                    PrbChunk{
                            .port_mask = 0x1,
                            .rb_start = 0,
                            .rb_size = BW,
                            .re_mask = 0x0AAA,
                            .start_symbol_index = 2,
                            .num_of_symbols = 1,
                            .channel_type = ChannelType::PdschDmrs,
                            .qam_order = QamOrder::Qpsk,
                            .beta = 1.0F,
                            .dmrs_config = DmrsModcompConfig::NonMuxedCommon},
                    CompressionMethod::ModulationCompression,
                    BW,
                    ExpectedSectionBuilder{
                            .num_prbc = 0, // full BW → numPrbc=0
                            .re_mask = 0x0AAA,
                            .num_symbol = 1,
                            .ef = 1,
                            .ext5 =
                                    {{.s1_re_mask = 0x0AAA,
                                      .s1_scale_offset = *dmrs_wire,
                                      .s1_csf = 1}},
                            .scaling =
                                    {{.scaling_value_0 = dmrs_sv,
                                      .scaling_value_1 = std::nullopt,
                                      .csf_1 = std::nullopt,
                                      .re_mask_1 = std::nullopt,
                                      .iq_width = 1,
                                      .num_sections = 1,
                                      .qam_order = QamOrder::Qpsk}}}},
            TestCase{
                    "Pdsch_MuxedDmrs_64Qam_0dB",
                    PrbChunk{
                            .port_mask = 0x1,
                            .rb_start = 0,
                            .rb_size = BW,
                            .re_mask = 0x0AAA,
                            .start_symbol_index = 2,
                            .num_of_symbols = 1,
                            .channel_type = ChannelType::Pdsch,
                            .qam_order = QamOrder::Qam64,
                            .beta = 1.0F,
                            .dmrs_config = DmrsModcompConfig::MuxedCommon},
                    CompressionMethod::ModulationCompression,
                    BW,
                    ExpectedSectionBuilder{
                            .num_prbc = 0, // full BW → numPrbc=0
                            .re_mask = 0x0AAA,
                            .num_symbol = 1,
                            .ef = 1,
                            .ext5 =
                                    {{.s1_re_mask = 0x0AAA,
                                      .s1_scale_offset = *qpsk_wire,
                                      .s1_csf = 0,
                                      .s2_re_mask = 0x0555,
                                      .s2_scale_offset = *qam64_wire,
                                      .s2_csf = 1}},
                            .scaling =
                                    {{.scaling_value_0 = qpsk_sv,
                                      .scaling_value_1 = qam64_sv,
                                      .csf_1 = 1,
                                      .re_mask_1 = 0x0555,
                                      .iq_width = 3,
                                      .num_sections = 2,
                                      .qam_order = QamOrder::Qam64}}}},
            TestCase{
                    "Ssb_0dB",
                    PrbChunk{
                            .port_mask = 0x1,
                            .rb_start = 0,
                            .rb_size = BW,
                            .re_mask = RE_MASK_ALL_RES,
                            .start_symbol_index = 4,
                            .num_of_symbols = 4,
                            .channel_type = ChannelType::Ssb,
                            .qam_order = QamOrder::Qpsk,
                            .beta = 1.0F},
                    CompressionMethod::ModulationCompression,
                    BW,
                    ExpectedSectionBuilder{
                            .num_prbc = 0, // full BW → numPrbc=0
                            .num_symbol = 4,
                            .ef = 1,
                            .ext5 =
                                    {{.s1_re_mask = RE_MASK_ALL_RES,
                                      .s1_scale_offset = *qpsk_wire,
                                      .s1_csf = 1}},
                            .scaling =
                                    {{.scaling_value_0 = qpsk_sv,
                                      .scaling_value_1 = std::nullopt,
                                      .csf_1 = std::nullopt,
                                      .re_mask_1 = std::nullopt,
                                      .iq_width = 1,
                                      .num_sections = 1,
                                      .qam_order = QamOrder::Qpsk}}}},
            TestCase{
                    "Pdsch_ModcompDisabled",
                    PrbChunk{
                            .port_mask = 0x1,
                            .rb_start = 0,
                            .rb_size = BW,
                            .re_mask = RE_MASK_ALL_RES,
                            .start_symbol_index = 0,
                            .num_of_symbols = 14,
                            .channel_type = ChannelType::Pdsch,
                            .qam_order = QamOrder::Qam64,
                            .beta = 1.0F},
                    CompressionMethod::None,
                    BW,
                    ExpectedSectionBuilder{
                            .num_prbc = 0, // full BW → numPrbc=0
                            .re_mask = RE_MASK_ALL_RES,
                            .ext5 = std::nullopt,
                            .scaling = std::nullopt}},
    };

    for (const auto &tc : cases) {
        SCOPED_TRACE(tc.description);

        const std::vector<PrbChunk> chunks{tc.input_chunk};

        OranCPlaneConfig config{};
        config.ru_config.dl_compression_method = tc.compression;
        config.bandwidth_prbs = tc.bandwidth_prbs;
        config.port_mask_config = aerial::oran::make_uniform_port_mask_config(1);
        config.direction = DIRECTION_DOWNLINK;
        config.numerology = create_30khz_numerology();

        const OranSlotTiming timing{};
        SectionIdState section_ids{};
        CPlaneSlotData slot_data{};
        reserve_test_slot_data(slot_data);

        const std::error_code ec = convert_prb_chunks_to_cplane(
                chunks, timing, config, PrachConfig{}, section_ids, slot_data);
        ASSERT_FALSE(ec) << ec.message();
        ASSERT_GE(slot_data.sections.size(), 1U);

        expect_section_eq(slot_data.sections[0], tc.expected.build());
    }
}

TEST(ProcessChunksIntoSections, UdCompHdrSet) {
    static constexpr std::uint16_t BW = 100;
    const float bw_scaler = calculate_bandwidth_scaler(BW);

    const float qpsk_sv = get_qam_constellation_scaler(QamOrder::Qpsk);
    const auto qpsk_wire = encode_modcomp_scaler(qpsk_sv * bw_scaler);
    ASSERT_TRUE(qpsk_wire.has_value());

    const float qam256_sv = get_qam_constellation_scaler(QamOrder::Qam256);
    const auto qam256_wire = encode_modcomp_scaler(qam256_sv * bw_scaler);
    ASSERT_TRUE(qam256_wire.has_value());

    const std::vector<PrbChunk> chunks{
            PrbChunk{
                    .port_mask = 0x1,
                    .rb_start = 0,
                    .rb_size = 50,
                    .re_mask = RE_MASK_ALL_RES,
                    .start_symbol_index = 0,
                    .num_of_symbols = 14,
                    .channel_type = ChannelType::Pdsch,
                    .qam_order = QamOrder::Qpsk,
                    .beta = 1.0F,
                    .dmrs_config = DmrsModcompConfig::None,
            },
            PrbChunk{
                    .port_mask = 0x1,
                    .rb_start = 50,
                    .rb_size = 50,
                    .re_mask = RE_MASK_ALL_RES,
                    .start_symbol_index = 0,
                    .num_of_symbols = 14,
                    .channel_type = ChannelType::Pdsch,
                    .qam_order = QamOrder::Qam256,
                    .beta = 1.0F,
                    .dmrs_config = DmrsModcompConfig::None,
            },
    };

    OranCPlaneConfig config{};
    config.ru_config.dl_compression_method = CompressionMethod::ModulationCompression;
    config.bandwidth_prbs = BW;
    config.port_mask_config = aerial::oran::make_uniform_port_mask_config(1);
    config.direction = DIRECTION_DOWNLINK;
    config.numerology = create_30khz_numerology();

    const OranSlotTiming timing{};
    SectionIdState section_ids{};
    CPlaneSlotData slot_data{};
    reserve_test_slot_data(slot_data);

    const std::error_code ec = convert_prb_chunks_to_cplane(
            chunks, timing, config, PrachConfig{}, section_ids, slot_data);
    ASSERT_FALSE(ec) << ec.message();
    ASSERT_GE(slot_data.sections.size(), 2U);

    const auto expected_s0 =
            ExpectedSectionBuilder{
                    .start_prbc = 0,
                    .num_prbc = 50,
                    .ef = 1,
                    .ext5 =
                            {{.s1_re_mask = RE_MASK_ALL_RES,
                              .s1_scale_offset = *qpsk_wire,
                              .s1_csf = 1}},
                    .scaling =
                            {{.scaling_value_0 = qpsk_sv,
                              .scaling_value_1 = std::nullopt,
                              .csf_1 = std::nullopt,
                              .re_mask_1 = std::nullopt,
                              .iq_width = 1,
                              .num_sections = 1,
                              .qam_order = QamOrder::Qpsk}},
            }
                    .build();
    expect_section_eq(slot_data.sections[0], expected_s0, 0);

    const auto expected_s1 =
            ExpectedSectionBuilder{
                    .section_id = 1,
                    .start_prbc = 50,
                    .num_prbc = 50,
                    .ef = 1,
                    .ext5 =
                            {{.s1_re_mask = RE_MASK_ALL_RES,
                              .s1_scale_offset = *qam256_wire,
                              .s1_csf = 1}},
                    .scaling =
                            {{.scaling_value_0 = qam256_sv,
                              .scaling_value_1 = std::nullopt,
                              .csf_1 = std::nullopt,
                              .re_mask_1 = std::nullopt,
                              .iq_width = 4,
                              .num_sections = 1,
                              .qam_order = QamOrder::Qam256}},
            }
                    .build();
    expect_section_eq(slot_data.sections[1], expected_s1, 1);

    // Modcomp width (4 from 256QAM) is internal metadata; DL wire udCompHdr is 0.
    ASSERT_GE(slot_data.msg_infos.size(), 1U);
    const auto &msg_info = slot_data.msg_infos[0];
    EXPECT_EQ(msg_info.modcomp_iq_width, 4);
    EXPECT_EQ(msg_info.section_common_hdr.sect_1_common_hdr.udCompHdr, 0);
    EXPECT_TRUE(has_ext(msg_info.section_ext_mask, SectionExtMask::Ext5));
}

TEST(ProcessChunksIntoSections, CsiRsMuxedCarriesSectionLocalExt5) {
    // CSI-RS beta != 1.0 to verify the mux overlap path uses the actual CSI-RS
    // beta, not the PrbChunk default. power_control_offset_ss=0 → beta ≈ 0.708.
    const float csirs_beta = aerial::oran::compute_csirs_beta(0);

    // Keep the mux overlap on a data symbol while the PDSCH chunk carries a
    // DMRS bitmap. This extends the existing mux test through the DMRS-region
    // override path, where section masks must remain the carved mux masks.
    const std::vector<PrbChunk> chunks{
            PrbChunk{
                    .port_mask = 0x1,
                    .rb_start = 0,
                    .rb_size = 52,
                    .re_mask = 0x0FFE,
                    .pdsch_csi_mux_id = 1,
                    .start_symbol_index = 4,
                    .num_of_symbols = 1,
                    .channel_type = ChannelType::Pdsch,
                    .qam_order = QamOrder::Qam64,
                    .beta = 1.0F,
                    .dmrs_sym_bitmap = 0x0004,
                    .dmrs_config = DmrsModcompConfig::MuxedCommon,
            },
            PrbChunk{
                    .port_mask = 0x1,
                    .rb_start = 0,
                    .rb_size = 52,
                    .re_mask = 0x0001,
                    .pdsch_csi_mux_id = 1,
                    .start_symbol_index = 4,
                    .num_of_symbols = 1,
                    .channel_type = ChannelType::CsiRs,
                    .qam_order = QamOrder::Qpsk,
                    .beta = csirs_beta,
                    .dmrs_config = DmrsModcompConfig::None,
            },
    };

    OranCPlaneConfig config{};
    config.ru_config.dl_compression_method = CompressionMethod::ModulationCompression;
    config.bandwidth_prbs = 52;
    config.port_mask_config = aerial::oran::make_uniform_port_mask_config(1);
    config.direction = DIRECTION_DOWNLINK;
    config.numerology = create_30khz_numerology();

    const OranSlotTiming timing{};
    SectionIdState section_ids{};
    CPlaneSlotData slot_data{};
    reserve_test_slot_data(slot_data);

    const std::error_code ec = convert_prb_chunks_to_cplane(
            chunks, timing, config, PrachConfig{}, section_ids, slot_data);
    ASSERT_FALSE(ec) << ec.message();
    ASSERT_GE(slot_data.sections.size(), 2U);

    // Find PDSCH and CSI-RS sections
    const OranCPlaneSectionInfo *pdsch_section = nullptr;
    const OranCPlaneSectionInfo *csirs_section = nullptr;
    for (const auto &sec : slot_data.sections) {
        if (sec.csirs_of_multiplex_pdsch_csirs) {
            csirs_section = &sec;
        } else {
            pdsch_section = &sec;
        }
    }
    ASSERT_NE(pdsch_section, nullptr);
    ASSERT_NE(csirs_section, nullptr);

    ASSERT_TRUE(csirs_section->csirs_of_multiplex_pdsch_csirs)
            << "CSI-RS section not marked as muxed";
    ASSERT_GT(csirs_section->section_id_lookback_index, 0) << "Lookback index not set";

    const float bw_scaler = calculate_bandwidth_scaler(52);

    const float pdsch_sv = get_qam_constellation_scaler(QamOrder::Qam64);
    const auto pdsch_wire = encode_modcomp_scaler(pdsch_sv * bw_scaler);
    ASSERT_TRUE(pdsch_wire.has_value());

    const float csirs_sv = csirs_beta; // QPSK scaler is 1.0, so scaling_value == beta
    const auto csirs_wire = encode_modcomp_scaler(csirs_sv * bw_scaler);
    ASSERT_TRUE(csirs_wire.has_value());

    // CSI-RS section: mux flag set and a section-local ext5 for RU modcomp validation
    // numPrbc=0 because rb_size==bandwidth_prbs (full BW)
    const auto expected_csirs =
            ExpectedSectionBuilder{
                    .num_prbc = 0,
                    .re_mask = 0x0001,
                    .num_symbol = 1,
                    .ef = 1,
                    .csirs_of_mux = true,
                    .lookback_index = 1,
                    .ext5 = {{.s1_re_mask = 0x0001, .s1_scale_offset = *csirs_wire, .s1_csf = 0}},
                    .scaling =
                            {{.scaling_value_0 = csirs_sv,
                              .scaling_value_1 = std::nullopt,
                              .csf_1 = std::nullopt,
                              .re_mask_1 = std::nullopt,
                              .iq_width = 1,
                              .num_sections = 1,
                              .qam_order = QamOrder::Qpsk}},
            }
                    .build();
    expect_section_eq(*csirs_section, expected_csirs, 1);

    // PDSCH section: keeps its own single-group SE5 (NOT upgraded with the CSI-RS group),
    // so its mcScaleReMask stays within the PDSCH section reMask (O-RAN compliance).
    // GPU-side metadata still carries the paired CSI-RS scaling group for U-plane folding.
    const auto expected_pdsch =
            ExpectedSectionBuilder{
                    .num_prbc = 0,
                    .re_mask = 0x0FFE,
                    .num_symbol = 1,
                    .ef = 1,
                    .ext5 = {{.s1_re_mask = 0x0FFE, .s1_scale_offset = *pdsch_wire, .s1_csf = 1}},
                    .scaling =
                            {{.scaling_value_0 = pdsch_sv,
                              .scaling_value_1 = csirs_sv,
                              .csf_1 = 0,
                              .re_mask_1 = 0x0001,
                              .iq_width = 3,
                              .num_sections = 2,
                              .qam_order = QamOrder::Qam64}},
            }
                    .build();
    expect_section_eq(*pdsch_section, expected_pdsch, 0);

    const auto [ext5_0, ext5_1] = pdsch_section->ext5_wire.extract();
    EXPECT_EQ(ext5_0.re_mask, pdsch_section->sect_1.reMask.get())
            << "PDSCH Ext5 primary mask must match section header";
    EXPECT_EQ(ext5_1.re_mask, 0U)
            << "PDSCH Ext5 must stay single-group: no out-of-mask CSI-RS group";

    // Verify message-level ext5 mask and section-level modcomp propagation
    ASSERT_GE(slot_data.msg_infos.size(), 1U);
    EXPECT_TRUE(has_ext(slot_data.msg_infos[0].section_ext_mask, SectionExtMask::Ext5));

    ASSERT_TRUE(csirs_section->modcomp_scaling.has_value())
            << "Muxed CSI-RS must carry section-local scaling for RU validation";
    const auto csirs_scaling =
            csirs_section->modcomp_scaling.value_or(OranCPlaneSectionInfo::ModCompScalingInfo{});
    EXPECT_EQ(csirs_scaling.qam_order, QamOrder::Qpsk);
    EXPECT_EQ(csirs_scaling.num_sections, 1U);
    EXPECT_EQ(csirs_scaling.iq_width, 1U);
    EXPECT_EQ(csirs_scaling.scaling_value_0, csirs_sv);
    EXPECT_FALSE(csirs_scaling.scaling_value_1.has_value());
    EXPECT_TRUE(has_ext(csirs_section->ext_mask, SectionExtMask::Ext5));
    const auto [csirs_ext5_0, unused_csirs_ext5_1] = csirs_section->ext5_wire.extract();
    static_cast<void>(unused_csirs_ext5_1);
    EXPECT_EQ(csirs_ext5_0.csf, 0U) << "Muxed CSI-RS carries relative csf against paired PDSCH QAM";
    EXPECT_EQ(csirs_ext5_0.re_mask, csirs_section->sect_1.reMask.get());
    ASSERT_TRUE(pdsch_section->modcomp_scaling.has_value())
            << "PDSCH section missing modcomp_scaling";
    const auto pdsch_scaling =
            pdsch_section->modcomp_scaling.value_or(OranCPlaneSectionInfo::ModCompScalingInfo{});
    EXPECT_EQ(pdsch_scaling.num_sections, 2U);
    ASSERT_TRUE(pdsch_scaling.scaling_value_1.has_value())
            << "PDSCH GPU-side metadata must carry the paired CSI-RS scaling group";
    EXPECT_EQ(pdsch_scaling.scaling_value_1, std::optional<float>{csirs_sv});
    EXPECT_EQ(pdsch_scaling.csf_1, std::optional<std::uint8_t>{0});
    EXPECT_EQ(pdsch_scaling.re_mask_1, std::optional<std::uint16_t>{0x0001});
}

TEST(ProcessChunksIntoSections, NonMuxedCsiRsUsesDefaultCsf) {
    const std::vector<PrbChunk> chunks{
            PrbChunk{
                    .port_mask = 0x1,
                    .rb_start = 0,
                    .rb_size = 52,
                    .re_mask = 0x0222,
                    .pdsch_csi_mux_id = 0,
                    .start_symbol_index = 5,
                    .num_of_symbols = 1,
                    .channel_type = ChannelType::CsiRs,
                    .qam_order = QamOrder::Qpsk,
                    .beta = 1.0F,
                    .dmrs_config = DmrsModcompConfig::None,
            },
    };

    OranCPlaneConfig config{};
    config.ru_config.dl_compression_method = CompressionMethod::ModulationCompression;
    config.bandwidth_prbs = 52;
    config.port_mask_config = aerial::oran::make_uniform_port_mask_config(1);
    config.direction = DIRECTION_DOWNLINK;
    config.numerology = create_30khz_numerology();

    const OranSlotTiming timing{};
    SectionIdState section_ids{};
    CPlaneSlotData slot_data{};
    reserve_test_slot_data(slot_data);

    const std::error_code ec = convert_prb_chunks_to_cplane(
            chunks, timing, config, PrachConfig{}, section_ids, slot_data);
    ASSERT_FALSE(ec) << ec.message();
    ASSERT_EQ(slot_data.sections.size(), 1U);

    const auto &section = slot_data.sections.front();
    EXPECT_FALSE(section.csirs_of_multiplex_pdsch_csirs);
    ASSERT_TRUE(has_ext(section.ext_mask, SectionExtMask::Ext5));

    const auto [ext5_0, ext5_1] = section.ext5_wire.extract();
    EXPECT_EQ(ext5_0.re_mask, section.sect_1.reMask.get());
    EXPECT_EQ(ext5_0.csf, DEFAULT_CSF)
            << "Standalone CSI-RS must use DEFAULT_CSF, not mux-relative csf";
    EXPECT_EQ(ext5_1.re_mask, 0U);
    ASSERT_TRUE(section.modcomp_scaling.has_value());
    const auto scaling =
            section.modcomp_scaling.value_or(OranCPlaneSectionInfo::ModCompScalingInfo{});
    EXPECT_EQ(scaling.num_sections, 1U);
}

TEST(ProcessChunksIntoSections, PerPortDynamicSourceModePropagatesToSection) {
    PrbChunk chunk{};
    chunk.port_mask = 0x3;
    chunk.rb_start = 12;
    chunk.rb_size = 24;
    chunk.re_mask = aerial::oran::RE_MASK_ALL_RES;
    chunk.start_symbol_index = 3;
    chunk.num_of_symbols = 2;
    chunk.channel_type = ChannelType::Pdsch;
    chunk.qam_order = QamOrder::Qam64;
    chunk.beta = 1.0F;
    chunk.bfw.dynamic_source_mode = DynamicBfwSourceMode::PerPort;
    chunk.bfw.dynamic_source_index = 0;
    chunk.beam_mapping.at(0) = 7;
    chunk.beam_mapping.at(1) = 9;

    const std::vector<PrbChunk> chunks{chunk};

    OranCPlaneConfig config{};
    config.ru_config.dl_compression_method = CompressionMethod::None;
    config.bandwidth_prbs = 100;
    config.port_mask_config = aerial::oran::make_uniform_port_mask_config(2);
    config.direction = DIRECTION_DOWNLINK;
    config.numerology = create_30khz_numerology();

    const OranSlotTiming timing{};
    SectionIdState section_ids{};
    CPlaneSlotData slot_data{};
    reserve_test_slot_data(slot_data);

    const std::error_code ec = convert_prb_chunks_to_cplane(
            chunks, timing, config, PrachConfig{}, section_ids, slot_data);
    ASSERT_FALSE(ec) << ec.message();
    ASSERT_EQ(slot_data.msg_infos.size(), 1U);
    ASSERT_EQ(slot_data.sections.size(), 1U);

    const auto &msg_info = slot_data.msg_infos.front();
    const auto &section = slot_data.sections.front();

    EXPECT_EQ(msg_info.port_mask, 0x3U);
    EXPECT_EQ(section.dynamic_bfw_source_mode, DynamicBfwSourceMode::PerPort);
    ASSERT_TRUE(section.ext11_wire.bfw_source_index.has_value());
    EXPECT_EQ(section.ext11_wire.bfw_source_index.value_or(0xFFFF), 7U);
    EXPECT_EQ(section.beam_mapping.at(0), 7U);
    EXPECT_EQ(section.beam_mapping.at(1), 9U);
    EXPECT_EQ(section.sect_1.startPrbc.get(), 12U);
    EXPECT_EQ(section.sect_1.numPrbc.get(), 24U);
    EXPECT_EQ(msg_info.section_common_hdr.sect_1_common_hdr.radioAppHdr.startSymbolId.get(), 3U);
    EXPECT_EQ(section.sect_1.numSymbol.get(), 2U);
}

TEST(ProcessChunksIntoSections, PrgAlignedSectionSplit) {
    struct Case {
        std::string_view description;
        std::uint16_t rb_size{};
        std::uint16_t prg_size{};
        bool with_dynamic_source{};
        std::uint16_t expected_first_num_prbc{};
        std::uint16_t expected_second_start_prbc{};
    };

    // rb_size > 255 and < bandwidth (273) triggers the split path.
    // Dynamic-BFW chunks split on PRG boundaries (ext11 bundles are PRG-
    // indexed). Static-BFW chunks split at MAX_PRBS_PER_SECTION; beam IDs
    // are emitted per bundle with no PRG-relative offset on the wire.
    static constexpr std::array CASES = {
            Case{"Dynamic_PrgSize16_264prbs", 264, 16, true, 240, 240},
            Case{"Dynamic_PrgSize4_264prbs", 264, 4, true, 252, 252},
            Case{"Dynamic_PrgSize12_264prbs", 264, 12, true, 252, 252},
            Case{"Dynamic_PrgSize1_NoChange", 264, 1, true, 255, 255},
            Case{"Static_PrgSize16_FlatSplit", 264, 16, false, 255, 255},
            Case{"Static_PrgSize4_FlatSplit", 264, 4, false, 255, 255},
            Case{"NoPrgSize_FlatSplit", 264, 0, false, 255, 255},
            Case{"FitsInOne_NoSplit", 200, 16, false, 200, 0},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);

        std::vector<DynamicBfwSource> dynamic_sources;
        bool has_dynamic_source = false;
        if (tc.with_dynamic_source) {
            DynamicBfwSource source{};
            source.start_prb = 0;
            source.prg_size = tc.prg_size;
            source.num_prgs = static_cast<std::uint16_t>(
                    tc.prg_size == 0 ? 0 : (tc.rb_size + tc.prg_size - 1) / tc.prg_size);
            dynamic_sources.push_back(source);
            has_dynamic_source = true;
        }

        PrbChunk chunk{
                .rb_start = 0,
                .rb_size = tc.rb_size,
                .bfw = {.static_prg_size = tc.prg_size, .static_num_prgs = 1},
                .start_symbol_index = 0,
                .num_of_symbols = 14,
                .channel_type = ChannelType::Pdsch,
        };
        if (has_dynamic_source) {
            chunk.bfw.dynamic_source_mode = DynamicBfwSourceMode::Scalar;
            chunk.bfw.dynamic_source_index = 0;
        }
        const std::vector<PrbChunk> chunks{chunk};

        OranCPlaneConfig config{};
        config.bandwidth_prbs = 273;
        config.port_mask_config = aerial::oran::make_uniform_port_mask_config(1);
        config.direction = DIRECTION_DOWNLINK;
        config.numerology = create_30khz_numerology();

        const OranSlotTiming timing{};
        SectionIdState section_ids{};
        CPlaneSlotData slot_data{};
        reserve_test_slot_data(slot_data);
        slot_data.bfw.dynamic_source_descriptors.clear();
        for (const auto &s : dynamic_sources) {
            slot_data.bfw.dynamic_source_descriptors.push_back(s);
        }

        const auto ec = convert_prb_chunks_to_cplane(
                chunks, timing, config, PrachConfig{}, section_ids, slot_data);
        ASSERT_FALSE(ec) << ec.message();

        // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
        if (tc.expected_second_start_prbc == 0) {
            ASSERT_EQ(slot_data.sections.size(), 1U);
            EXPECT_EQ(slot_data.sections[0].sect_1.numPrbc.get(), tc.expected_first_num_prbc);
        } else {
            ASSERT_GE(slot_data.sections.size(), 2U);
            EXPECT_EQ(slot_data.sections[0].sect_1.numPrbc.get(), tc.expected_first_num_prbc);
            EXPECT_EQ(slot_data.sections[0].sect_1.startPrbc.get(), 0);
            EXPECT_EQ(slot_data.sections[1].sect_1.startPrbc.get(), tc.expected_second_start_prbc);
        }
        // NOLINTEND(cppcoreguidelines-pro-type-union-access)
    }
}

TEST(ProcessChunksIntoSections, Ext5Ext11Chaining) {
    static constexpr std::uint16_t BW = 50;
    const float bw_scaler = calculate_bandwidth_scaler(BW);
    const float qam64_sv = get_qam_constellation_scaler(QamOrder::Qam64);
    const auto qam64_wire = encode_modcomp_scaler(qam64_sv * bw_scaler);
    ASSERT_TRUE(qam64_wire.has_value());

    // ext5 only — ef should be 0
    {
        SCOPED_TRACE("ext5_only");
        auto section =
                ExpectedSectionBuilder{
                        .num_prbc = 0, // full BW → numPrbc=0
                        .ef = 1,
                        .ext5 =
                                {{.ext5_ef = 0,
                                  .s1_re_mask = RE_MASK_ALL_RES,
                                  .s1_scale_offset = *qam64_wire,
                                  .s1_csf = 1}},
                        .scaling =
                                {{.scaling_value_0 = qam64_sv,
                                  .scaling_value_1 = std::nullopt,
                                  .csf_1 = std::nullopt,
                                  .re_mask_1 = std::nullopt,
                                  .iq_width = 3,
                                  .num_sections = 1,
                                  .qam_order = QamOrder::Qam64}},
                }
                        .build();

        // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
        EXPECT_EQ(section.sect_1.ef.get(), 1U);
        // NOLINTEND(cppcoreguidelines-pro-type-union-access)
        EXPECT_EQ(section.ext5_hdr.ef.get(), 0U);
        EXPECT_FALSE(has_ext(section.ext_mask, SectionExtMask::Ext11));
    }

    // ext5 chained to ext11 — ext5 ef must become 1
    {
        SCOPED_TRACE("ext5_chained_to_ext11");
        auto section =
                ExpectedSectionBuilder{
                        .num_prbc = 0, // full BW → numPrbc=0
                        .ef = 1,
                        .ext5 =
                                {{.ext5_ef = 0,
                                  .s1_re_mask = RE_MASK_ALL_RES,
                                  .s1_scale_offset = *qam64_wire,
                                  .s1_csf = 1}},
                        .scaling =
                                {{.scaling_value_0 = qam64_sv,
                                  .scaling_value_1 = std::nullopt,
                                  .csf_1 = std::nullopt,
                                  .re_mask_1 = std::nullopt,
                                  .iq_width = 3,
                                  .num_sections = 1,
                                  .qam_order = QamOrder::Qam64}},
                }
                        .build();

        section.ext_mask |= SectionExtMask::Ext11;
        if (has_ext(section.ext_mask, SectionExtMask::Ext11)) {
            section.ext5_hdr.ef = 1;
        }

        // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access)
        EXPECT_EQ(section.sect_1.ef.get(), 1U);
        // NOLINTEND(cppcoreguidelines-pro-type-union-access)
        EXPECT_EQ(section.ext5_hdr.ef.get(), 1U);
        EXPECT_TRUE(has_ext(section.ext_mask, SectionExtMask::Ext11));
    }
}

TEST(BuildModcompExt5, BandwidthScalerEdgeCases) {
    struct TestCase final {
        std::string_view description;
        std::uint16_t bandwidth_prbs{};
        float beta{};
        QamOrder qam_order{};
    };

    static constexpr std::array CASES = {
            TestCase{"MaxBw_273prb_64Qam_1dB", 273, 1.0F, QamOrder::Qam64},
            TestCase{"MinBw_1prb_64Qam_1dB", 1, 1.0F, QamOrder::Qam64},
            TestCase{"MaxBw_273prb_64Qam_6dB", 273, 1.9953F, QamOrder::Qam64},
            TestCase{"MaxBw_273prb_Qpsk_0dB", 273, 1.0F, QamOrder::Qpsk},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);

        const PrbChunk chunk{
                .rb_size = tc.bandwidth_prbs,
                .re_mask = RE_MASK_ALL_RES,
                .channel_type = ChannelType::Pdsch,
                .qam_order = tc.qam_order,
                .beta = tc.beta,
                .dmrs_config = DmrsModcompConfig::None,
        };

        const float bw_scaler = calculate_bandwidth_scaler(tc.bandwidth_prbs);
        const auto result = build_modcomp_ext5(chunk, bw_scaler);
        ASSERT_TRUE(result.has_value()) << result.error().message();

        const auto [s1, s2] = result->ext5_wire.extract();
        EXPECT_GT(s1.scale_offset, 0) << "Scaler should be encodable";
        EXPECT_GT(result->scaling.scaling_value_0, 0.0F);
        EXPECT_GT(result->scaling.iq_width, 0);
    }
}

TEST(ProcessChunksIntoSections, ModcompDisabledNoChanges) {
    const std::vector<PrbChunk> chunks{
            PrbChunk{
                    .port_mask = 0x1,
                    .rb_start = 0,
                    .rb_size = 50,
                    .re_mask = RE_MASK_ALL_RES,
                    .start_symbol_index = 0,
                    .num_of_symbols = 14,
                    .channel_type = ChannelType::Pdsch,
                    .qam_order = QamOrder::Qam64,
                    .beta = 1.0F},
    };

    OranCPlaneConfig config{};
    config.ru_config.dl_compression_method = CompressionMethod::None;
    config.bandwidth_prbs = 50;
    config.port_mask_config = aerial::oran::make_uniform_port_mask_config(1);
    config.direction = DIRECTION_DOWNLINK;
    config.numerology = create_30khz_numerology();

    const OranSlotTiming timing{};
    SectionIdState section_ids{};
    CPlaneSlotData slot_data{};
    reserve_test_slot_data(slot_data);

    const std::error_code ec = convert_prb_chunks_to_cplane(
            chunks, timing, config, PrachConfig{}, section_ids, slot_data);
    ASSERT_FALSE(ec) << ec.message();
    ASSERT_EQ(slot_data.sections.size(), 1U);

    const auto expected =
            ExpectedSectionBuilder{
                    .num_prbc = 0, // full BW → numPrbc=0
                    .re_mask = RE_MASK_ALL_RES,
                    .ext5 = std::nullopt,
                    .scaling = std::nullopt,
            }
                    .build();
    expect_section_eq(slot_data.sections[0], expected);

    for (const auto &msg : slot_data.msg_infos) {
        EXPECT_EQ(msg.section_ext_mask, SectionExtMask::None);
        EXPECT_EQ(msg.section_common_hdr.sect_1_common_hdr.udCompHdr, 0);
    }
}

} // namespace
// NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers,cppcoreguidelines-pro-type-union-access)

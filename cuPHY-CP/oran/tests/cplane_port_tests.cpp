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

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <system_error>
#include <vector>

#include <scf_5g_fapi.h>

#include <fmt/format.h>
#include <gtest/gtest.h>

#include "aerial/casts/casts.hpp"
#include "fapi_test_helpers.hpp"
#include "oran/cplane_types.hpp"
#include "oran/fapi_to_cplane.hpp"
#include "oran/numerology.hpp"
#include "oran/oran_errors.hpp"
#include "oran/pmi_beam_utils.hpp"
#include "oran/ssb_utils.hpp"

namespace {

// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

using aerial::oran::MimoMode;
using aerial::oran::test::create_dl_tti_request_multi_channel;
using aerial::oran::test::create_dl_tti_request_with_multiple_pdsch;
using aerial::oran::test::CsiRsPduParams;
using aerial::oran::test::EmptyUlDci;
using aerial::oran::test::make_dl_bf_config;
using aerial::oran::test::make_dl_precoding_config;
using aerial::oran::test::make_dl_test_config;
using aerial::oran::test::MultiChannelDlRequest;
using aerial::oran::test::PdcchPduParams;
using aerial::oran::test::PdschPduParams;
using aerial::oran::test::reserve_test_chunks;
using aerial::oran::test::SsbPduParams;

/// Default antenna port count used for port mask tests
constexpr std::uint16_t TEST_NUM_ANTENNA_PORTS = 4;

// ============================================================================
// Port Mask Integration Tests
// ============================================================================

TEST(DlPortMaskIntegration, PdschDmrsPortMask) {
    struct Case {
        std::string_view description;
        aerial::oran::OranCPlaneConfig config;
        PdschPduParams pdsch;
        std::uint64_t expected_mask{};
    };

    aerial::oran::PmiConfig pmi_4ports;
    pmi_4ports.add_entry(1, 4);
    aerial::oran::PmiConfig pmi_2ports;
    pmi_2ports.add_entry(1, 2);

    const auto test_cases = std::to_array<Case>({
            {"Default_SingleDmrs",
             make_dl_test_config(TEST_NUM_ANTENNA_PORTS),
             {.rb_start = 0, .rb_size = 50, .num_symbols = 14, .dmrs_ports = 0x0001},
             0x1},
            {"Default_TwoDmrs_scid1",
             make_dl_test_config(TEST_NUM_ANTENNA_PORTS),
             {.rb_start = 0, .rb_size = 50, .num_symbols = 14, .dmrs_ports = 0x0003, .scid = 1},
             0x300},
            {"BF_2streams",
             make_dl_bf_config(TEST_NUM_ANTENNA_PORTS),
             {.rb_start = 0,
              .rb_size = 50,
              .num_symbols = 14,
              .dmrs_ports = 0x0001,
              .dig_bf_interfaces = 2},
             0x1},
            {"BF_4streams",
             make_dl_bf_config(TEST_NUM_ANTENNA_PORTS),
             {.rb_start = 0,
              .rb_size = 50,
              .num_symbols = 14,
              .dmrs_ports = 0x000F,
              .dig_bf_interfaces = 4},
             0xF},
            {"Precoding_4ports",
             make_dl_precoding_config(TEST_NUM_ANTENNA_PORTS, &pmi_4ports),
             {.rb_start = 0,
              .rb_size = 50,
              .num_symbols = 14,
              .dmrs_ports = 0x0001,
              .dig_bf_interfaces = 4,
              .pmi_idx = 1},
             0xF},
            {"Precoding_2ports",
             make_dl_precoding_config(TEST_NUM_ANTENNA_PORTS, &pmi_2ports),
             {.rb_start = 0,
              .rb_size = 50,
              .num_symbols = 14,
              .dmrs_ports = 0x0003,
              .dig_bf_interfaces = 2,
              .pmi_idx = 1},
             0x3},
            {"SingleSection_AllPorts",
             [] {
                 auto c = make_dl_test_config(TEST_NUM_ANTENNA_PORTS);
                 c.ru_config.section_mode = aerial::oran::RuSectionMode::SingleSection;
                 return c;
             }(),
             {.rb_start = 0, .rb_size = 50, .num_symbols = 14, .dmrs_ports = 0x0001},
             0xF},
            {"SiRnti_2layers",
             make_dl_test_config(TEST_NUM_ANTENNA_PORTS),
             {.rb_start = 0,
              .rb_size = 50,
              .num_symbols = 14,
              .rnti = 0xFFFF,
              .dmrs_ports = 0x0003,
              .num_layers = 2},
             0x0F},
            // pmi_idx=0 is "no precoding" per SCF FAPI convention.
            // Even with precoding enabled in config, pmi_idx=0 should bypass PmiConfig
            // lookup and fall back to DMRS-based port mask.
            {"Precoding_PmiIdx0_NoPrecoding",
             make_dl_precoding_config(TEST_NUM_ANTENNA_PORTS, &pmi_4ports),
             {.rb_start = 0,
              .rb_size = 50,
              .num_symbols = 14,
              .dmrs_ports = 0x0001,
              .dig_bf_interfaces = 4,
              .pmi_idx = 0},
             0x1},
    });

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.description);

        const auto buffer = create_dl_tti_request_multi_channel(MultiChannelDlRequest{
                .pdsch = tc.pdsch,
                .pdcch = std::nullopt,
                .ssb = std::nullopt,
                .csirs = std::nullopt});
        const auto *request =
                aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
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
                tc.config,
                aerial::oran::SsbCase::CaseB,
                aerial::oran::SubcarrierSpacing::Scs30Khz,
                8,
                pdsch_chunks,
                chunks);

        ASSERT_FALSE(ec) << "Error: " << ec.message();
        ASSERT_GE(chunks.size(), 1U);
        EXPECT_EQ(chunks.at(0).port_mask, tc.expected_mask);
    }
}

TEST(DlPortMaskIntegration, PdschWithPtrs) {
    struct Case {
        std::string_view description;
        aerial::oran::OranCPlaneConfig config;
        PdschPduParams pdsch;
        std::uint64_t expected_mask{};
    };

    const auto test_cases = std::to_array<Case>({
            {"Pdsch_WithPtrs",
             make_dl_test_config(TEST_NUM_ANTENNA_PORTS),
             {.rb_start = 0,
              .rb_size = 50,
              .num_symbols = 14,
              .dmrs_ports = 0x0001,
              .pdu_bitmap = 1},
             0x1},
            {"Pdsch_Ptrs_WithBF",
             make_dl_bf_config(TEST_NUM_ANTENNA_PORTS),
             {.rb_start = 0,
              .rb_size = 50,
              .num_symbols = 14,
              .dmrs_ports = 0x0003,
              .pdu_bitmap = 1,
              .dig_bf_interfaces = 2},
             0x3},
    });

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.description);

        const auto buffer = create_dl_tti_request_multi_channel(MultiChannelDlRequest{
                .pdsch = tc.pdsch,
                .pdcch = std::nullopt,
                .ssb = std::nullopt,
                .csirs = std::nullopt});
        const auto *request =
                aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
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
                tc.config,
                aerial::oran::SsbCase::CaseB,
                aerial::oran::SubcarrierSpacing::Scs30Khz,
                8,
                pdsch_chunks,
                chunks);

        ASSERT_FALSE(ec) << "Error: " << ec.message();
        ASSERT_GE(chunks.size(), 1U);
        EXPECT_EQ(chunks.at(0).port_mask, tc.expected_mask);
    }
}

TEST(DlPortMaskIntegration, MultiChannel) {
    struct Case {
        std::string_view description;
        aerial::oran::OranCPlaneConfig config;
        MultiChannelDlRequest request;
        std::size_t min_chunks{};
    };

    aerial::oran::PmiConfig pmi_4ports;
    pmi_4ports.add_entry(1, 4);

    const PdcchPduParams default_pdcch{
            .freq_domain_resource = {0xFF, 0xFF, 0xFF, 0xFF, 0x0F, 0x00},
            .start_sym_index = 0,
            .duration_sym = 1};

    const auto test_cases = std::to_array<Case>({
            {"Default_PdschPdcchSsb",
             make_dl_test_config(TEST_NUM_ANTENNA_PORTS),
             {.pdsch =
                      PdschPduParams{
                              .rb_start = 0,
                              .rb_size = 50,
                              .num_symbols = 14,
                              .dmrs_ports = 0x0001},
              .pdcch = default_pdcch,
              .ssb = SsbPduParams{.ssb_block_index = 0, .ssb_offset_point_a = 0},
              .csirs = std::nullopt},
             3},
            {"BF_PdschPdcchSsb",
             make_dl_bf_config(TEST_NUM_ANTENNA_PORTS),
             {.pdsch =
                      PdschPduParams{
                              .rb_start = 0,
                              .rb_size = 50,
                              .num_symbols = 14,
                              .dmrs_ports = 0x0001,
                              .dig_bf_interfaces = 2},
              .pdcch =
                      PdcchPduParams{
                              .freq_domain_resource = {0xFF, 0xFF, 0xFF, 0xFF, 0x0F, 0x00},
                              .start_sym_index = 0,
                              .duration_sym = 1,
                              .dig_bf_interfaces = 2},
              .ssb =
                      SsbPduParams{
                              .ssb_block_index = 0,
                              .ssb_offset_point_a = 0,
                              .dig_bf_interfaces = 2},
              .csirs = std::nullopt},
             3},
            {"Ssb_Precoding",
             make_dl_precoding_config(TEST_NUM_ANTENNA_PORTS, &pmi_4ports),
             {.pdsch = std::nullopt,
              .pdcch = std::nullopt,
              .ssb =
                      SsbPduParams{
                              .ssb_block_index = 0,
                              .ssb_offset_point_a = 0,
                              .dig_bf_interfaces = 4,
                              .pmi_idx = 1},
              .csirs = std::nullopt},
             1},
    });

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.description);

        const auto buffer = create_dl_tti_request_multi_channel(tc.request);
        const auto *req = aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
        const EmptyUlDci empty_ul_dci{};

        std::vector<aerial::oran::PrbChunk> pdsch_chunks;
        reserve_test_chunks(pdsch_chunks);
        std::vector<aerial::oran::PrbChunk> chunks;
        reserve_test_chunks(chunks);
        const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
        const std::error_code ec = aerial::oran::find_contiguous_prb_chunks_dl(
                *req,
                body_len,
                *empty_ul_dci.request,
                empty_ul_dci.body_len,
                tc.config,
                aerial::oran::SsbCase::CaseB,
                aerial::oran::SubcarrierSpacing::Scs30Khz,
                8,
                pdsch_chunks,
                chunks);

        ASSERT_FALSE(ec) << "Error: " << ec.message();
        ASSERT_GE(chunks.size(), tc.min_chunks);
        for (const auto &chunk : chunks) {
            EXPECT_NE(chunk.port_mask, 0U) << "Zero port mask in chunk";
        }
    }
}

TEST(DlPortMaskIntegration, CsiRsRowToPortCount) {
    struct Case {
        std::string_view description;
        CsiRsPduParams csirs;
        MimoMode mimo_mode{MimoMode::Regular};
        std::uint16_t num_dl_ports{TEST_NUM_ANTENNA_PORTS};
        std::vector<std::uint64_t> expected_port_masks; //!< per-chunk, sorted ascending
    };

    const auto test_cases = std::to_array<Case>({
            // Standalone CSI-RS emits one section per occupied symbol carrying the union of
            // that symbol's CDM groups, so the mask is the channel's port mask (no BF here,
            // so csirs_num_ports) rather than a per-CDM-group subset.
            // Row 4: 4 ports on a single symbol → 1 chunk with mask 0xF
            {"CsiRs_Row4_4ports",
             {.row = 4, .freq_domain = 0x0001, .sym_l0 = 4, .start_rb = 0, .num_of_rbs = 52},
             MimoMode::Regular,
             TEST_NUM_ANTENNA_PORTS,
             {0xF}},
            // Row 3: 2 ports on a single symbol → 1 chunk with mask 0x3
            {"CsiRs_Row3_2ports",
             {.row = 3, .freq_domain = 0x0001, .sym_l0 = 4, .start_rb = 0, .num_of_rbs = 52},
             MimoMode::Regular,
             TEST_NUM_ANTENNA_PORTS,
             {0x3}},
            // Row 16: 32 ports over 4 symbols on 16 flows → 4 chunks, each clamped to 16 flows
            {"CsiRs_Row16_32ports_Mmimo_ClampedTo16Flows",
             {.row = 16,
              .freq_domain = 0x003F,
              .sym_l0 = 2,
              .sym_l1 = 4,
              .start_rb = 0,
              .num_of_rbs = 273},
             MimoMode::MassiveMimo,
             16,
             {0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF}},
    });

    for (const auto &tc : test_cases) {
        SCOPED_TRACE(tc.description);

        auto config = make_dl_test_config(TEST_NUM_ANTENNA_PORTS);
        config.port_mask_config.mimo_mode = tc.mimo_mode;
        config.port_mask_config.num_dl_ports = tc.num_dl_ports;
        const auto buffer = create_dl_tti_request_multi_channel(MultiChannelDlRequest{
                .pdsch = std::nullopt,
                .pdcch = std::nullopt,
                .ssb = std::nullopt,
                .csirs = tc.csirs});
        const auto *request =
                aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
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

        ASSERT_FALSE(ec) << "Error: " << ec.message();
        ASSERT_EQ(chunks.size(), tc.expected_port_masks.size()) << "Wrong number of chunks";

        // Sort actual chunk port_masks for stable comparison
        std::vector<std::uint64_t> actual_masks;
        actual_masks.reserve(chunks.size());
        for (const auto &chunk : chunks) {
            actual_masks.push_back(chunk.port_mask);
        }
        std::sort(actual_masks.begin(), actual_masks.end());

        auto expected = tc.expected_port_masks;
        std::sort(expected.begin(), expected.end());

        for (std::size_t i = 0; i < actual_masks.size(); ++i) {
            EXPECT_EQ(actual_masks[i], expected[i]) << "Chunk " << i << " port_mask mismatch";
        }
    }
}

TEST(DlPortMaskIntegration, ErrorPropagation) {
    struct Case final {
        std::string_view description;
        MimoMode mode{};
    };
    static constexpr std::array CASES = {
            Case{"pdcch_regular_zero_streams", MimoMode::Regular},
            Case{"pdcch_mmimo_zero_streams", MimoMode::MassiveMimo},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);

        auto config = make_dl_bf_config(TEST_NUM_ANTENNA_PORTS);
        config.port_mask_config.mimo_mode = tc.mode;
        const auto buffer = create_dl_tti_request_multi_channel(MultiChannelDlRequest{
                .pdsch = std::nullopt,
                .pdcch =
                        PdcchPduParams{
                                .freq_domain_resource = {0xFF, 0xFF, 0xFF, 0xFF, 0x0F, 0x00},
                                .start_sym_index = 0,
                                .duration_sym = 1,
                                .dig_bf_interfaces = 0},
                .ssb = std::nullopt,
                .csirs = std::nullopt,
        });
        const auto *request =
                aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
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

        EXPECT_TRUE(ec) << "Expected error but got success";
        EXPECT_EQ(ec, aerial::oran::OranErrc::PortMaskDigBfStreamsZero);
    }
}

/**
 * Run standalone CSI-RS conversion (no PDSCH) and return the conversion status.
 *
 * @param[in] config C-plane configuration.
 * @param[in] csirs CSI-RS PDU parameters.
 * @param[out] chunks Output chunk list.
 * @return Conversion status. The caller must check this value.
 */
[[nodiscard]] std::error_code run_standalone_csirs(
        const aerial::oran::OranCPlaneConfig &config,
        const CsiRsPduParams &csirs,
        std::vector<aerial::oran::PrbChunk> &chunks) {
    const auto buffer = create_dl_tti_request_multi_channel(MultiChannelDlRequest{
            .pdsch = std::nullopt, .pdcch = std::nullopt, .ssb = std::nullopt, .csirs = csirs});
    const auto *request = aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
    const EmptyUlDci empty_ul_dci{};
    std::vector<aerial::oran::PrbChunk> pdsch_chunks;
    reserve_test_chunks(pdsch_chunks);
    reserve_test_chunks(chunks);
    const std::size_t body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    return aerial::oran::find_contiguous_prb_chunks_dl(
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
}

TEST(DlPortMaskIntegration, CsiRsRegularBfZeroStreamsPropagatesError) {
    auto config = make_dl_bf_config(TEST_NUM_ANTENNA_PORTS);
    config.port_mask_config.mimo_mode = MimoMode::Regular;
    std::vector<aerial::oran::PrbChunk> chunks;
    const auto ec = run_standalone_csirs(
            config,
            CsiRsPduParams{
                    .row = 4,
                    .freq_domain = 0x0001,
                    .sym_l0 = 4,
                    .start_rb = 0,
                    .num_of_rbs = 52,
                    .dig_bf_interfaces = 0},
            chunks);
    EXPECT_TRUE(ec) << "Regular MIMO + bf_enabled + dig_bf_interfaces==0 must not fall back";
    EXPECT_EQ(ec, aerial::oran::OranErrc::PortMaskDigBfStreamsZero);
}

TEST(DlPortMaskIntegration, CsiRsMmimoZeroStreamsFallsBackToLogicalPorts) {
    auto config = make_dl_bf_config(TEST_NUM_ANTENNA_PORTS);
    config.port_mask_config.mimo_mode = MimoMode::MassiveMimo;
    std::vector<aerial::oran::PrbChunk> chunks;
    const auto ec = run_standalone_csirs(
            config,
            CsiRsPduParams{
                    .row = 4,
                    .freq_domain = 0x0001,
                    .sym_l0 = 4,
                    .start_rb = 0,
                    .num_of_rbs = 52,
                    .dig_bf_interfaces = 0},
            chunks);
    ASSERT_FALSE(ec) << ec.message();
    ASSERT_EQ(chunks.size(), 1U);
    EXPECT_EQ(chunks.at(0).port_mask, std::uint64_t{0xF})
            << "mMIMO dig_bf_interfaces==0 must use the Row 4 logical port count";
}

TEST(DlPortMaskIntegration, CsiRsPrecodingTakesPrecedenceOverBfStreams) {
    aerial::oran::PmiConfig pmi_2ports;
    pmi_2ports.add_entry(1, 2);
    auto config = make_dl_precoding_config(TEST_NUM_ANTENNA_PORTS, &pmi_2ports);
    config.port_mask_config.bf_enabled = true;
    std::vector<aerial::oran::PrbChunk> chunks;
    const auto ec = run_standalone_csirs(
            config,
            CsiRsPduParams{
                    .row = 4,
                    .freq_domain = 0x0001,
                    .sym_l0 = 4,
                    .start_rb = 0,
                    .num_of_rbs = 52,
                    .dig_bf_interfaces = 4,
                    .pmi_idx = 1},
            chunks);
    ASSERT_FALSE(ec) << ec.message();
    ASSERT_EQ(chunks.size(), 1U);
    EXPECT_EQ(chunks.at(0).port_mask, std::uint64_t{0x3})
            << "Precoding nPorts=2 must win over dig_bf_interfaces=4";
}

TEST(DlPortMaskIntegration, CsiRsZeroDlFlowsPropagatesInvalidNumAntennaPorts) {
    auto config = make_dl_bf_config(TEST_NUM_ANTENNA_PORTS);
    config.port_mask_config.mimo_mode = MimoMode::MassiveMimo;
    config.port_mask_config.num_dl_ports = 0;
    std::vector<aerial::oran::PrbChunk> chunks;
    const auto ec = run_standalone_csirs(
            config,
            CsiRsPduParams{
                    .row = 4,
                    .freq_domain = 0x0001,
                    .sym_l0 = 4,
                    .start_rb = 0,
                    .num_of_rbs = 52,
                    .dig_bf_interfaces = 4},
            chunks);
    EXPECT_TRUE(ec);
    EXPECT_EQ(ec, aerial::oran::OranErrc::InvalidNumAntennaPorts);
}

TEST(DlPortMaskIntegration, MuxOverlapPropagatesPortMask) {
    // PDSCH precoding: pmi_idx=1 -> 2 ports -> mask 0x3
    // CSI-RS: pmi_idx=0 -> no precoding, fallback to row 4 -> 4 ports -> mask 0xF
    // Row 4 has 2 CDM groups: CDM0 ports 0-1 (0x3), CDM1 ports 2-3 (0xC)
    // CDM0: pdsch(0x3) & csirs_cdm0(0x3) = 0x3 → mux pair
    // CDM1: pdsch(0x3) & csirs_cdm1(0xC) = 0x0 → skipped (no mux)
    // PDSCH-only: 0x3 & ~0xF = 0x0 → none
    // CSI-RS-only: 0xF & ~0x3 = 0xC → CDM1 standalone CSI-RS
    aerial::oran::PmiConfig pmi_2ports;
    pmi_2ports.add_entry(1, 2);

    const auto config = make_dl_precoding_config(TEST_NUM_ANTENNA_PORTS, &pmi_2ports);

    const auto buffer = create_dl_tti_request_multi_channel(MultiChannelDlRequest{
            .pdsch =
                    PdschPduParams{
                            .rb_start = 0,
                            .rb_size = 96,
                            .num_symbols = 14,
                            .dmrs_ports = 0x0003,
                            .dig_bf_interfaces = 2,
                            .pmi_idx = 1},
            .pdcch = std::nullopt,
            .ssb = std::nullopt,
            .csirs = CsiRsPduParams{
                    .row = 4,
                    .freq_domain = 0x0001,
                    .sym_l0 = 4,
                    .start_rb = 40,
                    .num_of_rbs = 20}});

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

    ASSERT_FALSE(ec) << "Error: " << ec.message();
    ASSERT_EQ(chunks.size(), 7U);

    // Capture dynamic values from mux chunks
    // Find the CDM0 mux pair (PDSCH mux chunk with port_mask 0x3 and mux_id != 0)
    std::uint16_t cdm0_mux_id = 0;
    std::uint16_t cdm0_csirs_re_mask = 0;
    std::uint16_t cdm1_csirs_re_mask = 0;
    for (const auto &chunk : chunks) {
        if (chunk.pdsch_csi_mux_id != 0 && chunk.channel_type == aerial::oran::ChannelType::CsiRs) {
            cdm0_mux_id = chunk.pdsch_csi_mux_id;
            cdm0_csirs_re_mask = chunk.re_mask;
            break;
        }
    }
    // CDM1 standalone CSI-RS: mux_id == 0, CsiRs, port_mask 0xC
    for (const auto &chunk : chunks) {
        if (chunk.pdsch_csi_mux_id == 0 && chunk.channel_type == aerial::oran::ChannelType::CsiRs) {
            cdm1_csirs_re_mask = chunk.re_mask;
            break;
        }
    }
    ASSERT_NE(cdm0_mux_id, 0U) << "Mux ID should be non-zero for CDM0 overlap chunks";
    const auto pdsch_mux_re_mask = static_cast<std::uint16_t>(
            (~static_cast<unsigned>(cdm0_csirs_re_mask | cdm1_csirs_re_mask)) &
            aerial::oran::RE_MASK_ALL_RES);

    using C = aerial::oran::ChannelType;
    // Sort order: symbol → mux_id → mux port_key → channel_type → … → port_mask → rb_start
    // PDSCH BF PDU: dig_bf_interfaces=2, prg_size=273, num_prgs=1
    using Bfw = aerial::oran::PrbChunk::BfwChunkState;
    const Bfw pdsch_bfw{.static_prg_size = aerial::oran::MAX_PRBS_FR1_100MHZ, .static_num_prgs = 1};

    const std::vector<aerial::oran::PrbChunk> expected = {
            // [0] Pure PDSCH: symbols 0-3, full BW (sym=0, mux=0, Pdsch)
            {.port_mask = 0x3,
             .rb_start = 0,
             .rb_size = 96,
             .bfw = pdsch_bfw,
             .start_symbol_index = 0,
             .num_of_symbols = 4,
             .channel_type = C::Pdsch},
            // [1] Pure PDSCH: symbol 4, before overlap (sym=4, mux=0, Pdsch)
            {.port_mask = 0x3,
             .rb_start = 0,
             .rb_size = 40,
             .bfw = pdsch_bfw,
             .start_symbol_index = 4,
             .num_of_symbols = 1,
             .channel_type = C::Pdsch},
            // [2] Pure PDSCH: symbol 4, after overlap (sym=4, mux=0, Pdsch)
            {.port_mask = 0x3,
             .rb_start = 60,
             .rb_size = 36,
             .bfw = pdsch_bfw,
             .start_symbol_index = 4,
             .num_of_symbols = 1,
             .channel_type = C::Pdsch},
            // [3] CSI-RS-only CDM1: overlap PRBs, CDM1 ports (sym=4, mux=0, CsiRs)
            {.port_mask = 0xC,
             .rb_start = 40,
             .rb_size = 20,
             .re_mask = cdm1_csirs_re_mask,
             .bfw = pdsch_bfw,
             .start_symbol_index = 4,
             .num_of_symbols = 1,
             .channel_type = C::CsiRs},
            // [4] PDSCH mux CDM0: overlap PRBs (sym=4, mux!=0, Pdsch)
            // Copied from PDSCH chunk, inherits bfw
            {.port_mask = 0x3,
             .rb_start = 40,
             .rb_size = 20,
             .re_mask = pdsch_mux_re_mask,
             .pdsch_csi_mux_id = cdm0_mux_id,
             .bfw = pdsch_bfw,
             .start_symbol_index = 4,
             .num_of_symbols = 1,
             .channel_type = C::Pdsch},
            // [5] CSI-RS mux CDM0: overlap PRBs (sym=4, mux!=0, CsiRs)
            {.port_mask = 0x3,
             .rb_start = 40,
             .rb_size = 20,
             .re_mask = cdm0_csirs_re_mask,
             .pdsch_csi_mux_id = cdm0_mux_id,
             .bfw = pdsch_bfw,
             .start_symbol_index = 4,
             .num_of_symbols = 1,
             .channel_type = C::CsiRs},
            // [6] Pure PDSCH: symbols 5-13, full BW (sym=5, mux=0)
            {.port_mask = 0x3,
             .rb_start = 0,
             .rb_size = 96,
             .bfw = pdsch_bfw,
             .start_symbol_index = 5,
             .num_of_symbols = 9,
             .channel_type = C::Pdsch},
    };

    ASSERT_EQ(chunks.size(), expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const auto &got = chunks.at(i);
        const auto &exp = expected.at(i);
        EXPECT_EQ(got, exp) << fmt::format(
                "Chunk {} mismatch:\n  got:      {}\n  expected: {}", i, got, exp);
    }

    // Verify PDSCH complement + all CSI-RS RE masks = all REs
    // chunks[4] is the mux PDSCH chunk (complement of combined CSI-RS mask)
    EXPECT_EQ(
            static_cast<std::uint16_t>(
                    static_cast<unsigned>(chunks.at(4).re_mask) |
                    static_cast<unsigned>(cdm0_csirs_re_mask) |
                    static_cast<unsigned>(cdm1_csirs_re_mask)),
            aerial::oran::RE_MASK_ALL_RES);
    // CDM0 and CDM1 RE masks should be distinct
    EXPECT_EQ(cdm0_csirs_re_mask & cdm1_csirs_re_mask, 0U);
}

TEST(DlPortMaskIntegration, MuxPortMaskLayout) {
    // PDSCH: 4 ports (mask 0xF via dmrs_ports=0x000F)
    // CSI-RS Row 4: 2 CDM groups, CDM0 ports 0-1 (0x3), CDM1 ports 2-3 (0xC)
    // Both CDM groups overlap PDSCH.
    // Layout: one PDSCH complement per symbol-local CDM group, paired by mux ID
    // with the matching CSI-RS section.
    const auto config = make_dl_test_config(TEST_NUM_ANTENNA_PORTS);

    const auto buffer = create_dl_tti_request_multi_channel(MultiChannelDlRequest{
            .pdsch =
                    PdschPduParams{
                            .rb_start = 0, .rb_size = 96, .num_symbols = 14, .dmrs_ports = 0x000F},
            .pdcch = std::nullopt,
            .ssb = std::nullopt,
            .csirs = CsiRsPduParams{
                    .row = 4,
                    .freq_domain = 0x0001,
                    .sym_l0 = 4,
                    .start_rb = 40,
                    .num_of_rbs = 20}});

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
            aerial::oran::SsbCase::CaseC,
            aerial::oran::SubcarrierSpacing::Scs30Khz,
            8,
            pdsch_chunks,
            chunks);

    ASSERT_FALSE(ec) << "Error: " << ec.message();

    std::size_t pdsch_mux_count = 0;
    std::size_t csirs_mux_count = 0;
    std::uint64_t pdsch_mux_pm_union = 0;
    std::uint64_t csirs_mux_pm_union = 0;
    std::vector<std::uint64_t> csirs_port_masks;
    std::array<std::uint16_t, 16> pdsch_mux_ids_by_mask{};
    for (const auto &chunk : chunks) {
        if (chunk.pdsch_csi_mux_id == 0) {
            continue;
        }
        if (chunk.channel_type == aerial::oran::ChannelType::CsiRs) {
            csirs_mux_pm_union |= chunk.port_mask;
            csirs_port_masks.push_back(chunk.port_mask);
            ASSERT_LT(chunk.port_mask, pdsch_mux_ids_by_mask.size());
            EXPECT_EQ(pdsch_mux_ids_by_mask.at(chunk.port_mask), chunk.pdsch_csi_mux_id)
                    << "CSI-RS mux_id should match the PDSCH section for the same port mask";
            ++csirs_mux_count;
        } else {
            pdsch_mux_pm_union |= chunk.port_mask;
            ASSERT_LT(chunk.port_mask, pdsch_mux_ids_by_mask.size());
            pdsch_mux_ids_by_mask.at(chunk.port_mask) = chunk.pdsch_csi_mux_id;
            ++pdsch_mux_count;
        }
    }
    std::sort(csirs_port_masks.begin(), csirs_port_masks.end());
    EXPECT_EQ(pdsch_mux_count, 2U) << "Expected one PDSCH mux complement per CDM group";
    EXPECT_EQ(csirs_mux_count, 2U) << "Expected two CSI-RS mux sections (one per CDM group)";
    EXPECT_EQ(pdsch_mux_pm_union, 0xFU) << "PDSCH mux port masks should cover all PDSCH ports";
    EXPECT_EQ(csirs_mux_pm_union, 0xFU) << "CSI-RS mux port masks should cover all CSI-RS ports";
    ASSERT_EQ(csirs_port_masks.size(), 2U);
    EXPECT_EQ(csirs_port_masks.at(0), 0x3U) << "CDM0 CSI-RS should go to ports 0-1";
    EXPECT_EQ(csirs_port_masks.at(1), 0xCU) << "CDM1 CSI-RS should go to ports 2-3";
    EXPECT_EQ(csirs_port_masks.at(0) & csirs_port_masks.at(1), 0U)
            << "CDM port masks should be disjoint";
    EXPECT_NE(pdsch_mux_ids_by_mask.at(0x3), 0U);
    EXPECT_NE(pdsch_mux_ids_by_mask.at(0xC), 0U);
}

TEST(DlPortMaskIntegration, PortMaskMergingMuMimo) {
    struct Case final {
        std::string_view description;
        std::vector<PdschPduParams> pdsch_pdus;
        std::uint64_t expected_merged_mask{};
        std::size_t expected_chunk_count{};
    };

    // Two PDSCH PDUs: same allocation, different DMRS ports → port masks should merge
    const auto cases = std::to_array<Case>({
            {"two_pdus_merge_ports01_ports23",
             {{.rb_start = 0, .rb_size = 50, .num_symbols = 14, .dmrs_ports = 0x0001},
              {.rb_start = 0, .rb_size = 50, .num_symbols = 14, .dmrs_ports = 0x0002}},
             0x0003,
             1},
            {"three_pdus_merge",
             {{.rb_start = 0, .rb_size = 50, .num_symbols = 14, .dmrs_ports = 0x0001},
              {.rb_start = 0, .rb_size = 50, .num_symbols = 14, .dmrs_ports = 0x0002},
              {.rb_start = 0, .rb_size = 50, .num_symbols = 14, .dmrs_ports = 0x0004}},
             0x0007,
             1},
            {"different_rb_no_merge",
             {{.rb_start = 0, .rb_size = 25, .num_symbols = 14, .dmrs_ports = 0x0001},
              {.rb_start = 25, .rb_size = 25, .num_symbols = 14, .dmrs_ports = 0x0002}},
             0x0001,
             2},
    });

    for (const auto &tc : cases) {
        SCOPED_TRACE(tc.description);

        const auto config = make_dl_test_config(TEST_NUM_ANTENNA_PORTS);
        const auto buffer = create_dl_tti_request_with_multiple_pdsch(tc.pdsch_pdus);
        const auto *request =
                aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(buffer.data());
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

        ASSERT_FALSE(ec) << "Error: " << ec.message();
        ASSERT_EQ(chunks.size(), tc.expected_chunk_count);
        EXPECT_EQ(chunks.at(0).port_mask, tc.expected_merged_mask);
    }
}

// NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

} // namespace

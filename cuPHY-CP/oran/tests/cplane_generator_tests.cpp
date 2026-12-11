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
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <vector>

#include <aerial-fh-driver/oran.hpp>
#include <aerial-fh-driver/partial_uplane_slot_info.hpp>
#include <scf_5g_fapi.h>

#include <fmt/format.h>
#include <gsl-lite/gsl-lite.hpp>
#include <gtest/gtest.h>
#include <tl/expected.hpp>

#include "aerial/casts/casts.hpp"
#include "fapi_test_helpers.hpp"
#include "oran/bfw_store.hpp"
#include "oran/bfw_utils.hpp"
#include "oran/cplane_generator.hpp"
#include "oran/cplane_message.hpp"
#include "oran/cplane_types.hpp"
#include "oran/cplane_utils.hpp"
#include "oran/fapi_to_cplane.hpp"
#include "oran/modcomp_utils.hpp"
#include "oran/oran_errors.hpp"
#include "oran/vec_buf.hpp"

namespace {

using aerial::oran::CPlaneGenerator;
using aerial::oran::CPlaneGeneratorConfig;
using aerial::oran::CPlanePacketCount;
using aerial::oran::CPlaneTransactionId;
using aerial::oran::make_error_code;
using aerial::oran::OranErrc;
using aerial::oran::OranTxWindows;
using aerial::oran::RuConfig;
using aerial::oran::VecBuf;
namespace test = aerial::oran::test;

constexpr std::uint16_t TEST_NUM_ANTENNA_PORTS = 4;

constexpr RuConfig DEFAULT_RU_CONFIG{
        .section_mode = aerial::oran::RuSectionMode::MultiSection,
        .dl_compression_method = aerial::oran::CompressionMethod::None};

// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

/// Build a properly serialized UL request buffer with 0 or 1 PUSCH PDU
[[nodiscard]] std::vector<std::uint8_t> make_ul_request_buffer(std::uint8_t num_pdus) {
    if (num_pdus == 0) {
        return std::vector<std::uint8_t>(sizeof(scf_fapi_ul_tti_req_t), 0);
    }
    return test::create_ul_tti_request_with_pusch();
}

/// Build a properly serialized DL request buffer with 0 or 1 PDSCH PDU
[[nodiscard]] std::vector<std::uint8_t> make_dl_request_buffer(std::uint8_t num_pdus) {
    if (num_pdus == 0) {
        return std::vector<std::uint8_t>(sizeof(scf_fapi_dl_tti_req_t), 0);
    }
    return test::create_dl_tti_request_with_pdsch(
            test::PdschPduParams{.rb_start = 0, .rb_size = 50, .num_symbols = 12});
}

/// Build a CPlaneGeneratorConfig with `num_cells` cells using test defaults
[[nodiscard]] CPlaneGeneratorConfig make_test_config(const std::size_t num_cells) {
    return test::make_test_generator_config(
            num_cells, {.num_antenna_ports = TEST_NUM_ANTENNA_PORTS});
}

constexpr OranTxWindows DEFAULT_TX_WINDOWS{.tx_window_start = 1000, .tx_window_end = 2000};

[[nodiscard]] aerial::oran::DynamicBfwCompletionRecord make_generator_completion_record(
        const std::uint8_t *bfw_storage,
        const std::uint16_t target_pdu_index,
        const std::uint16_t rnti,
        const std::uint16_t rb_start,
        const std::uint16_t rb_size,
        const std::uint8_t num_layers) {
    aerial::oran::DynamicBfwCompletionRecord record{
            .target_pdu_index = target_pdu_index,
            .rnti = rnti,
            .rb_start = rb_start,
            .rb_size = rb_size,
            .num_prgs = 1,
            .prg_size = rb_size,
            .ue_layer_indices = {},
            .layer_base = 0,
            .num_layers = num_layers,
            .group_num_layers = num_layers,
            .host_bfws = bfw_storage,
            .num_antenna_ports = TEST_NUM_ANTENNA_PORTS,
            .bfw_iq_bitwidth = 9,
    };
    std::iota(record.ue_layer_indices.begin(), record.ue_layer_indices.end(), std::uint8_t{0});
    return record;
}

/// Try preparing UL without asserting. Used where a failure is expected.
[[nodiscard]] tl::expected<CPlanePacketCount, std::error_code> try_prepare_ul(
        CPlaneGenerator &gen,
        CPlaneTransactionId tx_id,
        std::uint8_t num_pdus,
        std::size_t cell_index = 0) {
    const auto buffer = make_ul_request_buffer(num_pdus);
    const auto &request = *aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data());
    const auto body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    return gen.prepare_ul(
            tx_id, {request, body_len, {}}, cell_index, DEFAULT_TX_WINDOWS, DEFAULT_RU_CONFIG);
}

/// Prepare UL and return expected packet count (asserts success).
[[nodiscard]] std::size_t do_prepare_ul(
        CPlaneGenerator &gen,
        CPlaneTransactionId tx_id,
        std::uint8_t num_pdus,
        std::size_t cell_index = 0) {
    auto result = try_prepare_ul(gen, tx_id, num_pdus, cell_index);
    EXPECT_TRUE(result.has_value()) << (result ? "" : result.error().message());
    return result ? result->num_packets : 0;
}

/// Try preparing DL without asserting. Used where a failure is expected.
[[nodiscard]] tl::expected<CPlanePacketCount, std::error_code> try_prepare_dl(
        CPlaneGenerator &gen,
        CPlaneTransactionId tx_id,
        std::uint8_t num_pdus,
        std::size_t cell_index = 0) {
    const auto dl_buffer = make_dl_request_buffer(num_pdus);
    const auto &dl_req = *aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(dl_buffer.data());
    const auto dl_body_len = dl_buffer.size() - sizeof(scf_fapi_body_header_t);
    const test::EmptyUlDci empty_ul_dci;
    return gen.prepare_dl(
            tx_id,
            {dl_req, dl_body_len, *empty_ul_dci.request, empty_ul_dci.body_len},
            cell_index,
            DEFAULT_TX_WINDOWS,
            DEFAULT_RU_CONFIG);
}

/// Prepare DL and return expected packet count (asserts success).
[[nodiscard]] std::size_t do_prepare_dl(
        CPlaneGenerator &gen,
        CPlaneTransactionId tx_id,
        std::uint8_t num_pdus,
        std::size_t cell_index = 0) {
    auto result = try_prepare_dl(gen, tx_id, num_pdus, cell_index);
    EXPECT_TRUE(result.has_value()) << (result ? "" : result.error().message());
    return result ? result->num_packets : 0;
}

TEST(CPlaneGenerator, ConstructorValidation) {
    struct TestCase final {
        std::string_view description;
        std::function<CPlaneGeneratorConfig()> make_config;
        bool expect_throw{};
    };

    constexpr std::uint16_t MIN_UPLANE_PRB_BYTES = 12U * 2U * 2U;
    constexpr auto MIN_UPLANE_MTU_BYTES =
            static_cast<std::uint16_t>(ORAN_IQ_HDR_SZ + MIN_UPLANE_PRB_BYTES);

    const std::array cases = {
            TestCase{"ValidSingleCell", [] { return make_test_config(1); }},
            TestCase{"ValidTwoCells", [] { return make_test_config(2); }},
            TestCase{
                    "TwoTransactionsTwoCells",
                    [] {
                        auto c = make_test_config(2);
                        c.max_concurrent_transactions = 2;
                        return c;
                    }},
            TestCase{
                    "ZeroTransactions",
                    [] {
                        auto c = make_test_config(1);
                        c.max_concurrent_transactions = 0;
                        return c;
                    },
                    true},
            TestCase{
                    "EmptyCells",
                    [] {
                        auto c = make_test_config(1);
                        c.cells.clear();
                        return c;
                    },
                    true},
            TestCase{
                    "InvalidDstMac",
                    [] {
                        auto c = make_test_config(1);
                        c.cells.at(0).dst_mac = "not_a_mac";
                        return c;
                    },
                    true},
            TestCase{
                    "EmptyEaxcUl",
                    [] {
                        auto c = make_test_config(1);
                        c.cells.at(0).eaxc.ul.clear();
                        return c;
                    },
                    true},
            TestCase{
                    "EmptyEaxcUlpiUnused",
                    [] {
                        auto c = make_test_config(1);
                        c.cells.at(0).eaxc.ulpi.clear();
                        c.cells.at(0).port_mask_config.num_ulpi_ports = 0;
                        return c;
                    }},
            TestCase{
                    "UlpiPortsWithoutEaxc",
                    [] {
                        auto c = make_test_config(1);
                        c.cells.at(0).eaxc.ulpi.clear();
                        c.cells.at(0).port_mask_config.num_ulpi_ports = 1;
                        return c;
                    },
                    true},
            TestCase{
                    "UlpiOnWithRepresentativeEaxc",
                    [] {
                        auto c = make_test_config(1);
                        c.cells.at(0).ulpi.flags = aerial::oran::ULPI_CPLANE_FLAGS_ENABLED;
                        c.cells.at(0).eaxc.ulpi.emplace_back(std::uint16_t{96});
                        c.cells.at(0).port_mask_config.num_ulpi_ports = 1;
                        return c;
                    }},
            TestCase{
                    "EmptyEaxcDl",
                    [] {
                        auto c = make_test_config(1);
                        c.cells.at(0).eaxc.dl.clear();
                        return c;
                    },
                    true},
            TestCase{
                    "ZeroMtu",
                    [] {
                        auto c = make_test_config(1);
                        c.cells.at(0).mtu = 0;
                        return c;
                    },
                    true},
            TestCase{
                    "MtuEqualUplaneIqHeader",
                    [] {
                        auto c = make_test_config(1);
                        c.cells.at(0).mtu = static_cast<std::uint16_t>(ORAN_IQ_HDR_SZ);
                        return c;
                    },
                    true},
            TestCase{
                    "MtuTooSmallForOneUncompressedPrb",
                    [=] {
                        auto c = make_test_config(1);
                        c.cells.at(0).mtu = static_cast<std::uint16_t>(MIN_UPLANE_MTU_BYTES - 1U);
                        return c;
                    },
                    true},
            TestCase{
                    "MtuFitsOneUncompressedPrb",
                    [=] {
                        auto c = make_test_config(1);
                        c.cells.at(0).mtu = MIN_UPLANE_MTU_BYTES;
                        return c;
                    }},
            TestCase{
                    "EaxcExceedsSrsPortsOk",
                    [] {
                        auto c = make_test_config(1);
                        for (std::uint16_t p = 4; p < 8; ++p) {
                            c.cells[0].eaxc.srs.emplace_back(p);
                        }
                        c.cells[0].port_mask_config.num_srs_ports = 4;
                        return c;
                    }},
            TestCase{
                    "PortsExceedEaxcSrs",
                    [] {
                        auto c = make_test_config(1);
                        c.cells[0].port_mask_config.num_srs_ports = 8;
                        return c;
                    },
                    true},
            TestCase{
                    "PortsExceedEaxcUl",
                    [] {
                        auto c = make_test_config(1);
                        c.cells[0].port_mask_config.num_ul_ports = 8;
                        return c;
                    },
                    true},
            TestCase{
                    "PortsExceedEaxcDl",
                    [] {
                        auto c = make_test_config(1);
                        c.cells[0].port_mask_config.num_dl_ports = 8;
                        return c;
                    },
                    true},
            TestCase{
                    "AsymmetricPortCountsValid",
                    [] {
                        auto c = make_test_config(1);
                        for (std::uint16_t p = 4; p < 8; ++p) {
                            c.cells[0].eaxc.srs.emplace_back(static_cast<std::uint16_t>(40 + p));
                        }
                        c.cells[0].port_mask_config.num_srs_ports = 8;
                        return c;
                    }},
    };

    for (const auto &tc : cases) {
        SCOPED_TRACE(tc.description);
        if (tc.expect_throw) {
            EXPECT_THROW(CPlaneGenerator(tc.make_config()), std::invalid_argument);
        } else {
            EXPECT_NO_THROW(CPlaneGenerator(tc.make_config()));
        }
    }
}

TEST(CPlaneGenerator, PrepareUlTransactions) {
    struct TestCase final {
        std::string_view description;
        CPlaneTransactionId tx_id;
        std::uint8_t num_pdus{};
        std::size_t cell_index{};
        bool expect_success{};
        bool expect_nonzero_count{};
    };

    static constexpr std::array CASES = {
            TestCase{
                    "Tx0_ZeroPdus_ClearsSlot_ReturnsZero",
                    CPlaneTransactionId{0},
                    0,
                    0,
                    true,
                    false},
            TestCase{"Tx0_OnePuschPdu_ReturnsPackets", CPlaneTransactionId{0}, 1, 0, true, true},
            TestCase{
                    "Tx1_OnePuschPdu_Cell1_ReturnsPackets",
                    CPlaneTransactionId{1},
                    1,
                    1,
                    true,
                    true},
            TestCase{"InvalidCellIndex_ReturnsError", CPlaneTransactionId{0}, 1, 99, false, false},
            TestCase{
                    "InvalidTransactionId_ReturnsError",
                    CPlaneTransactionId{2},
                    1,
                    0,
                    false,
                    false},
    };

    auto config = make_test_config(2);
    config.max_concurrent_transactions = 2;
    auto gen = CPlaneGenerator(config);

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);
        const auto buffer = make_ul_request_buffer(tc.num_pdus);
        const auto &request =
                *aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data());
        const auto body_len = buffer.size() - sizeof(scf_fapi_body_header_t);

        const auto result = gen.prepare_ul(
                tc.tx_id,
                {request, body_len, {}},
                tc.cell_index,
                DEFAULT_TX_WINDOWS,
                DEFAULT_RU_CONFIG);

        if (tc.expect_success) {
            EXPECT_TRUE(result.has_value()) << (result ? std::string{} : result.error().message());
            if (result.has_value()) {
                EXPECT_EQ(result->num_packets > 0, tc.expect_nonzero_count);
                EXPECT_EQ(result->num_chain_mbufs, 0U);
            }
        } else {
            EXPECT_FALSE(result.has_value());
        }
    }
}

TEST(CPlaneGenerator, PrepareUlPropagatesDisabledSrs) {
    auto config = make_test_config(1);
    config.cells.at(0).enable_srs = false;
    auto gen = CPlaneGenerator(config);

    test::MixedPduRequestConfig request_config{};
    request_config.srs_pdus.push_back(test::create_srs_pdu(test::SrsPduConfig{
            .config_index = 0,
            .bandwidth_index = 0,
            .time_start_position = 13,
    }));
    const auto buffer = test::create_ul_tti_request_mixed(request_config);
    const auto &request = *aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data());
    const auto body_len = buffer.size() - sizeof(scf_fapi_body_header_t);

    const auto result = gen.prepare_ul(
            CPlaneTransactionId{0},
            {request, body_len, std::nullopt},
            0,
            DEFAULT_TX_WINDOWS,
            DEFAULT_RU_CONFIG);

    ASSERT_TRUE(result.has_value()) << (result ? std::string{} : result.error().message());
    EXPECT_EQ(result->num_packets, 0U);
    EXPECT_EQ(result->num_chain_mbufs, 0U);
}

TEST(CPlaneGenerator, PrepareDlTransactions) {
    // UL_DCI payload shape. PDSCH-bearing DL_TTI is hard-coded to sfn=100,
    // slot=5 by create_dl_tti_request_with_pdsch; MatchingPdcch uses the same
    // timing, MismatchedPdcch offsets the slot to trigger the DL/UL_DCI timing
    // validator in convert_dl_tti_request_to_cplane.
    enum class UlDciMode : std::uint8_t { Empty, MatchingPdcch, MismatchedPdcch };

    struct TestCase final {
        std::string_view description;
        CPlaneTransactionId tx_id;
        std::uint8_t dl_num_pdus{};
        UlDciMode ul_dci_mode{UlDciMode::Empty};
        std::size_t cell_index{};
        bool expect_success{};
        bool expect_nonzero_count{};
    };

    static constexpr std::array CASES = {
            TestCase{
                    "Tx0_BothEmpty_ClearsSlot_ReturnsZero",
                    CPlaneTransactionId{0},
                    0,
                    UlDciMode::Empty,
                    0,
                    true,
                    false},
            TestCase{
                    "Tx0_OnePdschPdu_ReturnsPackets",
                    CPlaneTransactionId{0},
                    1,
                    UlDciMode::Empty,
                    0,
                    true,
                    true},
            TestCase{
                    "Tx1_OnePdschPdu_Cell1_ReturnsPackets",
                    CPlaneTransactionId{1},
                    1,
                    UlDciMode::Empty,
                    1,
                    true,
                    true},
            TestCase{
                    "InvalidCellIndex_ReturnsError",
                    CPlaneTransactionId{0},
                    1,
                    UlDciMode::Empty,
                    99,
                    false,
                    false},
            TestCase{
                    "InvalidTransactionId_ReturnsError",
                    CPlaneTransactionId{2},
                    1,
                    UlDciMode::Empty,
                    0,
                    false,
                    false},
            // Exercises the branch where only UL_DCI carries PDUs
            // (cplane_generator.cpp prepare_dl no-early-return path +
            // fapi_to_cplane_dl.cpp extract_pdcch_chunks_from_ul_dci).
            TestCase{
                    "Tx0_UlDciOnly_ReturnsPackets",
                    CPlaneTransactionId{0},
                    0,
                    UlDciMode::MatchingPdcch,
                    0,
                    true,
                    true},
            // Exercises the DL+UL_DCI merge path with happy-path timing
            // validation (validate_dl_ul_dci_timing in fapi_to_cplane_dl.cpp).
            TestCase{
                    "Tx0_DlAndUlDci_MatchingTiming_ReturnsPackets",
                    CPlaneTransactionId{0},
                    1,
                    UlDciMode::MatchingPdcch,
                    0,
                    true,
                    true},
            // Exercises the rejection path of validate_dl_ul_dci_timing when
            // DL_TTI and UL_DCI disagree on SFN/slot.
            TestCase{
                    "Tx0_DlAndUlDci_MismatchedTiming_ReturnsError",
                    CPlaneTransactionId{0},
                    1,
                    UlDciMode::MismatchedPdcch,
                    0,
                    false,
                    false},
    };

    auto config = make_test_config(2);
    config.max_concurrent_transactions = 2;
    auto gen = CPlaneGenerator(config);

    // Timing that matches what create_dl_tti_request_with_pdsch hard-codes.
    constexpr std::uint16_t MATCHING_SFN = 100;
    constexpr std::uint16_t MATCHING_SLOT = 5;
    constexpr std::uint16_t MISMATCH_SLOT_OFFSET = 1;

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);
        const auto dl_buffer = make_dl_request_buffer(tc.dl_num_pdus);
        const auto &dl_req =
                *aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(dl_buffer.data());
        const auto dl_body_len = dl_buffer.size() - sizeof(scf_fapi_body_header_t);

        const test::EmptyUlDci empty_ul_dci;
        std::vector<std::uint8_t> ul_dci_buffer;
        const scf_fapi_ul_dci_t *ul_dci_req = empty_ul_dci.request;
        std::size_t ul_dci_body_len = empty_ul_dci.body_len;

        if (tc.ul_dci_mode != UlDciMode::Empty) {
            const auto slot = static_cast<std::uint16_t>(
                    MATCHING_SLOT +
                    (tc.ul_dci_mode == UlDciMode::MismatchedPdcch ? MISMATCH_SLOT_OFFSET : 0));
            ul_dci_buffer = test::create_ul_dci_request_with_pdcch(
                    test::PdcchPduParams{
                            .freq_domain_resource = {0x0F, 0, 0, 0, 0, 0},
                            .start_sym_index = 0,
                            .duration_sym = 2,
                            .bwp_start = 0},
                    MATCHING_SFN,
                    slot);
            ul_dci_req = aerial::casts::assume_cast<const scf_fapi_ul_dci_t>(ul_dci_buffer.data());
            ul_dci_body_len = ul_dci_buffer.size() - sizeof(scf_fapi_body_header_t);
        }

        const auto result = gen.prepare_dl(
                tc.tx_id,
                {dl_req, dl_body_len, *ul_dci_req, ul_dci_body_len},
                tc.cell_index,
                DEFAULT_TX_WINDOWS,
                DEFAULT_RU_CONFIG);

        if (tc.expect_success) {
            EXPECT_TRUE(result.has_value()) << (result ? std::string{} : result.error().message());
            if (result.has_value()) {
                EXPECT_EQ(result->num_packets > 0, tc.expect_nonzero_count);
                EXPECT_EQ(result->num_chain_mbufs, 0U);
            }
        } else {
            EXPECT_FALSE(result.has_value());
        }
    }
}

TEST(CPlaneGenerator, TransactionLifecycle) {
    enum class Step : std::uint8_t {
        None,
        PrepareUlNonEmpty,
        PrepareDlNonEmpty,
        PrepareUlEmpty,
        PrepareDlEmpty,
    };

    enum class Operation : std::uint8_t {
        GenerateUl,
        GenerateDl,
        ConvertDlToUplane,
    };

    struct TestCase final {
        std::string_view description;
        Step setup{};
        Operation operation{};
        bool expect_success{};
        bool expect_nonzero_packets{};
    };

    static constexpr std::array CASES = {
            TestCase{
                    "GenerateUlBeforePrepare_ReturnsError",
                    Step::None,
                    Operation::GenerateUl,
                    false},
            TestCase{
                    "GenerateDlBeforePrepare_ReturnsError",
                    Step::None,
                    Operation::GenerateDl,
                    false},
            TestCase{
                    "ConvertBeforePrepare_ReturnsError",
                    Step::None,
                    Operation::ConvertDlToUplane,
                    false},
            TestCase{
                    "UlPrepareThenGenerateUl_WritesPackets",
                    Step::PrepareUlNonEmpty,
                    Operation::GenerateUl,
                    true,
                    true},
            TestCase{
                    "UlPrepareThenGenerateDl_ReturnsError",
                    Step::PrepareUlNonEmpty,
                    Operation::GenerateDl,
                    false},
            TestCase{
                    "UlPrepareThenConvertDl_ReturnsError",
                    Step::PrepareUlNonEmpty,
                    Operation::ConvertDlToUplane,
                    false},
            TestCase{
                    "DlPrepareThenGenerateDl_WritesPackets",
                    Step::PrepareDlNonEmpty,
                    Operation::GenerateDl,
                    true,
                    true},
            TestCase{
                    "DlPrepareThenGenerateUl_ReturnsError",
                    Step::PrepareDlNonEmpty,
                    Operation::GenerateUl,
                    false},
            TestCase{
                    "DlPrepareThenConvertDl_Succeeds",
                    Step::PrepareDlNonEmpty,
                    Operation::ConvertDlToUplane,
                    true},
            TestCase{
                    "EmptyUlPrepareThenGenerateUl_ReturnsZero",
                    Step::PrepareUlEmpty,
                    Operation::GenerateUl,
                    true,
                    false},
            TestCase{
                    "EmptyDlPrepareThenGenerateDl_ReturnsZero",
                    Step::PrepareDlEmpty,
                    Operation::GenerateDl,
                    true,
                    false},
            TestCase{
                    "EmptyDlPrepareThenConvertDl_Succeeds",
                    Step::PrepareDlEmpty,
                    Operation::ConvertDlToUplane,
                    true,
                    false},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);
        auto gen = CPlaneGenerator(make_test_config(1));
        const CPlaneTransactionId tx{0};
        std::size_t packet_count = 0;

        switch (tc.setup) {
        case Step::None:
            break;
        case Step::PrepareUlNonEmpty:
            packet_count = do_prepare_ul(gen, tx, 1);
            break;
        case Step::PrepareDlNonEmpty:
            packet_count = do_prepare_dl(gen, tx, 1);
            break;
        case Step::PrepareUlEmpty:
            packet_count = do_prepare_ul(gen, tx, 0);
            break;
        case Step::PrepareDlEmpty:
            packet_count = do_prepare_dl(gen, tx, 0);
            break;
        }

        std::vector<VecBuf> bufs(std::max(packet_count, std::size_t{1}), VecBuf(2048));
        tl::expected<std::size_t, std::error_code> gen_result = std::size_t{0};
        std::error_code convert_ec{};

        switch (tc.operation) {
        case Operation::GenerateUl:
            gen_result = gen.generate_ul_packets(tx, std::span{bufs});
            break;
        case Operation::GenerateDl:
            gen_result = gen.generate_dl_packets(tx, std::span{bufs});
            break;
        case Operation::ConvertDlToUplane: {
            PartialUplaneSlotInfo out{};
            const auto params = gen.make_uplane_conversion_params(0);
            ASSERT_TRUE(params.has_value()) << params.error().message();
            auto result = gen.convert_dl_cplane_to_uplane(tx, *params, out);
            if (!result) {
                convert_ec = result.error();
            }
            break;
        }
        }

        if (tc.operation == Operation::ConvertDlToUplane) {
            EXPECT_EQ(!convert_ec, tc.expect_success) << convert_ec.message();
        } else if (tc.expect_success) {
            ASSERT_TRUE(gen_result.has_value()) << gen_result.error().message();
            EXPECT_EQ(*gen_result > 0, tc.expect_nonzero_packets);
        } else {
            EXPECT_FALSE(gen_result.has_value());
        }
    }
}

TEST(CPlaneGenerator, PrepareFailureInvalidatesTransaction) {
    enum class Direction : std::uint8_t { Ul, Dl };

    struct TestCase final {
        std::string_view description;
        Direction direction{};
        std::size_t invalid_cell_index{};
    };

    static constexpr std::array CASES = {
            TestCase{"UlInvalidCellAfterSuccessfulPrepare_InvalidatesTx", Direction::Ul, 99},
            TestCase{"DlInvalidCellAfterSuccessfulPrepare_InvalidatesTx", Direction::Dl, 99},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);
        auto config = make_test_config(1);
        config.max_concurrent_transactions = 1;
        auto gen = CPlaneGenerator(config);
        const CPlaneTransactionId tx{0};

        const auto initial_count = tc.direction == Direction::Ul ? do_prepare_ul(gen, tx, 1)
                                                                 : do_prepare_dl(gen, tx, 1);
        EXPECT_GT(initial_count, 0U);

        const auto failed_prepare = tc.direction == Direction::Ul
                                            ? try_prepare_ul(gen, tx, 1, tc.invalid_cell_index)
                                            : try_prepare_dl(gen, tx, 1, tc.invalid_cell_index);
        EXPECT_FALSE(failed_prepare.has_value());

        std::array<VecBuf, 1> bufs{VecBuf(2048)};
        const auto generated = tc.direction == Direction::Ul
                                       ? gen.generate_ul_packets(tx, std::span<VecBuf>{bufs})
                                       : gen.generate_dl_packets(tx, std::span<VecBuf>{bufs});
        EXPECT_FALSE(generated.has_value());
        if (!generated.has_value()) {
            EXPECT_EQ(generated.error(), make_error_code(OranErrc::TransactionNotPrepared));
        }
    }
}

TEST(CPlaneGenerator, TransactionIsolation) {
    struct TestCase final {
        std::string_view description;
        CPlaneTransactionId first_tx;
        std::size_t first_cell{};
        CPlaneTransactionId second_tx;
        std::size_t second_cell{};
        bool generate_second_first{};
    };

    static constexpr std::array CASES = {
            TestCase{
                    "Tx0Cell0_Tx1Cell1_GenerateInPrepareOrder",
                    CPlaneTransactionId{0},
                    0,
                    CPlaneTransactionId{1},
                    1,
                    false},
            TestCase{
                    "Tx0Cell0_Tx1Cell1_GenerateOutOfOrder",
                    CPlaneTransactionId{0},
                    0,
                    CPlaneTransactionId{1},
                    1,
                    true},
            TestCase{
                    "Tx1Cell1_Tx0Cell0_GenerateOutOfOrder",
                    CPlaneTransactionId{1},
                    1,
                    CPlaneTransactionId{0},
                    0,
                    true},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);
        auto config = make_test_config(2);
        config.max_concurrent_transactions = 2;
        auto gen = CPlaneGenerator(config);

        const auto first_count = do_prepare_ul(gen, tc.first_tx, 1, tc.first_cell);
        const auto second_count = do_prepare_ul(gen, tc.second_tx, 1, tc.second_cell);

        const auto generate_and_check = [&gen](CPlaneTransactionId tx,
                                               std::size_t cell,
                                               std::size_t count) {
            std::vector<VecBuf> bufs(count, VecBuf(2048));
            const auto result = gen.generate_ul_packets(tx, std::span{bufs});
            ASSERT_TRUE(result.has_value()) << result.error().message();
            ASSERT_EQ(result.value(), count);

            const auto expected_min_pcid = static_cast<std::uint16_t>(cell * 10);
            const auto expected_max_pcid = static_cast<std::uint16_t>(expected_min_pcid + 3);
            for (std::size_t i = 0; i < result.value(); ++i) {
                SCOPED_TRACE(fmt::format("packet {}", i));
                ASSERT_GE(bufs[i].size(), sizeof(aerial::oran::PacketHeaderTemplate));
                const auto *hdr = aerial::casts::assume_cast<aerial::oran::PacketHeaderTemplate>(
                        bufs[i].data());
                // NOLINTNEXTLINE(cppcoreguidelines-pro-type-union-access)
                const auto pcid = aerial::oran::cpu_to_be_16(hdr->ecpri.ecpriPcid);
                EXPECT_GE(pcid, expected_min_pcid);
                EXPECT_LE(pcid, expected_max_pcid);
            }
        };

        if (tc.generate_second_first) {
            generate_and_check(tc.second_tx, tc.second_cell, second_count);
            generate_and_check(tc.first_tx, tc.first_cell, first_count);
        } else {
            generate_and_check(tc.first_tx, tc.first_cell, first_count);
            generate_and_check(tc.second_tx, tc.second_cell, second_count);
        }
    }
}

TEST(CPlaneGenerator, SameTransactionReuseOverwritesPreviousState) {
    struct TestCase final {
        std::string_view description;
        bool first_is_dl{};
        bool second_is_dl{};
        std::uint8_t second_num_pdus{};
        bool expect_ul_generate_success{};
        bool expect_dl_generate_success{};
        bool expect_nonzero_packets{};
    };

    static constexpr std::array CASES = {
            TestCase{"UlThenEmptyUl_GenerateUlReturnsZero", false, false, 0, true, false, false},
            TestCase{
                    "UlThenDl_GenerateUlFails_GenerateDlSucceeds",
                    false,
                    true,
                    1,
                    false,
                    true,
                    true},
            TestCase{
                    "DlThenUl_GenerateDlFails_GenerateUlSucceeds",
                    true,
                    false,
                    1,
                    true,
                    false,
                    true},
            TestCase{"DlThenEmptyDl_GenerateDlReturnsZero", true, true, 0, false, true, false},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);
        auto gen = CPlaneGenerator(make_test_config(1));
        const CPlaneTransactionId tx{0};

        if (tc.first_is_dl) {
            ASSERT_GT(do_prepare_dl(gen, tx, 1), 0U);
        } else {
            ASSERT_GT(do_prepare_ul(gen, tx, 1), 0U);
        }

        const auto packet_count = tc.second_is_dl ? do_prepare_dl(gen, tx, tc.second_num_pdus)
                                                  : do_prepare_ul(gen, tx, tc.second_num_pdus);
        std::vector<VecBuf> bufs(std::max(packet_count, std::size_t{1}), VecBuf(2048));

        const auto ul_result = gen.generate_ul_packets(tx, std::span{bufs});
        EXPECT_EQ(ul_result.has_value(), tc.expect_ul_generate_success);
        if (ul_result) {
            EXPECT_EQ(*ul_result > 0, tc.expect_nonzero_packets);
        }

        const auto dl_result = gen.generate_dl_packets(tx, std::span{bufs});
        EXPECT_EQ(dl_result.has_value(), tc.expect_dl_generate_success);
        if (dl_result) {
            EXPECT_EQ(*dl_result > 0, tc.expect_nonzero_packets);
        }
    }
}

TEST(CPlaneGenerator, GenerateRejectsInsufficientBuffersPerTransaction) {
    struct TestCase final {
        std::string_view description;
        CPlaneTransactionId tx_id;
        bool use_dl{};
    };

    static constexpr std::array CASES = {
            TestCase{"UlTx0_EmptyBufferRejected", CPlaneTransactionId{0}, false},
            TestCase{"DlTx1_EmptyBufferRejected", CPlaneTransactionId{1}, true},
    };

    auto config = make_test_config(2);
    config.max_concurrent_transactions = 2;
    auto gen = CPlaneGenerator(config);

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);
        const auto packet_count = tc.use_dl ? do_prepare_dl(gen, tc.tx_id, 1, tc.tx_id.get())
                                            : do_prepare_ul(gen, tc.tx_id, 1, tc.tx_id.get());
        ASSERT_GT(packet_count, 0U);

        std::vector<VecBuf> too_few(packet_count - 1, VecBuf(2048));
        const auto result = tc.use_dl ? gen.generate_dl_packets(tc.tx_id, std::span{too_few})
                                      : gen.generate_ul_packets(tc.tx_id, std::span{too_few});
        EXPECT_FALSE(result.has_value());

        std::vector<VecBuf> enough(packet_count, VecBuf(2048));
        const auto retry = tc.use_dl ? gen.generate_dl_packets(tc.tx_id, std::span{enough})
                                     : gen.generate_ul_packets(tc.tx_id, std::span{enough});
        ASSERT_TRUE(retry.has_value()) << retry.error().message();
        EXPECT_EQ(*retry, packet_count);
    }
}

TEST(CPlaneGenerator, SequenceIdsArePerCellNotPerTransaction) {
    struct TestCase final {
        std::string_view description;
        CPlaneTransactionId tx_id;
        std::size_t cell_index{};
        std::uint8_t expected_first_packet_seqid{};
    };

    // Expected seqid derivation: the eCPRI sequence_id (ecpriSeqid, specified
    // in eCPRI v2.0 §3.1.3.2 / O-RAN.WG4.CUS-R003 §7.5.2 for the message ID
    // in the common header) is post-incremented from a zero-initialised
    // per-cell, per-port OranPeer counter. With 1 PDU and
    // TEST_NUM_ANTENNA_PORTS ports, each port's counter advances by 1 per
    // call. The first packet in the buffer always targets port 0 for the
    // channel, so its seqid equals the per-port send count for that cell.
    static constexpr std::array CASES = {
            TestCase{"Cell0FirstSendStartsAt1", CPlaneTransactionId{0}, 0, 1},
            TestCase{"Cell1FirstSendStillStartsAt1", CPlaneTransactionId{1}, 1, 1},
            TestCase{"Cell0SecondSendIncrementsPerPortCounter", CPlaneTransactionId{0}, 0, 2},
            TestCase{"Cell1SecondSendIncrementsPerPortCounter", CPlaneTransactionId{1}, 1, 2},
    };

    auto config = make_test_config(2);
    config.max_concurrent_transactions = 2;
    auto gen = CPlaneGenerator(config);

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);
        const auto packet_count = do_prepare_ul(gen, tc.tx_id, 1, tc.cell_index);
        std::vector<VecBuf> bufs(packet_count, VecBuf(2048));
        const auto result = gen.generate_ul_packets(tc.tx_id, std::span{bufs});
        ASSERT_TRUE(result.has_value()) << result.error().message();
        ASSERT_GT(result.value(), 0U);

        const auto *hdr =
                aerial::casts::assume_cast<aerial::oran::PacketHeaderTemplate>(bufs.front().data());
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-union-access)
        EXPECT_EQ(hdr->ecpri.ecpriSeqid, tc.expected_first_packet_seqid);
    }
}

TEST(CPlaneGenerator, MakeUplaneConversionParamsInvalidIndex) {
    const auto gen = CPlaneGenerator(make_test_config(1));
    const auto result = gen.make_uplane_conversion_params(99);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error(), make_error_code(OranErrc::InvalidCellId));
}

TEST(CPlaneGenerator, DynamicBfwSlotParamsCompletionRecordsTableDriven) {
    struct Case final {
        std::string_view description;
        bool use_dl{};
        bool chaining_enabled{};
        std::uint16_t slot_dynamic_beam_id_start{};
        std::optional<OranErrc> expected_error;
        bool expect_chain_mbufs{};
    };
    static constexpr std::array CASES = {
            Case{"DL_inline_completion_record", true, false, 16528, std::nullopt, false},
            Case{"DL_chained_completion_record", true, true, 18720, std::nullopt, true},
            Case{"UL_chained_completion_record", false, true, 18720, std::nullopt, true},
            // Dynamic beam IDs below the configured FAPI replay range must fail before completion
            // state is recorded.
            Case{"slot_beam_start_below_range_is_error",
                 true,
                 true,
                 100,
                 OranErrc::InvalidParameter,
                 false},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);
        auto config = make_test_config(1);
        config.max_dynamic_bfw_groups_per_slot = 4;
        config.cells.front().bfw_config.dynamic_beam_id_start = 16528;
        config.cells.front().bfw_config.dynamic_beam_id_end = 32767;
        config.cells.front().port_mask_config.mimo_mode = aerial::oran::MimoMode::MassiveMimo;
        config.cells.front().port_mask_config.bf_enabled = true;
        CPlaneGenerator gen(config);

        const test::PdschPduParams pdsch{
                .rb_start = 0,
                .rb_size = 50,
                .start_sym_index = 0,
                .num_symbols = 12,
                .rnti = 0x1234,
                .dmrs_ports = 0x0001,
                .num_layers = 1,
                .dig_bf_interfaces = 0};
        const auto dl_buffer = test::create_dl_tti_request_with_pdsch(pdsch);
        const auto &dl_request =
                *aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(dl_buffer.data());
        const auto dl_body_len = dl_buffer.size() - sizeof(scf_fapi_body_header_t);
        const test::EmptyUlDci empty_ul_dci;
        const aerial::oran::CPlaneDlRequestView dl_view{
                dl_request, dl_body_len, *empty_ul_dci.request, empty_ul_dci.body_len};

        const test::PuschPduConfig pusch{
                .rnti = 0x1234,
                .num_of_layers = 1,
                .rb_start = 0,
                .rb_size = 50,
                .start_symbol_index = 0,
                .num_of_symbols = 14,
                .dig_bf_interfaces = 0};
        const auto ul_buffer = test::create_ul_tti_request_with_pusch_payload(pusch);
        const auto &ul_request =
                *aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(ul_buffer.data());
        const auto ul_body_len = ul_buffer.size() - sizeof(scf_fapi_body_header_t);
        const aerial::oran::CPlaneUlRequestView ul_view{ul_request, ul_body_len, std::nullopt};

        std::array<std::uint8_t, 4096> bfw_storage{};
        const auto record = tc.use_dl ? make_generator_completion_record(
                                                bfw_storage.data(),
                                                /*target_pdu_index=*/0,
                                                pdsch.rnti,
                                                pdsch.rb_start,
                                                pdsch.rb_size,
                                                pdsch.num_layers)
                                      : make_generator_completion_record(
                                                bfw_storage.data(),
                                                /*target_pdu_index=*/0,
                                                pusch.rnti,
                                                pusch.rb_start,
                                                pusch.rb_size,
                                                pusch.num_of_layers);
        const aerial::oran::BfwSlotParams bfw{
                .completion_records = std::span{&record, 1},
                .slot_dynamic_beam_id_start = tc.slot_dynamic_beam_id_start,
                .chaining_enabled = tc.chaining_enabled};

        const auto tx_id = CPlaneTransactionId{0};
        const auto result =
                tc.use_dl ? gen.prepare_dl(
                                    tx_id, dl_view, 0, DEFAULT_TX_WINDOWS, DEFAULT_RU_CONFIG, bfw)
                          : gen.prepare_ul(
                                    tx_id, ul_view, 0, DEFAULT_TX_WINDOWS, DEFAULT_RU_CONFIG, bfw);

        if (tc.expected_error.has_value()) {
            ASSERT_FALSE(result.has_value());
            EXPECT_EQ(result.error(), make_error_code(*tc.expected_error));
            continue;
        }
        ASSERT_TRUE(result.has_value()) << result.error().message();
        EXPECT_EQ(result->num_chain_mbufs > 0, tc.expect_chain_mbufs);
    }
}

TEST(CPlaneGenerator, ConvertDlCplaneToUplaneModcompPopulatesEntries) {
    // End-to-end: prepare a DL transaction with ModulationCompression, convert
    // to U-plane, and verify the returned span carries modcomp config records
    // from transaction-owned slot_data.modcomp_uplane_entries.
    auto gen = CPlaneGenerator(make_test_config(1));
    const CPlaneTransactionId tx_id{0};

    const auto dl_buffer = make_dl_request_buffer(1);
    const auto &dl_req = *aerial::casts::assume_cast<const scf_fapi_dl_tti_req_t>(dl_buffer.data());
    const auto dl_body_len = dl_buffer.size() - sizeof(scf_fapi_body_header_t);
    const test::EmptyUlDci empty_ul_dci;
    const RuConfig modcomp_ru{
            .section_mode = aerial::oran::RuSectionMode::MultiSection,
            .dl_compression_method = aerial::oran::CompressionMethod::ModulationCompression};

    const auto prepared = gen.prepare_dl(
            tx_id,
            {dl_req, dl_body_len, *empty_ul_dci.request, empty_ul_dci.body_len},
            0,
            DEFAULT_TX_WINDOWS,
            modcomp_ru);
    ASSERT_TRUE(prepared.has_value()) << prepared.error().message();
    ASSERT_GT(prepared->num_packets, 0U);

    auto params_result = gen.make_uplane_conversion_params(0);
    ASSERT_TRUE(params_result.has_value()) << params_result.error().message();
    auto &params = *params_result;
    // Modcomp derives packetization from iq_width*3; the uncompressed
    // prbs_per_pkt_upl must not be consulted.
    params.prbs_per_pkt_upl = 0;

    PartialUplaneSlotInfo out{};
    std::array<ModCompPartialSectionInfoPerMessagePerSymbol_t, PARTIAL_UPLANE_SYMBOLS_PER_SLOT>
            backing{};
    for (std::size_t sym = 0; sym < backing.size(); ++sym) {
        gsl_lite::at(out.message_info, sym).mod_comp_params = &backing.at(sym);
    }

    const auto result = gen.convert_dl_cplane_to_uplane(tx_id, params, out);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    const auto entries = *result;
    ASSERT_FALSE(entries.empty());

    for (std::size_t i = 0; i < entries.size(); ++i) {
        SCOPED_TRACE(i);
        EXPECT_LT(entries[i].flow_index, params.num_ports);
        EXPECT_LT(entries[i].symbol_id, PARTIAL_UPLANE_SYMBOLS_PER_SLOT);
        EXPECT_GT(entries[i].num_prbu, 0);
        EXPECT_GT(entries[i].iq_width, 0);
        EXPECT_GT(entries[i].scaling_0, 0.0F);
    }

    for (const auto &e : entries) {
        ASSERT_NE(gsl_lite::at(out.message_info, e.symbol_id).mod_comp_params, nullptr);
        bool found = false;
        const auto num_msgs = gsl_lite::at(out.section_info, e.symbol_id).num_messages;
        auto &sym_backing = backing.at(e.symbol_id);
        for (std::uint16_t m = 0; m < num_msgs; ++m) {
            if (gsl_lite::at(sym_backing.mod_comp_enabled, m) == 1) {
                EXPECT_EQ(gsl_lite::at(sym_backing.prb_size_upl, m), e.iq_width * 3);
                found = true;
            }
        }
        EXPECT_TRUE(found);
    }
}

TEST(CPlaneGenerator, UninstalledCellPrepareFails) {
    auto config = make_test_config(2);
    config.cells[1].installed = false;

    CPlaneGenerator gen(std::move(config));
    const CPlaneTransactionId tx{0};

    const auto missing = try_prepare_dl(gen, tx, 1, 1);
    ASSERT_FALSE(missing.has_value());
    EXPECT_EQ(missing.error(), make_error_code(OranErrc::InvalidCellId));

    EXPECT_GT(do_prepare_dl(gen, tx, 1, 0), 0U);
}

TEST(CPlaneGenerator, ReplaceCellDoesNotDisturbOtherCell) {
    auto config = make_test_config(2);
    config.cells[1].installed = false;
    CPlaneGenerator gen(std::move(config));
    const CPlaneTransactionId tx{0};

    const auto before = do_prepare_dl(gen, tx, 1, 0);

    auto replacement = make_test_config(1).cells[0];
    replacement.src_mac = "00:11:22:33:44:02";
    replacement.dst_mac = "00:11:22:33:44:03";
    gen.replace_cell(1, replacement);

    EXPECT_GT(do_prepare_dl(gen, tx, 1, 1), 0U);
    EXPECT_EQ(do_prepare_dl(gen, tx, 1, 0), before);
}

TEST(CPlaneGenerator, ReplaceCellRejectsEmptyEaxc) {
    CPlaneGenerator gen(make_test_config(1));
    const CPlaneTransactionId tx{0};
    const auto before = do_prepare_dl(gen, tx, 1, 0);

    auto bad = make_test_config(1).cells[0];
    bad.eaxc.dl.clear();
    EXPECT_THROW(gen.replace_cell(0, bad), std::invalid_argument);
    EXPECT_EQ(do_prepare_dl(gen, tx, 1, 0), before);
}

TEST(CPlaneGenerator, ReplaceCellLoadsAndClearsDbt) {
    auto config = make_test_config(2);
    CPlaneGenerator gen(std::move(config));

    auto with_dbt = make_test_config(1).cells[0];
    with_dbt.bfw_dbt_config = test::make_test_dbt_config(2, 4, 1);
    gen.replace_cell(0, with_dbt);

    const auto loaded = gen.beam_count(0);
    ASSERT_TRUE(loaded.has_value());
    EXPECT_GT(*loaded, 0U);
    const auto other = gen.beam_count(1);
    ASSERT_TRUE(other.has_value());
    EXPECT_EQ(*other, 0U);
    const auto loaded_flags = gen.has_sent_flags(0);
    ASSERT_TRUE(loaded_flags.has_value());
    EXPECT_TRUE(*loaded_flags);

    auto cleared = with_dbt;
    cleared.bfw_dbt_config.pdus.clear();
    gen.replace_cell(0, cleared);

    const auto dropped = gen.beam_count(0);
    ASSERT_TRUE(dropped.has_value());
    EXPECT_EQ(*dropped, 0U);

    const CPlaneTransactionId tx{0};
    EXPECT_GT(do_prepare_dl(gen, tx, 1, 1), 0U);
}

/// Append one packet's bytes with the eCPRI sequence ID zeroed. The per-flow sequence counter
/// advances on every generate call, so it would differ between otherwise identical packets.
void append_packet_bytes(std::vector<std::uint8_t> &bytes, const VecBuf &buf) {
    const auto start = bytes.size();
    const std::span<const std::uint8_t> packet{buf.data(), buf.size()};
    bytes.insert(bytes.end(), packet.begin(), packet.end());
    if (buf.size() >= sizeof(aerial::oran::PacketHeaderTemplate)) {
        aerial::casts::assume_cast<aerial::oran::PacketHeaderTemplate>(&bytes.at(start))
                ->ecpri.ecpriSeqid = 0;
    }
}

/// Generate DL packets for `cell_index` and return their concatenated bytes.
[[nodiscard]] std::vector<std::uint8_t>
generate_dl_bytes(CPlaneGenerator &gen, const std::size_t cell_index) {
    const CPlaneTransactionId tx{cell_index};
    const auto packet_count = do_prepare_dl(gen, tx, 1, cell_index);
    EXPECT_GT(packet_count, 0U);
    std::vector<VecBuf> bufs(packet_count, VecBuf(2048));
    const auto written = gen.generate_dl_packets(tx, std::span{bufs});
    EXPECT_TRUE(written.has_value());
    std::vector<std::uint8_t> bytes;
    if (!written) {
        return bytes;
    }
    for (std::size_t i = 0; i < *written; ++i) {
        append_packet_bytes(bytes, bufs[i]);
    }
    return bytes;
}

/// Generate PRACH UL packets for `cell_index` and return their concatenated bytes.
[[nodiscard]] std::vector<std::uint8_t>
generate_prach_bytes(CPlaneGenerator &gen, const std::size_t cell_index) {
    const auto buffer = test::create_ul_tti_request_with_prach(test::PrachPduConfig{});
    const auto &request = *aerial::casts::assume_cast<const scf_fapi_ul_tti_req_t>(buffer.data());
    const auto body_len = buffer.size() - sizeof(scf_fapi_body_header_t);
    const CPlaneTransactionId tx{cell_index};
    const auto packet_count = gen.prepare_ul(
            tx, {request, body_len}, cell_index, DEFAULT_TX_WINDOWS, DEFAULT_RU_CONFIG);
    EXPECT_TRUE(packet_count.has_value());
    if (!packet_count) {
        return {};
    }
    std::vector<VecBuf> bufs(packet_count->num_packets, VecBuf(2048));
    const auto written = gen.generate_ul_packets(tx, std::span{bufs});
    EXPECT_TRUE(written.has_value());
    std::vector<std::uint8_t> bytes;
    if (!written) {
        return bytes;
    }
    for (std::size_t i = 0; i < *written; ++i) {
        append_packet_bytes(bytes, bufs[i]);
    }
    return bytes;
}

TEST(CPlaneGenerator, RejectedDbtReplaceKeepsBytes) {
    auto config = make_test_config(1);
    config.max_concurrent_transactions = 2;
    CPlaneGenerator gen(std::move(config));
    const auto before = generate_dl_bytes(gen, 0);

    auto bad = make_test_config(1).cells[0];
    bad.src_mac = "00:11:22:33:44:7E";
    bad.bfw_dbt_config = test::make_test_dbt_config(2, 4, 1);
    bad.bfw_dbt_config.pdus[0].payload.resize(3);
    EXPECT_THROW(gen.replace_cell(0, bad), std::invalid_argument);
    EXPECT_EQ(generate_dl_bytes(gen, 0), before);
}

TEST(CPlaneGenerator, IncrementalInstallMatchesOneShot) {
    auto oneshot_config = make_test_config(2);
    oneshot_config.max_concurrent_transactions = 2;
    CPlaneGenerator oneshot(oneshot_config);
    const auto cell0_oneshot = generate_dl_bytes(oneshot, 0);
    const auto cell1_oneshot = generate_dl_bytes(oneshot, 1);

    auto shell_config = make_test_config(2);
    shell_config.max_concurrent_transactions = 2;
    shell_config.cells[0].installed = false;
    shell_config.cells[1].installed = false;
    CPlaneGenerator staged(std::move(shell_config));
    staged.replace_cell(0, oneshot_config.cells[0]);
    staged.replace_cell(1, oneshot_config.cells[1]);

    EXPECT_EQ(generate_dl_bytes(staged, 0), cell0_oneshot);
    EXPECT_EQ(generate_dl_bytes(staged, 1), cell1_oneshot);
}

TEST(CPlaneGenerator, PrachFreqOffsetReplaceKeepsDlBytes) {
    auto config = make_test_config(2);
    config.max_concurrent_transactions = 2;
    config.cells[0].prach_config.mu = 1;
    config.cells[0].prach_config.num_prach_fd_occasions = 1;
    config.cells[0].prach_config.prach_freq_offsets[0] = 100;
    config.cells[1].prach_config = config.cells[0].prach_config;
    CPlaneGenerator gen(config);

    const auto dl0_before = generate_dl_bytes(gen, 0);
    const auto dl1_before = generate_dl_bytes(gen, 1);
    const auto prach_before = generate_prach_bytes(gen, 0);

    auto updated = config.cells[0];
    updated.prach_config.prach_freq_offsets[0] = 250;
    gen.replace_cell(0, updated);

    EXPECT_EQ(generate_dl_bytes(gen, 0), dl0_before);
    EXPECT_EQ(generate_dl_bytes(gen, 1), dl1_before);
    EXPECT_NE(generate_prach_bytes(gen, 0), prach_before);
}

TEST(CPlaneGenerator, RejectedReplaceKeepsBytes) {
    auto config = make_test_config(1);
    CPlaneGenerator gen(config);
    const auto before = generate_dl_bytes(gen, 0);

    auto bad = config.cells[0];
    bad.eaxc.dl.clear();
    EXPECT_THROW(gen.replace_cell(0, bad), std::invalid_argument);
    EXPECT_EQ(generate_dl_bytes(gen, 0), before);
}

TEST(CPlaneGenerator, ConcurrentReplaceLeavesNeighborBytesStable) {
    auto config = make_test_config(2);
    config.max_concurrent_transactions = 2;
    CPlaneGenerator gen(std::move(config));
    const auto neighbor = generate_dl_bytes(gen, 0);
    std::atomic<bool> failed{false};

    std::jthread sender([&] {
        for (int i = 0; i < 200; ++i) {
            const CPlaneTransactionId tx{0};
            const auto prepared = try_prepare_dl(gen, tx, 1, 0);
            if (!prepared.has_value() || prepared->num_packets == 0) {
                failed.store(true, std::memory_order_relaxed);
            }
        }
    });
    std::jthread replacer([&] {
        for (int i = 0; i < 200; ++i) {
            auto cell = make_test_config(1).cells[0];
            cell.src_mac = "00:11:22:33:44:02";
            gen.replace_cell(1, cell);
        }
    });
    sender.join();
    replacer.join();

    EXPECT_FALSE(failed.load(std::memory_order_relaxed));
    EXPECT_EQ(generate_dl_bytes(gen, 0), neighbor);
}

TEST(CPlaneGenerator, SummarizeUlOrderPrbsFollowsPreparedUplink) {
    auto gen = CPlaneGenerator(make_test_config(1));
    const CPlaneTransactionId tx{0};

    const auto missing = gen.summarize_ul_order_prbs(tx);
    EXPECT_FALSE(missing.has_value());
    EXPECT_EQ(missing.error(), make_error_code(OranErrc::TransactionNotPrepared));

    EXPECT_EQ(do_prepare_ul(gen, tx, 0), 0U);
    const auto empty = gen.summarize_ul_order_prbs(tx);
    ASSERT_TRUE(empty.has_value()) << empty.error().message();
    EXPECT_TRUE(std::all_of(
            empty->pusch_prbs_per_sym.begin(),
            empty->pusch_prbs_per_sym.end(),
            [](const std::uint32_t prbs) { return prbs == 0U; }));
    EXPECT_TRUE(std::all_of(
            empty->pucch_prbs_per_sym.begin(),
            empty->pucch_prbs_per_sym.end(),
            [](const std::uint32_t prbs) { return prbs == 0U; }));

    EXPECT_GT(do_prepare_ul(gen, tx, 1), 0U);
    const auto one = gen.summarize_ul_order_prbs(tx);
    ASSERT_TRUE(one.has_value()) << one.error().message();
    // create_pusch_test_vector_pdu is 50 PRBs on 14 symbols. Four antenna ports.
    for (const auto prbs : one->pusch_prbs_per_sym) {
        EXPECT_EQ(prbs, 200U);
    }
    EXPECT_TRUE(std::all_of(
            one->pucch_prbs_per_sym.begin(),
            one->pucch_prbs_per_sym.end(),
            [](const std::uint32_t prbs) { return prbs == 0U; }));

    EXPECT_EQ(do_prepare_dl(gen, tx, 0), 0U);
    const auto downlink = gen.summarize_ul_order_prbs(tx);
    EXPECT_FALSE(downlink.has_value());
    EXPECT_EQ(downlink.error(), make_error_code(OranErrc::TransactionDirectionMismatch));
}

// NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

} // namespace

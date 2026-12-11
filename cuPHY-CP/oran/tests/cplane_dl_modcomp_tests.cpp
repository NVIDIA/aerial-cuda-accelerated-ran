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
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <system_error>
#include <vector>

#include <scf_5g_fapi.h>

#include <fmt/format.h>
#include <gtest/gtest.h>
#include <tl/expected.hpp>
#include <wise_enum.h>

#include "aerial/casts/casts.hpp"
#include "fapi_test_helpers.hpp"
#include "oran/cplane_generator.hpp"
#include "oran/cplane_types.hpp"
#include "oran/fapi_to_cplane.hpp"
#include "oran/modcomp_utils.hpp"
#include "oran/numerology.hpp"
#include "oran/pmi_beam_utils.hpp"
#include "oran/ssb_utils.hpp"

// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)
namespace {

using aerial::casts::assume_cast;
using aerial::oran::ChannelType;
using aerial::oran::CompressionMethod;
using aerial::oran::DmrsModcompConfig;
using aerial::oran::DynamicBfwSourceMode;
using aerial::oran::find_contiguous_prb_chunks_dl;
using aerial::oran::find_dmrs_run_end;
using aerial::oran::FlowCategory;
using aerial::oran::MimoMode;
using aerial::oran::PrbChunk;
using aerial::oran::QamOrder;
using aerial::oran::RE_MASK_ALL_RES;
using aerial::oran::sort_and_merge_prb_chunks;
using aerial::oran::split_pdsch_chunks_by_dmrs;
using aerial::oran::SsbCase;
using aerial::oran::SubcarrierSpacing;
using aerial::oran::to_flow_category;
using aerial::oran::test::create_dl_tti_request_with_csirs;
using aerial::oran::test::create_dl_tti_request_with_pdsch;
using aerial::oran::test::create_dl_tti_request_with_ssb;
using aerial::oran::test::create_empty_ul_dci_request;
using aerial::oran::test::CsiRsPduParams;
using aerial::oran::test::make_dl_test_config;
using aerial::oran::test::PdschPduParams;
using aerial::oran::test::SsbPduParams;

constexpr std::uint16_t TEST_NUM_ANTENNA_PORTS = 4;

void reserve_for_dmrs_split_test(std::vector<PrbChunk> &allocs, const std::size_t input_count) {
    constexpr std::size_t MAX_RUNS_PER_CHUNK = 14;
    allocs.reserve(input_count + input_count * MAX_RUNS_PER_CHUNK);
}

TEST(FindDmrsRunEnd, TableDriven) {
    struct TestCase final {
        std::string_view description;
        std::uint16_t bitmap{};
        std::uint8_t run_start{};
        std::uint8_t end{};
        std::uint8_t expected_run_end{};
    };

    static constexpr std::array CASES = {
            TestCase{"AllData_14sym", 0x0000, 0, 14, 14},
            TestCase{"AllDmrs_14sym", 0x3FFF, 0, 14, 14},
            TestCase{"DataThenDmrs_sym2", 0x0004, 0, 14, 2},
            TestCase{"DmrsAtSym2_from2", 0x0004, 2, 14, 3},
            TestCase{"DataAfterDmrs_from3", 0x0004, 3, 14, 14},
            TestCase{"TwoDmrs_2_3_from0", 0x000C, 0, 14, 2},
            TestCase{"TwoDmrs_2_3_from2", 0x000C, 2, 14, 4},
            TestCase{"TwoDmrs_2_3_from4", 0x000C, 4, 14, 14},
            TestCase{"MultiCluster_from0", 0x080C, 0, 14, 2},
            TestCase{"MultiCluster_from2", 0x080C, 2, 14, 4},
            TestCase{"MultiCluster_from4", 0x080C, 4, 14, 11},
            TestCase{"MultiCluster_from11", 0x080C, 11, 14, 12},
            TestCase{"MultiCluster_from12", 0x080C, 12, 14, 14},
            TestCase{"PartialRange_DmrsAt3", 0x0008, 2, 12, 3},
            TestCase{"PartialRange_DmrsAt3_from3", 0x0008, 3, 12, 4},
            TestCase{"SingleSymbol_Data", 0x0000, 7, 8, 8},
            TestCase{"SingleSymbol_Dmrs", 0x0080, 7, 8, 8},
            TestCase{"Alternating_from0", 0x0AAA, 0, 14, 1},
            TestCase{"Alternating_from1", 0x0AAA, 1, 14, 2},
            TestCase{"Alternating_from2", 0x0AAA, 2, 14, 3},
            TestCase{"StrayBitsOutsideRange", 0x0800, 2, 10, 10},
            TestCase{"StrayBitsBeforeRange", 0x0804, 5, 14, 11},
            TestCase{"StrayBitsBeforeRange_from11", 0x0804, 11, 14, 12},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);
        const auto result = find_dmrs_run_end(tc.bitmap, tc.run_start, tc.end);
        EXPECT_EQ(result, tc.expected_run_end);
    }
}

TEST(SplitPdschChunksByDmrs, NonMuxedSplit) {
    struct ExpectedChunk final {
        ChannelType channel_type{};
        std::uint8_t start_sym{};
        std::uint8_t num_sym{};
        QamOrder qam_order{};
        std::uint16_t re_mask{};
        DmrsModcompConfig dmrs_config{};
    };

    struct TestCase final {
        std::string_view description;
        std::uint8_t start_sym{};
        std::uint8_t num_sym{};
        std::uint16_t dmrs_bitmap{};
        DmrsModcompConfig dmrs_config{};
        QamOrder qam_order{};
        float beta{};
        std::uint16_t rb_start{};
        std::uint16_t rb_size{};
        std::vector<ExpectedChunk> expected;
    };

    static const std::array cases = {
            TestCase{
                    "SingleDmrsSym2_NonMuxedCommon",
                    0,
                    14,
                    0x0004,
                    DmrsModcompConfig::NonMuxedCommon,
                    QamOrder::Qam64,
                    1.0F,
                    0,
                    50,
                    {{ChannelType::Pdsch,
                      0,
                      2,
                      QamOrder::Qam64,
                      RE_MASK_ALL_RES,
                      DmrsModcompConfig::None},
                     {ChannelType::PdschDmrs,
                      2,
                      1,
                      QamOrder::Qpsk,
                      0x0AAA,
                      DmrsModcompConfig::NonMuxedCommon},
                     {ChannelType::Pdsch,
                      3,
                      11,
                      QamOrder::Qam64,
                      RE_MASK_ALL_RES,
                      DmrsModcompConfig::None}}},
            TestCase{
                    "TwoDmrsSyms_2_11_NonMuxedCommon",
                    0,
                    14,
                    0x0804,
                    DmrsModcompConfig::NonMuxedCommon,
                    QamOrder::Qam256,
                    1.4125F,
                    10,
                    100,
                    {{ChannelType::Pdsch,
                      0,
                      2,
                      QamOrder::Qam256,
                      RE_MASK_ALL_RES,
                      DmrsModcompConfig::None},
                     {ChannelType::PdschDmrs,
                      2,
                      1,
                      QamOrder::Qpsk,
                      0x0AAA,
                      DmrsModcompConfig::NonMuxedCommon},
                     {ChannelType::Pdsch,
                      3,
                      8,
                      QamOrder::Qam256,
                      RE_MASK_ALL_RES,
                      DmrsModcompConfig::None},
                     {ChannelType::PdschDmrs,
                      11,
                      1,
                      QamOrder::Qpsk,
                      0x0AAA,
                      DmrsModcompConfig::NonMuxedCommon},
                     {ChannelType::Pdsch,
                      12,
                      2,
                      QamOrder::Qam256,
                      RE_MASK_ALL_RES,
                      DmrsModcompConfig::None}}},
            TestCase{
                    "ConsecutiveDmrs_2_3_NonMuxedNonCommon",
                    0,
                    14,
                    0x000C,
                    DmrsModcompConfig::NonMuxedNonCommon,
                    QamOrder::Qam64,
                    1.0F,
                    0,
                    273,
                    {{ChannelType::Pdsch,
                      0,
                      2,
                      QamOrder::Qam64,
                      RE_MASK_ALL_RES,
                      DmrsModcompConfig::None},
                     {ChannelType::PdschDmrs,
                      2,
                      2,
                      QamOrder::Qpsk,
                      0x0555,
                      DmrsModcompConfig::NonMuxedNonCommon},
                     {ChannelType::Pdsch,
                      4,
                      10,
                      QamOrder::Qam64,
                      RE_MASK_ALL_RES,
                      DmrsModcompConfig::None}}},
            TestCase{
                    "DmrsAtFirstSymbol_NonMuxedCommon",
                    0,
                    14,
                    0x0001,
                    DmrsModcompConfig::NonMuxedCommon,
                    QamOrder::Qam16,
                    0.5F,
                    0,
                    66,
                    {{ChannelType::PdschDmrs,
                      0,
                      1,
                      QamOrder::Qpsk,
                      0x0AAA,
                      DmrsModcompConfig::NonMuxedCommon},
                     {ChannelType::Pdsch,
                      1,
                      13,
                      QamOrder::Qam16,
                      RE_MASK_ALL_RES,
                      DmrsModcompConfig::None}}},
            TestCase{
                    "DmrsAtLastSymbol_NonMuxedCommon",
                    0,
                    14,
                    0x2000,
                    DmrsModcompConfig::NonMuxedCommon,
                    QamOrder::Qam64,
                    1.0F,
                    0,
                    50,
                    {{ChannelType::Pdsch,
                      0,
                      13,
                      QamOrder::Qam64,
                      RE_MASK_ALL_RES,
                      DmrsModcompConfig::None},
                     {ChannelType::PdschDmrs,
                      13,
                      1,
                      QamOrder::Qpsk,
                      0x0AAA,
                      DmrsModcompConfig::NonMuxedCommon}}},
            TestCase{
                    "AllDmrsSymbols_NonMuxedCommon",
                    0,
                    14,
                    0x3FFF,
                    DmrsModcompConfig::NonMuxedCommon,
                    QamOrder::Qam64,
                    1.0F,
                    0,
                    50,
                    {{ChannelType::PdschDmrs,
                      0,
                      14,
                      QamOrder::Qpsk,
                      0x0AAA,
                      DmrsModcompConfig::NonMuxedCommon}}},
            TestCase{
                    "StrayBitsOutsideRange_Ignored",
                    5,
                    9,
                    0x0804,
                    DmrsModcompConfig::NonMuxedCommon,
                    QamOrder::Qam64,
                    1.0F,
                    0,
                    50,
                    {{ChannelType::Pdsch,
                      5,
                      6,
                      QamOrder::Qam64,
                      RE_MASK_ALL_RES,
                      DmrsModcompConfig::None},
                     {ChannelType::PdschDmrs,
                      11,
                      1,
                      QamOrder::Qpsk,
                      0x0AAA,
                      DmrsModcompConfig::NonMuxedCommon},
                     {ChannelType::Pdsch,
                      12,
                      2,
                      QamOrder::Qam64,
                      RE_MASK_ALL_RES,
                      DmrsModcompConfig::None}}},
            TestCase{
                    "NoBitsInRange_NonZeroBitmap",
                    5,
                    9,
                    0x0004,
                    DmrsModcompConfig::NonMuxedCommon,
                    QamOrder::Qam64,
                    1.0F,
                    0,
                    50,
                    {{ChannelType::Pdsch,
                      5,
                      9,
                      QamOrder::Qam64,
                      RE_MASK_ALL_RES,
                      DmrsModcompConfig::None}}},
            TestCase{
                    "AlternatingDmrs_MaxFragmentation",
                    0,
                    14,
                    0x2AAA,
                    DmrsModcompConfig::NonMuxedCommon,
                    QamOrder::Qam64,
                    1.0F,
                    0,
                    50,
                    {{ChannelType::Pdsch,
                      0,
                      1,
                      QamOrder::Qam64,
                      RE_MASK_ALL_RES,
                      DmrsModcompConfig::None},
                     {ChannelType::PdschDmrs,
                      1,
                      1,
                      QamOrder::Qpsk,
                      0x0AAA,
                      DmrsModcompConfig::NonMuxedCommon},
                     {ChannelType::Pdsch,
                      2,
                      1,
                      QamOrder::Qam64,
                      RE_MASK_ALL_RES,
                      DmrsModcompConfig::None},
                     {ChannelType::PdschDmrs,
                      3,
                      1,
                      QamOrder::Qpsk,
                      0x0AAA,
                      DmrsModcompConfig::NonMuxedCommon},
                     {ChannelType::Pdsch,
                      4,
                      1,
                      QamOrder::Qam64,
                      RE_MASK_ALL_RES,
                      DmrsModcompConfig::None},
                     {ChannelType::PdschDmrs,
                      5,
                      1,
                      QamOrder::Qpsk,
                      0x0AAA,
                      DmrsModcompConfig::NonMuxedCommon},
                     {ChannelType::Pdsch,
                      6,
                      1,
                      QamOrder::Qam64,
                      RE_MASK_ALL_RES,
                      DmrsModcompConfig::None},
                     {ChannelType::PdschDmrs,
                      7,
                      1,
                      QamOrder::Qpsk,
                      0x0AAA,
                      DmrsModcompConfig::NonMuxedCommon},
                     {ChannelType::Pdsch,
                      8,
                      1,
                      QamOrder::Qam64,
                      RE_MASK_ALL_RES,
                      DmrsModcompConfig::None},
                     {ChannelType::PdschDmrs,
                      9,
                      1,
                      QamOrder::Qpsk,
                      0x0AAA,
                      DmrsModcompConfig::NonMuxedCommon},
                     {ChannelType::Pdsch,
                      10,
                      1,
                      QamOrder::Qam64,
                      RE_MASK_ALL_RES,
                      DmrsModcompConfig::None},
                     {ChannelType::PdschDmrs,
                      11,
                      1,
                      QamOrder::Qpsk,
                      0x0AAA,
                      DmrsModcompConfig::NonMuxedCommon},
                     {ChannelType::Pdsch,
                      12,
                      1,
                      QamOrder::Qam64,
                      RE_MASK_ALL_RES,
                      DmrsModcompConfig::None},
                     {ChannelType::PdschDmrs,
                      13,
                      1,
                      QamOrder::Qpsk,
                      0x0AAA,
                      DmrsModcompConfig::NonMuxedCommon}}},
    };

    for (const auto &tc : cases) {
        SCOPED_TRACE(tc.description);
        const auto expected_beam = aerial::oran::make_beam_mapping(100, 200, 300, 400);

        std::vector<PrbChunk> allocs;
        reserve_for_dmrs_split_test(allocs, 1);
        allocs.push_back(PrbChunk{
                .port_mask = 0xF,
                .beam_mapping = expected_beam,
                .rb_start = tc.rb_start,
                .rb_size = tc.rb_size,
                .start_symbol_index = tc.start_sym,
                .num_of_symbols = tc.num_sym,
                .channel_type = ChannelType::Pdsch,
                .qam_order = tc.qam_order,
                .beta = tc.beta,
                .dmrs_sym_bitmap = tc.dmrs_bitmap,
                .dmrs_config = tc.dmrs_config,
        });

        const auto ec = split_pdsch_chunks_by_dmrs(allocs);
        ASSERT_FALSE(ec) << "Split failed: " << ec.message();
        ASSERT_EQ(allocs.size(), tc.expected.size()) << "Wrong number of output chunks";

        for (std::size_t i = 0; i < tc.expected.size(); ++i) {
            SCOPED_TRACE(fmt::format("chunk[{}]", i));
            const auto &out = allocs.at(i);
            const auto &exp = tc.expected.at(i);

            EXPECT_EQ(out.channel_type, exp.channel_type);
            EXPECT_EQ(out.start_symbol_index, exp.start_sym);
            EXPECT_EQ(out.num_of_symbols, exp.num_sym);
            EXPECT_EQ(out.qam_order, exp.qam_order);
            EXPECT_EQ(out.re_mask, exp.re_mask);
            EXPECT_EQ(out.dmrs_config, exp.dmrs_config);
            EXPECT_EQ(out.rb_start, tc.rb_start);
            EXPECT_EQ(out.rb_size, tc.rb_size);
            EXPECT_EQ(out.port_mask, 0xF);
            EXPECT_EQ(out.beam_mapping, expected_beam);
            EXPECT_FLOAT_EQ(out.beta, tc.beta);
        }
    }
}

TEST(SplitPdschChunksByDmrs, MuxedSplit) {
    struct ExpectedChunk final {
        ChannelType channel_type{};
        std::uint8_t start_sym{};
        std::uint8_t num_sym{};
        QamOrder qam_order{};
        std::uint16_t re_mask{};
        DmrsModcompConfig dmrs_config{};
    };

    struct TestCase final {
        std::string_view description;
        std::uint8_t start_sym{};
        std::uint8_t num_sym{};
        std::uint16_t dmrs_bitmap{};
        DmrsModcompConfig dmrs_config{};
        QamOrder qam_order{};
        float beta{};
        std::uint16_t rb_start{};
        std::uint16_t rb_size{};
        std::vector<ExpectedChunk> expected;
    };

    static const std::array cases = {
            TestCase{
                    "SingleDmrsSym2_MuxedCommon",
                    0,
                    14,
                    0x0004,
                    DmrsModcompConfig::MuxedCommon,
                    QamOrder::Qam64,
                    1.0F,
                    0,
                    50,
                    {{ChannelType::Pdsch,
                      0,
                      2,
                      QamOrder::Qam64,
                      RE_MASK_ALL_RES,
                      DmrsModcompConfig::None},
                     {ChannelType::Pdsch,
                      2,
                      1,
                      QamOrder::Qam64,
                      0x0AAA,
                      DmrsModcompConfig::MuxedCommon},
                     {ChannelType::Pdsch,
                      3,
                      11,
                      QamOrder::Qam64,
                      RE_MASK_ALL_RES,
                      DmrsModcompConfig::None}}},
            TestCase{
                    "TwoDmrs_2_11_MuxedNonCommon",
                    0,
                    14,
                    0x0804,
                    DmrsModcompConfig::MuxedNonCommon,
                    QamOrder::Qam256,
                    1.4125F,
                    0,
                    273,
                    {{ChannelType::Pdsch,
                      0,
                      2,
                      QamOrder::Qam256,
                      RE_MASK_ALL_RES,
                      DmrsModcompConfig::None},
                     {ChannelType::Pdsch,
                      2,
                      1,
                      QamOrder::Qam256,
                      0x0555,
                      DmrsModcompConfig::MuxedNonCommon},
                     {ChannelType::Pdsch,
                      3,
                      8,
                      QamOrder::Qam256,
                      RE_MASK_ALL_RES,
                      DmrsModcompConfig::None},
                     {ChannelType::Pdsch,
                      11,
                      1,
                      QamOrder::Qam256,
                      0x0555,
                      DmrsModcompConfig::MuxedNonCommon},
                     {ChannelType::Pdsch,
                      12,
                      2,
                      QamOrder::Qam256,
                      RE_MASK_ALL_RES,
                      DmrsModcompConfig::None}}},
            TestCase{
                    "ConsecutiveDmrs_2_3_MuxedCommon",
                    0,
                    14,
                    0x000C,
                    DmrsModcompConfig::MuxedCommon,
                    QamOrder::Qam16,
                    1.0F,
                    0,
                    132,
                    {{ChannelType::Pdsch,
                      0,
                      2,
                      QamOrder::Qam16,
                      RE_MASK_ALL_RES,
                      DmrsModcompConfig::None},
                     {ChannelType::Pdsch,
                      2,
                      2,
                      QamOrder::Qam16,
                      0x0AAA,
                      DmrsModcompConfig::MuxedCommon},
                     {ChannelType::Pdsch,
                      4,
                      10,
                      QamOrder::Qam16,
                      RE_MASK_ALL_RES,
                      DmrsModcompConfig::None}}},
    };

    for (const auto &tc : cases) {
        SCOPED_TRACE(tc.description);
        const auto expected_beam = aerial::oran::make_beam_mapping(100, 200, 300, 400);

        std::vector<PrbChunk> allocs;
        reserve_for_dmrs_split_test(allocs, 1);
        allocs.push_back(PrbChunk{
                .port_mask = 0xF,
                .beam_mapping = expected_beam,
                .rb_start = tc.rb_start,
                .rb_size = tc.rb_size,
                .start_symbol_index = tc.start_sym,
                .num_of_symbols = tc.num_sym,
                .channel_type = ChannelType::Pdsch,
                .qam_order = tc.qam_order,
                .beta = tc.beta,
                .dmrs_sym_bitmap = tc.dmrs_bitmap,
                .dmrs_config = tc.dmrs_config,
        });

        const auto ec = split_pdsch_chunks_by_dmrs(allocs);
        ASSERT_FALSE(ec) << "Split failed: " << ec.message();
        ASSERT_EQ(allocs.size(), tc.expected.size());

        for (std::size_t i = 0; i < tc.expected.size(); ++i) {
            SCOPED_TRACE(fmt::format("chunk[{}]", i));
            const auto &out = allocs.at(i);
            const auto &exp = tc.expected.at(i);

            EXPECT_EQ(out.channel_type, exp.channel_type);
            EXPECT_EQ(out.start_symbol_index, exp.start_sym);
            EXPECT_EQ(out.num_of_symbols, exp.num_sym);
            EXPECT_EQ(out.qam_order, exp.qam_order);
            EXPECT_EQ(out.re_mask, exp.re_mask);
            EXPECT_EQ(out.dmrs_config, exp.dmrs_config);
            EXPECT_EQ(out.rb_start, tc.rb_start);
            EXPECT_EQ(out.rb_size, tc.rb_size);
            EXPECT_FLOAT_EQ(out.beta, tc.beta);
        }
    }
}

TEST(SplitPdschChunksByDmrs, NoSplitPassthrough) {
    struct TestCase final {
        std::string_view description;
        ChannelType channel_type{};
        DmrsModcompConfig dmrs_config{};
        std::uint16_t dmrs_bitmap{};
        std::uint8_t start_sym{};
        std::uint8_t num_sym{14};
        DmrsModcompConfig expected_dmrs_config_out{};
    };

    static constexpr std::array CASES = {
            TestCase{
                    "Ssb_NoSplit",
                    ChannelType::Ssb,
                    DmrsModcompConfig::None,
                    0x0000,
                    0,
                    14,
                    DmrsModcompConfig::None},
            TestCase{
                    "Pdcch_NoSplit",
                    ChannelType::Pdcch,
                    DmrsModcompConfig::None,
                    0x0000,
                    0,
                    14,
                    DmrsModcompConfig::None},
            TestCase{
                    "CsiRs_NoSplit",
                    ChannelType::CsiRs,
                    DmrsModcompConfig::None,
                    0x0000,
                    0,
                    14,
                    DmrsModcompConfig::None},
            TestCase{
                    "Pdsch_NoDmrsConfig",
                    ChannelType::Pdsch,
                    DmrsModcompConfig::None,
                    0x0004,
                    0,
                    14,
                    DmrsModcompConfig::None},
            TestCase{
                    "Pdsch_ZeroBitmap",
                    ChannelType::Pdsch,
                    DmrsModcompConfig::NonMuxedCommon,
                    0x0000,
                    0,
                    14,
                    DmrsModcompConfig::NonMuxedCommon},
            TestCase{
                    "Pdsch_NoBitsInRange",
                    ChannelType::Pdsch,
                    DmrsModcompConfig::NonMuxedCommon,
                    0x0004,
                    5,
                    9,
                    DmrsModcompConfig::None},
    };

    for (const auto &tc : CASES) {
        SCOPED_TRACE(tc.description);
        const auto expected_beam = aerial::oran::make_beam_mapping(100, 200, 300, 400);

        std::vector<PrbChunk> allocs;
        reserve_for_dmrs_split_test(allocs, 1);
        allocs.push_back(PrbChunk{
                .port_mask = 0xF,
                .beam_mapping = expected_beam,
                .rb_start = 0,
                .rb_size = 50,
                .re_mask = RE_MASK_ALL_RES,
                .start_symbol_index = tc.start_sym,
                .num_of_symbols = tc.num_sym,
                .channel_type = tc.channel_type,
                .qam_order = QamOrder::Qam64,
                .beta = 1.0F,
                .dmrs_sym_bitmap = tc.dmrs_bitmap,
                .dmrs_config = tc.dmrs_config,
        });

        const auto ec = split_pdsch_chunks_by_dmrs(allocs);
        ASSERT_FALSE(ec) << ec.message();
        ASSERT_EQ(allocs.size(), 1U) << "Expected passthrough (1 chunk out)";

        EXPECT_EQ(allocs[0].channel_type, tc.channel_type);
        EXPECT_EQ(allocs[0].dmrs_config, tc.expected_dmrs_config_out);
        EXPECT_EQ(allocs[0].start_symbol_index, tc.start_sym);
        EXPECT_EQ(allocs[0].num_of_symbols, tc.num_sym);
        EXPECT_EQ(allocs[0].port_mask, 0xF);
        EXPECT_EQ(allocs[0].beam_mapping, expected_beam);
    }
}

TEST(SplitPdschChunksByDmrs, MultipleInputChunks) {
    // Case A: Two PDSCH chunks with same DMRS pattern
    {
        SCOPED_TRACE("TwoPdschChunks_SameDmrsPattern");

        const auto base = PrbChunk{
                .port_mask = 0xF,
                .start_symbol_index = 0,
                .num_of_symbols = 14,
                .channel_type = ChannelType::Pdsch,
                .qam_order = QamOrder::Qam64,
                .beta = 1.0F,
                .dmrs_sym_bitmap = 0x0004,
                .dmrs_config = DmrsModcompConfig::NonMuxedCommon,
        };

        std::vector<PrbChunk> allocs;
        reserve_for_dmrs_split_test(allocs, 2);
        auto chunk0 = base;
        chunk0.rb_start = 0;
        chunk0.rb_size = 50;
        allocs.push_back(chunk0);
        auto chunk1 = base;
        chunk1.rb_start = 50;
        chunk1.rb_size = 50;
        allocs.push_back(chunk1);

        const auto ec = split_pdsch_chunks_by_dmrs(allocs);
        ASSERT_FALSE(ec) << ec.message();
        EXPECT_EQ(allocs.size(), 6U);

        EXPECT_EQ(allocs[0].rb_start, 0);
        EXPECT_EQ(allocs[0].channel_type, ChannelType::Pdsch);
        EXPECT_EQ(allocs[0].num_of_symbols, 2);

        EXPECT_EQ(allocs[1].rb_start, 0);
        EXPECT_EQ(allocs[1].channel_type, ChannelType::PdschDmrs);

        EXPECT_EQ(allocs[2].rb_start, 0);
        EXPECT_EQ(allocs[2].channel_type, ChannelType::Pdsch);
        EXPECT_EQ(allocs[2].start_symbol_index, 3);

        EXPECT_EQ(allocs[3].rb_start, 50);
        EXPECT_EQ(allocs[3].channel_type, ChannelType::Pdsch);

        EXPECT_EQ(allocs[4].rb_start, 50);
        EXPECT_EQ(allocs[4].channel_type, ChannelType::PdschDmrs);

        EXPECT_EQ(allocs[5].rb_start, 50);
        EXPECT_EQ(allocs[5].channel_type, ChannelType::Pdsch);
        EXPECT_EQ(allocs[5].start_symbol_index, 3);
    }

    // Case B: PDSCH + SSB (passthrough)
    {
        SCOPED_TRACE("PdschPlusSsb_MixedPassthrough");

        std::vector<PrbChunk> allocs;
        reserve_for_dmrs_split_test(allocs, 2);
        allocs.push_back(PrbChunk{
                .rb_start = 0,
                .rb_size = 50,
                .start_symbol_index = 0,
                .num_of_symbols = 14,
                .channel_type = ChannelType::Pdsch,
                .qam_order = QamOrder::Qam64,
                .beta = 1.0F,
                .dmrs_sym_bitmap = 0x0004,
                .dmrs_config = DmrsModcompConfig::NonMuxedCommon,
        });
        allocs.push_back(PrbChunk{
                .rb_start = 0,
                .rb_size = 20,
                .start_symbol_index = 4,
                .num_of_symbols = 4,
                .channel_type = ChannelType::Ssb,
                .qam_order = QamOrder::Qpsk,
                .beta = 1.0F,
        });

        const auto ec = split_pdsch_chunks_by_dmrs(allocs);
        ASSERT_FALSE(ec) << ec.message();
        EXPECT_EQ(allocs.size(), 4U);

        EXPECT_EQ(allocs[3].channel_type, ChannelType::Ssb);
        EXPECT_EQ(allocs[3].rb_size, 20);
    }
}

TEST(SplitPdschChunksByDmrs, CapacityOverflow) {
    std::vector<PrbChunk> allocs;
    allocs.reserve(1);
    allocs.push_back(PrbChunk{
            .rb_start = 0,
            .rb_size = 50,
            .start_symbol_index = 0,
            .num_of_symbols = 14,
            .channel_type = ChannelType::Pdsch,
            .qam_order = QamOrder::Qam64,
            .beta = 1.0F,
            .dmrs_sym_bitmap = 0x0004,
            .dmrs_config = DmrsModcompConfig::NonMuxedCommon,
    });

    const auto ec = split_pdsch_chunks_by_dmrs(allocs);
    EXPECT_EQ(ec, aerial::oran::OranErrc::InsufficientBuffers);
}

TEST(SplitPdschChunksByDmrs, FieldPreservation) {
    const auto expected_beam = aerial::oran::make_beam_mapping(100, 200, 300, 400);

    std::vector<PrbChunk> allocs;
    reserve_for_dmrs_split_test(allocs, 1);
    allocs.push_back(PrbChunk{
            .port_mask = 0x000000000000000F,
            .beam_mapping = expected_beam,
            .rb_start = 100,
            .rb_size = 73,
            .pdsch_csi_mux_id = 42,
            .start_symbol_index = 0,
            .num_of_symbols = 14,
            .channel_type = ChannelType::Pdsch,
            .qam_order = QamOrder::Qam256,
            .beta = 1.4125F,
            .dmrs_sym_bitmap = 0x0004,
            .dmrs_config = DmrsModcompConfig::NonMuxedCommon,
    });

    const auto ec = split_pdsch_chunks_by_dmrs(allocs);
    ASSERT_FALSE(ec) << ec.message();
    ASSERT_EQ(allocs.size(), 3U);

    for (std::size_t i = 0; i < 3; ++i) {
        SCOPED_TRACE(fmt::format("chunk[{}]", i));
        EXPECT_EQ(allocs.at(i).rb_start, 100);
        EXPECT_EQ(allocs.at(i).rb_size, 73);
        EXPECT_EQ(allocs.at(i).port_mask, 0x000000000000000F);
        EXPECT_EQ(allocs.at(i).beam_mapping, expected_beam);
        EXPECT_EQ(allocs.at(i).pdsch_csi_mux_id, 42);
        EXPECT_FLOAT_EQ(allocs.at(i).beta, 1.4125F);
    }
}

TEST(CplaneDlModcomp, CanMergeChunksModcompFields) {
    struct TestCase final {
        std::string_view description;
        QamOrder qam_a{};
        QamOrder qam_b{};
        float beta_a{};
        float beta_b{};
        std::uint16_t dmrs_bitmap_a{};
        std::uint16_t dmrs_bitmap_b{};
        DmrsModcompConfig config_a{};
        DmrsModcompConfig config_b{};
        bool expected_can_merge{};
        bool check_bitmap_retention{};
    };

    static const std::array cases = {
            TestCase{
                    "SameModcomp_CanMerge",
                    QamOrder::Qam64,
                    QamOrder::Qam64,
                    1.0F,
                    1.0F,
                    0x0004,
                    0x0004,
                    DmrsModcompConfig::NonMuxedCommon,
                    DmrsModcompConfig::NonMuxedCommon,
                    true},
            TestCase{
                    "DifferentQam_NoMerge",
                    QamOrder::Qam64,
                    QamOrder::Qam256,
                    1.0F,
                    1.0F,
                    0x0004,
                    0x0004,
                    DmrsModcompConfig::NonMuxedCommon,
                    DmrsModcompConfig::NonMuxedCommon,
                    false},
            TestCase{
                    "DifferentBeta_NoMerge",
                    QamOrder::Qam64,
                    QamOrder::Qam64,
                    1.0F,
                    1.4125F,
                    0x0004,
                    0x0004,
                    DmrsModcompConfig::NonMuxedCommon,
                    DmrsModcompConfig::NonMuxedCommon,
                    false},
            TestCase{
                    "DifferentDmrsBitmap_NoMerge",
                    QamOrder::Qam64,
                    QamOrder::Qam64,
                    1.0F,
                    1.0F,
                    0x0004,
                    0x000C,
                    DmrsModcompConfig::NonMuxedCommon,
                    DmrsModcompConfig::NonMuxedCommon,
                    false},
            TestCase{
                    "DifferentDmrsConfig_NoMerge",
                    QamOrder::Qam64,
                    QamOrder::Qam64,
                    1.0F,
                    1.0F,
                    0x0004,
                    0x0004,
                    DmrsModcompConfig::NonMuxedCommon,
                    DmrsModcompConfig::MuxedCommon,
                    false},
            TestCase{
                    "BothNone_CanMerge",
                    QamOrder::Qpsk,
                    QamOrder::Qpsk,
                    1.0F,
                    1.0F,
                    0x0000,
                    0x0000,
                    DmrsModcompConfig::None,
                    DmrsModcompConfig::None,
                    true},
            TestCase{
                    "SameQamBeta_DifferentDmrsConfig_NoMerge",
                    QamOrder::Qam64,
                    QamOrder::Qam64,
                    1.0F,
                    1.0F,
                    0x0004,
                    0x0004,
                    DmrsModcompConfig::MuxedCommon,
                    DmrsModcompConfig::NonMuxedCommon,
                    false},
            TestCase{
                    "SameQamBeta_DifferentDmrsBitmap_NoMerge",
                    QamOrder::Qam64,
                    QamOrder::Qam64,
                    1.0F,
                    1.0F,
                    0x0004,
                    0x080C,
                    DmrsModcompConfig::NonMuxedCommon,
                    DmrsModcompConfig::NonMuxedCommon,
                    false},
            TestCase{
                    "MergedChunkRetainsBitmap",
                    QamOrder::Qam64,
                    QamOrder::Qam64,
                    1.0F,
                    1.0F,
                    0x0804,
                    0x0804,
                    DmrsModcompConfig::NonMuxedCommon,
                    DmrsModcompConfig::NonMuxedCommon,
                    true,
                    true},
    };

    for (const auto &tc : cases) {
        SCOPED_TRACE(tc.description);

        std::vector<PrbChunk> chunks(2);
        chunks[0] = PrbChunk{
                .rb_start = 0,
                .rb_size = 50,
                .start_symbol_index = 0,
                .num_of_symbols = 14,
                .channel_type = ChannelType::Pdsch,
                .qam_order = tc.qam_a,
                .beta = tc.beta_a,
                .dmrs_sym_bitmap = tc.dmrs_bitmap_a,
                .dmrs_config = tc.config_a,
        };
        chunks[1] = PrbChunk{
                .rb_start = 50,
                .rb_size = 50,
                .start_symbol_index = 0,
                .num_of_symbols = 14,
                .channel_type = ChannelType::Pdsch,
                .qam_order = tc.qam_b,
                .beta = tc.beta_b,
                .dmrs_sym_bitmap = tc.dmrs_bitmap_b,
                .dmrs_config = tc.config_b,
        };

        const auto merge_result = sort_and_merge_prb_chunks(std::span{chunks});
        ASSERT_TRUE(merge_result.has_value()) << merge_result.error().message();
        const auto merged_count = *merge_result;

        if (tc.expected_can_merge) {
            EXPECT_EQ(merged_count, 1U) << "Expected merge into 1 chunk";
            EXPECT_EQ(chunks[0].rb_start, 0);
            EXPECT_EQ(chunks[0].rb_size, 100);

            if (tc.check_bitmap_retention) {
                EXPECT_EQ(chunks[0].dmrs_sym_bitmap, 0x0804);
                EXPECT_EQ(chunks[0].dmrs_config, DmrsModcompConfig::NonMuxedCommon);
            }
        } else {
            EXPECT_EQ(merged_count, 2U) << "Expected no merge (2 chunks)";
        }
    }
}

TEST(CplaneDlModcomp, MergePassTypes) {
    struct ExpectedBeam final {
        std::uint8_t ap_idx{};
        std::uint16_t beam_id{};
    };
    struct MergeCase final {
        std::string_view description;
        std::vector<PrbChunk> input;
        std::size_t expected_count{};
        std::uint64_t expected_port_mask{};
        std::uint16_t expected_rb_start{};
        std::uint16_t expected_rb_size{};
        std::vector<ExpectedBeam> expected_beams;
    };

    const auto make = [](std::uint64_t pm,
                         std::uint16_t start,
                         std::uint16_t size,
                         std::uint16_t mux_id = 0,
                         ChannelType channel = ChannelType::Pdsch,
                         std::uint16_t beam_id = 0) {
        PrbChunk c{
                .port_mask = pm,
                .rb_start = start,
                .rb_size = size,
                .pdsch_csi_mux_id = mux_id,
                .start_symbol_index = 0,
                .num_of_symbols = 14,
                .channel_type = channel};
        auto mask = pm;
        while (mask != 0) {
            const auto ap_idx = static_cast<std::uint8_t>(std::countr_zero(mask));
            mask &= mask - 1;
            c.beam_mapping.at(ap_idx) = beam_id;
        }
        return c;
    };

    const std::array cases = {
            MergeCase{
                    "PortMerge_IdenticalAllocations",
                    {make(0x1, 0, 100), make(0x2, 0, 100)},
                    1,
                    0x3,
                    0,
                    100,
                    {}},
            MergeCase{
                    "PortMerge_IdenticalAllocations_PreservesBeamMapping",
                    {make(0x1, 0, 100, 0, ChannelType::Pdsch, 101),
                     make(0x2, 0, 100, 0, ChannelType::Pdsch, 202)},
                    1,
                    0x3,
                    0,
                    100,
                    {{0, 101}, {1, 202}}},
            MergeCase{
                    "FreqMerge_ContiguousChunks",
                    {make(0x1, 0, 50), make(0x1, 50, 50)},
                    1,
                    0x1,
                    0,
                    100,
                    {}},
            MergeCase{
                    "PortNoMerge_MuxedPdschPairLocalPorts",
                    {make(0x1, 0, 100, 0x1234), make(0x2, 0, 100, 0x1234)},
                    2,
                    0x1,
                    0,
                    100,
                    {}},
            MergeCase{
                    "PortNoMerge_MuxedCsiRsPairLocalPorts",
                    {make(0x1, 0, 100, 0x1234, ChannelType::CsiRs),
                     make(0x2, 0, 100, 0x1234, ChannelType::CsiRs)},
                    2,
                    0x1,
                    0,
                    100,
                    {}},
            MergeCase{
                    "PortMerge_NlAbove16",
                    {make(0x1, 0, 100, 0, ChannelType::Pdsch, 11),
                     // NOLINTBEGIN(hicpp-signed-bitwise) - operand is explicitly uint64_t; the
                     // check misfires on braced-init in template arguments
                     make(std::uint64_t{1} << 16, 0, 100, 0, ChannelType::Pdsch, 22)},
                    1,
                    0x10001,
                    0,
                    100,
                    {{0, 11}, {16, 22}}},
            // NOLINTEND(hicpp-signed-bitwise)
    };

    for (const auto &tc : cases) {
        SCOPED_TRACE(tc.description);
        auto chunks = tc.input;
        const auto merge_result = sort_and_merge_prb_chunks(std::span{chunks});
        ASSERT_TRUE(merge_result.has_value()) << merge_result.error().message();
        const auto merged = *merge_result;
        EXPECT_EQ(merged, tc.expected_count);
        EXPECT_EQ(chunks[0].port_mask, tc.expected_port_mask);
        EXPECT_EQ(chunks[0].rb_start, tc.expected_rb_start);
        EXPECT_EQ(chunks[0].rb_size, tc.expected_rb_size);
        for (const auto &expected : tc.expected_beams) {
            EXPECT_EQ(chunks[0].beam_mapping.at(expected.ap_idx), expected.beam_id);
        }
    }
}

// ============================================================================
// BFW dynamic_source_index in sort/merge keys
// ============================================================================

TEST(SortAndMergePrbChunks, BfwSourceIndexMergeKey) {
    using Bfw = PrbChunk::BfwChunkState;

    const auto none = [] { return Bfw{.dynamic_source_mode = DynamicBfwSourceMode::None}; };
    const auto scalar = [](const std::uint16_t source_index,
                           const std::uint16_t prg_size = 12,
                           const std::uint8_t bfw_iq_bitwidth = 9,
                           const std::uint16_t bfw_iq_size = 9) {
        return Bfw{
                .dynamic_source_mode = DynamicBfwSourceMode::Scalar,
                .dynamic_bfw_iq_bitwidth = bfw_iq_bitwidth,
                .dynamic_source_index = source_index,
                .dynamic_prg_size = prg_size,
                .dynamic_bfw_iq_size = bfw_iq_size};
    };
    const auto static_bfw = [](const std::uint16_t prg_size, const std::uint16_t num_prgs) {
        return Bfw{
                .dynamic_source_mode = DynamicBfwSourceMode::None,
                .static_prg_size = prg_size,
                .static_num_prgs = num_prgs};
    };
    // NOLINTBEGIN(bugprone-easily-swappable-parameters)
    auto make = [](std::uint64_t pm,
                   std::uint16_t start,
                   std::uint16_t size,
                   Bfw bfw,
                   float beta = 1.0F,
                   QamOrder qam = QamOrder::Qam64,
                   std::uint16_t mux_id = 0,
                   std::uint16_t re_mask = RE_MASK_ALL_RES) {
        PrbChunk c{};
        c.port_mask = pm;
        c.rb_start = start;
        c.rb_size = size;
        c.re_mask = re_mask;
        c.pdsch_csi_mux_id = mux_id;
        c.bfw = bfw;
        c.start_symbol_index = 0;
        c.num_of_symbols = 14;
        c.channel_type = ChannelType::Pdsch;
        c.qam_order = qam;
        c.beta = beta;
        return c;
    };
    // NOLINTEND(bugprone-easily-swappable-parameters)

    struct ExpectedPortSource final {
        std::uint8_t ap_idx{};
        std::uint16_t source_index{};
    };
    struct Case {
        std::string_view description;
        std::vector<PrbChunk> input;
        std::size_t expected_count{};
        std::uint16_t expected_rb_start{};
        std::uint16_t expected_rb_size{};
        std::uint64_t expected_port_mask{};
        DynamicBfwSourceMode expected_mode{DynamicBfwSourceMode::None};
        std::uint16_t expected_scalar_source{};
        std::vector<ExpectedPortSource> expected_port_sources;
    };

    const std::vector<Case> cases = {
            {.description = "FreqMerge_SameScalarSource",
             .input = {make(0x1, 0, 50, scalar(0)), make(0x1, 50, 50, scalar(0))},
             .expected_count = 1,
             .expected_rb_size = 100,
             .expected_port_mask = 0x1,
             .expected_mode = DynamicBfwSourceMode::Scalar,
             .expected_scalar_source = 0,
             .expected_port_sources = {}},
            {.description = "FreqMerge_NoDynamicSource",
             .input = {make(0x1, 0, 50, none()), make(0x1, 50, 50, none())},
             .expected_count = 1,
             .expected_rb_size = 100,
             .expected_port_mask = 0x1,
             .expected_mode = DynamicBfwSourceMode::None,
             .expected_port_sources = {}},
            {.description = "FreqNoMerge_DifferentScalarSource",
             .input = {make(0x1, 0, 50, scalar(0)), make(0x1, 50, 50, scalar(1))},
             .expected_count = 2,
             .expected_port_sources = {}},
            {.description = "PortMerge_SameScalarSource_BecomesPerPort",
             .input = {make(0x1, 0, 100, scalar(0)), make(0x2, 0, 100, scalar(0))},
             .expected_count = 1,
             .expected_rb_size = 100,
             .expected_port_mask = 0x3,
             .expected_mode = DynamicBfwSourceMode::PerPort,
             .expected_port_sources = {{0, 0}, {1, 0}}},
            {.description = "PortMerge_DifferentScalarSources_BecomesPerPort",
             .input = {make(0x1, 0, 100, scalar(0)), make(0x2, 0, 100, scalar(1))},
             .expected_count = 1,
             .expected_rb_size = 100,
             .expected_port_mask = 0x3,
             .expected_mode = DynamicBfwSourceMode::PerPort,
             .expected_port_sources = {{0, 0}, {1, 1}}},
            {.description = "PortNoMerge_DifferentScalarSources_IncompatibleHeader",
             .input = {make(0x1, 0, 100, scalar(0)), make(0x2, 0, 100, scalar(1, 24))},
             .expected_count = 2,
             .expected_port_sources = {}},
            {.description = "SortGroupsByScalarSource_ThenPortMerge",
             .input =
                     {make(0x1, 0, 50, scalar(0)),
                      make(0x1, 50, 50, scalar(1)),
                      make(0x2, 0, 50, scalar(0)),
                      make(0x2, 50, 50, scalar(1))},
             .expected_count = 2,
             .expected_rb_size = 50,
             .expected_port_mask = 0x3,
             .expected_mode = DynamicBfwSourceMode::PerPort,
             .expected_port_sources = {{0, 0}, {1, 0}}},
            {.description = "PortNoMerge_DynamicVsNone",
             .input = {make(0x1, 0, 100, scalar(0)), make(0x2, 0, 100, none())},
             .expected_count = 2,
             .expected_port_sources = {}},
            {.description = "PortNoMerge_DynamicVsStatic",
             .input = {make(0x1, 0, 100, scalar(0)), make(0x2, 0, 100, static_bfw(24, 4))},
             .expected_count = 2,
             .expected_port_sources = {}},
            {.description = "PortNoMerge_OverlappingPorts",
             .input = {make(0x3, 0, 100, scalar(0)), make(0x2, 0, 100, scalar(1))},
             .expected_count = 2,
             .expected_port_sources = {}},
            {.description = "FreqNoMerge_DifferentStaticPrgSize",
             .input = {make(0x1, 0, 50, static_bfw(16, 4)), make(0x1, 50, 50, static_bfw(24, 4))},
             .expected_count = 2,
             .expected_port_sources = {}},
            {.description = "PortNoMerge_DifferentStaticNumPrgs",
             .input = {make(0x1, 0, 50, static_bfw(16, 4)), make(0x2, 0, 50, static_bfw(16, 5))},
             .expected_count = 2,
             .expected_port_sources = {}},
    };

    for (const auto &tc : cases) {
        SCOPED_TRACE(tc.description);
        auto chunks = tc.input;
        const auto result = sort_and_merge_prb_chunks(std::span{chunks});

        ASSERT_TRUE(result.has_value()) << result.error().message();
        EXPECT_EQ(*result, tc.expected_count);

        if (tc.expected_rb_size == 0) {
            continue;
        }

        EXPECT_EQ(chunks[0].rb_start, tc.expected_rb_start);
        EXPECT_EQ(chunks[0].rb_size, tc.expected_rb_size);
        EXPECT_EQ(chunks[0].port_mask, tc.expected_port_mask);
        EXPECT_EQ(chunks[0].bfw.dynamic_source_mode, tc.expected_mode);
        if (tc.expected_mode == DynamicBfwSourceMode::Scalar) {
            EXPECT_EQ(chunks[0].bfw.dynamic_source_index, tc.expected_scalar_source);
        } else if (tc.expected_mode == DynamicBfwSourceMode::PerPort) {
            EXPECT_EQ(chunks[0].bfw.dynamic_source_index, 0U);
            for (const auto &expected : tc.expected_port_sources) {
                EXPECT_EQ(chunks[0].beam_mapping.at(expected.ap_idx), expected.source_index);
            }
        }
    }
}

TEST(CplaneDlModcomp, SplitChunksDontRemerge) {
    std::vector<PrbChunk> allocs;
    reserve_for_dmrs_split_test(allocs, 1);
    allocs.push_back(PrbChunk{
            .rb_start = 0,
            .rb_size = 50,
            .start_symbol_index = 0,
            .num_of_symbols = 14,
            .channel_type = ChannelType::Pdsch,
            .qam_order = QamOrder::Qam64,
            .beta = 1.0F,
            .dmrs_sym_bitmap = 0x0004,
            .dmrs_config = DmrsModcompConfig::NonMuxedCommon,
    });

    const auto split_ec = split_pdsch_chunks_by_dmrs(allocs);
    ASSERT_FALSE(split_ec) << split_ec.message();
    ASSERT_EQ(allocs.size(), 3U);

    const auto chunk0 = allocs[0];
    const auto chunk1 = allocs[1];
    const auto chunk2 = allocs[2];
    ASSERT_EQ(chunk0.channel_type, ChannelType::Pdsch);
    ASSERT_EQ(chunk1.channel_type, ChannelType::PdschDmrs);
    ASSERT_EQ(chunk2.channel_type, ChannelType::Pdsch);

    std::vector<PrbChunk> split_chunks{chunk0, chunk1, chunk2};
    const auto split_merge = sort_and_merge_prb_chunks(std::span{split_chunks});
    ASSERT_TRUE(split_merge.has_value()) << split_merge.error().message();
    EXPECT_EQ(*split_merge, 3U) << "Split chunks must not re-merge";

    // Muxed split: same channel_type but different re_mask and dmrs_config prevent merge
    std::vector<PrbChunk> allocs2;
    reserve_for_dmrs_split_test(allocs2, 1);
    allocs2.push_back(PrbChunk{
            .rb_start = 0,
            .rb_size = 50,
            .start_symbol_index = 0,
            .num_of_symbols = 14,
            .channel_type = ChannelType::Pdsch,
            .qam_order = QamOrder::Qam64,
            .beta = 1.0F,
            .dmrs_sym_bitmap = 0x0004,
            .dmrs_config = DmrsModcompConfig::MuxedCommon,
    });

    const auto muxed_ec = split_pdsch_chunks_by_dmrs(allocs2);
    ASSERT_FALSE(muxed_ec) << muxed_ec.message();
    ASSERT_EQ(allocs2.size(), 3U);

    std::vector<PrbChunk> muxed_chunks{allocs2[0], allocs2[1], allocs2[2]};
    const auto muxed_merge = sort_and_merge_prb_chunks(std::span{muxed_chunks});
    ASSERT_TRUE(muxed_merge.has_value()) << muxed_merge.error().message();
    EXPECT_EQ(*muxed_merge, 3U) << "Muxed split chunks must not re-merge";
}

TEST(CplaneDlModcomp, PdschDmrsChannelTypeSwitchCoverage) {
    EXPECT_EQ(to_flow_category(ChannelType::PdschDmrs), FlowCategory::Dl);
    EXPECT_EQ(to_flow_category(ChannelType::PdschDmrs), to_flow_category(ChannelType::Pdsch));

    const auto name = wise_enum::to_string(ChannelType::PdschDmrs);
    EXPECT_FALSE(name.empty());
}

TEST(CplaneDlModcomp, PdschModcompFieldExtraction) {
    struct TestCase final {
        std::string_view description;
        std::uint16_t rb_start{};
        std::uint16_t rb_size{};
        std::uint8_t qam_mod_order{};
        std::uint8_t num_dmrs_cdm_grps_no_data{};
        std::uint16_t dmrs_ports{};
        std::uint8_t power_control_offset{};
        std::uint8_t power_control_offset_ss{};
        CompressionMethod compression{};
        QamOrder expected_qam{};
        float expected_beta{};
        DmrsModcompConfig expected_dmrs_config{};
        std::uint8_t dig_bf_interfaces{};
        std::uint64_t expected_port_mask{};
        MimoMode mimo_mode{MimoMode::Regular};
        std::uint16_t rnti{0x1234};
    };

    static const std::array cases = {
            TestCase{
                    "64Qam_NonMuxed_Common_0dB",
                    0,
                    50,
                    6,
                    2,
                    0x0001,
                    8,
                    1,
                    CompressionMethod::ModulationCompression,
                    QamOrder::Qam64,
                    1.0F,
                    DmrsModcompConfig::NonMuxedCommon,
                    0,
                    0x0001},
            TestCase{
                    "256Qam_Muxed_NonCommon_3dB",
                    0,
                    273,
                    8,
                    1,
                    0x0100,
                    8,
                    2,
                    CompressionMethod::ModulationCompression,
                    QamOrder::Qam256,
                    1.4125F,
                    DmrsModcompConfig::MuxedNonCommon,
                    0,
                    0x0100},
            TestCase{
                    "Qpsk_Muxed_Common_Minus3dB",
                    10,
                    100,
                    2,
                    1,
                    0x0033,
                    8,
                    0,
                    CompressionMethod::ModulationCompression,
                    QamOrder::Qpsk,
                    0.7079F,
                    DmrsModcompConfig::MuxedCommon,
                    0,
                    0x0033},
            TestCase{
                    "16Qam_NonMuxedCdm3_Common_0dB",
                    0,
                    132,
                    4,
                    3,
                    0x0001,
                    8,
                    1,
                    CompressionMethod::ModulationCompression,
                    QamOrder::Qam16,
                    1.0F,
                    DmrsModcompConfig::NonMuxedCommon,
                    0,
                    0x0001},
            TestCase{
                    "NoModcomp_FieldsDefault",
                    0,
                    50,
                    6,
                    2,
                    0x0001,
                    8,
                    1,
                    CompressionMethod::None,
                    QamOrder::Qpsk,
                    1.0F,
                    DmrsModcompConfig::None,
                    0,
                    0x0001},
            TestCase{
                    "64Qam_DigBfZero_ModComp",
                    0,
                    50,
                    6,
                    2,
                    0x0001,
                    8,
                    1,
                    CompressionMethod::ModulationCompression,
                    QamOrder::Qam64,
                    1.0F,
                    DmrsModcompConfig::NonMuxedCommon,
                    0,
                    0x0001},
            TestCase{
                    "64Qam_DigBfOne_ModComp",
                    0,
                    50,
                    6,
                    2,
                    0x0001,
                    8,
                    1,
                    CompressionMethod::ModulationCompression,
                    QamOrder::Qam64,
                    1.0F,
                    DmrsModcompConfig::NonMuxedCommon,
                    1,
                    0x0001},
            // SI-RNTI should not force regular 4TR replication when mMIMO mode supplies a full
            // port mask.
            TestCase{
                    "SiRnti_Mmimo_No4trReplication",
                    0,
                    50,
                    6,
                    2,
                    0x0001,
                    8,
                    1,
                    CompressionMethod::ModulationCompression,
                    QamOrder::Qam64,
                    1.0F,
                    DmrsModcompConfig::NonMuxedCommon,
                    0,
                    0x0001,
                    MimoMode::MassiveMimo,
                    0xFFFF},
    };

    for (const auto &tc : cases) {
        SCOPED_TRACE(tc.description);

        const auto dl_buffer = create_dl_tti_request_with_pdsch(PdschPduParams{
                .rb_start = tc.rb_start,
                .rb_size = tc.rb_size,
                .num_symbols = 14,
                .rnti = tc.rnti,
                .dmrs_ports = tc.dmrs_ports,
                .dig_bf_interfaces = tc.dig_bf_interfaces,
                .qam_mod_order = tc.qam_mod_order,
                .num_dmrs_cdm_grps_no_data = tc.num_dmrs_cdm_grps_no_data,
                .dl_dmrs_sym_pos = 0x0004,
                .power_control_offset = tc.power_control_offset,
                .power_control_offset_ss = tc.power_control_offset_ss,
        });
        const auto *dl_request = assume_cast<const scf_fapi_dl_tti_req_t>(dl_buffer.data());
        const auto ul_dci_buffer = create_empty_ul_dci_request();
        const auto *ul_dci_request = assume_cast<const scf_fapi_ul_dci_t>(ul_dci_buffer.data());

        auto config = make_dl_test_config(TEST_NUM_ANTENNA_PORTS);
        config.port_mask_config.mimo_mode = tc.mimo_mode;
        config.ru_config.dl_compression_method = tc.compression;

        std::vector<PrbChunk> pdsch_chunks;
        std::vector<PrbChunk> chunks{};
        pdsch_chunks.reserve(256);
        chunks.reserve(256);
        const std::error_code ec = find_contiguous_prb_chunks_dl(
                *dl_request,
                dl_buffer.size() - sizeof(scf_fapi_body_header_t),
                *ul_dci_request,
                ul_dci_buffer.size() - sizeof(scf_fapi_body_header_t),
                config,
                SsbCase::CaseB,
                aerial::oran::SubcarrierSpacing::Scs30Khz,
                4,
                pdsch_chunks,
                chunks);

        ASSERT_FALSE(ec) << "Error: " << ec.message();
        ASSERT_GE(chunks.size(), 1U);

        // Verify modcomp fields on PDSCH data-only chunks (not PdschDmrs which has qam=Qpsk)
        for (const auto &chunk : chunks) {
            if (chunk.channel_type != ChannelType::Pdsch) {
                continue;
            }
            EXPECT_EQ(chunk.qam_order, tc.expected_qam);
            EXPECT_NEAR(chunk.beta, tc.expected_beta, 1e-3F);
        }

        // After DMRS split, find a DMRS chunk to verify dmrs_config was set
        if (tc.compression != CompressionMethod::None) {
            bool found_dmrs_chunk = false;
            for (const auto &chunk : chunks) {
                if (chunk.channel_type == ChannelType::PdschDmrs ||
                    (chunk.channel_type == ChannelType::Pdsch &&
                     chunk.dmrs_config != DmrsModcompConfig::None)) {
                    EXPECT_EQ(chunk.dmrs_config, tc.expected_dmrs_config);
                    found_dmrs_chunk = true;
                    break;
                }
            }
            EXPECT_TRUE(found_dmrs_chunk) << "No DMRS chunk found after split";
        }

        // Verify port_mask on all PDSCH chunks
        bool found_pdsch = false;
        for (const auto &chunk : chunks) {
            if (chunk.channel_type == ChannelType::Pdsch) {
                EXPECT_EQ(chunk.port_mask, tc.expected_port_mask);
                found_pdsch = true;
            }
        }
        EXPECT_TRUE(found_pdsch) << "No PDSCH chunk found";
    }
}

TEST(CplaneDlModcomp, SsbCsiRsModcompFields) {
    struct TestCase final {
        std::string_view description;
        ChannelType channel_type{};
        std::uint8_t power_param{};
        CompressionMethod compression{};
        float expected_beta{};
        SubcarrierSpacing ssb_subcarrier_spacing{SubcarrierSpacing::Scs30Khz};
        std::uint16_t ssb_offset_point_a{};
        std::uint8_t ssb_subcarrier_offset{};
    };

    static const std::array cases = {
            TestCase{
                    "Ssb_0dB", ChannelType::Ssb, 0, CompressionMethod::ModulationCompression, 1.0F},
            TestCase{
                    "Ssb_3dB",
                    ChannelType::Ssb,
                    1,
                    CompressionMethod::ModulationCompression,
                    1.4125F},
            TestCase{
                    "Ssb_3dB_UnalignedScs30",
                    ChannelType::Ssb,
                    1,
                    CompressionMethod::ModulationCompression,
                    1.4125F,
                    SubcarrierSpacing::Scs30Khz,
                    100,
                    6},
            TestCase{
                    "CsiRs_0dB",
                    ChannelType::CsiRs,
                    1,
                    CompressionMethod::ModulationCompression,
                    1.0F},
            TestCase{"Ssb_Disabled", ChannelType::Ssb, 1, CompressionMethod::None, 1.0F},
    };

    for (const auto &tc : cases) {
        SCOPED_TRACE(tc.description);

        std::vector<std::uint8_t> dl_buffer;
        switch (tc.channel_type) {
        case ChannelType::Ssb:
            dl_buffer = create_dl_tti_request_with_ssb(SsbPduParams{
                    .ssb_offset_point_a = tc.ssb_offset_point_a,
                    .ssb_subcarrier_offset = tc.ssb_subcarrier_offset,
                    .beta_pss = tc.power_param});
            break;
        case ChannelType::CsiRs:
            dl_buffer = create_dl_tti_request_with_csirs(CsiRsPduParams{
                    .row = 1,
                    .freq_domain = 1,
                    .start_rb = 0,
                    .num_of_rbs = 52,
                    .power_control_offset_ss = tc.power_param});
            break;
        default:
            FAIL() << "Unexpected channel type";
        }

        const auto *dl_request = assume_cast<const scf_fapi_dl_tti_req_t>(dl_buffer.data());
        const auto ul_dci_buffer = create_empty_ul_dci_request();
        const auto *ul_dci_request = assume_cast<const scf_fapi_ul_dci_t>(ul_dci_buffer.data());

        auto config = make_dl_test_config(TEST_NUM_ANTENNA_PORTS);
        config.ru_config.dl_compression_method = tc.compression;

        std::vector<PrbChunk> pdsch_chunks;
        std::vector<PrbChunk> chunks{};
        pdsch_chunks.reserve(256);
        chunks.reserve(256);
        const std::error_code ec = find_contiguous_prb_chunks_dl(
                *dl_request,
                dl_buffer.size() - sizeof(scf_fapi_body_header_t),
                *ul_dci_request,
                ul_dci_buffer.size() - sizeof(scf_fapi_body_header_t),
                config,
                SsbCase::CaseB,
                tc.ssb_subcarrier_spacing,
                4,
                pdsch_chunks,
                chunks);

        ASSERT_FALSE(ec) << "Error: " << ec.message();
        ASSERT_GE(chunks.size(), 1U);

        if (tc.channel_type == ChannelType::Ssb && tc.compression != CompressionMethod::None) {
            const auto is_ssb = [](const PrbChunk &chunk) {
                return chunk.channel_type == ChannelType::Ssb;
            };
            ASSERT_TRUE(std::all_of(chunks.begin(), chunks.end(), is_ssb));
            ASSERT_TRUE(std::all_of(chunks.begin(), chunks.end(), [](const PrbChunk &chunk) {
                return chunk.num_of_symbols == 1;
            }));

            EXPECT_TRUE(std::any_of(chunks.begin(), chunks.end(), [&](const PrbChunk &chunk) {
                return chunk.qam_order == QamOrder::Bpsk &&
                       std::abs(chunk.beta - tc.expected_beta) < 0.0001F;
            })) << "PSS should be BPSK and use beta_pss";

            EXPECT_TRUE(std::any_of(chunks.begin(), chunks.end(), [](const PrbChunk &chunk) {
                return chunk.qam_order == QamOrder::Bpsk && std::abs(chunk.beta - 1.0F) < 0.0001F;
            })) << "SSS should be BPSK and use beta 1.0";

            EXPECT_TRUE(std::any_of(chunks.begin(), chunks.end(), [](const PrbChunk &chunk) {
                return chunk.qam_order == QamOrder::Qpsk && std::abs(chunk.beta - 1.0F) < 0.0001F;
            })) << "PBCH/DMRS/data should be QPSK and use beta 1.0";

            if (tc.ssb_subcarrier_offset != 0) {
                EXPECT_TRUE(std::any_of(chunks.begin(), chunks.end(), [](const PrbChunk &chunk) {
                    return chunk.channel_type == ChannelType::Ssb &&
                           chunk.qam_order == QamOrder::Qpsk && chunk.rb_start == 50 &&
                           chunk.rb_size == 1 && chunk.re_mask == 0x1FF;
                })) << "PBCH symbol 1 first partial PRB should match setPrbReMask(9, 3)";

                EXPECT_TRUE(std::any_of(chunks.begin(), chunks.end(), [](const PrbChunk &chunk) {
                    return chunk.channel_type == ChannelType::Ssb &&
                           chunk.qam_order == QamOrder::Qpsk && chunk.rb_start == 70 &&
                           chunk.rb_size == 1 && chunk.re_mask == 0xE00;
                })) << "PBCH symbol 1 last partial PRB should match setPrbReMask(3, 0)";
            }
        } else if (tc.compression != CompressionMethod::None) {
            const auto &chunk = chunks[0];
            EXPECT_EQ(chunk.qam_order, QamOrder::Qpsk);
            EXPECT_NEAR(chunk.beta, tc.expected_beta, 1e-3F);
        } else {
            const auto &chunk = chunks[0];
            EXPECT_EQ(chunk.qam_order, QamOrder::Qpsk);
            EXPECT_FLOAT_EQ(chunk.beta, 1.0F);
            EXPECT_EQ(chunk.dmrs_config, DmrsModcompConfig::None);
        }
    }
}

TEST(CPlaneSlotData, ReserveFullFailsClosedOnSecondEmit) {
    aerial::oran::CPlaneSlotData slot_data{};
    slot_data.reserve(1, 1, 1);

    const std::vector<PrbChunk> chunks{
            PrbChunk{
                    .port_mask = 0x1,
                    .rb_start = 0,
                    .rb_size = 50,
                    .re_mask = RE_MASK_ALL_RES,
                    .start_symbol_index = 0,
                    .num_of_symbols = 1,
                    .channel_type = ChannelType::Pdsch,
            },
            PrbChunk{
                    .port_mask = 0x1,
                    .rb_start = 0,
                    .rb_size = 50,
                    .re_mask = RE_MASK_ALL_RES,
                    .start_symbol_index = 7,
                    .num_of_symbols = 1,
                    .channel_type = ChannelType::Pdsch,
            },
    };

    auto config = make_dl_test_config(TEST_NUM_ANTENNA_PORTS);
    config.direction = DIRECTION_DOWNLINK;
    const aerial::oran::OranSlotTiming timing{};
    aerial::oran::SectionIdState section_ids{};
    const auto ec = aerial::oran::convert_prb_chunks_to_cplane(
            chunks, timing, config, aerial::oran::PrachConfig{}, section_ids, slot_data);
    EXPECT_EQ(ec, aerial::oran::OranErrc::InsufficientBuffers);
}

} // namespace
// NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

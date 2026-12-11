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

/**
 * @file test_srs_pdu_checks.cpp
 * @brief Range checks shared by the SrsPduParser and legacy update_cell_command SRS paths.
 */

#include <cstdint>
#include <string>

#include <gtest/gtest.h>

#include "scf_5g_fapi.h"
#include "scf_5g_fapi_srs_pdu_checks.hpp"

namespace {

using scf_5g_fapi::SrsPduFieldError;

// SCF FAPI 10.04 §5.2.6.2.6: nrOfAntennaPorts, nrOfSymbols, repetitionFactor and combSize are
// each an index 0..2.
constexpr std::uint8_t FIRST_BAD_FAPI_INDEX = 3;
// 3GPP TS 38.211 Table 6.4.1.4.3-1: C_SRS 0..63, B_SRS 0..3.
constexpr std::uint8_t FIRST_BAD_CONFIG_INDEX = 64;
constexpr std::uint8_t FIRST_BAD_BANDWIDTH_INDEX = 4;
// nrOfSymbols index -> symbol count: 0 -> 1, 1 -> 2, 2 -> 4.
constexpr std::uint8_t ONE_SYMBOL = 0;
constexpr std::uint8_t TWO_SYMBOLS = 1;
constexpr std::uint8_t FOUR_SYMBOLS = 2;
// resourceType: 0 aperiodic, 1 semi-persistent, 2 periodic.
constexpr std::uint8_t APERIODIC = 0;
constexpr std::uint8_t SEMI_PERSISTENT = 1;
constexpr std::uint8_t PERIODIC = 2;

[[nodiscard]] scf_fapi_srs_pdu_t make_valid_srs_pdu() noexcept
{
    scf_fapi_srs_pdu_t pdu{};
    pdu.num_ant_ports = 1u;
    pdu.num_symbols = ONE_SYMBOL;
    pdu.num_repetitions = 0u;
    pdu.time_start_position = 13u;
    pdu.config_index = 63u;
    pdu.bandwidth_index = 3u;
    pdu.comb_size = 2u;
    pdu.resource_type = PERIODIC;
    pdu.t_srs = 10u;
    return pdu;
}

TEST(SrsPduChecks, AcceptsEveryFieldAtItsLargestValidValue)
{
    const auto pdu = make_valid_srs_pdu();
    EXPECT_TRUE(scf_5g_fapi::check_srs_pdu_index_fields(pdu).has_value());
    EXPECT_TRUE(scf_5g_fapi::check_srs_pdu_period(pdu).has_value());
}

struct IndexFieldCase {
    const char* name;
    void (*corrupt)(scf_fapi_srs_pdu_t&);
    SrsPduFieldError expected;
};

class SrsPduIndexField : public ::testing::TestWithParam<IndexFieldCase> {};

TEST_P(SrsPduIndexField, RejectsFirstOutOfRangeValue)
{
    auto pdu = make_valid_srs_pdu();
    GetParam().corrupt(pdu);

    const auto result = scf_5g_fapi::check_srs_pdu_index_fields(pdu);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error(), GetParam().expected);
}

INSTANTIATE_TEST_SUITE_P(
    Fields, SrsPduIndexField,
    ::testing::Values(
        IndexFieldCase{"num_ant_ports", [](scf_fapi_srs_pdu_t& p) { p.num_ant_ports = FIRST_BAD_FAPI_INDEX; },
                       SrsPduFieldError::NumAntPorts},
        IndexFieldCase{"num_symbols", [](scf_fapi_srs_pdu_t& p) { p.num_symbols = FIRST_BAD_FAPI_INDEX; },
                       SrsPduFieldError::NumSymbols},
        IndexFieldCase{"num_repetitions", [](scf_fapi_srs_pdu_t& p) { p.num_repetitions = FIRST_BAD_FAPI_INDEX; },
                       SrsPduFieldError::NumRepetitions},
        IndexFieldCase{"comb_size", [](scf_fapi_srs_pdu_t& p) { p.comb_size = FIRST_BAD_FAPI_INDEX; },
                       SrsPduFieldError::CombSize},
        IndexFieldCase{"config_index", [](scf_fapi_srs_pdu_t& p) { p.config_index = FIRST_BAD_CONFIG_INDEX; },
                       SrsPduFieldError::ConfigIndex},
        IndexFieldCase{"bandwidth_index", [](scf_fapi_srs_pdu_t& p) { p.bandwidth_index = FIRST_BAD_BANDWIDTH_INDEX; },
                       SrsPduFieldError::BandwidthIndex},
        IndexFieldCase{"num_symbols_0xff", [](scf_fapi_srs_pdu_t& p) { p.num_symbols = 0xFFu; },
                       SrsPduFieldError::NumSymbols}),
    [](const ::testing::TestParamInfo<IndexFieldCase>& info) { return std::string{info.param.name}; });

struct SymbolWindowCase {
    const char* name;
    std::uint8_t time_start_position;
    std::uint8_t num_symbols;
    bool accepted;
};

class SrsPduSymbolWindow : public ::testing::TestWithParam<SymbolWindowCase> {};

TEST_P(SrsPduSymbolWindow, AcceptsOnlyWindowsInsideTheSlot)
{
    auto pdu = make_valid_srs_pdu();
    pdu.time_start_position = GetParam().time_start_position;
    pdu.num_symbols = GetParam().num_symbols;

    const auto result = scf_5g_fapi::check_srs_pdu_index_fields(pdu);
    EXPECT_EQ(result.has_value(), GetParam().accepted);
    if (!GetParam().accepted)
    {
        ASSERT_FALSE(result.has_value());
        EXPECT_EQ(result.error(), SrsPduFieldError::SymbolWindow);
    }
}

// A slot has symbols 0..13; the window [l0, l0 + N) must end at or before 14.
INSTANTIATE_TEST_SUITE_P(
    Windows, SrsPduSymbolWindow,
    ::testing::Values(SymbolWindowCase{"start13_one_symbol_ends_at_14", 13u, ONE_SYMBOL, true},
                      SymbolWindowCase{"start13_two_symbols_ends_at_15", 13u, TWO_SYMBOLS, false},
                      SymbolWindowCase{"start12_two_symbols_ends_at_14", 12u, TWO_SYMBOLS, true},
                      SymbolWindowCase{"start10_four_symbols_ends_at_14", 10u, FOUR_SYMBOLS, true},
                      SymbolWindowCase{"start11_four_symbols_ends_at_15", 11u, FOUR_SYMBOLS, false},
                      SymbolWindowCase{"start255_one_symbol", 255u, ONE_SYMBOL, false}),
    [](const ::testing::TestParamInfo<SymbolWindowCase>& info) { return std::string{info.param.name}; });

struct PeriodCase {
    const char* name;
    std::uint8_t resource_type;
    std::uint16_t t_srs;
    bool accepted;
};

class SrsPduPeriod : public ::testing::TestWithParam<PeriodCase> {};

TEST_P(SrsPduPeriod, RejectsZeroPeriodOnlyWhereItIsUsed)
{
    auto pdu = make_valid_srs_pdu();
    pdu.resource_type = GetParam().resource_type;
    pdu.t_srs = GetParam().t_srs;

    const auto result = scf_5g_fapi::check_srs_pdu_period(pdu);
    EXPECT_EQ(result.has_value(), GetParam().accepted);
    if (!GetParam().accepted)
    {
        ASSERT_FALSE(result.has_value());
        EXPECT_EQ(result.error(), SrsPduFieldError::ZeroPeriod);
    }
}

INSTANTIATE_TEST_SUITE_P(
    ResourceTypes, SrsPduPeriod,
    ::testing::Values(PeriodCase{"aperiodic_zero_period", APERIODIC, 0u, true},
                      PeriodCase{"semi_persistent_zero_period", SEMI_PERSISTENT, 0u, false},
                      PeriodCase{"periodic_zero_period", PERIODIC, 0u, false},
                      PeriodCase{"periodic_period_1", PERIODIC, 1u, true}),
    [](const ::testing::TestParamInfo<PeriodCase>& info) { return std::string{info.param.name}; });

} // namespace

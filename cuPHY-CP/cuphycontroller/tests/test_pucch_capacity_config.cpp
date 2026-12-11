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

#include <gtest/gtest.h>
#include "slot_command/pucch_capacity_config.hpp"

namespace
{
class StringParser final : public yaml::parser
{
public:
    explicit StringParser(const std::string& text)
    {
        yaml_parser_set_input_string(parser_addr(),
            reinterpret_cast<const unsigned char*>(text.data()), text.size());
    }
};

auto parse_overrides(const std::string& text)
{
    StringParser parser(text);
    auto doc = parser.next_document();
    return slot_command_api::read_pucch_capacity_overrides(doc.root());
}
}

TEST(PucchCapacityConfig, MissingKeysUseCellCountDefaults)
{
    const auto result = parse_overrides("{}\n");
    ASSERT_TRUE(result.has_value());
    const auto single = result->resolve(1);
    EXPECT_EQ(single.nMaxF0UciGrps, 30);
    EXPECT_EQ(single.nMaxF1UciGrps, 24);
    EXPECT_EQ(single.nMaxF2Ucis, 48);
    EXPECT_EQ(single.nMaxF3Ucis, 42);
    EXPECT_EQ(single.nMaxF4Ucis, 48);
    const auto twenty = result->resolve(20);
    EXPECT_EQ(twenty.nMaxF0UciGrps, 200);
    EXPECT_EQ(twenty.nMaxF1UciGrps, 480);
    EXPECT_EQ(twenty.nMaxF2Ucis, 960);
    EXPECT_EQ(twenty.nMaxF3Ucis, 480);
}

TEST(PucchCapacityConfig, PartialOverridesPreserveZeroAndExplicitTotals)
{
    const auto result = parse_overrides("pucch_max_f0_uci_grps: 0\npucch_max_f1_uci_grps: 7\npucch_max_f3_ucis: 1000\n");
    ASSERT_TRUE(result.has_value());
    const auto cap = result->resolve(20);
    EXPECT_EQ(cap.nMaxF0UciGrps, 0);
    EXPECT_EQ(cap.nMaxF1UciGrps, 7);
    EXPECT_EQ(cap.nMaxF2Ucis, 960);
    EXPECT_EQ(cap.nMaxF3Ucis, 1000);
    EXPECT_EQ(cap.nMaxF4Ucis, 960);
}

TEST(PucchCapacityConfig, EveryOverrideIsValidated)
{
    for (const auto* key : {"pucch_max_f0_uci_grps", "pucch_max_f1_uci_grps",
                            "pucch_max_f2_ucis", "pucch_max_f3_ucis", "pucch_max_f4_ucis"})
    {
        for (const auto* value : {"1457", "12junk"})
        {
            const std::string text = std::string(key) + ": " + value + "\n";
            const auto result = parse_overrides(text);
            EXPECT_FALSE(result.has_value()) << text;
            if (!result) EXPECT_NE(result.error().find(key), std::string::npos);
        }
    }
}

TEST(PucchCapacityConfig, DefaultsClampBeforeNarrowing)
{
    const auto cap = slot_command_api::default_pucch_capacity(UINT32_MAX);
    EXPECT_EQ(cap.nMaxF0UciGrps, slot_command_api::MAX_PUCCH_CONFIGURED_CAPACITY);
    EXPECT_EQ(cap.nMaxF1UciGrps, slot_command_api::MAX_PUCCH_CONFIGURED_CAPACITY);
    EXPECT_EQ(cap.nMaxF2Ucis, slot_command_api::MAX_PUCCH_CONFIGURED_CAPACITY);
    EXPECT_EQ(cap.nMaxF3Ucis, slot_command_api::MAX_PUCCH_CONFIGURED_CAPACITY);
    EXPECT_EQ(cap.nMaxF4Ucis, slot_command_api::MAX_PUCCH_CONFIGURED_CAPACITY);
}

TEST(PucchCapacityConfig, SmallCellPeaksTransitionToAggregateBudgets)
{
    const auto two = slot_command_api::default_pucch_capacity(2);
    EXPECT_EQ(two.nMaxF0UciGrps, 30);
    EXPECT_EQ(two.nMaxF3Ucis, 48);
    const auto four = slot_command_api::default_pucch_capacity(4);
    EXPECT_EQ(four.nMaxF0UciGrps, 40);
    EXPECT_EQ(four.nMaxF3Ucis, 96);
}

TEST(PucchCapacityConfig, AcceptsCapacityBoundaryAndOptionalF4)
{
    const auto result = parse_overrides("pucch_max_f0_uci_grps: 1456\npucch_max_f1_uci_grps: 0x5b0\npucch_max_f4_ucis: 0\n");
    ASSERT_TRUE(result.has_value());
    const auto cap = result->resolve(1);
    EXPECT_EQ(cap.nMaxF0UciGrps, slot_command_api::MAX_PUCCH_CONFIGURED_CAPACITY);
    EXPECT_EQ(cap.nMaxF1UciGrps, slot_command_api::MAX_PUCCH_CONFIGURED_CAPACITY);
    EXPECT_EQ(cap.nMaxF4Ucis, 0);
}

TEST(PucchCapacityConfig, ResolvedCapacitySizesSlotCommandStorage)
{
    const auto result = parse_overrides("pucch_max_f1_uci_grps: 2\npucch_max_f3_ucis: 5\n");
    ASSERT_TRUE(result.has_value());
    slot_command_api::slot_command_layout layout{};
    layout.max_cells = 1;
    layout.pucch.capacity = result->resolve(1);
    const slot_command_api::slot_command command(layout);
    EXPECT_EQ(command.cell_groups.pucch->params[1].size(), 2U * CUPHY_PUCCH_F1_MAX_UCI_PER_GRP);
    EXPECT_EQ(command.cell_groups.pucch->params[3].size(), 5U);
}

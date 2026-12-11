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

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wold-style-cast"
#pragma GCC diagnostic ignored "-Wpedantic"
#pragma GCC diagnostic ignored "-Wshadow"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#pragma GCC diagnostic ignored "-Wreorder"
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wcast-align"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wclass-memaccess"
#pragma GCC diagnostic ignored "-Wuseless-cast"
#include "slot_command/slot_command.hpp"
#pragma GCC diagnostic pop

namespace {

TEST(PucchCapacity, AcceptsUniformLimitWithoutDerivedOverflow)
{
    const slot_command_api::pucch_capacity capacity{
        slot_command_api::MAX_PUCCH_CONFIGURED_CAPACITY,
        slot_command_api::MAX_PUCCH_CONFIGURED_CAPACITY,
        slot_command_api::MAX_PUCCH_CONFIGURED_CAPACITY,
        slot_command_api::MAX_PUCCH_CONFIGURED_CAPACITY,
        slot_command_api::MAX_PUCCH_CONFIGURED_CAPACITY};

    EXPECT_TRUE(slot_command_api::is_valid_pucch_capacity(capacity));
    EXPECT_EQ(slot_command_api::detail::pucch_uci_capacity(1, capacity),
              static_cast<std::size_t>(slot_command_api::MAX_PUCCH_CONFIGURED_CAPACITY)
                  * CUPHY_PUCCH_F1_MAX_UCI_PER_GRP);
}

TEST(PucchCapacity, RejectsValueAboveUniformLimitForEveryFormat)
{
    const auto above_limit = static_cast<uint16_t>(slot_command_api::MAX_PUCCH_CONFIGURED_CAPACITY + 1U);
    const std::array capacities{
        slot_command_api::pucch_capacity{above_limit, 0, 0, 0, 0},
        slot_command_api::pucch_capacity{0, above_limit, 0, 0, 0},
        slot_command_api::pucch_capacity{0, 0, above_limit, 0, 0},
        slot_command_api::pucch_capacity{0, 0, 0, above_limit, 0},
        slot_command_api::pucch_capacity{0, 0, 0, 0, above_limit}};

    for (const auto& capacity : capacities)
    {
        EXPECT_FALSE(slot_command_api::is_valid_pucch_capacity(capacity));
    }
}

} // namespace

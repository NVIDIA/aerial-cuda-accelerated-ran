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
 * @file test_beam_list_checks.cpp
 * @brief Capacity check guarding appends to the fixed prb_info beam list.
 */

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

#include <gtest/gtest.h>

#include "scf_5g_fapi_beam_list_checks.hpp"

namespace {

using scf_5g_fapi::beam_list_has_room;

constexpr std::size_t CAPACITY = slot_command_api::MAX_BEAMS;
// copy_pm_idx_and_beam_idx caps: MAX_NUM_PRGS = 10, MAX_NUM_DIGBFI = 32.
constexpr std::uint32_t MAX_PRGS = 10;
constexpr std::uint32_t MAX_DIGBFI = 32;

static_assert(beam_list_has_room(0, 1, 1));
static_assert(!beam_list_has_room(0, MAX_PRGS, MAX_DIGBFI));

struct RoomCase {
    const char*   name;
    std::size_t   array_size;
    std::uint32_t num_prgs;
    std::uint32_t dig_bf_interfaces;
    bool          fits;
};

class BeamListHasRoom : public ::testing::TestWithParam<RoomCase> {};

TEST_P(BeamListHasRoom, AcceptsOnlyAppendsWithinCapacity)
{
    const auto& c = GetParam();
    EXPECT_EQ(beam_list_has_room(c.array_size, c.num_prgs, c.dig_bf_interfaces), c.fits);
}

INSTANTIATE_TEST_SUITE_P(
    Cases, BeamListHasRoom,
    ::testing::Values(
        RoomCase{"empty_list_fills_exactly", 0, 2, MAX_DIGBFI, true},
        RoomCase{"empty_list_one_over", 0, 5, 13, false},
        RoomCase{"scanner_case_10_prgs_32_interfaces", 0, MAX_PRGS, MAX_DIGBFI, false},
        RoomCase{"partly_full_fits_exactly", CAPACITY - 4, 1, 4, true},
        RoomCase{"partly_full_one_over", CAPACITY - 4, 1, 5, false},
        RoomCase{"full_list_rejects_one_more", CAPACITY, 1, 1, false},
        RoomCase{"oversized_list_rejected", CAPACITY + 1, 1, 1, false},
        RoomCase{"product_does_not_wrap", 0, std::numeric_limits<std::uint32_t>::max(),
                 std::numeric_limits<std::uint32_t>::max(), false}),
    [](const ::testing::TestParamInfo<RoomCase>& info) { return std::string{info.param.name}; });

} // namespace

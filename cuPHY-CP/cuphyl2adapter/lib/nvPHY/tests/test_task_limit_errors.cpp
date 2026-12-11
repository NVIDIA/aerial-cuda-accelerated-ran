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

#include "nv_phy_limit_errors.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>

namespace {

#ifdef ENABLE_L2_SLT_RSP

// Small cell count keeps the test cheap; production uses MAX_CELLS_PER_SLOT.
constexpr std::size_t kNumCells = 4;

using TaskLimitErrors = nv::TaskLimitErrors<kNumCells>;

// SSB blocks per cell in one SSB slot of pattern 59c. Two slots' worth (4) exceeds
// the per-slot limit of 3 if both slots count into the same counters.
constexpr std::uint8_t kSsbPerSlot = 2;

TEST(TaskLimitErrors, DefaultIsZero)
{
    TaskLimitErrors errors;

    for (std::size_t cell = 0; cell < kNumCells; ++cell)
    {
        EXPECT_EQ(errors.cell(cell).ssb_pbch_errors.parsed, 0u) << "cell " << cell;
        EXPECT_EQ(errors.cell(cell).ssb_pbch_errors.errors, 0u) << "cell " << cell;
        EXPECT_EQ(errors.cell(cell).srs_errors.parsed, 0u) << "cell " << cell;
        EXPECT_EQ(errors.cell(cell).srs_errors.errors, 0u) << "cell " << cell;
    }
    EXPECT_EQ(errors.group().pucch_errors.pf1_parsed, 0u);
}

TEST(TaskLimitErrors, CellsAreIndependent)
{
    TaskLimitErrors errors;

    errors.cell(0).ssb_pbch_errors.parsed = kSsbPerSlot;

    EXPECT_EQ(errors.cell(0).ssb_pbch_errors.parsed, kSsbPerSlot);
    EXPECT_EQ(errors.cell(1).ssb_pbch_errors.parsed, 0u);
}

// Regression for the store-replay race: each slot's channel task counts into its
// own instance, so the next slot starts at zero whatever the previous slot counted.
TEST(TaskLimitErrors, EachTaskStartsFromZero)
{
    TaskLimitErrors slot_n_task;
    slot_n_task.cell(0).ssb_pbch_errors.parsed = kSsbPerSlot;

    TaskLimitErrors slot_n_plus_1_task;

    EXPECT_EQ(slot_n_plus_1_task.cell(0).ssb_pbch_errors.parsed, 0u);
}

// Guards the memory budget: a task carries only the per-cell counters the
// channel parsers update, not the PDSCH/PDCCH error contexts of the legacy path.
TEST(TaskLimitErrors, PerCellCountersStaySmall)
{
    EXPECT_EQ(sizeof(nv::task_cell_limit_error_t),
              sizeof(nv::ssb_pbch_limit_error_t) + sizeof(nv::srs_limit_error_t));
}

#else

TEST(TaskLimitErrors, RequiresSlotResponse)
{
    GTEST_SKIP() << "L1 limit accounting requires ENABLE_L2_SLT_RSP";
}

#endif

} // namespace

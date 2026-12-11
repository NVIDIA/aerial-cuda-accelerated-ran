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

#include <array>

#include <gtest/gtest.h>

#include "slot_cell_membership.hpp"

namespace {

/// Stand-in for Cell: only the pointer identity matters to the decision.
struct FakeCell final
{
    int id{};
};

// STOP lands after the slot's early C-plane map was built with the cell in it: the cell is
// inactive now but owns a map entry, so it finishes the slot. A stopped cell outside the map,
// or any inactive cell on the non-early path, is skipped as before; an active cell always runs.
TEST(CellRunsThisSlot, StoppedCellFinishesItsEarlyMappedSlot)
{
    std::array<FakeCell, 3> cells{{{0}, {1}, {2}}};
    const std::array<FakeCell*, 2> early_map{&cells[0], &cells[1]};

    EXPECT_TRUE(nv::cellRunsThisSlot(true, true, early_map, &cells[0]));
    EXPECT_TRUE(nv::cellRunsThisSlot(true, true, early_map, &cells[2]));
    EXPECT_TRUE(nv::cellRunsThisSlot(false, true, early_map, &cells[1]));  // stopped mid-slot, mapped
    EXPECT_FALSE(nv::cellRunsThisSlot(false, true, early_map, &cells[2])); // stopped, not mapped
    EXPECT_FALSE(nv::cellRunsThisSlot(false, false, early_map, &cells[1])); // non-early path
    EXPECT_TRUE(nv::cellRunsThisSlot(true, false, early_map, &cells[1]));
}

} // namespace

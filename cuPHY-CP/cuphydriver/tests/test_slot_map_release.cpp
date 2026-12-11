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

#include "slot_map_release.hpp"

namespace {

/// Records the calls SlotMapDl::release would make on a real aggregator, which
/// cannot be constructed here because it needs a device.
class FakeAggr final
{
public:
    int cleanups{0}; //!< Times cleanup() was called.
    int releases{0}; //!< Times release() was called.

    void cleanup() noexcept { ++cleanups; }
    void release() noexcept { ++releases; }
};

// The slot shape that makes this predicate necessary: beamforming weights and no
// downlink cells. The cell list is empty and nothing is attached, and reporting
// that would put a warning in the log every time a routine slot arrives.
TEST(AnyAttached, FalseWhenNoneAttached)
{
    FakeAggr* none = nullptr;

    EXPECT_FALSE(nv::anyAttached(none, none, none, none, none));
}

TEST(AnyAttached, TrueWhenOneIsAttached)
{
    FakeAggr  aggr{};
    FakeAggr* attached = &aggr;
    FakeAggr* none     = nullptr;

    EXPECT_TRUE(nv::anyAttached(none, none, attached, none, none));
}

// The case the release path used to miss: an aggregator attached to a slot map
// whose cell list is already empty. Nothing about the release depends on the
// cell count any more, which is the point.
TEST(ReleaseAttached, ReleasesAndClearsThePointer)
{
    FakeAggr  aggr{};
    FakeAggr* ptr = &aggr;

    nv::releaseAttached(ptr);

    EXPECT_EQ(aggr.cleanups, 1);
    EXPECT_EQ(aggr.releases, 1);
    EXPECT_EQ(ptr, nullptr);
}

TEST(ReleaseAttached, NullIsNoOp)
{
    FakeAggr* ptr = nullptr;

    nv::releaseAttached(ptr);

    EXPECT_EQ(ptr, nullptr);
}

// Nulling the pointer is what makes the overlap between this release and the one
// in cuphydriver_api's error path harmless.
TEST(ReleaseAttached, SecondCallIsNoOp)
{
    FakeAggr  aggr{};
    FakeAggr* ptr = &aggr;

    nv::releaseAttached(ptr);
    nv::releaseAttached(ptr);

    EXPECT_EQ(aggr.cleanups, 1);
    EXPECT_EQ(aggr.releases, 1);
}

/// Mirrors the two printTimesOnce call sites in SlotMapDl::release: once when the
/// slot carried cells, once more when a beamforming-weights aggregator is
/// attached. Either condition can hold without the other, and the dump must run
/// exactly once when either does.
[[nodiscard]] int printCountFor(bool cells_present, bool dlbfw_attached)
{
    int  prints  = 0;
    bool printed = false;
    auto print   = [&prints] { ++prints; };

    if(cells_present)
    {
        nv::printTimesOnce(printed, print);
    }
    if(dlbfw_attached)
    {
        nv::printTimesOnce(printed, print);
    }
    return prints;
}

TEST(PrintTimesOnce, PrintsOnceWithCellsAndBeamformingWeights)
{
    EXPECT_EQ(printCountFor(/*cells_present=*/true, /*dlbfw_attached=*/true), 1);
}

TEST(PrintTimesOnce, PrintsOnceWithCellsAlone)
{
    EXPECT_EQ(printCountFor(/*cells_present=*/true, /*dlbfw_attached=*/false), 1);
}

TEST(PrintTimesOnce, PrintsOnceWithBeamformingWeightsAlone)
{
    EXPECT_EQ(printCountFor(/*cells_present=*/false, /*dlbfw_attached=*/true), 1);
}

TEST(PrintTimesOnce, DoesNotPrintWhenNeitherApplies)
{
    EXPECT_EQ(printCountFor(/*cells_present=*/false, /*dlbfw_attached=*/false), 0);
}

} // namespace

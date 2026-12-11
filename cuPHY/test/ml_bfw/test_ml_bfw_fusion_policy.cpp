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

#include "fusion_defaults.h"
#include "device_policy.h"
#include "l2_cache_policy.h"
#include "ml_bfw_graph_selection.h"

#include <gtest/gtest.h>

#include <utility>
#include <array>
#include <iterator>

namespace {
using ml_bfw_phase0::Policy;
using ml_bfw_phase0::planFor;
using ml_bfw_fusion::parseSampleSchedule;

TEST(MlBfwDevicePolicy, QualificationDoesNotGuessMissingOrDifferentHardware)
{
    using namespace ml_bfw::device_policy;
    EXPECT_TRUE(qualify(kRtxPro4500Blackwell).fusionQualified);
    for (const Properties device : {Properties{9, 0, 132}, Properties{12, 0, 80},
                                    Properties{12, 1, 82}, Properties{12, 0, 0},
                                    Properties{12, 0, -1}, Properties{}})
    {
        const auto policy = qualify(device);
        EXPECT_FALSE(policy.fusionQualified);
        EXPECT_EQ(policy.device.smCount, device.smCount);
        EXPECT_STREQ(fusionReason(policy, true), "gpu_not_qualified");
    }
    const auto policy = qualify(kRtxPro4500Blackwell);
    EXPECT_STREQ(fusionReason(policy, false), "disabled_by_configuration");
    EXPECT_STREQ(fusionReason(policy, true, false), "precision_override");
    EXPECT_STREQ(fusionReason(policy, true), "eligible");
}

TEST(MlBfwDevicePolicy, OneCellReconstructionRejectsLargerModelsAndPartialWindows)
{
    using namespace ml_bfw::device_policy;
    const auto policy = qualify(kRtxPro4500Blackwell);
    EXPECT_TRUE(singleCellWindow(policy, 136, 0, 136, 136));
    EXPECT_FALSE(singleCellWindow(policy, 408, 0, 136, 136));
    EXPECT_FALSE(singleCellWindow(policy, 136, 1, 136, 136));
    EXPECT_FALSE(singleCellWindow(policy, 136, 0, 135, 135));
    EXPECT_FALSE(singleCellWindow(policy, 136, 0, 136, 68));
    EXPECT_FALSE(singleCellWindow(qualify({9, 0, 132}), 136, 0, 136, 136));
}

struct L2WindowCase final
{
    std::size_t channel{};
    std::size_t reserved{};
    std::size_t maximum{};
    std::size_t expected{};
};

class MlBfwL2Window : public ::testing::TestWithParam<L2WindowCase> {};

TEST_P(MlBfwL2Window, FitsCallerReservationAndDeviceWindow)
{
    const auto& test{GetParam()};
    EXPECT_EQ(ml_bfw::cache_policy::windowBytes(test.channel, test.reserved, test.maximum),
              test.expected);
}

// Byte-sized examples independently cover each bound, disabled hints and ties.
INSTANTIATE_TEST_SUITE_P(Bounds, MlBfwL2Window, ::testing::Values(
    L2WindowCase{.channel = 0, .reserved = 256, .maximum = 512, .expected = 0},
    L2WindowCase{.channel = 128, .reserved = 0, .maximum = 512, .expected = 0},
    L2WindowCase{.channel = 128, .reserved = 256, .maximum = 0, .expected = 0},
    L2WindowCase{.channel = 128, .reserved = 256, .maximum = 512, .expected = 128},
    L2WindowCase{.channel = 512, .reserved = 128, .maximum = 256, .expected = 128},
    L2WindowCase{.channel = 512, .reserved = 256, .maximum = 128, .expected = 128},
    L2WindowCase{.channel = 256, .reserved = 256, .maximum = 256, .expected = 256}));

TEST(MlBfwFusionPolicy, FusionRequestsPreserveExplicitOverrides) {
    EXPECT_TRUE(ml_bfw_fusion::enabledByDefault(nullptr));
    EXPECT_TRUE(ml_bfw_fusion::enabledByDefault("1"));
    for(const auto* value : {"0", "", "true", "01", "10", "1 "}) {
        EXPECT_FALSE(ml_bfw_fusion::enabledByDefault(value));
    }
}

TEST(MlBfwFusionPolicy, DefaultsKeepBaselineScheduling) {
    Policy policy;
    ASSERT_TRUE(parseSampleSchedule(nullptr, nullptr, nullptr, policy, nullptr));
    EXPECT_EQ(std::distance(policy.map.begin(), policy.map.end()), 0);
    for(int capacity : {136, 408, 812, 137, 411, 822}) {
        for(const auto& canvas : {std::pair{8, 2}, std::pair{16, 2},
                                  std::pair{4, 4}, std::pair{8, 4}}) {
            const auto plan = planFor(policy, capacity, canvas.first, canvas.second);
            EXPECT_EQ(plan.subsets, 1);
            EXPECT_EQ(plan.count[0], capacity);
        }
    }
}

TEST(MlBfwFusionPolicy, ExplicitCanvasPartitionsAndStagger) {
    Policy p;
    ASSERT_TRUE(parseSampleSchedule(nullptr, nullptr, nullptr, p,
        "16x2:411=pair-balanced@rzf;16x2:822=triple-256@gram;"
        "4x4:822=triple-256@gram;8x4:411=pair-247@gram;8x4:822=pair-330@gram"));
    EXPECT_EQ(std::distance(p.map.begin(), p.map.end()), 5);
    struct Expected {
        int ue; //!< Canvas UE extent.
        int rank; //!< Padded slots per UE.
        int capacity; //!< Whole-model sample capacity.
        int subsets; //!< Expected number of independent subsets.
        int counts[3]; //!< Expected sample counts, including zero unused entries.
        bool afterRzf; //!< Expected follower launch after rZF rather than Gram.
    };
    const Expected cases[] = {
        {16, 2, 137, 1, {137, 0, 0}, false},
        {16, 2, 411, 2, {205, 206, 0}, true},
        {16, 2, 822, 3, {256, 283, 283}, false},
        {4, 4, 137, 1, {137, 0, 0}, false},
        {4, 4, 411, 1, {411, 0, 0}, true},
        {4, 4, 822, 3, {256, 283, 283}, false},
        {8, 4, 137, 1, {137, 0, 0}, false},
        {8, 4, 411, 2, {247, 164, 0}, false},
        {8, 4, 822, 2, {330, 492, 0}, false},
    };
    for(const auto& expected : cases) {
        const auto actual = planFor(p, expected.capacity, expected.ue, expected.rank);
        EXPECT_EQ(actual.subsets, expected.subsets);
        EXPECT_EQ(actual.afterRzf, expected.afterRzf);
        int origin = 0;
        for(int i = 0; i < 3; ++i) {
            EXPECT_EQ(actual.count[i], expected.counts[i]);
            EXPECT_EQ(actual.origin(i), origin);
            origin += expected.counts[i];
        }
        EXPECT_EQ(origin, expected.capacity);
    }
    // Legacy 8x2 scheduling belongs to its existing caller, not this extra map.
    for(int capacity : {137, 411, 822}) {
        EXPECT_EQ(planFor(p, capacity, 8, 2).subsets, 1);
    }
    EXPECT_EQ(planFor(p, 512, 16, 2).subsets, 1);
}

TEST(MlBfwFusionPolicy, AnyExplicitFieldSuppressesDefaults) {
    const char* overrides[][4] = {
        {"off", nullptr, nullptr, nullptr},
        {nullptr, "all", nullptr, nullptr},
        {nullptr, nullptr, "auto", nullptr},
        {nullptr, nullptr, nullptr, "16x2:411=off@auto"},
    };
    for(const auto& values : overrides) {
        Policy p;
        ASSERT_TRUE(parseSampleSchedule(values[0], values[1], values[2], p, values[3]));
        EXPECT_EQ(planFor(p, 411, 16, 2).subsets, 1);
        EXPECT_EQ(planFor(p, 822, 8, 4).subsets, 1);
    }
    Policy p;
    ASSERT_TRUE(parseSampleSchedule("pair-balanced", "4x4", "rzf", p, nullptr));
    EXPECT_EQ(planFor(p, 411, 4, 4).count[0], 205);
    EXPECT_EQ(planFor(p, 411, 16, 2).subsets, 1);
    EXPECT_TRUE(planFor(p, 411, 4, 4).afterRzf);
}

TEST(MlBfwFusionPolicy, InvalidOverridesDoNotBecomeDefaults) {
    for(const char* map : {"", "bad", "16x2:411=pair-balanced@rzf;",
                          "16x2:411=off@auto;16x2:411=off@auto",
                          "16x2:137=pair-balanced@rzf"}) {
        Policy p;
        EXPECT_FALSE(parseSampleSchedule(nullptr, nullptr, nullptr, p, map));
    }
    Policy p;
    EXPECT_FALSE(parseSampleSchedule("", nullptr, nullptr, p, nullptr));
    EXPECT_FALSE(parseSampleSchedule(nullptr, "", nullptr, p, nullptr));
    EXPECT_FALSE(parseSampleSchedule(nullptr, nullptr, "", p, nullptr));
    EXPECT_FALSE(parseSampleSchedule("pair-balanced", nullptr, nullptr, p,
                                    "16x2:411=pair-balanced@rzf"));
}

class MlBfwInvalidScheduleMap : public ::testing::TestWithParam<const char*> {};

TEST_P(MlBfwInvalidScheduleMap, RejectsWithoutChangingExistingPolicy)
{
    Policy policy;
    ASSERT_TRUE(parseSampleSchedule(nullptr, nullptr, nullptr, policy,
                                    "4x4:411=pair-balanced@gram"));
    EXPECT_FALSE(parseSampleSchedule(nullptr, nullptr, nullptr, policy, GetParam()));
    EXPECT_EQ(std::distance(policy.map.begin(), policy.map.end()), 1);
    const auto retained{planFor(policy, 411, 4, 4)};
    EXPECT_EQ(retained.subsets, 2);
    EXPECT_EQ(retained.count[0], 205);
    EXPECT_EQ(retained.count[1], 206);
    EXPECT_EQ(retained.count[2], 0);
    EXPECT_FALSE(retained.afterRzf);
    EXPECT_EQ(planFor(policy, 411, 16, 2).subsets, 1);
}

INSTANTIATE_TEST_SUITE_P(InvalidFieldsAndCombinations, MlBfwInvalidScheduleMap,
    ::testing::Values(
        "bogus:411=off@auto",
        "16x2:999=off@auto",
        "16x2:411=bogus@auto",
        "16x2:411=off@bogus",
        "16x2:411=off@rzf",
        "16x2:411=off@gram",
        "16x2:411=pair-330@gram",
        "16x2:822=pair-247@gram",
        "16x2:411=triple-256@gram",
        "16x2:137=pair-balanced@rzf",
        "16x2:411=off@auto;8x4:822=bogus@gram"));

TEST(MlBfwFusionPolicy, ExtraSchedulingRetainsHardwareAndRouteGuards) {
    EXPECT_TRUE(ml_bfw_phase0::canPlanExtra(true, true, false, 1));
    EXPECT_FALSE(ml_bfw_phase0::canPlanExtra(false, true, false, 1));
    EXPECT_FALSE(ml_bfw_phase0::canPlanExtra(true, false, false, 1));
    EXPECT_FALSE(ml_bfw_phase0::canPlanExtra(true, true, true, 2));
}

TEST(MlBfwFusionPolicy, ScheduleMapOwnsCapacityAndUniqueness)
{
    ml_bfw_phase0::ScheduleMap map;
    for(const auto canvas : {ml_bfw_phase0::Canvas::N16Pd2,
                            ml_bfw_phase0::Canvas::N4Pd4,
                            ml_bfw_phase0::Canvas::N8Pd4})
    {
        for(const int capacity : {137, 411, 822})
        {
            const ml_bfw_phase0::MapEntry entry{canvas, capacity};
            ASSERT_TRUE(map.insert(entry));
            EXPECT_FALSE(map.insert(entry));
        }
    }
    EXPECT_EQ(std::distance(map.begin(), map.end()), 9);
    EXPECT_FALSE(map.insert({ml_bfw_phase0::Canvas::All, 100}));
    EXPECT_EQ(std::distance(map.begin(), map.end()), 9);
}

TEST(MlBfwFusionPolicy, FailedMapParsePreservesExistingPolicy)
{
    Policy policy;
    ASSERT_TRUE(parseSampleSchedule(nullptr, nullptr, nullptr, policy,
                                    "4x4:411=pair-balanced@gram"));
    EXPECT_FALSE(ml_bfw_phase0::parseMap(
        "16x2:411=off@auto;16x2:411=off@auto", policy));
    ASSERT_EQ(std::distance(policy.map.begin(), policy.map.end()), 1);
    EXPECT_EQ(planFor(policy, 411, 4, 4).subsets, 2);
    EXPECT_EQ(planFor(policy, 411, 16, 2).subsets, 1);
    EXPECT_FALSE(ml_bfw_phase0::parseMap("8x4:822=pair-330@gram;", policy));
    ASSERT_EQ(std::distance(policy.map.begin(), policy.map.end()), 1);
    EXPECT_EQ(planFor(policy, 411, 4, 4).subsets, 2);
}

TEST(MlBfwCanvasSelection, FitsAndPromotesToSmallestCapturedCanvas)
{
    struct Graph final
    {
        uint16_t nBfUes{};
        uint16_t rank{};
        bool canvas{};
    };
    // Deliberately unordered, with fused duplicates that cannot serve as canvases.
    constexpr std::array<Graph, 6> graphs{{{8, 4, true}, {16, 2, false},
        {16, 2, true}, {4, 4, true}, {8, 2, false}, {8, 2, true}}};
    struct Case final
    {
        uint16_t width{};
        uint16_t ues{};
        int expected{};
    };
    constexpr Case cases[]{{1, 1, 5}, {2, 8, 5}, {1, 9, 2}, {2, 16, 2},
        {3, 1, 3}, {4, 4, 3}, {3, 5, 0}, {4, 8, 0},
        {2, 17, -1}, {4, 9, -1}, {5, 1, -1}};
    for(const auto& item : cases)
    {
        SCOPED_TRACE(::testing::Message() << "width=" << item.width << " ues=" << item.ues);
        const auto* actual = cuphy::mlbf::findCanvasGraph(graphs, item.width, item.ues);
        if(item.expected < 0)
        {
            EXPECT_EQ(actual, nullptr);
        }
        else
        {
            EXPECT_EQ(actual, &graphs[static_cast<std::size_t>(item.expected)]);
        }
    }
    constexpr std::array<Graph, 0> empty{};
    EXPECT_EQ(cuphy::mlbf::findCanvasGraph(empty, 1, 1), nullptr);
    constexpr std::array<Graph, 1> fusedOnly{{{8, 2, false}}};
    EXPECT_EQ(cuphy::mlbf::findCanvasGraph(fusedOnly, 2, 8), nullptr);
}
struct RegionScheduleCase final
{
    ml_bfw_phase0::RegionScheduleInput input{};
    ml_bfw_phase0::RegionPartition partition{};
    int subsets{};
    std::array<ml_bfw_phase0::SampleRange, 3> ranges{};
};

class MlBfwRegionSchedule : public ::testing::TestWithParam<RegionScheduleCase>
{
};

TEST_P(MlBfwRegionSchedule, ResolvesRangesAndArithmeticOwnership)
{
    const auto& test = GetParam();
    const auto actual = ml_bfw_phase0::resolveRegionSchedule(test.input);
    EXPECT_EQ(actual.partition, test.partition);
    EXPECT_EQ(actual.subsets, test.subsets);
    for(std::size_t index = 0; index < test.ranges.size(); ++index)
    {
        SCOPED_TRACE(index);
        EXPECT_EQ(actual.ranges[index].origin, test.ranges[index].origin);
        EXPECT_EQ(actual.ranges[index].count, test.ranges[index].count);
        EXPECT_EQ(actual.ranges[index].arithmeticBatch, test.ranges[index].arithmeticBatch);
    }
}

// Expected ranges are explicit hand-partitions. A short window must retain its
// original subset boundaries and must not inherit whole-capacity arithmetic.
INSTANTIATE_TEST_SUITE_P(ExecutionWindows, MlBfwRegionSchedule, ::testing::Values(
    RegionScheduleCase{
        .input = {.capacity = 137, .count = 137, .regionCount = 1, .defaultPoint = true,
                  .legacy = {.count = {137, 0, 0}}},
        .partition = ml_bfw_phase0::RegionPartition::Unsplit, .subsets = 1,
        .ranges = {{{0, 137, 0}, {}, {}}}},
    RegionScheduleCase{
        .input = {.capacity = 411, .count = 411, .regionCount = 1, .defaultPoint = true,
                  .legacy = {.subsets = 2, .count = {247, 164, 0}}},
        .partition = ml_bfw_phase0::RegionPartition::Legacy, .subsets = 2,
        .ranges = {{{0, 247, 0}, {247, 164, 0}, {}}}},
    RegionScheduleCase{
        .input = {.capacity = 411, .count = 300, .regionCount = 1, .defaultPoint = true,
                  .legacy = {.subsets = 2, .count = {247, 164, 0}}},
        .partition = ml_bfw_phase0::RegionPartition::Legacy, .subsets = 2,
        .ranges = {{{0, 247, 0}, {247, 53, 0}, {}}}},
    RegionScheduleCase{
        .input = {.capacity = 411, .count = 247, .regionCount = 1, .defaultPoint = true,
                  .legacy = {.subsets = 2, .count = {247, 164, 0}}},
        .partition = ml_bfw_phase0::RegionPartition::Legacy, .subsets = 2,
        .ranges = {{{0, 247, 0}, {247, 0, 0}, {}}}},
    RegionScheduleCase{
        .input = {.capacity = 822, .count = 822, .regionCount = 1, .defaultPoint = true,
                  .legacy = {.subsets = 3, .count = {256, 283, 283}}},
        .partition = ml_bfw_phase0::RegionPartition::Legacy, .subsets = 3,
        .ranges = {{{0, 256, 0}, {256, 283, 0}, {539, 283, 0}}}},
    RegionScheduleCase{
        .input = {.capacity = 411, .count = 411, .regionCount = 2, .defaultPoint = true,
                  .collapsed = true, .masked = true,
                  .legacy = {.subsets = 2, .count = {247, 164, 0}},
                  .extra = {.subsets = 2, .count = {205, 206, 0}}},
        .partition = ml_bfw_phase0::RegionPartition::Unsplit, .subsets = 1,
        .ranges = {{{0, 411, 0}, {}, {}}}},
    RegionScheduleCase{
        .input = {.capacity = 411, .count = 311, .origin = 100, .regionCount = 1,
                  .defaultPoint = true, .collapsed = true, .masked = true,
                  .legacy = {.subsets = 2, .count = {247, 164, 0}},
                  .extra = {.subsets = 2, .count = {205, 206, 0}}},
        .partition = ml_bfw_phase0::RegionPartition::Unsplit, .subsets = 1,
        .ranges = {{{0, 311, 0}, {}, {}}}},
    RegionScheduleCase{
        .input = {.capacity = 411, .count = 411, .regionCount = 1,
                  .collapsed = true, .masked = true,
                  .legacy = {.subsets = 2, .count = {247, 164, 0}},
                  .extra = {.subsets = 2, .count = {205, 206, 0}}},
        .partition = ml_bfw_phase0::RegionPartition::Pinned, .subsets = 2,
        .ranges = {{{0, 205, 411}, {205, 206, 411}, {}}}},
    RegionScheduleCase{
        .input = {.capacity = 822, .count = 822, .regionCount = 1,
                  .collapsed = true, .masked = true,
                  .extra = {.subsets = 3, .count = {256, 283, 283}}},
        .partition = ml_bfw_phase0::RegionPartition::Pinned, .subsets = 3,
        .ranges = {{{0, 256, 822}, {256, 283, 822}, {539, 283, 822}}}},
    RegionScheduleCase{
        .input = {.capacity = 411, .count = 300, .regionCount = 1,
                  .collapsed = true, .masked = true,
                  .extra = {.subsets = 2, .count = {205, 206, 0}}},
        .partition = ml_bfw_phase0::RegionPartition::Unsplit, .subsets = 1,
        .ranges = {{{0, 300, 0}, {}, {}}}},
    RegionScheduleCase{
        .input = {.capacity = 411, .count = 300, .regionCount = 1, .defaultPoint = true,
                  .collapsed = true, .masked = true,
                  .legacy = {.subsets = 2, .count = {247, 164, 0}},
                  .extra = {.subsets = 2, .count = {205, 206, 0}}},
        .partition = ml_bfw_phase0::RegionPartition::Legacy, .subsets = 2,
        .ranges = {{{0, 247, 0}, {247, 53, 0}, {}}}},
    RegionScheduleCase{
        .input = {.capacity = 411, .count = 411, .regionCount = 1,
                  .masked = true, .extra = {.subsets = 2, .count = {205, 206, 0}}},
        .partition = ml_bfw_phase0::RegionPartition::Unsplit, .subsets = 1,
        .ranges = {{{0, 411, 0}, {}, {}}}},
    RegionScheduleCase{
        .input = {.capacity = 411, .count = 411, .regionCount = 1,
                  .collapsed = true, .extra = {.subsets = 2, .count = {205, 206, 0}}},
        .partition = ml_bfw_phase0::RegionPartition::Unsplit, .subsets = 1,
        .ranges = {{{0, 411, 0}, {}, {}}}},
    RegionScheduleCase{
        .input = {.capacity = 411, .count = 411, .regionCount = 1,
                  .legacy = {.subsets = 2, .count = {247, 164, 0}}},
        .partition = ml_bfw_phase0::RegionPartition::Unsplit, .subsets = 1,
        .ranges = {{{0, 411, 0}, {}, {}}}}
));
} // namespace

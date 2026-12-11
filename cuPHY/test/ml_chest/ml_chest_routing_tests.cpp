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

#include "ch_est/ml_chest/ml_chest_routing.hpp"

#include <array>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>

#include <gtest/gtest.h>

namespace {

constexpr std::array<uint32_t, ch_est::kMlBasedRoutingPlanCount> kPlans{32, 64, 128, 273};
constexpr uint32_t kCapacity = 16;
constexpr uint32_t kPilotCapacity = kCapacity * 273U * ch_est::kMlBasedRoutingPilotsPerPrb;

static_assert(!std::is_convertible_v<uint32_t, ch_est::SampleCount>);
static_assert(!std::is_convertible_v<uint32_t, ch_est::PilotCount>);
static_assert(!std::is_constructible_v<ch_est::SampleCount, ch_est::PilotCount>);
static_assert(!std::is_constructible_v<ch_est::PilotCount, ch_est::SampleCount>);
static_assert(!std::is_assignable_v<ch_est::SampleCount&, ch_est::PilotCount>);
static_assert(!std::is_assignable_v<ch_est::PilotCount&, ch_est::SampleCount>);
static_assert(std::is_trivially_copyable_v<ch_est::SampleCount>);
static_assert(std::is_trivially_copyable_v<ch_est::PilotCount>);

[[nodiscard]] constexpr ch_est::MlBasedRoutingInput supportedGroup()
{
    return {.layers = 2, .rxAntennas = 4, .prbs = 32, .dmrsOccasions = 2, .dmrsMaxLen = 1};
}

[[nodiscard]] constexpr ch_est::MlBasedAdmission capacity()
{
    return {.sampleCapacity = ch_est::SampleCount{kCapacity},
            .pilotCapacity = ch_est::PilotCount{kPilotCapacity}};
}

[[nodiscard]] constexpr uint32_t reason(const ch_est::MlBasedFallbackReason value)
{
    return static_cast<uint32_t>(value);
}

TEST(MlBasedRouting, CoversEveryPhysicalAllocationWithSmallestPlan)
{
    auto input = supportedGroup();
    for (uint32_t prbs = 1; prbs <= kPlans.back(); ++prbs) {
        input.prbs = prbs;
        const auto route = ch_est::routeMlBasedGroup(input, kPlans, capacity());
        ASSERT_TRUE(route.usesMl()) << prbs;
        ASSERT_TRUE(route.plan.has_value());
        EXPECT_GE(ch_est::mlBasedPlanRoutingMaxPrb(kPlans[*route.plan]), prbs);
        if (*route.plan != 0) {
            EXPECT_LT(ch_est::mlBasedPlanRoutingMaxPrb(kPlans[*route.plan - 1U]), prbs);
        }
    }
}

TEST(MlBasedRouting, UsesConfiguredPlanCeilings)
{
    constexpr std::array<uint32_t, ch_est::kMlBasedRoutingPlanCount> plans{24, 48, 96, 273};
    auto input = supportedGroup();
    input.prbs = 25;
    EXPECT_EQ(ch_est::routeMlBasedGroup(input, plans, capacity()).plan, 1U);
}

TEST(MlBasedRouting, ZeroOverridesUseLiteralEffectiveCeilings)
{
    // A 26-row total context budget yields these ceilings; PRB alignment may split it unevenly.
    static constexpr std::array<uint32_t, ch_est::kMlBasedRoutingPlanCount> ceilings{27, 59, 123, 273};
    static constexpr std::array<uint32_t, ch_est::kMlBasedRoutingPlanCount> zeroOverrides{};
    for (uint32_t plan = 0; plan < kPlans.size(); ++plan) {
        SCOPED_TRACE(plan);
        EXPECT_EQ(ceilings[plan], ch_est::mlBasedPlanRoutingMaxPrb(kPlans[plan]));
        EXPECT_EQ(ceilings[plan], ch_est::mlBasedPlanRoutingMaxPrb(kPlans[plan], 0));
        auto input = supportedGroup();
        input.prbs = ceilings[plan];
        const auto atCeiling = ch_est::routeMlBasedGroup(input, kPlans, capacity(), zeroOverrides);
        EXPECT_TRUE(atCeiling.usesMl());
        EXPECT_EQ(plan, atCeiling.plan);
        ++input.prbs;
        const auto aboveCeiling = ch_est::routeMlBasedGroup(input, kPlans, capacity(), zeroOverrides);
        if (plan + 1U < kPlans.size()) {
            EXPECT_TRUE(aboveCeiling.usesMl());
            EXPECT_EQ(plan + 1U, aboveCeiling.plan);
        } else {
            EXPECT_FALSE(aboveCeiling.usesMl());
            EXPECT_FALSE(aboveCeiling.plan.has_value());
            EXPECT_EQ(reason(ch_est::MlBasedFallbackReason::planCoverage), aboveCeiling.reasons);
        }
    }
}

TEST(MlBasedRouting, InTreePlansRouteUpToEachPhysicalCeiling)
{
    // the in-tree plans: PRB 1-32 / 33-64 / 65-128 / 129-273 -> F 192 / 384 / 768 / 1664, no edge margin
    // (a 32 / 64 / 128 PRB band fills its grid: the model was trained with such bands)
    constexpr std::array<uint32_t, ch_est::kMlBasedRoutingPlanCount> plans{32, 64, 128, 273};
    auto input = supportedGroup();
    for (uint32_t prbs = 1; prbs <= plans.back(); ++prbs) {
        SCOPED_TRACE("PRBs=" + std::to_string(prbs));
        input.prbs = prbs;
        const uint32_t expectedPlan = prbs <= 32 ? 0U : prbs <= 64 ? 1U : prbs <= 128 ? 2U : 3U;
        const auto route = ch_est::routeMlBasedGroup(input, plans, capacity(), plans);
        ASSERT_TRUE(route.usesMl());
        ASSERT_TRUE(route.plan.has_value());
        EXPECT_EQ(*route.plan, expectedPlan);
    }
}

TEST(MlBasedRouting, AcceptsOneLayerAndOneDmrsOccasion)
{
    auto input = supportedGroup();
    input.layers = 1;
    input.dmrsOccasions = 1;
    EXPECT_TRUE(ch_est::routeMlBasedGroup(input, kPlans, capacity()).usesMl());
}

TEST(MlBasedRouting, RejectsEachUnsupportedModelFeatureIndependently)
{
    const auto baseline = supportedGroup();
    auto input = baseline;
    input.layers = 3;
    EXPECT_EQ(ch_est::routeMlBasedGroup(input, kPlans, capacity()).reasons,
              reason(ch_est::MlBasedFallbackReason::layers));
    input = baseline;
    input.rxAntennas = 8;
    EXPECT_EQ(ch_est::routeMlBasedGroup(input, kPlans, capacity()).reasons,
              reason(ch_est::MlBasedFallbackReason::rxAntennas));
    input = baseline;
    input.dmrsOccasions = 3;
    EXPECT_EQ(ch_est::routeMlBasedGroup(input, kPlans, capacity()).reasons,
              reason(ch_est::MlBasedFallbackReason::dmrsOccasions));
    input = baseline;
    input.dmrsMaxLen = 2;
    EXPECT_EQ(ch_est::routeMlBasedGroup(input, kPlans, capacity()).reasons,
              reason(ch_est::MlBasedFallbackReason::doubleSymbolDmrs));
    input = baseline;
    input.dftSOfdm = true;
    EXPECT_EQ(ch_est::routeMlBasedGroup(input, kPlans, capacity()).reasons,
              reason(ch_est::MlBasedFallbackReason::waveform));
    input = baseline;
    input.perPrg = true;
    EXPECT_EQ(ch_est::routeMlBasedGroup(input, kPlans, capacity()).reasons,
              reason(ch_est::MlBasedFallbackReason::perPrg));
    input = baseline;
    input.fp32Tensors = false;
    EXPECT_EQ(ch_est::routeMlBasedGroup(input, kPlans, capacity()).reasons,
              reason(ch_est::MlBasedFallbackReason::tensorType));
}

TEST(MlBasedRouting, RecordsAllDomainReasonsWithoutAddingCapacityReasons)
{
    const ch_est::MlBasedRoutingInput input{
        .layers = 8, .rxAntennas = 64, .prbs = 32, .dmrsOccasions = 3, .dmrsMaxLen = 2,
        .dftSOfdm = true, .perPrg = true, .fp32Tensors = false};
    const auto route = ch_est::routeMlBasedGroup(input, kPlans, {});
    constexpr uint32_t allDomainReasons = (1U << 7) - 1U;
    EXPECT_EQ(route.reasons, allDomainReasons);
}

TEST(MlBasedRouting, MissingCoveringPlanHasNoPlanIndex)
{
    auto input = supportedGroup();
    input.prbs = kPlans.back() + 1U;
    const auto route = ch_est::routeMlBasedGroup(input, kPlans, capacity());
    EXPECT_FALSE(route.plan.has_value());
    EXPECT_EQ(route.reasons, reason(ch_est::MlBasedFallbackReason::planCoverage));
}

TEST(MlBasedRouting, CapacityBoundaryAndWholeGroupAdmission)
{
    auto admission = capacity();
    admission.samples = ch_est::SampleCount{kCapacity - 4U};
    auto input = supportedGroup();
    EXPECT_TRUE(ch_est::routeMlBasedGroup(input, kPlans, admission).usesMl());
    admission.samples = ch_est::SampleCount{kCapacity - 2U};
    EXPECT_EQ(ch_est::routeMlBasedGroup(input, kPlans, admission).reasons,
              reason(ch_est::MlBasedFallbackReason::batchCapacity));
    // Rejecting this 2L group does not reserve its space: a later 1L group fits.
    input.layers = 1;
    EXPECT_TRUE(ch_est::routeMlBasedGroup(input, kPlans, admission).usesMl());
    admission.samples = ch_est::SampleCount{kCapacity};
    EXPECT_FALSE(ch_est::routeMlBasedGroup(input, kPlans, admission).usesMl());
}

TEST(MlBasedRouting, PilotCapacityBoundary)
{
    auto admission = capacity();
    const auto input = supportedGroup();
    const uint32_t requested = input.prbs * ch_est::kMlBasedRoutingPilotsPerPrb * input.layers * input.dmrsOccasions;
    admission.pilots = ch_est::PilotCount{kPilotCapacity - requested};
    EXPECT_TRUE(ch_est::routeMlBasedGroup(input, kPlans, admission).usesMl());
    admission.pilots = ch_est::PilotCount{admission.pilots.get() + 1U};
    EXPECT_EQ(ch_est::routeMlBasedGroup(input, kPlans, admission).reasons,
              reason(ch_est::MlBasedFallbackReason::pilotCapacity));
}

TEST(MlBasedRouting, FullBandFitsExactlySixteenSamples)
{
    auto admission = capacity();
    admission.samples = ch_est::SampleCount{kCapacity - 4U};
    admission.pilots = ch_est::PilotCount{(kCapacity - 4U) * kPlans.back() * ch_est::kMlBasedRoutingPilotsPerPrb};
    auto input = supportedGroup();
    input.prbs = kPlans.back();
    EXPECT_TRUE(ch_est::routeMlBasedGroup(input, kPlans, admission).usesMl());
}

TEST(MlBasedRouting, EightTwoLayerGroupsWithTwoOccasionsFillThirtyTwoSamples)
{
    constexpr uint32_t capacity = 32;
    constexpr uint32_t groupCount = 8;
    auto input = supportedGroup();
    input.prbs = kPlans.back();
    const uint32_t groupSamples = input.layers * input.dmrsOccasions;
    const uint32_t groupPilots = input.prbs * ch_est::kMlBasedRoutingPilotsPerPrb * groupSamples;
    ch_est::MlBasedAdmission admission{
        .sampleCapacity = ch_est::SampleCount{capacity},
        .pilotCapacity = ch_est::PilotCount{capacity * input.prbs * ch_est::kMlBasedRoutingPilotsPerPrb}};
    for (uint32_t group = 0; group < groupCount; ++group) {
        ASSERT_TRUE(ch_est::routeMlBasedGroup(input, kPlans, admission).usesMl()) << group;
        admission.samples = ch_est::SampleCount{admission.samples.get() + groupSamples};
        admission.pilots = ch_est::PilotCount{admission.pilots.get() + groupPilots};
    }
    EXPECT_EQ(admission.samples.get(), capacity);
    EXPECT_EQ(admission.pilots.get(), admission.pilotCapacity.get());
    EXPECT_EQ(ch_est::routeMlBasedGroup(input, kPlans, admission).reasons,
              reason(ch_est::MlBasedFallbackReason::batchCapacity)
                  | reason(ch_est::MlBasedFallbackReason::pilotCapacity));
}

TEST(MlBasedRouting, OverfullAdmissionDoesNotUnderflowRemainingCapacity)
{
    auto admission = capacity();
    admission.samples = ch_est::SampleCount{std::numeric_limits<uint32_t>::max()};
    admission.pilots = ch_est::PilotCount{std::numeric_limits<uint32_t>::max()};
    const auto route = ch_est::routeMlBasedGroup(supportedGroup(), kPlans, admission);
    EXPECT_EQ(route.reasons, reason(ch_est::MlBasedFallbackReason::batchCapacity)
                            | reason(ch_est::MlBasedFallbackReason::pilotCapacity));
}

TEST(MlBasedRouting, TypedOccupancyDefaultsToZero)
{
    const ch_est::MlBasedAdmission admission{};
    const ch_est::MlBasedGroupRoute route{};
    EXPECT_EQ(admission.samples.get(), 0U);
    EXPECT_EQ(admission.pilots.get(), 0U);
    EXPECT_EQ(admission.sampleCapacity.get(), 0U);
    EXPECT_EQ(admission.pilotCapacity.get(), 0U);
    EXPECT_EQ(route.admittedSamples.get(), 0U);
    EXPECT_EQ(route.admittedPilots.get(), 0U);
}

TEST(MlBasedRouting, KeepsPreGroupTypedOccupancyForMlAndFallback)
{
    auto admission = capacity();
    admission.samples = ch_est::SampleCount{1};
    admission.pilots = ch_est::PilotCount{32U * ch_est::kMlBasedRoutingPilotsPerPrb};
    auto input = supportedGroup();
    for (const auto layers : {2U, 4U}) {
        input.layers = layers;
        const auto route = ch_est::routeMlBasedGroup(input, kPlans, admission);
        EXPECT_EQ(route.usesMl(), layers == 2U);
        EXPECT_EQ(route.admittedSamples.get(), 1U);
        EXPECT_EQ(route.admittedPilots.get(), 192U); // One previously admitted 32-PRB layer.
        EXPECT_EQ(admission.samples.get(), 1U);
        EXPECT_EQ(admission.pilots.get(), 192U);
    }
}

TEST(MlBasedRouting, ConsecutiveSlotsHaveNoPolicyState)
{
    auto input = supportedGroup();
    const auto ml = ch_est::routeMlBasedGroup(input, kPlans, capacity());
    input.layers = 4;
    EXPECT_FALSE(ch_est::routeMlBasedGroup(input, kPlans, capacity()).usesMl());
    input = supportedGroup();
    EXPECT_EQ(ch_est::routeMlBasedGroup(input, kPlans, capacity()).reasons, ml.reasons);
    EXPECT_EQ(ch_est::routeMlBasedGroup(input, kPlans, capacity()).plan, ml.plan);
}

TEST(MlBasedRouting, GroupCountIsIndependentOfSampleCapacity)
{
    auto admission = capacity();
    auto input = supportedGroup();
    input.layers = 1;
    uint32_t accepted = 0, fallback = 0;
    for (uint32_t group = 0; group < 32; ++group) {
        const auto route = ch_est::routeMlBasedGroup(input, kPlans, admission);
        if (route.usesMl()) {
            ++accepted;
            admission.samples = ch_est::SampleCount{admission.samples.get() + input.layers * input.dmrsOccasions};
            admission.pilots = ch_est::PilotCount{
                admission.pilots.get() + input.prbs * ch_est::kMlBasedRoutingPilotsPerPrb * input.layers * input.dmrsOccasions};
        } else {
            ++fallback;
        }
    }
    EXPECT_EQ(accepted, 8U); // One layer x two occasions consumes two samples per group.
    EXPECT_EQ(fallback, 24U);
}

TEST(MlBasedTensorStrides, AcceptsRankPromotedSingleOccasionTensors)
{
    const std::array<uint32_t, 4> lsDims{192, 2, 4, 1};
    const std::array<int32_t, 4> lsStrides{1, 192, 384, 0};
    EXPECT_TRUE(ch_est::validMlBasedTensorStrides(lsStrides, lsDims));
    const std::array<uint32_t, 4> hDims{4, 2, 384, 1};
    const std::array<int32_t, 4> hStrides{1, 4, 8, 0};
    EXPECT_TRUE(ch_est::validMlBasedTensorStrides(hStrides, hDims));
}

TEST(MlBasedTensorStrides, AcceptsRankPromotedSingleAntennaDataRx)
{
    const std::array<uint32_t, 3> dims{384, 14, 1};
    const std::array<int32_t, 3> strides{1, 384, 0};
    EXPECT_TRUE(ch_est::validMlBasedTensorStrides(strides, dims));
}

TEST(MlBasedTensorStrides, RejectsOverlappingOrUnboundedActiveAxes)
{
    const std::array<uint32_t, 4> dims{192, 2, 4, 2};
    EXPECT_FALSE(ch_est::validMlBasedTensorStrides(std::array<int32_t, 4>{1, 0, 384, 1536}, dims));
    EXPECT_FALSE(ch_est::validMlBasedTensorStrides(std::array<int32_t, 4>{1, 1, 384, 1536}, dims));
    EXPECT_FALSE(ch_est::validMlBasedTensorStrides(std::array<int32_t, 4>{-1, 192, 384, 1536}, dims));
    EXPECT_FALSE(ch_est::validMlBasedTensorStrides(
        std::array<int32_t, 4>{std::numeric_limits<int32_t>::max(), 192, 384, 1536}, dims));
}

} // namespace

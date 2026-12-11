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
#include <cstddef>
#include <numeric>
#include <vector>

#include <gtest/gtest.h>

#include "ch_est/ml_chest/ml_chest_padding.hpp"
#include "ml_chest/ml_chest_plan_config.hpp"

namespace {

using ch_est::MlBasedPaddingMode;
using ch_est::MlBasedPilotPadding;

TEST(MlBasedPadding, CdmRepeatsLiteralEdgePairs)
{
    constexpr MlBasedPilotPadding padding{6, 4, 6, MlBasedPaddingMode::edgePairReplicate};
    constexpr std::array<int, 16> expected{0, 1, 0, 1, 0, 1, 2, 3, 4, 5, 4, 5, 4, 5, 4, 5};
    for (std::size_t row = 0; row < expected.size(); ++row) {
        EXPECT_EQ(padding.sourceIndex(static_cast<int>(row) - padding.leftRows), expected[row]);
    }
}

TEST(MlBasedPadding, AsymmetricFullBandMultiplicityMatchesSelectedMode)
{
    // 273 PRBs in 1664 rows: the 12/14 pad rows are shared by each CDM edge pair.
    constexpr MlBasedPilotPadding cdm{1638, 12, 14, MlBasedPaddingMode::edgePairReplicate};
    EXPECT_FLOAT_EQ(cdm.multiplicity(0), 7.f);
    EXPECT_FLOAT_EQ(cdm.multiplicity(1), 7.f);
    EXPECT_FLOAT_EQ(cdm.multiplicity(2), 1.f);
    EXPECT_FLOAT_EQ(cdm.multiplicity(1635), 1.f);
    EXPECT_FLOAT_EQ(cdm.multiplicity(1636), 8.f);
    EXPECT_FLOAT_EQ(cdm.multiplicity(1637), 8.f);

    constexpr MlBasedPilotPadding fdm{1638, 12, 14, MlBasedPaddingMode::edgeReplicate};
    EXPECT_FLOAT_EQ(fdm.multiplicity(0), 13.f);
    EXPECT_FLOAT_EQ(fdm.multiplicity(1), 1.f);
    EXPECT_FLOAT_EQ(fdm.multiplicity(1636), 1.f);
    EXPECT_FLOAT_EQ(fdm.multiplicity(1637), 15.f);
}

TEST(MlBasedPadding, PaddingModeIsIndependentForEachSample)
{
    constexpr std::array<MlBasedPilotPadding, 3> samples{{
        {6, 4, 6, MlBasedPaddingMode::edgePairReplicate},
        {6, 4, 6, MlBasedPaddingMode::edgeReplicate},
        {6, 4, 6, MlBasedPaddingMode::edgePairReplicate},
    }};
    constexpr std::array<int, 3> expectedLeft{1, 0, 1};
    constexpr std::array<int, 3> expectedRight{4, 5, 4};
    for (std::size_t sample = 0; sample < samples.size(); ++sample) {
        EXPECT_EQ(samples[sample].sourceIndex(-1), expectedLeft[sample]);
        EXPECT_EQ(samples[sample].sourceIndex(6), expectedRight[sample]);
    }
}

class MlBasedPaddingModeTest : public ::testing::TestWithParam<MlBasedPaddingMode> {};

TEST_P(MlBasedPaddingModeTest, EveryPlanAllocationMatchesExplicitPaddingAndEnergy)
{
    for (std::size_t plan = 0; plan < mlbased::kPlanMaxPrbs.size(); ++plan) {
        const int frequencyExtent = static_cast<int>(mlbased::kPlanFrequencyExtents[plan]);
        for (int prb = 1; prb <= static_cast<int>(mlbased::kPlanMaxPrbs[plan]); ++prb) {
            SCOPED_TRACE(::testing::Message() << "plan=" << plan << " prb=" << prb);
            const int pilots = prb * static_cast<int>(mlbased::kPilotPositionsPerPrb);
            const int left = ch_est::mlBasedPrbAlignedSampleStart(frequencyExtent, pilots);
            const int right = frequencyExtent - left - pilots;
            const MlBasedPilotPadding padding{pilots, left, right, GetParam()};

            // Construct the reference by appending complete pairs, not by mapping indices.
            std::vector<int> expected;
            expected.reserve(static_cast<std::size_t>(frequencyExtent));
            if (GetParam() == MlBasedPaddingMode::edgePairReplicate) {
                for (int pair = 0; pair < left / 2; ++pair) {
                    expected.insert(expected.end(), {0, 1});
                }
            } else {
                expected.insert(expected.end(), static_cast<std::size_t>(left), 0);
            }
            for (int pilot = 0; pilot < pilots; ++pilot) {
                expected.push_back(pilot);
            }
            if (GetParam() == MlBasedPaddingMode::edgePairReplicate) {
                for (int pair = 0; pair < right / 2; ++pair) {
                    expected.insert(expected.end(), {pilots - 2, pilots - 1});
                }
            } else {
                expected.insert(expected.end(), static_cast<std::size_t>(right), pilots - 1);
            }
            ASSERT_EQ(expected.size(), static_cast<std::size_t>(frequencyExtent));
            std::vector<int> occurrences(static_cast<std::size_t>(pilots), 0);
            double explicitEnergy = 0.0;
            for (int row = 0; row < frequencyExtent; ++row) {
                const int source = expected[static_cast<std::size_t>(row)];
                EXPECT_EQ(padding.sourceIndex(row - left), source) << "row=" << row;
                ++occurrences[static_cast<std::size_t>(source)];
                const double value = static_cast<double>(source + 1);
                explicitEnergy += value * value;
            }
            double weightedEnergy = 0.0;
            for (int pilot = 0; pilot < pilots; ++pilot) {
                const float weight = padding.multiplicity(pilot);
                EXPECT_FLOAT_EQ(weight, static_cast<float>(occurrences[static_cast<std::size_t>(pilot)]));
                const double value = static_cast<double>(pilot + 1);
                weightedEnergy += value * value * static_cast<double>(weight);
            }
            EXPECT_EQ(std::accumulate(occurrences.begin(), occurrences.end(), 0), frequencyExtent);
            EXPECT_DOUBLE_EQ(weightedEnergy, explicitEnergy);
        }
    }
}

INSTANTIATE_TEST_SUITE_P(TypeAware, MlBasedPaddingModeTest,
    ::testing::Values(MlBasedPaddingMode::edgeReplicate, MlBasedPaddingMode::edgePairReplicate));

TEST(MlBasedPadding, PrbAlignedPlacementMatchesReferenceOffsets)
{
    // Explicit offsets include native widths not divisible by six: even-row
    // alignment alone would still leave these samples off a whole-PRB boundary.
    constexpr std::array<std::array<int, 3>, 12> cases{{
        {192, 192, 0},
        {192, 96, 48},
        {384, 192, 96},
        {384, 198, 90},
        {384, 288, 48},
        {384, 294, 42},
        {768, 384, 192},
        {768, 390, 186},
        {1664, 1638, 12},
        {1664, 1632, 12},
        {256, 192, 30},
        {64, 6, 24},
    }};
    for (const auto& sample : cases) {
        SCOPED_TRACE(::testing::Message() << "frequency=" << sample[0] << " pilots=" << sample[1]);
        EXPECT_EQ(ch_est::mlBasedPrbAlignedSampleStart(sample[0], sample[1]), sample[2]);
    }
}

TEST(MlBasedPadding, EveryNativeExtentPreservesPrbBoundaryAndCdmPhase)
{
    constexpr int frequencyAlignment = static_cast<int>(mlbased::kFrequencyAlignment);
    constexpr int maxFrequencyExtent = static_cast<int>(mlbased::kPlanFrequencyExtents.back());
    constexpr int maxPrb = static_cast<int>(mlbased::kPlanMaxPrbs.back());
    constexpr int pilotRowsPerPrb = static_cast<int>(mlbased::kPilotPositionsPerPrb);
    for (int frequencyExtent = frequencyAlignment; frequencyExtent <= maxFrequencyExtent;
         frequencyExtent += frequencyAlignment) {
        for (int prb = 1; prb <= maxPrb && prb * pilotRowsPerPrb <= frequencyExtent; ++prb) {
            SCOPED_TRACE(::testing::Message() << "frequency=" << frequencyExtent << " prb=" << prb);
            const int pilots = prb * pilotRowsPerPrb;
            const int start = ch_est::mlBasedPrbAlignedSampleStart(frequencyExtent, pilots);
            const int centered = (frequencyExtent - pilots) / 2;
            EXPECT_GE(start, 0);
            EXPECT_LE(start + pilots, frequencyExtent);
            EXPECT_EQ(start % pilotRowsPerPrb, 0);
            EXPECT_EQ(start % 2, 0);
            EXPECT_LE(start, centered);
            EXPECT_LT(centered - start, pilotRowsPerPrb);
        }
    }
}

[[nodiscard]] int reflectByBouncing(int index, const int extent)
{
    while (index < 0 || index >= extent) {
        index = index < 0 ? -index : 2 * (extent - 1) - index;
    }
    return index;
}

TEST(MlBasedPadding, NarrowCdmTailContinuesReflecting)
{
    // P0 has 192 rows. The old single reflection clamped these positions to 0.
    EXPECT_EQ(ch_est::reflectPilotIndex(95, 48), 1);
    EXPECT_EQ(ch_est::reflectPilotIndex(191, 48), 3);
    EXPECT_EQ(ch_est::reflectPilotIndex(47, 24), 1);
    EXPECT_EQ(ch_est::reflectPilotIndex(191, 24), 7);
    EXPECT_EQ(ch_est::reflectPilotIndex(-95, 48), 1);
    EXPECT_EQ(ch_est::reflectPilotIndex(-191, 24), 7);
}

TEST(MlBasedPadding, HandlesSinglePilot)
{
    for (int index = -32; index <= 32; ++index) {
        EXPECT_EQ(ch_est::reflectPilotIndex(index, 1), 0);
    }
}

TEST(MlBasedPadding, EveryPlanAllocationPreservesCdmAlternation)
{
    for (std::size_t plan = 0; plan < mlbased::kPlanMaxPrbs.size(); ++plan) {
        const int maxPrb = static_cast<int>(mlbased::kPlanMaxPrbs[plan]);
        const int frequencyExtent = static_cast<int>(mlbased::kPlanFrequencyExtents[plan]);
        for (int prb = 1; prb <= maxPrb; ++prb) {
            SCOPED_TRACE(::testing::Message() << "plan=" << plan << " prb=" << prb);
            const int extent = prb * static_cast<int>(mlbased::kPilotPositionsPerPrb);
            const int nativePad = ch_est::mlBasedPrbAlignedSampleStart(frequencyExtent, extent);
            for (int row = 0; row < frequencyExtent; ++row) {
                const int index = row - nativePad;
                const int actual = ch_est::reflectPilotIndex(index, extent);
                ASSERT_EQ(actual, reflectByBouncing(index, extent)) << "row=" << row;
                ASSERT_GE(actual, 0);
                ASSERT_LT(actual, extent);
                EXPECT_EQ(actual % 2, (index < 0 ? -index : index) % 2)
                    << "row=" << row;
            }
        }
    }
}

} // namespace

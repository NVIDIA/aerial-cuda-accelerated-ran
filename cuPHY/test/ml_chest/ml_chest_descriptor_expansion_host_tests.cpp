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

#include "ch_est/ml_chest/ml_chest_descriptor_assembly.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

#include <gtest/gtest.h>

namespace {

using ch_est::MlBasedGroupRoute;
using ch_est::MlBasedSlotStaging;

[[nodiscard]] cuphyPuschRxUeGrpPrms_t group(const uint8_t layers, const uint8_t occasions)
{
    cuphyPuschRxUeGrpPrms_t result{};
    result.nLayers = layers;
    result.nRxAnt = 4;
    result.nPrb = 4;
    result.dmrsMaxLen = 1;
    result.dmrsAddlnPos = occasions - 1;
    result.dmrsPortIdxs[0] = 0;
    result.dmrsPortIdxs[1] = 2;
    result.activeDMRSGridBmsk = layers == 1 ? 1 : 3;
    for (uint32_t axis = 0; axis < 4; ++axis) {
        result.tInfoDmrsLSEst.strides[axis] = static_cast<int32_t>(1U + 13U * axis);
        result.tInfoHEst.strides[axis] = static_cast<int32_t>(2U + 17U * axis);
    }
    return result;
}

TEST(MlBasedDescriptorExpansionHost, EveryLayerOccasionPairPreservesMetadata)
{
    int lsStorage{}, hStorage{};
    for (const uint8_t layers : {uint8_t{1}, uint8_t{2}}) {
        for (const uint8_t occasions : {uint8_t{1}, uint8_t{2}}) {
            SCOPED_TRACE(testing::Message() << "layers=" << layers << " occasions=" << occasions);
            std::array groups{group(layers, occasions)};
            auto& source = groups.front();
            source.tInfoDmrsLSEst.pAddr = &lsStorage;
            source.tInfoHEst.pAddr = &hStorage;
            source.dmrsPortIdxs[0] = 2;
            source.dmrsPortIdxs[1] = 3;
            source.activeDMRSGridBmsk = 2;
            const std::array<MlBasedGroupRoute, 1> routes{{{.plan = 2}}};
            MlBasedSlotStaging staging{};
            ASSERT_EQ(ch_est::expandMlBasedDescriptors(groups, routes, staging), CUPHY_STATUS_SUCCESS);
            EXPECT_EQ(staging.activeLen, layers * occasions);
            EXPECT_EQ(staging.planCount[2], layers * occasions);
            EXPECT_EQ(staging.activePlanMask, 4U);
            EXPECT_EQ(staging.firstOccasionCount[2], layers);
            for (uint32_t layer = 0; layer < layers; ++layer) {
                EXPECT_EQ(staging.firstOccasionIndices[layer], layer * occasions);
                for (uint32_t occasion = 0; occasion < occasions; ++occasion) {
                    const auto& desc = staging.descs[layer * occasions + occasion];
                    EXPECT_EQ(desc.ls_addr, &lsStorage);
                    EXPECT_EQ(desc.h_est_addr, &hStorage);
                    EXPECT_EQ(desc.n_pilot_sc, 24);
                    EXPECT_EQ(desc.layer_idx, layer);
                    EXPECT_EQ(desc.n_dmrs_syms, 1);
                    EXPECT_EQ(desc.dmrs_sym_first, occasion);
                    EXPECT_EQ(desc.port_parity, 1);
                    EXPECT_EQ(desc.multiplexing_mode, layers == 1 ? MLBASED_MUX_FDM : MLBASED_MUX_CDM);
                    for (std::size_t axis = 0; axis < desc.ls_strides.size(); ++axis) {
                        EXPECT_EQ(desc.ls_strides[axis], source.tInfoDmrsLSEst.strides[axis]);
                        EXPECT_EQ(desc.h_strides[axis], source.tInfoHEst.strides[axis]);
                    }
                }
            }
        }
    }
}

TEST(MlBasedDescriptorExpansionHost, StablePlanGroupLayerOccasionOrderAndFirstIndices)
{
    std::array groups{group(2, 2), group(1, 2), group(2, 1), group(2, 2), group(1, 1)};
    std::array<int, 5> identities{};
    for (std::size_t index = 0; index < groups.size(); ++index) {
        groups[index].tInfoDmrsLSEst.pAddr = &identities[index];
    }
    const std::array<MlBasedGroupRoute, 5> routes{{
        {.plan = 3}, {.plan = 0}, {.plan = 3},
        {.reasons = static_cast<uint32_t>(ch_est::MlBasedFallbackReason::batchCapacity)}, {.plan = 1}}};
    MlBasedSlotStaging staging{};
    ASSERT_EQ(ch_est::expandMlBasedDescriptors(groups, routes, staging), CUPHY_STATUS_SUCCESS);
    EXPECT_EQ(staging.activeLen, 9U);
    EXPECT_EQ(staging.activePlanMask, 0b1011U);
    EXPECT_EQ(staging.planCount, (std::array<uint32_t, 4>{2, 1, 0, 6}));
    EXPECT_EQ(staging.planOffset, (std::array<uint32_t, 4>{0, 2, 3, 3}));
    EXPECT_EQ(staging.firstOccasionCount, (std::array<uint32_t, 4>{1, 1, 0, 4}));
    EXPECT_EQ(staging.firstOccasionIndices[0], 0U);
    EXPECT_EQ(staging.firstOccasionIndices[2], 2U);
    EXPECT_EQ(staging.firstOccasionIndices[3], 3U);
    EXPECT_EQ(staging.firstOccasionIndices[4], 5U);
    EXPECT_EQ(staging.firstOccasionIndices[5], 7U);
    EXPECT_EQ(staging.firstOccasionIndices[6], 8U);
    struct Expected final { uint32_t groupIndex{}; int32_t layer{}; int16_t occasion{}; int16_t parity{}; };
    static constexpr std::array<Expected, 9> expected{{
        {1, 0, 0, 0}, {1, 0, 1, 0}, {4, 0, 0, 0},
        {0, 0, 0, 0}, {0, 0, 1, 0}, {0, 1, 0, 1}, {0, 1, 1, 1},
        {2, 0, 0, 0}, {2, 1, 0, 1}}};
    for (std::size_t index = 0; index < expected.size(); ++index) {
        const auto& desc = staging.descs[index];
        EXPECT_EQ(desc.ls_addr, &identities[expected[index].groupIndex]);
        EXPECT_EQ(desc.layer_idx, expected[index].layer);
        EXPECT_EQ(desc.dmrs_sym_first, expected[index].occasion);
        EXPECT_EQ(desc.port_parity, expected[index].parity);
        EXPECT_EQ(desc.multiplexing_mode, MLBASED_MUX_FDM);
    }
}

TEST(MlBasedDescriptorExpansionHost, LayerPaddingModeFollowsFrequencyOccPartner)
{
    constexpr auto cdm = MLBASED_MUX_CDM;
    constexpr auto fdm = MLBASED_MUX_FDM;
    struct Case final {
        std::vector<uint8_t> ports;
        std::vector<mlbasedMultiplexingMode_t> expected;
    };
    const std::vector<Case> cases{
        {{0}, {fdm}},
        {{3}, {fdm}},
        {{0, 1}, {cdm, cdm}},
        {{2, 3}, {cdm, cdm}},
        {{4, 5}, {cdm, cdm}},
        {{0, 2}, {fdm, fdm}},
        {{0, 3}, {fdm, fdm}},
        {{1, 2}, {fdm, fdm}},
        {{0, 4}, {fdm, fdm}}, // Same comb, time-domain OCC only.
        {{0, 1, 2}, {cdm, cdm, fdm}},
        {{0, 1, 2, 3}, {cdm, cdm, cdm, cdm}},
        {{0, 2, 4, 6}, {fdm, fdm, fdm, fdm}},
    };
    for (const auto& c : cases) {
        cuphyPuschRxUeGrpPrms_t g = group(static_cast<uint8_t>(c.ports.size()), 1);
        for (std::size_t layer = 0; layer < c.ports.size(); ++layer) {
            g.dmrsPortIdxs[layer] = c.ports[layer];
        }
        for (uint16_t layer = 0; layer < g.nLayers; ++layer) {
            SCOPED_TRACE(testing::Message() << "ports[0]=" << int{c.ports[0]}
                                            << " nLayers=" << g.nLayers << " layer=" << layer);
            EXPECT_EQ(ch_est::mlBasedLayerMultiplexing(g, layer), c.expected[layer]);
        }
    }
}

TEST(MlBasedDescriptorExpansionHost, WholeGroupCapacityFallbackAllowsLaterSmallerGroup)
{
    std::array<cuphyPuschRxUeGrpPrms_t, 10> groups{};
    groups.fill(group(2, 2));
    groups[7] = group(1, 2);
    groups[9] = group(1, 2);
    std::array<MlBasedGroupRoute, 10> routes{};
    static constexpr std::array<uint32_t, 4> plans{32, 64, 136, 273};
    ch_est::MlBasedAdmission admission{
        .sampleCapacity = ch_est::SampleCount{32}, .pilotCapacity = ch_est::PilotCount{52416}};
    for (std::size_t index = 0; index < groups.size(); ++index) {
        const auto& source = groups[index];
        routes[index] = ch_est::routeMlBasedGroup(
            {.layers = source.nLayers, .rxAntennas = 4, .prbs = 4,
             .dmrsOccasions = 2, .dmrsMaxLen = 1, .fp32Tensors = true}, plans, admission);
        if (routes[index].usesMl()) {
            const uint32_t samples = source.nLayers * 2U;
            admission.samples = ch_est::SampleCount{admission.samples.get() + samples};
            admission.pilots = ch_est::PilotCount{admission.pilots.get() + samples * 24U};
        }
    }
    ASSERT_FALSE(routes[8].usesMl());
    ASSERT_TRUE(routes[9].usesMl());
    MlBasedSlotStaging staging{};
    ASSERT_EQ(ch_est::expandMlBasedDescriptors(groups, routes, staging), CUPHY_STATUS_SUCCESS);
    EXPECT_EQ(staging.activeLen, 32U);
    EXPECT_EQ(staging.planCount[0], 32U);
    EXPECT_EQ(staging.firstOccasionCount[0], 16U);
    EXPECT_EQ(staging.firstOccasionIndices[15], 30U);
    EXPECT_EQ(staging.descs[30].layer_idx, 0);
    EXPECT_EQ(staging.descs[31].dmrs_sym_first, 1);
}

TEST(MlBasedDescriptorExpansionHost, EmptyAndAllFallbackClearPreviousWindow)
{
    MlBasedSlotStaging staging{};
    const std::array groups{group(2, 2)};
    const std::array<MlBasedGroupRoute, 1> admitted{{{.plan = 3}}};
    ASSERT_EQ(ch_est::expandMlBasedDescriptors(groups, admitted, staging), CUPHY_STATUS_SUCCESS);
    const std::array<MlBasedGroupRoute, 1> fallback{{{
        .reasons = static_cast<uint32_t>(ch_est::MlBasedFallbackReason::layers)}}};
    ASSERT_EQ(ch_est::expandMlBasedDescriptors(groups, fallback, staging), CUPHY_STATUS_SUCCESS);
    EXPECT_EQ(staging.activeLen, 0U);
    EXPECT_EQ(staging.activePlanMask, 0U);
    EXPECT_EQ(staging.planCount, (std::array<uint32_t, 4>{}));
    EXPECT_EQ(staging.firstOccasionCount, (std::array<uint32_t, 4>{}));
    EXPECT_EQ(staging.firstOccasionIndices, (std::array<uint32_t, 32>{}));
    ASSERT_EQ(ch_est::expandMlBasedDescriptors(groups, admitted, staging), CUPHY_STATUS_SUCCESS);
    ASSERT_EQ(ch_est::expandMlBasedDescriptors({}, {}, staging), CUPHY_STATUS_SUCCESS);
    EXPECT_EQ(staging.activeLen, 0U);
    EXPECT_EQ(staging.activePlanMask, 0U);
    EXPECT_EQ(staging.descs.front().ls_addr, nullptr);
    EXPECT_EQ(staging.firstOccasionCount, (std::array<uint32_t, 4>{}));
}

TEST(MlBasedDescriptorExpansionHost, InvalidExpansionLeavesEntireStagingUntouched)
{
    std::array groups{group(2, 2)};
    std::array<MlBasedGroupRoute, 1> routes{{{.plan = 0}}};
    MlBasedSlotStaging staging{};
    ASSERT_EQ(ch_est::expandMlBasedDescriptors(groups, routes, staging), CUPHY_STATUS_SUCCESS);
    std::array<std::byte, sizeof(staging)> before{};
    std::memcpy(before.data(), &staging, sizeof(staging));
    const auto rejects = [&](const std::span<const cuphyPuschRxUeGrpPrms_t> candidateGroups,
                             const std::span<const MlBasedGroupRoute> candidateRoutes) {
        EXPECT_EQ(ch_est::expandMlBasedDescriptors(candidateGroups, candidateRoutes, staging),
                  CUPHY_STATUS_INVALID_ARGUMENT);
        EXPECT_EQ(std::memcmp(before.data(), &staging, sizeof(staging)), 0);
    };
    rejects(groups, {});
    routes[0].plan.reset();
    rejects(groups, routes);
    routes[0].plan = ch_est::kMlBasedPlanCount;
    rejects(groups, routes);
    routes[0].plan = 0;
    for (const uint8_t layers : {uint8_t{0}, uint8_t{3}}) {
        groups[0].nLayers = layers;
        rejects(groups, routes);
    }
    groups[0] = group(2, 3);
    rejects(groups, routes);
    groups[0] = group(2, 2);
    for (const uint16_t prbs : {uint16_t{0}, uint16_t{274}}) {
        groups[0].nPrb = prbs;
        rejects(groups, routes);
    }
    std::array<cuphyPuschRxUeGrpPrms_t, 9> overCapacity{};
    overCapacity.fill(group(2, 2));
    std::array<MlBasedGroupRoute, 9> admitted{};
    admitted.fill(MlBasedGroupRoute{.plan = 0});
    rejects(overCapacity, admitted);
    std::array<cuphyPuschRxUeGrpPrms_t, MAX_N_USER_GROUPS_SUPPORTED + 1> tooMany{};
    std::array<MlBasedGroupRoute, MAX_N_USER_GROUPS_SUPPORTED + 1> allFallback{};
    allFallback.fill(MlBasedGroupRoute{
        .reasons = static_cast<uint32_t>(ch_est::MlBasedFallbackReason::layers)});
    rejects(tooMany, allFallback);
}

} // namespace

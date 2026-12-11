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

#include "cuphy_api.h"
#include "pusch_graph_blueprint.hpp"

namespace
{

using UciBackend    = PuschGraphBlueprint::UciBackend;
using EqInputSource = PuschGraphBlueprint::EqInputSource;

// Named fields avoid swappable adjacent uint8_t / uint32_t parameters.
struct MakeStatArgs
{
    uint8_t  split{};
    uint8_t  kernel_sel{};
    uint8_t  uci_kernel_sel{};
    uint32_t delay_us{};
};

[[nodiscard]] cuphyPuschStatPrms_t make_stat(MakeStatArgs const& args) noexcept
{
    cuphyPuschStatPrms_t stat{};
    stat.openRanFunctionalSplitOption = args.split;
    stat.kernelSelOption              = args.kernel_sel;
    stat.uciKernelSelOption           = args.uci_kernel_sel;
    stat.delayUs                      = args.delay_us;
    return stat;
}

} // namespace

TEST(PuschGraphBlueprintFrom, Builds72aPolicies)
{
    auto const bp = PuschGraphBlueprint::from(
        make_stat({.split = PUSCH_7_2_A, .kernel_sel = PUSCH_ALL, .uci_kernel_sel = PUSCH_UCI_ALL}));

    EXPECT_TRUE(bp.includeFrontEnd());
    EXPECT_TRUE(bp.includeFrontLoadedDmrs());
    EXPECT_TRUE(bp.rssiRsrpInUciOffload());
    EXPECT_TRUE(bp.copyTaEstimates());
    EXPECT_TRUE(bp.copySinrPrePostEq());
    EXPECT_TRUE(bp.allocateReeDiagInv());
    EXPECT_TRUE(bp.frontEndMeasurementsEnabled());
    EXPECT_FALSE(bp.equalizerInputIsExternal());
    EXPECT_FALSE(bp.usesOffloadingFullSlotGraph());
    EXPECT_TRUE(bp.usesStandardUciBackend());
    EXPECT_EQ(bp.eqInputSource(), EqInputSource::ChannelEstimate);
    EXPECT_EQ(bp.uciBackend(), UciBackend::Standard);
    EXPECT_TRUE(bp.buildsFrontEndStage(PUSCH_LEGACY_FULL_SLOT_PROC));
    EXPECT_FALSE(bp.buildsFrontEndStage(PUSCH_FRONT_LOADED_DMRS_FULL_SLOT_PROC));
}

TEST(PuschGraphBlueprintFrom, BuildsULPIAPolicies)
{
    auto const bp = PuschGraphBlueprint::from(
        make_stat({.split = PUSCH_ULPIA, .kernel_sel = PUSCH_ALL, .uci_kernel_sel = PUSCH_UCI_ALL}));

    EXPECT_FALSE(bp.includeFrontEnd());
    EXPECT_FALSE(bp.includeFrontLoadedDmrs());
    EXPECT_FALSE(bp.rssiRsrpInUciOffload());
    EXPECT_FALSE(bp.copyTaEstimates());
    EXPECT_FALSE(bp.copySinrPrePostEq());
    EXPECT_FALSE(bp.allocateReeDiagInv());
    EXPECT_FALSE(bp.frontEndMeasurementsEnabled());
    EXPECT_TRUE(bp.equalizerInputIsExternal());
    EXPECT_FALSE(bp.usesOffloadingFullSlotGraph());
    EXPECT_TRUE(bp.usesStandardUciBackend());
    EXPECT_EQ(bp.eqInputSource(), EqInputSource::External);
    EXPECT_EQ(bp.uciBackend(), UciBackend::Standard);
    EXPECT_FALSE(bp.buildsFrontEndStage(PUSCH_LEGACY_FULL_SLOT_PROC));
}

TEST(PuschGraphBlueprintFrom, UnsupportedSplitFallsBackTo72aPolicies)
{
    // An unknown split has no external ULPIA tensors, so it must get the
    // self-allocating topology rather than a ULPIA-shaped one.
    auto const bp = PuschGraphBlueprint::from(make_stat(
        {.split = PUSCH_MAX_SPLIT_MODES, .kernel_sel = PUSCH_ALL, .uci_kernel_sel = PUSCH_UCI_ALL}));

    EXPECT_TRUE(bp.includeFrontEnd());
    EXPECT_TRUE(bp.includeFrontLoadedDmrs());
    EXPECT_TRUE(bp.rssiRsrpInUciOffload());
    EXPECT_TRUE(bp.copyTaEstimates());
    EXPECT_TRUE(bp.copySinrPrePostEq());
    EXPECT_TRUE(bp.allocateReeDiagInv());
    EXPECT_TRUE(bp.frontEndMeasurementsEnabled());
    EXPECT_FALSE(bp.equalizerInputIsExternal());
    EXPECT_EQ(bp.eqInputSource(), EqInputSource::ChannelEstimate);
    EXPECT_EQ(bp.uciBackend(), UciBackend::Standard);
    EXPECT_FALSE(bp.skipGraphLaunch());
    EXPECT_FALSE(bp.forceDisableSoftDemap());
}

TEST(PuschGraphBlueprintFrom, UnsupportedSplitStillDerivesUciBackend)
{
    // uciBackend / EH routing come from the kernel selectors, not the split.
    auto const bp = PuschGraphBlueprint::from(make_stat(
        {.split          = PUSCH_MAX_SPLIT_MODES,
         .kernel_sel     = PUSCH_NO_SD_DERATE_MATCHING_FEC,
         .uci_kernel_sel = PUSCH_UCI_ALL,
         .delay_us       = 0}));

    EXPECT_EQ(bp.uciBackend(), UciBackend::Offloading);
    EXPECT_TRUE(bp.usesOffloadingFullSlotGraph());
    EXPECT_FALSE(bp.usesStandardUciBackend());
    // Front end present ⇒ soft demap stays enabled and graphs still launch.
    EXPECT_FALSE(bp.forceDisableSoftDemap());
    EXPECT_FALSE(bp.skipGraphLaunch());
    EXPECT_FALSE(bp.useStandardEarlyHarqGraph());
}

TEST(PuschGraphBlueprintFrom, SelectsOffloadingBackendWhenNotAllAll)
{
    auto const bp = PuschGraphBlueprint::from(make_stat(
        {.split          = PUSCH_7_2_A,
         .kernel_sel     = PUSCH_NO_SD_DERATE_MATCHING_FEC,
         .uci_kernel_sel = PUSCH_UCI_NO_UCI}));
    EXPECT_EQ(bp.uciBackend(), UciBackend::Offloading);
    EXPECT_TRUE(bp.usesOffloadingFullSlotGraph());
    EXPECT_FALSE(bp.usesStandardUciBackend());
}

TEST(PuschGraphBlueprintFrom, NoSdNormalizesUciToNoUci)
{
    // Matches PuschRx ctor: NO_SD forces UCI_NO_UCI for skipGraphLaunch / EH routing.
    auto const bp = PuschGraphBlueprint::from(make_stat(
        {.split          = PUSCH_ULPIA,
         .kernel_sel     = PUSCH_NO_SD_DERATE_MATCHING_FEC,
         .uci_kernel_sel = PUSCH_UCI_ALL,
         .delay_us       = 0}));
    EXPECT_TRUE(bp.skipGraphLaunch());
    EXPECT_FALSE(bp.useStandardEarlyHarqGraph());
}

TEST(PuschGraphBlueprintSkipGraphLaunch, TrueOnlyForULPIANoSdNoUciZeroDelay)
{
    auto const bp_skip = PuschGraphBlueprint::from(make_stat(
        {.split          = PUSCH_ULPIA,
         .kernel_sel     = PUSCH_NO_SD_DERATE_MATCHING_FEC,
         .uci_kernel_sel = PUSCH_UCI_NO_UCI,
         .delay_us       = 0}));
    EXPECT_TRUE(bp_skip.skipGraphLaunch());

    auto const bp_delay = PuschGraphBlueprint::from(make_stat(
        {.split          = PUSCH_ULPIA,
         .kernel_sel     = PUSCH_NO_SD_DERATE_MATCHING_FEC,
         .uci_kernel_sel = PUSCH_UCI_NO_UCI,
         .delay_us       = 100}));
    EXPECT_FALSE(bp_delay.skipGraphLaunch());

    auto const bp_all = PuschGraphBlueprint::from(make_stat(
        {.split = PUSCH_ULPIA, .kernel_sel = PUSCH_ALL, .uci_kernel_sel = PUSCH_UCI_NO_UCI, .delay_us = 0}));
    EXPECT_FALSE(bp_all.skipGraphLaunch());

    // Raw UCI_ALL is normalized to NO_UCI under NO_SD (same as PuschRx).
    auto const bp_uci_normalized = PuschGraphBlueprint::from(make_stat(
        {.split          = PUSCH_ULPIA,
         .kernel_sel     = PUSCH_NO_SD_DERATE_MATCHING_FEC,
         .uci_kernel_sel = PUSCH_UCI_ALL,
         .delay_us       = 0}));
    EXPECT_TRUE(bp_uci_normalized.skipGraphLaunch());

    auto const bp72a = PuschGraphBlueprint::from(make_stat(
        {.split          = PUSCH_7_2_A,
         .kernel_sel     = PUSCH_NO_SD_DERATE_MATCHING_FEC,
         .uci_kernel_sel = PUSCH_UCI_NO_UCI,
         .delay_us       = 0}));
    EXPECT_FALSE(bp72a.skipGraphLaunch());
}

TEST(PuschGraphBlueprintForceDisableSoftDemap, OnlyULPIAWithNoSd)
{
    auto const bpULPIA_nosd = PuschGraphBlueprint::from(make_stat(
        {.split          = PUSCH_ULPIA,
         .kernel_sel     = PUSCH_NO_SD_DERATE_MATCHING_FEC,
         .uci_kernel_sel = PUSCH_UCI_ALL}));
    EXPECT_TRUE(bpULPIA_nosd.forceDisableSoftDemap());

    auto const bpULPIA_all = PuschGraphBlueprint::from(
        make_stat({.split = PUSCH_ULPIA, .kernel_sel = PUSCH_ALL, .uci_kernel_sel = PUSCH_UCI_ALL}));
    EXPECT_FALSE(bpULPIA_all.forceDisableSoftDemap());

    auto const bpULPIA_noderate = PuschGraphBlueprint::from(make_stat(
        {.split          = PUSCH_ULPIA,
         .kernel_sel     = PUSCH_NO_DERATE_MATCHING_FEC,
         .uci_kernel_sel = PUSCH_UCI_ALL}));
    EXPECT_FALSE(bpULPIA_noderate.forceDisableSoftDemap());

    auto const bp72a = PuschGraphBlueprint::from(make_stat(
        {.split          = PUSCH_7_2_A,
         .kernel_sel     = PUSCH_NO_SD_DERATE_MATCHING_FEC,
         .uci_kernel_sel = PUSCH_UCI_NO_UCI}));
    EXPECT_FALSE(bp72a.forceDisableSoftDemap());
}

struct UseStandardEarlyHarqCase
{
    uint8_t     split{};
    uint8_t     kernel_sel{};
    uint8_t     uci_kernel_sel{};
    bool        expect_standard{};
    const char* name{};
};

class UseStandardEarlyHarqTest : public ::testing::TestWithParam<UseStandardEarlyHarqCase>
{
};

TEST_P(UseStandardEarlyHarqTest, MatchesDocumentedRouting)
{
    auto const& tc = GetParam();
    auto const  bp = PuschGraphBlueprint::from(make_stat(
        {.split = tc.split, .kernel_sel = tc.kernel_sel, .uci_kernel_sel = tc.uci_kernel_sel}));
    EXPECT_EQ(bp.useStandardEarlyHarqGraph(), tc.expect_standard) << tc.name;
}

INSTANTIATE_TEST_SUITE_P(
    RoutingMatrix,
    UseStandardEarlyHarqTest,
    ::testing::Values(
        // Standard UCI backend always uses standard EH graph.
        UseStandardEarlyHarqCase{PUSCH_7_2_A, PUSCH_ALL, PUSCH_UCI_ALL, true, "72a_standard_backend"},
        UseStandardEarlyHarqCase{PUSCH_ULPIA, PUSCH_ALL, PUSCH_UCI_ALL, true, "ULPIA_standard_backend"},
        // ULPIA offloading + UCI-capable mode (-m 3 -R 1 -F 1 style): force standard EH.
        UseStandardEarlyHarqCase{PUSCH_ULPIA,
                                 PUSCH_NO_FEC,
                                 PUSCH_UCI_NO_POLAR,
                                 true,
                                 "ULPIA_offload_uci_capable_forces_standard_eh"},
        UseStandardEarlyHarqCase{PUSCH_ULPIA,
                                 PUSCH_NO_FEC,
                                 PUSCH_UCI_ALL,
                                 true,
                                 "ULPIA_offload_uci_all_forces_standard_eh"},
        // ULPIA offloading + UCI disabled / delay modes: keep offloading EH.
        UseStandardEarlyHarqCase{PUSCH_ULPIA,
                                 PUSCH_NO_SD_DERATE_MATCHING_FEC,
                                 PUSCH_UCI_NO_UCI,
                                 false,
                                 "ULPIA_offload_no_uci_keeps_offload_eh"},
        UseStandardEarlyHarqCase{PUSCH_ULPIA,
                                 PUSCH_NO_DERATE_MATCHING_FEC,
                                 PUSCH_UCI_NO_UCI_WITH_SEG,
                                 false,
                                 "ULPIA_offload_no_uci_with_seg_keeps_offload_eh"},
        // 7.2a offloading: keep offloading EH (front-end present).
        UseStandardEarlyHarqCase{PUSCH_7_2_A,
                                 PUSCH_NO_SD_DERATE_MATCHING_FEC,
                                 PUSCH_UCI_NO_UCI,
                                 false,
                                 "72a_offload_keeps_offload_eh"},
        // 7.2a + offloading + UCI-capable: still keep offloading EH. Unlike ULPIA,
        // includeFrontEnd() is true, so the !includeFrontEnd() && uci_capable
        // branch does not fire.
        UseStandardEarlyHarqCase{PUSCH_7_2_A,
                                 PUSCH_NO_FEC,
                                 PUSCH_UCI_NO_POLAR,
                                 false,
                                 "72a_offload_uci_capable_keeps_offload_eh"}),
    [](testing::TestParamInfo<UseStandardEarlyHarqCase> const& info) {
        return info.param.name;
    });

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

#include <array>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <vector>

#include "pusch_rx.hpp"
#include "uci_on_pusch/uciOnPusch_segLLRs0.hpp"
#include "uci_on_pusch/uciOnPusch_segLLRs2.hpp"

namespace
{

class PuschCsi2Validation : public ::testing::Test
{
protected:
    void SetUp() override
    {
        stat.enableCsiP2Fapiv3 = 1;
        stat.pCellStatPrms = &cellStat;
        cellStat.pPuschCellStatPrms = &puschStat;
        puschStat.nCsi2Maps = CUPHY_MAX_NUM_CSI2_SIZE_MAPS_PER_CELL;
        puschStat.pCsi2MapPrm = maps.data();
        puschStat.pCsi2MapBuffer = mapBuffer.data();
        puschStat.csi2MapBufferSize = static_cast<uint32_t>(mapBuffer.size());
        cellGroup.nUes = 1;
        cellGroup.nUeGrps = 1;
        cellGroup.pUePrms = &ue;
        cellGroup.pUeGrpPrms = &group;
        dyn.pCellGrpDynPrm = &cellGroup;
        dyn.pStatusOut = &status;
        ue.pUeGrpPrm = &group;
        ue.pUciPrms = &uci;
        ue.pduBitmap = 2;
        ue.nUeLayers = 1;
        ue.qamModOrder = 2;
        ue.targetCodeRate = 5120;
        ue.TBSize = 32;
        group.pCellPrm = &cell;
        group.nPrb = 10;
        group.nPuschSym = 14;
        derived.nLayers = 1;
        derived.nDataSym = 13;
        derived.nDmrsSyms = 1;
        derived.nDmrsCdmGrpsNoData = 2;
        derived.dmrsCnt = 1;
        derived.dmrsSymLoc[0] = 2;
        derived.dataCnt = 13;
        for(uint8_t symbol = 0, index = 0; symbol < 14; ++symbol)
        {
            if(symbol != 2) derived.dataSymLoc[index++] = symbol;
        }
        uci.alphaScaling = 3;
        uci.nBitsCsi1 = 8;
        uci.nCsi2Reports = 1;
        uci.pCalcCsi2SizePrms = reports.data();
        reports[0].nPart1Prms = 1;
        reports[0].prmSizes[0] = 1;
        ldpc.KbArray.resize(1);
        ldpc.parityNodesArray.resize(1);
    }

    /**
     * Expand one UE's host parameters without creating a CUDA context.
     *
     * @return The production parameter expansion status.
     */
    cuphyStatus_t expand()
    {
        return PuschRx::expandBackEndParameters(&dyn, &stat, &derived, &tb, ldpc, 1, 1);
    }

    bool standaloneRejects()
    {
        cuphyUciOnPuschCsi2CtrlHndl_t handle{};
        if(cuphyCreateUciOnPuschCsi2Ctrl(&handle) != CUPHY_STATUS_SUCCESS) return false;
        size_t bytes = 0, alignment = 0;
        if(cuphyUciOnPuschCsi2CtrlGetDescrInfo(&bytes, &alignment) != CUPHY_STATUS_SUCCESS) return false;
        std::vector<std::max_align_t> descriptor((bytes + sizeof(std::max_align_t) - 1) / sizeof(std::max_align_t));
        cuphyUciOnPuschOutOffsets_t offsets{};
        cuphyPolarUciSegPrm_t polarSeg{};
        std::array<cuphyPolarCwPrm_t, 2> polarCw{};
        cuphyRmCwPrm_t rm{};
        cuphySimplexCwPrm_t simplex{};
        cuphyUciOnPuschCsi2CtrlLaunchCfg_t launch{};
        uint8_t payload = 0;
        uint16_t index = 0, bits = 0;
        const auto result = cuphySetupUciOnPuschCsi2Ctrl(
            handle, 1, &index, &tb, &tb, &derived, &puschStat, &offsets,
            &payload, &bits, &polarSeg, polarCw.data(), &rm, &simplex, 0, 1,
            descriptor.data(), descriptor.data(), 0, &launch, nullptr);
        const auto destroyed = cuphyDestroyUciOnPuschCsi2Ctrl(handle);
        return result == CUPHY_STATUS_INVALID_ARGUMENT && destroyed == CUPHY_STATUS_SUCCESS;
    }

    cuphyPuschStatPrms_t stat{};
    cuphyCellStatPrm_t cellStat{};
    cuphyPuschCellStatPrm_t puschStat{};
    std::array<cuphyCsi2MapPrm_t, CUPHY_MAX_NUM_CSI2_SIZE_MAPS_PER_CELL> maps{};
    std::array<uint16_t, 1> mapBuffer{};
    cuphyPuschDynPrms_t dyn{};
    cuphyPuschCellGrpDynPrm_t cellGroup{};
    cuphyPuschUePrm_t ue{};
    cuphyPuschUeGrpPrm_t group{};
    cuphyPuschCellDynPrm_t cell{};
    cuphyPuschRxUeGrpPrms_t derived{};
    cuphyUciOnPuschPrm_t uci{};
    cuphyPuschStatusOut_t status{};
    std::array<cuphyCalcCsi2SizePrm_t, CUPHY_MAX_N_CSI2_REPORTS_PER_UE + 1> reports{};
    PerTbParams tb{};
    cuphyLDPCParams ldpc;
};

TEST_F(PuschCsi2Validation, CopiesSupportedBoundaryCountsAndValues)
{
    uci.nBitsCsi1 = 72;
    uci.nCsi2Reports = CUPHY_MAX_N_CSI2_REPORTS_PER_UE;
    for(uint16_t report = 0; report < uci.nCsi2Reports; ++report)
    {
        reports[report].nPart1Prms = CUPHY_MAX_N_CSI1_PRMS;
        reports[report].csi2sizeMapIdx = report;
        for(uint8_t param = 0; param < CUPHY_MAX_N_CSI1_PRMS; ++param)
        {
            reports[report].prmSizes[param] = param + 1;
            reports[report].prmOffsets[param] = static_cast<uint16_t>(report * 4 + param);
        }
    }
    ASSERT_EQ(expand(), CUPHY_STATUS_SUCCESS);
    ASSERT_EQ(tb.nCsi2Reports, uci.nCsi2Reports);
    for(uint16_t report = 0; report < uci.nCsi2Reports; ++report)
    {
        const auto& copied = tb.calcCsi2SizePrms[report];
        EXPECT_EQ(copied.nPart1Prms, CUPHY_MAX_N_CSI1_PRMS);
        EXPECT_EQ(copied.csi2sizeMapIdx, reports[report].csi2sizeMapIdx);
        for(uint8_t param = 0; param < CUPHY_MAX_N_CSI1_PRMS; ++param)
        {
            EXPECT_EQ(copied.prmSizes[param], reports[report].prmSizes[param]);
            EXPECT_EQ(copied.prmOffsets[param], reports[report].prmOffsets[param]);
        }
    }
}

TEST_F(PuschCsi2Validation, RejectsParameterReadOutsideCsi1Payload)
{
    for(const uint16_t offset : {uint16_t{8}, std::numeric_limits<uint16_t>::max()})
    {
        reports[0].prmOffsets[0] = offset;
        EXPECT_EQ(expand(), CUPHY_STATUS_INVALID_ARGUMENT);
    }
    reports[0].prmOffsets[0] = 7;
    reports[0].prmSizes[0] = 2;
    EXPECT_EQ(expand(), CUPHY_STATUS_INVALID_ARGUMENT);
}

TEST_F(PuschCsi2Validation, RejectsAggregateWiderThanMapIndex)
{
    uci.nBitsCsi1 = 32;
    reports[0].nPart1Prms = 2;
    reports[0].prmSizes[0] = 9;
    reports[0].prmSizes[1] = 8;
    reports[0].prmOffsets[1] = 9;
    EXPECT_EQ(expand(), CUPHY_STATUS_INVALID_ARGUMENT);
}

TEST_F(PuschCsi2Validation, RejectsMapIndexOutsideConfiguredCell)
{
    puschStat.nCsi2Maps = 1;
    reports[0].csi2sizeMapIdx = 1;
    EXPECT_EQ(expand(), CUPHY_STATUS_INVALID_ARGUMENT);
    reports[0].csi2sizeMapIdx = std::numeric_limits<uint16_t>::max();
    EXPECT_EQ(expand(), CUPHY_STATUS_INVALID_ARGUMENT);
}

TEST_F(PuschCsi2Validation, RejectsBetaOffsetOutsideLookupTable)
{
    for(const uint8_t beta : {uint8_t{CUPHY_BETA_OFFSET_CSI_TABLE_SIZE}, std::numeric_limits<uint8_t>::max()})
    {
        uci.betaOffsetCsi2 = beta;
        EXPECT_EQ(expand(), CUPHY_STATUS_INVALID_ARGUMENT);
    }
}

TEST_F(PuschCsi2Validation, AcceptsPayloadAndAggregateBoundaries)
{
    uci.betaOffsetCsi2 = CUPHY_BETA_OFFSET_CSI_TABLE_SIZE - 1;
    uci.nBitsCsi1 = 16;
    reports[0].prmSizes[0] = 16;
    reports[0].csi2sizeMapIdx = puschStat.nCsi2Maps - 1;
    EXPECT_EQ(expand(), CUPHY_STATUS_SUCCESS);
    reports[0].prmOffsets[0] = 16;
    reports[0].prmSizes[0] = 0; // No payload read for an empty parameter.
    EXPECT_EQ(expand(), CUPHY_STATUS_SUCCESS);
}

TEST_F(PuschCsi2Validation, StandaloneRejectsUnsafeReportCountsAndBetaOffset)
{
    tb.nCsi2Reports = CUPHY_MAX_N_CSI2_REPORTS_PER_UE + 1;
    EXPECT_EXIT(std::_Exit(standaloneRejects() ? 0 : 1), ::testing::ExitedWithCode(0), "");
    tb.nCsi2Reports = 1;
    tb.calcCsi2SizePrms[0].nPart1Prms = CUPHY_MAX_N_CSI1_PRMS + 1;
    EXPECT_EXIT(std::_Exit(standaloneRejects() ? 0 : 1), ::testing::ExitedWithCode(0), "");
    tb.nCsi2Reports = 0;
    tb.betaOffsetCsi2 = CUPHY_BETA_OFFSET_CSI_TABLE_SIZE;
    EXPECT_EXIT(std::_Exit(standaloneRejects() ? 0 : 1), ::testing::ExitedWithCode(0), "");
}

TEST_F(PuschCsi2Validation, StandaloneRejectsPayloadAndAggregateOverruns)
{
    tb.nBitsCsi1 = 16;
    tb.nCsi2Reports = 1;
    auto& report = tb.calcCsi2SizePrms[0];
    report.nPart1Prms = 1;
    report.prmOffsets[0] = 16;
    report.prmSizes[0] = 1;
    EXPECT_TRUE(standaloneRejects());
    report.prmOffsets[0] = 0;
    report.nPart1Prms = 2;
    report.prmSizes[0] = 8;
    report.prmSizes[1] = 9;
    EXPECT_TRUE(standaloneRejects());
    report.nPart1Prms = 0;
    report.csi2sizeMapIdx = CUPHY_MAX_NUM_CSI2_SIZE_MAPS_PER_CELL;
    EXPECT_TRUE(standaloneRejects());
}

TEST_F(PuschCsi2Validation, AcceptsZeroReportsWithNullArray)
{
    uci.nCsi2Reports = 0;
    uci.pCalcCsi2SizePrms = nullptr;
    ASSERT_EQ(expand(), CUPHY_STATUS_SUCCESS);
    EXPECT_EQ(tb.nCsi2Reports, 0);
}

TEST_F(PuschCsi2Validation, RejectsBackendGroupIndicesOutsideActiveGroups)
{
    // Keep inactive entries readable so only the declared active-group bound rejects them.
    std::vector<cuphyPuschUeGrpPrm_t> groups(MAX_N_USER_GROUPS_SUPPORTED, group);
    std::vector<cuphyPuschRxUeGrpPrms_t> derivedGroups(MAX_N_USER_GROUPS_SUPPORTED, derived);
    cellGroup.pUeGrpPrms = groups.data();
    for(const uint16_t index : {uint16_t{1}, uint16_t{MAX_N_USER_GROUPS_SUPPORTED - 1}})
    {
        ue.ueGrpIdx = index;
        ue.pUeGrpPrm = &groups[index];
        EXPECT_EQ(PuschRx::expandBackEndParameters(&dyn, &stat, derivedGroups.data(), &tb, ldpc, 1, 1),
                  CUPHY_STATUS_INVALID_ARGUMENT);
    }
}

TEST_F(PuschCsi2Validation, RejectsBackendUeWithNoActiveGroups)
{
    cellGroup.nUeGrps = 0;
    EXPECT_EQ(expand(), CUPHY_STATUS_INVALID_ARGUMENT);
}

TEST_F(PuschCsi2Validation, RejectsBackendGroupIndexBeyondScratchCapacity)
{
    cellGroup.nUeGrps = MAX_N_USER_GROUPS_SUPPORTED + 1;
    for(const uint16_t index : {uint16_t{MAX_N_USER_GROUPS_SUPPORTED},
                               std::numeric_limits<uint16_t>::max()})
    {
        ue.ueGrpIdx = index;
        // The index must be rejected before dereferencing the group back-reference.
        ue.pUeGrpPrm = nullptr;
        EXPECT_EXIT(std::_Exit(expand() == CUPHY_STATUS_INVALID_ARGUMENT ? 0 : 1),
                    ::testing::ExitedWithCode(0), "");
    }
}

TEST_F(PuschCsi2Validation, AcceptsBackendLastSupportedGroupIndex)
{
    std::vector<cuphyPuschUeGrpPrm_t> groups(MAX_N_USER_GROUPS_SUPPORTED);
    std::vector<cuphyPuschRxUeGrpPrms_t> derivedGroups(MAX_N_USER_GROUPS_SUPPORTED);
    groups.back() = group;
    derivedGroups.back() = derived;
    cellGroup.nUeGrps = MAX_N_USER_GROUPS_SUPPORTED;
    cellGroup.pUeGrpPrms = groups.data();
    ue.ueGrpIdx = MAX_N_USER_GROUPS_SUPPORTED - 1;
    ue.pUeGrpPrm = &groups.back();
    ASSERT_EQ(PuschRx::expandBackEndParameters(&dyn, &stat, derivedGroups.data(), &tb, ldpc, 1, 1),
              CUPHY_STATUS_SUCCESS);
    EXPECT_EQ(tb.userGroupIndex, MAX_N_USER_GROUPS_SUPPORTED - 1);
    EXPECT_EQ(tb.layer_map_array[0], 0);
}

TEST_F(PuschCsi2Validation, RejectsBackendInvalidGroupIndexOnLaterUe)
{
    std::array<cuphyPuschUePrm_t, 2> ues{ue, ue};
    std::array<PerTbParams, 2> tbs{};
    cellGroup.pUePrms = ues.data();
    cellGroup.nUes = 2;
    ldpc.KbArray.resize(2);
    ldpc.parityNodesArray.resize(2);
    ues[1].ueGrpIdx = cellGroup.nUeGrps;
    ues[1].pUeGrpPrm = nullptr;
    EXPECT_EXIT(std::_Exit(PuschRx::expandBackEndParameters(
                              &dyn, &stat, &derived, tbs.data(), ldpc, 2, 1) ==
                                  CUPHY_STATUS_INVALID_ARGUMENT ? 0 : 1),
                ::testing::ExitedWithCode(0), "");
}

TEST_F(PuschCsi2Validation, RejectsBackendLayerCountsOutsideArray)
{
    for(const uint8_t layers : {uint8_t{0}, uint8_t{MAX_N_LAYERS_PUSCH + 1},
                                std::numeric_limits<uint8_t>::max()})
    {
        ue.nUeLayers = layers;
        EXPECT_EXIT(std::_Exit(expand() == CUPHY_STATUS_INVALID_ARGUMENT ? 0 : 1),
                    ::testing::ExitedWithCode(0), "");
    }
}

TEST_F(PuschCsi2Validation, AcceptsBackendLayerArrayBoundary)
{
    ue.nUeLayers = MAX_N_LAYERS_PUSCH;
    derived.nLayers = MAX_N_LAYERS_PUSCH;
    ASSERT_EQ(expand(), CUPHY_STATUS_SUCCESS);
    for(uint32_t layer = 0; layer < MAX_N_LAYERS_PUSCH; ++layer)
        EXPECT_EQ(tb.layer_map_array[layer], layer);
}

TEST_F(PuschCsi2Validation, RejectsBackendMappingBeyondDerivedGroupLayers)
{
    ue.nUeLayers = 2;
    EXPECT_EQ(expand(), CUPHY_STATUS_INVALID_ARGUMENT);
}

TEST_F(PuschCsi2Validation, BoundsAccumulatedBackendLayerMapAcrossUes)
{
    std::array<cuphyPuschUePrm_t, 2> ues{ue, ue};
    std::array<PerTbParams, 2> tbs{};
    cellGroup.pUePrms = ues.data();
    cellGroup.nUes = 2;
    ldpc.KbArray.resize(2);
    ldpc.parityNodesArray.resize(2);
    derived.nLayers = MAX_N_LAYERS_PUSCH;
    ues[0].nUeLayers = 4;
    ues[1].nUeLayers = 4;
    ASSERT_EQ(PuschRx::expandBackEndParameters(&dyn, &stat, &derived, tbs.data(), ldpc, 2, 1),
              CUPHY_STATUS_SUCCESS);
    for(uint32_t layer = 0; layer < 4; ++layer)
    {
        EXPECT_EQ(tbs[0].layer_map_array[layer], layer);
        EXPECT_EQ(tbs[1].layer_map_array[layer], layer + 4);
    }
    derived.nLayers = 1;
    ues[0].nUeLayers = 1;
    ues[1].nUeLayers = 1;
    EXPECT_EQ(PuschRx::expandBackEndParameters(&dyn, &stat, &derived, tbs.data(), ldpc, 2, 1),
              CUPHY_STATUS_INVALID_ARGUMENT);
}

TEST_F(PuschCsi2Validation, AcceptsZeroParameters)
{
    reports[0].nPart1Prms = 0;
    ASSERT_EQ(expand(), CUPHY_STATUS_SUCCESS);
    EXPECT_EQ(tb.calcCsi2SizePrms[0].nPart1Prms, 0);
}

TEST_F(PuschCsi2Validation, RejectsOversizedReportCounts)
{
    for(const uint16_t count : {static_cast<uint16_t>(CUPHY_MAX_N_CSI2_REPORTS_PER_UE + 1),
                                std::numeric_limits<uint16_t>::max()})
    {
        uci.nCsi2Reports = count;
        // Exercise the capacity check with a readable source for one-past-limit.
        // The maximum count uses null to also check rejection before array access.
        uci.pCalcCsi2SizePrms = count == reports.size() ? reports.data() : nullptr;
        EXPECT_EXIT(std::_Exit(expand() == CUPHY_STATUS_INVALID_ARGUMENT ? 0 : 1),
                    ::testing::ExitedWithCode(0), "");
    }
}

TEST_F(PuschCsi2Validation, RejectsMissingReportArray)
{
    uci.pCalcCsi2SizePrms = nullptr;
    EXPECT_EXIT(std::_Exit(expand() == CUPHY_STATUS_INVALID_ARGUMENT ? 0 : 1),
                ::testing::ExitedWithCode(0), "");
}

TEST_F(PuschCsi2Validation, RejectsMissingUciParameters)
{
    ue.pUciPrms = nullptr;
    EXPECT_EXIT(std::_Exit(expand() == CUPHY_STATUS_INVALID_ARGUMENT ? 0 : 1),
                ::testing::ExitedWithCode(0), "");
}

TEST_F(PuschCsi2Validation, RejectsMissingUciParametersWhenFapiV3IsDisabled)
{
    stat.enableCsiP2Fapiv3 = 0;
    ue.pUciPrms = nullptr;
    EXPECT_EXIT(std::_Exit(expand() == CUPHY_STATUS_INVALID_ARGUMENT ? 0 : 1),
                ::testing::ExitedWithCode(0), "");
}

TEST_F(PuschCsi2Validation, RejectsOversizedParameterCountInLastReport)
{
    uci.nCsi2Reports = CUPHY_MAX_N_CSI2_REPORTS_PER_UE;
    for(const uint8_t count : {static_cast<uint8_t>(CUPHY_MAX_N_CSI1_PRMS + 1),
                               std::numeric_limits<uint8_t>::max()})
    {
        reports[uci.nCsi2Reports - 1].nPart1Prms = count;
        EXPECT_EXIT(std::_Exit(expand() == CUPHY_STATUS_INVALID_ARGUMENT ? 0 : 1),
                    ::testing::ExitedWithCode(0), "");
    }
}

TEST_F(PuschCsi2Validation, SkipsCsi2MetadataWhenFapiV3IsDisabled)
{
    stat.enableCsiP2Fapiv3 = 0;
    uci.pCalcCsi2SizePrms = nullptr;
    EXPECT_EQ(expand(), CUPHY_STATUS_SUCCESS);
}

TEST_F(PuschCsi2Validation, SkipsCsi2MetadataWhenUciIsAbsent)
{
    ue.pduBitmap = 1;
    ue.pUciPrms = nullptr;
    EXPECT_EQ(expand(), CUPHY_STATUS_SUCCESS);
}

class PuschSymbolSafety : public ::testing::Test
{
protected:
    void SetUp() override
    {
        dyn.pCellGrpDynPrm = &cellGroup;
        dyn.pStatusOut = &status;
        cellGroup.nUeGrps = 1;
        cellGroup.nUes = 1;
        cellGroup.pUeGrpPrms = &group;
        cellGroup.pUePrms = &ue;
        stat.pCellStatPrms = &cellStat;
        cellStat.nRxAnt = 1;
        group.pCellPrm = &cell;
        group.pDmrsDynPrm = &dmrs;
        group.nPrb = 10;
        group.nPuschSym = 14;
        group.dmrsSymLocBmsk = 1U << 2;
        group.nUes = 1;
        group.pUePrmIdxs = &ueIndex;
        ue.nUeLayers = 1;
        ue.dmrsPortBmsk = 1;
        dmrs.dmrsMaxLen = 1;
        dmrs.nDmrsCdmGrpsNoData = 1;
    }

    /**
     * Exercise production expansion directly, without exception translation.
     * @return The expansion status.
     */
    cuphyStatus_t expand()
    {
        bool frontLoaded = true;
        uint8_t maxDmrsLen = 0;
        return PuschRx::expandFrontEndParameters(
            &dyn, &stat, &derived, frontLoaded, maxDmrsLen, 0, 273, maxPrb);
    }

    /**
     * Submit a malformed derived group through the public standalone API.
     * @param[in] expectedSymbols Expected symbol count in the host descriptor.
     * @return True when setup rejects it before touching CUDA and publishes only the expected count.
     */
    bool rejectedBySegLLRs2(uint8_t expectedSymbols = 0)
    {
        cuphyUciOnPuschSegLLRs2Hndl_t handle{};
        if(cuphyCreateUciOnPuschSegLLRs2(&handle) != CUPHY_STATUS_SUCCESS) return false;
        size_t bytes = 0, alignment = 0;
        if(cuphyUciOnPuschSegLLRs2GetDescrInfo(&bytes, &alignment) != CUPHY_STATUS_SUCCESS) return false;
        std::vector<std::max_align_t> descriptor((bytes + sizeof(std::max_align_t) - 1) / sizeof(std::max_align_t));
        PerTbParams tb{};
        uint16_t index = 0;
        cuphyTensorPrm_t tensor{}; // Must not be dereferenced for invalid symbol metadata.
        cuphyUciOnPuschSegLLRs2LaunchCfg_t launch{};
        const auto result = cuphySetupUciOnPuschSegLLRs2(
            handle, 1, &index, &tb, &tb, 1, &tensor, &derived, &derived,
            descriptor.data(), descriptor.data(), 0, &launch, nullptr);
        const auto destroyed = cuphyDestroyUciOnPuschSegLLRs2(handle);
        const auto* output = reinterpret_cast<const uciOnPuschSegLLRs2DynDescr_t*>(descriptor.data());
        return result == CUPHY_STATUS_INVALID_ARGUMENT && destroyed == CUPHY_STATUS_SUCCESS &&
               output->harqAndCsi1RePrmsArray[0].nSym == expectedSymbols;
    }

    /**
     * Exercise segLLRs0 through the public API with a valid tensor descriptor.
     * @param[in] expectedStatus Expected setup result.
     * @param[in] expectedSymbols Expected host-grid length for successful setup.
     * @return True when setup and cleanup match the expected results.
     */
    bool checkSegLLRs0(cuphyStatus_t expectedStatus, uint8_t expectedSymbols = 0)
    {
        cuphyUciOnPuschSegLLRs0Hndl_t handle{};
        if(cuphyCreateUciOnPuschSegLLRs0(&handle) != CUPHY_STATUS_SUCCESS) return false;
        size_t bytes = 0, alignment = 0;
        const auto info = cuphyUciOnPuschSegLLRs0GetDescrInfo(&bytes, &alignment);
        if(info != CUPHY_STATUS_SUCCESS)
        {
            (void)cuphyDestroyUciOnPuschSegLLRs0(handle);
            return false;
        }
        std::vector<std::max_align_t> descriptor((bytes + sizeof(std::max_align_t) - 1) / sizeof(std::max_align_t));
        PerTbParams tb{};
        tb.Nl = 1;
        tb.Qm = 2;
        uint16_t index = 0;
        cuphyTensorPrm_t tensor{};
        const int dimensions[] = {1, 1, 1};
        const auto created = cuphyCreateTensorDescriptor(&tensor.desc);
        const auto configured = created == CUPHY_STATUS_SUCCESS ?
            cuphySetTensorDescriptor(tensor.desc, CUPHY_R_16F, 3, dimensions, nullptr, 0) : created;
        cuphyUciOnPuschSegLLRs0LaunchCfg_t launch{};
        const auto result = configured == CUPHY_STATUS_SUCCESS ? cuphySetupUciOnPuschSegLLRs0(
            handle, 1, &index, &tb, &tb, 1, &tensor, &derived, &derived, SEG_ALL_UCI,
            descriptor.data(), descriptor.data(), 0, &launch, nullptr) : configured;
        const auto destroyedTensor = cuphyDestroyTensorDescriptor(tensor.desc);
        const auto destroyed = cuphyDestroyUciOnPuschSegLLRs0(handle);
        const auto* output = reinterpret_cast<const uciOnPuschSegLLRs0DynDescr_t*>(descriptor.data());
        return created == CUPHY_STATUS_SUCCESS && configured == CUPHY_STATUS_SUCCESS &&
               result == expectedStatus && destroyed == CUPHY_STATUS_SUCCESS &&
               destroyedTensor == CUPHY_STATUS_SUCCESS &&
               (expectedStatus != CUPHY_STATUS_SUCCESS || output->perUciPrmsArray[0].nSym == expectedSymbols);
    }

    cuphyPuschDynPrms_t dyn{};
    cuphyPuschStatPrms_t stat{};
    cuphyPuschCellGrpDynPrm_t cellGroup{};
    cuphyPuschUeGrpPrm_t group{};
    cuphyPuschUePrm_t ue{};
    cuphyPuschCellDynPrm_t cell{};
    cuphyCellStatPrm_t cellStat{};
    cuphyPuschDmrsPrm_t dmrs{};
    cuphyPuschStatusOut_t status{};
    cuphyPuschRxUeGrpPrms_t derived{};
    uint16_t ueIndex = 0;
    uint32_t maxPrb = 0;
};

TEST_F(PuschSymbolSafety, ReturnsMaximumPrbCountAcrossGroups)
{
    std::array<cuphyPuschUeGrpPrm_t, 2> groups{group, group};
    std::array<cuphyPuschRxUeGrpPrms_t, 2> derivedGroups{};
    cellGroup.nUeGrps = groups.size();
    cellGroup.pUeGrpPrms = groups.data();
    groups[1].nPrb = 20;
    bool frontLoaded = true;
    uint8_t maxDmrsLen = 0;
    ASSERT_EQ(PuschRx::expandFrontEndParameters(
                  &dyn, &stat, derivedGroups.data(), frontLoaded, maxDmrsLen, 0, 273, maxPrb),
              CUPHY_STATUS_SUCCESS);
    EXPECT_EQ(maxPrb, 20);
    EXPECT_EQ(derivedGroups[0].nPrb, 10);
    EXPECT_EQ(derivedGroups[1].nPrb, 20);
}

TEST_F(PuschSymbolSafety, PrbLimitFailurePreservesStatusDetails)
{
    group.nPrb = 274;
    maxPrb = 42;
    EXPECT_EQ(expand(), CUPHY_STATUS_VALUE_OUT_OF_RANGE);
    EXPECT_EQ(maxPrb, 0);
    EXPECT_EQ(status.status, cuphyPuschStatusType_t::CUPHY_PUSCH_STATUS_NPRBS_OUT_OF_RANGE);
    EXPECT_EQ(status.ueIdx, MAX_UINT16);
    EXPECT_EQ(status.cellPrmStatIdx, MAX_UINT16);
}

TEST_F(PuschSymbolSafety, ValidationFailureClearsMaximumPrbCount)
{
    ASSERT_EQ(expand(), CUPHY_STATUS_SUCCESS);
    EXPECT_EQ(maxPrb, group.nPrb);
    ue.nUeLayers = 0;
    EXPECT_EQ(expand(), CUPHY_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(maxPrb, 0);
}

TEST_F(PuschSymbolSafety, RejectsMissingDmrsParameters)
{
    group.pDmrsDynPrm = nullptr;
    EXPECT_EQ(expand(), CUPHY_STATUS_INVALID_ARGUMENT);
}

TEST_F(PuschSymbolSafety, RejectsUnsafeGroupMembership)
{
    group.nUes = CUPHY_PUSCH_RX_MAX_N_UE_PER_UE_GROUP + 1;
    EXPECT_EQ(expand(), CUPHY_STATUS_INVALID_ARGUMENT);
    group.nUes = 1;
    group.pUePrmIdxs = nullptr;
    EXPECT_EQ(expand(), CUPHY_STATUS_INVALID_ARGUMENT);
    group.pUePrmIdxs = &ueIndex;
    ueIndex = cellGroup.nUes;
    EXPECT_EQ(expand(), CUPHY_STATUS_INVALID_ARGUMENT);
}

TEST_F(PuschSymbolSafety, FullSlotAndFourDmrsSymbolsPreserveDerivedCounts)
{
    dmrs.dmrsMaxLen = 2;
    dmrs.dmrsAddlnPos = 1;
    group.dmrsSymLocBmsk = (1U << 2) | (1U << 3) | (1U << 10) | (1U << 11);
    ASSERT_EQ(expand(), CUPHY_STATUS_SUCCESS);
    EXPECT_EQ(derived.nDmrsSyms, 4);
    EXPECT_EQ(derived.dmrsCnt, 4);
    EXPECT_EQ(derived.nDataSym, 10);
    EXPECT_EQ(derived.dataCnt, 14);
    EXPECT_EQ(derived.dmrsSymLoc[3], 11);
}

TEST_F(PuschSymbolSafety, RejectsFrontendLayerCountsOutsideArray)
{
    for(const uint8_t layers : {uint8_t{0}, uint8_t{MAX_N_LAYERS_PUSCH + 1},
                                std::numeric_limits<uint8_t>::max()})
    {
        ue.nUeLayers = layers;
        EXPECT_EXIT(std::_Exit(expand() == CUPHY_STATUS_INVALID_ARGUMENT ? 0 : 1),
                    ::testing::ExitedWithCode(0), "");
    }
}

TEST_F(PuschSymbolSafety, RejectsFrontendGroupLayerOverflow)
{
    std::array<cuphyPuschUePrm_t, 2> ues{ue, ue};
    std::array<uint16_t, 2> indices{0, 1};
    cellGroup.pUePrms = ues.data();
    cellGroup.nUes = 2;
    group.nUes = 2;
    group.pUePrmIdxs = indices.data();
    ues[0].nUeLayers = 5;
    ues[0].dmrsPortBmsk = 0x1f;
    ues[1].nUeLayers = 4;
    ues[1].dmrsPortBmsk = 0xf0;
    EXPECT_EXIT(std::_Exit(expand() == CUPHY_STATUS_INVALID_ARGUMENT ? 0 : 1),
                ::testing::ExitedWithCode(0), "");
}

TEST_F(PuschSymbolSafety, RejectsFrontendPortAppendOverflow)
{
    std::array<cuphyPuschUePrm_t, 2> ues{ue, ue};
    std::array<uint16_t, 2> indices{0, 1};
    cellGroup.pUePrms = ues.data();
    cellGroup.nUes = 2;
    group.nUes = 2;
    group.pUePrmIdxs = indices.data();
    ues[0].dmrsPortBmsk = 0xff;
    EXPECT_EXIT(std::_Exit(expand() == CUPHY_STATUS_INVALID_ARGUMENT ? 0 : 1),
                ::testing::ExitedWithCode(0), "");
}

TEST_F(PuschSymbolSafety, RejectsFrontendUninitializedPortEntries)
{
    ue.nUeLayers = 2;
    EXPECT_EQ(expand(), CUPHY_STATUS_INVALID_ARGUMENT);
    ue.nUeLayers = 1;
    ue.dmrsPortBmsk = 0x100;
    EXPECT_EQ(expand(), CUPHY_STATUS_INVALID_ARGUMENT);
}

TEST_F(PuschSymbolSafety, RejectsFrontendUnsupportedPorts)
{
    // Port 0 matches the single layer, but ports 8..15 cannot be expanded.
    for(const uint16_t mask : {uint16_t{0x101}, uint16_t{0x201},
                               uint16_t{0x401}, uint16_t{0x801},
                               uint16_t{0x1001}, uint16_t{0x2001},
                               uint16_t{0x4001}, uint16_t{0x8001}})
    {
        ue.dmrsPortBmsk = mask;
        EXPECT_EQ(expand(), CUPHY_STATUS_INVALID_ARGUMENT);
    }
}

TEST_F(PuschSymbolSafety, RejectsFrontendPerUePortCountMismatch)
{
    std::array<cuphyPuschUePrm_t, 2> ues{ue, ue};
    std::array<uint16_t, 2> indices{0, 1};
    cellGroup.pUePrms = ues.data();
    cellGroup.nUes = 2;
    group.nUes = 2;
    group.pUePrmIdxs = indices.data();
    cellStat.nRxAnt = 2;
    // Each UE has one layer. Reject surplus ports and a group-wide count of
    // two that hides a missing port for the first UE.
    for(const auto& masks : {std::array<uint16_t, 2>{0x3, 0x4},
                             std::array<uint16_t, 2>{0x0, 0x3}})
    {
        ues[0].dmrsPortBmsk = masks[0];
        ues[1].dmrsPortBmsk = masks[1];
        EXPECT_EQ(expand(), CUPHY_STATUS_INVALID_ARGUMENT);
    }
}

TEST_F(PuschSymbolSafety, PreservesFrontendPerUeSparsePortMapping)
{
    std::array<cuphyPuschUePrm_t, 2> ues{ue, ue};
    std::array<uint16_t, 2> indices{0, 1};
    cellGroup.pUePrms = ues.data();
    cellGroup.nUes = 2;
    group.nUes = 2;
    group.pUePrmIdxs = indices.data();
    cellStat.nRxAnt = 2;
    ues[0].dmrsPortBmsk = 0x1;
    ues[1].dmrsPortBmsk = 0x4;
    ASSERT_EQ(expand(), CUPHY_STATUS_SUCCESS);
    EXPECT_EQ(derived.nLayers, 2);
    EXPECT_EQ(derived.dmrsPortIdxs[0], 0);
    EXPECT_EQ(derived.dmrsPortIdxs[1], 2);
    EXPECT_EQ(derived.ueGrpLayerToUeIdx[0], 0);
    EXPECT_EQ(derived.ueGrpLayerToUeIdx[1], 1);
}

TEST_F(PuschSymbolSafety, PreservesFrontendGroupLayerArrayBoundary)
{
    std::array<cuphyPuschUePrm_t, 2> ues{ue, ue};
    std::array<uint16_t, 2> indices{0, 1};
    cellGroup.pUePrms = ues.data();
    cellGroup.nUes = 2;
    group.nUes = 2;
    group.pUePrmIdxs = indices.data();
    cellStat.nRxAnt = MAX_N_LAYERS_PUSCH;
    ues[0].nUeLayers = 4;
    ues[0].dmrsPortBmsk = 0x0f;
    ues[1].nUeLayers = 4;
    ues[1].dmrsPortBmsk = 0xf0;
    ASSERT_EQ(expand(), CUPHY_STATUS_SUCCESS);
    EXPECT_EQ(derived.nLayers, MAX_N_LAYERS_PUSCH);
    for(uint32_t layer = 0; layer < MAX_N_LAYERS_PUSCH; ++layer)
    {
        EXPECT_EQ(derived.dmrsPortIdxs[layer], layer);
        EXPECT_EQ(derived.ueGrpLayerToUeIdx[layer], layer / 4);
        EXPECT_LT(derived.OCCIdx[layer], MAX_N_LAYERS_PUSCH);
    }
}

TEST_F(PuschSymbolSafety, OneCdmGroupAllowsZeroNonDmrsSymbols)
{
    group.puschStartSym = 13;
    group.nPuschSym = 1;
    group.dmrsSymLocBmsk = 1U << 13;
    ASSERT_EQ(expand(), CUPHY_STATUS_SUCCESS);
    EXPECT_EQ(derived.nDataSym, 0);
    EXPECT_EQ(derived.dataCnt, 1);
    EXPECT_EQ(derived.dataSymLoc[0], 13);
}

TEST_F(PuschSymbolSafety, RejectsSymbolSpansBeyondSlot)
{
    group.puschStartSym = 13;
    group.nPuschSym = 2;
    EXPECT_EXIT(std::_Exit(expand() == CUPHY_STATUS_INVALID_ARGUMENT ? 0 : 1),
                ::testing::ExitedWithCode(0), "");
    group.puschStartSym = 250;
    group.nPuschSym = 10;
    EXPECT_EXIT(std::_Exit(expand() == CUPHY_STATUS_INVALID_ARGUMENT ? 0 : 1),
                ::testing::ExitedWithCode(0), "");
}

TEST_F(PuschSymbolSafety, RejectsDmrsCountUnderflowOrArrayOverflow)
{
    dmrs.dmrsAddlnPos = 3;
    dmrs.dmrsMaxLen = 2;
    EXPECT_EXIT(std::_Exit(expand() == CUPHY_STATUS_INVALID_ARGUMENT ? 0 : 1),
                ::testing::ExitedWithCode(0), "");
    group.nPuschSym = 1;
    dmrs.dmrsAddlnPos = 0;
    EXPECT_EXIT(std::_Exit(expand() == CUPHY_STATUS_INVALID_ARGUMENT ? 0 : 1),
                ::testing::ExitedWithCode(0), "");
}

TEST_F(PuschSymbolSafety, RejectsBitmapThatDisagreesWithDerivedDmrsCount)
{
    group.dmrsSymLocBmsk |= 1U << 10;
    EXPECT_EXIT(std::_Exit(expand() == CUPHY_STATUS_INVALID_ARGUMENT ? 0 : 1),
                ::testing::ExitedWithCode(0), "");
}

TEST_F(PuschSymbolSafety, StandaloneRejectsCountsBeforeNarrowing)
{
    derived.nDataSym = 13;
    derived.nDmrsSyms = 257;
    derived.nDmrsCdmGrpsNoData = 1;
    EXPECT_EXIT(std::_Exit(rejectedBySegLLRs2() ? 0 : 1), ::testing::ExitedWithCode(0), "");
}

TEST_F(PuschSymbolSafety, StandaloneBuildsBoundaryAndZeroNonDmrsSymbolGrids)
{
    ASSERT_EQ(expand(), CUPHY_STATUS_SUCCESS);
    // Valid metadata reaches tensor validation with the complete host RE grid.
    // The null tensor is then rejected, so this exercises the C API without CUDA.
    EXPECT_TRUE(rejectedBySegLLRs2(14));
    group.puschStartSym = 13;
    group.nPuschSym = 1;
    group.dmrsSymLocBmsk = 1U << 13;
    ASSERT_EQ(expand(), CUPHY_STATUS_SUCCESS);
    EXPECT_TRUE(rejectedBySegLLRs2(1));
}

TEST_F(PuschSymbolSafety, StandaloneRejectsExcessiveTotal)
{
    derived.nDataSym = 14;
    derived.nDmrsSyms = 1;
    derived.nDmrsCdmGrpsNoData = 1;
    EXPECT_EXIT(std::_Exit(rejectedBySegLLRs2() ? 0 : 1), ::testing::ExitedWithCode(0), "");
}

TEST_F(PuschSymbolSafety, StandaloneRejectsRelativeDmrsIndexAtEndOrBeforeStart)
{
    derived.nDataSym = 3;
    derived.nDmrsSyms = 2;
    derived.nDmrsCdmGrpsNoData = 1;
    derived.dmrsCnt = 2;
    derived.dataCnt = 5;
    derived.dataSymLoc[0] = 2;
    derived.dmrsSymLoc[0] = 2;
    derived.dmrsSymLoc[1] = 7;
    EXPECT_EXIT(std::_Exit(rejectedBySegLLRs2() ? 0 : 1), ::testing::ExitedWithCode(0), "");
    derived.dmrsSymLoc[1] = 1;
    EXPECT_EXIT(std::_Exit(rejectedBySegLLRs2() ? 0 : 1), ::testing::ExitedWithCode(0), "");
}

TEST_F(PuschSymbolSafety, SegLLRs0RejectsCountsBeforeNarrowing)
{
    ASSERT_EQ(expand(), CUPHY_STATUS_SUCCESS);
    derived.nDataSym = 1;
    for(const uint16_t count : {uint16_t{0}, uint16_t{N_MAX_DMRS_SYMS + 1}, uint16_t{257}})
    {
        derived.nDmrsSyms = count;
        EXPECT_EXIT(std::_Exit(checkSegLLRs0(CUPHY_STATUS_INVALID_ARGUMENT) ? 0 : 1),
                    ::testing::ExitedWithCode(0), "");
    }
}

TEST_F(PuschSymbolSafety, SegLLRs0RejectsSymbolCountsOutsideArray)
{
    ASSERT_EQ(expand(), CUPHY_STATUS_SUCCESS);
    derived.nDataSym = MAX_ND_SUPPORTED;
    EXPECT_EXIT(std::_Exit(checkSegLLRs0(CUPHY_STATUS_INVALID_ARGUMENT) ? 0 : 1),
                ::testing::ExitedWithCode(0), "");
    derived.nDataSym = 0;
    derived.nDmrsCdmGrpsNoData = 2;
    EXPECT_EXIT(std::_Exit(checkSegLLRs0(CUPHY_STATUS_INVALID_ARGUMENT) ? 0 : 1),
                ::testing::ExitedWithCode(0), "");
}

TEST_F(PuschSymbolSafety, SegLLRs0RejectsInvalidDmrsLocations)
{
    ASSERT_EQ(expand(), CUPHY_STATUS_SUCCESS);
    derived.nDataSym = 3;
    derived.nDmrsSyms = 2;
    derived.dmrsCnt = 2;
    derived.dataCnt = 5;
    derived.dataSymLoc[0] = 2;
    derived.dmrsSymLoc[0] = 2;
    for(const uint8_t location : {uint8_t{1}, uint8_t{7}, uint8_t{OFDM_SYMBOLS_PER_SLOT}})
    {
        derived.dmrsSymLoc[1] = location;
        EXPECT_EXIT(std::_Exit(checkSegLLRs0(CUPHY_STATUS_INVALID_ARGUMENT) ? 0 : 1),
                    ::testing::ExitedWithCode(0), "");
    }
    derived.dmrsSymLoc[1] = 3;
    derived.dataSymLoc[0] = OFDM_SYMBOLS_PER_SLOT;
    EXPECT_EXIT(std::_Exit(checkSegLLRs0(CUPHY_STATUS_INVALID_ARGUMENT) ? 0 : 1),
                ::testing::ExitedWithCode(0), "");
    derived.dataSymLoc[0] = 2;
    derived.dmrsSymLoc[0] = OFDM_SYMBOLS_PER_SLOT;
    EXPECT_EXIT(std::_Exit(checkSegLLRs0(CUPHY_STATUS_INVALID_ARGUMENT) ? 0 : 1),
                ::testing::ExitedWithCode(0), "");
}

TEST_F(PuschSymbolSafety, SegLLRs0PreservesValidSymbolBoundaries)
{
    ASSERT_EQ(expand(), CUPHY_STATUS_SUCCESS);
    EXPECT_TRUE(checkSegLLRs0(CUPHY_STATUS_SUCCESS, OFDM_SYMBOLS_PER_SLOT));
    group.puschStartSym = OFDM_SYMBOLS_PER_SLOT - 1;
    group.nPuschSym = 1;
    group.dmrsSymLocBmsk = 1U << group.puschStartSym;
    ASSERT_EQ(expand(), CUPHY_STATUS_SUCCESS);
    EXPECT_TRUE(checkSegLLRs0(CUPHY_STATUS_SUCCESS, 1));
    dmrs.dmrsMaxLen = 2;
    dmrs.dmrsAddlnPos = 1;
    group.puschStartSym = 0;
    group.nPuschSym = OFDM_SYMBOLS_PER_SLOT;
    group.dmrsSymLocBmsk = (1U << 2) | (1U << 3) | (1U << 10) | (1U << 11);
    ASSERT_EQ(expand(), CUPHY_STATUS_SUCCESS);
    EXPECT_TRUE(checkSegLLRs0(CUPHY_STATUS_SUCCESS, OFDM_SYMBOLS_PER_SLOT));
    dmrs.nDmrsCdmGrpsNoData = 2;
    ASSERT_EQ(expand(), CUPHY_STATUS_SUCCESS);
    EXPECT_TRUE(checkSegLLRs0(CUPHY_STATUS_SUCCESS, OFDM_SYMBOLS_PER_SLOT - N_MAX_DMRS_SYMS));
}

} // namespace

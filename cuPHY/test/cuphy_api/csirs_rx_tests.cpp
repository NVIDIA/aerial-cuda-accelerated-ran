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

#include "cuphy_api.h"
#include "csirs_utils.hpp"
#include <gtest/gtest.h>
#include <array>
#include <memory>

namespace
{

class CsirsRxRowTest : public ::testing::TestWithParam<unsigned int>
{};

TEST_P(CsirsRxRowTest, SetupValidatesRowBeforeTableLookup)
{
    cuphyTracker_t tracker{};
    cuphyCellStatPrm_t cell{};
    cell.nPrbDlBwp = 24;
    cuphyCsirsStatPrms_t stat{};
    stat.pOutInfo = &tracker;
    stat.pCellStatPrms = &cell;
    stat.nCells = 1;
    stat.nMaxCellsPerSlot = 1;

    cuphyCsirsRxHndl_t handle{};
    ASSERT_EQ(cuphyCreateCsirsRx(&handle, &stat), CUPHY_STATUS_SUCCESS);
    const std::unique_ptr<cuphyCsirsRx, decltype(&cuphyDestroyCsirsRx)> pipeline(handle, cuphyDestroyCsirsRx);

    cuphyCsirsCellDynPrm_t dynamicCell{};
    dynamicCell.nRrcParams = 1;
    cuphyCsirsUeDynPrm_t ue{};
    ue.nRxAnt = 1;
    cuphyCsirsRrcDynPrm_t rrc{};
    rrc.row = GetParam();
    rrc.nRb = cell.nPrbDlBwp;
    rrc.freqDomain = 1;
    rrc.freqDensity = GetParam() == 1 ? 3 : 2;
    rrc.csiType = cuphyCsiType_t::NZP_CSI_RS;
    rrc.cdmType = GetParam() == 18 ? cuphyCdmType_t::CDM8_FD2_TD4 : cuphyCdmType_t::NO_CDM;

    // Setup consumes tensor addresses, but does not access their contents or launch kernels.
    cuphyTensorPrm_t inputTensor{};
    cuphyTensorPrm_t outputTensor{};
    uint16_t startPrb{};
    uint16_t sizePrb{};
    cuphyCsirsRxChEstBuffInfo_t outputInfo{};
    outputInfo.startPrb = &startPrb;
    outputInfo.sizePrb = &sizePrb;
    outputInfo.tChEstBuffer = &outputTensor;
    cuphyCsirsRxDataIn_t input{&inputTensor};
    cuphyCsirsRxDataOut_t output{&outputInfo};
    cuphyCsirsRxDynPrms_t dynamic{};
    dynamic.nCells = 1;
    dynamic.pCellParam = &dynamicCell;
    dynamic.nUes = 1;
    dynamic.pUeParam = &ue;
    dynamic.pRrcDynPrm = &rrc;
    dynamic.pDataIn = &input;
    dynamic.pDataOut = &output;
    dynamic.procModeBmsk = CSIRS_PROC_MODE_GRAPHS;

    // TS 38.211 table 7.4.1.5.3-1 has rows 1 through 18.
    const bool validRow = GetParam() >= 1 && GetParam() <= 18;
    EXPECT_EQ(cuphySetupCsirsRx(handle, &dynamic),
              validRow ? CUPHY_STATUS_SUCCESS : CUPHY_STATUS_INVALID_ARGUMENT);
    ASSERT_EQ(cudaStreamSynchronize(dynamic.cuStream), cudaSuccess);
    if(validRow)
    {
        EXPECT_EQ(outputInfo.nCsirs, 1);
        EXPECT_EQ(startPrb, 0);
        EXPECT_EQ(sizePrb, GetParam() == 1 ? 72 : 24);
    }
}

INSTANTIATE_TEST_SUITE_P(RowBoundaries, CsirsRxRowTest, ::testing::Values(0U, 1U, 18U, 19U));

TEST(CsirsRxCellMappingTest, ResolvesActiveCellsByStaticIndexAcrossSlots)
{
    cuphyTracker_t tracker{};
    std::array<cuphyCellStatPrm_t, 4> staticCells{};
    staticCells[1].nPrbDlBwp = 24;
    staticCells[3].nPrbDlBwp = 48;
    cuphyCsirsStatPrms_t stat{&tracker, staticCells.data(), 4, 2};
    cuphyCsirsRxHndl_t handle{};
    ASSERT_EQ(cuphyCreateCsirsRx(&handle, &stat), CUPHY_STATUS_SUCCESS);
    const std::unique_ptr<cuphyCsirsRx, decltype(&cuphyDestroyCsirsRx)> pipeline(handle, cuphyDestroyCsirsRx);

    std::array<cuphyCsirsCellDynPrm_t, 2> cells{{
        {.rrcParamsOffset = 1, .nRrcParams = 2, .cellPrmStatIdx = 3},
        {.rrcParamsOffset = 0, .nRrcParams = 1, .cellPrmStatIdx = 1},
    }};
    std::array<cuphyCsirsUeDynPrm_t, 3> ues{{{3, 1}, {1, 1}, {3, 1}}};
    std::array<cuphyCsirsRrcDynPrm_t, 3> rrc{};
    for(auto& param : rrc)
    {
        param.row = 2;
        param.nRb = 4;
        param.freqDomain = 1;
        param.freqDensity = 2;
        param.csiType = cuphyCsiType_t::NZP_CSI_RS;
        param.cdmType = cuphyCdmType_t::NO_CDM;
    }
    rrc[0].startRb = 2;
    rrc[1].startRb = 26;
    rrc[2].startRb = 38;

    std::array<cuphyTensorPrm_t, 3> inputs{};
    std::array<std::array<cuphyTensorPrm_t, 2>, 3> outputs{};
    std::array<std::array<uint16_t, 2>, 3> starts{}, sizes{};
    std::array<cuphyCsirsRxChEstBuffInfo_t, 3> info{};
    for(std::size_t i = 0; i < info.size(); ++i)
    {
        info[i].startPrb = starts[i].data();
        info[i].sizePrb = sizes[i].data();
        info[i].tChEstBuffer = outputs[i].data();
    }
    cuphyCsirsRxDataIn_t input{inputs.data()};
    cuphyCsirsRxDataOut_t output{info.data()};
    cuphyCsirsRxDynPrms_t dynamic{};
    dynamic.nCells = 2;
    dynamic.pCellParam = cells.data();
    dynamic.nUes = 3;
    dynamic.pUeParam = ues.data();
    dynamic.pRrcDynPrm = rrc.data();
    dynamic.pDataIn = &input;
    dynamic.pDataOut = &output;
    dynamic.procModeBmsk = CSIRS_PROC_MODE_GRAPHS;

    ASSERT_EQ(cuphySetupCsirsRx(handle, &dynamic), CUPHY_STATUS_SUCCESS);
    ASSERT_EQ(cudaStreamSynchronize(dynamic.cuStream), cudaSuccess);
    EXPECT_EQ(info[0].nCsirs, 2);
    EXPECT_EQ(info[1].nCsirs, 1);
    EXPECT_EQ(info[2].nCsirs, 2);
    EXPECT_EQ(starts[0], (std::array<uint16_t, 2>{26, 38}));
    EXPECT_EQ(starts[1][0], 2);
    EXPECT_EQ(starts[2], starts[0]);

    // Keep the active cell layout valid while testing an out-of-range UE reference.
    ues[0].cellPrmStatIdx = stat.nCells;
    EXPECT_EQ(cuphySetupCsirsRx(handle, &dynamic), CUPHY_STATUS_INVALID_ARGUMENT);
    ues[0].cellPrmStatIdx = cells[0].cellPrmStatIdx;

    // Only static cell 3 remains active. The old association with cell 1 must expire.
    dynamic.nCells = 1;
    dynamic.pRrcDynPrm = rrc.data() + 1;
    cells[0].rrcParamsOffset = 0;
    EXPECT_EQ(cuphySetupCsirsRx(handle, &dynamic), CUPHY_STATUS_INVALID_ARGUMENT);
    dynamic.nUes = 1;
    ASSERT_EQ(cuphySetupCsirsRx(handle, &dynamic), CUPHY_STATUS_SUCCESS);
    ASSERT_EQ(cudaStreamSynchronize(dynamic.cuStream), cudaSuccess);
    EXPECT_EQ(info[0].nCsirs, 2);
    EXPECT_EQ(starts[0], (std::array<uint16_t, 2>{26, 38}));

    // The UE cannot distinguish two dynamic entries with the same static index.
    dynamic.nCells = 2;
    dynamic.pRrcDynPrm = rrc.data();
    cells[1].rrcParamsOffset = 2;
    cells[1].cellPrmStatIdx = 3;
    EXPECT_EQ(cuphySetupCsirsRx(handle, &dynamic), CUPHY_STATUS_INVALID_ARGUMENT);
    cells[1].cellPrmStatIdx = 4;
    EXPECT_EQ(cuphySetupCsirsRx(handle, &dynamic), CUPHY_STATUS_INVALID_ARGUMENT);
}

TEST(CsirsRrcDerivationTest, DerivesFieldsForBothChannelDirections)
{
    struct Case
    {
        uint8_t row;
        uint8_t density;
        cuphyCsiType_t csiType;
        cuphyCdmType_t cdmType;
        uint8_t sequenceCount;
        uint8_t evenRb;
        float rho;
        float alpha;
        float beta;
        std::array<uint8_t, CUPHY_CSIRS_MAX_KI_INDEX_LENGTH> ki;
    };
    const Case cases[] = {
        {1, 3, cuphyCsiType_t::TRS, cuphyCdmType_t::NO_CDM, 1, 0, 3.0f, 3.0f, 2.0f, {1, 2}},
        {4, 2, cuphyCsiType_t::NZP_CSI_RS, cuphyCdmType_t::CDM2_FD, 2, 0, 1.0f, 2.0f, 2.0f, {4, 8}},
        {8, 0, cuphyCsiType_t::ZP_CSI_RS, cuphyCdmType_t::CDM4_FD2_TD2, 4, 1, 0.5f, 1.0f, 0.0f, {2, 4}},
        {18, 1, cuphyCsiType_t::NZP_CSI_RS, cuphyCdmType_t::CDM8_FD2_TD4, 8, 0, 0.5f, 1.0f, 2.0f, {2, 4}},
    };
    for(const auto& test : cases)
    {
        SCOPED_TRACE(static_cast<unsigned>(test.row));
        cuphyCsirsRrcDynPrm_t rrc{};
        rrc.row = test.row;
        rrc.freqDensity = test.density;
        rrc.freqDomain = 0b110; // Set bits 1 and 2, with row-specific scaling.
        rrc.csiType = test.csiType;
        rrc.cdmType = test.cdmType;
        rrc.beta = 2.0f;
        const auto result = cuphy::deriveCsirsRrcParams(rrc);
        ASSERT_TRUE(result.has_value()) << result.error();
        EXPECT_EQ(result->seqIndexCount, test.sequenceCount);
        EXPECT_EQ(result->genEvenRB, test.evenRb);
        EXPECT_FLOAT_EQ(result->rho, test.rho);
        EXPECT_FLOAT_EQ(result->alpha, test.alpha);
        EXPECT_FLOAT_EQ(result->beta, test.beta);
        EXPECT_EQ(result->ki, test.ki);
    }
}

TEST(CsirsRrcDerivationTest, RejectsInvalidRrcFields)
{
    cuphyCsirsRrcDynPrm_t rrc{};
    rrc.csiType = cuphyCsiType_t::NZP_CSI_RS;
    rrc.cdmType = cuphyCdmType_t::NO_CDM;
    rrc.freqDensity = 2;
    EXPECT_FALSE(cuphy::deriveCsirsRrcParams(rrc));
    rrc.row = 19;
    EXPECT_FALSE(cuphy::deriveCsirsRrcParams(rrc));
    rrc.row = 1;
    rrc.csiType = cuphyCsiType_t::TRS;
    EXPECT_FALSE(cuphy::deriveCsirsRrcParams(rrc));
    rrc.csiType = cuphyCsiType_t::NZP_CSI_RS;
    rrc.freqDensity = 4;
    EXPECT_FALSE(cuphy::deriveCsirsRrcParams(rrc));
    rrc.freqDensity = 3;
    rrc.cdmType = cuphyCdmType_t::MAX_CDM_TYPE;
    EXPECT_FALSE(cuphy::deriveCsirsRrcParams(rrc));
}

} // namespace

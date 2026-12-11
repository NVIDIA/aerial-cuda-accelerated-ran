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

#include <algorithm>
#include <cstdint>
#include <type_traits>

#include <gtest/gtest.h>

#include <wise_enum/wise_enum.h>

#include "slot_command/slot_command.hpp"
#include "slot_command_reset/slot_command_reset.hpp"
#include "slot_command_reset/slot_command_reset_traits.hpp"

namespace {

using slot_command_api::cell_group_command;
using slot_command_api::reset_active;
using slot_command_api::slot_reset_error;

// GROUP_RESET_TRAITS_COMPLETE and the PDCCH_DL/PDCCH_UL dedup identities
// (CANONICAL_CHANNEL and MEMBER equality) are static_assert'd in the header
// itself now, right where the trait specializations are defined, so every
// consumer is guarded at compile time -- not re-asserted here.
static_assert(slot_command_api::detail::RESETTABLE_GROUP_CHANNELS.size() == 10);
static_assert(std::is_same_v<
              slot_command_api::cell_group_channel_traits<slot_command_api::PDCCH_DL>::ParamsType,
              slot_command_api::pdcch_group_params>);

TEST(CellGroupCommand, DefaultConstructionAllocatesPerCellPucchState)
{
    const cell_group_command grp{};

    EXPECT_EQ(slot_command_api::MAX_CELLS_PER_CELL_GROUP, grp.pucch->dyn_pars.size());
}

TEST(CellGroupCommandReset, LegacyResetStillResetsUnregisteredChannelState)
{
    cell_group_command grp{};
    grp.pusch->cell_grp_info.nUes = 3;

    ASSERT_EQ(0U, static_cast<uint32_t>(grp.channel_array_size));
    grp.reset();

    EXPECT_EQ(0U, grp.pusch->cell_grp_info.nUes);
}

TEST(ChannelParamsReset, LegacyResetRemainsSeparateFromActivePayloadClearing)
{
    slot_command_api::pusch_params pusch{};
    slot_command_api::pdsch_params pdsch{};
    pusch.ue_info[0].rnti = 0x1234U;
    pdsch.ue_info[0].rnti = 0x5678U;

    pusch.reset();
    pdsch.reset();

    EXPECT_EQ(0x1234U, pusch.ue_info[0].rnti);
    EXPECT_EQ(0x5678U, pdsch.ue_info[0].rnti);
}

TEST(ChannelParamsReset, ActiveResetFallsBackToLegacyResetOnCorruptTopLevelCounts)
{
    slot_command_api::pusch_params pusch{};
    slot_command_api::pdsch_params pdsch{};
    pusch.ue_info[0].rnti = 0x1234U;
    pdsch.ue_info[0].rnti = 0x5678U;
    pusch.cell_grp_info.nUes =
        static_cast<uint16_t>(slot_command_api::MAX_PUSCH_UE_PER_TTI + 1);
    pdsch.cell_grp_info.nCells =
        static_cast<uint16_t>(slot_command_api::MAX_CELLS_PER_CELL_GROUP + 1);

    const auto pusch_result = reset_active(pusch);
    const auto pdsch_result = reset_active(pdsch);

    ASSERT_FALSE(pusch_result.has_value());
    ASSERT_FALSE(pdsch_result.has_value());
    EXPECT_EQ(slot_reset_error::corrupt_occupancy, pusch_result.error());
    EXPECT_EQ(slot_reset_error::corrupt_occupancy, pdsch_result.error());
    EXPECT_EQ(0U, pusch.cell_grp_info.nUes);
    EXPECT_EQ(0U, pdsch.cell_grp_info.nCells);
    EXPECT_EQ(0x1234U, pusch.ue_info[0].rnti);
    EXPECT_EQ(0x5678U, pdsch.ue_info[0].rnti);
}

TEST(CellGroupCommandReset, ActiveResetFallsBackToLegacyResetOnUnknownChannel)
{
    cell_group_command grp{};
    grp.pusch->cell_grp_info.nUes = 3;
    grp.channel_array_size = 1;
    grp.channels[0] = slot_command_api::CHANNEL_MAX;

    const auto result = reset_active(grp);

    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(slot_reset_error::unknown_channel, result.error());
    EXPECT_EQ(0U, static_cast<uint32_t>(grp.channel_array_size));
    // The unmapped channel has no reset trait to clear its live payload, so the
    // whole command falls back to the legacy reset instead of leaving pusch stale.
    EXPECT_EQ(0U, grp.pusch->cell_grp_info.nUes);
}

TEST(CellGroupCommandReset, ActiveResetStopsSweepAfterUnknownChannel)
{
    cell_group_command grp{};
    grp.pusch->cell_grp_info.nUes = 3;
    grp.channel_array_size        = 3;
    grp.channels[0]               = slot_command_api::CHANNEL_MAX;
    grp.channels[1]               = slot_command_api::PUSCH;
    grp.channels[2]               = slot_command_api::PDSCH;

    const auto result = reset_active(grp);

    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(slot_reset_error::unknown_channel, result.error());
    // The legacy fallback fills grp.channels with NONE; the sweep must not keep
    // reading that array and re-running the fallback for entries 1 and 2.
    EXPECT_EQ(0U, static_cast<uint32_t>(grp.channel_array_size));
    EXPECT_EQ(0U, grp.pusch->cell_grp_info.nUes);
}

TEST(ChannelParamsReset, PuschActiveResetClearsOnlyOccupiedRanges)
{
    slot_command_api::pusch_params params{};
    params.cell_grp_info.nCells  = 2;
    params.cell_grp_info.nUeGrps = 1;
    params.cell_grp_info.nUes    = 2;
    params.cell_index_list       = {7, 31};
    params.phy_cell_index_list   = {107, 131};
    params.scf_ul_tti_handle_list.push_back(9U);

    params.cell_dyn_info[0].cellPrmStatIdx = 10U;
    params.cell_dyn_info[1].cellPrmStatIdx = 11U;
    params.cell_dyn_info[2].cellPrmStatIdx = 12U;
    params.cell_ue_group_idx_start[0]       = 3U;
    params.cell_ue_group_idx_start[1]       = 4U;
    params.cell_ue_group_idx_start[2]       = 5U;
    params.nue_grps_per_cell[0]             = 1U;
    params.nue_grps_per_cell[1]             = 1U;
    params.nue_grps_per_cell[2]             = 7U;

    auto& live_group       = params.ue_grp_info[0];
    live_group.nUes        = 2U;
    live_group.startPrb    = 21U;
    live_group.pCellPrm    = &params.cell_dyn_info[1];
    params.ue_dmrs_info[0].dmrsScrmId = 22U;
    params.ue_index_info[0]            = 0U;
    params.ue_index_info[1]            = 1U;
    params.ue_index_info[2]            = 0x55U;
    params.ue_grp_info[1].startPrb     = 23U;

    params.ue_info[0].rnti       = 100U;
    params.ue_info[1].rnti       = 101U;
    params.ue_info[2].rnti       = 102U;
    params.uci_info[0].nBitsHarq = 4U;
    params.uci_info[0].nCsi2Reports = 2U;
    params.uci_info[1].nBitsHarq = 5U;
    params.uci_info[1].nCsi2Reports = 1U;
    params.uci_info[2].nBitsHarq = 6U;
    params.ue_tb_size[0]         = 1000U;
    params.ue_tb_size[1]         = 1001U;
    params.ue_tb_size[2]         = 1002U;
    params.csip2_v3_params[0].prmOffsets[0] = 30U;
    params.csip2_v3_params[1].prmOffsets[0] = 31U;
    params.csip2_v3_params[CUPHY_MAX_N_CSI2_REPORTS_PER_UE].prmOffsets[0] = 32U;
    params.csip2_v3_params[2 * CUPHY_MAX_N_CSI2_REPORTS_PER_UE].prmOffsets[0] = 33U;
    params.forcedNumCsi2Bits = 8U;

    const auto cell_capacity   = params.cell_index_list.capacity();
    const auto phy_capacity    = params.phy_cell_index_list.capacity();
    const auto handle_capacity = params.scf_ul_tti_handle_list.capacity();

    ASSERT_TRUE(reset_active(params).has_value());

    EXPECT_EQ(0U, params.cell_grp_info.nCells);
    EXPECT_EQ(0U, params.cell_grp_info.nUeGrps);
    EXPECT_EQ(0U, params.cell_grp_info.nUes);
    EXPECT_EQ(0U, params.cell_dyn_info[0].cellPrmStatIdx);
    EXPECT_EQ(0U, params.cell_dyn_info[1].cellPrmStatIdx);
    EXPECT_EQ(12U, params.cell_dyn_info[2].cellPrmStatIdx);
    EXPECT_EQ(0U, params.cell_ue_group_idx_start[0]);
    EXPECT_EQ(0U, params.cell_ue_group_idx_start[1]);
    EXPECT_EQ(5U, params.cell_ue_group_idx_start[2]);
    EXPECT_EQ(0U, params.nue_grps_per_cell[0]);
    EXPECT_EQ(0U, params.nue_grps_per_cell[1]);
    EXPECT_EQ(7U, params.nue_grps_per_cell[2]);
    EXPECT_EQ(0U, params.ue_grp_info[0].startPrb);
    EXPECT_EQ(0U, params.ue_grp_info[0].nUes);
    EXPECT_EQ(&params.ue_index_info[0], params.ue_grp_info[0].pUePrmIdxs);
    EXPECT_EQ(&params.ue_dmrs_info[0], params.ue_grp_info[0].pDmrsDynPrm);
    EXPECT_EQ(&params.cell_dyn_info[1], params.ue_grp_info[0].pCellPrm);
    EXPECT_EQ(0U, params.ue_dmrs_info[0].dmrsScrmId);
    EXPECT_EQ(0U, params.ue_index_info[0]);
    EXPECT_EQ(0U, params.ue_index_info[1]);
    EXPECT_EQ(0x55U, params.ue_index_info[2]);
    EXPECT_EQ(23U, params.ue_grp_info[1].startPrb);
    EXPECT_EQ(0U, params.ue_info[0].rnti);
    EXPECT_EQ(0U, params.ue_info[1].rnti);
    EXPECT_EQ(102U, params.ue_info[2].rnti);
    EXPECT_EQ(0U, params.uci_info[0].nBitsHarq);
    EXPECT_EQ(0U, params.uci_info[1].nBitsHarq);
    EXPECT_EQ(6U, params.uci_info[2].nBitsHarq);
    EXPECT_EQ(0U, params.ue_tb_size[0]);
    EXPECT_EQ(0U, params.ue_tb_size[1]);
    EXPECT_EQ(1002U, params.ue_tb_size[2]);
    EXPECT_EQ(0U, params.csip2_v3_params[0].prmOffsets[0]);
    EXPECT_EQ(0U, params.csip2_v3_params[1].prmOffsets[0]);
    EXPECT_EQ(0U, params.csip2_v3_params[CUPHY_MAX_N_CSI2_REPORTS_PER_UE].prmOffsets[0]);
    EXPECT_EQ(33U, params.csip2_v3_params[2 * CUPHY_MAX_N_CSI2_REPORTS_PER_UE].prmOffsets[0]);
    EXPECT_EQ(0U, params.forcedNumCsi2Bits);
    EXPECT_TRUE(params.cell_index_list.empty());
    EXPECT_TRUE(params.phy_cell_index_list.empty());
    EXPECT_TRUE(params.scf_ul_tti_handle_list.empty());
    EXPECT_EQ(cell_capacity, params.cell_index_list.capacity());
    EXPECT_EQ(phy_capacity, params.phy_cell_index_list.capacity());
    EXPECT_EQ(handle_capacity, params.scf_ul_tti_handle_list.capacity());
    EXPECT_EQ(&params.cell_dyn_info[0], params.cell_grp_info.pCellPrms);
    EXPECT_EQ(&params.ue_grp_info[0], params.cell_grp_info.pUeGrpPrms);
    EXPECT_EQ(&params.ue_info[0], params.cell_grp_info.pUePrms);
}

TEST(ChannelParamsReset, PuschActiveResetFallsBackToLegacyResetOnStalePCellPrm)
{
    constexpr std::uint16_t STALE_RNTI = 0x1234U;

    slot_command_api::pusch_params params{};
    params.cell_grp_info.nCells  = 1;
    params.cell_grp_info.nUeGrps = 1;
    params.cell_grp_info.nUes    = 1;
    params.ue_grp_info[0].nUes = 1;
    // nCells shrank to 1, but pCellPrm is stale, still pointing at the old index 1
    // -- outside the live [0, nCells) prefix.
    params.ue_grp_info[0].pCellPrm = &params.cell_dyn_info[1];
    params.ue_info[0].rnti = STALE_RNTI;

    const auto result = reset_active(params);

    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(slot_reset_error::corrupt_occupancy, result.error());
    // Legacy pusch_params::reset() never touches ue_info -- unlike the
    // active/occupancy path, it leaves per-UE payload stale.
    EXPECT_EQ(STALE_RNTI, params.ue_info[0].rnti);
}

TEST(ChannelParamsReset, PuschActiveResetFallsBackToLegacyResetOnCsi2ReportsOverflow)
{
    constexpr std::uint16_t STALE_RNTI = 0x1234U;

    slot_command_api::pusch_params params{};
    params.cell_grp_info.nCells  = 1;
    params.cell_grp_info.nUeGrps = 1;
    params.cell_grp_info.nUes    = 1;
    params.ue_grp_info[0].nUes = 1;
    params.uci_info[0].nCsi2Reports =
        static_cast<std::uint16_t>(CUPHY_MAX_N_CSI2_REPORTS_PER_UE + 1);
    params.ue_info[0].rnti = STALE_RNTI;

    const auto result = reset_active(params);

    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(slot_reset_error::corrupt_occupancy, result.error());
    // Legacy pusch_params::reset() never touches ue_info -- unlike the
    // active/occupancy path, it leaves per-UE payload stale.
    EXPECT_EQ(STALE_RNTI, params.ue_info[0].rnti);
}

TEST(ChannelParamsReset, PdschActiveResetClearsOnlyOccupiedRanges)
{
    slot_command_api::pdsch_params params{};
    params.cell_grp_info.nCells              = 2U;
    params.cell_grp_info.nUeGrps             = 1U;
    params.cell_grp_info.nUes                = 2U;
    params.cell_grp_info.nCws                = 2U;
    params.cell_grp_info.nCsiRsPrms          = 1U;
    params.cell_grp_info.nPrecodingMatrices  = 1U;
    params.num_csirs_info                    = 2U;
    params.cell_index_list                   = {5, 27};
    params.phy_cell_index_list               = {105, 127};

    params.cell_dyn_info[0].slotNum     = 10U;
    params.cell_dyn_info[1].slotNum     = 11U;
    params.cell_dyn_info[2].slotNum     = 12U;
    params.cell_metrics_info[0].nTBs    = 1U;
    params.cell_metrics_info[1].nTBs    = 2U;
    params.cell_metrics_info[2].nTBs    = 3U;
    params.nue_grps_per_cell[0]         = 1U;
    params.nue_grps_per_cell[1]         = 1U;
    params.nue_grps_per_cell[2]         = 7U;

    auto& live_group    = params.ue_grp_info[0];
    live_group.nUes     = 2U;
    live_group.startPrb = 20U;
    live_group.pCellPrm = &params.cell_dyn_info[1];
    params.ue_dmrs_info[0].nDmrsCdmGrpsNoData = 2U;
    params.ue_index_info[0]                    = 0U;
    params.ue_index_info[1]                    = 1U;
    params.ue_index_info[2]                    = 0x55U;
    params.ue_rb_bitmap[0][0]                  = 0xA5U;
    params.ue_grp_info[1].startPrb             = 21U;

    params.num_ra_type0_info[0]        = 2U;
    params.ra_type0_info[0][0].num_prb = 3U;
    params.ra_type0_info[1][0].num_prb = 4U;
    params.ra_type0_info[2][0].num_prb = 5U;
    params.num_ra_type0_info[1]        = 6U;

    params.ue_info[0].rnti         = 100U;
    params.ue_info[1].rnti         = 101U;
    params.ue_info[2].rnti         = 102U;
    params.ue_cw_info[0].tbSize    = 200U;
    params.ue_cw_info[1].tbSize    = 201U;
    params.ue_cw_info[2].tbSize    = 202U;
    params.ue_cw_index_info[0]     = 10U;
    params.ue_cw_index_info[1]     = 11U;
    params.ue_cw_index_info[2]     = 12U;
    uint8_t tb0{};
    uint8_t tb1{};
    uint8_t tb2{};
    params.ue_tb_ptr[0] = &tb0;
    params.ue_tb_ptr[1] = &tb1;
    params.ue_tb_ptr[2] = &tb2;

    params.csirs_info[0].row = 1U;
    params.csirs_info[1].row = 2U;
    params.csirs_info[2].row = 3U;
    params.pm_info[0].nPorts = 4U;
    params.pm_info[1].nPorts = 5U;
    params.pmw_idx_cache.push_back(99U);
    params.cell_grp_info.pPmwPrms = params.pm_info.data();

    const auto cell_capacity  = params.cell_index_list.capacity();
    const auto phy_capacity   = params.phy_cell_index_list.capacity();
    const auto pm_capacity    = params.pm_info.capacity();
    const auto cache_capacity = params.pmw_idx_cache.capacity();
    const auto pm_size        = params.pm_info.size();

    ASSERT_TRUE(reset_active(params).has_value());

    EXPECT_EQ(0U, params.cell_grp_info.nCells);
    EXPECT_EQ(0U, params.cell_grp_info.nUeGrps);
    EXPECT_EQ(0U, params.cell_grp_info.nUes);
    EXPECT_EQ(0U, params.cell_grp_info.nCws);
    EXPECT_EQ(0U, params.cell_grp_info.nCsiRsPrms);
    EXPECT_EQ(0U, params.cell_grp_info.nPrecodingMatrices);
    EXPECT_EQ(nullptr, params.cell_grp_info.pPmwPrms);
    EXPECT_EQ(0U, params.num_csirs_info);
    EXPECT_EQ(0U, params.cell_dyn_info[0].slotNum);
    EXPECT_EQ(0U, params.cell_dyn_info[1].slotNum);
    EXPECT_EQ(12U, params.cell_dyn_info[2].slotNum);
    EXPECT_EQ(0U, params.cell_metrics_info[0].nTBs);
    EXPECT_EQ(0U, params.cell_metrics_info[1].nTBs);
    EXPECT_EQ(3U, params.cell_metrics_info[2].nTBs);
    EXPECT_EQ(0U, params.nue_grps_per_cell[0]);
    EXPECT_EQ(0U, params.nue_grps_per_cell[1]);
    EXPECT_EQ(7U, params.nue_grps_per_cell[2]);
    EXPECT_EQ(0U, params.ue_grp_info[0].startPrb);
    EXPECT_EQ(0U, params.ue_grp_info[0].nUes);
    EXPECT_EQ(&params.ue_index_info[0], params.ue_grp_info[0].pUePrmIdxs);
    EXPECT_EQ(&params.ue_dmrs_info[0], params.ue_grp_info[0].pDmrsDynPrm);
    EXPECT_EQ(&params.ue_rb_bitmap[0][0], params.ue_grp_info[0].rbBitmap);
    EXPECT_EQ(&params.cell_dyn_info[1], params.ue_grp_info[0].pCellPrm);
    EXPECT_EQ(0U, params.ue_dmrs_info[0].nDmrsCdmGrpsNoData);
    EXPECT_EQ(0U, params.ue_index_info[0]);
    EXPECT_EQ(0U, params.ue_index_info[1]);
    EXPECT_EQ(0x55U, params.ue_index_info[2]);
    EXPECT_EQ(0U, params.ue_rb_bitmap[0][0]);
    EXPECT_EQ(21U, params.ue_grp_info[1].startPrb);
    EXPECT_EQ(0U, params.num_ra_type0_info[0]);
    EXPECT_EQ(0U, params.ra_type0_info[0][0].num_prb);
    EXPECT_EQ(0U, params.ra_type0_info[1][0].num_prb);
    EXPECT_EQ(5U, params.ra_type0_info[2][0].num_prb);
    EXPECT_EQ(6U, params.num_ra_type0_info[1]);
    EXPECT_EQ(0U, params.ue_info[0].rnti);
    EXPECT_EQ(0U, params.ue_info[1].rnti);
    EXPECT_EQ(102U, params.ue_info[2].rnti);
    EXPECT_EQ(0U, params.ue_cw_info[0].tbSize);
    EXPECT_EQ(0U, params.ue_cw_info[1].tbSize);
    EXPECT_EQ(202U, params.ue_cw_info[2].tbSize);
    EXPECT_EQ(0U, params.ue_cw_index_info[0]);
    EXPECT_EQ(0U, params.ue_cw_index_info[1]);
    EXPECT_EQ(12U, params.ue_cw_index_info[2]);
    EXPECT_EQ(nullptr, params.ue_tb_ptr[0]);
    EXPECT_EQ(nullptr, params.ue_tb_ptr[1]);
    EXPECT_EQ(&tb2, params.ue_tb_ptr[2]);
    EXPECT_EQ(0U, params.csirs_info[0].row);
    EXPECT_EQ(0U, params.csirs_info[1].row);
    EXPECT_EQ(3U, params.csirs_info[2].row);
    // pm_info payload is not cleared (nPrecodingMatrices is the occupancy marker).
    EXPECT_EQ(4U, params.pm_info[0].nPorts);
    EXPECT_EQ(5U, params.pm_info[1].nPorts);
    EXPECT_TRUE(params.pmw_idx_cache.empty());
    EXPECT_EQ(pm_size, params.pm_info.size());
    EXPECT_EQ(pm_capacity, params.pm_info.capacity());
    EXPECT_EQ(cache_capacity, params.pmw_idx_cache.capacity());
    EXPECT_TRUE(params.cell_index_list.empty());
    EXPECT_TRUE(params.phy_cell_index_list.empty());
    EXPECT_EQ(cell_capacity, params.cell_index_list.capacity());
    EXPECT_EQ(phy_capacity, params.phy_cell_index_list.capacity());
    EXPECT_EQ(&params.cell_dyn_info[0], params.cell_grp_info.pCellPrms);
    EXPECT_EQ(&params.cell_metrics_info[0], params.cell_grp_info.pCellMetrics);
    EXPECT_EQ(&params.ue_grp_info[0], params.cell_grp_info.pUeGrpPrms);
    EXPECT_EQ(&params.ue_info[0], params.cell_grp_info.pUePrms);
    EXPECT_EQ(&params.csirs_info[0], params.cell_grp_info.pCsiRsPrms);
    EXPECT_EQ(&params.ue_cw_info[0], params.cell_grp_info.pCwPrms);
    EXPECT_EQ(&params.ue_tb_ptr[0], params.tb_data.pTbInput);
}

TEST(CellGroupCommandReset, ActiveResetSkipsUnregisteredAndResetsRegisteredState)
{
    cell_group_command grp{};
    grp.pusch->cell_grp_info.nUes = 3;
    grp.pdsch->cell_grp_info.nCells  = 1;
    grp.pdsch->cell_grp_info.nUeGrps = 1;
    grp.pdsch->cell_grp_info.nUes = 4;
    grp.pdsch->ue_grp_info[0].nUes = 4;
    // cell_group_command's constructor runs the legacy reset, which memsets
    // ue_grp_info and re-wires every group pointer except pCellPrm. A live group
    // therefore has to be given the cell pointer the FAPI parser assigns.
    grp.pdsch->ue_grp_info[0].pCellPrm = &grp.pdsch->cell_dyn_info[0];
    grp.pdsch->ue_info[0].rnti = 0x1234U;
    grp.create_if(slot_command_api::PDSCH);

    const auto result = reset_active(grp);

    ASSERT_TRUE(result.has_value()) << wise_enum::to_string(result.error());

    EXPECT_EQ(3U, grp.pusch->cell_grp_info.nUes);
    EXPECT_EQ(0U, grp.pdsch->cell_grp_info.nUes);
    EXPECT_EQ(0U, grp.pdsch->ue_info[0].rnti);
}

TEST(CellGroupCommandReset, ActiveResetClearsCommonStateAndRegistrationLast)
{
    cell_group_command grp{};
    grp.create_pm_group(true, 1);
    ASSERT_NE(nullptr, grp.pmWeights);
    grp.pmWeights->nPmPdcch            = 1;
    grp.pmWeights->nPmPbch             = 1;
    grp.pmWeights->nPmCsirs            = 1;
    grp.pmWeights->nCacheEntries       = 1;
    grp.fh_params.total_num_pdsch_pdus = 1;
    grp.fh_params.num_csirs_cell       = 1;
    grp.slot.type                      = slot_command_api::SLOT_DOWNLINK;
    static_cast<void>(grp.get_pdsch_params());

    ASSERT_TRUE(reset_active(grp).has_value());

    EXPECT_EQ(0U, grp.fh_params.total_num_pdsch_pdus);
    EXPECT_EQ(0U, grp.fh_params.num_csirs_cell);
    EXPECT_EQ(slot_command_api::SLOT_NONE, grp.slot.type);
    EXPECT_EQ(0U, grp.pmWeights->nPmPdcch);
    EXPECT_EQ(0U, grp.pmWeights->nPmPbch);
    EXPECT_EQ(0U, grp.pmWeights->nPmCsirs);
    EXPECT_EQ(0U, grp.pmWeights->nCacheEntries);
    EXPECT_EQ(0U, static_cast<uint32_t>(grp.channel_array_size));
    EXPECT_TRUE(std::ranges::all_of(
        grp.channels, [](const auto channel) { return channel == slot_command_api::NONE; }));
    EXPECT_TRUE(std::ranges::all_of(
        grp.channel_idx,
        [](const auto index) { return index == static_cast<uint32_t>(slot_command_api::NONE); }));
}

TEST(CellGroupCommandReset, ActiveResetPreservesOwnedObjectsAndReservedCapacities)
{
    cell_group_command grp{};
    const auto* const pusch_ptr = grp.get_pusch_params();
    const auto* const pdsch_ptr = grp.get_pdsch_params();
    const auto* const pucch_ptr = grp.get_pucch_params();
    const auto* const csirs_ptr = grp.get_csirs_params();
    const auto* const pdcch_ptr = grp.get_pdcch_params(slot_command_api::PDCCH_DL);
    const auto* const prach_ptr = grp.get_prach_params();
    const auto* const pbch_ptr  = grp.get_pbch_params();
    const auto* const srs_ptr   = grp.get_srs_params();
    const auto* const bfw_ptr   = grp.get_bfw_params();

    const auto pusch_capacity  = grp.pusch->scf_ul_tti_handle_list.capacity();
    const auto pdsch_capacity  = grp.pdsch->pm_info.capacity();
    const auto pucch_capacity  = grp.pucch->scf_ul_tti_handle_list[0].capacity();
    const auto csirs_capacity  = grp.csirs->cell_index_list.capacity();
    const auto pdcch_capacity  = grp.pdcch->cell_index_list.capacity();
    const auto prach_capacity  = grp.prach->cell_index_list.capacity();
    const auto pbch_capacity   = grp.pbch->cell_index_list.capacity();
    const auto srs_capacity    = grp.srs->scf_ul_tti_handle_list.capacity();
    const auto srs_rb_capacity = grp.srs->rb_info_per_sym[0][0].capacity();
    const auto bfw_capacity    = grp.bfw->cell_index_list.capacity();

    ASSERT_TRUE(reset_active(grp).has_value());

    EXPECT_EQ(pusch_ptr, grp.pusch.get());
    EXPECT_EQ(pdsch_ptr, grp.pdsch.get());
    EXPECT_EQ(pucch_ptr, grp.pucch.get());
    EXPECT_EQ(csirs_ptr, grp.csirs.get());
    EXPECT_EQ(pdcch_ptr, grp.pdcch.get());
    EXPECT_EQ(prach_ptr, grp.prach.get());
    EXPECT_EQ(pbch_ptr, grp.pbch.get());
    EXPECT_EQ(srs_ptr, grp.srs.get());
    EXPECT_EQ(bfw_ptr, grp.bfw.get());
    EXPECT_EQ(pusch_capacity, grp.pusch->scf_ul_tti_handle_list.capacity());
    EXPECT_EQ(pdsch_capacity, grp.pdsch->pm_info.capacity());
    EXPECT_EQ(pucch_capacity, grp.pucch->scf_ul_tti_handle_list[0].capacity());
    EXPECT_EQ(csirs_capacity, grp.csirs->cell_index_list.capacity());
    EXPECT_EQ(pdcch_capacity, grp.pdcch->cell_index_list.capacity());
    EXPECT_EQ(prach_capacity, grp.prach->cell_index_list.capacity());
    EXPECT_EQ(pbch_capacity, grp.pbch->cell_index_list.capacity());
    EXPECT_EQ(srs_capacity, grp.srs->scf_ul_tti_handle_list.capacity());
    EXPECT_EQ(srs_rb_capacity, grp.srs->rb_info_per_sym[0][0].capacity());
    EXPECT_EQ(bfw_capacity, grp.bfw->cell_index_list.capacity());
}

TEST(CellGroupCommandReset, ActiveResetCanonicalizesPdcchAliases)
{
    cell_group_command grp{};
    auto* const pdcch = grp.get_pdcch_params(slot_command_api::PDCCH_DL);
    ASSERT_EQ(pdcch, grp.get_pdcch_params(slot_command_api::PDCCH_UL));
    pdcch->csets_group.nCoresets = 2;
    pdcch->had_ul_dci            = true;
    uint32_t reset_channels      = 0;

    ASSERT_TRUE(
        slot_command_api::detail::reset_active_channel<slot_command_api::PDCCH_DL>(
            grp, reset_channels)
            .has_value());
    EXPECT_EQ(0U, pdcch->csets_group.nCoresets);
    EXPECT_FALSE(pdcch->had_ul_dci);

    pdcch->csets_group.nCoresets = 3;
    pdcch->had_ul_dci            = true;
    ASSERT_TRUE(
        slot_command_api::detail::reset_active_channel<slot_command_api::PDCCH_UL>(
            grp, reset_channels)
            .has_value());
    EXPECT_EQ(3U, pdcch->csets_group.nCoresets);
    EXPECT_TRUE(pdcch->had_ul_dci);
}

TEST(CellGroupCommandReset, ActiveResetClearsSharedPdcchBlockOnceViaFullSweep)
{
    // The direct reset_active_channel<> test above exercises the dedup bitmask in
    // isolation. This drives both aliases through the actual production path --
    // channels/channel_array_size -> active_channels span -> dispatch_active_reset<0>
    // -- to confirm the alias plumbing wires up correctly end to end, not just the
    // primitive it's built on.
    cell_group_command grp{};
    auto* const pdcch = grp.get_pdcch_params(slot_command_api::PDCCH_DL);
    ASSERT_EQ(pdcch, grp.get_pdcch_params(slot_command_api::PDCCH_UL));
    pdcch->csets_group.nCoresets = 2;
    pdcch->had_ul_dci            = true;
    grp.create_if(slot_command_api::PDCCH_DL);
    grp.create_if(slot_command_api::PDCCH_UL);
    ASSERT_EQ(2U, static_cast<uint32_t>(grp.channel_array_size));

    const auto result = reset_active(grp);

    ASSERT_TRUE(result.has_value()) << wise_enum::to_string(result.error());
    EXPECT_EQ(0U, pdcch->csets_group.nCoresets);
    EXPECT_FALSE(pdcch->had_ul_dci);
    EXPECT_EQ(0U, static_cast<uint32_t>(grp.channel_array_size));
}

TEST(ChannelParamsReset, CsirsActiveResetClearsOnlyOccupiedCells)
{
    slot_command_api::csirs_params params{};
    params.lastCell = 1;
    params.nCells   = 1;
    params.numPcBf  = 1;
    params.nCsirsRrcDynPrm = 1;
    params.cell_index_list.push_back(0);
    params.reMap[0][0] = 0xABCDu;
    params.reMap[1][0] = 0x1111U;
    params.pcAndBf[0].num_prgs = 4;
    params.pcAndBf[0].pm_idx_and_beam_idx[0] = 0xBEEFU;
    params.pcAndBf[1].num_prgs = 5;
    params.cellInfo[0].nRrcParams = 7;
    params.cellInfo[1].nRrcParams = 8;
    params.csirsList[0].row   = 2;
    params.csirsList[1].row   = 3;

    ASSERT_TRUE(reset_active(params).has_value());

    EXPECT_EQ(0U, params.lastCell);
    EXPECT_EQ(0U, params.nCells);
    EXPECT_EQ(0U, params.numPcBf);
    EXPECT_EQ(0U, params.reMap[0][0]);
    EXPECT_EQ(0x1111U, params.reMap[1][0]);
    EXPECT_EQ(0U, params.pcAndBf[0].num_prgs);
    EXPECT_EQ(0xBEEFU, params.pcAndBf[0].pm_idx_and_beam_idx[0]);
    EXPECT_EQ(5U, params.pcAndBf[1].num_prgs);
    EXPECT_EQ(0U, params.cellInfo[0].nRrcParams);
    EXPECT_EQ(8U, params.cellInfo[1].nRrcParams);
    EXPECT_EQ(0U, params.csirsList[0].row);
    EXPECT_EQ(3U, params.csirsList[1].row);
}

TEST(ChannelParamsReset, CsirsActiveResetFallsBackToLegacyResetOnNegativeCellIndex)
{
    slot_command_api::csirs_params params{};
    params.numPcBf = 1;
    params.cell_index_list.push_back(-1);
    params.pcAndBf[0].num_prgs = 4;

    const auto result = reset_active(params);

    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(slot_reset_error::corrupt_occupancy, result.error());
    // Legacy reset() clears everything, unlike the occupancy-aware path this
    // negative index must not be allowed to reach.
    EXPECT_EQ(0U, params.pcAndBf[0].num_prgs);
    EXPECT_TRUE(params.cell_index_list.empty());
}

TEST(ChannelParamsReset, CsirsActiveResetClearsListedCellRowsNotLastCellPrefix)
{
    slot_command_api::csirs_params params{};
    constexpr auto cell = static_cast<uint16_t>(std::size(params.reMap) - 1U);
    params.lastCell            = static_cast<uint16_t>(cell + 1U);
    params.nCells              = 1;
    params.nCsirsRrcDynPrm     = 1;
    params.cell_index_list.push_back(cell);
    params.reMap[0][0]    = 0x1111U;
    params.reMap[cell][0] = 0xABCDu;

    ASSERT_TRUE(reset_active(params).has_value());

    EXPECT_EQ(0x1111U, params.reMap[0][0]);
    EXPECT_EQ(0U, params.reMap[cell][0]);
    EXPECT_TRUE(params.cell_index_list.empty());
}

TEST(ChannelParamsReset, CsirsActiveResetClearsOnlyRrcPrbWindowInRemapRow)
{
    slot_command_api::csirs_params params{};
    params.lastCell        = 1;
    params.nCells          = 1;
    params.nCsirsRrcDynPrm = 1;
    params.cell_index_list.push_back(0);
    params.csirsList[0].startRb = 10;
    params.csirsList[0].nRb     = 4;
    constexpr std::size_t prbs_per_symbol =
        slot_command_api::detail::CSIRS_REMAP_PRBS_PER_SYMBOL;
    params.reMap[0][9]                    = 0x0009U;
    params.reMap[0][10]                   = 0x000AU;
    params.reMap[0][13]                   = 0x000DU;
    params.reMap[0][14]                   = 0x000EU;
    params.reMap[0][prbs_per_symbol + 10] = 0x0A10U;
    params.reMap[0][prbs_per_symbol + 14] = 0x0E10U;

    ASSERT_TRUE(reset_active(params).has_value());

    EXPECT_EQ(0x0009U, params.reMap[0][9]);
    EXPECT_EQ(0U, params.reMap[0][10]);
    EXPECT_EQ(0U, params.reMap[0][13]);
    EXPECT_EQ(0x000EU, params.reMap[0][14]);
    EXPECT_EQ(0U, params.reMap[0][prbs_per_symbol + 10]);
    EXPECT_EQ(0x0E10U, params.reMap[0][prbs_per_symbol + 14]);
}

TEST(ChannelParamsReset, PmGroupActiveResetIsNoOpWhenPrecodingDisabled)
{
    slot_command_api::pm_group pm{false, 1};
    pm.nPmPbch  = 1;
    pm.nPmPdcch = 1;
    pm.nPmCsirs = 1;
    pm.nCacheEntries = 1;
    pm.ssb_pmw_idx_cache[0] = {.pmwIdx = 1, .nIndex = 2};

    const auto result = reset_active(pm);

    ASSERT_TRUE(result.has_value()) << wise_enum::to_string(result.error());
    // precoding_enabled == false takes the early-return branch: no occupancy
    // validation, no cache clearing, counters untouched.
    EXPECT_EQ(1U, pm.nPmPbch);
    EXPECT_EQ(1U, pm.nPmPdcch);
    EXPECT_EQ(1U, pm.nPmCsirs);
    EXPECT_EQ(1U, pm.nCacheEntries);
    EXPECT_EQ(1U, pm.ssb_pmw_idx_cache[0].pmwIdx);
}

TEST(ChannelParamsReset, PmGroupActiveResetClearsOnlyOccupiedCacheEntries)
{
    slot_command_api::pm_group pm{true, 1};
    pm.nPmPbch  = 1;
    pm.nPmPdcch = 1;
    pm.nPmCsirs = 1;
    pm.ssb_pmw_idx_cache[0]   = {.pmwIdx = 1, .nIndex = 2};
    pm.ssb_pmw_idx_cache[1]   = {.pmwIdx = 3, .nIndex = 4};
    pm.pdcch_pmw_idx_cache[0] = {.pmwIdx = 5, .nIndex = 6};
    pm.pdcch_pmw_idx_cache[1] = {.pmwIdx = 7, .nIndex = 8};
    pm.csirs_pmw_idx_cache[0] = {.pmwIdx = 9, .nIndex = 10};
    pm.csirs_pmw_idx_cache[1] = {.pmwIdx = 11, .nIndex = 12};

    ASSERT_TRUE(reset_active(pm).has_value());

    EXPECT_EQ(0U, pm.nPmPbch);
    EXPECT_EQ(0U, pm.nPmPdcch);
    EXPECT_EQ(0U, pm.nPmCsirs);
    EXPECT_EQ(UINT32_MAX, pm.ssb_pmw_idx_cache[0].pmwIdx);
    EXPECT_EQ(3U, pm.ssb_pmw_idx_cache[1].pmwIdx);
    EXPECT_EQ(UINT32_MAX, pm.pdcch_pmw_idx_cache[0].pmwIdx);
    EXPECT_EQ(7U, pm.pdcch_pmw_idx_cache[1].pmwIdx);
    EXPECT_EQ(UINT32_MAX, pm.csirs_pmw_idx_cache[0].pmwIdx);
    EXPECT_EQ(11U, pm.csirs_pmw_idx_cache[1].pmwIdx);
}

TEST(ChannelParamsReset, PmGroupActiveResetClearsEntriesPastPerChannelCounter)
{
    // The PDCCH and legacy CSI-RS producers append at nCacheEntries, not at
    // their per-channel counter, and scan the whole cache. Anything they wrote
    // past nPmPdcch / nPmCsirs has to be invalidated too, or the next slot's
    // find_if treats it as a hit.
    constexpr std::uint16_t PER_CHANNEL_COUNT     = 1U;
    constexpr std::uint16_t SHARED_HIGH_WATER     = 3U;
    constexpr std::size_t INDEX_WITHIN_HIGH_WATER = 2U;
    constexpr std::size_t INDEX_PAST_HIGH_WATER   = 3U;
    constexpr std::uint32_t INVALID_PMW_IDX       = UINT32_MAX;
    constexpr std::uint32_t PDCCH_STALE_PMW       = 21U;
    constexpr std::uint32_t PDCCH_STALE_NINDEX    = 22U;
    constexpr std::uint32_t PDCCH_BEYOND_PMW      = 23U;
    constexpr std::uint32_t PDCCH_BEYOND_NINDEX   = 24U;
    constexpr std::uint32_t CSIRS_STALE_PMW       = 25U;
    constexpr std::uint32_t CSIRS_STALE_NINDEX    = 26U;
    constexpr std::uint32_t CSIRS_BEYOND_PMW      = 27U;
    constexpr std::uint32_t CSIRS_BEYOND_NINDEX   = 28U;

    slot_command_api::pm_group pm{true, 1};
    pm.nPmPdcch      = PER_CHANNEL_COUNT;
    pm.nPmCsirs      = PER_CHANNEL_COUNT;
    pm.nCacheEntries = SHARED_HIGH_WATER;
    pm.pdcch_pmw_idx_cache[INDEX_WITHIN_HIGH_WATER] = {
        .pmwIdx = PDCCH_STALE_PMW, .nIndex = PDCCH_STALE_NINDEX};
    pm.pdcch_pmw_idx_cache[INDEX_PAST_HIGH_WATER] = {
        .pmwIdx = PDCCH_BEYOND_PMW, .nIndex = PDCCH_BEYOND_NINDEX};
    pm.csirs_pmw_idx_cache[INDEX_WITHIN_HIGH_WATER] = {
        .pmwIdx = CSIRS_STALE_PMW, .nIndex = CSIRS_STALE_NINDEX};
    pm.csirs_pmw_idx_cache[INDEX_PAST_HIGH_WATER] = {
        .pmwIdx = CSIRS_BEYOND_PMW, .nIndex = CSIRS_BEYOND_NINDEX};

    ASSERT_TRUE(reset_active(pm).has_value());

    EXPECT_EQ(0U, pm.nCacheEntries);
    EXPECT_EQ(INVALID_PMW_IDX, pm.pdcch_pmw_idx_cache[INDEX_WITHIN_HIGH_WATER].pmwIdx);
    EXPECT_EQ(INVALID_PMW_IDX, pm.csirs_pmw_idx_cache[INDEX_WITHIN_HIGH_WATER].pmwIdx);
    // One past the high-water mark stays untouched: the saving is the point.
    EXPECT_EQ(PDCCH_BEYOND_PMW, pm.pdcch_pmw_idx_cache[INDEX_PAST_HIGH_WATER].pmwIdx);
    EXPECT_EQ(CSIRS_BEYOND_PMW, pm.csirs_pmw_idx_cache[INDEX_PAST_HIGH_WATER].pmwIdx);
}

TEST(ChannelParamsReset, PmGroupActiveResetClampsSharedCounterToEachCache)
{
    // nCacheEntries is shared with the larger PDCCH cache, so it can exceed the
    // CSI-RS cache. The clamp must keep the span in range instead of tripping
    // the corrupt-occupancy fallback.
    constexpr std::size_t ONE_PAST                     = 1U;
    constexpr std::uint32_t INVALID_PMW_IDX            = UINT32_MAX;
    constexpr std::uint32_t CSIRS_LAST_PMW             = 31U;
    constexpr std::uint32_t CSIRS_LAST_NINDEX          = 32U;
    constexpr std::uint32_t PDCCH_AT_CSIRS_SIZE_PMW    = 33U;
    constexpr std::uint32_t PDCCH_AT_CSIRS_SIZE_NINDEX = 34U;

    slot_command_api::pm_group pm{true, 1};
    const auto csirs_size = pm.csirs_pmw_idx_cache.size();
    ASSERT_LT(csirs_size, pm.pdcch_pmw_idx_cache.size());
    pm.nCacheEntries = static_cast<std::uint16_t>(csirs_size + ONE_PAST);
    pm.csirs_pmw_idx_cache[csirs_size - ONE_PAST] = {
        .pmwIdx = CSIRS_LAST_PMW, .nIndex = CSIRS_LAST_NINDEX};
    pm.pdcch_pmw_idx_cache[csirs_size] = {
        .pmwIdx = PDCCH_AT_CSIRS_SIZE_PMW, .nIndex = PDCCH_AT_CSIRS_SIZE_NINDEX};

    ASSERT_TRUE(reset_active(pm).has_value());

    EXPECT_EQ(INVALID_PMW_IDX, pm.csirs_pmw_idx_cache[csirs_size - ONE_PAST].pmwIdx);
    EXPECT_EQ(INVALID_PMW_IDX, pm.pdcch_pmw_idx_cache[csirs_size].pmwIdx);
}

TEST(ChannelParamsReset, SrsActiveResetClearsSparseLogicalCarrier)
{
    slot_command_api::srs_params params{};
    params.cell_grp_info.nCells  = 1;
    params.cell_grp_info.nSrsUes = 2;
    params.cell_index_list.push_back(1);
    params.phy_cell_index_list.push_back(101);
    params.dl_ul_bwp_max_prg[0]  = 11;
    params.dl_ul_bwp_max_prg[1]  = 22;
    params.srs_ue_per_cell[0].num_srs_ues = 2;
    params.srs_ue_per_cell[1].num_srs_ues = 3;
    params.rb_info_per_sym[0][0].push_back({1, 2});
    params.rb_info_per_sym[1][0].push_back({3, 4});
    params.final_rb_info_per_sym[0][0].push_back({5, 6});
    params.final_rb_info_per_sym[1][0].push_back({7, 8});
    const auto active_rb_capacity = params.rb_info_per_sym[1][0].capacity();
    const auto active_final_capacity = params.final_rb_info_per_sym[1][0].capacity();

    ASSERT_TRUE(reset_active(params).has_value());

    EXPECT_EQ(0U, params.cell_grp_info.nCells);
    EXPECT_EQ(0U, params.cell_grp_info.nSrsUes);
    EXPECT_EQ(11U, params.dl_ul_bwp_max_prg[0]);
    EXPECT_EQ(0U, params.dl_ul_bwp_max_prg[1]);
    EXPECT_EQ(0U, params.srs_ue_per_cell[0].num_srs_ues);
    EXPECT_EQ(3U, params.srs_ue_per_cell[1].num_srs_ues);
    EXPECT_EQ(1U, params.rb_info_per_sym[0][0].size());
    EXPECT_TRUE(params.rb_info_per_sym[1][0].empty());
    EXPECT_EQ(1U, params.final_rb_info_per_sym[0][0].size());
    EXPECT_TRUE(params.final_rb_info_per_sym[1][0].empty());
    EXPECT_EQ(active_rb_capacity, params.rb_info_per_sym[1][0].capacity());
    EXPECT_EQ(active_final_capacity, params.final_rb_info_per_sym[1][0].capacity());
    EXPECT_TRUE(params.cell_index_list.empty());
    EXPECT_TRUE(params.phy_cell_index_list.empty());
}

TEST(ChannelParamsReset, SrsActiveResetClearsLogicalCarrierZero)
{
    slot_command_api::srs_params params{};
    params.cell_grp_info.nCells = 1;
    params.cell_index_list.push_back(0);
    params.phy_cell_index_list.push_back(100);
    params.dl_ul_bwp_max_prg[0] = 11;
    params.rb_info_per_sym[0][0].push_back({1, 2});
    params.final_rb_info_per_sym[0][0].push_back({3, 4});

    ASSERT_TRUE(reset_active(params).has_value());

    EXPECT_EQ(0U, params.dl_ul_bwp_max_prg[0]);
    EXPECT_TRUE(params.rb_info_per_sym[0][0].empty());
    EXPECT_TRUE(params.final_rb_info_per_sym[0][0].empty());
    EXPECT_EQ(0U, params.cell_grp_info.nCells);
    EXPECT_TRUE(params.cell_index_list.empty());
    EXPECT_TRUE(params.phy_cell_index_list.empty());
}

TEST(ChannelParamsReset, SrsActiveResetAcceptsEmptyOccupancy)
{
    slot_command_api::srs_params params{};

    ASSERT_TRUE(reset_active(params).has_value());

    EXPECT_EQ(0U, params.cell_grp_info.nCells);
    EXPECT_EQ(0U, params.cell_grp_info.nSrsUes);
    EXPECT_TRUE(params.cell_index_list.empty());
    EXPECT_TRUE(params.phy_cell_index_list.empty());
}

TEST(ChannelParamsReset, SrsActiveResetClearsMultipleSparseLogicalCarriers)
{
    constexpr std::size_t LAST_CELL = slot_command_api::MAX_CELLS_PER_CELL_GROUP - 1U;
    slot_command_api::srs_params params{};
    params.cell_grp_info.nCells = 2;
    params.cell_index_list.push_back(static_cast<int32_t>(LAST_CELL));
    params.cell_index_list.push_back(1);
    params.phy_cell_index_list.push_back(147);
    params.phy_cell_index_list.push_back(101);
    params.dl_ul_bwp_max_prg[0] = 10;
    params.dl_ul_bwp_max_prg[1] = 11;
    params.dl_ul_bwp_max_prg[LAST_CELL] = 12;
    params.srs_ue_per_cell[0].num_srs_ues = 1;
    params.srs_ue_per_cell[1].num_srs_ues = 2;
    params.srs_ue_per_cell[2].num_srs_ues = 3;
    params.rb_info_per_sym[0][0].push_back({1, 2});
    params.rb_info_per_sym[1][0].push_back({3, 4});
    params.rb_info_per_sym[LAST_CELL][0].push_back({5, 6});

    ASSERT_TRUE(reset_active(params).has_value());

    EXPECT_EQ(10U, params.dl_ul_bwp_max_prg[0]);
    EXPECT_EQ(0U, params.dl_ul_bwp_max_prg[1]);
    EXPECT_EQ(0U, params.dl_ul_bwp_max_prg[LAST_CELL]);
    EXPECT_EQ(0U, params.srs_ue_per_cell[0].num_srs_ues);
    EXPECT_EQ(0U, params.srs_ue_per_cell[1].num_srs_ues);
    EXPECT_EQ(3U, params.srs_ue_per_cell[2].num_srs_ues);
    EXPECT_EQ(1U, params.rb_info_per_sym[0][0].size());
    EXPECT_TRUE(params.rb_info_per_sym[1][0].empty());
    EXPECT_TRUE(params.rb_info_per_sym[LAST_CELL][0].empty());
}

TEST(ChannelParamsReset, SrsActiveResetFallsBackToLegacyResetOnCorruptOccupancy)
{
    slot_command_api::srs_params params{};
    params.cell_grp_info.nCells =
        static_cast<uint16_t>(slot_command_api::MAX_CELLS_PER_CELL_GROUP + 1);
    params.dl_ul_bwp_max_prg[0] = 11;

    const auto result = reset_active(params);

    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(slot_reset_error::corrupt_occupancy, result.error());
    EXPECT_EQ(0U, params.cell_grp_info.nCells);
    EXPECT_EQ(0U, params.dl_ul_bwp_max_prg[0]);
}

TEST(ChannelParamsReset, SrsActiveResetFallsBackOnCorruptCellLists)
{
    const auto expect_full_reset = [](slot_command_api::srs_params& params) {
        constexpr std::size_t LAST_CELL = slot_command_api::MAX_CELLS_PER_CELL_GROUP - 1U;
        params.dl_ul_bwp_max_prg[0] = 11;
        params.dl_ul_bwp_max_prg[LAST_CELL] = 22;
        params.rb_info_per_sym[0][0].push_back({1, 2});
        params.rb_info_per_sym[LAST_CELL][0].push_back({3, 4});

        const auto result = reset_active(params);

        EXPECT_FALSE(result.has_value());
        if (!result.has_value())
        {
            EXPECT_EQ(slot_reset_error::corrupt_occupancy, result.error());
        }
        EXPECT_EQ(0U, params.cell_grp_info.nCells);
        EXPECT_EQ(0U, params.dl_ul_bwp_max_prg[0]);
        EXPECT_EQ(0U, params.dl_ul_bwp_max_prg[LAST_CELL]);
        EXPECT_TRUE(params.rb_info_per_sym[0][0].empty());
        EXPECT_TRUE(params.rb_info_per_sym[LAST_CELL][0].empty());
    };

    {
        slot_command_api::srs_params params{};
        params.cell_grp_info.nCells = 1;
        params.phy_cell_index_list.push_back(100);
        expect_full_reset(params);
    }
    {
        slot_command_api::srs_params params{};
        params.cell_grp_info.nCells = 1;
        params.cell_index_list.push_back(-1);
        params.phy_cell_index_list.push_back(100);
        expect_full_reset(params);
    }
    {
        slot_command_api::srs_params params{};
        params.cell_grp_info.nCells = 1;
        params.cell_index_list.push_back(slot_command_api::MAX_CELLS_PER_CELL_GROUP);
        params.phy_cell_index_list.push_back(100);
        expect_full_reset(params);
    }
    {
        slot_command_api::srs_params params{};
        params.cell_grp_info.nCells = 1;
        params.cell_index_list.push_back(0);
        expect_full_reset(params);
    }
}

TEST(ChannelParamsReset, BfwActiveResetClearsOnlyOccupiedGroups)
{
    slot_command_api::bfw_params params{};
    params.bfw_dyn_info.nUeGrps = 1;
    params.ue_grp_info[0].nBfLayers = 4;
    params.ue_grp_info[1].nBfLayers = 5;
    params.nue_grps_per_cell[0] = 1;
    params.dl_ul_bwp_max_prg[0] = 9;

    ASSERT_TRUE(reset_active(params).has_value());

    EXPECT_EQ(0U, params.bfw_dyn_info.nUeGrps);
    EXPECT_EQ(0U, params.ue_grp_info[0].nBfLayers);
    EXPECT_EQ(5U, params.ue_grp_info[1].nBfLayers);
    EXPECT_EQ(0U, params.nue_grps_per_cell[0]);
    EXPECT_EQ(0U, params.dl_ul_bwp_max_prg[0]);
}

TEST(ChannelParamsReset, BfwActiveResetFallsBackToLegacyResetOnCorruptOccupancy)
{
    slot_command_api::bfw_params params{};
    params.bfw_dyn_info.nUeGrps =
        static_cast<uint16_t>(std::size(params.ue_grp_info) + 1);
    params.dl_ul_bwp_max_prg[0] = 9;

    const auto result = reset_active(params);

    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(slot_reset_error::corrupt_occupancy, result.error());
    EXPECT_EQ(0U, params.bfw_dyn_info.nUeGrps);
    EXPECT_EQ(0U, params.dl_ul_bwp_max_prg[0]);
}

TEST(ChannelParamsReset, SlotInfoActiveResetFallsBackToLegacyResetOnCorruptOccupancy)
{
    slot_command_api::slot_info_t info{};
    info.prbs_size = std::size(info.overlap_csirs_port_info) + 1;
    info.overlap_csirs_port_info[0].num_ports = 2;

    const auto result = reset_active(info);

    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(slot_reset_error::corrupt_occupancy, result.error());
    EXPECT_EQ(0U, info.prbs_size);
    EXPECT_EQ(0U, info.overlap_csirs_port_info[0].num_ports);
}

TEST(ChannelParamsReset, PhySlotParamsActiveResetForwardsSymPrbInfoResult)
{
    slot_command_api::phy_slot_params params{};
    params.sym_prb_info->prbs_size =
        std::size(params.sym_prb_info->overlap_csirs_port_info) + 1;

    const auto result = reset_active(params);

    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(slot_reset_error::corrupt_occupancy, result.error());
    EXPECT_EQ(0U, params.sym_prb_info->prbs_size);
}

TEST(CellSubCommandReset, ActiveResetClearsLiveRangeAndPreservesOwnedStorage)
{
    slot_command_api::cell_sub_command cmd{};
    auto* const pusch_ptr = cmd.get_pusch_params();
    pusch_ptr->cell_grp_info.nUes = 3;
    cmd.slot.type = slot_command_api::SLOT_DOWNLINK;

    auto& sym_prb_info = *cmd.params.sym_prb_info;
    sym_prb_info.symbols[0][0].push_back(7U);
    const auto symbol_capacity = sym_prb_info.symbols[0][0].capacity();
    sym_prb_info.prbs_size     = 3;
    sym_prb_info.overlap_csirs_port_info[0].num_ports = 2;
    sym_prb_info.section_id_ready.store(true);

    ASSERT_TRUE(reset_active(cmd).has_value());

    // Active/live range cleared.
    EXPECT_TRUE(std::ranges::all_of(
        cmd.channel_idx,
        [](const auto index) { return index == static_cast<uint32_t>(slot_command_api::NONE); }));
    EXPECT_EQ(0U, static_cast<uint32_t>(cmd.channel_array_size));
    EXPECT_EQ(slot_command_api::SLOT_NONE, cmd.slot.type);
    EXPECT_EQ(0U, sym_prb_info.prbs_size);
    EXPECT_EQ(0U, sym_prb_info.overlap_csirs_port_info[0].num_ports);
    EXPECT_FALSE(sym_prb_info.section_id_ready.load());
    EXPECT_TRUE(sym_prb_info.symbols[0][0].empty());
    EXPECT_EQ(symbol_capacity, sym_prb_info.symbols[0][0].capacity());

    // Owned per-channel storage is not part of the active/live range; it stays intact.
    EXPECT_EQ(pusch_ptr, cmd.params.pusch.get());
    EXPECT_EQ(3U, cmd.params.pusch->cell_grp_info.nUes);
}

TEST(CellSubCommandReset, ActiveResetFallsBackToLegacyResetOnCorruptOccupancy)
{
    slot_command_api::cell_sub_command cmd{};
    auto* const pusch_ptr = cmd.get_pusch_params();
    pusch_ptr->cell_grp_info.nUes = 3;
    cmd.channel_array_size =
        static_cast<uint8_t>(cmd.channels.size() + 1);

    const auto result = reset_active(cmd);

    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(slot_reset_error::corrupt_occupancy, result.error());
    EXPECT_EQ(0U, static_cast<uint32_t>(cmd.channel_array_size));
    // phy_slot_params::reset() only resets sym_prb_info (see its own doc);
    // pusch is production-unpopulated so it's deliberately left stale here too.
    EXPECT_EQ(3U, cmd.params.pusch->cell_grp_info.nUes);
}

TEST(ChannelParamsReset, PmGroupActiveResetFallsBackToLegacyResetOnCorruptOccupancy)
{
    slot_command_api::pm_group pm{true, 1};
    pm.nPmPbch = static_cast<uint16_t>(pm.ssb_pmw_idx_cache.size() + 1);
    pm.ssb_pmw_idx_cache[0] = {.pmwIdx = 1, .nIndex = 2};

    const auto result = reset_active(pm);

    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(slot_reset_error::corrupt_occupancy, result.error());
    EXPECT_EQ(0U, pm.nPmPbch);
    EXPECT_EQ(UINT32_MAX, pm.ssb_pmw_idx_cache[0].pmwIdx);
}

TEST(CellGroupCommandReset, ActiveResetFallsBackToLegacyResetOnCorruptOccupancy)
{
    cell_group_command grp{};
    grp.pusch->cell_grp_info.nUes = 3;
    grp.channel_array_size =
        static_cast<uint8_t>(grp.channels.size() + 1);

    const auto result = reset_active(grp);

    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(slot_reset_error::corrupt_occupancy, result.error());
    EXPECT_EQ(0U, static_cast<uint32_t>(grp.channel_array_size));
    EXPECT_EQ(0U, grp.pusch->cell_grp_info.nUes);
}

} // namespace

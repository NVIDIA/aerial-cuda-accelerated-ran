/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

/**
 * @file slot_command_reset.cpp
 * @brief Out-of-line definitions for the non-template reset_active() overloads
 *        and CSI-RS detail helpers declared in slot_command_reset.hpp.
 *
 * None of these are templates, consteval, or referenced from a consteval
 * context, so they don't need to live in the header; compiling them once here
 * instead of re-parsing/re-instantiating them in every translation unit that
 * only needs a subset of the channel types keeps the header smaller and cuts
 * redundant compilation. What must stay in headers: the detail:: templates
 * (clear_live_range, occupancy_or_legacy_reset, points_into_live_range) in
 * slot_command_reset.hpp, and the consteval trait validators plus
 * cell_group_channel_traits<Channel> in slot_command_reset_traits.hpp -- the
 * latter is only needed here (to implement reset_active(cell_group_command&))
 * and by test_slot_command_reset.cpp (to white-box test the dispatch), not by
 * ordinary callers of the other nine reset_active() overloads.
 */

#include "slot_command_reset/slot_command_reset.hpp"
#include "slot_command_reset/slot_command_reset_traits.hpp"

namespace slot_command_api
{

slot_reset_result reset_active(pusch_params& params) noexcept
{
    const auto n_cells  = params.cell_grp_info.nCells;
    const auto n_groups = params.cell_grp_info.nUeGrps;
    const auto n_ues    = params.cell_grp_info.nUes;
    return detail::occupancy_or_legacy_reset(
               detail::OccupancyUsable{
                   !std::cmp_greater(n_cells, std::size(params.cell_dyn_info)) &&
                   !std::cmp_greater(n_groups, std::size(params.ue_grp_info)) &&
                   !std::cmp_greater(n_ues, std::size(params.ue_info)) &&
                   ((n_groups == 0U) || (n_cells != 0U))},
               params)
        .and_then([&]() -> slot_reset_result {
            std::size_t grouped_ues = 0U;
            const auto groups = std::span{params.ue_grp_info}.first(n_groups);
            for (const auto& group : groups)
            {
                const auto group_idx = static_cast<std::size_t>(&group - groups.data());
                const auto group_ues = group.nUes;
                if (const auto result = detail::occupancy_or_legacy_reset(
                        detail::OccupancyUsable{
                            !std::cmp_greater(group_ues, MAX_PUSCH_UES_PER_GROUP) &&
                            !std::cmp_greater(grouped_ues, n_ues) &&
                            !std::cmp_greater(group_ues, n_ues - grouped_ues) &&
                            (group.pUePrmIdxs ==
                             &params.ue_index_info[group_idx * MAX_PUSCH_UES_PER_GROUP]) &&
                            (group.pDmrsDynPrm == &params.ue_dmrs_info[group_idx]) &&
                            detail::points_into_live_range(
                                group.pCellPrm, std::span{params.cell_dyn_info}.first(n_cells))},
                        params);
                    !result)
                {
                    return result;
                }
                grouped_ues += group_ues;
            }
            if (const auto result = detail::occupancy_or_legacy_reset(
                    detail::OccupancyUsable{grouped_ues == n_ues}, params);
                !result)
            {
                return result;
            }
            const auto ucis = std::span{params.uci_info}.first(n_ues);
            for (const auto& uci : ucis)
            {
                if (const auto result = detail::occupancy_or_legacy_reset(
                        detail::OccupancyUsable{
                            uci.nCsi2Reports <= CUPHY_MAX_N_CSI2_REPORTS_PER_UE},
                        params);
                    !result)
                {
                    return result;
                }
            }

            detail::clear_live_range(std::span{params.cell_dyn_info}.first(n_cells));
            detail::clear_live_range(std::span{params.cell_ue_group_idx_start}.first(n_cells));
            detail::clear_live_range(std::span{params.nue_grps_per_cell}.first(n_cells));
            for (auto& group : groups)
            {
                const auto group_idx = static_cast<std::size_t>(&group - groups.data());
                const auto group_ues = group.nUes;
                // Group blocks are cleared wholesale, so the pointer wiring the
                // constructor set up has to be re-established afterwards.
                auto* const cell_prm = group.pCellPrm;
                detail::clear_live_range(std::span{
                    &params.ue_index_info[group_idx * MAX_PUSCH_UES_PER_GROUP], group_ues});
                detail::clear_live_range(
                    std::span{&params.ue_dmrs_info[group_idx], std::size_t{1}});
                detail::clear_live_range(std::span{&group, std::size_t{1}});
                group.pUePrmIdxs  = &params.ue_index_info[group_idx * MAX_PUSCH_UES_PER_GROUP];
                group.pDmrsDynPrm = &params.ue_dmrs_info[group_idx];
                group.pCellPrm    = cell_prm;
            }
            std::span<cuphyCalcCsi2SizePrm_t> csi2_reports{params.csip2_v3_params};
            for (const auto& uci : ucis)
            {
                const auto ue_reports = csi2_reports.first(CUPHY_MAX_N_CSI2_REPORTS_PER_UE);
                detail::clear_live_range(ue_reports.first(uci.nCsi2Reports));
                csi2_reports = csi2_reports.subspan(CUPHY_MAX_N_CSI2_REPORTS_PER_UE);
            }
            detail::clear_live_range(std::span{params.ue_info}.first(n_ues));
            detail::clear_live_range(ucis);
            detail::clear_live_range(std::span{params.ue_tb_size}.first(n_ues));
            params.forcedNumCsi2Bits = 0U;

            params.scf_ul_tti_handle_list.clear();
            params.cell_index_list.clear();
            params.phy_cell_index_list.clear();
            params.cell_grp_info.nUeGrps = 0U;
            params.cell_grp_info.nCells  = 0U;
            params.cell_grp_info.nUes    = 0U;
            return {};
        });
}

slot_reset_result reset_active(pdsch_params& params) noexcept
{
    const auto n_cells      = params.cell_grp_info.nCells;
    const auto n_groups     = params.cell_grp_info.nUeGrps;
    const auto n_ues        = params.cell_grp_info.nUes;
    const auto n_cws        = params.cell_grp_info.nCws;
    const auto group_csi    = params.cell_grp_info.nCsiRsPrms;
    const auto mirrored_csi = params.num_csirs_info;
    const auto n_csi        = std::max(std::uint32_t{group_csi}, mirrored_csi);
    const auto n_pm         = params.cell_grp_info.nPrecodingMatrices;
    return detail::occupancy_or_legacy_reset(
               detail::OccupancyUsable{
                   !std::cmp_greater(n_cells, MAX_CELLS_PER_CELL_GROUP) &&
                   !std::cmp_greater(n_groups, std::size(params.ue_grp_info)) &&
                   !std::cmp_greater(n_ues, std::size(params.ue_info)) &&
                   !std::cmp_greater(n_cws, std::size(params.ue_cw_info)) &&
                   !std::cmp_greater(group_csi, std::size(params.csirs_info)) &&
                   !std::cmp_greater(mirrored_csi, std::size(params.csirs_info)) &&
                   !std::cmp_greater(n_pm, params.pm_info.size()) &&
                   ((n_groups == 0U) || (n_cells != 0U))},
               params)
        .and_then([&]() -> slot_reset_result {
            std::size_t grouped_ues = 0U;
            const auto groups = std::span{params.ue_grp_info}.first(n_groups);
            for (const auto& group : groups)
            {
                const auto group_idx = static_cast<std::size_t>(&group - groups.data());
                const auto group_ues = group.nUes;
                if (const auto result = detail::occupancy_or_legacy_reset(
                        detail::OccupancyUsable{
                            !std::cmp_greater(group_ues, MAX_PDSCH_UES_PER_GROUP) &&
                            !std::cmp_greater(grouped_ues, n_ues) &&
                            !std::cmp_greater(group_ues, n_ues - grouped_ues) &&
                            !std::cmp_greater(
                                params.num_ra_type0_info[group_idx],
                                std::size(params.ra_type0_info)) &&
                            (group.pUePrmIdxs ==
                             &params.ue_index_info[group_idx * MAX_PDSCH_UES_PER_GROUP]) &&
                            (group.pDmrsDynPrm == &params.ue_dmrs_info[group_idx]) &&
                            (group.rbBitmap == &params.ue_rb_bitmap[group_idx][0]) &&
                            detail::points_into_live_range(
                                group.pCellPrm, std::span{params.cell_dyn_info}.first(n_cells))},
                        params);
                    !result)
                {
                    return result;
                }
                grouped_ues += group_ues;
            }
            if (const auto result = detail::occupancy_or_legacy_reset(
                    detail::OccupancyUsable{grouped_ues == n_ues}, params);
                !result)
            {
                return result;
            }

            detail::clear_live_range(std::span{params.cell_dyn_info}.first(n_cells));
            detail::clear_live_range(std::span{params.cell_metrics_info}.first(n_cells));
            detail::clear_live_range(std::span{params.nue_grps_per_cell}.first(n_cells));
            detail::clear_live_range(std::span{params.ue_tb_ptr}.first(n_ues));
            params.cell_ue_group_idx_start = 0U;
            for (auto& group : groups)
            {
                const auto group_idx  = static_cast<std::size_t>(&group - groups.data());
                const auto group_ues  = group.nUes;
                const auto n_ra_type0 = params.num_ra_type0_info[group_idx];
                // ra_type0_info is indexed [entry][group], so only this group's column
                // may be cleared.
                for (auto& entry : std::span{params.ra_type0_info}.first(n_ra_type0))
                {
                    entry[group_idx] = {};
                }
                params.num_ra_type0_info[group_idx] = 0U;

                auto* const cell_prm = group.pCellPrm;
                detail::clear_live_range(std::span{
                    &params.ue_index_info[group_idx * MAX_PDSCH_UES_PER_GROUP], group_ues});
                detail::clear_live_range(std::span{params.ue_rb_bitmap[group_idx]});
                detail::clear_live_range(
                    std::span{&params.ue_dmrs_info[group_idx], std::size_t{1}});
                detail::clear_live_range(std::span{&group, std::size_t{1}});
                group.pUePrmIdxs  = &params.ue_index_info[group_idx * MAX_PDSCH_UES_PER_GROUP];
                group.pDmrsDynPrm = &params.ue_dmrs_info[group_idx];
                group.rbBitmap    = &params.ue_rb_bitmap[group_idx][0];
                group.pCellPrm    = cell_prm;
                params.ue_grp_idx_bfw_id_map[group_idx] = 0U;
            }

            detail::clear_live_range(std::span{params.ue_info}.first(n_ues));
            detail::clear_live_range(std::span{params.ue_cw_info}.first(n_cws));
            detail::clear_live_range(std::span{params.ue_cw_index_info}.first(n_cws));
            detail::clear_live_range(std::span{params.csirs_info}.first(n_csi));
            // pm_info payload is left as-is, matching reset(): nPrecodingMatrices is
            // the only occupancy marker, and cuphyPmW_t holds __half2, which is not
            // trivially copyable.
            params.pmw_idx_cache.clear();

            params.cell_index_list.clear();
            params.phy_cell_index_list.clear();
            params.cell_grp_info.nCells             = 0U;
            params.cell_grp_info.nUes               = 0U;
            params.cell_grp_info.nCsiRsPrms         = 0U;
            params.cell_grp_info.nCws               = 0U;
            params.cell_grp_info.nUeGrps            = 0U;
            params.cell_grp_info.nPrecodingMatrices = 0U;
            params.cell_grp_info.pPmwPrms           = nullptr;
            params.num_csirs_info                   = 0U;
            return {};
        });
}

slot_reset_result reset_active(srs_params& params) noexcept
{
    const auto n_cells = params.cell_grp_info.nCells;
    const auto logical_cell_capacity = std::size(params.rb_info_per_sym);
    // Both lists are appended together by the SRS producers. A size mismatch
    // indicates a partially built command and must take the full-reset path.
    const bool active_cell_mapping_valid{
        !std::cmp_greater(n_cells, std::size(params.srs_ue_per_cell)) &&
        std::cmp_equal(params.cell_index_list.size(), n_cells) &&
        std::cmp_equal(params.phy_cell_index_list.size(), n_cells) &&
        std::ranges::all_of(params.cell_index_list, [logical_cell_capacity](const auto cell) {
            return !std::cmp_less(cell, 0) &&
                   !std::cmp_greater_equal(cell, logical_cell_capacity);
        })};

    return detail::occupancy_or_legacy_reset(
               detail::OccupancyUsable{active_cell_mapping_valid},
               params)
        .and_then([&]() -> slot_reset_result {
            params.cell_grp_info.nCells  = 0;
            params.cell_grp_info.nSrsUes = 0;
            params.cell_dyn_info[0].cellPrmStatIdx = 0;
            params.cell_dyn_info[0].cellPrmDynIdx  = 0;
            params.nGnbAnt = 0;
            params.scf_ul_tti_handle_list.clear();

            for (std::size_t store_idx = 0; store_idx < n_cells; ++store_idx)
            {
                params.srs_ue_per_cell[store_idx].cell_idx    = 0;
                params.srs_ue_per_cell[store_idx].num_srs_ues = 0;

                const auto cell_idx =
                    static_cast<std::size_t>(params.cell_index_list[store_idx]);
                params.dl_ul_bwp_max_prg[cell_idx] = 0;
                // clear() keeps each vector's capacity, so no hot-path deallocation.
                for (auto& rb_info : params.rb_info_per_sym[cell_idx])
                {
                    rb_info.clear();
                }
                for (auto& rb_info : params.final_rb_info_per_sym[cell_idx])
                {
                    rb_info.clear();
                }
            }

            params.cell_index_list.clear();
            params.phy_cell_index_list.clear();
            return {};
        });
}

slot_reset_result reset_active(bfw_params& params) noexcept
{
    const auto n_groups = params.bfw_dyn_info.nUeGrps;
    return detail::occupancy_or_legacy_reset(
               detail::OccupancyUsable{!std::cmp_greater(n_groups, std::size(params.ue_grp_info))},
               params)
        .and_then([&]() -> slot_reset_result {
            params.bfw_dyn_info.nUeGrps        = 0;
            params.prevUeGrpChEstInfoBufIdx    = 0;
            params.prevUeGrpPerLayerInfoBufIdx = 0;
            params.bfw_cvi_type                = BFW_NONE;
            params.nGnbAnt                     = 0;
            for (auto& group : std::span{params.ue_grp_info}.first(n_groups))
            {
                group.nBfLayers = 0;
            }
            detail::clear_live_range(std::span{params.nue_grps_per_cell});
            detail::clear_live_range(std::span{params.dl_ul_bwp_max_prg});
            return {};
        });
}

namespace detail
{

bool csirs_occupancy_usable(const csirs_params& params) noexcept
{
    if (std::cmp_greater(params.numPcBf, std::size(params.pcAndBf)) ||
        std::cmp_greater(
            params.numPcBf, std::size(params.static_bfwCoeff_mem_info)) ||
        std::cmp_greater(params.lastCell, std::size(params.reMap)) ||
        std::cmp_greater(params.nCells, std::size(params.cellInfo)) ||
        std::cmp_greater(params.nCsirsRrcDynPrm, std::size(params.csirsList)) ||
        std::cmp_greater(params.cell_index_list.size(), std::size(params.reMap)))
    {
        return false;
    }
    for (const auto cell : params.cell_index_list)
    {
        if (std::cmp_less(cell, 0) ||
            std::cmp_greater_equal(cell, std::size(params.reMap)))
        {
            return false;
        }
    }
    return true;
}

void clear_csirs_pc_and_bf_headers(csirs_params& params) noexcept
{
    for (auto& pdu : std::span{params.pcAndBf}.first(params.numPcBf))
    {
        pdu.num_prgs           = 0;
        pdu.prg_size           = 0;
        pdu.dig_bf_interfaces  = 0;
    }
    clear_live_range(
        std::span{params.static_bfwCoeff_mem_info}.first(params.numPcBf));
}

std::pair<std::size_t, std::size_t>
csirs_remap_rb_window(const csirs_params& params) noexcept
{
    auto rb_begin = CSIRS_REMAP_PRBS_PER_SYMBOL;
    auto rb_end   = std::size_t{0};
    for (const auto& rrc : std::span{params.csirsList}.first(params.nCsirsRrcDynPrm))
    {
        const auto start = static_cast<std::size_t>(rrc.startRb);
        const auto count = static_cast<std::size_t>(rrc.nRb);
        if ((count == 0U) || std::cmp_greater(start + count, CSIRS_REMAP_PRBS_PER_SYMBOL))
        {
            return {0, CSIRS_REMAP_PRBS_PER_SYMBOL};
        }
        rb_begin = std::min(rb_begin, start);
        rb_end   = std::max(rb_end, start + count);
    }
    if (rb_begin >= rb_end)
    {
        return {0, CSIRS_REMAP_PRBS_PER_SYMBOL};
    }
    return {rb_begin, rb_end};
}

void clear_csirs_remap_row(
    std::span<uint16_t> row, std::size_t rb_begin, std::size_t rb_end) noexcept
{
    if ((rb_begin == 0U) && (rb_end == CSIRS_REMAP_PRBS_PER_SYMBOL))
    {
        clear_live_range(row);
        return;
    }
    const auto n_rbs = rb_end - rb_begin;
    for (std::size_t symbol = 0; symbol < CSIRS_REMAP_SYMBOLS; ++symbol)
    {
        clear_live_range(
            row.subspan(symbol * CSIRS_REMAP_PRBS_PER_SYMBOL + rb_begin, n_rbs));
    }
}

void clear_csirs_remap_active(csirs_params& params) noexcept
{
    const auto [rb_begin, rb_end] = csirs_remap_rb_window(params);
    if (!params.cell_index_list.empty())
    {
        for (const auto cell : params.cell_index_list)
        {
            clear_csirs_remap_row(std::span{params.reMap[cell]}, rb_begin, rb_end);
        }
        return;
    }
    for (auto& cell_remap : std::span{params.reMap}.first(params.lastCell))
    {
        clear_csirs_remap_row(std::span{cell_remap}, rb_begin, rb_end);
    }
}

} // namespace detail

slot_reset_result reset_active(csirs_params& params) noexcept
{
    return detail::occupancy_or_legacy_reset(
               detail::OccupancyUsable{detail::csirs_occupancy_usable(params)}, params)
        .and_then([&]() -> slot_reset_result {
            detail::clear_csirs_pc_and_bf_headers(params);
            detail::clear_csirs_remap_active(params);
            detail::clear_live_range(std::span{params.cellInfo}.first(params.nCells));
            detail::clear_live_range(std::span{params.csirsList}.first(params.nCsirsRrcDynPrm));
            params.cell_index_list.clear();
            params.phy_cell_index_list.clear();
            params.numPcBf                        = 0;
            params.nCells                         = 0;
            params.lastCell                       = 0;
            params.nCsirsRrcDynPrm                = 0;
            params.csirsDynPrms.nCells            = 0;
            params.csirsDynPrms.nPrecodingMatrices = 0;
            detail::clear_live_range(std::span{params.symbolMapArray});
            return {};
        });
}

slot_reset_result reset_active(slot_info_t& info) noexcept
{
    const auto n_prbs = info.prbs_size;
    return detail::occupancy_or_legacy_reset(
               detail::OccupancyUsable{
                   !std::cmp_greater(n_prbs, std::size(info.overlap_csirs_port_info))},
               info)
        .and_then([&]() -> slot_reset_result {
            for (auto& channel_info_list : info.symbols)
            {
                for (auto& prb_info_idx_list : channel_info_list)
                {
                    if (!prb_info_idx_list.empty())
                    {
                        prb_info_idx_list.clear();
                    }
                }
            }
            for (auto& alt_idx_list : info.alt_csirs_prb_info_idx_list)
            {
                alt_idx_list.clear();
            }
            for (auto& port_info : std::span{info.overlap_csirs_port_info}.first(n_prbs))
            {
                port_info.num_ports         = 0;
                port_info.num_overlap_ports = 0;
                port_info.csirs_prb_idx     = MAX_PRB_INFO;
            }
            info.prbs_size                    = 0;
            info.alt_csirs_prb_info_list_size = 0;
            info.section_id_ready.store(false);
            return {};
        });
}

slot_reset_result reset_active(phy_slot_params& params) noexcept
{
    return reset_active(*params.sym_prb_info);
}

slot_reset_result reset_active(cell_sub_command& command) noexcept
{
    if (static_cast<std::size_t>(command.channel_array_size) > command.channels.size())
    {
        command.reset();
        return tl::unexpected(slot_reset_error::corrupt_occupancy);
    }

    const auto result = reset_active(command.params);
    command.channel_idx.fill(static_cast<uint32_t>(channel_type::NONE));
    command.channel_array_size = 0;
    command.slot.type          = SLOT_NONE;
    return result;
}

slot_reset_result reset_active(pm_group& weights) noexcept
{
    if (!weights.precoding_enabled)
    {
        return {};
    }
    return detail::occupancy_or_legacy_reset(
               detail::OccupancyUsable{
                   !std::cmp_greater(weights.nPmPbch, weights.ssb_pmw_idx_cache.size()) &&
                   !std::cmp_greater(weights.nPmPdcch, weights.pdcch_pmw_idx_cache.size()) &&
                   !std::cmp_greater(weights.nPmCsirs, weights.csirs_pmw_idx_cache.size())},
               weights)
        .and_then([&]() -> slot_reset_result {
            // Cache slots are invalidated by sentinel, not zeroed: zero is a valid pmwIdx.
            constexpr pm_group::CacheEntry INVALID{.pmwIdx = UINT32_MAX, .nIndex = UINT32_MAX};
            const auto ssb_live = std::span{weights.ssb_pmw_idx_cache}.first(weights.nPmPbch);
            const auto pdcch_live = std::span{weights.pdcch_pmw_idx_cache}.first(
                pm_cache_live_count(weights.nPmPdcch,
                                    weights.nCacheEntries,
                                    weights.pdcch_pmw_idx_cache.size()));
            const auto csirs_live = std::span{weights.csirs_pmw_idx_cache}.first(
                pm_cache_live_count(weights.nPmCsirs,
                                    weights.nCacheEntries,
                                    weights.csirs_pmw_idx_cache.size()));
            std::fill(ssb_live.begin(), ssb_live.end(), INVALID);
            std::fill(pdcch_live.begin(), pdcch_live.end(), INVALID);
            std::fill(csirs_live.begin(), csirs_live.end(), INVALID);
            weights.nPmPdcch      = 0;
            weights.nPmPbch       = 0;
            weights.nPmCsirs      = 0;
            weights.nCacheEntries = 0;
            return {};
        });
}

slot_reset_result reset_active(cell_group_command& command) noexcept
{
    slot_reset_result status{};
    if (static_cast<std::size_t>(command.channel_array_size) > command.channels.size())
    {
        command.reset();
        return tl::unexpected(slot_reset_error::corrupt_occupancy);
    }

    const auto active_channels =
        std::span<const channel_type>{command.channels}.first(command.channel_array_size);
    uint32_t reset_channels = 0;
    for (const channel_type channel : active_channels)
    {
        const auto result = detail::dispatch_active_reset<0>(command, channel, reset_channels);
        const bool channel_unrecognized =
            !result && (result.error() == slot_reset_error::unknown_channel);
        detail::take_first_error(status, result);
        if (channel_unrecognized)
        {
            // The unknown-channel path already applied cell_group_command::reset(),
            // which fills command.channels with NONE. active_channels views that
            // same array, so continuing would re-run the full reset once per
            // remaining entry.
            break;
        }
    }

    command.fh_params.reset();
    command.slot.type = SLOT_NONE;
    if (command.pmWeights)
    {
        detail::take_first_error(status, reset_active(*command.pmWeights));
    }

    command.channels.fill(channel_type::NONE);
    command.channel_idx.fill(static_cast<uint32_t>(channel_type::NONE));
    command.channel_array_size = 0;
    return status;
}

} // namespace slot_command_api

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

/**
 * @file bench_slot_command_reset.cpp
 * @brief Compare legacy cell_group_command::reset() with occupancy-aware
 *        reset_active() on the same occupancy. Not a CTest: timings are
 *        host/load-sensitive. Seed occupancy outside the timed region; abort
 *        if reset_active() reports corrupt occupancy so a bad seed cannot
 *        silently fall back to the full reset and look like a no-op win.
 */

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <string>
#include <string_view>
#include <vector>

#include <wise_enum/wise_enum.h>

#include "slot_command/slot_command.hpp"
#include "slot_command_reset/slot_command_reset.hpp"

namespace {

using clock = std::chrono::steady_clock;
using slot_command_api::cell_group_command;
using slot_command_api::channel_type;
using slot_command_api::reset_active;

struct Stats
{
    std::uint64_t min{};
    std::uint64_t max{};
    std::uint64_t avg{};
    std::uint64_t median{};
    std::uint64_t p95{};
    std::uint64_t p99{};
};

template <typename T>
void do_not_optimize(T const& value) noexcept
{
    asm volatile("" : : "r,m"(value) : "memory");
}

Stats calculate_stats(std::vector<std::uint64_t> durations)
{
    if (durations.empty())
    {
        return {};
    }
    std::sort(durations.begin(), durations.end());
    Stats stats;
    stats.min = durations.front();
    stats.max = durations.back();
    const auto sum = std::accumulate(durations.begin(), durations.end(), std::uint64_t{0});
    stats.avg = sum / durations.size();
    const auto n = durations.size();
    const auto mid = n / 2;
    stats.median = (n % 2U == 0U) ? (durations[mid - 1] + durations[mid]) / 2 : durations[mid];
    // Integer nearest-rank (ceil(n * p / 100), 0-based): avoid size_t -> double (Wconversion).
    const auto last = n - 1U;
    const auto p95_rank = (n * 95U + 99U) / 100U;
    const auto p99_rank = (n * 99U + 99U) / 100U;
    stats.p95 = durations[std::min(p95_rank - 1U, last)];
    stats.p99 = durations[std::min(p99_rank - 1U, last)];
    return stats;
}

void print_stats(std::string_view name, const Stats& stats, int iterations)
{
    std::cout << name << " (n=" << iterations << "): "
              << "min=" << stats.min << "ns, "
              << "max=" << stats.max << "ns, "
              << "avg=" << stats.avg << "ns, "
              << "med=" << stats.median << "ns, "
              << "p95=" << stats.p95 << "ns, "
              << "p99=" << stats.p99 << "ns\n";
}

void seed_pusch(slot_command_api::pusch_params& params,
                std::uint16_t n_cells,
                std::uint16_t n_ues)
{
    params.cell_grp_info.nCells  = n_cells;
    params.cell_grp_info.nUes    = n_ues;
    params.cell_grp_info.nUeGrps = (n_ues == 0) ? 0 : 1;
    if (n_ues == 0)
    {
        return;
    }
    auto& group = params.ue_grp_info[0];
    group.nUes        = n_ues;
    group.pUePrmIdxs  = &params.ue_index_info[0];
    group.pDmrsDynPrm = &params.ue_dmrs_info[0];
    group.pCellPrm    = params.cell_dyn_info;
}

void seed_pdsch(slot_command_api::pdsch_params& params,
                std::uint16_t n_cells,
                std::uint16_t n_ues)
{
    params.cell_grp_info.nCells              = n_cells;
    params.cell_grp_info.nUes                = n_ues;
    params.cell_grp_info.nCws                = n_ues;
    params.cell_grp_info.nCsiRsPrms          = 0;
    params.cell_grp_info.nPrecodingMatrices  = 0;
    params.num_csirs_info                    = 0;
    params.cell_grp_info.nUeGrps             = (n_ues == 0) ? 0 : 1;
    if (n_ues == 0)
    {
        return;
    }
    auto& group = params.ue_grp_info[0];
    group.nUes        = n_ues;
    group.pUePrmIdxs  = &params.ue_index_info[0];
    group.pDmrsDynPrm = &params.ue_dmrs_info[0];
    group.rbBitmap    = &params.ue_rb_bitmap[0][0];
    group.pCellPrm    = params.cell_dyn_info;
    params.num_ra_type0_info[0] = 0;
}

void seed_csirs(slot_command_api::csirs_params& params,
                std::uint16_t n_cells,
                std::uint16_t n_pdus)
{
    params.nCells          = n_cells;
    params.lastCell        = n_cells;
    params.numPcBf         = n_pdus;
    params.nCsirsRrcDynPrm = n_pdus;
    params.cell_index_list.clear();
    params.cell_index_list.reserve(n_cells);
    for (std::uint16_t cell = 0; cell < n_cells; ++cell)
    {
        params.cell_index_list.push_back(cell);
    }
    for (std::uint16_t pdu = 0; pdu < n_pdus; ++pdu)
    {
        params.csirsList[pdu].startRb = 0;
        params.csirsList[pdu].nRb =
            static_cast<std::uint16_t>(slot_command_api::detail::CSIRS_REMAP_PRBS_PER_SYMBOL);
        params.pcAndBf[pdu].num_prgs          = 1;
        params.pcAndBf[pdu].prg_size          = 1;
        params.pcAndBf[pdu].dig_bf_interfaces = 1;
    }
}

void seed_srs(slot_command_api::srs_params& params, std::uint16_t n_cells)
{
    params.cell_grp_info.nCells  = n_cells;
    params.cell_grp_info.nSrsUes = n_cells;
    params.cell_index_list.clear();
    params.phy_cell_index_list.clear();
    for (std::uint16_t cell = 0; cell < n_cells; ++cell)
    {
        const auto cell_index = static_cast<std::int32_t>(cell);
        params.cell_index_list.push_back(cell_index);
        params.phy_cell_index_list.push_back(cell_index);
    }
}

void seed_bfw(slot_command_api::bfw_params& params, std::uint16_t n_groups)
{
    params.bfw_dyn_info.nUeGrps = n_groups;
}

struct Occupancy
{
    std::uint16_t pdsch_cells{};
    std::uint16_t pdsch_ues{};
    std::uint16_t pusch_cells{};
    std::uint16_t pusch_ues{};
    std::uint16_t csirs_cells{};
    std::uint16_t csirs_pdus{};
    std::uint16_t srs_cells{};
    std::uint16_t bfw_groups{};
    // PUCCH/PDCCH_DL/PDCCH_UL/PRACH/PBCH have no occupancy-aware reset_active()
    // overload -- their trait falls back to the channel's own full reset() --
    // so there is nothing to seed for them. This only controls whether they are
    // *registered* (channel_array/channel_idx), so reset_active(cell_group_command&)
    // sweeps over them like a real slot would instead of skipping them entirely.
    bool legacy_channels_registered{};
};

void seed(cell_group_command& grp, const Occupancy& occ)
{
    if (occ.pdsch_cells != 0 || occ.pdsch_ues != 0)
    {
        (void)grp.get_pdsch_params();
        seed_pdsch(*grp.pdsch, occ.pdsch_cells, occ.pdsch_ues);
    }
    if (occ.pusch_cells != 0 || occ.pusch_ues != 0)
    {
        (void)grp.get_pusch_params();
        seed_pusch(*grp.pusch, occ.pusch_cells, occ.pusch_ues);
    }
    if (occ.csirs_cells != 0)
    {
        (void)grp.get_csirs_params();
        seed_csirs(*grp.csirs, occ.csirs_cells, occ.csirs_pdus);
    }
    if (occ.srs_cells != 0)
    {
        (void)grp.get_srs_params();
        seed_srs(*grp.srs, occ.srs_cells);
    }
    if (occ.bfw_groups != 0)
    {
        (void)grp.get_bfw_params();
        seed_bfw(*grp.bfw, occ.bfw_groups);
    }
    if (occ.legacy_channels_registered)
    {
        (void)grp.get_pucch_params();
        grp.ensure_pdcch_params(channel_type::PDCCH_DL);
        grp.ensure_pdcch_params(channel_type::PDCCH_UL);
        (void)grp.get_prach_params();
        (void)grp.get_pbch_params();
    }
}

std::size_t pdsch_live_bytes(const Occupancy& occ)
{
    using slot_command_api::pdsch_params;
    pdsch_params const* const dummy = nullptr;
    const auto n_cells = static_cast<std::size_t>(occ.pdsch_cells);
    const auto n_ues   = static_cast<std::size_t>(occ.pdsch_ues);
    const auto n_grps  = (n_ues == 0) ? 0U : 1U;
    return n_cells * sizeof(dummy->cell_dyn_info[0]) +
           n_cells * sizeof(dummy->cell_metrics_info[0]) +
           n_cells * sizeof(dummy->nue_grps_per_cell[0]) +
           n_ues * sizeof(dummy->ue_tb_ptr[0]) +
           n_ues * sizeof(dummy->ue_info[0]) +
           n_ues * sizeof(dummy->ue_cw_info[0]) +
           n_grps * sizeof(dummy->ue_grp_info[0]) +
           n_grps * sizeof(dummy->ue_dmrs_info[0]) +
           n_ues * sizeof(dummy->ue_index_info[0]) +
           n_grps * sizeof(dummy->ue_rb_bitmap[0]);
}

std::size_t pusch_live_bytes(const Occupancy& occ)
{
    using slot_command_api::pusch_params;
    pusch_params const* const dummy = nullptr;
    const auto n_cells = static_cast<std::size_t>(occ.pusch_cells);
    const auto n_ues   = static_cast<std::size_t>(occ.pusch_ues);
    const auto n_grps  = (n_ues == 0) ? 0U : 1U;
    return n_cells * sizeof(dummy->cell_dyn_info[0]) +
           n_cells * sizeof(dummy->cell_ue_group_idx_start[0]) +
           n_cells * sizeof(dummy->nue_grps_per_cell[0]) +
           n_ues * sizeof(dummy->ue_info[0]) +
           n_ues * sizeof(dummy->uci_info[0]) +
           n_ues * sizeof(dummy->ue_tb_size[0]) +
           n_grps * sizeof(dummy->ue_grp_info[0]) +
           n_grps * sizeof(dummy->ue_dmrs_info[0]) +
           n_ues * sizeof(dummy->ue_index_info[0]);
}

std::size_t csirs_live_bytes(const Occupancy& occ)
{
    using slot_command_api::csirs_params;
    csirs_params const* const dummy = nullptr;
    const auto n_cells = static_cast<std::size_t>(occ.csirs_cells);
    const auto n_pdus  = static_cast<std::size_t>(occ.csirs_pdus);
    return n_pdus * sizeof(dummy->static_bfwCoeff_mem_info[0]) +
           n_cells * sizeof(dummy->reMap[0]) +
           n_cells * sizeof(dummy->cellInfo[0]) +
           n_pdus * sizeof(dummy->csirsList[0]) +
           sizeof(dummy->symbolMapArray);
}

std::size_t srs_live_bytes(const Occupancy& occ)
{
    using slot_command_api::srs_params;
    srs_params const* const dummy = nullptr;
    const auto n_cells = static_cast<std::size_t>(occ.srs_cells);
    return n_cells * sizeof(dummy->dl_ul_bwp_max_prg[0]) +
           n_cells * sizeof(dummy->srs_ue_per_cell[0]);
}

std::size_t bfw_live_bytes(const Occupancy& occ)
{
    using slot_command_api::bfw_params;
    bfw_params const* const dummy = nullptr;
    const auto n_groups = static_cast<std::size_t>(occ.bfw_groups);
    return n_groups * sizeof(dummy->ue_grp_info[0]);
}

std::size_t live_bytes(const Occupancy& occ)
{
    return pdsch_live_bytes(occ) + pusch_live_bytes(occ) + csirs_live_bytes(occ) +
           srs_live_bytes(occ) + bfw_live_bytes(occ);
}

void run_scenario(cell_group_command& grp,
                  std::string_view name,
                  const Occupancy& occ,
                  int warmup,
                  int iterations)
{
    std::cout << "\n=== " << name << " ===\n"
              << "occupancy: pdsch cells/ues=" << occ.pdsch_cells << "/" << occ.pdsch_ues
              << " pusch cells/ues=" << occ.pusch_cells << "/" << occ.pusch_ues
              << " csirs cells/pdus=" << occ.csirs_cells << "/" << occ.csirs_pdus
              << " srs cells=" << occ.srs_cells
              << " bfw groups=" << occ.bfw_groups
              << " legacy channels=" << (occ.legacy_channels_registered ? "registered" : "none")
              << "\n"
              << "approx live bytes (occupancy-cleared arrays only): " << live_bytes(occ)
              << "  MAX_CELLS_PER_CELL_GROUP=" << slot_command_api::MAX_CELLS_PER_CELL_GROUP
              << "  MAX_PDSCH_UE_PER_TTI=" << slot_command_api::MAX_PDSCH_UE_PER_TTI
              << "  MAX_PUSCH_UE_PER_TTI=" << slot_command_api::MAX_PUSCH_UE_PER_TTI << "\n";

    std::vector<std::uint64_t> legacy;
    std::vector<std::uint64_t> active;
    legacy.reserve(static_cast<std::size_t>(iterations));
    active.reserve(static_cast<std::size_t>(iterations));

    auto time_legacy = [&]() {
        seed(grp, occ);
        const auto begin = clock::now();
        grp.reset();
        const auto end = clock::now();
        do_not_optimize(grp.channel_array_size);
        return static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count());
    };

    auto time_active = [&]() {
        seed(grp, occ);
        const auto begin = clock::now();
        const auto result = reset_active(grp);
        const auto end = clock::now();
        do_not_optimize(grp.channel_array_size);
        if (!result)
        {
            std::cerr << name << ": reset_active failed ("
                      << wise_enum::to_string(result.error())
                      << "); occupancy seed is invalid, aborting.\n";
            std::exit(1);
        }
        return static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count());
    };

    for (int i = 0; i < warmup; ++i)
    {
        (void)time_legacy();
        (void)time_active();
    }
    for (int i = 0; i < iterations; ++i)
    {
        legacy.push_back(time_legacy());
        active.push_back(time_active());
    }

    const auto legacy_stats = calculate_stats(std::move(legacy));
    const auto active_stats = calculate_stats(std::move(active));
    print_stats("reset()        ", legacy_stats, iterations);
    print_stats("reset_active() ", active_stats, iterations);
    if (active_stats.median != 0)
    {
        const auto speedup =
            static_cast<double>(legacy_stats.median) / static_cast<double>(active_stats.median);
        std::cout << "median speedup (legacy/active): " << speedup << "x\n";
    }
}

} // namespace

int main(int argc, char** argv)
{
    int iterations = 2000;
    int warmup     = 50;
    if (argc > 1)
    {
        iterations = std::atoi(argv[1]);
    }
    if (argc > 2)
    {
        warmup = std::atoi(argv[2]);
    }
    if (iterations <= 0 || warmup < 0)
    {
        std::cerr << "usage: bench_slot_command_reset [iterations=2000] [warmup=50]\n";
        return 1;
    }

    std::cout << "slot_command reset microbenchmark\n"
              << "legacy reset() vs occupancy-aware reset_active()\n"
              << "warmup=" << warmup << " iterations=" << iterations << "\n"
              << "PUCCH/PDCCH/PBCH/PRACH still use full reset() when those channels "
                 "are registered; only the \"realistic full slot\" scenario below "
                 "registers them.\n";

    cell_group_command grp{};

    const auto max_cells = static_cast<std::uint16_t>(slot_command_api::MAX_CELLS_PER_CELL_GROUP);
    const auto max_pdsch = static_cast<std::uint16_t>(slot_command_api::MAX_PDSCH_UE_PER_TTI);
    const auto max_pusch = static_cast<std::uint16_t>(slot_command_api::MAX_PUSCH_UE_PER_TTI);

    run_scenario(grp, "empty (no registered channels)", Occupancy{}, warmup, iterations);
    run_scenario(grp,
                 "sparse DL (1 PDSCH cell, 2 UEs)",
                 Occupancy{.pdsch_cells = 1, .pdsch_ues = 2},
                 warmup,
                 iterations);
    run_scenario(grp,
                 "CSI-RS (4 cells, 4 PDUs)",
                 Occupancy{.csirs_cells = 4, .csirs_pdus = 4},
                 warmup,
                 iterations);
    run_scenario(grp,
                 "SRS (4 cells)",
                 Occupancy{.srs_cells = 4},
                 warmup,
                 iterations);
    run_scenario(grp,
                 "mixed (PDSCH+PUSCH+CSI-RS+SRS, 4 cells)",
                 Occupancy{.pdsch_cells = 4,
                           .pdsch_ues   = 8,
                           .pusch_cells = 4,
                           .pusch_ues   = 8,
                           .csirs_cells = 4,
                           .csirs_pdus  = 4,
                           .srs_cells   = 4},
                 warmup,
                 iterations);
    run_scenario(grp,
                 "max configured cells/UEs (PDSCH+PUSCH+CSI-RS+SRS)",
                 Occupancy{.pdsch_cells = max_cells,
                           .pdsch_ues   = max_pdsch,
                           .pusch_cells = max_cells,
                           .pusch_ues   = max_pusch,
                           .csirs_cells = max_cells,
                           .csirs_pdus  = max_cells,
                           .srs_cells   = max_cells},
                 warmup,
                 iterations);

    // Realistic full slot: 20 cells, 4 UEs/cell on PDSCH+PUSCH, and every channel
    // type registered -- including PUCCH/PDCCH_DL/PDCCH_UL/PRACH/PBCH, which have
    // no occupancy-aware path and always take the legacy per-channel reset(). This
    // measures reset_active(cell_group_command&)'s actual per-slot cost when the
    // sweep has to walk the full channel set a slot realistically carries, not
    // just the subset with an occupancy-aware overload.
    constexpr std::uint16_t REALISTIC_CELLS        = 20;
    constexpr std::uint16_t REALISTIC_UES_PER_CELL = 4;
    constexpr std::uint16_t REALISTIC_UES          = static_cast<std::uint16_t>(
        REALISTIC_CELLS * REALISTIC_UES_PER_CELL);
    run_scenario(grp,
                 "realistic full slot (20 cells, 4 UEs/cell, all channels)",
                 Occupancy{.pdsch_cells = REALISTIC_CELLS,
                           .pdsch_ues   = REALISTIC_UES,
                           .pusch_cells = REALISTIC_CELLS,
                           .pusch_ues   = REALISTIC_UES,
                           .csirs_cells = REALISTIC_CELLS,
                           .csirs_pdus  = REALISTIC_CELLS,
                           .srs_cells   = REALISTIC_CELLS,
                           .bfw_groups  = REALISTIC_CELLS,
                           .legacy_channels_registered = true},
                 warmup,
                 iterations);

    std::cout << "\n=== Benchmark completed ===\n";
    return 0;
}

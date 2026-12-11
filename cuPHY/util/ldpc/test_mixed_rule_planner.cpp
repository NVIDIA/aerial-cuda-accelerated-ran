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

// Standalone CPU checks of the rule planner; see README.md for the build command.
// No argument: run the checks. --dump [blocks|z]: read "Z p BG Kb codewords" lines from stdin, print one bin ID per line.
// --time: print the median CPU time per plan() call.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <random>
#include <string_view>
#include <utility>
#include <vector>
#include "ldpc_mixed_rule_planner.hpp"

namespace
{
using ldpc2::rule_order;
using ldpc2::rule_tb;

void require(bool condition, const char* what)
{
    if(!condition)
    {
        std::fprintf(stderr, "FAILED: %s\n", what);
        std::exit(1);
    }
}

// The 3,456 configs of the 13 groups: one TB per (Z, p), BG1 Kb 22, BG2 Kb 10.
std::vector<rule_tb> sweep(int codewords)
{
    constexpr int legal_z[] = {2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,18,20,22,24,26,28,30,
        32,36,40,44,48,52,56,60,64,72,80,88,96,104,112,120,128,144,160,176,192,208,224,240,256,288,320,352,384};
    std::vector<rule_tb> tbs;
    for(const auto& group : ldpc2::rule_groups)
        for(int z : legal_z)
            for(int p = group.p_lo; p <= group.p_hi && z >= group.z_lo && z <= group.z_hi; ++p)
                tbs.push_back({z, p, group.bg, group.bg == 1 ? 22 : 10, codewords});
    return tbs;
}

// Bin limits and numbering of a plan.
void check_plan(const ldpc2::mixed_rule_planner& planner, const std::vector<rule_tb>& tbs, int num_bins, rule_order order)
{
    const auto bins = planner.bins();
    const auto groups = planner.bin_groups();
    require(static_cast<int>(groups.size()) == num_bins, "one group per bin");
    std::vector<std::vector<int>> members(static_cast<size_t>(num_bins));
    std::vector<long> blocks(static_cast<size_t>(num_bins));
    for(size_t i = 0; i < tbs.size(); ++i)
    {
        require(bins[i] >= 0 && bins[i] < num_bins, "every TB in one bin");
        members[static_cast<size_t>(bins[i])].push_back(static_cast<int>(i));
        blocks[static_cast<size_t>(bins[i])] += (tbs[i].codewords + 1) / 2;
    }
    for(int b = 0; b < num_bins; ++b)
    {
        const auto& bin = members[static_cast<size_t>(b)];
        require(!bin.empty() && bin.size() <= 32, "1..32 TBs per bin");
        std::vector<int> zs;
        for(int i : bin)
        {
            const auto& tb = tbs[static_cast<size_t>(i)];
            require(ldpc2::mixed_rule_planner::group_of(tb) == groups[static_cast<size_t>(b)], "one group per bin");
            require(tb.kb == tbs[static_cast<size_t>(bin[0])].kb, "one Kb per bin");
            if(std::find(zs.begin(), zs.end(), tb.Z) == zs.end()) zs.push_back(tb.Z);
        }
        require(zs.size() <= 8, "at most 8 distinct Z per bin");
        const int g = groups[static_cast<size_t>(b)];
        if(g == ldpc2::rule_no_group) require(bin.size() == 1, "a TB outside every group has its own bin");
        else if(ldpc2::rule_groups[g].algo == 204) require(zs.size() == 1, "ALGO 204 bins have one Z");
        if(b > 0 && order == rule_order::z) require(groups[static_cast<size_t>(b - 1)] <= g, "z order: bins in group order");
        if(b > 0 && order == rule_order::blocks)
            require(blocks[static_cast<size_t>(b - 1)] >= blocks[static_cast<size_t>(b)], "blocks order: heaviest first");
    }
}

int plan_count(ldpc2::mixed_rule_planner& planner, const std::vector<rule_tb>& tbs, rule_order order = rule_order::blocks)
{
    const auto result = planner.plan(tbs.data(), static_cast<int>(tbs.size()), order);
    require(result.has_value(), "valid input planned");
    check_plan(planner, tbs, *result, order);
    return *result;
}

int dump(rule_order order)
{
    std::vector<rule_tb> tbs;
    rule_tb tb{};
    while(std::cin >> tb.Z >> tb.parity >> tb.bg >> tb.kb >> tb.codewords) tbs.push_back(tb);
    ldpc2::mixed_rule_planner planner;
    const auto result = planner.plan(tbs.data(), static_cast<int>(tbs.size()), order);
    if(!result)
    {
        std::puts("error");
        return 1;
    }
    for(int bin : planner.bins()) std::printf("%d\n", bin);
    return 0;
}

// Median per-call time over 9 samples. Calls cycle through 64 inputs, so the branch predictor cannot learn one input.
double time_us(ldpc2::mixed_rule_planner& planner, const std::vector<std::vector<rule_tb>>& inputs)
{
    const int size = static_cast<int>(inputs[0].size());
    const int calls = std::max(256, 2000000 / size);
    std::vector<double> samples;
    long checksum = 0;
    for(int sample = 0; sample < 9; ++sample)
    {
        const auto begin = std::chrono::steady_clock::now();
        for(int call = 0; call < calls; ++call)
            checksum += *planner.plan(inputs[static_cast<size_t>(call) % inputs.size()].data(), size);
        samples.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - begin).count() / calls);
    }
    require(checksum > 0, "timing result used");
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

int time_cases()
{
    ldpc2::mixed_rule_planner planner;
    std::mt19937 random(1);
    struct timing_case final { const char* name; int tbs; bool shuffled; };
    constexpr timing_case cases[] = {{"full sweep, group order", 3456, false}, {"full sweep, random order", 3456, true},
        {"random subset", 670, true}, {"random subset", 200, true}, {"random subset", 150, true}, {"random batch", 32, true}};
    std::printf("| Input (64 variants) | TBs | CBs per TB | Bins min-max | Median us per call |\n|---|---|---|---|---|\n");
    for(int codewords : {1, 16})
    {
        for(const auto& c : cases)
        {
            std::vector<std::vector<rule_tb>> inputs(64, sweep(codewords));
            int low = 1 << 30, high = 0;
            for(auto& input : inputs)
            {
                if(c.shuffled) std::shuffle(input.begin(), input.end(), random);
                input.resize(static_cast<size_t>(c.tbs));
                const int bins = plan_count(planner, input);
                low = std::min(low, bins);
                high = std::max(high, bins);
            }
            std::printf("| %s | %d | %d | %d-%d | %.2f |\n", c.name, c.tbs, codewords, low, high, time_us(planner, inputs));
        }
    }
    return 0;
}
}

int main(int argc, char** argv)
{
    if(argc >= 2 && argc <= 3 && std::string_view(argv[1]) == "--dump")
    {
        const std::string_view order = argc == 3 ? argv[2] : "blocks";
        require(order == "blocks" || order == "z", "--dump order: blocks or z");
        return dump(order == "z" ? rule_order::z : rule_order::blocks);
    }
    if(argc == 2 && std::string_view(argv[1]) == "--time") return time_cases();
    require(argc == 1, "usage: test_mixed_rule_planner [--dump [blocks|z] | --time]");

    // Keep the former CLI eligibility contract across every parity/Z boundary.
    struct eligibility_case { int algo, bg, p_lo, p_hi, z_lo, z_hi; };
    constexpr eligibility_case eligibility[] = {
        {201, 1, 4, 11, 32, 384}, {202, 1, 12, 21, 32, 384},
        {203, 1, 22, 34, 32, 384}, {204, 1, 35, 46, 32, 384},
        {205, 2, 4, 42, 32, 384}, {211, 1, 4, 13, 2, 30}, {212, 2, 4, 42, 2, 30}};
    constexpr int liftings[] = {2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,18,20,22,24,26,28,30,
        32,36,40,44,48,52,56,60,64,72,80,88,96,104,112,120,128,144,160,176,192,208,224,240,256,288,320,352,384};
    for(int z = -1; z <= 400; ++z)
    {
        const bool legal_z = std::find(std::begin(liftings), std::end(liftings), z) != std::end(liftings);
        require(ldpc2::mixed_rule_planner::legal_lifting(z) == legal_z, "shared legal lifting check");
        for(const auto& c : eligibility)
            for(int bg : {1, 2})
                for(int p = 0; p <= 47; ++p)
                {
                    const rule_tb tb{z, p, bg, bg == 1 ? 22 : 10, 1};
                    const bool expected = legal_z && bg == c.bg && p >= c.p_lo && p <= c.p_hi && z >= c.z_lo && z <= c.z_hi;
                    require((ldpc2::mixed_rule_planner::group_of(tb, c.algo) != ldpc2::rule_no_group) == expected,
                            "shared algorithm eligibility preserves CLI ranges");
                    require(ldpc2::mixed_rule_planner::group_of(tb, 999) == ldpc2::rule_no_group,
                            "unknown algorithm is ineligible");
                }
    }

    ldpc2::mixed_rule_planner planner;
    // Full sweep: fixed Z for 201/204, 32-wide Z intervals for 202/203/205, full-range small-Z bins.
    require(sweep(1).size() == 3456, "3,456 configs");
    require(plan_count(planner, sweep(1)) == 180, "full sweep, 1 CB: 180 bins");
    require(plan_count(planner, sweep(4)) == 180, "full sweep, 4 CBs: 180 bins");
    require(plan_count(planner, sweep(16)) == 180, "full sweep, 16 CBs: 180 bins");

    // Sparse wide-Z inputs keep their geometry restrictions even at low CB loads.
    std::vector<rule_tb> wide = {{384, 12, 1, 22, 4}, {32, 13, 1, 22, 1}};
    require(plan_count(planner, wide) == 2, "202 at 4 CBs: zbin32");
    wide[0].codewords = 5;
    require(plan_count(planner, wide) == 2, "202 at 5 CBs: zbin32");
    require(plan_count(planner, {{36, 12, 1, 22, 4}, {64, 13, 1, 22, 4}}) == 1, "202 same interval");
    require(plan_count(planner, {{32, 22, 1, 22, 4}, {384, 22, 1, 22, 4}}) == 2, "203 wide Z at low load");
    require(plan_count(planner, {{32, 5, 1, 22, 16}, {384, 5, 1, 22, 16}}) == 2, "201 wide Z");
    require(plan_count(planner, {{36, 5, 1, 22, 16}, {64, 5, 1, 22, 16}}) == 2, "201 same interval still splits Z");
    require(plan_count(planner, {{32, 5, 2, 10, 16}, {384, 5, 2, 10, 16}}) == 2, "205 wide Z");
    require(plan_count(planner, {{384, 4, 1, 22, 16}, {384, 11, 1, 22, 16}}) == 1, "201 still mixes parity at one Z");
    require(plan_count(planner, {{36, 6, 1, 22, 16}, {64, 6, 1, 22, 16}}) == 2, "201 p above 5 still splits Z");
    require(plan_count(planner, {{36, 5, 2, 10, 16}, {64, 5, 2, 10, 16}}) == 1, "205 same interval");
    require(plan_count(planner, {{64, 5, 2, 10, 4}, {72, 5, 2, 10, 4}}) == 2, "205 adjacent intervals");
    require(plan_count(planner, {{36, 21, 2, 10, 4}, {64, 22, 2, 10, 4}}) == 2, "205 parity bands remain separate");
    require(plan_count(planner, {{36, 5, 2, 6, 4}, {64, 5, 2, 10, 4}}) == 2, "205 interval does not cross Kb");
    require(plan_count(planner, {{36, 5, 2, 10, 17}, {64, 5, 2, 10, 16}}) == 2, "205 above 16 splits Z");

    // Above 16 CBs: one Z per bin in every group.
    std::vector<rule_tb> heavy = {{2, 4, 1, 22, 16}, {30, 4, 1, 22, 1}};
    require(plan_count(planner, heavy) == 1, "211 at 16 CBs: one bin");
    heavy[0].codewords = 17;
    require(plan_count(planner, heavy) == 2, "211 at 17 CBs: one Z per bin");

    // ALGO 204: one Z per bin, so Z < 256 and Z >= 256 never share a bin.
    require(plan_count(planner, {{224, 40, 1, 22, 1}, {256, 40, 1, 22, 1}, {224, 41, 1, 22, 1}}) == 2, "204 per Z");

    // TBs outside every group: own bins, also for equal configs. p 1..3 is legal but in no group.
    std::vector<rule_tb> gap = {{16, 20, 1, 22, 1}, {16, 20, 1, 22, 1}, {16, 4, 1, 22, 1}, {16, 5, 1, 22, 1}, {64, 2, 1, 22, 1}};
    require(plan_count(planner, gap) == 4, "gap TBs in own bins");
    require(planner.bin_algo(planner.bins()[2]) == 211 && planner.bins()[2] == planner.bins()[3], "211 TBs share a bin");
    require(planner.bin_algo(planner.bins()[0]) == 0 && planner.bins()[0] != planner.bins()[1], "gap TB: ALGO 0");

    // 40 TBs of one config: 32 + 8. Kb splits BG2 TBs.
    require(plan_count(planner, std::vector<rule_tb>(40, {384, 4, 1, 22, 1})) == 2, "32-TB cap");
    require(plan_count(planner, {{64, 4, 2, 10, 1}, {36, 4, 2, 9, 1}, {64, 5, 2, 10, 1}}) == 2, "Kb split");
    require(planner.bins()[0] == planner.bins()[2], "same Kb shares a bin");

    // Nine Z of one part: 8 + 1.
    std::vector<rule_tb> nine;
    for(int z : {2, 3, 4, 5, 6, 7, 8, 9, 10}) nine.push_back({z, 4, 1, 22, 1});
    require(plan_count(planner, nine) == 2 && planner.bins()[0] == planner.bins()[7] && planner.bins()[8] != planner.bins()[7],
            "8-Z cap");

    // Order: same bins in both orders; blocks renumbers them over all groups, ties in fill order.
    // Bins: 201 Z 64 (8 CBs: 4 blocks), 201 Z 72 (3 CBs: 2), 201 Z 80 (2 CBs: 1), 201 Z 384 (17 CBs: 9; one Z per bin
    // in 201), 202 Z 64 (2 + 2 CBs: 2).
    const std::vector<rule_tb> mixed = {{64, 4, 1, 22, 8}, {72, 4, 1, 22, 3}, {64, 12, 1, 22, 2}, {64, 13, 1, 22, 2},
                                        {80, 4, 1, 22, 2}, {384, 4, 1, 22, 17}};
    require(plan_count(planner, mixed, rule_order::z) == 5, "z order: 5 bins");
    const std::vector<int> by_z(planner.bins().begin(), planner.bins().end());
    require(by_z == std::vector<int>{0, 1, 4, 4, 2, 3}, "z order: group, then Z");
    require(plan_count(planner, mixed) == 5, "blocks order: 5 bins");
    const std::vector<int> by_blocks(planner.bins().begin(), planner.bins().end());
    require(by_blocks == std::vector<int>{1, 2, 3, 3, 4, 0}, "blocks order: heaviest first, tie in fill order");
    require(planner.bin_algo(3) == 202 && planner.bin_algo(4) == 201, "blocks order: groups follow their bins");
    for(int codewords : {1, 16})
    {
        const auto tbs = sweep(codewords);
        const int num_bins = plan_count(planner, tbs, rule_order::z);
        std::vector<int> z_bins(planner.bins().begin(), planner.bins().end());
        require(plan_count(planner, tbs, rule_order::blocks) == num_bins, "full sweep: same bin count in both orders");
        std::vector<int> map(static_cast<size_t>(num_bins), -1);
        for(size_t i = 0; i < tbs.size(); ++i)
        {
            auto& mapped = map[static_cast<size_t>(z_bins[i])];
            require(mapped < 0 || mapped == planner.bins()[i], "full sweep: same bins in both orders");
            mapped = planner.bins()[i];
        }
        std::sort(map.begin(), map.end());
        require(std::adjacent_find(map.begin(), map.end()) == map.end(), "full sweep: one bin for one bin");
    }

    // Invalid input.
    const rule_tb good{384, 4, 1, 22, 1};
    require(!planner.plan(nullptr, 1) && !planner.plan(&good, 0), "invalid shape");
    for(const rule_tb bad : {rule_tb{100, 4, 1, 22, 1}, rule_tb{0, 4, 1, 22, 1}, rule_tb{385, 4, 1, 22, 1},
                             rule_tb{384, 4, 3, 22, 1}, rule_tb{384, 0, 1, 22, 1}, rule_tb{384, 47, 1, 22, 1},
                             rule_tb{384, 43, 2, 10, 1}, rule_tb{384, 4, 1, 22, 0}, rule_tb{384, 4, 1, 21, 1},
                             rule_tb{384, 4, 2, 22, 1}, rule_tb{384, 4, 2, 7, 1}})
    {
        const rule_tb pair[] = {good, bad};
        const auto result = planner.plan(pair, 2);
        require(!result && result.error() == ldpc2::rule_planner_error::invalid_tb, "invalid TB rejected");
    }
    std::puts("test_mixed_rule_planner: all checks passed");
    return 0;
}

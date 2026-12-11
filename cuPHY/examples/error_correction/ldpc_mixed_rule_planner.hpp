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

#ifndef LDPC_MIXED_RULE_PLANNER_HPP_INCLUDED_
#define LDPC_MIXED_RULE_PLANNER_HPP_INCLUDED_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <numeric>
#include <span>
#include <vector>
#include <tl/expected.hpp>

namespace ldpc2
{
// Rule planner: bins for any number of TBs, from a batching heuristic measured on GB203.
// Split the TBs by (group, Kb, part); pack each split with the max_merge fill.
// Part per group: one Z for ALGO 201/204 or when any TB in the group exceeds 16 CBs.
// Otherwise ALGO 202/203/205 share ceil(Z/32), i.e. (32(k-1), 32k], and
// ALGO 211/212 allow the group's full Z range.
struct rule_tb final { int Z, parity, bg, kb, codewords; };
struct rule_group final { const char* name; int algo, bg, p_lo, p_hi, z_lo, z_hi; };
enum class rule_planner_error { invalid_shape, invalid_tb };
// Bin numbering sets node creation order, not execution order. blocks: heaviest workload first; z: fill order.
enum class rule_order { blocks, z };

inline constexpr int rule_algo201 = 201, rule_algo202 = 202, rule_algo203 = 203, rule_algo204 = 204, rule_algo205 = 205;
inline constexpr int rule_codewords_per_pair = 2;

// Same bands as bench_mixed_group.py GROUPS. ALGO 204 splits Z < 256 from Z >= 256.
inline constexpr rule_group rule_groups[] = {
    {"201", rule_algo201, 1, 4, 11, 32, 384},       {"202", rule_algo202, 1, 12, 21, 32, 384},     {"203", rule_algo203, 1, 22, 34, 32, 384},
    {"204-lowZ", rule_algo204, 1, 35, 46, 32, 255}, {"204-highZ", rule_algo204, 1, 35, 46, 256, 384},
    {"205-a", rule_algo205, 2, 4, 21, 32, 384},     {"205-b", rule_algo205, 2, 22, 29, 32, 384},   {"205-c", rule_algo205, 2, 30, 42, 32, 384},
    {"211", 211, 1, 4, 13, 2, 30},
    {"212-a", 212, 2, 4, 12, 2, 30},       {"212-b", 212, 2, 13, 22, 2, 30},     {"212-c", 212, 2, 23, 32, 2, 30},
    {"212-d", 212, 2, 33, 42, 2, 30}};
inline constexpr int rule_group_count = static_cast<int>(std::size(rule_groups));
// Group index of a TB outside every group (for example BG1 Z < 32, p >= 14: ALGO 33). Each such TB has its own bin.
inline constexpr int rule_no_group = rule_group_count;
inline constexpr int rule_max_tbs = 32;       // CUPHY_LDPC_DECODE_DESC_MAX_TB
inline constexpr int rule_max_liftings = 8;   // mixed_lifting_capacity
// The 32/64-CB checks and random batches up to 511 CBs per TB retain one Z per bin above 16 CBs.
inline constexpr int rule_heavy_load_codewords = 16;

class mixed_rule_planner final
{
public:
    /** Plan count TBs from tbs; count must be positive and tbs non-null.
     * TBs need legal NR Z, BG 1/2, compatible Kb, parity 1..46 (BG1) or 1..42 (BG2), and positive codewords.
     * Each bin holds at most 32 TBs and eight liftings; the batch has no 32-TB limit.
     * z numbers bins in (group, Kb, part, Z, p, input index) fill order; blocks sorts by the block key below.
     * @return Bin count (must be checked), invalid_shape for bad pointer/count, or invalid_tb.
     * Result views must be reacquired after plan(); a failed call does not promise to preserve previous results.
     */
    [[nodiscard]] tl::expected<int, rule_planner_error> plan(const rule_tb* tbs, int count, rule_order order = rule_order::blocks)
    {
        if(tbs == nullptr || count < 1)
            return tl::unexpected(rule_planner_error::invalid_shape);
        int max_codewords[rule_group_count + 1]{};
        groups_.resize(static_cast<std::size_t>(count));
        for(int i = 0; i < count; ++i)
        {
            const auto& tb = tbs[i];
            if(!legal(tb)) return tl::unexpected(rule_planner_error::invalid_tb);
            const int g = group_of(tb);
            groups_[static_cast<std::size_t>(i)] = g;
            max_codewords[g] = std::max(max_codewords[g], tb.codewords);
        }
        // Key bits: group 4 | Kb 5 | part 9 | Z 9 | p 6 | index 31.
        keys_.resize(static_cast<std::size_t>(count));
        for(int i = 0; i < count; ++i)
        {
            const auto& tb = tbs[i];
            const int g = groups_[static_cast<std::size_t>(i)];
            const auto field = [](int value) { return static_cast<std::uint64_t>(value); };
            keys_[static_cast<std::size_t>(i)] = field(g) << 60 | field(tb.kb) << 55 | field(part(g, tb.Z, max_codewords[g])) << 46 |
                                            field(tb.Z) << 37 | field(tb.parity) << 31 | field(i);
        }
        std::sort(keys_.begin(), keys_.end());
        bins_.resize(static_cast<std::size_t>(count));
        bin_groups_.clear();
        std::uint64_t split = ~std::uint64_t{0};
        int last_z = 0, size = 0, liftings = 0;
        for(const std::uint64_t key : keys_)
        {
            const int index = static_cast<int>(key & 0x7fffffffu);
            const int z = tbs[index].Z;
            const int g = static_cast<int>(key >> 60);
            const bool new_z = size == 0 || z != last_z;
            if(key >> 46 != split || g == rule_no_group || size == rule_max_tbs || (new_z && liftings == rule_max_liftings))
            {
                bin_groups_.push_back(g);
                split = key >> 46;
                size = liftings = 0;
            }
            liftings += size == 0 || z != last_z;
            last_z = z;
            ++size;
            bins_[static_cast<std::size_t>(index)] = static_cast<int>(bin_groups_.size()) - 1;
        }
        if(order != rule_order::z) number_by_blocks(tbs, count);
        return static_cast<int>(bin_groups_.size());
    }

    /** @return Borrowed bin ID per TB in input order; use only after successful plan(), until the next call. */
    [[nodiscard]] std::span<const int> bins() const { return bins_; }
    /** @return Borrowed group index per bin; same lifetime as bins(). */
    [[nodiscard]] std::span<const int> bin_groups() const { return bin_groups_; }
    /** @pre Successful plan() and 0 <= bin < bin_groups().size().
     * @return ALGO of the bin, or 0 for a TB outside every group; must be checked before dispatch.
     */
    [[nodiscard]] int bin_algo(int bin) const
    {
        const int g = bin_groups_[static_cast<std::size_t>(bin)];
        return g == rule_no_group ? 0 : rule_groups[g].algo;
    }

    /** @return Group index for BG/p/Z and algo (0 allows any), or rule_no_group. */
    [[nodiscard]] static int group_of(const rule_tb& tb, int algo = 0)
    {
        if(!legal_lifting(tb.Z)) return rule_no_group;
        for(int g = 0; g < rule_group_count; ++g)
        {
            const auto& group = rule_groups[g];
            if((algo == 0 || algo == group.algo) && tb.bg == group.bg && tb.parity >= group.p_lo && tb.parity <= group.p_hi && tb.Z >= group.z_lo && tb.Z <= group.z_hi)
                return g;
        }
        return rule_no_group;
    }

    /** @return Whether z is a legal NR lifting size. */
    [[nodiscard]] static bool legal_lifting(int z)
    {
        return z >= 0 && z < static_cast<int>(legal_z.size()) && legal_z[static_cast<std::size_t>(z)];
    }

    /** @pre z is a legal NR lifting. @return CTA shape class, encoded to sort ascending in Z. */
    [[nodiscard]] static int zbin32(int z) { return z >= 32 ? 32 + (z + 31) / 32 : 32 - 32 / z; }

private:
    static constexpr auto legal_z = []
    {
        constexpr int values[] = {2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,18,20,22,24,26,28,30,
            32,36,40,44,48,52,56,60,64,72,80,88,96,104,112,120,128,144,160,176,192,208,224,240,256,288,320,352,384};
        std::array<bool, 385> table{};
        for(int z : values) table[static_cast<std::size_t>(z)] = true;
        return table;
    }();

    [[nodiscard]] static bool legal(const rule_tb& tb)
    {
        const bool kb = tb.bg == 1 ? tb.kb == 22 : tb.kb == 6 || tb.kb == 8 || tb.kb == 9 || tb.kb == 10;
        return (tb.bg == 1 || tb.bg == 2) && kb && tb.parity >= 1 && tb.parity <= (tb.bg == 1 ? 46 : 42) && tb.codewords >= 1 &&
               legal_lifting(tb.Z);
    }

    // TBs with the same part key may share a bin.
    [[nodiscard]] static int part(int g, int z, int max_codewords)
    {
        if(g == rule_no_group) return 0;
        const int algo = rule_groups[g].algo;
        if(algo == rule_algo201 || algo == rule_algo204 || max_codewords > rule_heavy_load_codewords) return z;
        if(algo == rule_algo202 || algo == rule_algo203 || algo == rule_algo205) return zbin32(z);
        return 0;
    }

    /** Heaviest workload first; ties keep fill order.
     *
     * Key = sum ceil(codewords / 2), not the CTA count at Z < 32.
     * @param[in] tbs Transport blocks to rank.
     * @param[in] count Number of transport blocks.
     */
    void number_by_blocks(const rule_tb* tbs, int count)
    {
        const std::size_t num_bins = bin_groups_.size();
        blocks_.assign(num_bins, 0);
        for(int i = 0; i < count; ++i)
            blocks_[static_cast<std::size_t>(bins_[static_cast<std::size_t>(i)])] += (static_cast<std::int64_t>(tbs[i].codewords) + rule_codewords_per_pair - 1) / rule_codewords_per_pair;
        order_.resize(num_bins);
        std::iota(order_.begin(), order_.end(), 0);
        std::sort(order_.begin(), order_.end(), [&](int a, int b)
        {
            const auto blocks_a = blocks_[static_cast<std::size_t>(a)], blocks_b = blocks_[static_cast<std::size_t>(b)];
            return blocks_a != blocks_b ? blocks_a > blocks_b : a < b;
        });
        rank_.resize(num_bins);
        for(std::size_t rank = 0; rank < num_bins; ++rank)
        {
            const auto old = static_cast<std::size_t>(order_[rank]);
            rank_[old] = static_cast<int>(rank);
            groups_[rank] = bin_groups_[old];  // groups_ is free after the fill; num_bins <= count
        }
        std::copy_n(groups_.begin(), num_bins, bin_groups_.begin());
        for(auto& bin : bins_) bin = rank_[static_cast<std::size_t>(bin)];
    }

    std::vector<int> groups_, bins_, bin_groups_, order_, rank_;
    std::vector<std::int64_t> blocks_;
    std::vector<std::uint64_t> keys_;
};
}
#endif

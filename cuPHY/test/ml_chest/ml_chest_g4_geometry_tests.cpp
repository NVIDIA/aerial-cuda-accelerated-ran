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

#include "chain_common.cuh"

#include <initializer_list>
#include <gtest/gtest.h>

namespace {
using namespace mlchest::g4;

/**
 * Check bounds, disjoint ownership and coverage for each feasible G4 segment run.
 * @tparam K Sample extent in units of 64 output rows.
 * @tparam NS Candidate item sizes from the production plan table.
 */
template <int K, int... NS>
void check_segment_geometry()
{
    constexpr int sizes[] = {NS...};
    static_assert((2 * K) % sizes[0] == 0, "the first candidate must always fit the c0 fallback");
    // Exercise both aligned and unaligned bands, including the last partial window.
    for (int lo = 0; lo < 64 * K; lo += 16) {
        for (int hi = lo + 1; hi <= 64 * K; ++hi) {
            for (int n : sizes) {
                int a = -1;
                const int count = seg_count_rt(make_int2(lo, hi), n, K, a);
                if (!seg_items_fit(count, n, K)) continue; // excluded by every production size selector
                int owners[static_cast<std::size_t>(2 * K)]{};
                for (int r = 0; r < count; ++r) {
                    const int start = a + r * n;
                    ASSERT_GE(start, 0);
                    ASSERT_LE(start + n, 2 * K);
                    for (int w = start; w < start + n; ++w) {
                        ASSERT_EQ(++owners[w], 1) << "K=" << K << " n=" << n << " lo=" << lo << " hi=" << hi;
                    }
                    // Both item encodings must round-trip without changing sample ownership.
                    for (int bits : {16, kG4SegBits}) {
                        const int entry = ((1 << bits) - 1) / (2 * K) - 1;
                        const int word = (entry * (2 * K) + start) | (n << bits);
                        const int seg = word & ((1 << bits) - 1);
                        ASSERT_EQ(seg / (2 * K), entry);
                        ASSERT_EQ(seg % (2 * K), start);
                        ASSERT_EQ(word >> bits, n);
                    }
                }
                for (int w = lo / 32; w <= (hi - 1) / 32; ++w) {
                    ASSERT_EQ(owners[w], 1) << "K=" << K << " n=" << n << " lo=" << lo << " hi=" << hi;
                }
            }
        }
    }
    for (int n : sizes) {
        int a = -1;
        EXPECT_EQ(seg_count_rt(make_int2(0, 0), n, K, a), 0);
        EXPECT_EQ(a, 0);
        EXPECT_EQ(seg_count_rt(make_int2(64 * K, 64 * K + 32), n, K, a), 0);
        EXPECT_EQ(a, 0);
    }
    int a = -1;
    EXPECT_EQ(seg_count_rt(make_int2(0, 64 * K), 0, K, a), 0);
    EXPECT_EQ(a, 0);
}

#define G4_GEOMETRY_CASE(k, role, ...) \
    TEST(MlBasedG4Geometry, WindowRunsK##k) { check_segment_geometry<k, __VA_ARGS__>(); }
G4_LIST(G4_GEOMETRY_CASE)
#undef G4_GEOMETRY_CASE

TEST(MlBasedG4Geometry, RejectRunsThatCannotFit)
{
    int a = -1;
    // H768/B7/48 SMs/full bands: the original cost model selected n9 (21 items).
    // Starts 0,9,15 gave windows 15..17 two writers. Three n9 items cannot fit.
    EXPECT_EQ(seg_count_rt(make_int2(0, 768), 9, 12, a), 3);
    EXPECT_FALSE(seg_items_fit(3, 9, 12));
    // Default wrapper at 116 PRBs: start=36, key mask {37,730}, band [36,732).
    // B7/48 SMs again selected n9: starts 1,10,15 overlap windows 15..18 (Y480..607).
    EXPECT_EQ(seg_count_rt(make_int2(36, 732), 9, 12, a), 3);
    EXPECT_FALSE(seg_items_fit(3, 9, 12));
    EXPECT_EQ(seg_count_rt(make_int2(0, 1664), 3, 26, a), 18);
    EXPECT_FALSE(seg_items_fit(18, 3, 26));
}

TEST(MlBasedG4Geometry, RebaseWholeTailRun)
{
    int a = -1;
    // Previously starts 17,18 overlapped five windows; now starts 12,18 are adjacent.
    EXPECT_EQ(seg_count_rt(make_int2(17 * 32, 768), 6, 12, a), 2);
    EXPECT_EQ(a, 12);
}

TEST(MlBasedG4Geometry, RetainFeasibleNonDivisorSizes)
{
    int a = -1;
    EXPECT_EQ(seg_count_rt(make_int2(0, 18 * 32), 9, 12, a), 2);
    EXPECT_EQ(a, 0);
    EXPECT_TRUE(seg_items_fit(2, 9, 12));
}
} // namespace

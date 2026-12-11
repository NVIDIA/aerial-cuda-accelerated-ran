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

// make_fill_regions_launch: the regions that the fill kernel gets and the width of its grid. The
// kernel writes need a device, so these tests do not check them.

#include <gtest/gtest.h>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include "generic_kernel_functions.hpp"

namespace {

constexpr uint32_t SEED_BITS = 0x461C4000U; // 10000.0F, the 1/Ree seed

// Host words stand in for device addresses: make_fill_regions_launch does not read or write them.
class MakeFillRegionsLaunch : public testing::Test
{
protected:
    // A region at words_[word], so that each region has its own non-null address.
    [[nodiscard]] FillRegion region(const std::size_t word, const std::size_t n_words, const uint32_t value = 0U)
    {
        return {.addr = &words_.at(word), .n_words = n_words, .value = value};
    }

    // N one-word regions, at words_[0] to words_[N - 1].
    template <std::size_t N>
    [[nodiscard]] std::array<FillRegion, N> one_word_regions()
    {
        std::array<FillRegion, N> regions{};
        for(std::size_t i = 0; i < N; ++i)
        {
            regions[i] = region(i, 1);
        }
        return regions;
    }

    std::array<uint32_t, MAX_FILL_REGIONS + 1> words_{};
};

TEST_F(MakeFillRegionsLaunch, EmptyListLaunchesNothing)
{
    const std::optional<FillRegionsLaunch> launch = make_fill_regions_launch({});
    ASSERT_TRUE(launch.has_value());
    EXPECT_EQ(launch->num_regions, 0U);
    EXPECT_EQ(launch->num_null, 0U);
}

TEST_F(MakeFillRegionsLaunch, PacksRegionsInOrderAndSkipsNullOrEmptyEntries)
{
    const std::array<FillRegion, 5> regions{region(0, 10, SEED_BITS),
                                            FillRegion{.addr = nullptr, .n_words = 7, .value = 1U},
                                            region(2, 0, 2U),
                                            region(3, 300, 0U),
                                            FillRegion{.addr = nullptr, .n_words = 0, .value = 3U}};
    const std::optional<FillRegionsLaunch> launch = make_fill_regions_launch(regions);
    ASSERT_TRUE(launch.has_value());
    EXPECT_EQ(launch->num_regions, 2U);
    EXPECT_EQ(launch->num_null, 2U);
    EXPECT_EQ(launch->params.region[0].addr, &words_[0]);
    EXPECT_EQ(launch->params.region[0].n_words, 10U);
    EXPECT_EQ(launch->params.region[0].value, SEED_BITS);
    EXPECT_EQ(launch->params.region[1].addr, &words_[3]);
    EXPECT_EQ(launch->params.region[1].n_words, 300U);
    EXPECT_EQ(launch->params.region[1].value, 0U);
    // Rows after the last packed region stay empty.
    EXPECT_EQ(launch->params.region[2].addr, nullptr);
    // The largest region has 300 words: 2 blocks of 256 threads.
    EXPECT_EQ(launch->num_blocks, 2U);
}

TEST_F(MakeFillRegionsLaunch, NullOrEmptyEntriesOnlyLaunchNothing)
{
    const std::array<FillRegion, 2> regions{FillRegion{.addr = nullptr, .n_words = 5, .value = 0U}, region(1, 0)};
    const std::optional<FillRegionsLaunch> launch = make_fill_regions_launch(regions);
    ASSERT_TRUE(launch.has_value());
    EXPECT_EQ(launch->num_regions, 0U);
    EXPECT_EQ(launch->num_null, 1U);
}

TEST_F(MakeFillRegionsLaunch, TakesExactlyMaxRegions)
{
    const std::optional<FillRegionsLaunch> launch = make_fill_regions_launch(one_word_regions<MAX_FILL_REGIONS>());
    ASSERT_TRUE(launch.has_value());
    EXPECT_EQ(launch->num_regions, MAX_FILL_REGIONS);
    EXPECT_EQ(launch->params.region[MAX_FILL_REGIONS - 1].addr, &words_[MAX_FILL_REGIONS - 1]);
}

TEST_F(MakeFillRegionsLaunch, RejectsMoreThanMaxRegions)
{
    EXPECT_FALSE(make_fill_regions_launch(one_word_regions<MAX_FILL_REGIONS + 1>()).has_value());
}

// Grid width for a largest region of n_words words: n_words / 256 rounded up, at most 128 blocks.
struct GridWidthCase
{
    std::size_t n_words;
    uint32_t    num_blocks;
};

class FillRegionsGridWidth : public MakeFillRegionsLaunch, public testing::WithParamInterface<GridWidthCase> {};

TEST_P(FillRegionsGridWidth, CoversTheLargestRegion)
{
    const std::array<FillRegion, 2> regions{region(0, 1), region(1, GetParam().n_words)};
    const std::optional<FillRegionsLaunch> launch = make_fill_regions_launch(regions);
    ASSERT_TRUE(launch.has_value());
    EXPECT_EQ(launch->num_blocks, GetParam().num_blocks);
}

INSTANTIATE_TEST_SUITE_P(RegionSizes, FillRegionsGridWidth, testing::Values(
    GridWidthCase{1, 1},
    GridWidthCase{255, 1},
    GridWidthCase{256, 1},
    GridWidthCase{257, 2},
    GridWidthCase{32768, 128},                                   // one word per thread
    GridWidthCase{32769, 128},                                   // capped: the grid-stride loop writes the last word
    GridWidthCase{std::numeric_limits<std::size_t>::max(), 128}  // the round-up does not wrap
));

} // namespace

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

#include <cstddef>
#include <cstdint>

#include <gtest/gtest.h>

#include "bit_utils.hpp"

namespace {

// bit_utils.hpp already static_asserts these boundaries at compile time, where
// the argument is always a constant expression. These cases pass a runtime
// value, which is how every caller uses it.
TEST(LowBitsMask, SetsRequestedLowBits)
{
    std::size_t n = 0U;
    EXPECT_EQ(nv::lowBitsMask(n), std::uint64_t{0x0000000000000000});

    n = 1U;
    EXPECT_EQ(nv::lowBitsMask(n), std::uint64_t{0x0000000000000001});

    n = 4U;
    EXPECT_EQ(nv::lowBitsMask(n), std::uint64_t{0x000000000000000F});

    n = 32U;
    EXPECT_EQ(nv::lowBitsMask(n), std::uint64_t{0x00000000FFFFFFFF});

    n = 63U;
    EXPECT_EQ(nv::lowBitsMask(n), std::uint64_t{0x7FFFFFFFFFFFFFFF});
}

// A shift of 64 or more is undefined behaviour, which is the reason the
// saturation exists rather than a convenience.
TEST(LowBitsMask, SaturatesAtSixtyFourBits)
{
    std::size_t n = 64U;
    EXPECT_EQ(nv::lowBitsMask(n), ~std::uint64_t{0});

    n = 65U;
    EXPECT_EQ(nv::lowBitsMask(n), ~std::uint64_t{0});

    n = 4096U;
    EXPECT_EQ(nv::lowBitsMask(n), ~std::uint64_t{0});
}

} // namespace

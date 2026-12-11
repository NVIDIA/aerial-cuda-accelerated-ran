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

#include "model/third_party/chain/common/entry_activity.h"

#include <array>
#include <cstddef>
#include <cstdint>

#include <gtest/gtest.h>

namespace {

constexpr int kEntryCount = 4;
constexpr uint32_t kMaskCount = 1U << kEntryCount;

TEST(MlBasedEntryActivity, EveryPackedRangeUsesAllOfItsSampleFlags)
{
    std::array<uint32_t, kEntryCount> flags{};
    for (uint32_t mask = 0; mask < kMaskCount; ++mask) {
        for (int sample = 0; sample < kEntryCount; ++sample) {
            flags[static_cast<std::size_t>(sample)] = (mask >> sample) & 1U;
        }
        for (int first = 0; first <= kEntryCount; ++first) {
            for (int count = 0; count <= kEntryCount - first; ++count) {
                SCOPED_TRACE(::testing::Message() << "mask=" << mask
                             << " first=" << first << " count=" << count);
                const auto rangeMask = ((1U << count) - 1U) << first;
                EXPECT_EQ((mask & rangeMask) != 0,
                          mlchest::entryRangeIsActive(flags.data(), first, count));
                EXPECT_EQ(count > 0, mlchest::entryRangeIsActive(nullptr, first, count));
            }
        }
    }
}

TEST(MlBasedEntryActivity, EveryNonzeroFlagIsActive)
{
    static constexpr std::array<uint32_t, kEntryCount> flags{0U, 2U, 0U, 0x80000000U};
    EXPECT_FALSE(mlchest::entryRangeIsActive(flags.data(), 0, 1));
    EXPECT_TRUE(mlchest::entryRangeIsActive(flags.data(), 1, 1));
    EXPECT_FALSE(mlchest::entryRangeIsActive(flags.data(), 2, 1));
    EXPECT_TRUE(mlchest::entryRangeIsActive(flags.data(), 3, 1));
}

} // namespace

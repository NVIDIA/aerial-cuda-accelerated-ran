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

#include "staging_buffer.h"
#include "ml_chest_test_allocation.hpp"

#include <cstddef>
#include <cstdint>
#include <utility>

#include <gtest/gtest.h>

namespace {

using Buffer = mlbased_core::StagingBuffer<uint32_t>;
constexpr std::size_t kElementCount = 4;
constexpr uint32_t kValue = 23;

static_assert(noexcept(std::declval<Buffer&>().reset()));

[[nodiscard]] std::size_t resetAllocations(Buffer& buffer) noexcept
{
    const auto before = allocation_probe::rejected;
    const bool previous = allocation_probe::deny;
    allocation_probe::deny = true;
    buffer.reset();
    allocation_probe::deny = previous;
    return allocation_probe::rejected - before;
}

TEST(MlChestStagingBufferHost, ResetClearsStorageAndCountWithoutAllocating)
{
    Buffer buffer{kElementCount};
    ASSERT_NE(nullptr, buffer.data_host());
    buffer.data_host()[0] = kValue;
    EXPECT_EQ(kElementCount, buffer.size());
    EXPECT_EQ(0U, resetAllocations(buffer));
    EXPECT_EQ(0U, buffer.size());
    EXPECT_EQ(0U, buffer.size_bytes());
    EXPECT_EQ(nullptr, buffer.data_host());
    EXPECT_EQ(nullptr, buffer.data_device());
    EXPECT_EQ(0U, resetAllocations(buffer));
}

TEST(MlChestStagingBufferHost, ResetPreservesAnotherCopiesStorage)
{
    Buffer buffer{kElementCount};
    ASSERT_NE(nullptr, buffer.data_host());
    buffer.data_host()[0] = kValue;
    Buffer retained = buffer;
    const uint32_t* const original = retained.data_host();

    EXPECT_EQ(0U, resetAllocations(buffer));
    EXPECT_EQ(nullptr, buffer.data_host());
    EXPECT_EQ(0U, buffer.size());
    EXPECT_EQ(original, retained.data_host());
    EXPECT_EQ(kElementCount, retained.size());
    EXPECT_EQ(kValue, retained.data_host()[0]);
    EXPECT_EQ(0U, resetAllocations(retained));
    EXPECT_EQ(nullptr, retained.data_host());
    EXPECT_EQ(0U, retained.size());
}

TEST(MlChestStagingBufferHost, EmptyResetDoesNotAllocate)
{
    Buffer buffer{0};
    EXPECT_EQ(0U, resetAllocations(buffer));
    EXPECT_EQ(0U, resetAllocations(buffer));
    EXPECT_EQ(0U, buffer.size());
    EXPECT_EQ(nullptr, buffer.data_host());
    EXPECT_EQ(nullptr, buffer.data_device());
}

TEST(MlChestStagingBufferHost, CanReplaceStorageAfterReset)
{
    Buffer buffer{kElementCount};
    EXPECT_EQ(0U, resetAllocations(buffer));
    buffer = Buffer{kElementCount};
    ASSERT_NE(nullptr, buffer.data_host());
    EXPECT_EQ(kElementCount, buffer.size());
    EXPECT_EQ(kElementCount * sizeof(uint32_t), buffer.size_bytes());
    EXPECT_EQ(0U, buffer.data_host()[0]);
    EXPECT_EQ(nullptr, buffer.data_device());
    buffer.data_host()[0] = kValue;
    EXPECT_EQ(kValue, std::as_const(buffer).data_host()[0]);
}

} // namespace

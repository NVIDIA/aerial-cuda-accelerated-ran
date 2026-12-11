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

#include <cstdint>
#include <exception>
#include <limits>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>

#include <NamedType/named_type.hpp>
#include <gtest/gtest.h>

#include "oran/oran_common.hpp"

using namespace aerial::oran;
using namespace aerial::oran::literals;

/**
 * @brief Test user-defined literal for CellId
 */
TEST(CellIdTest, UserDefinedLiteral) {
    const auto id = 42_cellid;
    EXPECT_EQ(id.get(), 42);

    const auto zero = 0_cellid;
    EXPECT_EQ(zero.get(), 0);

    const auto max_valid = 65534_cellid;
    EXPECT_EQ(max_valid.get(), 65534);
}

/**
 * @brief Test Comparable skill - all comparison operators
 */
TEST(CellIdTest, Comparison) {
    const auto id1 = 10_cellid;
    const auto id2 = 20_cellid;
    const auto id3 = 10_cellid;

    // Less than
    EXPECT_LT(id1, id2);
    EXPECT_FALSE(id2 < id1);
    EXPECT_FALSE(id1 < id3);

    // Less than or equal
    EXPECT_LE(id1, id2);
    EXPECT_LE(id1, id3);
    EXPECT_FALSE(id2 <= id1);

    // Greater than
    EXPECT_GT(id2, id1);
    EXPECT_FALSE(id1 > id2);
    EXPECT_FALSE(id1 > id3);

    // Greater than or equal
    EXPECT_GE(id2, id1);
    EXPECT_GE(id1, id3);
    EXPECT_FALSE(id1 >= id2);

    // Not equal - use .get() to avoid C++20 operator!= ambiguity with GCC
    EXPECT_NE(id1.get(), id2.get());

    // Equal - test via .get() to avoid C++20 operator== ambiguity
    EXPECT_EQ(id1.get(), id3.get());
    EXPECT_NE(id1.get(), id2.get());
}

/**
 * @brief Test Printable skill - operator<<
 */
TEST(CellIdTest, Printable) {
    const auto id = 123_cellid;
    std::ostringstream oss;
    oss << id;
    EXPECT_EQ(oss.str(), "123");

    // Test with different values
    std::ostringstream oss2;
    oss2 << 0_cellid;
    EXPECT_EQ(oss2.str(), "0");

    std::ostringstream oss3;
    oss3 << 65534_cellid; // NOLINT(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)
    EXPECT_EQ(oss3.str(), "65534");
}

/**
 * @brief Test Hashable skill - std::hash support
 */
TEST(CellIdTest, Hashable) {
    const auto id1 = 50_cellid;
    const auto id2 = 50_cellid;
    const auto id3 = 51_cellid;

    const std::hash<CellId> hasher;

    // Same values should hash to same result
    EXPECT_EQ(hasher(id1), hasher(id2));

    // Different values should (very likely) hash to different results
    EXPECT_NE(hasher(id1), hasher(id3));

    // Test that CellId can be used in unordered_map
    std::unordered_map<CellId, std::string> cell_map;
    cell_map[id1] = "cell_50";
    cell_map[id3] = "cell_51";

    EXPECT_EQ(cell_map[id1], "cell_50");
    EXPECT_EQ(cell_map[id3], "cell_51");
    EXPECT_EQ(cell_map.size(), 2);
}

/**
 * @brief Test bit index conversion for bitmap operations
 */
TEST(CellIdTest, AsBitIndex) {
    const auto id = 5_cellid;

    // Test as_bit_index() free function
    const std::uint64_t bitmap = 1ULL << as_bit_index(id);
    EXPECT_EQ(bitmap, 0x20); // Bit 5 set

    // Test explicit .get() method
    const std::uint64_t bitmap2 = 1ULL << id.get();
    EXPECT_EQ(bitmap, bitmap2);

    // Test with zero
    const auto zero = 0_cellid;
    EXPECT_EQ(as_bit_index(zero), 0);
    EXPECT_EQ(1ULL << as_bit_index(zero), 1);

    // Test with higher value
    const auto high = 63_cellid;
    EXPECT_EQ(as_bit_index(high), 63);
    EXPECT_EQ(1ULL << as_bit_index(high), 0x8000000000000000ULL);
}

/**
 * @brief Test FAPI message conversion helper with valid inputs
 */
TEST(CellIdTest, FromFapiMsg) {
    const std::int32_t fapi_id = 100;
    const auto cell_id = from_fapi_msg(fapi_id);
    EXPECT_EQ(cell_id.get(), 100);

    // Test with zero
    const auto zero_cell = from_fapi_msg(0);
    EXPECT_EQ(zero_cell.get(), 0);

    // Test with maximum valid value
    const auto max_cell = from_fapi_msg(65534);
    EXPECT_EQ(max_cell.get(), 65534);
}

/**
 * @brief Test FAPI message conversion with invalid negative input
 */
TEST(CellIdTest, FromFapiMsgInvalidNegative) {
    EXPECT_THROW(std::ignore = from_fapi_msg(-1), std::exception);
    EXPECT_THROW(std::ignore = from_fapi_msg(-100), std::exception);
}

/**
 * @brief Test FAPI message conversion with invalid too-large input
 */
TEST(CellIdTest, FromFapiMsgInvalidTooLarge) {
    EXPECT_THROW(
            std::ignore = from_fapi_msg(65535),
            std::exception); // Reserved for INVALID_ORAN_CELL_ID
    EXPECT_THROW(std::ignore = from_fapi_msg(65536), std::exception);
    EXPECT_THROW(std::ignore = from_fapi_msg(100000), std::exception);
}

/**
 * @brief Test INVALID_ORAN_CELL_ID constant
 */
TEST(CellIdTest, InvalidCellId) {
    // Check value
    EXPECT_EQ(INVALID_ORAN_CELL_ID.get(), 65535);
    EXPECT_EQ(INVALID_ORAN_CELL_ID.get(), std::numeric_limits<std::uint16_t>::max());

    // Ensure INVALID_ORAN_CELL_ID is greater than all valid cell IDs
    const auto max_valid = 65534_cellid;
    EXPECT_GT(INVALID_ORAN_CELL_ID, max_valid);

    // Test that INVALID_ORAN_CELL_ID can be used in comparisons
    const auto some_cell = 100_cellid;
    EXPECT_NE(some_cell.get(), INVALID_ORAN_CELL_ID.get());
}

/**
 * @brief Test CellId with construction from raw uint16_t
 */
TEST(CellIdTest, DirectConstruction) {
    const CellId id{42};
    EXPECT_EQ(id.get(), 42);

    const CellId zero{0};
    EXPECT_EQ(zero.get(), 0);
}

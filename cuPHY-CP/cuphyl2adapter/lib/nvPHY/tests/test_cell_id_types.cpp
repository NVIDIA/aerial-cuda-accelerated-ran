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

#include <cstdint>
#include <type_traits>
#include <unordered_map>

#include <gtest/gtest.h>

#include "nv_cell_id_types.hpp"

namespace {

using nv::lookup_mac_cell_id;
using nv::lookup_phy_cell_id;
using nv::mac_to_phy_cell_map;
using nv::MacCellId;
using nv::phy_to_mac_cell_map;
using nv::PhyCellId;

// ---------------------------------------------------------------------------
// Layout
// ---------------------------------------------------------------------------

TEST(CellIdTypes, LayoutMatchesUnderlying) {
    EXPECT_EQ(sizeof(MacCellId), sizeof(std::int32_t));
    EXPECT_EQ(sizeof(PhyCellId), sizeof(std::int32_t));
    EXPECT_EQ(alignof(MacCellId), alignof(std::int32_t));
    EXPECT_EQ(alignof(PhyCellId), alignof(std::int32_t));
}

// ---------------------------------------------------------------------------
// No-implicit-cross-conversion (the lens-flip assertion)
// ---------------------------------------------------------------------------

TEST(CellIdTypes, NoImplicitCrossConversion) {
    // MacCellId ↔ PhyCellId must not implicitly convert
    EXPECT_FALSE((std::is_convertible_v<MacCellId, PhyCellId>));
    EXPECT_FALSE((std::is_constructible_v<PhyCellId, MacCellId>));
    EXPECT_FALSE((std::is_convertible_v<PhyCellId, MacCellId>));
    EXPECT_FALSE((std::is_constructible_v<MacCellId, PhyCellId>));

    // Raw int32_t must not implicitly convert to either strong type
    EXPECT_FALSE((std::is_convertible_v<std::int32_t, MacCellId>));
    EXPECT_FALSE((std::is_convertible_v<std::int32_t, PhyCellId>));

    // .get() round-trips the value
    EXPECT_EQ(MacCellId{42}.get(), 42);
    EXPECT_EQ(PhyCellId{7}.get(), 7);
}

// ---------------------------------------------------------------------------
// Comparable
// ---------------------------------------------------------------------------

TEST(CellIdTypes, Comparable) {
    EXPECT_EQ(MacCellId{3}, MacCellId{3});
    EXPECT_NE(MacCellId{3}, MacCellId{4});
    EXPECT_EQ(PhyCellId{1}, PhyCellId{1});
    EXPECT_NE(PhyCellId{1}, PhyCellId{2});
}

// ---------------------------------------------------------------------------
// Hashable
// ---------------------------------------------------------------------------

TEST(CellIdTypes, HashableAsMapKey) {
    mac_to_phy_cell_map fwd;
    fwd[MacCellId{1}] = PhyCellId{10};
    fwd[MacCellId{2}] = PhyCellId{20};

    EXPECT_EQ(fwd.at(MacCellId{1}), PhyCellId{10});
    EXPECT_EQ(fwd.at(MacCellId{2}), PhyCellId{20});

    // Equal keys produce equal hashes
    std::hash<MacCellId> hasher;
    EXPECT_EQ(hasher(MacCellId{5}), hasher(MacCellId{5}));
}

// ---------------------------------------------------------------------------
// lookup_phy_cell_id / lookup_mac_cell_id
// ---------------------------------------------------------------------------

TEST(CellIdTypesLookup, MappedResolvesBothDirections) {
    mac_to_phy_cell_map fwd;
    phy_to_mac_cell_map rev;

    // mac 0,1,2 → phy 5,9,2
    fwd.insert_or_assign(MacCellId{0}, PhyCellId{5});
    fwd.insert_or_assign(MacCellId{1}, PhyCellId{9});
    fwd.insert_or_assign(MacCellId{2}, PhyCellId{2});
    rev.insert_or_assign(PhyCellId{5}, MacCellId{0});
    rev.insert_or_assign(PhyCellId{9}, MacCellId{1});
    rev.insert_or_assign(PhyCellId{2}, MacCellId{2});

    // Forward
    EXPECT_EQ(lookup_phy_cell_id(fwd, MacCellId{0}).value(), PhyCellId{5});
    EXPECT_EQ(lookup_phy_cell_id(fwd, MacCellId{1}).value(), PhyCellId{9});
    EXPECT_EQ(lookup_phy_cell_id(fwd, MacCellId{2}).value(), PhyCellId{2});

    // Reverse
    EXPECT_EQ(lookup_mac_cell_id(rev, PhyCellId{5}).value(), MacCellId{0});
    EXPECT_EQ(lookup_mac_cell_id(rev, PhyCellId{9}).value(), MacCellId{1});
    EXPECT_EQ(lookup_mac_cell_id(rev, PhyCellId{2}).value(), MacCellId{2});

    // Round-trip
    for (std::int32_t m = 0; m < 3; ++m) {
        const auto phy = lookup_phy_cell_id(fwd, MacCellId{m});
        ASSERT_TRUE(phy.has_value());
        const auto mac = lookup_mac_cell_id(rev, phy.value());
        ASSERT_TRUE(mac.has_value());
        EXPECT_EQ(mac.value(), MacCellId{m});
    }
}

TEST(CellIdTypesLookup, MissingKeyReturnsNulloptAndDoesNotInsert) {
    mac_to_phy_cell_map fwd;
    fwd.insert_or_assign(MacCellId{1}, PhyCellId{10});
    const auto sz_before = fwd.size();

    // Key 99 not in map → std::nullopt ('not found' is distinct from 'cell 0')
    const auto result = lookup_phy_cell_id(fwd, MacCellId{99});
    EXPECT_FALSE(result.has_value());

    // Map size unchanged — no silent default-insertion
    EXPECT_EQ(fwd.size(), sz_before);
    EXPECT_EQ(fwd.find(MacCellId{99}), fwd.end());
}

TEST(CellIdTypesLookup, MissingKeyReturnsNulloptReverseDirection) {
    phy_to_mac_cell_map rev{};
    rev.insert_or_assign(PhyCellId{1}, MacCellId{10});
    const auto sz_before = rev.size();

    // Key 99 not in map → std::nullopt (reverse direction)
    const auto result = lookup_mac_cell_id(rev, PhyCellId{99});
    EXPECT_FALSE(result.has_value());

    // Map size unchanged — no silent default-insertion
    EXPECT_EQ(rev.size(), sz_before);
    EXPECT_EQ(rev.find(PhyCellId{99}), rev.end());
}

// The accessors get_phy_cell_id/get_mac_cell_id unwrap the optional with
// .value_or(T{0}), preserving the legacy 0-on-miss behavior at the call sites.
// They live in nv_phy_mac_transport.hpp, which pulls nvIPC and is too heavy for
// this pure-std test binary; the explicit-fallback contract is therefore not
// exercised here. The lookup helpers above are the unit under test.

} // namespace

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

#include <array>
#include <cstdint>
#include <memory>
#include <string_view>

#include <fmt/format.h>
#include <gtest/gtest.h>
#include <tl/expected.hpp>
#include <wise_enum.h>

#include "oran/srs_utils.hpp"

namespace {

using aerial::oran::calculate_srs_allocation;
using aerial::oran::calculate_srs_slot_offset;
using aerial::oran::get_srs_bandwidth;
using aerial::oran::SrsAllocationParams;
using aerial::oran::SrsError;
using aerial::oran::SrsSlotOffsetParams;

// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

// ============================================================================
// Test Data Structures
// ============================================================================

struct BandwidthLookupTestCase final {
    std::string_view description;
    std::uint8_t config_index{};
    std::uint8_t bandwidth_index{};
    std::uint16_t expected_m_srs{};
    std::uint8_t expected_n_b{};
    bool expect_error{};
    SrsError expected_error{};
};

struct AllocationTestCase final {
    std::string_view description;
    SrsAllocationParams params;
    std::uint16_t expected_rb_start{};
    std::uint16_t expected_rb_size{};
    bool expect_error{};
    SrsError expected_error{};
};

// ============================================================================
// Bandwidth Lookup Tests
// ============================================================================

constexpr std::array BANDWIDTH_LOOKUP_TEST_CASES = {
        // Valid corner cases
        BandwidthLookupTestCase{"C_SRS=0_B_SRS=0", 0, 0, 4, 1, false, SrsError::InvalidConfigIndex},
        BandwidthLookupTestCase{"C_SRS=0_B_SRS=3", 0, 3, 4, 1, false, SrsError::InvalidConfigIndex},
        BandwidthLookupTestCase{
                "C_SRS=63_B_SRS=0", 63, 0, 272, 1, false, SrsError::InvalidConfigIndex},
        BandwidthLookupTestCase{
                "C_SRS=63_B_SRS=3", 63, 3, 4, 2, false, SrsError::InvalidConfigIndex},

        // Middle of table
        BandwidthLookupTestCase{
                "C_SRS=9_B_SRS=0", 9, 0, 32, 1, false, SrsError::InvalidConfigIndex},
        BandwidthLookupTestCase{
                "C_SRS=9_B_SRS=1", 9, 1, 16, 2, false, SrsError::InvalidConfigIndex},
        BandwidthLookupTestCase{"C_SRS=9_B_SRS=2", 9, 2, 8, 2, false, SrsError::InvalidConfigIndex},
        BandwidthLookupTestCase{"C_SRS=9_B_SRS=3", 9, 3, 4, 2, false, SrsError::InvalidConfigIndex},

        // Large m_SRS values
        BandwidthLookupTestCase{
                "C_SRS=61_MaxMSrs", 61, 0, 272, 1, false, SrsError::InvalidConfigIndex},
        BandwidthLookupTestCase{
                "C_SRS=57_256PRBs", 57, 0, 256, 1, false, SrsError::InvalidConfigIndex},

        // Invalid indices
        BandwidthLookupTestCase{
                "InvalidConfigIndex_64", 64, 0, 0, 0, true, SrsError::InvalidConfigIndex},
        BandwidthLookupTestCase{
                "InvalidConfigIndex_255", 255, 0, 0, 0, true, SrsError::InvalidConfigIndex},
        BandwidthLookupTestCase{
                "InvalidBandwidthIndex_4", 0, 4, 0, 0, true, SrsError::InvalidBandwidthIndex},
        BandwidthLookupTestCase{
                "InvalidBandwidthIndex_255", 0, 255, 0, 0, true, SrsError::InvalidBandwidthIndex},
};

TEST(SrsBandwidthLookup, TableDriven) {
    for (const auto &tc : BANDWIDTH_LOOKUP_TEST_CASES) {
        SCOPED_TRACE(tc.description);

        const auto result = get_srs_bandwidth(tc.config_index, tc.bandwidth_index);

        if (tc.expect_error) {
            ASSERT_FALSE(result.has_value()) << "Expected error but got success";
            EXPECT_EQ(result.error(), tc.expected_error);
        } else {
            ASSERT_TRUE(result.has_value())
                    << "Expected success but got error: " << wise_enum::to_string(result.error());
            EXPECT_EQ(result->m_srs, tc.expected_m_srs);
            EXPECT_EQ(result->n_b, tc.expected_n_b);
        }
    }
}

// ============================================================================
// Allocation Calculation Tests
// ============================================================================

constexpr std::array ALLOCATION_TEST_CASES = {
        // b_hop >= B_SRS (no F_b). Accumulate m_SRS,b * n_b from n_shift.
        AllocationTestCase{
                "NoHopping_C0B0_Pos0_Shift0",
                {.frequency_shift = 0,
                 .config_index = 0,
                 .bandwidth_index = 0,
                 .frequency_position = 0,
                 .slot_offset = 0,
                 .frequency_hopping = 0},
                0,
                4,
                false,
                SrsError::InvalidConfigIndex},

        AllocationTestCase{
                "NoHopping_C9B0_Pos0_Shift0",
                {.frequency_shift = 0,
                 .config_index = 9,
                 .bandwidth_index = 0,
                 .frequency_position = 0,
                 .slot_offset = 0,
                 .frequency_hopping = 0},
                0,
                32,
                false,
                SrsError::InvalidConfigIndex},

        // N_b=1: n_RRC does not move start PRB; n_b = floor(4*n_RRC/m_SRS) mod 1 = 0
        AllocationTestCase{
                "NoHopping_C9B0_Pos1_Shift0",
                {.frequency_shift = 0,
                 .config_index = 9,
                 .bandwidth_index = 0,
                 .frequency_position = 1,
                 .slot_offset = 0,
                 .frequency_hopping = 0},
                0,
                32,
                false,
                SrsError::InvalidConfigIndex},

        AllocationTestCase{
                "NoHopping_C9B0_Pos0_Shift10",
                {.frequency_shift = 10,
                 .config_index = 9,
                 .bandwidth_index = 0,
                 .frequency_position = 0,
                 .slot_offset = 0,
                 .frequency_hopping = 0},
                10,
                32,
                false,
                SrsError::InvalidConfigIndex},

        // C_SRS=9 B_SRS=1 b_hop=0: F_b applies at b=1, N_b=2, m_SRS=16
        AllocationTestCase{
                "Hopping_C9B1_Pos0_Slot0",
                {.frequency_shift = 0,
                 .config_index = 9,
                 .bandwidth_index = 1,
                 .frequency_position = 0,
                 .slot_offset = 0,
                 .frequency_hopping = 0},
                0,
                16,
                false,
                SrsError::InvalidConfigIndex},

        AllocationTestCase{
                "Hopping_C9B1_Pos0_Slot1",
                {.frequency_shift = 0,
                 .config_index = 9,
                 .bandwidth_index = 1,
                 .frequency_position = 0,
                 .slot_offset = 1,
                 .frequency_hopping = 0},
                16,
                16,
                false,
                SrsError::InvalidConfigIndex},

        AllocationTestCase{
                "Hopping_C9B1_Pos0_Hop1",
                {.frequency_shift = 0,
                 .config_index = 9,
                 .bandwidth_index = 1,
                 .frequency_position = 0,
                 .slot_offset = 0,
                 .hop_index = 1,
                 .frequency_hopping = 0},
                16,
                16,
                false,
                SrsError::InvalidConfigIndex},

        AllocationTestCase{
                "Hopping_Nb1_NoEffect",
                {.frequency_shift = 0,
                 .config_index = 0,
                 .bandwidth_index = 0,
                 .frequency_position = 0,
                 .slot_offset = 5,
                 .frequency_hopping = 0},
                0,
                4,
                false,
                SrsError::InvalidConfigIndex},

        // nrSim 90060: C_SRS=3 B_SRS=2 n_RRC=20 n_shift=15 b_hop=0 Nrep=2
        // even hop0 n_SRS=0 -> 15; even hop1 n_SRS=1 -> 23
        // odd  hop0 n_SRS=2 -> 19; odd  hop1 n_SRS=3 -> 27
        AllocationTestCase{
                "NrSim90060_EvenHop0",
                {.frequency_shift = 15,
                 .config_index = 3,
                 .bandwidth_index = 2,
                 .frequency_position = 20,
                 .slot_offset = 0,
                 .hop_index = 0,
                 .frequency_hopping = 0},
                15,
                4,
                false,
                SrsError::InvalidConfigIndex},

        AllocationTestCase{
                "NrSim90060_EvenHop1",
                {.frequency_shift = 15,
                 .config_index = 3,
                 .bandwidth_index = 2,
                 .frequency_position = 20,
                 .slot_offset = 0,
                 .hop_index = 1,
                 .frequency_hopping = 0},
                23,
                4,
                false,
                SrsError::InvalidConfigIndex},

        AllocationTestCase{
                "NrSim90060_OddHop0",
                {.frequency_shift = 15,
                 .config_index = 3,
                 .bandwidth_index = 2,
                 .frequency_position = 20,
                 .slot_offset = 2,
                 .hop_index = 0,
                 .frequency_hopping = 0},
                19,
                4,
                false,
                SrsError::InvalidConfigIndex},

        AllocationTestCase{
                "NrSim90060_OddHop1",
                {.frequency_shift = 15,
                 .config_index = 3,
                 .bandwidth_index = 2,
                 .frequency_position = 20,
                 .slot_offset = 2,
                 .hop_index = 1,
                 .frequency_hopping = 0},
                27,
                4,
                false,
                SrsError::InvalidConfigIndex},

        AllocationTestCase{
                "InvalidConfigIndex",
                {.frequency_shift = 0,
                 .config_index = 64,
                 .bandwidth_index = 0,
                 .frequency_position = 0,
                 .slot_offset = 0,
                 .frequency_hopping = 0},
                0,
                0,
                true,
                SrsError::InvalidConfigIndex},

        AllocationTestCase{
                "InvalidBandwidthIndex",
                {.frequency_shift = 0,
                 .config_index = 0,
                 .bandwidth_index = 4,
                 .frequency_position = 0,
                 .slot_offset = 0,
                 .frequency_hopping = 0},
                0,
                0,
                true,
                SrsError::InvalidBandwidthIndex},
};

TEST(SrsAllocation, TableDriven) {
    for (const auto &tc : ALLOCATION_TEST_CASES) {
        SCOPED_TRACE(tc.description);

        const auto result = calculate_srs_allocation(tc.params);

        if (tc.expect_error) {
            ASSERT_FALSE(result.has_value()) << "Expected error but got success";
            EXPECT_EQ(result.error(), tc.expected_error);
        } else {
            ASSERT_TRUE(result.has_value())
                    << "Expected success but got error: " << wise_enum::to_string(result.error());
            EXPECT_EQ(result->rb_start, tc.expected_rb_start);
            EXPECT_EQ(result->rb_size, tc.expected_rb_size);
        }
    }
}

TEST(SrsUtils, NumSymbolsFromIndex) {
    struct Case final {
        std::uint8_t index{};
        std::uint8_t expected{};
    };
    static constexpr std::array CASES = {
            Case{0, 1},
            Case{1, 2},
            Case{2, 4},
            Case{3, 8},
            Case{4, 0},
            Case{255, 0},
    };
    for (const auto &[index, expected] : CASES) {
        SCOPED_TRACE(fmt::format("index={}", index));
        EXPECT_EQ(aerial::oran::srs_num_symbols_from_index(index), expected);
    }
}

TEST(SrsUtils, RepFactorFromIndex) {
    struct Case final {
        std::uint8_t index{};
        std::uint8_t expected{};
    };
    static constexpr std::array CASES = {
            Case{0, 1},
            Case{1, 2},
            Case{2, 4},
            Case{3, 1},
            Case{4, 0},
            Case{255, 0},
    };
    for (const auto &[index, expected] : CASES) {
        SCOPED_TRACE(fmt::format("index={}", index));
        EXPECT_EQ(aerial::oran::srs_rep_factor_from_index(index), expected);
    }
}

TEST(SrsUtils, WiseEnumReflection) {
    // Verify wise_enum works for SrsError
    EXPECT_EQ(wise_enum::to_string(SrsError::InvalidConfigIndex), "InvalidConfigIndex");
    EXPECT_EQ(wise_enum::to_string(SrsError::InvalidBandwidthIndex), "InvalidBandwidthIndex");

    // Verify enum size
    EXPECT_EQ(wise_enum::size<SrsError>, 2U);
}

// ============================================================================
// Slot Offset Calculation Tests
// ============================================================================

struct SlotOffsetTestCase final {
    std::string_view description;
    SrsSlotOffsetParams params;
    std::uint32_t expected_offset{};
};

// Test cases based on calc_start_prb() implementation:
// - Aperiodic (resource_type=0): n_SRS = hopIdx (0 for first hop)
// - Periodic/semi-persistent: n_SRS = (slot_idx / t_srs) * n_hops_in_slot + hopIdx
//   where slot_idx = absolute_slot - t_offset, n_hops_in_slot = num_symbols / num_repetitions
constexpr std::array SLOT_OFFSET_TEST_CASES = {
        // b_hop = 0 still computes n_SRS (used for b > b_hop in allocation)
        // slot_idx = 100 - 0 = 100, n_hops = 4/1 = 4, n_SRS = (100/10) * 4 = 40
        SlotOffsetTestCase{
                "Periodic_BHop0_ComputesNSRS",
                {.absolute_slot = 100,
                 .t_offset = 0,
                 .t_srs = 10,
                 .num_symbols_idx = 2,     // 4 symbols
                 .num_repetitions_idx = 0, // rep=1
                 .resource_type = 2,       // periodic
                 .frequency_hopping = 0},
                40},

        // Aperiodic SRS - always returns 0
        SlotOffsetTestCase{
                "Aperiodic_Returns0",
                {.absolute_slot = 100,
                 .t_offset = 0,
                 .t_srs = 10,
                 .num_symbols_idx = 2,
                 .num_repetitions_idx = 0,
                 .resource_type = 0, // aperiodic
                 .frequency_hopping = 1},
                0},

        // Periodic SRS - basic case
        // slot_idx = 100 - 0 = 100, n_hops = 4/1 = 4, n_SRS = (100/10) * 4 = 40
        SlotOffsetTestCase{
                "Periodic_Basic",
                {.absolute_slot = 100,
                 .t_offset = 0,
                 .t_srs = 10,
                 .num_symbols_idx = 2,     // 4 symbols
                 .num_repetitions_idx = 0, // rep=1
                 .resource_type = 2,
                 .frequency_hopping = 1},
                40},

        // Periodic with t_offset
        // slot_idx = 100 - 20 = 80, n_hops = 4/1 = 4, n_SRS = (80/10) * 4 = 32
        SlotOffsetTestCase{
                "Periodic_WithTOffset",
                {.absolute_slot = 100,
                 .t_offset = 20,
                 .t_srs = 10,
                 .num_symbols_idx = 2,
                 .num_repetitions_idx = 0,
                 .resource_type = 2,
                 .frequency_hopping = 1},
                32},

        // Semi-persistent (resource_type=1)
        // slot_idx = 50 - 10 = 40, n_hops = 2/1 = 2, n_SRS = (40/5) * 2 = 16
        SlotOffsetTestCase{
                "SemiPersistent_Basic",
                {.absolute_slot = 50,
                 .t_offset = 10,
                 .t_srs = 5,
                 .num_symbols_idx = 1,     // 2 symbols
                 .num_repetitions_idx = 0, // rep=1
                 .resource_type = 1,
                 .frequency_hopping = 2},
                16},

        // Different num_repetitions (reduces n_hops_in_slot)
        // slot_idx = 100 - 0 = 100, n_hops = 4/2 = 2, n_SRS = (100/10) * 2 = 20
        SlotOffsetTestCase{
                "Periodic_WithRepetition2",
                {.absolute_slot = 100,
                 .t_offset = 0,
                 .t_srs = 10,
                 .num_symbols_idx = 2,     // 4 symbols
                 .num_repetitions_idx = 1, // rep=2
                 .resource_type = 2,
                 .frequency_hopping = 1},
                20},

        // 8 symbols, rep=4: n_hops = 8/4 = 2
        // slot_idx = 200 - 0 = 200, n_SRS = (200/20) * 2 = 20
        SlotOffsetTestCase{
                "Periodic_8Symbols_Rep4",
                {.absolute_slot = 200,
                 .t_offset = 0,
                 .t_srs = 20,
                 .num_symbols_idx = 3,     // 8 symbols
                 .num_repetitions_idx = 2, // rep=4
                 .resource_type = 2,
                 .frequency_hopping = 3},
                20},

        // Edge case: t_srs = 0 (guard against division by zero)
        SlotOffsetTestCase{
                "ZeroTSrs_Returns0",
                {.absolute_slot = 100,
                 .t_offset = 0,
                 .t_srs = 0,
                 .num_symbols_idx = 2,
                 .num_repetitions_idx = 0,
                 .resource_type = 2,
                 .frequency_hopping = 1},
                0},

        // Edge case: first slot in period
        // slot_idx = 0 - 0 = 0, n_hops = 4/1 = 4, n_SRS = (0/10) * 4 = 0
        SlotOffsetTestCase{
                "FirstSlotInPeriod",
                {.absolute_slot = 0,
                 .t_offset = 0,
                 .t_srs = 10,
                 .num_symbols_idx = 2,
                 .num_repetitions_idx = 0,
                 .resource_type = 2,
                 .frequency_hopping = 1},
                0},

        // Realistic scenario: mu=1 (20 slots/frame), frame 5, slot 10
        // absolute_slot = 5*20 + 10 = 110
        // slot_idx = 110 - 5 = 105, n_hops = 1/1 = 1, n_SRS = (105/10) * 1 = 10
        SlotOffsetTestCase{
                "RealisticMu1_Frame5Slot10",
                {.absolute_slot = 110, // sfn=5, slot=10, mu=1 (20 slots/frame)
                 .t_offset = 5,
                 .t_srs = 10,
                 .num_symbols_idx = 0,     // 1 symbol
                 .num_repetitions_idx = 0, // rep=1
                 .resource_type = 2,
                 .frequency_hopping = 1},
                10},

        // Edge case: absolute_slot < t_offset (underflow guard)
        SlotOffsetTestCase{
                "AbsoluteSlotLessThanTOffset_Returns0",
                {.absolute_slot = 5,
                 .t_offset = 10,
                 .t_srs = 10,
                 .num_symbols_idx = 1,     // 2 symbols
                 .num_repetitions_idx = 0, // rep=1
                 .resource_type = 2,
                 .frequency_hopping = 1},
                0},
};

TEST(SrsSlotOffset, TableDriven) {
    for (const auto &tc : SLOT_OFFSET_TEST_CASES) {
        SCOPED_TRACE(tc.description);

        const auto result = calculate_srs_slot_offset(tc.params);
        EXPECT_EQ(result, tc.expected_offset);
    }
}

// NOLINTEND(cppcoreguidelines-avoid-magic-numbers,readability-magic-numbers)

} // namespace

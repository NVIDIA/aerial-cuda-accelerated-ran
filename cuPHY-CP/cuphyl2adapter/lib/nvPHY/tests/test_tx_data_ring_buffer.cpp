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

/**
 * @file test_tx_data_ring_buffer.cpp
 * @brief Unit tests for TxDataRingBuffer (Phase 1 Option A) and its Phase 2
 *        extensions: arm(), is_valid(), gpu_ptrs(), msg_bufs().
 *
 * Zero dependencies on PHY_module, PHYDriverProxy, CUDA, or cuPHY. All tests
 * exercise the ring buffer class directly through its public interface.
 *
 * Covers:
 *   Group Stage       — stage() increments cell_count, stores pointers at correct index
 *   Group Arm_Mismatch — arm() returns false on count mismatch or zero expected
 *   Group Arm_Match    — arm() returns true when staged == expected > 0
 *   Group IsValid      — is_valid() tracks arm/reset lifecycle
 *   Group Accessors    — gpu_ptrs()/msg_bufs() return empty span when slot not armed
 *   Group Reset        — reset() zeroes all fields including pointer arrays
 *   Group RingIsolation — staging into slot 0 does not affect slot 1
 */

#include <gtest/gtest.h>

#include <array>
#include <cstdint>

// MAX_CELLS_PER_SLOT is defined via cmake
// target_compile_definitions (mirrors the production build). The test uses
// the same value so TxDataSlotState has the same layout.
#include "nv_tx_data_ring_buffer.hpp"

namespace
{

// Distinct dummy pointers used to verify store / retrieve round-trips.
alignas(8) std::uint8_t g_gpu_buf_0[4]{};
alignas(8) std::uint8_t g_gpu_buf_1[4]{};
alignas(8) std::uint8_t g_host_buf_0[4]{};
alignas(8) std::uint8_t g_host_buf_1[4]{};

alignas(8) std::uint8_t g_fapi_buf_0[4]{};
alignas(8) std::uint8_t g_fapi_buf_1[4]{};

} // namespace

// ===========================================================================
// Group Stage
// ===========================================================================

TEST(TxDataRingBuffer_Stage, HappyPath_CellCountIncrements)
{
    nv::TxDataRingBuffer ring{};
    EXPECT_EQ(ring.staged_count(0U), 0U);

    ring.stage(0U, 0U, g_gpu_buf_0, g_host_buf_0, 1U, g_fapi_buf_0);
    EXPECT_EQ(ring.staged_count(0U), 1U);

    ring.stage(0U, 1U, g_gpu_buf_1, g_host_buf_1, 1U, g_fapi_buf_1);
    EXPECT_EQ(ring.staged_count(0U), 2U);
}

TEST(TxDataRingBuffer_Stage, GpuPtrStoredAtCellIndex)
{
    nv::TxDataRingBuffer ring{};
    ring.stage(0U, 3U, g_gpu_buf_0, g_host_buf_0, 1U, g_fapi_buf_0);
    ring.stage(0U, 7U, g_gpu_buf_1, g_host_buf_1, 1U, g_fapi_buf_1);

    // Arm so accessors return the cell-indexed view instead of empty.
    const bool ok = ring.arm(0U, /*expected_pdsch=*/2U);
    ASSERT_TRUE(ok);

    // Verify the stored pointers are accessible at the right cell indices.
    const auto gpu = ring.gpu_ptrs(0U);
    ASSERT_FALSE(gpu.empty());
    EXPECT_EQ(gpu[3], g_gpu_buf_0);
    EXPECT_EQ(gpu[7], g_gpu_buf_1);
    EXPECT_EQ(gpu[0], nullptr);

    const auto host = ring.host_srcs(0U);
    ASSERT_FALSE(host.empty());
    EXPECT_EQ(host[3], g_host_buf_0);
    EXPECT_EQ(host[7], g_host_buf_1);
    EXPECT_EQ(host[0], nullptr);
}

TEST(TxDataRingBuffer_Stage, HostSrcAndNbytesStoredAtCellIndex)
{
    nv::TxDataRingBuffer ring{};
    ring.stage(0U, 3U, g_gpu_buf_0, g_host_buf_0, 16U, g_fapi_buf_0);
    ring.stage(0U, 7U, g_gpu_buf_1, g_host_buf_1, 32U, g_fapi_buf_1);

    const bool ok = ring.arm(0U, /*expected_pdsch=*/2U);
    ASSERT_TRUE(ok);

    const auto host = ring.host_srcs(0U);
    const auto len  = ring.nbytes(0U);
    ASSERT_FALSE(host.empty());
    ASSERT_FALSE(len.empty());
    EXPECT_EQ(host[3], g_host_buf_0);
    EXPECT_EQ(len[3], 16U);
    EXPECT_EQ(host[7], g_host_buf_1);
    EXPECT_EQ(len[7], 32U);
    EXPECT_EQ(host[0], nullptr);
    EXPECT_EQ(len[0], 0U);

    const auto gpu = ring.gpu_ptrs(0U);
    ASSERT_FALSE(gpu.empty());
    EXPECT_EQ(gpu[3], g_gpu_buf_0);
    EXPECT_EQ(gpu[7], g_gpu_buf_1);
}

TEST(TxDataRingBuffer_Stage, MsgBufStoredAtCellIndex)
{
    nv::TxDataRingBuffer ring{};
    ring.stage(0U, 5U, g_gpu_buf_0, g_host_buf_0, 1U, g_fapi_buf_0);
    ring.stage(0U, 9U, g_gpu_buf_1, g_host_buf_1, 1U, g_fapi_buf_1);

    const bool ok = ring.arm(0U, 2U);
    ASSERT_TRUE(ok);

    const auto msg = ring.msg_bufs(0U);
    ASSERT_FALSE(msg.empty());
    EXPECT_EQ(msg[5], static_cast<const void*>(g_fapi_buf_0));
    EXPECT_EQ(msg[9], static_cast<const void*>(g_fapi_buf_1));
    EXPECT_EQ(msg[0], nullptr);
}

// ===========================================================================
// Group Arm_Mismatch — parameterized (3 of 4 cases)
// ===========================================================================

struct ArmMismatchParam
{
    uint8_t staged;
    uint8_t expected_count;
};

class TxDataRingBuffer_Arm_Mismatch_P
    : public testing::TestWithParam<ArmMismatchParam> {};

TEST_P(TxDataRingBuffer_Arm_Mismatch_P, ReturnsFalse)
{
    nv::TxDataRingBuffer ring{};
    for(uint8_t i = 0; i < GetParam().staged; ++i)
    {
        ring.stage(0U, static_cast<uint32_t>(i), g_gpu_buf_0, g_gpu_buf_0, 1U, g_fapi_buf_0);
    }
    EXPECT_FALSE(ring.arm(0U, GetParam().expected_count));
}

INSTANTIATE_TEST_SUITE_P(ArmMismatch, TxDataRingBuffer_Arm_Mismatch_P, testing::Values(ArmMismatchParam{1, 0}, // zero expected — always false
                                                                                       ArmMismatchParam{1, 3}, // staged < expected
                                                                                       ArmMismatchParam{3, 1}  // staged > expected
                                                                                       ));

// 4th case: side-effects after failed arm() must also be verified.
TEST(TxDataRingBuffer_Arm_Mismatch, MismatchClearsSlot)
{
    nv::TxDataRingBuffer ring{};
    ring.stage(0U, 0U, g_gpu_buf_0, g_gpu_buf_0, 1U, g_fapi_buf_0);
    EXPECT_FALSE(ring.arm(0U, 2U)); // mismatch — arm() calls slot.reset() internally
    EXPECT_EQ(ring.staged_count(0U), 0U);
    EXPECT_FALSE(ring.is_valid(0U));
}

TEST(TxDataRingBuffer_Arm_Mismatch, FailedArmZerosHostLenAndGpu)
{
    nv::TxDataRingBuffer ring{};
    ring.stage(0U, 0U, g_gpu_buf_0, g_gpu_buf_0, 8U, g_fapi_buf_0);
    EXPECT_FALSE(ring.arm(0U, 2U));
    EXPECT_EQ(ring.staged_count(0U), 0U);
    EXPECT_TRUE(ring.gpu_ptrs(0U).empty());
    EXPECT_TRUE(ring.host_srcs(0U).empty());
    EXPECT_TRUE(ring.nbytes(0U).empty());
}

// ===========================================================================
// Group Arm_Match
// ===========================================================================

TEST(TxDataRingBuffer_Arm_Match, ExactCount_ReturnsTrue)
{
    nv::TxDataRingBuffer ring{};
    ring.stage(0U, 0U, g_gpu_buf_0, g_gpu_buf_0, 1U, g_fapi_buf_0);
    ring.stage(0U, 1U, g_gpu_buf_1, g_gpu_buf_1, 1U, g_fapi_buf_1);
    EXPECT_TRUE(ring.arm(0U, 2U));
}

TEST(TxDataRingBuffer_Arm_Match, SetsExpectedCells)
{
    nv::TxDataRingBuffer ring{};
    ring.stage(0U, 0U, g_gpu_buf_0, g_gpu_buf_0, 1U, g_fapi_buf_0);
    ASSERT_TRUE(ring.arm(0U, 1U));
    EXPECT_TRUE(ring.is_valid(0U));
}

TEST(TxDataRingBuffer_Arm_Match, SingleCell)
{
    nv::TxDataRingBuffer ring{};
    ring.stage(0U, 4U, g_gpu_buf_0, g_gpu_buf_0, 1U, g_fapi_buf_0);
    EXPECT_TRUE(ring.arm(0U, 1U));
    EXPECT_FALSE(ring.gpu_ptrs(0U).empty());
    EXPECT_FALSE(ring.msg_bufs(0U).empty());
}

// ===========================================================================
// Group IsValid
// ===========================================================================

TEST(TxDataRingBuffer_IsValid, FalseAfterConstruction)
{
    nv::TxDataRingBuffer ring{};
    EXPECT_FALSE(ring.is_valid(0U));
    EXPECT_FALSE(ring.is_valid(1U));
}

TEST(TxDataRingBuffer_IsValid, TrueAfterSuccessfulArm)
{
    nv::TxDataRingBuffer ring{};
    ring.stage(0U, 0U, g_gpu_buf_0, g_gpu_buf_0, 1U, g_fapi_buf_0);
    ASSERT_TRUE(ring.arm(0U, 1U));
    EXPECT_TRUE(ring.is_valid(0U));
}

TEST(TxDataRingBuffer_IsValid, FalseAfterReset)
{
    nv::TxDataRingBuffer ring{};
    ring.stage(0U, 0U, g_gpu_buf_0, g_gpu_buf_0, 1U, g_fapi_buf_0);
    ASSERT_TRUE(ring.arm(0U, 1U));
    ring.reset(0U);
    EXPECT_FALSE(ring.is_valid(0U));
}

TEST(TxDataRingBuffer_IsValid, FalseAfterFailedArm)
{
    nv::TxDataRingBuffer ring{};
    ring.stage(0U, 0U, g_gpu_buf_0, g_gpu_buf_0, 1U, g_fapi_buf_0);
    EXPECT_FALSE(ring.arm(0U, 0U)); // expected=0 → always false
    EXPECT_FALSE(ring.is_valid(0U));
}

// ===========================================================================
// Group Accessors
// ===========================================================================

TEST(TxDataRingBuffer_Accessors, GpuPtrs_EmptyWhenNotArmed)
{
    nv::TxDataRingBuffer ring{};
    ring.stage(0U, 0U, g_gpu_buf_0, g_gpu_buf_0, 1U, g_fapi_buf_0);
    // Not armed yet — accessors must return an empty span.
    EXPECT_TRUE(ring.gpu_ptrs(0U).empty());
}

TEST(TxDataRingBuffer_Accessors, MsgBufs_EmptyWhenNotArmed)
{
    nv::TxDataRingBuffer ring{};
    ring.stage(0U, 0U, g_gpu_buf_0, g_gpu_buf_0, 1U, g_fapi_buf_0);
    EXPECT_TRUE(ring.msg_bufs(0U).empty());
}

TEST(TxDataRingBuffer_Accessors, GpuPtrs_EmptyAfterReset)
{
    nv::TxDataRingBuffer ring{};
    ring.stage(0U, 0U, g_gpu_buf_0, g_gpu_buf_0, 1U, g_fapi_buf_0);
    ASSERT_TRUE(ring.arm(0U, 1U));
    ring.reset(0U);
    EXPECT_TRUE(ring.gpu_ptrs(0U).empty());
}

TEST(TxDataRingBuffer_Accessors, GpuPtrs_NonEmptyAfterArm)
{
    nv::TxDataRingBuffer ring{};
    ring.stage(0U, 0U, g_gpu_buf_0, g_gpu_buf_0, 1U, g_fapi_buf_0);
    ASSERT_TRUE(ring.arm(0U, 1U));
    EXPECT_FALSE(ring.gpu_ptrs(0U).empty());
    EXPECT_FALSE(ring.msg_bufs(0U).empty());
}

TEST(TxDataRingBuffer_Accessors, PackH2dCopies_DenseFromSparseCells)
{
    nv::TxDataRingBuffer ring{};
    ring.stage(0U, 3U, g_gpu_buf_0, g_gpu_buf_0, 16U, g_fapi_buf_0);
    ring.stage(0U, 7U, g_gpu_buf_1, g_gpu_buf_1, 32U, g_fapi_buf_1);
    ASSERT_TRUE(ring.arm(0U, 2U));

    std::array<nv::TxDataRingBuffer::PackedH2dCopy, MAX_CELLS_PER_SLOT> out{};
    const std::size_t n = ring.pack_h2d_copies(0U, out);
    ASSERT_EQ(n, 2U);
    EXPECT_EQ(out[0].dst, g_gpu_buf_0);
    EXPECT_EQ(out[0].src, static_cast<const uint8_t*>(g_gpu_buf_0));
    EXPECT_EQ(out[0].len, 16U);
    EXPECT_EQ(out[1].dst, g_gpu_buf_1);
    EXPECT_EQ(out[1].src, static_cast<const uint8_t*>(g_gpu_buf_1));
    EXPECT_EQ(out[1].len, 32U);
}

TEST(TxDataRingBuffer_Accessors, PackH2dCopies_SkipsZeroLenAndUnarmed)
{
    nv::TxDataRingBuffer ring{};
    std::array<nv::TxDataRingBuffer::PackedH2dCopy, MAX_CELLS_PER_SLOT> out{};
    EXPECT_EQ(ring.pack_h2d_copies(0U, out), 0U);

    ring.stage(0U, 0U, g_gpu_buf_0, g_gpu_buf_0, 0U, g_fapi_buf_0);
    ring.stage(0U, 1U, g_gpu_buf_1, g_gpu_buf_1, 8U, g_fapi_buf_1);
    ASSERT_TRUE(ring.arm(0U, 2U));

    const std::size_t n = ring.pack_h2d_copies(0U, out);
    ASSERT_EQ(n, 1U);
    EXPECT_EQ(out[0].dst, g_gpu_buf_1);
    EXPECT_EQ(out[0].len, 8U);
}

// ===========================================================================
// Group Reset
// ===========================================================================

TEST(TxDataRingBuffer_Reset, ClearsStaging)
{
    nv::TxDataRingBuffer ring{};
    ring.stage(0U, 0U, g_gpu_buf_0, g_gpu_buf_0, 1U, g_fapi_buf_0);
    ring.stage(0U, 1U, g_gpu_buf_1, g_gpu_buf_1, 1U, g_fapi_buf_1);
    ASSERT_TRUE(ring.arm(0U, 2U));

    ring.reset(0U);

    EXPECT_EQ(ring.staged_count(0U), 0U);
    EXPECT_FALSE(ring.is_valid(0U));
    EXPECT_TRUE(ring.gpu_ptrs(0U).empty());
    EXPECT_TRUE(ring.msg_bufs(0U).empty());
}

TEST(TxDataRingBuffer_Reset, ClearsHostSrcAndNbytes)
{
    nv::TxDataRingBuffer ring{};
    ring.stage(0U, 0U, g_gpu_buf_0, g_gpu_buf_0, 24U, g_fapi_buf_0);
    ASSERT_TRUE(ring.arm(0U, 1U));
    const auto host = ring.host_srcs(0U);
    const auto len  = ring.nbytes(0U);
    ASSERT_FALSE(host.empty());
    ASSERT_FALSE(len.empty());
    EXPECT_EQ(host[0], static_cast<const uint8_t*>(g_gpu_buf_0));
    EXPECT_EQ(len[0], 24U);

    ring.reset(0U);

    EXPECT_TRUE(ring.host_srcs(0U).empty());
    EXPECT_TRUE(ring.nbytes(0U).empty());
    EXPECT_TRUE(ring.gpu_ptrs(0U).empty());
    EXPECT_TRUE(ring.msg_bufs(0U).empty());
}

TEST(TxDataRingBuffer_Reset, StageAfterResetWorks)
{
    nv::TxDataRingBuffer ring{};
    ring.stage(0U, 0U, g_gpu_buf_0, g_gpu_buf_0, 1U, g_fapi_buf_0);
    ASSERT_TRUE(ring.arm(0U, 1U));
    ring.reset(0U);

    // Re-stage and re-arm for the same slot (next slot reuse).
    ring.stage(0U, 2U, g_gpu_buf_1, g_gpu_buf_1, 1U, g_fapi_buf_1);
    EXPECT_TRUE(ring.arm(0U, 1U));
    EXPECT_TRUE(ring.is_valid(0U));
}

// ===========================================================================
// Group RingIsolation
// ===========================================================================

TEST(TxDataRingBuffer_RingIsolation, StagingSlot0DoesNotAffectSlot1)
{
    nv::TxDataRingBuffer ring{};
    ring.stage(0U, 0U, g_gpu_buf_0, g_gpu_buf_0, 1U, g_fapi_buf_0);
    ring.stage(0U, 1U, g_gpu_buf_1, g_gpu_buf_1, 1U, g_fapi_buf_1);

    // Slot 1 must be completely untouched.
    EXPECT_EQ(ring.staged_count(1U), 0U);
    EXPECT_FALSE(ring.is_valid(1U));
    EXPECT_TRUE(ring.gpu_ptrs(1U).empty());
    EXPECT_TRUE(ring.msg_bufs(1U).empty());
}

TEST(TxDataRingBuffer_RingIsolation, ResetSlot0DoesNotAffectSlot1)
{
    nv::TxDataRingBuffer ring{};
    ring.stage(0U, 0U, g_gpu_buf_0, g_gpu_buf_0, 1U, g_fapi_buf_0);
    ring.stage(1U, 0U, g_gpu_buf_1, g_gpu_buf_1, 1U, g_fapi_buf_1);

    ASSERT_TRUE(ring.arm(1U, 1U));
    ring.reset(0U); // reset slot 0

    // Slot 1 must still be armed and valid.
    EXPECT_TRUE(ring.is_valid(1U));
    EXPECT_FALSE(ring.gpu_ptrs(1U).empty());
    EXPECT_FALSE(ring.msg_bufs(1U).empty());
}

TEST(TxDataRingBuffer_RingIsolation, ArmSlot1DoesNotArmSlot0)
{
    nv::TxDataRingBuffer ring{};
    ring.stage(0U, 0U, g_gpu_buf_0, g_gpu_buf_0, 1U, g_fapi_buf_0);
    ring.stage(1U, 0U, g_gpu_buf_1, g_gpu_buf_1, 1U, g_fapi_buf_1);

    ASSERT_TRUE(ring.arm(1U, 1U));

    // Slot 0 was staged but not armed — must remain invalid.
    EXPECT_FALSE(ring.is_valid(0U));
    EXPECT_TRUE(ring.gpu_ptrs(0U).empty());
}

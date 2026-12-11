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

// TX_DATA ownership: a slot's TX_DATA is returned to nvIPC exactly once, when the
// next slot that maps to the same ring entry arrives (FapiSlotMessageStorage::
// retire_tx_data), and only once the owner slot's L2A parser tasks have drained.

#include <gtest/gtest.h>

#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <tuple>

#include "nv_fapi_message_storage.hpp"
#include "nv_phy_mac_transport.hpp"
#include "nv_tx_data_retire.hpp"
#include "release_counting_transports.hpp"
#include "scf_5g_fapi.h"

namespace
{

using nv::TxDataRetireAction;
using nv::test::CountingReleaseTransport;
using nv::test::DeletingReleaseTransport;

/// Ring entries are reused every SLOT_STORAGE_DEPTH slots.
constexpr uint32_t kDepth = static_cast<uint32_t>(nv::SLOT_STORAGE_DEPTH);

/// Packed SFN/slot (upper 16 bits SFN, lower 16 bits slot), as sfn_slot_t lays it out.
[[nodiscard]] constexpr uint32_t packed_slot(uint16_t sfn, uint16_t slot) noexcept
{
    return (static_cast<uint32_t>(sfn) << 16U) | slot;
}

constexpr uint32_t kSlotN  = packed_slot(100, 4);
constexpr uint32_t kSlotN4 = packed_slot(100, static_cast<uint16_t>(4 + kDepth));

/**
 * @brief Build a minimal TX_DATA FAPI message descriptor for storage tests.
 * @param[in] cell_id  Cell id stamped on the descriptor.
 * @return Descriptor with msg_id = SCF_FAPI_TX_DATA_REQUEST.
 */
[[nodiscard]] nv::phy_mac_msg_desc make_tx_data_msg(uint16_t cell_id)
{
    nv::phy_mac_msg_desc msg{};
    msg.msg_id  = SCF_FAPI_TX_DATA_REQUEST;
    msg.cell_id = cell_id;
    return msg;
}

// ---------------------------------------------------------------------------
// Pure decision: tx_data_retire_action
// ---------------------------------------------------------------------------

struct RetireCase final
{
    const char*             name;
    std::optional<uint32_t> owner;
    uint32_t                incoming;
    nv::OwnerTasksDrained   drained;
    TxDataRetireAction      expected;
};

class TxDataRetireActionTest : public ::testing::TestWithParam<RetireCase>
{
};

TEST_P(TxDataRetireActionTest, MatchesTable)
{
    const RetireCase& c = GetParam();
    EXPECT_EQ(nv::tx_data_retire_action(c.owner, c.incoming, c.drained), c.expected) << c.name;
}

INSTANTIATE_TEST_SUITE_P(
    TxDataOwnership,
    TxDataRetireActionTest,
    ::testing::Values(
        // Lane already released (or never bound): nothing to do, drained or not.
        RetireCase{"NoOwnerDrained", std::nullopt, kSlotN4, nv::OwnerTasksDrained{true}, TxDataRetireAction::None},
        RetireCase{"NoOwnerBusy", std::nullopt, kSlotN4, nv::OwnerTasksDrained{false}, TxDataRetireAction::None},
        // Early bind already retired the old owner and claimed the lane: the tick must not touch it.
        RetireCase{"IncomingOwnsLane", kSlotN4, kSlotN4, nv::OwnerTasksDrained{true}, TxDataRetireAction::None},
        RetireCase{"IncomingOwnsLaneBusy", kSlotN4, kSlotN4, nv::OwnerTasksDrained{false}, TxDataRetireAction::None},
        // Older owner, parser done: release.
        RetireCase{"OldOwnerDrained", kSlotN, kSlotN4, nv::OwnerTasksDrained{true}, TxDataRetireAction::Release},
        // Older owner still being parsed: keep.
        RetireCase{"OldOwnerBusy", kSlotN, kSlotN4, nv::OwnerTasksDrained{false}, TxDataRetireAction::Hold}),
    [](const ::testing::TestParamInfo<RetireCase>& param_info) { return std::string{param_info.param.name}; });

// SLOT.indication(S) leads S's air time by slot_advance slots, and the entry is reused
// SLOT_STORAGE_DEPTH (4) slots later: the release follows air time only for an advance of 0..3.
TEST(TxDataOwnership, RetireFollowsAirTimeOnlyForAdvanceBelowRingDepth)
{
    EXPECT_TRUE(nv::tx_data_retire_after_air_time(0));
    EXPECT_TRUE(nv::tx_data_retire_after_air_time(3));
    EXPECT_FALSE(nv::tx_data_retire_after_air_time(4));
    EXPECT_FALSE(nv::tx_data_retire_after_air_time(5));
}

// ---------------------------------------------------------------------------
// FapiSlotMessageStorage TX_DATA lane ownership
// ---------------------------------------------------------------------------

class TxDataLaneTest : public ::testing::Test
{
protected:
    static constexpr uint16_t kCells = 3;

    void SetUp() override
    {
        store_.reset_for_slot(kSlotN);
        for(uint16_t cell = 0; cell < kCells; ++cell)
        {
            ASSERT_EQ(store_.store_message(make_tx_data_msg(cell)), nv::StoreResult::Stored);
        }
    }

    nv::FapiSlotMessageStorage store_{8};
    CountingReleaseTransport   transport_{};
};

TEST_F(TxDataLaneTest, BindMakesTheSlotTheOwner)
{
    EXPECT_EQ(store_.tx_data_owner(), std::optional<uint32_t>{kSlotN});
    EXPECT_TRUE(store_.accepts_tx_data_for(kSlotN));
    EXPECT_FALSE(store_.accepts_tx_data_for(kSlotN4));
}

// Finalize releases the other lanes and unbinds; TX_DATA must survive until the entry is reused.
TEST_F(TxDataLaneTest, UnbindKeepsTxDataAndOwner)
{
    store_.unbind();
    EXPECT_FALSE(store_.has_slot());
    EXPECT_EQ(store_.tx_data_count(), kCells);
    EXPECT_EQ(store_.tx_data_owner(), std::optional<uint32_t>{kSlotN});
}

TEST_F(TxDataLaneTest, RetireReleasesEveryBufferExactlyOnce)
{
    store_.unbind();
    EXPECT_EQ(store_.retire_tx_data(kSlotN4, nv::OwnerTasksDrained{true}, transport_),
              TxDataRetireAction::Release);
    EXPECT_EQ(transport_.release_count.load(), kCells);
    EXPECT_EQ(store_.tx_data_count(), 0U);
    EXPECT_FALSE(store_.tx_data_owner().has_value());

    // A second trigger for the same reuse (tick after an early bind, or vice versa) frees nothing.
    EXPECT_EQ(store_.retire_tx_data(kSlotN4, nv::OwnerTasksDrained{true}, transport_), TxDataRetireAction::None);
    EXPECT_EQ(transport_.release_count.load(), kCells);
}

// Parser of slot N still running at N+4's tick: keep the buffers, release once it drains.
TEST_F(TxDataLaneTest, HoldKeepsBuffersUntilTheOwnerDrains)
{
    EXPECT_EQ(store_.retire_tx_data(kSlotN4, nv::OwnerTasksDrained{false}, transport_),
              TxDataRetireAction::Hold);
    EXPECT_EQ(transport_.release_count.load(), 0);
    EXPECT_EQ(store_.tx_data_count(), kCells);
    EXPECT_EQ(store_.tx_data_owner(), std::optional<uint32_t>{kSlotN});

    const uint32_t next_reuse = packed_slot(100, static_cast<uint16_t>(4 + 2 * kDepth));
    EXPECT_EQ(store_.retire_tx_data(next_reuse, nv::OwnerTasksDrained{true}, transport_), TxDataRetireAction::Release);
    EXPECT_EQ(transport_.release_count.load(), kCells);
}

// L2 one slot ahead: N+4 binds (after retiring N) before N+4's tick, whose retire must leave
// N+4's freshly stored TX_DATA alone.
TEST_F(TxDataLaneTest, EarlyBindThenTickLeavesTheNewOwnerAlone)
{
    store_.unbind();
    ASSERT_EQ(store_.retire_tx_data(kSlotN4, nv::OwnerTasksDrained{true}, transport_), TxDataRetireAction::Release);
    store_.reset_for_slot(kSlotN4);
    ASSERT_EQ(store_.store_message(make_tx_data_msg(0)), nv::StoreResult::Stored);

    EXPECT_EQ(store_.retire_tx_data(kSlotN4, nv::OwnerTasksDrained{true}, transport_), TxDataRetireAction::None);
    EXPECT_EQ(store_.tx_data_count(), 1U);
    EXPECT_EQ(transport_.release_count.load(), kCells);
}

// A TX_DATA.request for slot N that shows up after N's lane was retired must not be stored:
// nothing would ever release it.
TEST_F(TxDataLaneTest, RetiredOwnerNoLongerAcceptsTxData)
{
    ASSERT_EQ(store_.retire_tx_data(kSlotN4, nv::OwnerTasksDrained{true}, transport_), TxDataRetireAction::Release);
    EXPECT_TRUE(store_.has_slot());
    EXPECT_FALSE(store_.accepts_tx_data_for(kSlotN));
}

// Finalize unbinds slot N but keeps its TX_DATA. A late message for N is recognized (the
// store path drops it instead of rebinding, which would clear() the lane unreleased), and
// the next reuse of the entry still releases every buffer.
TEST_F(TxDataLaneTest, FinalizedOwnerIsRecognizedAndStillRetiresOnReuse)
{
    EXPECT_FALSE(store_.is_released_owner(kSlotN)) << "still bound: not finalized yet";

    store_.unbind();
    EXPECT_TRUE(store_.is_released_owner(kSlotN));
    EXPECT_FALSE(store_.is_released_owner(kSlotN4));
    EXPECT_EQ(store_.tx_data_count(), kCells) << "a dropped straggler leaves the lane intact";

    EXPECT_EQ(store_.retire_tx_data(kSlotN4, nv::OwnerTasksDrained{true}, transport_),
              TxDataRetireAction::Release);
    EXPECT_EQ(transport_.release_count.load(), kCells);
    EXPECT_FALSE(store_.is_released_owner(kSlotN));
}

TEST_F(TxDataLaneTest, ReleaseAllAtTeardownReleasesAndClearsOwner)
{
    store_.release_all(transport_);
    EXPECT_EQ(transport_.release_count.load(), kCells);
    EXPECT_FALSE(store_.tx_data_owner().has_value());
}

// ASan: a retired descriptor is never released a second time.
TEST(TxDataOwnership, RetiredDescriptorsAreNotReleasedTwice)
{
    nv::FapiSlotMessageStorage store(8);
    store.reset_for_slot(kSlotN);
    ASSERT_EQ(store.store_message(make_tx_data_msg(0)), nv::StoreResult::Stored);

    DeletingReleaseTransport transport{};
    EXPECT_EQ(store.retire_tx_data(kSlotN4, nv::OwnerTasksDrained{true}, transport), TxDataRetireAction::Release);
    EXPECT_EQ(store.retire_tx_data(kSlotN4, nv::OwnerTasksDrained{true}, transport), TxDataRetireAction::None);
    store.release_all(transport);
    EXPECT_EQ(transport.delete_count.load(), 1);
}

// ---------------------------------------------------------------------------
// Concurrency: the timer thread's tick retire races the msg thread's early bind
// of slot N+4 (retire, rebind, store). Both run under the ring-entry mutex, as in
// PHY_module. Every interleaving must release slot N's buffers exactly once and
// leave N+4's TX_DATA stored and owned.
// ---------------------------------------------------------------------------

TEST(TxDataOwnership, TickRetireVsEarlyBindReleasesOldOwnerExactlyOnce)
{
    constexpr int      kIterations = 500;
    constexpr uint16_t kCells      = 4;

    for(int iter = 0; iter < kIterations; ++iter)
    {
        nv::FapiSlotMessageStorage store(8);
        store.reset_for_slot(kSlotN);
        for(uint16_t cell = 0; cell < kCells; ++cell)
        {
            ASSERT_EQ(store.store_message(make_tx_data_msg(cell)), nv::StoreResult::Stored);
        }
        store.unbind();

        std::mutex               entry_mutex;
        CountingReleaseTransport transport{};

        std::jthread tick_thread([&] {
            const std::lock_guard lock{entry_mutex};
            std::ignore = store.retire_tx_data(kSlotN4, nv::OwnerTasksDrained{true}, transport);
        });
        std::jthread bind_thread([&] {
            const std::lock_guard lock{entry_mutex};
            if(store.retire_tx_data(kSlotN4, nv::OwnerTasksDrained{true}, transport) == TxDataRetireAction::Hold)
            {
                return;
            }
            store.reset_for_slot(kSlotN4);
            std::ignore = store.store_message(make_tx_data_msg(0));
        });
        tick_thread.join();
        bind_thread.join();

        EXPECT_EQ(transport.release_count.load(), kCells) << "iteration " << iter;
        EXPECT_EQ(store.tx_data_count(), 1U) << "iteration " << iter;
        EXPECT_EQ(store.tx_data_owner(), std::optional<uint32_t>{kSlotN4}) << "iteration " << iter;
    }
}

} // namespace

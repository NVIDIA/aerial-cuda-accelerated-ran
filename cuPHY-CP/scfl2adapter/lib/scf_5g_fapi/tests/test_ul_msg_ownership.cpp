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

// Ownership of the PUSCH nvIPC messages (scf_5g_fapi_ul_msg_ownership.hpp): every message is
// sent, released or dropped exactly once, a release goes to the transport the message came from,
// and handles taken before an nvIPC reset are never released or sent.

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <deque>
#include <map>
#include <set>
#include <tuple>

#include "scf_5g_fapi_ul_msg_ownership.hpp"

namespace
{
using slot_command_api::ul_output_msg_buffer;
namespace ul_msg = scf_5g_fapi::ul_msg;

// Pool of one transport. It fails a test on a release of a handle it does not own.
class FakeTransport final
{
public:
    int tx_alloc(nv::phy_mac_msg_desc& desc)
    {
        if((fail_at_ >= 0) && (allocs_ == fail_at_))
        {
            return -1;
        }
        if(allocs_ == reset_at_)
        {
            reset();
        }
        allocs_++;
        if(reset_on_alloc_)
        {
            reset();
        }
        storage_.emplace_back(0);
        desc.msg_buf  = &storage_.back();
        desc.data_buf = &storage_.back();
        live_.insert(desc.msg_buf);
        return 0;
    }
    void tx_release(nv::phy_mac_msg_desc& desc)
    {
        EXPECT_EQ(live_.erase(desc.msg_buf), 1U) << "release of a handle this transport does not own";
        releases_++;
    }
    [[nodiscard]] uint32_t get_reset_generation() const { return generation_; }

    // nvIPC reset: every buffer goes back to the free list.
    void reset()
    {
        generation_++;
        live_.clear();
    }
    void fail_at(const int alloc_index) { fail_at_ = alloc_index; }
    void reset_on_alloc() { reset_on_alloc_ = true; }
    void reset_on_alloc_at(const int alloc_index) { reset_at_ = alloc_index; }
    [[nodiscard]] std::size_t live() const { return live_.size(); }
    [[nodiscard]] int releases() const { return releases_; }

private:
    std::deque<int>  storage_;
    std::set<void*>  live_;
    uint32_t         generation_{};
    int              allocs_{};
    int              releases_{};
    int              fail_at_{-1};
    int              reset_at_{-1};
    bool             reset_on_alloc_{};
};

// Two cells on two transports: cell index 3 on transport A, cell index 7 on transport B.
class UlMsgOwnership : public ::testing::Test
{
protected:
    [[nodiscard]] auto transport_for()
    {
        return [this](const int32_t cell_index) -> FakeTransport& { return cell_index == 3 ? a_ : b_; };
    }
    [[nodiscard]] bool alloc_all(const bool withUci, const bool withPn)
    {
        return ul_msg::alloc_rx_data_msgs(buffer_, 2, cells_, transport_for()) &&
               ul_msg::prealloc_ind_msgs(buffer_, withUci, withPn, transport_for());
    }

    FakeTransport            a_;
    FakeTransport            b_;
    std::array<int32_t, 2>   cells_{3, 7};
    ul_output_msg_buffer     buffer_{};
};

TEST_F(UlMsgOwnership, ReleaseReturnsEveryMessageOnce)
{
    ASSERT_TRUE(alloc_all(true, true));
    EXPECT_EQ(a_.live(), 4U); // RX_DATA, CRC, UCI, noise variance
    EXPECT_EQ(b_.live(), 4U);
    EXPECT_EQ(buffer_.num_ind_cells, 2U);

    EXPECT_EQ(ul_msg::release_ind_msgs(buffer_, transport_for()), 0U);
    EXPECT_EQ(ul_msg::release_rx_data_msgs(buffer_, transport_for()), 0U);
    EXPECT_EQ(a_.live(), 0U);
    EXPECT_EQ(b_.live(), 0U);
    EXPECT_EQ(buffer_.num_ind_cells, 0U);

    // A second release finds nothing to return.
    EXPECT_EQ(ul_msg::release_rx_data_msgs(buffer_, transport_for()), 0U);
    EXPECT_EQ(a_.releases() + b_.releases(), 8);
}

TEST_F(UlMsgOwnership, WithoutUciOrPnOnlyCrcIsPreAllocated)
{
    ASSERT_TRUE(alloc_all(false, false));
    EXPECT_EQ(a_.live(), 2U); // RX_DATA, CRC
    EXPECT_EQ(buffer_.uci_ipc_msgs[0].msg_buf, nullptr);
    EXPECT_EQ(buffer_.pn_ipc_msgs[0].msg_buf, nullptr);
    std::ignore = ul_msg::release_ind_msgs(buffer_, transport_for());
    std::ignore = ul_msg::release_rx_data_msgs(buffer_, transport_for());
    EXPECT_EQ(a_.live() + b_.live(), 0U);
}

TEST_F(UlMsgOwnership, TakenMessageIsNotReleased)
{
    ASSERT_TRUE(alloc_all(true, false));
    nv::phy_mac_msg_desc desc;
    void* const          crc0 = buffer_.crc_ipc_msgs[0].msg_buf;
    ASSERT_TRUE(ul_msg::take_prealloc_ind_msg(&buffer_, &ul_output_msg_buffer::crc_ipc_msgs, 0, a_, desc));
    EXPECT_EQ(desc.msg_buf, crc0);
    // Taken once only.
    nv::phy_mac_msg_desc again;
    EXPECT_FALSE(ul_msg::take_prealloc_ind_msg(&buffer_, &ul_output_msg_buffer::crc_ipc_msgs, 0, a_, again));

    std::ignore = ul_msg::release_ind_msgs(buffer_, transport_for());
    std::ignore = ul_msg::release_rx_data_msgs(buffer_, transport_for());
    EXPECT_EQ(a_.live(), 1U); // the taken CRC, now owned by the sender
    a_.tx_release(desc);      // the sender sends it
    EXPECT_EQ(a_.live() + b_.live(), 0U);
}

TEST_F(UlMsgOwnership, NoPreAllocationMeansCallerAllocates)
{
    nv::phy_mac_msg_desc desc;
    EXPECT_FALSE(ul_msg::take_prealloc_ind_msg(nullptr, &ul_output_msg_buffer::crc_ipc_msgs, 0, a_, desc));
    EXPECT_FALSE(ul_msg::take_prealloc_ind_msg(&buffer_, &ul_output_msg_buffer::crc_ipc_msgs, 0, a_, desc));
}

TEST_F(UlMsgOwnership, ReleaseUsesTheRecordedTransport)
{
    ASSERT_TRUE(alloc_all(true, true));
    // The next slot has other cells. A left-over buffer still goes back to where it came from.
    cells_ = {7, 7};
    std::ignore = ul_msg::release_ind_msgs(buffer_, transport_for());
    std::ignore = ul_msg::release_rx_data_msgs(buffer_, transport_for());
    EXPECT_EQ(a_.live(), 0U);
    EXPECT_EQ(b_.live(), 0U);
}

TEST_F(UlMsgOwnership, RxDataAllocFailureKeepsTheCellsBefore)
{
    b_.fail_at(0);
    EXPECT_FALSE(ul_msg::alloc_rx_data_msgs(buffer_, 2, cells_, transport_for()));
    EXPECT_EQ(buffer_.num_cells, 1U);
    EXPECT_EQ(ul_msg::release_rx_data_msgs(buffer_, transport_for()), 0U);
    EXPECT_EQ(a_.live() + b_.live(), 0U);
}

// An aborted slot keeps its messages; an L2 reconnect resets the pools before the next release.
TEST_F(UlMsgOwnership, ReleaseAfterResetDropsStaleHandles)
{
    ASSERT_TRUE(alloc_all(true, true));
    a_.reset();
    EXPECT_EQ(ul_msg::release_ind_msgs(buffer_, transport_for()), 3U);
    EXPECT_EQ(ul_msg::release_rx_data_msgs(buffer_, transport_for()), 1U);
    EXPECT_EQ(a_.releases(), 0); // nothing returned to the new pool generation
    EXPECT_EQ(b_.live(), 0U);    // the other transport is not affected
}

TEST_F(UlMsgOwnership, TakeAfterResetDropsTheHandle)
{
    ASSERT_TRUE(alloc_all(true, true));
    a_.reset();
    nv::phy_mac_msg_desc desc;
    EXPECT_FALSE(ul_msg::take_prealloc_ind_msg(&buffer_, &ul_output_msg_buffer::uci_ipc_msgs, 0, a_, desc));
    EXPECT_EQ(buffer_.uci_ipc_msgs[0].msg_buf, nullptr);
    EXPECT_TRUE(ul_msg::take_prealloc_ind_msg(&buffer_, &ul_output_msg_buffer::uci_ipc_msgs, 1, b_, desc));
    b_.tx_release(desc);
}

TEST_F(UlMsgOwnership, PreAllocationAfterResetKeepsNone)
{
    cells_ = {7, 3}; // B first, so B has messages when A is found stale
    ASSERT_TRUE(ul_msg::alloc_rx_data_msgs(buffer_, 2, cells_, transport_for()));
    a_.reset();
    EXPECT_FALSE(ul_msg::prealloc_ind_msgs(buffer_, true, true, transport_for()));
    EXPECT_EQ(buffer_.num_ind_cells, 0U);
    EXPECT_EQ(b_.live(), 1U); // only RX_DATA
}

// A reset between reading the generation and the allocation must make the handle stale.
TEST_F(UlMsgOwnership, ResetDuringAllocMakesTheHandleStale)
{
    a_.reset_on_alloc();
    ASSERT_TRUE(ul_msg::alloc_rx_data_msgs(buffer_, 2, cells_, transport_for()));
    EXPECT_EQ(ul_msg::release_rx_data_msgs(buffer_, transport_for()), 1U); // cell A dropped
    EXPECT_EQ(a_.releases(), 0);
    EXPECT_EQ(b_.live(), 0U);
}

// Indication pre-allocation fails at each allocation of cell B; everything taken goes back.
class UlMsgOwnershipPreallocFailure : public UlMsgOwnership, public ::testing::WithParamInterface<int>
{
};

TEST_P(UlMsgOwnershipPreallocFailure, RollsBackEveryIndicationMessage)
{
    ASSERT_TRUE(ul_msg::alloc_rx_data_msgs(buffer_, 2, cells_, transport_for()));
    b_.fail_at(1 + GetParam()); // allocation 0 of B is its RX_DATA
    EXPECT_FALSE(ul_msg::prealloc_ind_msgs(buffer_, true, true, transport_for()));
    EXPECT_EQ(buffer_.num_ind_cells, 0U);
    EXPECT_EQ(a_.live(), 1U); // only RX_DATA
    EXPECT_EQ(b_.live(), 1U);
    std::ignore = ul_msg::release_rx_data_msgs(buffer_, transport_for());
    EXPECT_EQ(a_.live() + b_.live(), 0U);
}

INSTANTIATE_TEST_SUITE_P(CrcUciPn, UlMsgOwnershipPreallocFailure, ::testing::Values(0, 1, 2));

// A reset after the CRC and UCI allocations of cell B, then a failed noise-variance allocation:
// the rollback must not release the CRC and UCI handles that the reset already freed.
TEST_F(UlMsgOwnership, PreallocFailureAfterResetDropsLocalHandles)
{
    ASSERT_TRUE(ul_msg::alloc_rx_data_msgs(buffer_, 2, cells_, transport_for()));
    b_.fail_at(3);           // allocation 0 of B is its RX_DATA, 1 CRC, 2 UCI, 3 noise variance
    b_.reset_on_alloc_at(2); // the reset happens during the UCI allocation
    EXPECT_FALSE(ul_msg::prealloc_ind_msgs(buffer_, true, true, transport_for()));
    EXPECT_EQ(buffer_.num_ind_cells, 0U);
    EXPECT_EQ(b_.releases(), 0); // nothing returned to the new pool generation
    EXPECT_EQ(a_.live(), 1U);    // cell A: only RX_DATA, its indication messages went back
}

} // namespace

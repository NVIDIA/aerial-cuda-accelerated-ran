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

#include <vector>

#include <gtest/gtest.h>

#include "airanRing.h"

namespace cumac_ml::airan {
namespace {

class AiranRing : public ::testing::Test {
protected:
    void SetUp() override
    {
        IoPlanRequest r;
        r.rowCapacity = 16;
        r.ringDepth   = 2;
        r.inputs      = {TensorSpec{"x", ScalarType::F16, 8}};
        r.outputs     = {TensorSpec{"y", ScalarType::F32, 4}};
        ASSERT_EQ(computeIoPlan(r, &plan_), Status::OK);
        ASSERT_EQ(ring_.initialize(plan_, r.inputs, /*createEvents=*/false), Status::OK);
    }

    IoPlan   plan_;
    SlotRing ring_;
};

TEST_F(AiranRing, LegalTransitions)
{
    EXPECT_TRUE(isLegalTransition(SlotState::FREE, SlotState::WRITING));
    EXPECT_FALSE(isLegalTransition(SlotState::FREE, SlotState::READY));
    EXPECT_FALSE(isLegalTransition(SlotState::FREE, SlotState::QUARANTINED));
    EXPECT_TRUE(isLegalTransition(SlotState::IN_FLIGHT, SlotState::RETIRING));
    EXPECT_TRUE(isLegalTransition(SlotState::COMPLETE, SlotState::QUARANTINED));
    EXPECT_FALSE(isLegalTransition(SlotState::RETIRING, SlotState::COMPLETE));
    EXPECT_TRUE(isLegalTransition(SlotState::QUARANTINED, SlotState::FREE));
}

TEST_F(AiranRing, AcquirePrefillsTheHostMetadata)
{
    Lease lease;
    ASSERT_EQ(ring_.acquire(42, 7, &lease), Status::OK);
    const HostSlotView v = ring_.hostView(lease);
    ASSERT_NE(v.header, nullptr);
    EXPECT_EQ(v.header->abiVersion, ABI_VERSION);
    EXPECT_EQ(v.header->slotId, 42U);
    EXPECT_EQ(v.header->generation, lease.generation);
    EXPECT_EQ(v.header->modelVersion, 7U);
    EXPECT_EQ(v.header->rowCapacity, 16U);
    EXPECT_EQ(v.header->numTensors, 1U);
    EXPECT_EQ(v.header->numRows, 0U);
    EXPECT_EQ(v.tensors[0].extent[1], 8U);
    EXPECT_EQ(v.tensors[0].strideBytes[0], 16U);
    EXPECT_EQ(v.tensors[0].payload.offsetBytes, plan_.entries[lease.ringIndex].inputTensors[0].offsetBytes);
    EXPECT_EQ(v.inputs[0].lengthBytes, 16U * 8U * 2U);
}

TEST_F(AiranRing, FullCycleAndBusy)
{
    Lease a;
    Lease b;
    Lease c;
    ASSERT_EQ(ring_.acquire(1, 1, &a), Status::OK);
    ASSERT_EQ(ring_.acquire(2, 1, &b), Status::OK);
    EXPECT_EQ(ring_.acquire(3, 1, &c), Status::BUSY);
    EXPECT_EQ(ring_.occupied(), 2U);
    EXPECT_EQ(ring_.cancel(b), Status::OK);

    ASSERT_EQ(ring_.markReady(a), Status::OK);
    ASSERT_EQ(ring_.beginEnqueue(a), Status::OK);
    Ticket ticket;
    EXPECT_EQ(ring_.makeTicket(a, &ticket), Status::INVALID_STATE);  // no event yet
    ASSERT_EQ(ring_.armEvent(a), Status::OK);
    ASSERT_EQ(ring_.makeTicket(a, &ticket), Status::OK);
    EXPECT_EQ(ticket.slotId, 1U);
    EXPECT_EQ(ring_.release(ticket), Status::BUSY);  // still in flight
    ASSERT_EQ(ring_.markComplete(ticket), Status::OK);
    EXPECT_EQ(ring_.markResultAccepted(ticket), Status::INVALID_STATE);  // not read yet
    ASSERT_EQ(ring_.markResultCached(ticket), Status::OK);
    ASSERT_EQ(ring_.markResultAccepted(ticket), Status::OK);
    const HostResultView r = ring_.hostResultView(ticket);
    EXPECT_NE(r.header, nullptr);
    EXPECT_NE(r.outputs[0], nullptr);
    EXPECT_EQ(r.outputs[1], nullptr);
    ASSERT_EQ(ring_.release(ticket), Status::OK);
    EXPECT_EQ(ring_.release(ticket), Status::INVALID_TICKET);  // stale
    EXPECT_EQ(ring_.occupied(), 0U);
}

TEST_F(AiranRing, StaleLeasesAndRetiring)
{
    Lease stale;
    ASSERT_EQ(ring_.acquire(1, 1, &stale), Status::OK);
    ASSERT_EQ(ring_.cancel(stale), Status::OK);
    // Lease the same entry again; the others the ring hands out on the way go back.
    Lease              a;
    std::vector<Lease> others;
    for (std::size_t i = 0; i < plan_.entries.size(); ++i) {
        Lease next;
        ASSERT_EQ(ring_.acquire(2 + i, 1, &next), Status::OK);
        if (next.ringIndex == stale.ringIndex) {
            a = next;
            break;
        }
        others.push_back(next);
    }
    ASSERT_NE(a.generation, 0U) << "entry " << stale.ringIndex << " was not leased again";
    for (const Lease& other : others) {
        ASSERT_EQ(ring_.cancel(other), Status::OK);
    }
    EXPECT_NE(a.generation, stale.generation);
    EXPECT_EQ(ring_.markReady(stale), Status::INVALID_TICKET);
    EXPECT_EQ(ring_.beginEnqueue(a), Status::INVALID_STATE);  // still WRITING
    ASSERT_EQ(ring_.markReady(a), Status::OK);
    ASSERT_EQ(ring_.beginEnqueue(a), Status::OK);
    ASSERT_EQ(ring_.undoEnqueue(a), Status::OK);  // nothing was enqueued
    ASSERT_EQ(ring_.beginEnqueue(a), Status::OK);
    ASSERT_EQ(ring_.armEvent(a), Status::OK);
    EXPECT_EQ(ring_.undoEnqueue(a), Status::INVALID_STATE);
    Ticket t;
    ASSERT_EQ(ring_.makeTicket(a, &t), Status::OK);
    ASSERT_EQ(ring_.retire(t, true), Status::OK);
    EXPECT_EQ(ring_.entry(a.ringIndex)->state, SlotState::RETIRING);
    EXPECT_EQ(ring_.reap(a.ringIndex), Status::BUSY);
    ASSERT_EQ(ring_.markInferenceDone(a.ringIndex), Status::OK);
    ASSERT_EQ(ring_.reap(a.ringIndex), Status::OK);
    EXPECT_EQ(ring_.entry(a.ringIndex)->state, SlotState::FREE);
}

TEST_F(AiranRing, QuarantineAndRecovery)
{
    Lease a;
    ASSERT_EQ(ring_.acquire(1, 1, &a), Status::OK);
    ASSERT_EQ(ring_.markReady(a), Status::OK);
    ASSERT_EQ(ring_.beginEnqueue(a), Status::OK);
    ASSERT_EQ(ring_.quarantine(a.ringIndex, a.generation), Status::OK);
    EXPECT_EQ(ring_.quarantine(a.ringIndex, a.generation), Status::INVALID_STATE);
    EXPECT_EQ(ring_.shutdown(false), Status::RECOVERY_REQUIRED);
    EXPECT_EQ(ring_.recoverQuarantined(false), 0U);
    EXPECT_EQ(ring_.recoverQuarantined(true), 1U);
    Lease b;
    ASSERT_EQ(ring_.acquire(2, 1, &b), Status::OK);
    EXPECT_EQ(ring_.shutdown(false), Status::BUSY);
    EXPECT_EQ(ring_.cancelNeverEnqueued(), 1U);
    EXPECT_EQ(ring_.shutdown(false), Status::OK);
}

}  // namespace
}  // namespace cumac_ml::airan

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

#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <cstdint>

#include "bfw_completion_gate.hpp"

namespace {

constexpr int      SLOTS_PER_FRAME = 20; // mu=1, matching the driver's event array
constexpr int64_t  SLOT_NS         = 500000;
constexpr int64_t  BACKOFF_NS      = 300000; // sendCPlane_dlbfw_backoff_th_ns in the mMIMO yamls
constexpr uint16_t SFN_NONE        = 0xFFFFU;

/// Stands in for the driver's per-slot completion events plus their SFN stamps.
///
/// The events are created once and never reset, so an entry left over from an
/// earlier frame still reports complete. That is reproduced here deliberately:
/// `completes_at_` is not cleared between frames.
class FakeBfwPipeline final
{
public:
    FakeBfwPipeline() { recorded_sfn_.fill(SFN_NONE); }

    /// Mirrors recordDlBFWCompletion: issue the recording, then publish the stamp.
    void record(uint16_t sfn, int slot, int64_t completes_at_ns)
    {
        completes_at_[static_cast<size_t>(slot)] = completes_at_ns;
        recorded_sfn_[static_cast<size_t>(slot)] = sfn;
    }

    [[nodiscard]] uint16_t recorded_sfn(int slot) const
    {
        if(slot < 0 || slot >= SLOTS_PER_FRAME)
        {
            return SFN_NONE;
        }
        return recorded_sfn_[static_cast<size_t>(slot)];
    }

    [[nodiscard]] bool complete(int slot, int64_t now_ns) const
    {
        return now_ns >= completes_at_[static_cast<size_t>(slot)];
    }

private:
    std::array<uint16_t, SLOTS_PER_FRAME> recorded_sfn_{};
    std::array<int64_t, SLOTS_PER_FRAME>  completes_at_{};
};

/// Advances one microsecond per reading so a spin terminates.
class FakeClock final
{
public:
    explicit FakeClock(int64_t start_ns) : now_(start_ns) {}

    std::chrono::nanoseconds operator()()
    {
        now_ += 1000;
        return std::chrono::nanoseconds{now_};
    }

    [[nodiscard]] int64_t peek() const { return now_; }

private:
    int64_t now_;
};

struct SlotPoint final
{
    uint16_t sfn{};
    int      slot{};
};

[[nodiscard]] SlotPoint previous_slot(uint16_t sfn, int slot)
{
    if(slot != 0)
    {
        return {.sfn = sfn, .slot = slot - 1};
    }
    return {.sfn = static_cast<uint16_t>((sfn + 1024 - 1) % 1024), .slot = SLOTS_PER_FRAME - 1};
}

/// One C-plane evaluation for slot (sfn,slot): ask the gate about slot N-1.
nv::BfwGateVerdict evaluate(const FakeBfwPipeline& pipe,
                            FakeClock&             clock,
                            uint16_t               sfn,
                            int                    slot,
                            int64_t                tx_win_start_ns)
{
    const auto prev = previous_slot(sfn, slot);
    // Event array is µ=1 / SLOTS_PER_FRAME (20). Other numerologies are not supported.
    return nv::bfwCompletionGate(
        pipe.recorded_sfn(prev.slot), prev.sfn, prev.slot, SLOTS_PER_FRAME,
        [&] {
            return pipe.complete(prev.slot, clock.peek()) ? nv::BfwPollResult::Complete
                                                          : nv::BfwPollResult::Pending;
        },
        [&] { return clock(); },
        std::chrono::nanoseconds{tx_win_start_ns - BACKOFF_NS});
}

/// Counts polls and advances a clock, so the "must not spin" guarantees can be
/// asserted directly rather than inferred from the verdict.
struct ProbeGate final
{
    int     incomplete_polls{0};    //!< Polls that report the GPU still running.
    int     fail_at_poll{0};        //!< Poll number that reports Failed; 0 = never.
    int     queries{0};             //!< Times the completion event was polled.
    int64_t now{0};
    int64_t step{1000};

    nv::BfwGateVerdict run(uint16_t recorded_sfn, uint16_t expected_sfn, int slot, int64_t deadline_ns)
    {
        return nv::bfwCompletionGate(
            recorded_sfn, expected_sfn, slot, SLOTS_PER_FRAME,
            [&] {
                ++queries;
                if(queries == fail_at_poll)
                {
                    return nv::BfwPollResult::Failed;
                }
                return queries > incomplete_polls ? nv::BfwPollResult::Complete
                                                  : nv::BfwPollResult::Pending;
            },
            [&] { return std::chrono::nanoseconds{now += step}; },
            std::chrono::nanoseconds{deadline_ns});
    }
};

constexpr int     NEVER_COMPLETES  = 1000000; //!< Poll count that never reports Complete.
constexpr int64_t FAR_DEADLINE_NS = 1000000; //!< Deadline far enough out to stay unreached.

TEST(BfwCompletionGate, ReadyWhenRecordedAndAlreadyComplete)
{
    ProbeGate probe;

    EXPECT_EQ(probe.run(7, 7, 3, 100000), nv::BfwGateVerdict::Ready);
    EXPECT_EQ(probe.queries, 1);
    EXPECT_EQ(probe.now, 0) << "polled once and returned, without consuming the budget";
}

// The defect the SFN stamp exists to close: the completion event is recycled per
// slot index and still reports complete from the previous frame.
TEST(BfwCompletionGate, StaleStampIsRefusedWithoutPolling)
{
    ProbeGate probe;

    EXPECT_EQ(probe.run(6, 7, 3, 100000), nv::BfwGateVerdict::NotRecorded);
    EXPECT_EQ(probe.queries, 0) << "queried a completion event left over from another frame";
    EXPECT_EQ(probe.now, 0) << "spun while the producer had not recorded";
}

// BFW absent for slot N-1 entirely.
TEST(BfwCompletionGate, NeverRecordedIsRefusedWithoutPolling)
{
    ProbeGate probe;

    EXPECT_EQ(probe.run(SFN_NONE, 7, 3, 100000), nv::BfwGateVerdict::NotRecorded);
    EXPECT_EQ(probe.queries, 0);
    EXPECT_EQ(probe.now, 0);
}

// Bounds check only: this path is µ=1, so a slot outside [0, SLOTS_PER_FRAME)
// is a caller error, not a second numerology.
TEST(BfwCompletionGate, SlotOutsideTheEventArrayIsRejected)
{
    ProbeGate high;
    EXPECT_EQ(high.run(7, 7, SLOTS_PER_FRAME, 100000), nv::BfwGateVerdict::SlotOutOfRange);
    EXPECT_EQ(high.queries, 0) << "indexed past the completion-event array";

    ProbeGate negative;
    EXPECT_EQ(negative.run(7, 7, -1, 100000), nv::BfwGateVerdict::SlotOutOfRange);
    EXPECT_EQ(negative.queries, 0);
}

TEST(BfwCompletionGate, SpinsUntilTheGpuFinishesWithinTheDeadline)
{
    ProbeGate probe;
    probe.incomplete_polls = 4;

    EXPECT_EQ(probe.run(7, 7, 3, 100000), nv::BfwGateVerdict::Ready);
    EXPECT_EQ(probe.queries, 5);
    EXPECT_EQ(probe.now, 4000) << "one clock reading per incomplete poll";
}

TEST(BfwCompletionGate, TimesOutWhenTheGpuNeverFinishes)
{
    ProbeGate probe;
    probe.incomplete_polls = NEVER_COMPLETES;

    EXPECT_EQ(probe.run(7, 7, 3, 5000), nv::BfwGateVerdict::TimedOut);
    EXPECT_EQ(probe.now, 5000) << "gave up exactly at the deadline";
    EXPECT_EQ(probe.queries, 5);
}

// A C-plane batch that already overran its window must not spin for the rest of
// the slot: later cells in the batch share the same absolute deadline.
TEST(BfwCompletionGate, TimesOutImmediatelyWhenTheDeadlineHasPassed)
{
    ProbeGate probe;
    probe.incomplete_polls = NEVER_COMPLETES;

    EXPECT_EQ(probe.run(7, 7, 3, -1), nv::BfwGateVerdict::TimedOut);
    EXPECT_EQ(probe.queries, 1);
}

// A CUDA fault must not be polled to the deadline and reported as an overrun: it
// cannot resolve by spinning, and the C-plane worker is shared with the BFW task.
TEST(BfwCompletionGate, PollFailureAbortsImmediately)
{
    ProbeGate probe;
    probe.incomplete_polls = NEVER_COMPLETES;
    probe.fail_at_poll = 3;

    EXPECT_EQ(probe.run(7, 7, 3, FAR_DEADLINE_NS), nv::BfwGateVerdict::QueryFailed);
    EXPECT_EQ(probe.queries, 3) << "kept polling after a failure";
    EXPECT_LT(probe.now, FAR_DEADLINE_NS) << "burned the deadline on an unresolvable poll";
}

// Drives three full frames of the real producer/consumer timeline and asserts the
// gate verdict every slot. The sequence embeds each behaviour the fix has to get
// right, in the order a live system would hit them:
//
//   frames 0-1  steady state - BFW for N-1 lands well before the C-plane of N
//   frame 2     slot  4      - producer never records; the recycled event from
//                              frame 1 still reports complete (the stale-event
//                              case) so the gate must refuse without spinning
//               slot  9      - recorded, GPU finishes just inside the deadline
//               slot 13      - recorded, GPU finishes after the deadline
//               slot  0      - wraps to (sfn-1, 19), must still resolve
//
// A naive implementation that queries the event by slot index alone reports Ready
// at slot 4 and puts the previous frame's weights on the wire.
TEST(BfwCompletionGate, ThreeFrameSlotSequence)
{
    FakeBfwPipeline pipe;

    int ready = 0;
    int not_recorded = 0;
    int timed_out = 0;

    for(uint16_t sfn = 0; sfn < 3; ++sfn)
    {
        for(int slot = 0; slot < SLOTS_PER_FRAME; ++slot)
        {
            const int64_t slot_start = (static_cast<int64_t>(sfn) * SLOTS_PER_FRAME + slot) * SLOT_NS;
            const int64_t tx_win_start = slot_start + SLOT_NS;

            // Producer for the previous slot, running one slot behind the C-plane.
            const auto prev = previous_slot(sfn, slot);
            const bool skip_record = (sfn == 2) && (prev.slot == 4);
            if(!skip_record)
            {
                int64_t completes_at = slot_start - SLOT_NS / 2; // steady state: long done
                if((sfn == 2) && (prev.slot == 9))
                {
                    completes_at = tx_win_start - BACKOFF_NS - 2000; // just inside
                }
                else if((sfn == 2) && (prev.slot == 13))
                {
                    completes_at = tx_win_start + SLOT_NS; // hopelessly late
                }
                pipe.record(prev.sfn, prev.slot, completes_at);
            }

            FakeClock  clock{slot_start};
            const auto verdict = evaluate(pipe, clock, sfn, slot, tx_win_start);

            if(skip_record)
            {
                // The event for slot 4 is still complete from frame 1, and the record
                // for (sfn=2, slot=4) was never published.
                EXPECT_TRUE(pipe.complete(prev.slot, clock.peek()))
                    << "precondition: recycled event must look complete";
                EXPECT_EQ(verdict, nv::BfwGateVerdict::NotRecorded)
                    << "stale event accepted at sfn=" << sfn << " slot=" << slot;
                // Must not have spun: a mismatch means the producer task may be queued
                // behind this thread on the shared worker.
                EXPECT_EQ(clock.peek(), slot_start) << "spun on an unrecorded slot";
                ++not_recorded;
            }
            else if((sfn == 2) && (prev.slot == 13))
            {
                EXPECT_EQ(verdict, nv::BfwGateVerdict::TimedOut);
                EXPECT_GE(clock.peek(), tx_win_start - BACKOFF_NS) << "gave up before the deadline";
                ++timed_out;
            }
            else
            {
                EXPECT_EQ(verdict, nv::BfwGateVerdict::Ready)
                    << "sfn=" << sfn << " slot=" << slot;
                ++ready;
            }
        }
    }

    EXPECT_EQ(ready, 58);
    EXPECT_EQ(not_recorded, 1);
    EXPECT_EQ(timed_out, 1);

    // Frame 0 slot 0 asks about (sfn=1023, slot=19) and resolves rather than
    // indexing outside the µ=1 frame.
    FakeBfwPipeline fresh;
    FakeClock       wrap_clock{0};
    EXPECT_EQ(evaluate(fresh, wrap_clock, 0, 0, SLOT_NS), nv::BfwGateVerdict::NotRecorded);
}

} // namespace

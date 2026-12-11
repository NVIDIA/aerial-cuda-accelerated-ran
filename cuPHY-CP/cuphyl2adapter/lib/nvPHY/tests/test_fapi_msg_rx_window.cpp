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

#include <chrono>
#include <cstdint>
#include <optional>

#include <gtest/gtest.h>

#include "nv_fapi_msg_rx_window.hpp"

namespace {

using namespace std::chrono_literals;
using std::chrono::nanoseconds;
using Window = nv::FapiMsgRxWindow;

constexpr nanoseconds SLOT = 500us; // numerology 1
constexpr nanoseconds WAKE =
        SLOT * Window::WAKE_SLOT_NUMERATOR / Window::WAKE_SLOT_DENOMINATOR; // 400 us
constexpr nanoseconds IDLE = Window::IDLE_QUANTUM;
constexpr nanoseconds GRACE = Window::EOM_GRACE; // 100 us after the next tick
constexpr nanoseconds AFTER_SLOT_IND = 7us;      // when the drain after a SLOT.ind empties the ring
constexpr nanoseconds T0 = 1'000'000'000ns;      // scheduled tick of slot N
constexpr nanoseconds T1 = T0 + SLOT;            // tick of slot N+1
constexpr nanoseconds T2 = T0 + 2 * SLOT;        // tick of slot N+2
constexpr std::uint32_t SLOT_N = 0x00640003U;    // SFN 100, slot 3 (any distinct values work)
constexpr std::uint32_t SLOT_N1 = 0x00640004U;

constexpr std::optional<nanoseconds> sleep_until(const nanoseconds t) { return t; }
constexpr std::optional<nanoseconds> POLL = std::nullopt;

class FapiMsgRxWindowTest : public ::testing::Test {
protected:
    Window window_{SLOT};
};

TEST(FapiMsgRxWindowDefault, DisabledWindowAlwaysPolls) {
    Window window{};
    EXPECT_FALSE(window.enabled());
    EXPECT_EQ(window.on_ring_empty(T0, false), POLL);
    window.on_slot_indication(T0);
    EXPECT_EQ(window.on_ring_empty(T0 + AFTER_SLOT_IND, true), POLL);
}

// Wake offset is 4/5 of the slot for every numerology.
class FapiMsgRxWindowNumerology : public ::testing::TestWithParam<nanoseconds> {};

TEST_P(FapiMsgRxWindowNumerology, WakeAtFourFifthsOfSlot) {
    const nanoseconds slot = GetParam();
    Window window{slot};
    EXPECT_TRUE(window.enabled());
    EXPECT_EQ(window.rx_wake_offset(), slot * 4 / 5);
    window.on_slot_indication(T0);
    EXPECT_EQ(window.on_ring_empty(T0 + AFTER_SLOT_IND, true), sleep_until(T0 + slot * 4 / 5));
}

INSTANTIATE_TEST_SUITE_P(
        Mu0To3,
        FapiMsgRxWindowNumerology,
        ::testing::Values(
                nanoseconds{1000us}, nanoseconds{500us}, nanoseconds{250us}, nanoseconds{125us}));

TEST_F(FapiMsgRxWindowTest, NoActiveCellSleepsOneIdleQuantum) {
    EXPECT_EQ(window_.on_ring_empty(T0 + 10us, false), sleep_until(T0 + 10us + IDLE));
}

// No SLOT.ind yet, or a zero/negative tick: nothing to anchor on, so sleep in idle steps.
TEST_F(FapiMsgRxWindowTest, UnknownTickSleepsOneIdleQuantum) {
    EXPECT_EQ(window_.on_ring_empty(T0, true), sleep_until(T0 + IDLE));
    window_.on_slot_indication(0ns);
    EXPECT_EQ(window_.on_ring_empty(T0, true), sleep_until(T0 + IDLE));
    window_.on_slot_indication(-1ns);
    EXPECT_EQ(window_.on_ring_empty(T0, true), sleep_until(T0 + IDLE));
}

// SLOT.ind stopped arriving (timer stopped, tick mode without a scheduled time): stop polling.
TEST_F(FapiMsgRxWindowTest, StaleTickSleepsOneIdleQuantum) {
    window_.on_slot_indication(T0);
    const nanoseconds stale = T0 + Window::STALE_TICK_SLOTS * SLOT;
    EXPECT_EQ(window_.on_ring_empty(stale - 1ns, true), POLL);
    EXPECT_EQ(window_.on_ring_empty(stale, true), sleep_until(stale + IDLE));
}

// Steady state: wake at T+400, receive slot N, EOM N, SLOT.ind N+1, then sleep to T'+400.
TEST_F(FapiMsgRxWindowTest, SteadyStateOneBurstPerSlot) {
    window_.on_slot_indication(T0);
    EXPECT_EQ(window_.on_ring_empty(T0 + AFTER_SLOT_IND, true), sleep_until(T0 + WAKE));
    EXPECT_EQ(window_.on_ring_empty(T0 + WAKE - 1ns, true), sleep_until(T0 + WAKE));
    EXPECT_EQ(window_.on_ring_empty(T0 + WAKE, true), POLL); // exactly at the wake time
    window_.on_slot_message(SLOT_N);                         // FAPI from T+455
    window_.on_eom_complete(SLOT_N);
    EXPECT_EQ(window_.on_ring_empty(T1 - 1us, true), POLL); // still waits for SLOT.ind N+1

    window_.on_slot_indication(T1);
    EXPECT_EQ(window_.on_ring_empty(T1 + AFTER_SLOT_IND, true), sleep_until(T1 + WAKE));
}

// EOM N arrives after SLOT.ind N+1 but within the grace: the slot stays open until then.
TEST_F(FapiMsgRxWindowTest, LateEomWithinGraceIsWaitedFor) {
    window_.on_slot_indication(T0);
    window_.on_slot_message(SLOT_N);
    window_.on_slot_indication(T1);
    EXPECT_EQ(window_.on_ring_empty(T1 + AFTER_SLOT_IND, true), POLL);
    EXPECT_EQ(window_.on_ring_empty(T1 + GRACE - 1ns, true), POLL);

    window_.on_eom_complete(SLOT_N);
    EXPECT_EQ(window_.on_ring_empty(T1 + GRACE, true), sleep_until(T1 + WAKE));
    EXPECT_EQ(window_.take_given_up_slot(), std::nullopt);
}

// No EOM by the next tick + grace: the slot is given up once, reported once, and a later
// message for it (the late SLOT.response) does not reopen it.
TEST_F(FapiMsgRxWindowTest, MissingEomIsGivenUpAfterGrace) {
    window_.on_slot_indication(T0);
    window_.on_slot_message(SLOT_N);
    window_.on_slot_indication(T1);
    EXPECT_EQ(
            window_.on_ring_empty(T1 + GRACE, true),
            sleep_until(T1 + GRACE + IDLE)); // nap, not to the wake
    EXPECT_EQ(window_.take_given_up_slot(), std::optional{SLOT_N});
    EXPECT_EQ(window_.take_given_up_slot(), std::nullopt); // reported once
    EXPECT_TRUE(window_.is_given_up(SLOT_N));
    EXPECT_FALSE(window_.is_given_up(SLOT_N1));

    window_.on_slot_message(SLOT_N); // a late SLOT.response does not reopen the slot
    EXPECT_EQ(window_.on_ring_empty(T1 + GRACE + IDLE, true), sleep_until(T1 + GRACE + 2 * IDLE));
    EXPECT_EQ(
            window_.on_ring_empty(T1 + WAKE - IDLE + 1us, true),
            sleep_until(T1 + WAKE)); // naps end at the wake

    window_.on_slot_indication(T2);
    window_.on_slot_closed(SLOT_N); // force-close at SLOT.ind N+2 ends the naps
    EXPECT_EQ(window_.on_ring_empty(T2 + AFTER_SLOT_IND, true), sleep_until(T2 + WAKE));
}

// A slow but healthy EOM after the grace is picked up at the next nap, then the thread
// goes back to one sleep until the wake.
TEST_F(FapiMsgRxWindowTest, SlowEomAfterGraceIsPickedUpWithinOneNap) {
    window_.on_slot_indication(T0);
    window_.on_slot_message(SLOT_N);
    window_.on_slot_indication(T1);
    EXPECT_EQ(window_.on_ring_empty(T1 + GRACE, true), sleep_until(T1 + GRACE + IDLE));
    (void)window_.take_given_up_slot();

    window_.on_eom_complete(SLOT_N); // EOM drained at the nap wake-up
    EXPECT_EQ(window_.on_ring_empty(T1 + GRACE + IDLE + 5us, true), sleep_until(T1 + WAKE));
}

// A committed cell that never sends SLOT.response: every slot opens and never completes.
// The thread must still sleep from the next tick + grace to the next wake, every slot.
TEST_F(FapiMsgRxWindowTest, SilentCellStillSleepsEverySlot) {
    for (std::uint32_t n = 0; n < 4; ++n) {
        const nanoseconds tick = T0 + n * SLOT;
        window_.on_slot_indication(tick);
        if (n > 0) {
            EXPECT_EQ(
                    window_.on_ring_empty(tick + AFTER_SLOT_IND, true),
                    POLL); // previous slot still in grace
            EXPECT_EQ(window_.on_ring_empty(tick + GRACE, true), sleep_until(tick + GRACE + IDLE));
            EXPECT_EQ(window_.take_given_up_slot(), std::optional{SLOT_N + n - 1});
            EXPECT_EQ(
                    window_.on_ring_empty(tick + GRACE + IDLE, true),
                    sleep_until(tick + GRACE + 2 * IDLE));
            EXPECT_EQ(
                    window_.on_ring_empty(tick + GRACE + 2 * IDLE, true), sleep_until(tick + WAKE));
        }
        window_.on_slot_message(SLOT_N + n); // healthy cells' FAPI at T+455; no EOM
    }
}

// L2 sent nothing for slot N: no slot opens, so the thread sleeps right after SLOT.ind N+1.
TEST_F(FapiMsgRxWindowTest, SkippedSlotSleepsAtOnce) {
    window_.on_slot_indication(T0);
    window_.on_slot_indication(T1);
    EXPECT_EQ(window_.on_ring_empty(T1 + AFTER_SLOT_IND, true), sleep_until(T1 + WAKE));
}

// A partial slot whose EOM never comes is released by the deferred finalize at SLOT.ind N+2.
TEST_F(FapiMsgRxWindowTest, ForceCloseEndsTheWait) {
    window_.on_slot_indication(T0);
    window_.on_slot_message(SLOT_N);
    window_.on_slot_indication(T1);
    EXPECT_EQ(window_.on_ring_empty(T1 + AFTER_SLOT_IND, true), POLL);

    window_.on_slot_indication(T2);
    window_.on_slot_closed(SLOT_N);
    EXPECT_EQ(window_.on_ring_empty(T2 + AFTER_SLOT_IND, true), sleep_until(T2 + WAKE));
}

// A late message reopens slot N after its force-close and nothing closes it again (L2 then
// skips traffic). The open slot is given up at the next tick + grace like any other.
TEST_F(FapiMsgRxWindowTest, ReopenAfterForceCloseIsBounded) {
    window_.on_slot_indication(T2);
    window_.on_slot_message(SLOT_N); // stale straggler, no close will follow
    const nanoseconds next_tick = T2 + SLOT;

    window_.on_slot_indication(next_tick);
    EXPECT_EQ(window_.on_ring_empty(next_tick + AFTER_SLOT_IND, true), POLL);
    EXPECT_EQ(
            window_.on_ring_empty(next_tick + GRACE, true), sleep_until(next_tick + GRACE + IDLE));
}

// A stale message reopens a slot that was force-closed long ago; it is given up after the
// grace, and its naps stop at its own force-close boundary instead of repeating every slot.
TEST_F(FapiMsgRxWindowTest, NapsForGivenUpSlotEndAtItsBoundary) {
    window_.on_slot_indication(T2);
    window_.on_slot_message(SLOT_N); // stale: never completes, never closed again
    const nanoseconds next_tick = T2 + SLOT;
    window_.on_slot_indication(next_tick);
    EXPECT_EQ(
            window_.on_ring_empty(next_tick + GRACE, true), sleep_until(next_tick + GRACE + IDLE));
    EXPECT_EQ(window_.take_given_up_slot(), std::optional{SLOT_N});

    const nanoseconds boundary = T2 + Window::LATE_SLOT_SLOTS * SLOT;
    window_.on_slot_indication(boundary);
    EXPECT_EQ(
            window_.on_ring_empty(boundary + AFTER_SLOT_IND, true),
            sleep_until(boundary + WAKE)); // no naps
    window_.on_slot_indication(boundary + SLOT);
    EXPECT_EQ(
            window_.on_ring_empty(boundary + SLOT + AFTER_SLOT_IND, true),
            sleep_until(boundary + SLOT + WAKE));
}

// A straggler for the slot that just completed must not reopen it.
TEST_F(FapiMsgRxWindowTest, StragglerForCompletedSlotIsIgnored) {
    window_.on_slot_indication(T1);
    window_.on_slot_message(SLOT_N);
    window_.on_eom_complete(SLOT_N);
    window_.on_slot_message(SLOT_N); // late SLOT.resp from a just-joined cell
    EXPECT_EQ(window_.on_ring_empty(T1 + AFTER_SLOT_IND, true), sleep_until(T1 + WAKE));
}

// The same SFN/slot comes back after the SFN wrap (10.24 s). A slot remembered as completed
// or given up must not hide the new occurrence: it is tracked, and its EOM is not "late".
TEST_F(FapiMsgRxWindowTest, RememberedSlotsExpireBeforeSfnWrap) {
    constexpr nanoseconds SFN_WRAP = 10'240ms;
    window_.on_slot_indication(T0);
    window_.on_slot_message(SLOT_N);
    window_.on_slot_indication(T1);
    EXPECT_EQ(window_.on_ring_empty(T1 + GRACE, true), sleep_until(T1 + GRACE + IDLE));
    EXPECT_EQ(window_.take_given_up_slot(), std::optional{SLOT_N});
    window_.on_slot_message(SLOT_N1);
    window_.on_eom_complete(SLOT_N1);

    for (const std::uint32_t slot : {SLOT_N, SLOT_N1}) {
        const nanoseconds tick = T0 + SFN_WRAP + (slot == SLOT_N ? 0ns : SLOT);
        window_.on_slot_indication(tick);
        EXPECT_FALSE(window_.is_given_up(slot));
        window_.on_slot_message(slot); // new occurrence of the same SFN/slot
        EXPECT_EQ(window_.on_ring_empty(tick + WAKE - 1us, true), POLL)
                << "slot not tracked: " << slot;
        window_.on_eom_complete(slot);
    }
}

// L2 sends slot N+1's first message during slot N (before SLOT.ind N+1). The slot is
// re-anchored on its own SLOT.ind, so it is not given up at T(N+1) + grace.
TEST_F(FapiMsgRxWindowTest, EarlyMessageAnchorsOnItsOwnSlotIndication) {
    window_.on_slot_indication(T0, SLOT_N);
    window_.on_slot_message(SLOT_N1); // early: anchored on T0 for now
    window_.on_slot_indication(T1, SLOT_N1);
    EXPECT_EQ(window_.on_ring_empty(T1 + GRACE, true), POLL); // still waits for its EOM
    EXPECT_EQ(window_.take_given_up_slot(), std::nullopt);
    window_.on_slot_indication(T2);
    EXPECT_EQ(
            window_.on_ring_empty(T2 + GRACE, true),
            sleep_until(T2 + GRACE + IDLE)); // its own deadline
    EXPECT_EQ(window_.take_given_up_slot(), std::optional{SLOT_N1});
}

// The invalid slot id never opens a slot.
TEST_F(FapiMsgRxWindowTest, InvalidSlotIsIgnored) {
    window_.on_slot_indication(T1);
    window_.on_slot_message(Window::NO_SLOT);
    EXPECT_EQ(window_.on_ring_empty(T1 + AFTER_SLOT_IND, true), sleep_until(T1 + WAKE));
}

// Closing or completing a different slot leaves the open slot open.
TEST_F(FapiMsgRxWindowTest, OtherSlotEventsDoNotCloseOpenSlot) {
    window_.on_slot_indication(T1);
    window_.on_slot_message(SLOT_N1);
    window_.on_slot_closed(SLOT_N);
    window_.on_eom_complete(SLOT_N);
    EXPECT_EQ(window_.on_ring_empty(T1 + AFTER_SLOT_IND, true), POLL);
}

// A SLOT.ind handled after its own wake time never sleeps backwards.
TEST_F(FapiMsgRxWindowTest, PastWakeTimeKeepsPolling) {
    window_.on_slot_indication(T0);
    EXPECT_EQ(window_.on_ring_empty(T0 + WAKE + 20us, true), POLL);
}

// Cells going idle drops an open slot so it cannot hold the first active burst.
TEST_F(FapiMsgRxWindowTest, IdleClearsOpenSlot) {
    window_.on_slot_indication(T0);
    window_.on_slot_message(SLOT_N);
    EXPECT_EQ(
            window_.on_ring_empty(T0 + AFTER_SLOT_IND, false),
            sleep_until(T0 + AFTER_SLOT_IND + IDLE));
    EXPECT_EQ(window_.on_ring_empty(T0 + AFTER_SLOT_IND, true), sleep_until(T0 + WAKE));
}

} // namespace

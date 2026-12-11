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

// step_l1_recovery driven against the real exit_handler and counters that
// follow PhyDriverCtx.

#include <cstdint>

#include <gtest/gtest.h>

#include "nv_phy_l1_recovery.hpp"
#include "nvlog.h"
#include "nvlog_fmt.hpp"

#define TAG (NVLOG_TAG_BASE_L2_ADAPTER + 6) // "L2A.MODULE"

namespace {

using L1State = exit_handler::l1_state;
using nv::L1RecoveryStep;

constexpr std::uint32_t NON_AVAIL_THRESHOLD = 5; // aggr_obj_non_avail_th default
constexpr std::uint32_t FREE_SLOTS_TO_RESUME = 2 * NON_AVAIL_THRESHOLD;
constexpr std::uint32_t RECOVERY_LIMIT = 320; // default_mib_cycle: 16 frames of 20 slots

// Same counting rules as PhyDriverCtx::incrL1RecoverySlots / incrAllObjFreeSlots.
struct DriverCounters final {
    std::uint32_t recovery_slots = 0; //!< Slots spent in the current recovery episode
    std::uint32_t avail_count = 0;    //!< Consecutive slots with every cuPHY object free
    bool objects_free = false;        //!< Object availability reported for the next slot

    /// @return true while recovery is within its limit; false once the limit is reached.
    bool l1_incr_recovery_slots() { return ++recovery_slots < RECOVERY_LIMIT; }
    /// @return true if every cuPHY object is free this slot.
    [[nodiscard]] bool l1_get_aggr_obj_free_status() const { return objects_free; }
    /// @return true once the free streak is long enough to resume.
    bool l1_incr_all_obj_free_slots() { return ++avail_count >= FREE_SLOTS_TO_RESUME; }
    /// Restart the free streak.
    void l1_reset_all_obj_free_slots() { avail_count = 0; }
    /// Restart the recovery slot count.
    void l1_reset_recovery_slots() { recovery_slots = 0; }
};

class L1Recovery : public ::testing::Test {
protected:
    void SetUp() override { state_.set_exit_handler_flag(L1State::L1_RUNNING); }
    void TearDown() override {
        state_.set_exit_handler_flag(L1State::L1_RUNNING);
        state_.set_l1_recovery_enabled(false);
    }

    // Run n slots with the given object availability and L2A ring state; returns the last step.
    L1RecoveryStep run_slots(const std::uint32_t n, const bool objects_free, const bool l2a_drained = true) {
        counters_.objects_free = objects_free;
        L1RecoveryStep last = L1RecoveryStep::None;
        for (std::uint32_t i = 0; i < n; ++i) {
            last = nv::step_l1_recovery(counters_, state_, l2a_drained);
        }
        return last;
    }

    exit_handler &state_ = exit_handler::getInstance();
    DriverCounters counters_;
};

// Drain while busy, a free streak broken by a busy slot, resume, then a second
// episode that must need the full free streak again.
TEST_F(L1Recovery, EpisodeDrainsResumesAndRestartsCleanly) {
    EXPECT_EQ(run_slots(5, true), L1RecoveryStep::None); // running: nothing counted
    EXPECT_EQ(counters_.recovery_slots, 0U);

    state_.set_exit_handler_flag(L1State::L1_RECOVERY);
    EXPECT_EQ(run_slots(20, false), L1RecoveryStep::None);
    EXPECT_EQ(counters_.recovery_slots, 20U);
    EXPECT_EQ(run_slots(FREE_SLOTS_TO_RESUME - 1, true), L1RecoveryStep::None);
    EXPECT_EQ(run_slots(1, false), L1RecoveryStep::None); // busy slot breaks the streak
    EXPECT_EQ(counters_.avail_count, 0U);
    EXPECT_EQ(run_slots(FREE_SLOTS_TO_RESUME - 1, true), L1RecoveryStep::None);
    EXPECT_EQ(state_.get_l1_state(), L1State::L1_RECOVERY);

    EXPECT_EQ(run_slots(1, true), L1RecoveryStep::Resumed);
    EXPECT_EQ(state_.get_l1_state(), L1State::L1_RUNNING);
    EXPECT_EQ(counters_.recovery_slots, 0U);
    EXPECT_EQ(counters_.avail_count, 0U);

    // Second episode starts from zero: one free slot is not enough to resume.
    state_.set_exit_handler_flag(L1State::L1_RECOVERY);
    EXPECT_EQ(run_slots(1, true), L1RecoveryStep::None);
    EXPECT_EQ(state_.get_l1_state(), L1State::L1_RECOVERY);
    EXPECT_EQ(run_slots(FREE_SLOTS_TO_RESUME - 1, true), L1RecoveryStep::Resumed);
    EXPECT_EQ(state_.get_l1_state(), L1State::L1_RUNNING);
}

// Recovery that never clears asks the caller to exit at the limit, not before;
// once exiting, servicing does nothing.
TEST_F(L1Recovery, LimitExceededThenExitIsLeftAlone) {
    state_.set_exit_handler_flag(L1State::L1_RECOVERY);
    EXPECT_EQ(run_slots(RECOVERY_LIMIT - 1, false), L1RecoveryStep::None);
    EXPECT_EQ(run_slots(1, false), L1RecoveryStep::LimitExceeded);
    EXPECT_EQ(state_.get_l1_state(), L1State::L1_RECOVERY); // exiting is the caller's job

    state_.set_exit_handler_flag(L1State::L1_EXIT);
    const std::uint32_t slots_before = counters_.recovery_slots;
    EXPECT_EQ(run_slots(FREE_SLOTS_TO_RESUME, true), L1RecoveryStep::None);
    EXPECT_EQ(counters_.recovery_slots, slots_before);
    EXPECT_EQ(state_.get_l1_state(), L1State::L1_EXIT);
}

// Entering and leaving recovery are compare-exchanges: each happens once from the
// right state, and neither can overwrite an L1_EXIT.
TEST_F(L1Recovery, TransitionsNeverOverwriteExit) {
    EXPECT_TRUE(state_.try_transition_l1_state(L1State::L1_RUNNING, L1State::L1_RECOVERY));
    EXPECT_FALSE(state_.try_transition_l1_state(L1State::L1_RUNNING, L1State::L1_RECOVERY)); // already recovering
    EXPECT_EQ(state_.get_l1_state(), L1State::L1_RECOVERY);

    state_.set_exit_handler_flag(L1State::L1_EXIT);
    EXPECT_FALSE(state_.try_transition_l1_state(L1State::L1_RUNNING, L1State::L1_RECOVERY));
    EXPECT_FALSE(state_.try_transition_l1_state(L1State::L1_RECOVERY, L1State::L1_RUNNING));
    EXPECT_EQ(state_.get_l1_state(), L1State::L1_EXIT);
}

// With recovery enabled, a cause enters L1_RECOVERY once from L1_RUNNING; repeated
// causes keep it there, and a cause after L1_EXIT leaves the exit in place.
TEST_F(L1Recovery, EnterCauseEntersOnceAndNeverOverwritesExit) {
    state_.set_l1_recovery_enabled(true);
    ENTER_L1_RECOVERY_CAUSE(TAG, "UNIT_TEST_CAUSE step={}", 1);
    EXPECT_EQ(state_.get_l1_state(), L1State::L1_RECOVERY);
    ENTER_L1_RECOVERY_CAUSE(TAG, "UNIT_TEST_CAUSE step={}", 2);
    EXPECT_EQ(state_.get_l1_state(), L1State::L1_RECOVERY);

    state_.set_exit_handler_flag(L1State::L1_EXIT);
    ENTER_L1_RECOVERY_CAUSE(TAG, "UNIT_TEST_CAUSE step={}", 3);
    EXPECT_EQ(state_.get_l1_state(), L1State::L1_EXIT);
}

// A ring entry still held by a stuck slot blocks resume even with every cuPHY
// object free; once the ring drains the full free streak is needed. If it never
// drains, recovery runs into the limit instead of flapping back to running.
TEST_F(L1Recovery, HeldL2aRingBlocksResumeUntilDrained) {
    state_.set_exit_handler_flag(L1State::L1_RECOVERY);
    EXPECT_EQ(run_slots(3 * FREE_SLOTS_TO_RESUME, true, false), L1RecoveryStep::None);
    EXPECT_EQ(counters_.avail_count, 0U);
    EXPECT_EQ(state_.get_l1_state(), L1State::L1_RECOVERY);

    EXPECT_EQ(run_slots(FREE_SLOTS_TO_RESUME - 1, true, true), L1RecoveryStep::None);
    EXPECT_EQ(run_slots(1, true, false), L1RecoveryStep::None); // ring held again: streak restarts
    EXPECT_EQ(counters_.avail_count, 0U);
    EXPECT_EQ(run_slots(FREE_SLOTS_TO_RESUME, true, true), L1RecoveryStep::Resumed);
    EXPECT_EQ(state_.get_l1_state(), L1State::L1_RUNNING);

    state_.set_exit_handler_flag(L1State::L1_RECOVERY);
    EXPECT_EQ(run_slots(RECOVERY_LIMIT - 1, true, false), L1RecoveryStep::None);
    EXPECT_EQ(run_slots(1, true, false), L1RecoveryStep::LimitExceeded);
}

} // namespace

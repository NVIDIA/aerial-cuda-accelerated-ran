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

#ifndef NV_PHY_L1_RECOVERY_HPP
#define NV_PHY_L1_RECOVERY_HPP

#include <cstdint>

#include <wise_enum/wise_enum.h>

#include "exit_handler.hpp"

namespace nv {

/// Outcome of servicing L1_RECOVERY for one slot.
WISE_ENUM_CLASS((L1RecoveryStep, std::uint8_t),
    None,           //!< not in recovery, or still draining
    Resumed,        //!< cuPHY objects stayed free long enough; L1 is running again
    LimitExceeded); //!< recovery lasted too long; the caller must exit L1

/**
 * @brief Service L1_RECOVERY once per slot, with the same limit and resume
 *        thresholds as the non-store-replay path (update_l1_recovery_cnts).
 *
 * Two additions over that path: both counters are cleared on resume so the
 * next episode starts from zero, and resuming also needs the L2A slot ring
 * drained: a ring entry still held by a stuck slot must not let L1 resume, or
 * a hang would flap between running and recovery and never reach the limit.
 *
 * @param driver      PHYDriverProxy (or a test double with the same l1_* counters).
 * @param state       exit_handler (or a test double).
 * @param l2a_drained true when no L2A ring entry is still dropping slots for a live prior slot.
 */
template <typename Driver, typename State>
[[nodiscard]] L1RecoveryStep step_l1_recovery(Driver &driver, State &state, const bool l2a_drained) {
    if (state.get_l1_state() != exit_handler::l1_state::L1_RECOVERY) {
        return L1RecoveryStep::None;
    }
    if (!driver.l1_incr_recovery_slots()) {
        return L1RecoveryStep::LimitExceeded;
    }
    if (!l2a_drained || !driver.l1_get_aggr_obj_free_status()) {
        driver.l1_reset_all_obj_free_slots();
        return L1RecoveryStep::None;
    }
    if (!driver.l1_incr_all_obj_free_slots()) {
        return L1RecoveryStep::None;
    }
    // Compare-exchange: an L1_EXIT that landed since the check above is never overwritten.
    if (!state.try_transition_l1_state(exit_handler::l1_state::L1_RECOVERY, exit_handler::l1_state::L1_RUNNING)) {
        return L1RecoveryStep::None;
    }
    driver.l1_reset_recovery_slots();
    driver.l1_reset_all_obj_free_slots();
    return L1RecoveryStep::Resumed;
}

} // namespace nv

#endif // NV_PHY_L1_RECOVERY_HPP

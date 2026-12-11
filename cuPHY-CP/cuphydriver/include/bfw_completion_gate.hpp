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

#ifndef CUPHYDRIVER_BFW_COMPLETION_GATE_HPP
#define CUPHYDRIVER_BFW_COMPLETION_GATE_HPP

#include <chrono>
#include <concepts>
#include <cstdint>
#include <type_traits>

#include <wise_enum/wise_enum.h>

namespace nv {

/// Use wise_enum::to_string for the log-friendly name.
WISE_ENUM_CLASS((BfwGateVerdict, std::uint8_t),
    Ready,          //!< Weights for the requested (sfn,slot) are readable.
    SlotOutOfRange, //!< Slot index outside the µ=1 completion-event array.
    NotRecorded,    //!< Producer has not published a recording for that sfn.
    TimedOut,       //!< Recorded, but the GPU did not finish before the deadline.
    QueryFailed);   //!< Completion could not be determined; the poll itself failed.

/// Outcome of one completion poll. Failed must be distinct from Pending so a hard
/// error aborts instead of being polled to the deadline and read as an overrun.
WISE_ENUM_CLASS((BfwPollResult, std::uint8_t),
    Complete, //!< The recording has completed.
    Pending,  //!< Still running.
    Failed);  //!< The poll could not answer, e.g. a CUDA error.

/**
 * Decides whether the prior-slot BFW output may be consumed.
 *
 * Spinning is allowed only once the SFN matches. A mismatch means the producer has
 * not reached its record point, so its task may still be queued behind the caller on
 * a shared worker, and waiting would starve it. A mismatch also covers the recycled
 * completion event, which still reports complete from the previous frame.
 *
 * @param[in] recorded_sfn    SFN the producer published for @p slot.
 * @param[in] expected_sfn    SFN the caller needs that recording to belong to.
 * @param[in] slot            Slot index into the completion-event array (µ=1, 0..19).
 * @param[in] slots_per_frame Size of that array (SLOTS_PER_FRAME). Out-of-range is a
 *                            bounds error, not a µ>1 mode — this gate is µ=1 only.
 * @param[in] query           Nullary invocable returning a BfwPollResult.
 * @param[in] now             Nullary invocable returning the current time as
 *                            std::chrono::nanoseconds (t_ns).
 * @param[in] deadline        Absolute give-up time on that same clock.
 * @return Ready when the weights are readable, otherwise SlotOutOfRange, NotRecorded,
 *         QueryFailed or TimedOut.
 */
template <std::invocable<> Query, std::invocable<> Clock>
    requires std::same_as<std::invoke_result_t<Clock&>, std::chrono::nanoseconds>
[[nodiscard]] BfwGateVerdict bfwCompletionGate(const uint16_t recorded_sfn,
                                               const uint16_t expected_sfn,
                                               const int      slot,
                                               const int      slots_per_frame,
                                               Query          query,
                                               Clock          now,
                                               const std::chrono::nanoseconds deadline)
{
    if(slot < 0 || slot >= slots_per_frame)
    {
        return BfwGateVerdict::SlotOutOfRange;
    }
    if(recorded_sfn != expected_sfn)
    {
        return BfwGateVerdict::NotRecorded;
    }
    for(;;)
    {
        const BfwPollResult polled = query();
        if(polled == BfwPollResult::Complete)
        {
            return BfwGateVerdict::Ready;
        }
        if(polled == BfwPollResult::Failed)
        {
            return BfwGateVerdict::QueryFailed;
        }
        if(now() >= deadline)
        {
            return BfwGateVerdict::TimedOut;
        }
    }
}

} // namespace nv

#endif // CUPHYDRIVER_BFW_COMPLETION_GATE_HPP

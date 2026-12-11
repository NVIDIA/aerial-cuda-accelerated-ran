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

#ifndef NV_FAPI_MSG_RX_WINDOW_HPP
#define NV_FAPI_MSG_RX_WINDOW_HPP

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <optional>
#include <utility>

namespace nv {

/**
 * Decides when the msg thread may sleep instead of busy-polling the nvIPC ring.
 *
 * Used only when msg_processing shares its core with the low-priority threads. Timing is
 * fixed, derived from the slot period; there is no user tuning.
 *
 * One receive burst per slot, anchored on the scheduled tick T of the latest SLOT.ind:
 *
 *   T + 80% slot   wake. FAPI that arrived during the sleep waits in the ring and is
 *                  drained now; L2 messages keep arriving (testMAC sends from T+455 us).
 *   T + 1 slot     SLOT.ind N+1 arrives on the same ring and is handled in this burst.
 *   then           sleep until T' + 80% slot once the ring is empty and no slot is open.
 *
 * L2 timing contract: FAPI for slot N may arrive at any time; anything that arrives
 * before T + 80% slot waits in the ring until the wake. An L2 that sends much earlier
 * loses that head start, so such a setup should give msg_processing its own core.
 *
 * A slot is "open" from its first FAPI message until its EOM completes, or until it is
 * closed without EOM (force-close at SLOT.ind N+2, ERROR.ind). While a slot is open the
 * thread keeps polling, so a late EOM is handled the moment it arrives, but only until
 * the next tick + EOM_GRACE. After that the window gives the slot up: every active cell
 * must send its SLOT.response every slot, and a cell that does not (a silent or late L2)
 * must not keep the shared core busy. Until the given-up slot completes or is closed, and
 * at most until its force-close boundary (LATE_SLOT_SLOTS slot periods after the tick at
 * which it opened), the thread sleeps in IDLE_QUANTUM steps instead of straight to the
 * next wake, so a slow but healthy EOM is still picked up within IDLE_QUANTUM. A later message for
 * the given-up slot does not reopen it. The caller reports each given-up slot
 * (take_given_up_slot()). A slot with no FAPI at all (skipped by L2) never opens, so there is
 * nothing to wait for.
 *
 * With no live tick (no SLOT.ind yet, or none for STALE_TICK_SLOTS slot periods) the
 * thread sleeps in IDLE_QUANTUM steps instead of polling. With no active cell it also
 * sleeps in IDLE_QUANTUM steps.
 *
 * @thread_safety Msg-processing thread only.
 */
class FapiMsgRxWindow final {
public:
    /// wake at 4/5 of the slot
    static constexpr int WAKE_SLOT_NUMERATOR = 4;
    static constexpr int WAKE_SLOT_DENOMINATOR = 5;
    /// sleep step without a live tick or active cell
    static constexpr std::chrono::microseconds IDLE_QUANTUM{100};
    /// an open slot blocks sleep until its next tick + this
    static constexpr std::chrono::microseconds EOM_GRACE{100};
    /// slot periods after opening that a given-up slot can still get EOM
    static constexpr int LATE_SLOT_SLOTS = 2;
    /// slot periods without SLOT.ind before the tick is stale
    static constexpr int STALE_TICK_SLOTS = 2;
    /// same value as SFN_SLOT_INVALID
    static constexpr std::uint32_t NO_SLOT = 0xFFFFFFFFU;

    /** Disabled window: on_ring_empty() always says to keep polling. */
    FapiMsgRxWindow() = default;

    /**
     * Enable the window for a given slot period.
     * @param[in] slot_period Tick period (500 us for numerology 1).
     */
    explicit FapiMsgRxWindow(const std::chrono::nanoseconds slot_period) noexcept
            : enabled_(true), slot_period_(slot_period),
              rx_wake_offset_(slot_period * WAKE_SLOT_NUMERATOR / WAKE_SLOT_DENOMINATOR) {}

    /** @return true when the window was enabled with a slot period. */
    [[nodiscard]] bool enabled() const noexcept { return enabled_; }

    /** @return Wake offset after the scheduled tick (4/5 of the slot period). */
    [[nodiscard]] std::chrono::nanoseconds rx_wake_offset() const noexcept {
        return rx_wake_offset_;
    }

    /**
     * Record a handled SLOT.ind.
     * @param[in] scheduled_tick Scheduled time of that tick (ns since epoch); zero or
     *            negative means unknown, which makes the thread sleep in idle steps.
     * @param[in] slot_u32       Packed SFN/slot of this SLOT.ind (NO_SLOT if unknown). A slot
     *            already opened by an early message is re-anchored on its own tick, so its
     *            EOM deadline is its next tick + EOM_GRACE, not one slot earlier.
     */
    void on_slot_indication(
            const std::chrono::nanoseconds scheduled_tick,
            const std::uint32_t slot_u32 = NO_SLOT) noexcept {
        last_tick_ = scheduled_tick;
        if (slot_u32 != NO_SLOT && open_slot_ == slot_u32) {
            open_since_ = scheduled_tick;
        }
    }

    /**
     * Record a FAPI message for slot @p slot_u32. Opens the slot unless it is the invalid
     * slot id, or the slot that last completed EOM or was last given up, while that slot is
     * still before its force-close boundary (after that the same SFN/slot is a new slot,
     * e.g. after the SFN wrap).
     * @param[in] slot_u32 Packed SFN/slot of the message.
     */
    void on_slot_message(const std::uint32_t slot_u32) noexcept {
        if (slot_u32 == NO_SLOT || open_slot_ == slot_u32 ||
            (slot_u32 == last_completed_slot_ && last_tick_ < completed_until_) ||
            is_given_up(slot_u32)) {
            return;
        }
        open_slot_ = slot_u32;
        open_since_ = last_tick_;
    }

    /**
     * Record that slot @p slot_u32 reached EOM (all active cells reported).
     * @param[in] slot_u32 Packed SFN/slot that completed.
     */
    void on_eom_complete(const std::uint32_t slot_u32) noexcept {
        last_completed_slot_ = slot_u32;
        completed_until_ = last_tick_ + LATE_SLOT_SLOTS * slot_period_;
        close_if_open(slot_u32);
    }

    /**
     * Record that slot @p slot_u32 was closed without EOM (boundary force-close or ERROR.ind).
     * @param[in] slot_u32 Packed SFN/slot that closed.
     */
    void on_slot_closed(const std::uint32_t slot_u32) noexcept { close_if_open(slot_u32); }

    /**
     * Decide what to do after a drain left the ring empty.
     * @param[in] now          Current time on the tick clock (ns since epoch).
     * @param[in] cells_active True when at least one cell is active.
     * @return Absolute time to sleep until, or std::nullopt to keep polling. A disabled
     *         window always returns std::nullopt.
     */
    [[nodiscard]] std::optional<std::chrono::nanoseconds>
    on_ring_empty(const std::chrono::nanoseconds now, const bool cells_active) noexcept {
        if (!enabled_) {
            return std::nullopt;
        }
        if (!cells_active) {
            open_slot_.reset();
            late_slot_.reset();
            return now + IDLE_QUANTUM;
        }
        if (last_tick_ <= std::chrono::nanoseconds::zero() ||
            now >= last_tick_ + STALE_TICK_SLOTS * slot_period_) {
            return now + IDLE_QUANTUM; // no live tick to anchor on
        }
        if (open_slot_.has_value() && now >= open_since_ + slot_period_ + EOM_GRACE) [[unlikely]] {
            give_up_open_slot(*open_slot_); // EOM missed the next tick + EOM_GRACE
        }
        const auto wake = last_tick_ + rx_wake_offset_;
        if (now >= wake || open_slot_.has_value()) {
            return std::nullopt; // receive window, or a slot still waits for its EOM
        }
        if (late_slot_.has_value() && now >= late_until_) [[unlikely]] {
            late_slot_.reset(); // past its force-close boundary: no EOM can come any more
        }
        if (late_slot_.has_value()) [[unlikely]] {
            return std::min(wake, now + IDLE_QUANTUM); // a given-up slot may still get its EOM
        }
        return wake;
    }

    /**
     * Whether @p slot_u32 is the slot the window last gave up for a missing EOM, and that
     * slot is still before its force-close boundary.
     * @param[in] slot_u32 Packed SFN/slot.
     * @return true for the given-up slot, so its late SLOT.response can be reported.
     */
    [[nodiscard]] bool is_given_up(const std::uint32_t slot_u32) const noexcept {
        return slot_u32 != NO_SLOT && slot_u32 == last_given_up_slot_ && last_tick_ < late_until_;
    }

    /**
     * Take the slot given up by the last on_ring_empty() call, once.
     * @return The given-up slot, or std::nullopt when none is pending a report.
     */
    [[nodiscard]] std::optional<std::uint32_t> take_given_up_slot() noexcept {
        return std::exchange(given_up_report_, std::nullopt);
    }

private:
    void give_up_open_slot(const std::uint32_t slot_u32) noexcept {
        last_given_up_slot_ = slot_u32;
        given_up_report_ = slot_u32;
        late_slot_ = slot_u32;
        late_until_ = open_since_ + LATE_SLOT_SLOTS * slot_period_;
        open_slot_.reset();
    }

    void close_if_open(const std::uint32_t slot_u32) noexcept {
        if (open_slot_ == slot_u32) {
            open_slot_.reset();
        }
        if (late_slot_ == slot_u32) {
            late_slot_.reset();
        }
    }

    bool enabled_{false};
    std::chrono::nanoseconds slot_period_{0};
    std::chrono::nanoseconds rx_wake_offset_{0};
    std::chrono::nanoseconds last_tick_{0};
    std::optional<std::uint32_t> open_slot_;
    /// tick anchor when open_slot_ opened
    std::chrono::nanoseconds open_since_{0};
    std::uint32_t last_completed_slot_{NO_SLOT};
    /// last_completed_slot_ is a new slot from this tick on
    std::chrono::nanoseconds completed_until_{0};
    std::uint32_t last_given_up_slot_{NO_SLOT};
    /// given-up slot not yet taken for logging
    std::optional<std::uint32_t> given_up_report_;
    /// given-up slot still without EOM or close
    std::optional<std::uint32_t> late_slot_;
    /// late_slot_ and last_given_up_slot_ expire at this tick
    std::chrono::nanoseconds late_until_{0};
};

} // namespace nv

#endif // NV_FAPI_MSG_RX_WINDOW_HPP

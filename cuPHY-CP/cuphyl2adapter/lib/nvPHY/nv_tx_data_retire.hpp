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
 * @file nv_tx_data_retire.hpp
 * @brief Pure decision core for retiring a ring entry's TX_DATA lane.
 *
 * A slot's TX_DATA buffers are returned to nvIPC exactly once, when the next
 * slot that maps to the same ring entry arrives: at its SLOT.indication tick,
 * or at the bind of its first message if L2 runs one slot early. Nothing in the
 * DL task chain touches TX_DATA, so a late, failed or skipped DL task can never
 * leak the buffers or release another slot's.
 */

#ifndef NV_TX_DATA_RETIRE_HPP_
#define NV_TX_DATA_RETIRE_HPP_

#include "nv_slot_ring_depth.hpp"  // SLOT_STORAGE_DEPTH

#include <cstdint>
#include <optional>

#include <NamedType/named_type.hpp>
#include <wise_enum/wise_enum.h>

namespace nv
{

/** Strong Boolean: the slot owning a TX_DATA lane has no L2A task in flight. */
using OwnerTasksDrained = fluent::NamedType<bool, struct OwnerTasksDrainedTag>;

/// What to do with a ring entry's TX_DATA lane when a new slot is about to reuse the entry.
WISE_ENUM_CLASS((TxDataRetireAction, std::uint8_t),
    None,     //!< Nothing to release: no owner, or the incoming slot already owns the lane.
    Release,  //!< Previous owner's L2A tasks are drained: return its buffers to nvIPC.
    Hold);    //!< Previous owner still has L2A tasks reading TX_DATA: keep, retry next time.

/**
 * Decide whether the TX_DATA lane of one ring entry can be released.
 *
 * Only the L2A parser tasks interpret TX_DATA bytes (PDU lengths, offsets, TB
 * sizes, and the H2D copy they launch), so draining them is the only safety
 * condition. A TB copy or PDSCH kernel still running at this point reads
 * recycled but still-mapped pool memory into its own, already-late slot.
 *
 * @param[in] owner          Slot whose TX_DATA the lane holds; empty when released or never bound.
 * @param[in] incoming_slot  Packed SFN/slot about to (re)use the ring entry.
 * @param[in] drained        Whether the owner slot has no L2A tasks in flight.
 * @return The action to apply to the lane.
 */
[[nodiscard]] constexpr TxDataRetireAction tx_data_retire_action(const std::optional<uint32_t> owner,
                                                                 const uint32_t                incoming_slot,
                                                                 const OwnerTasksDrained       drained) noexcept
{
    if(!owner.has_value() || *owner == incoming_slot)
    {
        return TxDataRetireAction::None;
    }
    return drained.get() ? TxDataRetireAction::Release : TxDataRetireAction::Hold;
}

/**
 * Whether retiring at the reuse tick happens after the owner slot's air time.
 *
 * SLOT.indication for slot S goes out @p slot_advance slots before S is on air,
 * so the tick that reuses slot N's entry (slot N + SLOT_STORAGE_DEPTH) comes
 * (SLOT_STORAGE_DEPTH - slot_advance) slots after N's air time.
 *
 * @param[in] slot_advance  Configured SLOT.indication advance, in slots.
 * @return True when the reuse tick is strictly after the owner slot's air time.
 */
[[nodiscard]] constexpr bool tx_data_retire_after_air_time(const uint32_t slot_advance) noexcept
{
    return slot_advance < SLOT_STORAGE_DEPTH;
}

} // namespace nv

#endif // NV_TX_DATA_RETIRE_HPP_

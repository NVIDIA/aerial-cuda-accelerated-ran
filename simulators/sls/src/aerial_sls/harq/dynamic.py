# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""HARQ scheduling for transport blocks whose physical allocations can move."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .mac import current_retry_due_slot, retry_dates

if TYPE_CHECKING:
    from ..state import HarqState, ScheduleState


def commit_dynamic_schedule(
    harq: HarqState,
    schedule: ScheduleState,
    *,
    slot: int,
    retx_delay: int,
    pattern: tuple[str, ...] | None,
) -> None:
    """Retain unsent retries and update dates only for transmitted retries.

    Call after metadata, original-history recording, and process reservation.
    Selected retransmissions adopt the current allocation mask. Deferred
    processes retain their original due dates, combining state, and attempt
    counts, so they remain eligible in later downlink slots. For a transmitted
    retry, remaining dates follow its actual transmission slot. Unselected new
    IDs were never reserved; clear only slot-local candidate IDs here, including
    when HARQ is disabled.

    Args:
        harq: Shared HARQ process state, mutated in place; slot-local due and
            new process IDs are cleared even without allocation history.
        schedule: Completed downlink allocations identifying transmitted
            UE/process pairs and their allocation indices.
        slot: Zero-based wall-clock slot of the completed schedule.
        retx_delay: Minimum delay in wall-clock slots between retry opportunities.
        pattern: TDD slot types used to select downlink-eligible retry slots,
            or ``None`` for fixed-delay FDD timing.
    """
    if harq.allocation_history is not None:
        scheduled = {}
        for cell, position, allocation in (schedule.served_ues >= 0).nonzero().tolist():
            key = (
                int(schedule.served_ues[cell, position, allocation]),
                int(schedule.served_processes[cell, position, allocation]),
            )
            scheduled.setdefault(key, []).append(allocation)
        for (ue, process), allocations in scheduled.items():
            if not bool(harq.process_occupied[ue, process]):
                continue
            due_slot = current_retry_due_slot(harq, ue, process)
            if due_slot is None or due_slot > slot:
                continue
            attempt = int(harq.num_attempts[ue, process])
            harq.allocation_mask[ue, process].zero_()
            harq.allocation_mask[ue, process, allocations] = True
            dates = harq.retransmission_slots[ue, process]
            future_dates = retry_dates(
                slot,
                dates.numel() - attempt,
                retx_delay=retx_delay,
                pattern=pattern,
                direction="dl",
            )
            dates[attempt - 1 :] = dates.new_tensor([slot, *future_dates])
    harq.due_processes.fill_(-1)
    harq.new_process.fill_(-1)

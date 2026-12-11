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

"""Retry timing for completed fixed-grid downlink schedules."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .mac import current_retry_due_slot, retry_dates

if TYPE_CHECKING:
    from ..state import HarqState, ScheduleState


def commit_fixed_schedule(
    harq: HarqState,
    schedule: ScheduleState,
    *,
    slot: int,
    retx_delay: int,
    pattern: tuple[str, ...] | None,
) -> None:
    """Update retry dates for transmitted processes and retain deferred retries.

    Call after ``commit_harq_schedule`` validates complete fixed-grid retries.
    Unsent retries keep their original due dates and remain eligible later.

    Args:
        harq: Shared HARQ state; retry dates and slot-local selections are
            updated without changing attempt counts or combining samples.
        schedule: Completed downlink UE/process assignments, indexed by cell,
            spatial position and fixed PRBG.
        slot: Current zero-based wall-clock slot.
        retx_delay: Minimum number of wall-clock slots between retry opportunities.
        pattern: TDD slot types, or ``None`` for fixed-delay FDD timing.

    Returns:
        None. Restarts future retry dates from each transmitted retry's actual
        slot and clears transient selections. Original PRBG masks are preserved.

    Raises:
        ValueError: A scheduled process has an invalid retry index or the TDD
            pattern contains no eligible downlink slot.
    """
    indices = (schedule.served_ues >= 0).nonzero(as_tuple=True)
    scheduled = {
        (int(ue), int(process))
        for ue, process in zip(
            schedule.served_ues[indices].tolist(),
            schedule.served_processes[indices].tolist(),
            strict=True,
        )
    }
    for ue, process in sorted(scheduled):
        due_slot = current_retry_due_slot(harq, ue, process)
        if due_slot is None or due_slot > slot:
            continue
        attempt = int(harq.num_attempts[ue, process])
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

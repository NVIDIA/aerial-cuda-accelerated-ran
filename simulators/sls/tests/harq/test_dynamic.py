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

"""Deferred retries in the baseline scheduler retain their due dates and transport-block state."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

import aerial_sls.harq.dynamic as dynamic_module
from aerial_sls.harq.dynamic import commit_dynamic_schedule
from aerial_sls.harq.mac import (
    commit_harq_schedule,
    current_retry_due_slot,
    pending_processes,
    prepare_harq_for_scheduling,
    step_harq,
)
from aerial_sls.harq.protocol import HarqStepInput
from aerial_sls.state import HarqState, LinkState

from .test_history import _history, _schedule, _state

REAL = torch.float32


def _pending(link: LinkState, ue: int = 0, process: int = 0, date: int = 2) -> None:
    harq = link.harq
    harq.process_occupied[ue, process] = True
    harq.num_attempts[ue, process] = 1
    harq.retransmission_slots[ue, process] = torch.tensor([date, date + 4, date + 8, date + 12])
    harq.rank[ue, process] = 1
    harq.mcs[ue, process] = 8
    harq.coded_tbs[ue, process] = 100
    harq.payload_bits[ue, process] = 90
    harq.sinr_rows[ue, process], harq.sinr_cols[ue, process] = 4, 1
    harq.sinr_buffer[ue, process, :4, :1] = 2
    harq.allocation_mask[ue, process, 0] = True


@pytest.mark.parametrize("scheduled", [False, True])
def test_commit_checks_only_scheduled_processes_and_clears_candidate_ids(
    monkeypatch: pytest.MonkeyPatch, scheduled: bool
) -> None:
    _, link = _state()
    for ue, process in [(0, 0), (0, 1), (1, 0)]:
        _pending(link, ue=ue, process=process)
    groups = [(4, [(0, 0), (1, 1)]), (4, [(0, 0)])] if scheduled else []
    _schedule(link, groups)
    commit_harq_schedule(link.harq, link.schedule, slot=7)
    link.harq.due_processes.fill_(0)
    link.harq.new_process.fill_(1)
    saved_dates = link.harq.retransmission_slots.clone()
    saved_attempts = link.harq.num_attempts.clone()
    checked = []

    def capture_due_slot(harq: HarqState, ue: int, process: int) -> int | None:
        checked.append((ue, process))
        return current_retry_due_slot(harq, ue, process)

    monkeypatch.setattr(dynamic_module, "current_retry_due_slot", capture_due_slot)

    commit_dynamic_schedule(link.harq, link.schedule, slot=7, retx_delay=4, pattern=None)

    assert sorted(checked) == ([(0, 0), (1, 1)] if scheduled else [])
    if scheduled:
        saved_dates[0, 0] = torch.tensor([7, 11, 15, 19])
        assert link.harq.allocation_mask[0, 0].nonzero().flatten().tolist() == [0, 1]
    torch.testing.assert_close(link.harq.retransmission_slots, saved_dates, rtol=0, atol=0)
    torch.testing.assert_close(link.harq.num_attempts, saved_attempts, rtol=0, atol=0)
    assert bool((link.harq.due_processes == -1).all())
    assert bool((link.harq.new_process == -1).all())


@pytest.mark.parametrize("mode", ["chase", "ir"])
@pytest.mark.parametrize(
    ("pattern", "expected_dates"),
    [(None, [7, 11, 15, 19]), (tuple("DDDSU"), [7, 11, 15, 20])],
)
def test_deferral_preserves_age_and_actual_retry_restarts_delay(
    mode: str, pattern: tuple[str, ...] | None, expected_dates: list[int]
) -> None:
    p, link = _state(mode=mode)
    _schedule(link, [(4, [(0, 0)])])
    commit_harq_schedule(link.harq, link.schedule, slot=0)
    _pending(link)
    original = _history(link, 0, 0)
    saved_sinr = link.harq.sinr_buffer[0, 0].clone()
    saved_mask = link.harq.allocation_mask[0, 0].clone()
    saved_dates = link.harq.retransmission_slots[0, 0].clone()
    link.schedule.clear_cell(0)
    prepare_harq_for_scheduling(link.harq, range(p.num_ues), 2, enabled=True)
    assert link.harq.due_processes[0].tolist() == [0, -1]
    assert int(link.harq.new_process[0]) == 1
    commit_harq_schedule(link.harq, link.schedule, slot=2)

    for slot in (2, 5, 6):
        prepare_harq_for_scheduling(link.harq, range(p.num_ues), slot, enabled=True)
        assert link.harq.due_processes[0].tolist() == [0, -1]
        commit_dynamic_schedule(link.harq, link.schedule, slot=slot, retx_delay=4, pattern=pattern)
        torch.testing.assert_close(
            link.harq.retransmission_slots[0, 0], saved_dates, rtol=0, atol=0
        )
        assert int(link.harq.num_attempts[0, 0]) == 1
        assert _history(link, 0, 0) is original
        assert int(link.harq.process_occupied.sum()) == 1
        assert bool((link.harq.due_processes == -1).all())
        assert bool((link.harq.new_process == -1).all())
        torch.testing.assert_close(link.harq.sinr_buffer[0, 0], saved_sinr, rtol=0, atol=0)
        torch.testing.assert_close(link.harq.allocation_mask[0, 0], saved_mask, rtol=0, atol=0)

    prepare_harq_for_scheduling(link.harq, range(p.num_ues), 7, enabled=True)
    assert link.harq.due_processes[0].tolist() == [0, -1]
    _schedule(link, [(3, [(1, 0)]), (4, [(0, 0)])])
    commit_dynamic_schedule(link.harq, link.schedule, slot=7, retx_delay=4, pattern=pattern)
    assert link.harq.retransmission_slots[0, 0].tolist() == expected_dates
    assert link.harq.allocation_mask[0, 0].nonzero().flatten().tolist() == [1]
    outcome = HarqStepInput(0, 0, 1, 1, torch.full((4, 1), 3.0, dtype=REAL), 7, 90, [1], 1, 8, 100)
    assert step_harq(link.harq, [outcome], retx_delay=4, max_retrans=4, pattern=pattern) == [0]
    assert int(link.harq.num_attempts[0, 0]) == 2
    assert current_retry_due_slot(link.harq, 0, 0) == 11
    prepare_harq_for_scheduling(link.harq, range(p.num_ues), 10, enabled=True)
    assert link.harq.due_processes[0].tolist() == [-1, -1]
    prepare_harq_for_scheduling(link.harq, range(p.num_ues), 11, enabled=True)
    assert link.harq.due_processes[0].tolist() == [0, -1]
    ack = replace(outcome, is_harq=0, n_attempts=2, slot=11)
    assert step_harq(link.harq, [ack], retx_delay=4, max_retrans=4, pattern=pattern) == [90]
    assert not bool(link.harq.process_occupied[0, 0])
    assert bool((link.harq.retransmission_slots[0, 0] == -1).all())
    assert current_retry_due_slot(link.harq, 0, 0) is None


@pytest.mark.parametrize("mode", ["chase", "ir"])
@pytest.mark.parametrize(
    ("sent", "slot", "expected_dates"),
    [
        pytest.param(False, 10, [5, 10, 15, 20], id="unsent"),
        pytest.param(True, 10, [5, 10, 15, 20], id="on-time"),
        pytest.param(True, 15, [5, 15, 20, 25], id="delayed"),
    ],
)
def test_second_retry_preserves_consumed_dates_and_updates_only_remaining_dates(
    mode: str, sent: bool, slot: int, expected_dates: list[int]
) -> None:
    p, link = _state(mode=mode)
    _schedule(link, [(4, [(0, 0)])])
    commit_harq_schedule(link.harq, link.schedule, slot=0)
    _pending(link)
    link.harq.num_attempts[0, 0] = 2
    link.harq.retransmission_slots[0, 0] = torch.tensor([5, 10, 15, 20])
    original = _history(link, 0, 0)
    saved_sinr = link.harq.sinr_buffer[0, 0].clone()
    link.schedule.clear_cell(0)
    if sent:
        _schedule(link, [(3, [(1, 0)]), (4, [(0, 0)])])
    prepare_harq_for_scheduling(link.harq, range(p.num_ues), slot, enabled=True)
    assert link.harq.due_processes[0].tolist() == [0, -1]

    commit_dynamic_schedule(
        link.harq, link.schedule, slot=slot, retx_delay=4, pattern=tuple("DDDSU")
    )

    assert link.harq.retransmission_slots[0, 0].tolist() == expected_dates
    assert link.harq.allocation_mask[0, 0].nonzero().flatten().tolist() == ([1] if sent else [0])
    assert int(link.harq.num_attempts[0, 0]) == 2
    assert _history(link, 0, 0) is original
    assert bool((link.harq.due_processes == -1).all())
    assert bool((link.harq.new_process == -1).all())
    torch.testing.assert_close(link.harq.sinr_buffer[0, 0], saved_sinr, rtol=0, atol=0)
    if sent:
        outcome = HarqStepInput(
            0, 0, 1, 2, torch.full((4, 1), 3.0, dtype=REAL), slot, 90, [1], 1, 8, 100
        )
        assert step_harq(
            link.harq, [outcome], retx_delay=4, max_retrans=4, pattern=tuple("DDDSU")
        ) == [0]
        assert int(link.harq.num_attempts[0, 0]) == 3
        prepare_harq_for_scheduling(link.harq, range(p.num_ues), slot + 1, enabled=True)
        assert link.harq.due_processes[0].tolist() == [-1, -1]
    next_due = expected_dates[2] if sent else 11
    prepare_harq_for_scheduling(link.harq, range(p.num_ues), next_due, enabled=True)
    assert link.harq.due_processes[0].tolist() == [0, -1]
    assert link.harq.retransmission_slots[0, 0].tolist() == expected_dates


@pytest.mark.parametrize("mode", ["chase", "ir"])
@pytest.mark.parametrize("pattern", [None, tuple("DDDSU")])
def test_final_retry_updates_its_actual_slot_without_creating_future_dates(
    mode: str, pattern: tuple[str, ...] | None
) -> None:
    p, link = _state(mode=mode)
    _schedule(link, [(4, [(0, 0)])])
    commit_harq_schedule(link.harq, link.schedule, slot=0)
    _pending(link)
    link.harq.num_attempts[0, 0] = 4
    link.harq.retransmission_slots[0, 0] = torch.tensor([5, 10, 15, 20])
    original = _history(link, 0, 0)
    saved_dates = link.harq.retransmission_slots[0, 0].clone()
    saved_sinr = link.harq.sinr_buffer[0, 0].clone()
    _schedule(link, [(3, [(1, 0)]), (4, [(0, 0)])])
    prepare_harq_for_scheduling(link.harq, range(p.num_ues), 25, enabled=True)
    assert link.harq.due_processes[0].tolist() == [0, -1]

    commit_dynamic_schedule(link.harq, link.schedule, slot=25, retx_delay=4, pattern=pattern)

    assert link.harq.retransmission_slots[0, 0].tolist() == [5, 10, 15, 25]
    torch.testing.assert_close(link.harq.retransmission_slots[0, 0, :3], saved_dates[:3])
    assert link.harq.allocation_mask[0, 0].nonzero().flatten().tolist() == [1]
    assert int(link.harq.num_attempts[0, 0]) == 4
    assert _history(link, 0, 0) is original
    assert bool((link.harq.due_processes == -1).all())
    assert bool((link.harq.new_process == -1).all())
    torch.testing.assert_close(link.harq.sinr_buffer[0, 0], saved_sinr, rtol=0, atol=0)


def test_overdue_processes_are_ordered_and_excess_due_processes_remain_pending() -> None:
    p, link = _state()
    for process, date in [(0, 2), (1, 1), (2, 1)]:
        _pending(link, process=process, date=date)
    prepare_harq_for_scheduling(link.harq, range(p.num_ues), 5, enabled=True)
    assert link.harq.due_processes[0].tolist() == [1, 2]
    assert int(link.harq.new_process[0]) == -1
    _schedule(link, [(4, [(0, 1)])])

    commit_dynamic_schedule(link.harq, link.schedule, slot=5, retx_delay=4, pattern=tuple("DDDSU"))

    assert link.harq.retransmission_slots[0, :3].tolist() == [
        [2, 6, 10, 14],
        [5, 10, 15, 20],
        [1, 5, 9, 13],
    ]
    assert link.harq.num_attempts[0, :3].tolist() == [1, 1, 1]
    assert int(link.harq.process_occupied.sum()) == 3
    prepare_harq_for_scheduling(link.harq, range(p.num_ues), 7, enabled=True)
    assert link.harq.due_processes[0].tolist() == [2, 0]


@pytest.mark.parametrize(("attempt", "date"), [(0, 2), (1, -1)])
def test_process_without_assigned_retry_is_not_pending(attempt: int, date: int) -> None:
    _, link = _state()
    _pending(link, date=date)
    link.harq.num_attempts[0, 0] = attempt

    assert current_retry_due_slot(link.harq, 0, 0) is None
    assert pending_processes(link.harq, 0, 10) == []


@pytest.mark.parametrize("slot", [0, 1, 5])
def test_retry_due_at_slot_zero_remains_pending_when_deferred(slot: int) -> None:
    p, link = _state()
    _pending(link, date=0)
    _pending(link, ue=1, date=-1)
    saved_dates = link.harq.retransmission_slots.clone()

    assert current_retry_due_slot(link.harq, 0, 0) == 0
    assert pending_processes(link.harq, 0, slot) == [0]
    assert pending_processes(link.harq, 1, slot) == []
    prepare_harq_for_scheduling(link.harq, range(p.num_ues), slot, enabled=True)
    assert link.harq.due_processes[0].tolist() == [0, -1]
    commit_dynamic_schedule(link.harq, link.schedule, slot=slot, retx_delay=4, pattern=None)

    torch.testing.assert_close(link.harq.retransmission_slots, saved_dates)
    assert current_retry_due_slot(link.harq, 0, 0) == 0
    assert int(link.harq.num_attempts[0, 0]) == 1


def test_pending_process_without_remaining_retry_opportunity_is_rejected() -> None:
    _, link = _state()
    _pending(link)
    link.harq.num_attempts[0, 0] = link.harq.retransmission_slots.shape[-1] + 1

    with pytest.raises(ValueError, match="no remaining retransmission opportunity"):
        pending_processes(link.harq, 0, 10)


def test_fixed_grid_harq_offers_only_the_oldest_due_processes() -> None:
    """Excess fixed-grid retries remain pending beyond the per-slot process limit."""
    p, link = _state(algorithm="greedy")
    for process in range(3):
        _pending(link, process=process)
    prepare_harq_for_scheduling(link.harq, range(p.num_ues), 2, enabled=True)
    assert link.harq.due_processes[0].tolist() == [0, 1]
    assert bool(link.harq.process_occupied[0, 2])
    assert current_retry_due_slot(link.harq, 0, 2) == 2

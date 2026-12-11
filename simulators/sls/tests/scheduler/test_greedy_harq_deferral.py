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

"""Fixed-grid retries retain complete PRBG masks and transport-block parameters."""

from __future__ import annotations

import pytest
import torch

from aerial_sls.harq import commit_harq_schedule, prepare_harq_for_scheduling
from aerial_sls.harq.factory import harq_model_from_params
from aerial_sls.harq.fixed import commit_fixed_schedule
from aerial_sls.harq.mac import current_retry_due_slot, step_harq
from aerial_sls.harq.params import HarqParams
from aerial_sls.harq.protocol import HarqStepInput
from aerial_sls.harq.transmission import record_transmission
from aerial_sls.scheduler.greedy.algorithm import _Cell
from aerial_sls.scheduler.model import PriorityResult

from .test_scheduler import (
    _orthogonal_report,
    _params,
    _rank1_all_allocations,
    _schedule_cell,
    _state,
    _TestLinkState,
    _TestParams,
)

REAL = torch.float32
PROCESS_FIELDS = (
    "process_occupied",
    "allocation_mask",
    "retransmission_slots",
    "num_attempts",
    "initial_slot",
    "rank",
    "mcs",
    "coded_tbs",
    "payload_bits",
    "sinr_buffer",
    "sinr_rows",
    "sinr_cols",
)


def _single_position_retries(
    masks: tuple[tuple[int, ...], ...], dates: tuple[int, int]
) -> tuple[_TestParams, _TestLinkState]:
    """Prepare one rank-1 process-0 retry per UE in a cell with one MU-MIMO position."""
    params = _params(num_ues=2, n_alloc=3)
    link = _state(num_ues=2, n_alloc=3)
    for name in ("served_ues", "served_processes"):
        setattr(link.schedule, name, getattr(link.schedule, name)[:, :1].clone())
    for name in ("rank", "mcs", "tbs"):
        setattr(link.schedule, name, getattr(link.schedule, name)[:, :, :1].clone())
    harq = link.harq
    for ue, mask in enumerate(masks):
        _rank1_all_allocations(link, ue, sinr=30, basis=ue)
        assert params.phy is not None
        coded = float(params.phy.tbs[7, 0, len(mask) - 1])
        record_transmission(
            harq, ue, 0, slot=ue, rank=1, mcs=7, coded_tbs=coded, payload_bits=coded
        )
        harq.num_attempts[ue, 0] = 1
        harq.allocation_mask[ue, 0, list(mask)] = True
        harq.retransmission_slots[ue, 0, 0] = dates[ue]
        harq.sinr_rows[ue, 0], harq.sinr_cols[ue, 0] = len(mask) * 12, 1
        harq.sinr_buffer[ue, 0, : len(mask) * 12, 0] = 2
    prepare_harq_for_scheduling(harq, range(2), 5, enabled=True)
    return params, link


@pytest.mark.parametrize("dates,first", [((5, 5), 0), ((5, 4), 1), ((4, 5), 0)])
def test_cross_ue_capacity_defers_the_complete_retry_and_preserves_its_state(
    dates: tuple[int, int], first: int
) -> None:
    """A conflict on one PRBG defers every PRBG of the lower-priority retry.

    Args:
        dates: Retry due slots for the two UEs.
        first: UE selected by due date and the UE-ID tie break.
    """
    masks = ((1,), (0, 1, 2))
    params, link = _single_position_retries(masks, dates)
    harq = link.harq
    harq.new_process.fill_(-1)
    before = {name: value.clone() for name, value in vars(harq).items() if torch.is_tensor(value)}
    _schedule_cell(params, link, torch.zeros(2), 0, 0, csi_report=link._test_report)
    commit_harq_schedule(harq, link.schedule, slot=5)
    for ue in range(2):
        assigned = (link.schedule.served_ues[0] == ue).any(dim=0).nonzero().flatten().tolist()
        assert assigned == (list(masks[ue]) if ue == first else [])
    for name, value in before.items():
        torch.testing.assert_close(getattr(harq, name), value, rtol=0, atol=0)

    harq.release_process(first, 0)
    link.schedule.clear_cell(0)
    prepare_harq_for_scheduling(harq, range(2), 6, enabled=True)
    harq.new_process.fill_(-1)
    _schedule_cell(params, link, torch.zeros(2), 0, 0, csi_report=link._test_report)
    commit_harq_schedule(harq, link.schedule, slot=6)
    delayed = 1 - first
    assigned = (link.schedule.served_ues[0] == delayed).any(dim=0).nonzero().flatten().tolist()
    assert assigned == list(masks[delayed])
    assert current_retry_due_slot(harq, delayed, 0) == dates[delayed]
    assert harq.payload_bits[delayed, 0] == before["payload_bits"][delayed, 0]


def test_deferred_retry_leaves_its_ue_new_data_outside_the_original_prbgs() -> None:
    """A UE whose only retry waits can start new data only beside that retry's PRBGs."""
    params, link = _single_position_retries(((1,), (1, 2)), (5, 5))
    harq = link.harq
    harq.new_process[0] = -1
    new_process = int(harq.new_process[1])
    deferred = {name: getattr(harq, name)[1, 0].clone() for name in PROCESS_FIELDS}

    _schedule_cell(params, link, torch.zeros(2), 0, 0, csi_report=link._test_report)
    commit_harq_schedule(harq, link.schedule, slot=5)

    assert new_process > 0
    assert link.schedule.served_ues[0, 0].tolist() == [1, 0, -1]
    assert link.schedule.served_processes[0, 0].tolist() == [new_process, 0, -1]
    assert link.schedule.tbs[0, 0, 0, 0] > 0
    assert int(harq.initial_slot[1, new_process]) == 5
    for name, value in deferred.items():
        torch.testing.assert_close(getattr(harq, name)[1, 0], value, rtol=0, atol=0)


def _pending(
    mode: str = "chase", second: tuple[int, ...] = (0, 1, 2)
) -> tuple[_TestParams, _TestLinkState]:
    params = _params(num_ues=1, n_alloc=4)
    params.harq = HarqParams(mode=mode)
    link = _state(num_ues=1, n_alloc=4)
    for rank in (1, 2):
        _orthogonal_report(link, 0, rank=rank, sinr=30)
    report = link._test_report
    for name in ("reported_precoder", "reported_sinr"):
        value = getattr(report, name)
        value.copy_(value[..., :1, :].expand_as(value).clone())
    harq = link.harq
    for process, allocations in enumerate(((0, 1), second)):
        rank, mcs = process + 1, 0 if process == 1 else 7
        assert params.phy is not None
        coded_tbs = float(params.phy.tbs[mcs, rank - 1, len(allocations) - 1])
        record_transmission(
            harq,
            0,
            process,
            slot=0,
            rank=rank,
            mcs=mcs,
            coded_tbs=coded_tbs,
            payload_bits=coded_tbs,
        )
        harq.num_attempts[0, process] = 1
        harq.retransmission_slots[0, process] = torch.tensor([2, 7, 12, 17])
        harq.allocation_mask[0, process, list(allocations)] = True
        rows = len(allocations) * 12
        harq.sinr_rows[0, process], harq.sinr_cols[0, process] = rows, rank
        harq.sinr_buffer[0, process, :rows, :rank] = 2
    return params, link


def _schedule_pending(
    params: _TestParams, link: _TestLinkState, slot: int, pattern: tuple[str, ...] | None
) -> PriorityResult[_Cell] | None:
    link.schedule.clear_cell(0)
    prepare_harq_for_scheduling(link.harq, range(1), slot, enabled=True)
    result = _schedule_cell(
        params, link, torch.zeros(1, dtype=REAL), 0, 0, csi_report=link._test_report
    )
    commit_harq_schedule(link.harq, link.schedule, slot=slot)
    commit_fixed_schedule(link.harq, link.schedule, slot=slot, retx_delay=4, pattern=pattern)
    return result


def _assigned(link: _TestLinkState, process: int) -> tuple[torch.Tensor, list[int]]:
    hits = (link.schedule.served_ues[0] == 0) & (link.schedule.served_processes[0] == process)
    return hits, hits.any(dim=0).nonzero().flatten().tolist()


@pytest.mark.parametrize("mode", ["chase", "ir"])
@pytest.mark.parametrize("second", [(0, 1, 2), (0, 1), (2,)])
@pytest.mark.parametrize("pattern", [None, tuple("DDDSU")])
def test_retries_are_complete_and_deferred_process_resumes_unchanged(
    mode: str, second: tuple[int, ...], pattern: tuple[str, ...] | None
) -> None:
    """An overlapping process waits intact and can be combined after its later retry.

    Args:
        mode: Chase or incremental-redundancy combining mode.
        second: Original PRBG indices of the second process.
        pattern: TDD frame or ``None`` for FDD timing.
    """
    params, link = _pending(mode, second)
    harq = link.harq
    saved = {
        name: getattr(harq, name).clone()
        for name in (
            "num_attempts",
            "allocation_mask",
            "rank",
            "mcs",
            "coded_tbs",
            "payload_bits",
            "sinr_buffer",
            "sinr_rows",
            "sinr_cols",
            "initial_slot",
            "process_occupied",
        )
    }
    original_dates = harq.retransmission_slots.clone()
    overlaps = bool({0, 1}.intersection(second))
    _schedule_pending(params, link, 2, pattern)
    for process, expected in ((0, [0, 1]), (1, [] if overlaps else list(second))):
        hits, indices = _assigned(link, process)
        assert indices == expected
        for name in ("rank", "mcs", "tbs"):
            retained = saved["coded_tbs" if name == "tbs" else name][0, process]
            assert bool((getattr(link.schedule, name)[0, 0][hits] == retained).all())
    assert not bool((link.schedule.served_ues[..., 3] >= 0).any())
    for name, value in saved.items():
        torch.testing.assert_close(getattr(harq, name), value, rtol=0, atol=0)
    if not overlaps:
        return
    torch.testing.assert_close(harq.retransmission_slots[0, 1], original_dates[0, 1])

    harq.release_process(0, 0)
    slot = 5 if pattern else 3
    _schedule_pending(params, link, slot, pattern)
    hits, indices = _assigned(link, 1)
    assert indices == list(second)
    for name in ("rank", "mcs", "tbs"):
        retained = saved["coded_tbs" if name == "tbs" else name][0, 1]
        assert bool((getattr(link.schedule, name)[0, 0][hits] == retained).all())
    rows = len(second) * 12
    stored = harq.sinr_buffer[0, 1, :rows, :2]
    assert params.phy is not None
    combined, _, _ = harq_model_from_params(params.harq).combine(
        torch.ones_like(stored),
        stored,
        mcs_ue=0,
        n_attempts=1,
        mcs_table=params.phy.mcs_table,
        harq_retr=True,
    )
    assert combined.shape == (rows, 2 if mode == "chase" else 4)
    outcome = HarqStepInput(
        0,
        1,
        1,
        1,
        combined,
        slot,
        float(harq.payload_bits[0, 1]),
        list(second),
        2,
        0,
        float(harq.coded_tbs[0, 1]),
    )
    step_harq(harq, [outcome], retx_delay=4, max_retrans=4, pattern=pattern)
    assert int(harq.num_attempts[0, 1]) == 2
    next_due = 10 if pattern else 7
    assert current_retry_due_slot(harq, 0, 1) == next_due
    prepare_harq_for_scheduling(harq, range(1), slot + 1, enabled=True)
    assert harq.due_processes[0].tolist() == [-1, -1]
    prepare_harq_for_scheduling(harq, range(1), next_due, enabled=True)
    assert harq.due_processes[0].tolist() == [1, -1]


def test_oldest_overlapping_process_wins_even_when_its_id_is_larger() -> None:
    """Retry age determines which complete process is placed first."""
    params, link = _pending()
    link.harq.retransmission_slots[0, 1, 0] = 1
    _schedule_pending(params, link, 2, None)
    assert _assigned(link, 0)[1] == []
    assert _assigned(link, 1)[1] == [0, 1, 2]


@pytest.mark.parametrize("indices", [(2,), (0, 1, 3)])
def test_commit_rejects_incomplete_or_moved_retry_without_mutating_harq(
    indices: tuple[int] | tuple[int, int, int],
) -> None:
    """Equal TB values cannot make a shortened or moved fixed-grid retry valid.

    Args:
        indices: Incorrect PRBG mask with fewer or different resources.
    """
    _, link = _pending()
    harq = link.harq
    before = {name: value.clone() for name, value in vars(harq).items() if torch.is_tensor(value)}
    for allocation in indices:
        link.schedule.served_ues[0, 0, allocation] = 0
        link.schedule.served_processes[0, 0, allocation] = 1
        for name in ("rank", "mcs", "tbs"):
            retained = getattr(harq, "coded_tbs" if name == "tbs" else name)[0, 1]
            getattr(link.schedule, name)[0, 0, 0, allocation] = retained
    with pytest.raises(ValueError, match="complete original allocation"):
        commit_harq_schedule(harq, link.schedule, slot=2)
    for name, value in before.items():
        torch.testing.assert_close(getattr(harq, name), value, rtol=0, atol=0)


def test_excess_due_processes_remain_pending_and_use_only_the_next_retry_date() -> None:
    """Overdue retries stay ordered, while future dates do not duplicate an attempt."""
    _, link = _pending()
    harq = link.harq
    harq.process_occupied[0, 2] = True
    harq.num_attempts[0, :3] = torch.tensor([2, 1, 1])
    harq.retransmission_slots[0, 0] = torch.tensor([1, 9, 13, 17])
    harq.retransmission_slots[0, 1] = torch.tensor([0, 4, 8, 12])
    harq.retransmission_slots[0, 2] = torch.tensor([2, 6, 10, 14])
    harq.process_occupied[0, 3] = True
    harq.num_attempts[0, 3] = 1
    harq.retransmission_slots[0, 3] = torch.tensor([3, 7, 11, 15])
    saved = harq.retransmission_slots.clone()
    prepare_harq_for_scheduling(harq, range(1), 4, enabled=True)
    assert harq.due_processes[0].tolist() == [1, 2]
    assert int(harq.new_process[0]) == -1
    commit_fixed_schedule(harq, link.schedule, slot=4, retx_delay=4, pattern=None)
    torch.testing.assert_close(harq.retransmission_slots, saved)
    assert harq.num_attempts[0].tolist() == [2, 1, 1, 1]
    harq.release_process(0, 1)
    prepare_harq_for_scheduling(harq, range(1), 5, enabled=True)
    assert harq.due_processes[0].tolist() == [2, 3]

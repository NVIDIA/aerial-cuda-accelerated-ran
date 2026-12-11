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

"""HARQ process order is separate from the retained TDS UE order."""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import pytest
import torch

from aerial_sls.harq.history import (
    HarqAllocationHistory,
    HarqAllocationHistoryStore,
    OriginalHarqAllocation,
)
from aerial_sls.harq.transmission import HarqTransmissionId
from aerial_sls.scheduler.baseline.harq import order_harq_processes, restore_harq_allocations
from aerial_sls.scheduler.baseline.limits import LayerLimits
from aerial_sls.state import HarqState


def _harq() -> HarqState:
    counts = {(0, 0): 4, (1, 0): 2, (1, 2): 1, (2, 0): 3, (2, 1): 2, (3, 0): 5}
    history = HarqAllocationHistoryStore()
    history.record(
        *(
            HarqAllocationHistory(
                HarqTransmissionId(*key, 0),
                tuple(OriginalHarqAllocation(4, ()) for _ in range(count)),
            )
            for key, count in counts.items()
        )
    )
    return cast(
        HarqState,
        SimpleNamespace(
            due_processes=torch.tensor([[0, -1], [2, 0], [0, 1], [0, -1]]),
            process_occupied=torch.ones(4, 3, dtype=torch.bool),
            initial_slot=torch.zeros(4, 3, dtype=torch.long),
            rank=torch.ones(4, 3, dtype=torch.long),
            num_attempts=torch.ones(4, 3, dtype=torch.long),
            retransmission_slots=torch.full((4, 3, 4), 10, dtype=torch.long),
            allocation_history=history,
        ),
    )


def test_equal_ue_due_dates_use_due_count_then_tds_order_without_splitting_retries() -> None:
    harq = _harq()
    ues = torch.tensor([0, 1, 2])
    due_before = harq.due_processes.clone()

    candidates = order_harq_processes(ues, harq)

    assert [
        (c.transmission.identity.ue_id, c.transmission.identity.process_id) for c in candidates
    ] == [
        (1, 0),
        (1, 2),
        (2, 0),
        (2, 1),
        (0, 0),
    ]
    assert [c.queue_index for c in candidates] == [1, 1, 2, 2, 0]
    assert ues.tolist() == [0, 1, 2]
    assert torch.equal(harq.due_processes, due_before)
    assert order_harq_processes(ues, harq) == candidates


def test_older_retry_precedes_higher_due_and_allocation_counts() -> None:
    harq = _harq()
    harq.retransmission_slots[0, 0, 0] = 9
    ues = torch.tensor([1, 2, 3, 0])

    candidates = order_harq_processes(ues, harq)

    assert [
        (c.transmission.identity.ue_id, c.transmission.identity.process_id) for c in candidates
    ] == [(0, 0), (1, 0), (1, 2), (2, 0), (2, 1), (3, 0)]
    assert candidates[0].queue_index == 3


def test_order_uses_current_retry_date_instead_of_previous_attempt_date() -> None:
    harq = _harq()
    harq.num_attempts[1, 0] = 2
    harq.retransmission_slots[1, 0, :2] = torch.tensor([1, 11])
    harq.retransmission_slots[1, 2, 0] = 12

    candidates = order_harq_processes(torch.tensor([0, 1]), harq)

    assert [
        (c.transmission.identity.ue_id, c.transmission.identity.process_id) for c in candidates
    ] == [(0, 0), (1, 0), (1, 2)]


@pytest.mark.parametrize("ue_order", [[0, 1], [1, 0]])
def test_ue_grouping_restores_two_retries_without_an_intervening_ue(ue_order: list[int]) -> None:
    harq = _harq()
    harq.due_processes.fill_(-1)
    harq.due_processes[0] = torch.tensor([0, 1])
    harq.due_processes[1, 0] = 0
    harq.allocation_history = HarqAllocationHistoryStore()
    for ue, process, date in [(0, 0, 5), (0, 1, 9), (1, 0, 7)]:
        harq.retransmission_slots[ue, process, 0] = date
        harq.allocation_history.record(
            HarqAllocationHistory(
                HarqTransmissionId(ue, process, 0), (OriginalHarqAllocation(8, ()),)
            )
        )

    candidates = order_harq_processes(torch.tensor(ue_order), harq)
    layout = restore_harq_allocations(
        candidates,
        max_rbs_scheduled=80,
        allocation_size_rbs=8,
        layer_limits=LayerLimits(2, 16, 64),
    )

    assert [
        (c.transmission.identity.ue_id, c.transmission.identity.process_id) for c in candidates
    ] == [(0, 0), (0, 1), (1, 0)]
    assert [c.queue_index for c in candidates] == [
        ue_order.index(0),
        ue_order.index(0),
        ue_order.index(1),
    ]
    assert [(group.prb_start, group.prb_length) for group in layout.groups] == [
        (0, 8),
        (8, 8),
        (16, 8),
    ]
    assert layout.occupied_prbs == 24
    assert layout.deferred_harq == ()


def test_equal_date_allocation_counts_cannot_split_a_ues_restored_ranges() -> None:
    harq = _harq()
    layout = restore_harq_allocations(
        order_harq_processes(torch.tensor([0, 1, 2]), harq),
        max_rbs_scheduled=80,
        allocation_size_rbs=4,
        layer_limits=LayerLimits(2, 16, 64),
    )

    assert layout.occupied_prbs == 48
    assert layout.deferred_harq == ()
    for ue in (0, 1, 2):
        groups = [group for group in layout.groups if group.members[0].ue_id == ue]
        assert groups[-1].prb_start + groups[-1].prb_length - groups[0].prb_start == sum(
            group.prb_length for group in groups
        )


def test_process_date_precedes_allocation_count_within_a_ue() -> None:
    harq = _harq()
    harq.retransmission_slots[1, 2, 0] = 9

    candidates = order_harq_processes(torch.tensor([1]), harq)

    assert [c.transmission.identity.process_id for c in candidates] == [2, 0]


def test_equal_process_dates_prefer_allocation_count_within_a_ue() -> None:
    harq = _harq()
    assert harq.allocation_history is not None
    harq.allocation_history.release(HarqTransmissionId(1, 2, 0))
    harq.allocation_history.record(
        HarqAllocationHistory(
            HarqTransmissionId(1, 2, 0), tuple(OriginalHarqAllocation(4, ()) for _ in range(3))
        )
    )

    candidates = order_harq_processes(torch.tensor([1]), harq)

    assert [c.transmission.identity.process_id for c in candidates] == [2, 0]


def test_equal_dates_and_counts_retain_tds_order_then_process_id() -> None:
    harq = _harq()
    harq.due_processes[2] = torch.tensor([1, 0])
    harq.allocation_history = HarqAllocationHistoryStore()
    harq.allocation_history.record(
        *(
            HarqAllocationHistory(
                HarqTransmissionId(ue, process, 0),
                (OriginalHarqAllocation(4, ()),),
            )
            for ue in (1, 2)
            for process in harq.due_processes[ue].tolist()
        )
    )

    candidates = order_harq_processes(torch.tensor([2, 1]), harq)

    assert [
        (c.transmission.identity.ue_id, c.transmission.identity.process_id) for c in candidates
    ] == [(2, 0), (2, 1), (1, 0), (1, 2)]


@pytest.mark.parametrize(
    "problem",
    ["missing_history", "duplicate_process", "unoccupied", "stale_history", "missing_date"],
)
def test_invalid_due_processes_fail_before_layout(problem: str) -> None:
    harq = _harq()
    if problem == "missing_history":
        assert harq.allocation_history is not None
        harq.allocation_history.release(HarqTransmissionId(0, 0, 0))
    elif problem == "duplicate_process":
        harq.due_processes[0] = 0
    elif problem == "stale_history":
        harq.initial_slot[0, 0] = 4
    elif problem == "missing_date":
        harq.retransmission_slots[0, 0] = -1
    else:
        harq.process_occupied[0, 0] = False
    with pytest.raises(ValueError, match="UE 0"):
        order_harq_processes(torch.tensor([0]), harq)


def test_restoration_reads_rank_from_shared_process_state() -> None:
    harq = _harq()
    harq.rank[0, 0] = 2

    candidates = order_harq_processes(torch.tensor([0]), harq)

    assert candidates[0].rank == 2
    assert set(vars(candidates[0].transmission)) == {"identity", "allocations"}

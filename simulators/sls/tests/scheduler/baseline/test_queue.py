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

"""Baseline scheduler rows must match `queue_order`.

`rolling_pf` keeps global UE indexing; `eligible_ue_info` retains all eligible
UEs, including those excluded by the candidate limit.
"""

from __future__ import annotations

from dataclasses import fields

import pytest
import torch

from aerial_sls.scheduler import BaselinePfScheduler
from aerial_sls.scheduler.baseline.groups import FrequencyLayout
from aerial_sls.scheduler.baseline.queue import align_to_queue
from aerial_sls.scheduler.baseline.rank_evaluation import RankEstimates
from aerial_sls.scheduler.baseline.scheduler import TimeDomainSchedOutput
from aerial_sls.scheduler.metadata import SchedulerDecisionHistory
from aerial_sls.scheduler.model import CellScheduleContext, PriorityResult, SchedulerModel

from .test_phase1 import _context, _params

COMPLEX = torch.complex64
REAL = torch.float32

_CAPACITY = 16


def _result(
    ue_ids: list[int],
    priorities: list[float],
    is_harq: list[bool] | None = None,
    max_total_ues: int | None = _CAPACITY,
) -> PriorityResult[TimeDomainSchedOutput]:
    """A ranking over the given UEs, with the accumulator kept full length."""
    users = max(ue_ids) + 1
    values = torch.arange(len(ue_ids) * 2 * 3, dtype=REAL).reshape(len(ue_ids), 2, 3)

    estimates = RankEstimates(
        effective_channel=values[:, 0, :, None, None, None].to(COMPLEX).expand(-1, -1, 16, 4, 2),
        sinr=values[..., None, None].expand(-1, -1, -1, 16, 2),
        mcs=values.to(torch.long),
        tbs=values * 100,
    )
    harq_mask = torch.tensor(is_harq if is_harq is not None else [False] * len(ue_ids))

    return PriorityResult(
        ue_ids=torch.tensor(ue_ids),
        priorities=torch.tensor(priorities, dtype=REAL),
        is_harq=harq_mask,
        rolling_pf=torch.arange(users, dtype=REAL),  # indexed by UE id, not position
        policy_state=TimeDomainSchedOutput(estimates, harq_mask.to(torch.long) + 1),
        max_total_ues=max_total_ues,
        buffer_bits=torch.tensor(priorities, dtype=REAL) * 10,
    )


def _queue(result: PriorityResult[TimeDomainSchedOutput]) -> list[int]:
    """Apply the template's ordering to a result and return the queue."""
    order = SchedulerModel.priority_order(
        result.priorities, result.max_total_ues, is_harq=result.is_harq
    )
    queue = result.ue_ids[order].tolist()
    result.align_queue(order)
    align_to_queue(result.policy_state, order)
    return queue


def test_the_queue_holds_at_most_the_capacity() -> None:
    result = _result(list(range(20)), [float(20 - ue) for ue in range(20)])

    queue = _queue(result)

    assert len(queue) == _CAPACITY
    assert queue == list(range(_CAPACITY))


def test_a_queue_shorter_than_the_capacity_is_left_short() -> None:
    """Fewer eligible UEs than the slot could carry is the ordinary case."""
    result = _result([4, 7, 1], [1.0, 3.0, 2.0])

    assert _queue(result) == [7, 1, 4]


def test_every_array_describes_the_queue_element_for_element() -> None:
    """The invariant a phase walking the queue depends on."""
    result = _result([4, 7, 1], [1.0, 3.0, 2.0], max_total_ues=2)
    buffers = {4: 10.0, 7: 30.0, 1: 20.0}
    estimates = result.policy_state.rank_estimates

    queue = _queue(result)

    assert result.ue_ids.tolist() == queue
    assert queue == [7, 1]
    assert result.priorities.tolist() == [3.0, 2.0]
    assert result.buffer_bits is not None
    assert result.buffer_bits.tolist() == [buffers[ue] for ue in queue]
    assert result.is_harq.tolist() == [False] * 2

    for field in fields(RankEstimates):
        torch.testing.assert_close(
            getattr(result.policy_state.rank_estimates, field.name),
            getattr(estimates, field.name)[[1, 2]],
        )

    assert result.policy_state.harq_status.tolist() == [1, 1]


def test_retransmissions_stay_above_new_data_after_the_alignment() -> None:
    """Alignment preserves retransmission precedence and PF order within each class."""
    result = _result([0, 1, 2, 3], [9.0, 1.0, 8.0, 2.0], is_harq=[False, True, False, True])

    queue = _queue(result)

    assert queue == [3, 1, 0, 2], "HARQ UEs first, then new data"
    assert result.is_harq.tolist() == [True, True, False, False]
    assert result.policy_state.harq_status.tolist() == [2, 2, 1, 1]

    # Within each class the ranking's own order survives.
    assert result.priorities.tolist() == [2.0, 1.0, 9.0, 8.0]


def test_the_default_cap_retains_every_due_retransmission() -> None:
    result = _result(
        list(range(18)),
        [1.0] * 16 + [1.01, 1_000_000.0],
        is_harq=[True] * 17 + [False],
    )

    assert _queue(result) == [16, *range(16)]


def test_the_accumulator_is_left_alone_because_it_is_keyed_by_ue_id() -> None:
    """Gathering `rolling_pf` would credit delivered bytes to the wrong UE."""
    result = _result([5, 2], [1.0, 2.0])
    before = result.rolling_pf.clone()

    _queue(result)

    assert torch.equal(result.rolling_pf, before)
    assert result.rolling_pf.shape[0] > result.ue_ids.shape[0]


class _RankingOnlyPolicy(BaselinePfScheduler):
    """Isolate baseline scheduler queue handling from frequency resource allocation."""

    def init_mu_groups(
        self,
        context: CellScheduleContext,
        result: PriorityResult[TimeDomainSchedOutput],
        ordered_ues: list[int],
    ) -> FrequencyLayout:
        assert ordered_ues == result.ue_ids.tolist() == list(result.queue_order)
        return FrequencyLayout((), context.params.max_rbs_scheduled)


def test_harq_order_survives_a_large_pf_priority_from_a_starved_ue() -> None:
    context = _context(_params(max_total_ues=1))
    context.link.traffic.active_mask[:] = False
    context.link.traffic.active_mask[:3] = True
    context.link.harq.due_processes[:2, 0] = 0
    context.link.pf_average_tbs[:3] = torch.tensor([5504.0, 5450.0, 0.001], dtype=REAL)

    before = BaselinePfScheduler().compute_priorities(context)
    assert before is not None
    assert before.priorities[1] > before.priorities[0]
    assert before.priorities[2] > 1_000_000

    returned = _RankingOnlyPolicy().schedule_cell(context)

    assert returned is not None
    assert returned.queue_order == (1, 0)
    assert returned.ue_ids.tolist() == [1, 0]
    torch.testing.assert_close(returned.priorities, before.priorities[[1, 0]])


@pytest.mark.parametrize("traffic_model", [0, 1])
def test_history_preserves_eligible_ues_excluded_by_the_cap(traffic_model: int) -> None:
    context = _context(_params(max_total_ues=1))
    context.params.traffic_model = traffic_model
    context.link.traffic.active_mask[:] = False
    context.link.traffic.active_mask[[2, 7]] = True
    context.link.traffic.file_size_remaining[[2, 7]] = torch.tensor([100.0, 200.0], dtype=REAL)
    context.link.pf_average_tbs[[2, 7]] = torch.tensor([1.0, 10.0], dtype=REAL)
    context.link.harq.due_processes[2, 0] = 0

    before = BaselinePfScheduler().compute_priorities(context)
    history = SchedulerDecisionHistory.allocate(
        num_ues=context.params.num_ues,
        num_transport_blocks=context.params.max_tb_rank,
        num_allocations=context.params.num_prbgs,
        num_slots=1,
    )

    returned = _RankingOnlyPolicy().schedule_cell(context)
    assert returned is not None
    assert returned.queue_order == (2,)
    assert returned.ue_ids.tolist() == [2]

    assert returned.buffer_bits is not None
    returned.buffer_bits.zero_()
    history.record_slot(0, [returned], context.link)

    assert history.eligible[:, 0].nonzero(as_tuple=True)[0].tolist() == [2, 7]
    assert before is not None
    torch.testing.assert_close(history.priority[[2, 7], 0], before.priorities.to(torch.float32))
    assert history.harq_pending[[2, 7], 0].tolist() == [True, False]
    assert history.queue_position[[2, 7], 0].tolist() == [0, -1]

    if traffic_model:
        assert history.buffer_bits[[2, 7], 0].tolist() == [100.0, 200.0]
    else:
        assert bool(torch.isinf(history.buffer_bits[[2, 7], 0]).all())

    assert torch.isnan(history.priority[0, 0])
    assert not bool(history.harq_pending[0, 0])
    assert history.buffer_bits[0, 0] == 0


@pytest.mark.parametrize("traffic_model", [0, 1])
def test_the_template_aligns_the_arrays_it_hands_to_the_phases(traffic_model: int) -> None:
    """Through `schedule_cell`, so the queue and the arrays cannot drift apart."""
    context = _context(_params(max_total_ues=3))
    context.params.traffic_model = traffic_model
    link = context.link

    eligible = [2, 4, 7, 9, 11]
    link.traffic.active_mask[:] = False
    link.traffic.active_mask[eligible] = True
    link.traffic.file_size_remaining[:] = torch.arange(context.params.num_ues, dtype=REAL) * 100
    link.pf_average_tbs[eligible] = torch.tensor([2.0, 4.0, 3.0, 1.0, 5.0], dtype=REAL)
    link.harq.due_processes[4, 0] = 0
    link.harq.due_processes[9, :2] = torch.tensor([0, 1])

    before = BaselinePfScheduler().compute_priorities(context)
    history = link.pf_average_tbs.clone()

    returned = _RankingOnlyPolicy().schedule_cell(context)

    assert before is not None
    assert before.ue_ids.tolist() == eligible
    assert returned is not None
    assert returned.queue_order == (9, 4, 2)
    assert returned.ue_ids.tolist() == [9, 4, 2]
    torch.testing.assert_close(returned.priorities, before.priorities[[3, 1, 0]])
    assert returned.is_harq.tolist() == [True, True, False]
    assert returned.policy_state.harq_status.tolist() == [3, 2, 1]

    for field in fields(RankEstimates):
        torch.testing.assert_close(
            getattr(returned.policy_state.rank_estimates, field.name),
            getattr(before.policy_state.rank_estimates, field.name)[[3, 1, 0]],
        )

    if traffic_model:
        assert returned.buffer_bits is not None
        assert returned.buffer_bits.tolist() == [900.0, 400.0, 200.0]
    else:
        assert returned.buffer_bits is not None
        assert returned.buffer_bits.shape == (3,)
        assert bool(torch.isinf(returned.buffer_bits).all())

    assert returned.rolling_pf is link.pf_average_tbs
    torch.testing.assert_close(link.pf_average_tbs, history)

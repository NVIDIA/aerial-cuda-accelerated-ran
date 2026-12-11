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

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, cast

import pytest
import torch

from aerial_sls.feedback.process import CsiSource, SchedulerFeedback
from aerial_sls.link_adaptation import ILLA
from aerial_sls.scheduler.model import (
    CellScheduleContext,
    PriorityResult,
    ScheduledGroup,
    SchedulerModel,
)

from .test_scheduler import _params, _state, _TestLinkState

COMPLEX = torch.complex64
REAL = torch.float32


@dataclass
class _PolicyState:
    calls: list[str]


class _RecordingScheduler(SchedulerModel[_PolicyState, tuple[int, ...], Iterable[ScheduledGroup]]):
    def compute_priorities(self, context: CellScheduleContext) -> PriorityResult[_PolicyState]:
        state = _PolicyState(["compute"])
        return PriorityResult(
            ue_ids=torch.tensor([4, 2, 3]),
            priorities=torch.tensor([1.0, 3.0, 2.0], dtype=REAL),
            is_harq=torch.tensor([False, False, True]),
            rolling_pf=context.link.pf_average_tbs.clone(),
            policy_state=state,
        )

    def init_mu_groups(
        self,
        context: CellScheduleContext,
        result: PriorityResult[_PolicyState],
        ordered_ues: list[int],
    ) -> tuple[int, ...]:
        result.policy_state.calls.append("init")
        assert ordered_ues == [3, 2, 4]
        return (0,)

    def pair_mu_layers(
        self,
        context: CellScheduleContext,
        result: PriorityResult[_PolicyState],
        ordered_ues: list[int],
        group_source: tuple[int, ...],
    ) -> Iterable[ScheduledGroup]:
        result.policy_state.calls.append("pair")
        assert group_source == (0,)
        return ()

    def finalize_cell(
        self,
        context: CellScheduleContext,
        result: PriorityResult[_PolicyState],
        paired: Iterable[ScheduledGroup],
    ) -> None:
        result.policy_state.calls.append("finalize")


class _RejectingScheduler(_RecordingScheduler):
    def validate_policy(self, context: CellScheduleContext) -> None:
        raise NotImplementedError("unsupported policy inputs")


class _AdaptingScheduler(_RecordingScheduler):
    def compute_priorities(self, context: CellScheduleContext) -> PriorityResult[_PolicyState]:
        return PriorityResult(
            ue_ids=torch.tensor([0]),
            priorities=torch.tensor([1.0], dtype=REAL),
            is_harq=torch.tensor([False]),
            rolling_pf=torch.zeros_like(context.link.pf_average_tbs),
            policy_state=_PolicyState([]),
        )

    def init_mu_groups(
        self,
        context: CellScheduleContext,
        result: PriorityResult[_PolicyState],
        ordered_ues: list[int],
    ) -> tuple[int, int]:
        assert ordered_ues == [0]
        return (0, 1)

    def pair_mu_layers(
        self,
        context: CellScheduleContext,
        result: PriorityResult[_PolicyState],
        ordered_ues: list[int],
        group_source: tuple[int, ...],
    ) -> Iterable[ScheduledGroup]:
        def group(allocation: int, scheduled_tbs: float) -> ScheduledGroup:
            return ScheduledGroup(
                allocation=allocation,
                precoder=torch.ones(
                    context.link.tx_precoder.shape[1],
                    1,
                    dtype=COMPLEX,
                    device=context.link.tx_precoder.device,
                ),
                served_ues=(0,),
                served_processes=(0,),
                ranks=(1,),
                tb_counts=(1,),
                mcs=(2.0,),
                scheduled_tbs=(scheduled_tbs,),
            )

        yield group(group_source[0], 4.0)
        assert torch.equal(result.rolling_pf, torch.tensor([4.0], dtype=REAL))
        yield group(group_source[1], 6.0)

    def link_adaptation(
        self,
        context: CellScheduleContext,
        result: PriorityResult[_PolicyState],
        groups: Iterable[ScheduledGroup],
    ) -> None:
        raise AssertionError("paired groups must not pass through a scheduler link-adaptation hook")


class _TestContext(CellScheduleContext):
    link: _TestLinkState


def _context(*, num_ues: int = 5, n_alloc: int = 1) -> _TestContext:
    params = _params(num_ues=num_ues, n_alloc=n_alloc)
    link = _state(num_ues=num_ues, n_alloc=n_alloc)
    return _TestContext(
        params=params,
        link=link,
        serving_cell_ues=torch.zeros(num_ues, dtype=REAL),
        cell=0,
        num_valid_slots=0,
        feedback=SchedulerFeedback({cast(CsiSource, params.dl_report_source): link._test_report}),
        illa=ILLA(),
    )


def test_scheduler_model_is_abstract() -> None:
    with pytest.raises(TypeError):
        SchedulerModel()  # ty: ignore[abstract-class-instantiation]  # Verify ABC enforcement.


def test_template_method_fixes_phase_order() -> None:
    scheduler = _RecordingScheduler()
    result = scheduler.schedule_cell(_context())
    assert result is not None
    assert result.policy_state.calls == ["compute", "init", "pair", "finalize"]
    assert result.queue_order == (3, 2, 4)
    assert result.buffer_bits is not None
    assert torch.isinf(result.buffer_bits).all()


def test_template_method_snapshots_nfb_buffer_before_finalization() -> None:
    context = _context()
    context.params.traffic_model = 1
    context.link.traffic.file_size_remaining[:] = torch.arange(5, dtype=REAL) * 100

    result = _RecordingScheduler().schedule_cell(context)

    assert result is not None
    assert result.buffer_bits is not None
    assert result.buffer_bits.tolist() == [300.0, 200.0, 400.0]


def test_template_passes_the_original_pairing_output_after_incremental_commits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = _context(num_ues=1, n_alloc=2)
    scheduler = _AdaptingScheduler()
    pair = scheduler.pair_mu_layers
    outputs = []
    finalized = []

    def capture_pairing(*args: Any) -> Iterable[ScheduledGroup]:
        output = pair(*args)
        outputs.append(output)
        return output

    def finalize(
        context: CellScheduleContext,
        result: PriorityResult[_PolicyState],
        paired: Iterable[ScheduledGroup],
    ) -> None:
        assert paired is outputs[0]
        assert list(paired) == []
        assert result.rolling_pf.tolist() == [10.0]
        finalized.append(paired)

    monkeypatch.setattr(scheduler, "pair_mu_layers", capture_pairing)
    monkeypatch.setattr(scheduler, "finalize_cell", finalize)

    scheduler.schedule_cell(context)

    assert len(finalized) == 1
    assert finalized[0] is outputs[0]
    assert context.link.schedule.mcs[0, 0, 0].tolist() == [2, 2]


def test_priority_order_places_every_retransmission_first() -> None:
    scheduler = _RecordingScheduler()
    priorities = torch.tensor([10000.0, -3.0, 5.0, 7.0], dtype=REAL)
    mask = torch.tensor([False, True, False, True])
    before = priorities.clone()

    order = scheduler.priority_order(priorities, None, is_harq=mask)

    assert order.tolist() == [3, 1, 0, 2]
    assert torch.equal(priorities, before)


def test_priority_order_retains_due_retransmissions_beyond_the_candidate_limit() -> None:
    priorities = torch.tensor([100.0, 4.0, 3.0, 2.0, 1.0], dtype=REAL)
    is_harq = torch.tensor([False, True, True, True, False])

    order = SchedulerModel.priority_order(priorities, 2, is_harq=is_harq)

    assert order.tolist() == [1, 2, 3]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "mask,expected",
    [
        ([False] * 5, [0, 4, 2, 1, 3]),
        ([True] * 5, [0, 4, 2, 1, 3]),
        ([False, True, True, True, False], [2, 1, 3, 0, 4]),
    ],
)
def test_priority_order_preserves_close_scores_and_stable_ties(
    dtype: torch.dtype, mask: list[bool], expected: list[int]
) -> None:
    priorities = torch.tensor([1e20, 1.0, 1.01, 1.0, 1e20], dtype=dtype)
    is_harq = torch.tensor(mask)
    ue_ids = torch.tensor([8, 3, 5, 1, 7])

    for capacity in (None, 1, 3, 5):
        retained = None if capacity is None else max(capacity, sum(mask))
        selected = expected if retained is None else expected[:retained]

        order = SchedulerModel.priority_order(priorities, capacity, is_harq=is_harq)

        assert order.tolist() == selected
        assert (
            SchedulerModel.sort_and_trim(ue_ids, priorities, capacity, is_harq=is_harq)
            == ue_ids[selected].tolist()
        )


def test_sort_and_trim_is_descending_stable() -> None:
    scheduler = _RecordingScheduler()
    ue_ids = torch.tensor([8, 3, 5, 1])
    priorities = torch.tensor([2.0, 4.0, 4.0, 1.0], dtype=REAL)
    assert scheduler.sort_and_trim(ue_ids, priorities, 3) == [3, 5, 8]


def test_ce_error_adjust_is_identity_until_tables_exist() -> None:
    scheduler = _RecordingScheduler()
    sinr = torch.tensor([1.0, 2.0], dtype=REAL)
    assert scheduler.ce_error_adjust(sinr, torch.ones_like(sinr), [0]) is sinr


def test_policy_validation_precedes_schedule_reset() -> None:
    context = _context()
    context.link.schedule.served_ues[0, 0, 0] = 99
    with pytest.raises(NotImplementedError, match="unsupported policy inputs"):
        _RejectingScheduler().schedule_cell(context)
    assert int(context.link.schedule.served_ues[0, 0, 0]) == 99

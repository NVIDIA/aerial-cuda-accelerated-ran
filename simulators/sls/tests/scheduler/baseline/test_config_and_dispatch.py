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

"""Baseline scheduler configuration, factory dispatch, and remaining scheduling boundary."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from aerial_sls.harq import prepare_harq_for_scheduling
from aerial_sls.loader import load_blocks
from aerial_sls.scheduler import BaselinePfScheduler, Scheduler
from aerial_sls.scheduler.baseline.groups import FrequencyLayout
from aerial_sls.scheduler.baseline.pairing import AllocationSearch
from aerial_sls.scheduler.baseline.scheduler import (
    FrequencySearchState,
    TimeDomainSchedOutput,
    _evaluation_inputs,
)
from aerial_sls.scheduler.config import SCHEDULER_ALGORITHMS
from aerial_sls.scheduler.factory import scheduler_model_from_params
from aerial_sls.scheduler.greedy.model import GreedyPfScheduler
from aerial_sls.scheduler.model import CellScheduleContext, PriorityResult
from aerial_sls.sim_params import SimParams

from ..test_scheduler import _rank1_all_allocations
from ..test_scheduler_model import _context
from .test_writeback import _prepared


def test_factory_dispatches_baseline_and_leaves_greedy_on_greedy() -> None:
    blocks, _, _ = load_blocks(Path(__file__).parents[3] / "params.toml")
    default = Scheduler()
    assert blocks["scheduler"] == default
    assert default.algorithm == "greedy"
    assert default.max_total_ues == 16
    assert Scheduler(algorithm="baseline").parameters.rzf_regularization == pytest.approx(0.01)
    assert set(SCHEDULER_ALGORITHMS) == {"greedy", "baseline"}
    fields = {field.name for field in dataclasses.fields(Scheduler)}
    assert "algorithm" in fields
    assert "rat" not in fields
    baseline = scheduler_model_from_params(
        cast(SimParams, SimpleNamespace(scheduler=Scheduler(algorithm="baseline")))
    )
    greedy = scheduler_model_from_params(
        cast(SimParams, SimpleNamespace(scheduler=blocks["scheduler"]))
    )

    assert isinstance(baseline, BaselinePfScheduler)
    assert isinstance(greedy, GreedyPfScheduler)
    assert not isinstance(greedy, BaselinePfScheduler)
    baseline_context = _prepared()[0]
    greedy_context = _context(num_ues=1)
    _rank1_all_allocations(greedy_context.link, 0, sinr=30.0, basis=0)
    for model, context in ((baseline, baseline_context), (greedy, greedy_context)):
        prepare_harq_for_scheduling(
            context.link.harq, range(context.params.num_ues), 1, enabled=True
        )
        result = model.schedule_cell(context)
        assert result is not None
        assert bool((context.link.schedule.served_ues >= 0).any())
        assert bool((context.link.schedule.tbs > 0).any())


def test_baseline_refuses_a_cell_carrying_only_one_feedback_source() -> None:
    """RAT 0's single-source context is not schedulable by RAT 1.

    Phase 1 combines the UE's CQI with the gNB's own sounding, so a context
    holding one of them is rejected before any phase runs.
    """
    context = _context()
    context.params.scheduler = Scheduler(algorithm="baseline")
    with pytest.raises(ValueError, match="needs a 'srs' feedback process"):
        BaselinePfScheduler().schedule_cell(context)


def test_direct_baseline_call_rejects_a_resolved_greedy_configuration() -> None:
    context = _context()
    context.params.scheduler = Scheduler()

    with pytest.raises(TypeError, match="requires resolved baseline scheduler parameters"):
        BaselinePfScheduler().schedule_cell(context)


def test_baseline_passes_an_empty_su_layout_through() -> None:
    context, result = _prepared()
    layout = FrequencyLayout((), max_rbs_scheduled=272)
    scheduler = BaselinePfScheduler()
    assert result is not None
    paired = scheduler.pair_mu_layers(context, result, [], layout)

    assert list(paired) == []
    assert paired.evaluation.layout == layout
    assert set(vars(result.policy_state)) == {"rank_estimates", "harq_status"}
    scheduler.finalize_cell(context, result, paired)
    assert context.link.schedule.frequency_instances is not None
    assert context.link.schedule.frequency_instances[0] == []


def test_pairing_override_can_finalize_without_mutating_time_domain_output() -> None:
    context, _ = _prepared()
    context.link.harq.new_process[0] = 3

    class AlternatePairing(BaselinePfScheduler):
        def pair_mu_layers(
            self,
            context: CellScheduleContext,
            result: PriorityResult[TimeDomainSchedOutput],
            ordered_ues: list[int],
            group_source: FrequencyLayout,
        ) -> FrequencySearchState:
            search = AllocationSearch(
                result.policy_state.rank_estimates,
                ce_error_adjust=self.ce_error_adjust,
                **_evaluation_inputs(context, result),
            )
            return FrequencySearchState(search, search.evaluate_layout(group_source))

    result = AlternatePairing().schedule_cell(context)

    assert result is not None
    assert set(vars(result.policy_state)) == {"rank_estimates", "harq_status"}
    schedule = context.link.schedule
    assert schedule.served_ues[0, 0, 0] == 0
    assert schedule.served_processes[0, 0, 0] == 3
    assert schedule.payload_bits is not None
    assert schedule.payload_bits[0, 0, 0, 0] == 123
    assert result.buffer_bits is not None
    assert result.buffer_bits.tolist() == [0.0]
    assert context.link.traffic.file_size_remaining[0] == 0

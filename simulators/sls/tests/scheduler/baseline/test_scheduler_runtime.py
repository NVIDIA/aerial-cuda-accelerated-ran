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

"""Baseline scheduler finalization, slot completion, and retry scheduling."""

from __future__ import annotations

import re
from dataclasses import replace
from types import SimpleNamespace
from typing import cast

import pytest
import torch

from aerial_sls.harq.dynamic import commit_dynamic_schedule
from aerial_sls.harq.history import HarqAllocationHistory
from aerial_sls.harq.mac import commit_harq_schedule, prepare_harq_for_scheduling, step_harq
from aerial_sls.harq.protocol import HarqStepInput
from aerial_sls.link_adaptation import LinkAdaptationModel
from aerial_sls.scheduler.baseline.frequency_evaluation import FrequencyLayoutEvaluation
from aerial_sls.scheduler.baseline.groups import AllocationMember, FrequencyLayout
from aerial_sls.scheduler.baseline.pairing import AllocationSearch
from aerial_sls.scheduler.baseline.scheduler import (
    BaselinePfScheduler,
    FrequencySearchState,
    TimeDomainSchedOutput,
)
from aerial_sls.scheduler.model import CellScheduleContext, PriorityResult
from aerial_sls.sim import _slot_schedule
from aerial_sls.sim_params import SimParams
from aerial_sls.state import LinkState
from aerial_sls.traffic import ArrivalSchedule, FileArrival, detect_active_ues

from .test_harq_layout import _transmission
from .test_pairing import _finalization_fixture, _pairing_fixture, _retain
from .test_phase1 import _context, _params
from .test_pruning import _group
from .test_run_comparison import _controlled_rates
from .test_writeback import (
    _assert_writeback_unchanged,
    _populate_previous_schedule,
    _writeback_snapshot,
)

REAL = torch.float32


def _runtime_fixture(
    mode: str = "chase",
) -> tuple[
    CellScheduleContext,
    PriorityResult[TimeDomainSchedOutput] | None,
    FrequencyLayoutEvaluation,
    HarqAllocationHistory,
    FrequencySearchState,
]:
    context, result, finalized, original, search, evaluation = _finalization_fixture(mode)
    return context, result, finalized, original, FrequencySearchState(search, evaluation)


def _associate_retained_payloads(
    p: SimParams, link: LinkState, originals: list[HarqAllocationHistory]
) -> None:
    arrivals = ArrivalSchedule(
        tuple(
            FileArrival(
                file_id,
                original.identity.ue_id,
                0.0,
                0,
                int(link.harq.payload_bits[original.identity.ue_id, original.identity.process_id]),
                available_slot=0,
            )
            for file_id, original in enumerate(originals)
        ),
        num_slots=p.num_slots,
    )
    detect_active_ues(link.traffic, p, 0, arrivals)
    for original, arrival in zip(originals, arrivals.events, strict=True):
        assert link.traffic.payload_state is not None
        selected = link.traffic.payload_state.select_payload(arrival.ue_id, arrival.size_bits)
        link.traffic.commit_payload(original.identity, selected)


@pytest.mark.parametrize(
    ("corruption", "error_type", "message"),
    [
        (
            "missing_state",
            TypeError,
            "baseline scheduler finalization requires FrequencySearchState",
        ),
        (
            "bare_groups",
            TypeError,
            "baseline scheduler finalization requires FrequencySearchState",
        ),
        (
            "foreign_search",
            ValueError,
            "layout must be evaluated by this search before pairing or pruning",
        ),
        (
            "foreign_layout",
            ValueError,
            "layout must be evaluated by this search before pairing or pruning",
        ),
    ],
)
def test_finalize_cell_rejects_missing_or_foreign_state_before_writeback(
    corruption: str, error_type: type[Exception], message: str
) -> None:
    context, result, finalized, _, paired = _runtime_fixture()
    assert result is not None
    _populate_previous_schedule(context, result, finalized)
    if corruption == "missing_state":
        paired = None
    elif corruption == "bare_groups":
        paired = list(paired)
    else:
        _, _, estimates, inputs, _, _ = _pairing_fixture()
        other = AllocationSearch(estimates, **inputs)
        if corruption == "foreign_search":
            paired = replace(paired, search=other)
        else:
            paired = replace(paired, evaluation=other.evaluate_layout(paired.evaluation.layout))
    before = _writeback_snapshot(context, result)

    with pytest.raises(error_type, match=f"^{re.escape(message)}$"):
        BaselinePfScheduler().finalize_cell(context, result, paired)  # ty: ignore[invalid-argument-type]  # Exercise corrupt pairing validation.

    _assert_writeback_unchanged(context, result, before)


def test_pairing_output_filter_invalidates_tb_group_indices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context, result, _, _, _, _ = _finalization_fixture()
    state, _, _, _, harq, search = _pairing_fixture()
    layout = replace(state.layout, groups=(_group(0, 8), *state.layout.groups))
    evaluated = search.prune_allocations(search.evaluate_layout(layout), harq=harq)
    assert evaluated.new_tb_evaluations is not None
    assert evaluated.new_tb_evaluations[0].group_indices == (1,)
    monkeypatch.setattr(search, "pair_layout", lambda *args, **kwargs: evaluated)

    assert result is not None
    paired = BaselinePfScheduler()._pair_layout(context, result, layout, search)

    assert paired.evaluation.layout.groups == (state.layout.groups[0],)
    assert paired.evaluation.new_tb_evaluations is None
    finalized = search.finalize_transmissions(paired.evaluation, harq=harq)
    assert finalized.new_tb_evaluations is not None
    assert finalized.new_tb_evaluations[0].group_indices == (0,)
    assert evaluated.new_tb_evaluations[0].group_indices == (1,)


def test_slot_cleanup_preserves_deferred_tb_and_releases_only_transient_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context, result, _, original, _ = _runtime_fixture()
    p, link = context.params, context.link
    p.simulation_mode, p.tdd_pattern = 3, cast(str, tuple("DDDSU"))
    deferred = replace(original, identity=replace(original.identity, ue_id=2))
    _retain(link.harq, deferred, rank=2, coded_tbs=400, payload_bits=300)
    link.harq.process_occupied[2, 0] = True
    link.harq.num_attempts[2, 0] = 1
    link.harq.sinr_buffer[2, 0, :8, :2] = 2
    link.harq.retransmission_slots[[0, 2], 0, 0] = 2
    before_sinr = link.harq.sinr_buffer.clone()
    prepare_harq_for_scheduling(link.harq, range(p.num_ues), 2, enabled=True)
    assert link.harq.new_process[:3].tolist() == [1, 0, 1]
    old = AllocationMember(0, 0, 0, 2, 0, original.identity, 0)
    new = AllocationMember(1, 1, 0, 1, 0)
    _, _, estimates, inputs, harq, _ = _pairing_fixture()
    search = AllocationSearch(estimates, **inputs)
    state = search.evaluate_layout(
        FrequencyLayout((_group(0, 8, old), _group(8, 8, new), _group(16, 16, new)), 48)
    )
    state = _controlled_rates(
        monkeypatch, search, state, ue_id=1, process_id=0, local={8: 200, 16: 100}, combined=180
    )
    link.schedule.served_ues[0, 0, 2] = 2
    scheduler = BaselinePfScheduler()

    assert result is not None
    scheduler.finalize_cell(context, result, FrequencySearchState(search, state))
    commit_harq_schedule(link.harq, link.schedule, slot=2)
    commit_dynamic_schedule(
        link.harq,
        link.schedule,
        slot=2,
        retx_delay=p.harq.retransmission_delay_slots,
        pattern=tuple(p.tdd_pattern),
    )

    assert link.schedule.served_ues[0, 0, :3].tolist() == [0, 1, -1]
    assert not bool(link.schedule.rank[0, :, :, 2:].any())
    assert link.schedule.frequency_instances is not None
    assert all(instance.allocation < 2 for instance in link.schedule.frequency_instances[0])
    assert link.harq.allocation_history is not None
    assert link.harq.allocation_history.get(original.identity) is original
    assert link.harq.allocation_history.get(deferred.identity) is deferred
    assert link.harq.payload_bits[1, 0] == 500
    assert int(link.harq.retransmission_slots[2, 0, 0]) == 2
    assert link.harq.num_attempts[:3, 0].tolist() == [1, 0, 1]
    assert not bool(link.harq.process_occupied[:, 1:].any())
    assert bool((link.harq.due_processes == -1).all())
    assert bool((link.harq.new_process == -1).all())
    torch.testing.assert_close(link.harq.sinr_buffer, before_sinr, rtol=0, atol=0)
    assert link.traffic.file_size_remaining[:3].tolist() == [123, 500, 700]
    assert result.buffer_bits is not None
    assert result.buffer_bits.tolist() == [123, 0, 700]


def test_queue_limit_retains_due_retries_without_new_traffic() -> None:
    p = _params(max_total_ues=1)
    p.harq = replace(p.harq, mode="chase")
    p.simulation_mode, p.tdd_pattern, p.traffic_model = 3, cast(str, tuple("DDDSU")), 1
    context = _context(p)
    link = context.link
    link.traffic.active_mask.zero_()
    link.pf_average_tbs[1] *= 100
    originals = [_transmission(ue, 0, [16]) for ue in range(2)]
    for ue, original in enumerate(originals):
        _retain(link.harq, original)
        link.harq.process_occupied[ue, 0] = True
        link.harq.num_attempts[ue, 0] = 1
        link.harq.retransmission_slots[ue, 0, 0] = 3
    _associate_retained_payloads(p, link, originals)

    _slot_schedule(
        p,
        link,
        context.serving_cell_ues,
        p.num_cells,
        0,
        3,
        context.feedback,
        BaselinePfScheduler(),
        cast(LinkAdaptationModel, SimpleNamespace(illa=context.illa)),
    )

    assert link.schedule.served_ues[link.schedule.served_ues >= 0].tolist() == [0, 1]
    assert link.harq.retransmission_slots[:2, 0, 0].tolist() == [3, 3]
    assert link.harq.num_attempts[:2, 0].tolist() == [1, 1]
    assert link.harq.allocation_history is not None
    assert all(
        link.harq.allocation_history.get(original.identity) == original for original in originals
    )
    assert int(link.harq.process_occupied.sum()) == 2


@pytest.mark.parametrize("mode", ["chase", "ir"])
def test_oldest_full_band_retry_gets_service_before_higher_pf_ue_with_two_retries(
    mode: str,
) -> None:
    p = _params(max_total_ues=1)
    p.harq = replace(p.harq, mode=mode)
    p.simulation_mode, p.tdd_pattern, p.traffic_model = 3, cast(str, tuple("DDDSU")), 1
    context = _context(p)
    link = context.link
    link.traffic.active_mask.zero_()
    link.pf_average_tbs[0] *= 1000
    originals = []
    for ue, process, date in [(0, 0, 3), (1, 0, 6), (1, 1, 6)]:
        original = _transmission(ue, process, [p.max_rbs_scheduled])
        originals.append(original)
        _retain(link.harq, original, mcs=1, coded_tbs=100, payload_bits=90)
        link.harq.num_attempts[ue, process] = 1
        link.harq.retransmission_slots[ue, process, 0] = date
    _associate_retained_payloads(p, link, originals)

    scheduler = BaselinePfScheduler()
    for slot, expected_ue in [(6, 0), (7, 1)]:
        _slot_schedule(
            p,
            link,
            context.serving_cell_ues,
            p.num_cells,
            0,
            slot,
            context.feedback,
            scheduler,
            cast(LinkAdaptationModel, SimpleNamespace(illa=context.illa)),
        )

        assert link.schedule.served_ues[link.schedule.served_ues >= 0].tolist() == [expected_ue]
        assert link.schedule.prb_length is not None
        assert int(link.schedule.prb_length[0, 0]) == p.max_rbs_scheduled
        if slot == 6:
            assert link.harq.retransmission_slots[1, :2, 0].tolist() == [6, 6]
            nack = HarqStepInput(
                0, 0, 1, 1, torch.ones(p.max_rbs_scheduled, 1, dtype=REAL), 6, 90, [0], 1, 1, 100
            )
            step_harq(link.harq, [nack], retx_delay=4, max_retrans=4, pattern=tuple(p.tdd_pattern))
            assert int(link.harq.num_attempts[0, 0]) == 2
            assert int(link.harq.retransmission_slots[0, 0, 1]) > 7

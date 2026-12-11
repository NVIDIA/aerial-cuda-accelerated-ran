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

"""A retry removed after restoration must not block other transmissions in the slot."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import cast

import pytest
import torch

from aerial_sls.harq.history import HarqAllocationHistory
from aerial_sls.harq.mac import prepare_harq_for_scheduling, step_harq
from aerial_sls.harq.protocol import HarqStepInput
from aerial_sls.link_adaptation import LinkAdaptationModel
from aerial_sls.scheduler.baseline.group_evaluation import AllocationEvaluation
from aerial_sls.scheduler.baseline.groups import AllocationGroup, AllocationMember, FrequencyLayout
from aerial_sls.scheduler.baseline.pairing import AllocationSearch
from aerial_sls.scheduler.baseline.scheduler import (
    BaselinePfScheduler,
    FrequencySearchState,
    TimeDomainSchedOutput,
    _evaluation_inputs,
)
from aerial_sls.scheduler.model import CellScheduleContext, PriorityResult
from aerial_sls.sim import _slot_schedule
from aerial_sls.state import HarqState

from ._types import _required
from .test_harq_layout import _transmission
from .test_pairing import _retain
from .test_phase1 import _context, _params, _queued_packets

REAL = torch.float32


def _retry_context(
    mode: str, retry_ues: tuple[int] | tuple[int, int] = (0,)
) -> tuple[CellScheduleContext, list[HarqAllocationHistory]]:
    p = _params()
    p.harq = replace(p.harq, mode=mode)
    p.simulation_mode, p.tdd_pattern = 3, cast(str, tuple("DDDSU"))
    context = _context(p)
    context.link.traffic.active_mask.zero_()
    harq = context.link.harq
    originals = []
    for position, ue in enumerate(retry_ues):
        original = _transmission(ue, 0, [p.max_rbs_scheduled])
        _retain(harq, original, mcs=1, coded_tbs=100, payload_bits=90)
        harq.num_attempts[ue, 0] = 1
        harq.retransmission_slots[ue, 0, 0] = 3 + 3 * position
        harq.allocation_mask[ue, 0, 0] = True
        harq.sinr_buffer[ue, 0, 0, 0] = 2
        harq.sinr_rows[ue, 0] = harq.sinr_cols[ue, 0] = 1
        originals.append(original)
    return context, originals


def _retry_snapshot(harq: HarqState, ue: int) -> dict[str, torch.Tensor]:
    return {
        name: getattr(harq, name)[ue, 0].clone()
        for name in (
            "initial_slot",
            "process_occupied",
            "rank",
            "mcs",
            "coded_tbs",
            "payload_bits",
            "num_attempts",
            "retransmission_slots",
            "allocation_mask",
            "sinr_buffer",
            "sinr_rows",
            "sinr_cols",
        )
    }


def _schedule(context: CellScheduleContext, scheduler: BaselinePfScheduler, slot: int) -> set[int]:
    _slot_schedule(
        context.params,
        context.link,
        context.serving_cell_ues,
        context.params.num_cells,
        0,
        slot,
        context.feedback,
        scheduler,
        cast(LinkAdaptationModel, SimpleNamespace(illa=context.illa)),
    )
    served = context.link.schedule.served_ues[context.cell]
    return set(served[served >= 0].tolist())


def _ack_schedule(context: CellScheduleContext, slot: int) -> None:
    schedule, harq = context.link.schedule, context.link.harq
    outcomes = {}
    for cell, position, group in (schedule.served_ues >= 0).nonzero().tolist():
        ue = int(schedule.served_ues[cell, position, group])
        process = int(schedule.served_processes[cell, position, group])
        if (ue, process) in outcomes:
            outcomes[ue, process].prb_inds.append(group)
            continue
        rank = int(schedule.rank[cell, 0, position, group])
        assert schedule.payload_bits is not None
        outcomes[ue, process] = HarqStepInput(
            ue,
            process,
            0,
            int(harq.num_attempts[ue, process]),
            torch.ones(1, rank, dtype=REAL),
            slot,
            float(schedule.payload_bits[cell, 0, position, group]),
            [group],
            rank,
            int(schedule.mcs[cell, 0, position, group]),
            float(schedule.tbs[cell, 0, position, group]),
        )
    delivered = step_harq(
        harq,
        list(outcomes.values()),
        retx_delay=4,
        max_retrans=4,
        pattern=tuple(context.params.tdd_pattern),
    )
    assert delivered and all(bits > 0 for bits in delivered)


@pytest.mark.parametrize("mode", ["chase", "ir"])
@pytest.mark.parametrize("other_retry", [False, True])
def test_unusable_oldest_retry_allows_other_traffic_then_recovers(
    mode: str, other_retry: bool
) -> None:
    context, originals = _retry_context(mode, (0, 1) if other_retry else (0,))
    context.link.traffic.active_mask[2] = True
    report = context.feedback["csirs"].reported_sinr
    assert report is not None
    saved_cqi = report[0].clone()
    report[0].zero_()
    before = _retry_snapshot(context.link.harq, 0)
    scheduler = BaselinePfScheduler()

    for slot in (6, 7, 8, 11, 12, 13):
        served = _schedule(context, scheduler, slot)

        assert served and 0 not in served
        assert (1 if other_retry and slot == 6 else 2) in served
        _ack_schedule(context, slot)
        torch.testing.assert_close(_retry_snapshot(context.link.harq, 0), before, rtol=0, atol=0)
        assert context.link.harq.allocation_history is not None
        assert context.link.harq.allocation_history.get(originals[0].identity) is originals[0]

    report[0].copy_(saved_cqi)
    assert 0 in _schedule(context, scheduler, 16)
    assert int(context.link.harq.retransmission_slots[0, 0, 0]) == 16
    assert int(context.link.harq.num_attempts[0, 0]) == 1
    _ack_schedule(context, 16)
    assert not bool(context.link.harq.process_occupied[0, 0])


@pytest.mark.parametrize("new_data", [False, True])
def test_rebuild_excludes_each_failed_retry_once_and_reuses_the_search(
    monkeypatch: pytest.MonkeyPatch, new_data: bool
) -> None:
    context, originals = _retry_context("chase", (0, 1))
    context.link.traffic.active_mask[2] = new_data
    _required(_required(context.feedback)["csirs"].reported_sinr)[:2].zero_()
    before = [_retry_snapshot(context.link.harq, ue) for ue in (0, 1)]
    scheduler = BaselinePfScheduler()
    pair = scheduler._pair_layout
    attempts = []
    searches = []

    def capture_pairing(
        context: CellScheduleContext,
        result: PriorityResult[TimeDomainSchedOutput],
        source: FrequencyLayout,
        search: AllocationSearch,
    ) -> FrequencySearchState:
        attempts.append(
            tuple(
                member.ue_id
                for group in source.groups
                for member in group.members
                if member.harq is not None
            )
        )
        assert len(attempts) <= len(originals) + 1
        searches.append(search)
        return pair(context, result, source, search)

    monkeypatch.setattr(scheduler, "_pair_layout", capture_pairing)

    assert _schedule(context, scheduler, 6) == ({2} if new_data else set())
    assert attempts == [(0,), (1,), ()]
    assert all(search is searches[0] for search in searches)
    for ue, original in enumerate(originals):
        torch.testing.assert_close(
            _retry_snapshot(context.link.harq, ue), before[ue], rtol=0, atol=0
        )
        assert context.link.harq.allocation_history is not None
        assert context.link.harq.allocation_history.get(original.identity) is original


@pytest.mark.parametrize("mode", ["chase", "ir"])
def test_invalid_retry_rebuild_preserves_payload(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    context, (original,) = _retry_context(mode)
    p, link = context.params, context.link
    _queued_packets(context, {0: 123, 1: 500, 2: 700})
    _required(_required(context.feedback)["csirs"].reported_sinr)[2].fill_(1e-20)
    prepare_harq_for_scheduling(link.harq, range(p.num_ues), 6, enabled=True)
    scheduler = BaselinePfScheduler()
    result = scheduler.compute_priorities(context)
    assert result is not None
    result.buffer_bits = link.traffic.file_size_remaining[result.ue_ids].clone()
    result.queue_order = tuple(result.ue_ids.tolist())
    source = scheduler.init_mu_groups(context, result, list(result.queue_order))
    group = source.groups[0]
    weak = AllocationMember(2, 2, int(link.harq.new_process[2]), 1, 0)
    layout = replace(source, groups=(replace(group, members=(*group.members, weak)),))
    search = AllocationSearch(
        result.policy_state.rank_estimates,
        ce_error_adjust=scheduler.ce_error_adjust,
        **_evaluation_inputs(context, result),
    )
    evaluate = search.evaluate_allocation
    losses = []

    def fail_without_partner(candidate: AllocationGroup) -> AllocationEvaluation | None:
        evaluation = evaluate(candidate)
        if evaluation is not None and candidate.members == group.members:
            losses.append(candidate)
            return None
        return evaluation

    monkeypatch.setattr(search, "evaluate_allocation", fail_without_partner)
    state = search.evaluate_layout(layout)
    assert state.allocations[0] is not None
    assert int(state.allocations[0].supported_mcs[-1]) == -1
    assert search.supports_harq(state, original.identity, harq=link.harq)
    before = _retry_snapshot(link.harq, 0)

    scheduler.finalize_cell(context, result, FrequencySearchState(search, state))

    assert losses
    served = link.schedule.served_ues[context.cell]
    assert set(served[served >= 0].tolist()) == {1}
    assert result.buffer_bits[0] == 123 and result.buffer_bits[2] == 700
    assert link.traffic.file_size_remaining[0] == 123
    assert link.traffic.file_size_remaining[2] == 700
    assert link.schedule.payload_bits is not None
    payload = float(link.schedule.payload_bits[context.cell, 0, 0, 0])
    assert payload > 0
    assert float(result.buffer_bits[1]) == 500 - payload
    assert float(link.traffic.file_size_remaining[1]) == 500 - payload
    torch.testing.assert_close(_retry_snapshot(link.harq, 0), before, rtol=0, atol=0)
    assert link.harq.allocation_history is not None
    assert link.harq.allocation_history.get(original.identity) is original

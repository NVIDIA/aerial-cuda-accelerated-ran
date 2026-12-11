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

"""Baseline MU selection consumes only the final transport block's file payload."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
import torch

from aerial_sls.harq.transmission import HarqTransmissionId
from aerial_sls.scheduler.baseline import pairing
from aerial_sls.scheduler.baseline.config import BaselineParameters
from aerial_sls.scheduler.baseline.frequency_evaluation import FrequencyLayoutEvaluation
from aerial_sls.scheduler.baseline.groups import AllocationMember
from aerial_sls.scheduler.baseline.pairing import AllocationSearch
from aerial_sls.scheduler.baseline.scheduler import (
    BaselinePfScheduler,
    FrequencySearchState,
    TimeDomainSchedOutput,
)
from aerial_sls.scheduler.baseline.tb_eval import TransportBlockEvaluation
from aerial_sls.scheduler.model import CellScheduleContext, PriorityResult
from aerial_sls.sim import DownlinkSlotRuntime
from aerial_sls.sim_params import SimParams
from aerial_sls.state import PF_AVERAGE_FLOOR
from aerial_sls.traffic.payload import PayloadSchedulingWorkspace, PayloadSelection

from ._baseline_runtime import _run_files


def _optimistic_su_estimates(
    self: BaselinePfScheduler,
    context: CellScheduleContext,
    result: PriorityResult[TimeDomainSchedOutput],
) -> None:
    result.policy_state.rank_estimates.tbs[:, 0].fill_(
        2000 * context.params.scheduler_allocation_size_rbs
    )


@pytest.mark.parametrize(
    ("first_file_bits", "second_group_prbs"),
    [pytest.param(10000, 13, id="complete"), pytest.param(40000, 35, id="band-limited")],
)
def test_multi_group_mu_transport_blocks_commit_each_file_prefix_once(
    monkeypatch: pytest.MonkeyPatch, first_file_bits: int, second_group_prbs: int
) -> None:
    committed = []
    commit = PayloadSchedulingWorkspace.commit

    def record_commit(
        owner: PayloadSchedulingWorkspace, identity: HarqTransmissionId, selection: PayloadSelection
    ) -> None:
        committed.append((identity, selection))
        commit(owner, identity, selection)

    monkeypatch.setattr(PayloadSchedulingWorkspace, "commit", record_commit)
    results, captured, attempts, p = _run_files(
        monkeypatch,
        [(0, 0, first_file_bits), (1, 0, 10000)],
        max_layers=2,
        controlled_estimates=_optimistic_su_estimates,
    )
    runtime, cell = captured["runtime"], captured["cell"]
    ues = captured["ues"][:2]
    schedule = runtime.link.schedule
    assert schedule.prb_length[cell, :2].tolist() == [13, second_group_prbs]
    assert all(
        {ue for ue in schedule.served_ues[cell, :, group].tolist() if ue >= 0} == set(ues)
        for group in range(2)
    )
    assert len(attempts) == len(committed) == 2
    assert {identity for identity, _ in committed} == {attempt["identity"] for attempt in attempts}
    owner = runtime.link.traffic.payload_state
    for attempt in attempts:
        entry, selection = attempt["entry"], attempt["payload"]
        assert attempt["meta"].physical_prbs == 13 + second_group_prbs
        assert len(selection.ranges) == 1
        assert selection.ranges[0].offset_bits == 0
        progress = owner.file_progress(selection.ranges[0].file_id)
        demand = progress.arrival.size_bits
        assert 0 < entry.payload_bits == selection.payload_bits == min(demand, entry.coded_tbs)
        assert progress.queued_bits == demand - entry.payload_bits
        assert progress.delivered_bits == entry.payload_bits
        assert progress.completion_slot == (0 if progress.queued_bits == 0 else None)
        positions = (schedule.served_ues[cell] == entry.uu).nonzero()
        assert positions.shape[0] == 2
        assert all(
            schedule.payload_bits[cell, 0, position, group] == entry.payload_bits
            for position, group in positions.tolist()
        )
    assert owner.balance().in_flight_bits == 0
    assert (owner.file_progress(0).queued_bits > 0) == (first_file_bits == 40000)
    assert owner.file_progress(1).queued_bits == 0
    assert any(attempt["entry"].payload_bits < attempt["entry"].coded_tbs for attempt in attempts)
    assert results.downlink is not None
    assert results.downlink.user_tbs.sum() == sum(
        selection.payload_bits for _, selection in committed
    )
    assert isinstance(p.scheduler.parameters, BaselineParameters)
    expected = (runtime.user_tbs / p.scheduler.parameters.pf_window_slots).clamp_min(
        PF_AVERAGE_FLOOR
    )
    torch.testing.assert_close(runtime.link.pf_average_tbs.cpu(), expected)


@pytest.mark.parametrize("mode", ["off", "chase", "ir"])
def test_rejected_mu_admission_leaves_reserved_candidate_payload_queued(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    rejected = []
    try_add_layer = pairing.AllocationSearch.try_add_layer

    def collinear_estimates(
        self: BaselinePfScheduler,
        context: CellScheduleContext,
        result: PriorityResult[TimeDomainSchedOutput],
    ) -> None:
        channel = result.policy_state.rank_estimates.effective_channel[..., :1]
        channel.zero_()
        channel[..., 0, 0] = 10
        result.priorities.copy_(-result.ue_ids.to(result.priorities))

    def record_rejection(
        search: AllocationSearch,
        state: FrequencyLayoutEvaluation,
        index: int,
        candidate: AllocationMember,
        **kwargs: Any,
    ) -> FrequencyLayoutEvaluation | None:
        accepted = try_add_layer(search, state, index, candidate, **kwargs)
        if accepted is None:
            rejected.append(candidate.ue_id)
        return accepted

    monkeypatch.setattr(pairing.AllocationSearch, "try_add_layer", record_rejection)
    _, captured, attempts, _ = _run_files(
        monkeypatch,
        [(0, 0, 10000), (1, 0, 10000)],
        mode=mode,
        max_layers=2,
        controlled_estimates=collinear_estimates,
    )
    runtime = captured["runtime"]
    first, second = captured["ues"][:2]
    assert rejected == [second]
    assert [attempt["entry"].uu for attempt in attempts] == [first]
    progress = runtime.link.traffic.payload_state.file_progress(1)
    assert progress.queued_bits == 10000
    assert progress.in_flight_bits == progress.delivered_bits == progress.discarded_bits == 0
    assert runtime.link.traffic.active_mask[second]
    assert not runtime.link.harq.process_occupied[second].any()
    assert (runtime.link.schedule.served_ues != second).all()
    assert runtime.link.harq.new_process[second] == -1


@pytest.mark.parametrize("mode", ["off", "chase", "ir"])
@pytest.mark.parametrize(
    ("first_file_bits", "retained_prbs"),
    [pytest.param(10000, 13, id="complete"), pytest.param(40000, 35, id="band-limited")],
)
def test_pruning_commits_only_retained_group_capacity(
    monkeypatch: pytest.MonkeyPatch, mode: str, first_file_bits: int, retained_prbs: int
) -> None:
    before_finalization = []
    paired_transport_block = pairing.evaluate_transport_block
    finalize = BaselinePfScheduler.finalize_cell

    def prefer_individual_allocation(*args: Any, **kwargs: Any) -> TransportBlockEvaluation:
        evaluated = paired_transport_block(*args, **kwargs)
        return (
            replace(evaluated, supported_tbs=0) if len(evaluated.group_indices) > 1 else evaluated
        )

    def record_provisional_layout(
        scheduler: BaselinePfScheduler,
        context: CellScheduleContext,
        result: PriorityResult[TimeDomainSchedOutput],
        paired: FrequencySearchState,
    ) -> None:
        if paired.evaluation.layout.groups:
            owner = context.link.traffic.payload_state
            ues = result.ue_ids.tolist()
            assert owner is not None
            before_finalization.append(
                (
                    paired.evaluation.layout,
                    sum(owner.queued_bits(ue) for ue in ues),
                    sum(owner.in_flight_bits(ue) for ue in ues),
                )
            )
        finalize(scheduler, context, result, paired)

    monkeypatch.setattr(pairing, "evaluate_transport_block", prefer_individual_allocation)
    monkeypatch.setattr(BaselinePfScheduler, "finalize_cell", record_provisional_layout)
    results, captured, attempts, p = _run_files(
        monkeypatch,
        [(0, 0, first_file_bits), (1, 0, 10000)],
        mode=mode,
        max_layers=2,
        controlled_estimates=_optimistic_su_estimates,
    )
    layout, queued_bits, in_flight_bits = before_finalization[0]
    assert [len(group.members) for group in layout.groups] == [2, 2]
    assert queued_bits == first_file_bits + 10000
    assert in_flight_bits == 0
    runtime, cell = captured["runtime"], captured["cell"]
    assert (runtime.link.schedule.served_ues[cell] >= 0).sum() == 2
    assert len(attempts) == 2
    for attempt in attempts:
        entry = attempt["entry"]
        assert attempt["meta"].physical_prbs == retained_prbs
        progress = runtime.link.traffic.payload_state.file_progress(
            attempt["payload"].ranges[0].file_id
        )
        demand = progress.arrival.size_bits
        assert 0 < entry.payload_bits == min(demand, entry.coded_tbs)
        assert progress.queued_bits == demand - entry.payload_bits
        assert progress.delivered_bits == entry.payload_bits
        assert progress.in_flight_bits == 0
        assert progress.completion_slot == (0 if progress.queued_bits == 0 else None)
    owner = runtime.link.traffic.payload_state
    assert (owner.file_progress(0).queued_bits > 0) == (first_file_bits == 40000)
    assert owner.file_progress(1).queued_bits == 0
    assert any(attempt["entry"].payload_bits < attempt["entry"].coded_tbs for attempt in attempts)
    assert results.downlink is not None
    assert results.downlink.user_tbs.sum() == sum(
        attempt["entry"].payload_bits for attempt in attempts
    )
    assert torch.equal(
        runtime.link.traffic.active_mask, runtime.link.traffic.file_size_remaining > 0
    )
    assert isinstance(p.scheduler.parameters, BaselineParameters)
    expected = (runtime.user_tbs / p.scheduler.parameters.pf_window_slots).clamp_min(
        PF_AVERAGE_FLOOR
    )
    torch.testing.assert_close(runtime.link.pf_average_tbs.cpu(), expected)


@pytest.mark.parametrize("mode", ["chase", "ir"])
def test_restored_mu_retries_keep_one_payload_association_per_transport_block(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    commits, retained_history = [], {}
    commit = PayloadSchedulingWorkspace.commit

    def record_commit(
        owner: PayloadSchedulingWorkspace, identity: HarqTransmissionId, selection: PayloadSelection
    ) -> None:
        before = owner.queued_bits(identity.ue_id)
        commit(owner, identity, selection)
        commits.append((identity, selection, before - owner.queued_bits(identity.ue_id)))

    def capture_history(
        p: SimParams, runtime: DownlinkSlotRuntime, slot: int, captured: dict[str, Any]
    ) -> None:
        if slot == 5:
            for identity, _, _ in commits:
                assert runtime.link.harq.allocation_history is not None
                retained_history[identity] = runtime.link.harq.allocation_history.get(identity)

    monkeypatch.setattr(PayloadSchedulingWorkspace, "commit", record_commit)
    results, captured, attempts, p = _run_files(
        monkeypatch,
        [(0, 0, 401), (1, 0, 499)],
        mode=mode,
        slots=6,
        max_layers=2,
        controlled_estimates=_optimistic_su_estimates,
        before_slot=capture_history,
        nack=lambda meta, entry, identity: not meta.harq_retr,
    )
    assert len(commits) == 4
    assert sorted(consumed for _, _, consumed in commits) == [0, 0, 401, 499]
    assert len({(identity, selection) for identity, selection, _ in commits}) == 2
    initial = {
        attempt["identity"]: attempt for attempt in attempts if not attempt["meta"].harq_retr
    }
    retries = {attempt["identity"]: attempt for attempt in attempts if attempt["meta"].harq_retr}
    assert len(attempts) == 4
    assert initial.keys() == retries.keys() == retained_history.keys()
    for identity, retry in retries.items():
        first = initial[identity]
        assert identity.initial_slot == 0
        assert retry["payload"] == first["payload"]
        assert retry["meta"].physical_prbs == first["meta"].physical_prbs == 2
        assert (retry["entry"].coded_tbs, retry["entry"].payload_bits) == (
            first["entry"].coded_tbs,
            first["entry"].payload_bits,
        )
        history = retained_history[identity]
        assert [allocation.prb_length for allocation in history.allocations] == [1, 1]
        assert all(len(allocation.partners) == 1 for allocation in history.allocations)
        assert all(
            allocation.partners[0].transmission in initial for allocation in history.allocations
        )
    runtime, cell = captured["runtime"], captured["cell"]
    snapshots = captured["snapshots"]
    assert snapshots[0]["balance"].queued_bits == snapshots[0]["balance"].delivered_bits == 0
    assert snapshots[0]["balance"].in_flight_bits == 900
    for slot in (0, 1, 2):
        assert snapshots[slot]["balance"].in_flight_bits == 900
        assert not snapshots[slot]["user_tbs"].any()
        assert (snapshots[slot]["pf"] == PF_AVERAGE_FLOOR).all()
    assert snapshots[5]["prb_length"][cell, :2].tolist() == [1, 1]
    assert (snapshots[5]["served_ues"][cell, :, :2] >= 0).sum() == 4
    owner = runtime.link.traffic.payload_state
    assert owner.balance().delivered_bits == 900
    assert (
        owner.balance().queued_bits
        == owner.balance().in_flight_bits
        == owner.balance().discarded_bits
        == 0
    )
    assert [owner.file_progress(index).completion_slot for index in range(2)] == [5, 5]
    assert not runtime.link.traffic.active_mask.any()
    assert not runtime.link.harq.process_occupied.any()
    assert results.downlink is not None
    assert results.downlink.user_tbs.sum() == 900
    assert isinstance(p.scheduler.parameters, BaselineParameters)
    expected = (runtime.user_tbs / p.scheduler.parameters.pf_window_slots).clamp_min(
        PF_AVERAGE_FLOOR
    )
    torch.testing.assert_close(runtime.link.pf_average_tbs.cpu(), expected)

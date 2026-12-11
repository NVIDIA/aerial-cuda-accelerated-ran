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

"""Pruning compares whole-TB estimates while preserving process and contiguity constraints."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import pytest
import torch

from aerial_sls.scheduler.baseline.frequency_evaluation import FrequencyLayoutEvaluation
from aerial_sls.scheduler.baseline.groups import AllocationGroup, AllocationMember, FrequencyLayout
from aerial_sls.scheduler.baseline.pairing import AllocationSearch
from aerial_sls.scheduler.baseline.rank_evaluation import RankEstimates
from aerial_sls.scheduler.baseline.tb_eval import TransportBlockEvaluation, evaluate_transport_block
from aerial_sls.state import HarqState

from ._types import _required, _SearchInputs
from .test_harq_layout import _transmission
from .test_pairing import _group, _pairing_fixture, _retain


def _fixture(
    *groups: AllocationGroup,
) -> tuple[FrequencyLayoutEvaluation, RankEstimates, _SearchInputs, HarqState, AllocationSearch]:
    _, _, estimates, inputs, harq, _ = _pairing_fixture()
    search = AllocationSearch(estimates, **inputs)
    state = search.evaluate_layout(FrequencyLayout(groups, 48))
    return state, estimates, inputs, harq, search


def _controlled_rates(
    monkeypatch: pytest.MonkeyPatch,
    search: AllocationSearch,
    state: FrequencyLayoutEvaluation,
    *,
    ue_id: int,
    process_id: int,
    local: Mapping[int, float],
    combined: float,
) -> FrequencyLayoutEvaluation:
    """Isolate the comparison rule from PHY-table rounding while retaining real pruning."""
    allocations = []
    for evaluation in state.allocations:
        assert evaluation is not None
        rates = evaluation.supported_tbs.clone()
        for position, member in enumerate(evaluation.group.members):
            if (member.ue_id, member.process_id) == (ue_id, process_id):
                rates[position] = local[evaluation.group.prb_start]
        allocations.append(replace(evaluation, supported_tbs=rates))

    evaluate_original = search.evaluate_transport_block

    def evaluate(current: FrequencyLayoutEvaluation, **kwargs: Any) -> TransportBlockEvaluation:
        result = evaluate_original(current, **kwargs)
        if (result.ue_id, result.process_id) == (ue_id, process_id) and len(
            result.group_indices
        ) > 1:
            return replace(result, supported_tbs=combined)
        return result

    monkeypatch.setattr(search, "evaluate_transport_block", evaluate)
    return replace(state, allocations=tuple(allocations))


@pytest.mark.parametrize("combined,kept", [(150, (1, 0)), (100, (1,)), (90, (1,))])
def test_compare_against_maximum_not_sum_and_break_ties_by_frequency(
    monkeypatch: pytest.MonkeyPatch, combined: int, kept: tuple[int, int] | tuple[int]
) -> None:
    own = AllocationMember(0, 0, 3, 1, 0)
    state, estimates, inputs, harq, search = _fixture(_group(16, 16, own), _group(0, 16, own))
    state = _controlled_rates(
        monkeypatch,
        search,
        state,
        ue_id=0,
        process_id=3,
        local={0: 100, 16: 100},
        combined=combined,
    )

    result = search.prune_allocations(state, harq=harq)

    assert len(_required(result.new_tb_evaluations)) == 1
    assert result.new_tb_evaluations is not None
    assert result.new_tb_evaluations[0].group_indices == kept
    assert result.layout.occupied_prbs == 16 * len(kept)
    assert len(state.layout.groups[0].members) == 1
    if len(kept) == 1:
        assert result.allocations[0] is None


@pytest.mark.parametrize("best_is_adjacent", [True, False])
def test_mixed_process_comparison_preserves_retransmission_and_ue_contiguity(
    monkeypatch: pytest.MonkeyPatch, best_is_adjacent: bool
) -> None:
    original = _transmission(0, 0, [16])
    old = AllocationMember(0, 0, 0, 1, 0, original.identity, 0)
    new = AllocationMember(0, 0, 3, 1, 0)
    state, estimates, inputs, harq, search = _fixture(
        _group(0, 16, old), _group(16, 16, new), _group(32, 16, new)
    )
    _retain(harq, original)
    local = {16: 200, 32: 100} if best_is_adjacent else {16: 100, 32: 200}
    state = _controlled_rates(
        monkeypatch, search, state, ue_id=0, process_id=3, local=local, combined=180
    )

    result = search.prune_allocations(state, harq=harq)

    assert len(_required(result.new_tb_evaluations)) == 1
    assert result.new_tb_evaluations is not None
    tb_evaluation = result.new_tb_evaluations[0]
    assert (tb_evaluation.ue_id, tb_evaluation.process_id) == (0, 3)
    assert tb_evaluation.group_indices == ((1,) if best_is_adjacent else (1, 2))
    assert result.layout.groups[0] is state.layout.groups[0]
    assert result.allocations[0] is state.allocations[0]
    assert result.layout.groups[0].members[0].harq is original.identity
    if not best_is_adjacent:
        assert result.layout is state.layout
        assert result.allocations is state.allocations
        assert tb_evaluation.supported_tbs == 180


def test_later_pruning_refreshes_an_earlier_ues_final_transport_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = AllocationMember(0, 0, 0, 1, 0)
    second = AllocationMember(1, 1, 3, 1, 0)
    state, estimates, inputs, harq, search = _fixture(
        _group(0, 16, second, first), _group(16, 16, second)
    )
    state = _controlled_rates(
        monkeypatch, search, state, ue_id=1, process_id=3, local={0: 100, 16: 200}, combined=180
    )
    before = evaluate_transport_block(
        state, ue_id=0, process_id=0, illa=inputs["illa"], phy=inputs["phy"], target_bler=0.1
    )
    evaluate = search.evaluate_transport_block
    visits = []

    def record(current: FrequencyLayoutEvaluation, **kwargs: Any) -> TransportBlockEvaluation:
        visits.append((kwargs["ue_id"], kwargs["process_id"]))
        return evaluate(current, **kwargs)

    monkeypatch.setattr(search, "evaluate_transport_block", record)

    result = search.prune_allocations(state, harq=harq)

    assert visits == [(0, 0), (1, 3), (0, 0), (1, 3)]
    assert len(_required(result.new_tb_evaluations)) == 2
    assert result.new_tb_evaluations is not None
    assert result.new_tb_evaluations[0].supported_tbs > before.supported_tbs
    assert [m.ue_id for m in result.layout.groups[0].members] == [0]
    assert state.allocations[0] is not None
    assert result.allocations[0] is not None
    torch.testing.assert_close(result.allocations[0].sinr, 2 * state.allocations[0].sinr[:, 1:])
    for tb_evaluation in result.new_tb_evaluations:
        assert tb_evaluation == evaluate_transport_block(
            result,
            ue_id=tb_evaluation.ue_id,
            process_id=tb_evaluation.process_id,
            illa=inputs["illa"],
            phy=inputs["phy"],
            target_bler=0.1,
        )


def test_later_retention_decision_uses_rates_refreshed_by_earlier_pruning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = AllocationMember(0, 0, 0, 1, 0)
    second = AllocationMember(1, 1, 3, 1, 0)
    state, _, _, harq, search = _fixture(
        _group(0, 16, first, second), _group(16, 16, first, second)
    )
    local = {
        _required(evaluation).group.prb_start: float(_required(evaluation).supported_tbs[1])
        for evaluation in state.allocations
    }
    solo = search.evaluate_allocation(replace(state.layout.groups[0], members=(second,)))
    assert solo is not None
    combined = (max(local.values()) + float(solo.supported_tbs[0])) / 2
    assert max(local.values()) < combined < float(solo.supported_tbs[0])
    state = _controlled_rates(
        monkeypatch, search, state, ue_id=0, process_id=0, local={0: 100, 16: 200}, combined=150
    )
    state = _controlled_rates(
        monkeypatch, search, state, ue_id=1, process_id=3, local=local, combined=combined
    )

    result = search.prune_allocations(state, harq=harq)

    assert [estimate.group_indices for estimate in _required(result.new_tb_evaluations)] == [
        (1,),
        (0,),
    ]
    assert [group.members for group in result.layout.groups] == [(second,), (first,)]
    assert result.allocations[0] is not None
    torch.testing.assert_close(result.allocations[0].sinr, solo.sinr, rtol=0, atol=0)
    assert all(len(group.members) == 2 for group in state.layout.groups)


def test_pairing_and_comparison_produce_one_final_estimate_per_packet() -> None:
    _, _, estimates, inputs, harq, _ = _pairing_fixture()
    roots = (
        _group(0, 16, AllocationMember(0, 0, 0, 1, 0)),
        _group(16, 16, AllocationMember(1, 1, 3, 1, 0)),
    )
    search = AllocationSearch(estimates, **inputs)
    state = search.evaluate_layout(FrequencyLayout(roots, 48))
    paired = search.pair_layout(
        state,
        ue_ids=torch.arange(3),
        new_processes=torch.tensor([0, 3, 5]),
        buffer_bits=torch.ones(3),
        harq_status=torch.ones(3, dtype=torch.long),
        harq=harq,
    )

    result = search.prune_allocations(paired, harq=harq)

    assert any(len(group.members) > 1 for group in result.layout.groups)
    assert {
        (tb_evaluation.ue_id, tb_evaluation.process_id)
        for tb_evaluation in _required(result.new_tb_evaluations)
    } == {(0, 0), (1, 3), (2, 5)}
    assert len(_required(result.new_tb_evaluations)) == 3
    for tb_evaluation in _required(result.new_tb_evaluations):
        assert tb_evaluation.supported_mcs > 0 and tb_evaluation.supported_tbs > 0
        assert all(
            member.rank == tb_evaluation.rank
            for group_index in tb_evaluation.group_indices
            for member in result.layout.groups[group_index].members
            if (member.ue_id, member.process_id) == (tb_evaluation.ue_id, tb_evaluation.process_id)
        )

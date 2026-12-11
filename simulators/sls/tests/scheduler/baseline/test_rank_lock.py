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

"""Allocations of one UE/process share a rank and TDS queue row."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
import torch

from aerial_sls.scheduler.baseline.frequency import nominal_overlaps
from aerial_sls.scheduler.baseline.groups import AllocationGroup, AllocationMember
from aerial_sls.scheduler.baseline.pairing import (
    AllocationSearch,
    new_data_candidates,
)

from .test_harq_layout import _transmission
from .test_pairing import _pairing_fixture, _retain


def _tail(member: AllocationMember) -> AllocationGroup:
    return AllocationGroup(
        40, 8, (member,), nominal_overlaps(40, 8, allocation_size_rbs=16, max_rbs_scheduled=48)
    )


def _reject_evaluation(*args: Any, **kwargs: Any) -> None:
    pytest.fail("inconsistent process parameters must be rejected before evaluation")


@pytest.mark.parametrize("field,value", [("rank", 2), ("queue_index", 1)])
def test_layout_rejects_inconsistent_process_parameters_before_scoring(
    monkeypatch: pytest.MonkeyPatch, field: str, value: int
) -> None:
    state, _, estimates, inputs, _, _ = _pairing_fixture()
    own = state.layout.groups[0].members[0]
    layout = replace(
        state.layout, groups=(*state.layout.groups, _tail(replace(own, **{field: value})))
    )
    search = AllocationSearch(estimates, **inputs)
    monkeypatch.setattr(
        "aerial_sls.scheduler.baseline.pairing.evaluate_allocation", _reject_evaluation
    )

    with pytest.raises(ValueError, match="UE 0 process 0.*rank and queue_index"):
        search.evaluate_layout(layout)


@pytest.mark.parametrize("changes", [{"process_id": 1}, {"ue_id": 1, "queue_index": 1}])
def test_layout_allows_different_ranks_for_distinct_ue_process_pairs(
    changes: dict[str, int],
) -> None:
    state, _, estimates, inputs, _, _ = _pairing_fixture()
    own = state.layout.groups[0].members[0]
    other = replace(own, rank=2, **changes)
    layout = replace(state.layout, groups=(*state.layout.groups, _tail(other)))

    evaluated = AllocationSearch(estimates, **inputs).evaluate_layout(layout)

    assert all(evaluation is not None for evaluation in evaluated.allocations)
    assert [group.members[0].rank for group in evaluated.layout.groups] == [1, 2]


def test_allocation_extension_rejects_a_different_queue_row_before_scoring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state, peer, estimates, inputs, harq, _ = _pairing_fixture()
    own = state.layout.groups[0].members[0]
    layout = replace(state.layout, groups=(*state.layout.groups, _tail(peer)))
    search = AllocationSearch(estimates, **inputs)
    state = search.evaluate_layout(layout)

    assert search.try_add_layer(state, 1, own, harq=harq) is not None
    monkeypatch.setattr(
        "aerial_sls.scheduler.baseline.pairing.evaluate_allocation", _reject_evaluation
    )

    assert search.try_add_layer(state, 1, replace(own, queue_index=2), harq=harq) is None
    assert (
        new_data_candidates(
            layout,
            1,
            ue_ids=torch.tensor([2, 1, 0]),
            new_processes=torch.zeros(3, dtype=torch.long),
            buffer_bits=torch.tensor([0.0, 0.0, 1.0]),
            harq_status=torch.ones(3, dtype=torch.long),
            layer_limits=inputs["layer_limits"].for_estimates(estimates),
        )
        == ()
    )
    assert state.layout is layout
    assert state.layout.groups[1].members == (peer,)


def test_one_allocation_cannot_gain_a_second_layer_when_the_packet_already_spans_two(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state, _, estimates, inputs, harq, _ = _pairing_fixture()
    own = state.layout.groups[0].members[0]
    layout = replace(state.layout, groups=(*state.layout.groups, _tail(own)))
    search = AllocationSearch(estimates, **inputs)
    state = search.evaluate_layout(layout)
    monkeypatch.setattr(
        "aerial_sls.scheduler.baseline.pairing.evaluate_allocation", _reject_evaluation
    )

    assert search.try_add_layer(state, 0, replace(own, rank=2), harq=harq) is None
    assert (
        new_data_candidates(
            layout,
            0,
            ue_ids=torch.tensor([0]),
            new_processes=torch.tensor([0]),
            buffer_bits=torch.ones(1),
            harq_status=torch.ones(1, dtype=torch.long),
            layer_limits=inputs["layer_limits"].for_estimates(estimates),
        )
        == ()
    )
    assert [g.members[0].rank for g in state.layout.groups] == [1, 1]


def test_rank_two_packet_cannot_extend_with_a_rank_one_addition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state, candidate, estimates, inputs, harq, _ = _pairing_fixture()
    own = replace(state.layout.groups[0].members[0], rank=2)
    first = replace(state.layout.groups[0], members=(own,))
    search = AllocationSearch(estimates, **inputs)
    state = search.evaluate_layout(replace(state.layout, groups=(first, _tail(candidate))))
    monkeypatch.setattr(
        "aerial_sls.scheduler.baseline.pairing.evaluate_allocation", _reject_evaluation
    )

    assert search.try_add_layer(state, 1, replace(own, rank=1), harq=harq) is None
    assert state.layout.groups[0].members[0].rank == 2


def test_new_packet_can_use_one_layer_beside_its_ues_rank_two_retransmission() -> None:
    state, peer, estimates, inputs, harq, _ = _pairing_fixture()
    original = _transmission(0, 0, [32])
    _retain(harq, original, rank=2)
    old = replace(
        state.layout.groups[0].members[0],
        rank=2,
        harq=original.identity,
        original_allocation_index=0,
    )
    first = replace(state.layout.groups[0], members=(old,))
    search = AllocationSearch(estimates, **inputs)
    state = search.evaluate_layout(replace(state.layout, groups=(first, _tail(peer))))
    new = AllocationMember(0, 0, 3, 1, 0)

    accepted = search.try_add_layer(state, 1, new, harq=harq)

    assert accepted is not None
    assert accepted.layout.groups[0].members[0].harq is original.identity
    assert accepted.layout.groups[0].members[0].rank == 2
    assert accepted.layout.groups[1].members[-1] == new


def test_pairing_restarts_tds_candidates_after_acceptance_and_stops_at_capacity() -> None:
    state, _, estimates, inputs, harq, search = _pairing_fixture()
    queue = dict(
        ue_ids=torch.arange(3),
        new_processes=torch.zeros(3, dtype=torch.long),
        buffer_bits=torch.ones(3),
        harq_status=torch.ones(3, dtype=torch.long),
    )
    pf_before = inputs["delivered_average"].clone()

    paired = search.pair_layout(state, **queue, harq=harq)
    replay = search.pair_layout(state, **queue, harq=harq)

    assert paired.layout.groups == replay.layout.groups
    assert state.allocations[0] is not None
    assert paired.allocations[0] is not None
    assert paired.allocations[0].sum_pf > state.allocations[0].sum_pf
    assert (
        inputs["layer_limits"]
        .for_estimates(estimates)
        .allows([m.rank for m in paired.layout.groups[0].members])
    )
    assert sum(m.rank for m in paired.layout.groups[0].members) == 4
    assert len(state.layout.groups[0].members) == 1
    torch.testing.assert_close(inputs["delivered_average"], pf_before, rtol=0, atol=0)

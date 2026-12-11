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

"""Layer limits apply before evaluation and preserve complete HARQ transmissions."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
import torch

from aerial_sls.scheduler.baseline.frequency_evaluation import FrequencyLayoutEvaluation
from aerial_sls.scheduler.baseline.groups import AllocationMember
from aerial_sls.scheduler.baseline.limits import LayerLimits, layer_limits_from_params
from aerial_sls.scheduler.baseline.pairing import (
    AllocationSearch,
    new_data_candidates,
)
from aerial_sls.scheduler.baseline.rank_evaluation import RankEstimates
from aerial_sls.state import HarqState

from ._types import _required, _SearchInputs
from .test_harq_layout import _initialize, _members, _ref, _restore, _transmission
from .test_pairing import _pairing_fixture
from .test_phase1 import _params

COMPLEX = torch.complex64
REAL = torch.float32


def _reject_evaluation(*args: Any, **kwargs: Any) -> None:
    pytest.fail("a capacity rejection must precede joint evaluation")


def test_resolved_limits_respect_policy_ports_runtime_and_available_rank_estimates() -> None:
    p = _params(parameters={"max_layers_per_allocation": 3})
    _, _, estimates, _, _, _ = _pairing_fixture()

    assert layer_limits_from_params(p, estimates) == LayerLimits(2, 3, 64)
    p.scheduler = replace(p.scheduler, parameters={"max_layers_per_allocation": 16})
    assert layer_limits_from_params(p, estimates).per_allocation == 4
    assert p.max_bs_rank == 64
    p.max_bs_rank = 2
    p.max_num_ues_mu_mimo = 1
    p.max_ue_rank = 1
    assert layer_limits_from_params(p, estimates) == LayerLimits(1, 2, 1)


@pytest.mark.parametrize("dimension", [1, -1])
def test_missing_second_rank_or_layer_prevents_a_direct_rank_increase(
    monkeypatch: pytest.MonkeyPatch, dimension: int
) -> None:
    state, _, estimates, inputs, harq, _ = _pairing_fixture()
    estimates = (
        replace(estimates, mcs=estimates.mcs[:, :1])
        if dimension == 1
        else replace(estimates, effective_channel=estimates.effective_channel[..., :1])
    )
    candidate = replace(state.layout.groups[0].members[0], rank=2)
    search = AllocationSearch(estimates, **inputs)
    state = search.evaluate_layout(state.layout)
    monkeypatch.setattr(
        "aerial_sls.scheduler.baseline.pairing.evaluate_allocation", _reject_evaluation
    )

    assert search.try_add_layer(state, 0, candidate, harq=harq) is None
    assert state.layout.groups[0].members[0].rank == 1


def test_ue_capacity_does_not_prevent_an_existing_ue_from_using_its_second_layer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state, another_ue, estimates, inputs, harq, _ = _pairing_fixture()
    inputs["layer_limits"] = LayerLimits(2, 4, 1)
    search = AllocationSearch(estimates, **inputs)
    state = search.evaluate_layout(state.layout)
    second_layer = replace(state.layout.groups[0].members[0], rank=2)

    accepted = search.try_add_layer(state, 0, second_layer, harq=harq)

    assert accepted is not None
    assert len(accepted.layout.groups[0].members) == 1
    assert accepted.layout.groups[0].members[0].rank == 2
    monkeypatch.setattr(
        "aerial_sls.scheduler.baseline.pairing.evaluate_allocation", _reject_evaluation
    )
    assert search.try_add_layer(state, 0, another_ue, harq=harq) is None


def _sixteen_layer_fixture(
    *, borrow_readonly: bool
) -> tuple[FrequencyLayoutEvaluation, RankEstimates, _SearchInputs, HarqState, AllocationSearch]:
    state, _, estimates, inputs, harq, _ = _pairing_fixture()
    channel = torch.zeros(9, 3, 16, 32, 2, dtype=COMPLEX)
    for ue in range(9):
        channel[ue, :, :, 2 * ue, 0] = 1000
        channel[ue, :, :, 2 * ue + 1, 1] = 1000
    estimates = replace(estimates, effective_channel=channel)
    members = tuple(AllocationMember(ue, ue, 0, 2 if ue < 7 else 1, 0) for ue in range(8))
    layout = replace(state.layout, groups=(replace(state.layout.groups[0], members=members),))
    inputs["olla_offsets"] = torch.ones(9, 16, dtype=REAL)
    inputs["delivered_average"] = torch.ones(9, dtype=REAL)
    search = AllocationSearch(estimates, **inputs, borrow_readonly=borrow_readonly)
    return search.evaluate_layout(layout), estimates, inputs, harq, search


@pytest.mark.parametrize("borrow_readonly", [False, True])
def test_sixteenth_layer_is_allowed_but_seventeenth_is_rejected_without_evaluation(
    monkeypatch: pytest.MonkeyPatch, borrow_readonly: bool
) -> None:
    state, estimates, inputs, harq, search = _sixteen_layer_fixture(borrow_readonly=borrow_readonly)
    candidate = replace(state.layout.groups[0].members[-1], rank=2)

    full = search.try_add_layer(state, 0, candidate, harq=harq)

    assert full is not None
    assert full.allocations[0] is not None
    assert _required(full.allocations[0]).sum_pf > _required(state.allocations[0]).sum_pf
    assert sum(m.rank for m in full.layout.groups[0].members) == 16
    assert sum(m.rank for m in state.layout.groups[0].members) == 15
    assert (
        new_data_candidates(
            full.layout,
            0,
            ue_ids=torch.arange(9),
            new_processes=torch.zeros(9, dtype=torch.long),
            buffer_bits=torch.ones(9),
            harq_status=torch.ones(9, dtype=torch.long),
            layer_limits=inputs["layer_limits"].for_estimates(estimates),
        )
        == ()
    )
    monkeypatch.setattr(
        "aerial_sls.scheduler.baseline.pairing.evaluate_allocation", _reject_evaluation
    )
    another = AllocationMember(8, 8, 0, 1, 0)
    assert search.try_add_layer(full, 0, another, harq=harq) is None
    assert full.allocations[0].precoder.shape[-1] == 16


def test_two_layer_ue_limit_holds_even_with_extra_channel_columns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state, _, estimates, inputs, harq, search = _pairing_fixture()
    candidate = replace(state.layout.groups[0].members[0], rank=2)
    state = search.try_add_layer(state, 0, candidate, harq=harq)
    assert state is not None
    channel = torch.zeros(3, 3, 16, 4, 3, dtype=COMPLEX)
    channel[..., :2] = estimates.effective_channel
    estimates = replace(estimates, effective_channel=channel)
    search = AllocationSearch(estimates, **inputs)
    state = search.evaluate_layout(state.layout)
    assert state.allocations[0] is not None
    monkeypatch.setattr(
        "aerial_sls.scheduler.baseline.pairing.evaluate_allocation", _reject_evaluation
    )

    assert search.try_add_layer(state, 0, replace(candidate, rank=3), harq=harq) is None
    assert state.layout.groups[0].members[0].rank == 2


def test_port_capacity_rejects_overloaded_layouts_and_additions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state, candidate, estimates, inputs, harq, _ = _pairing_fixture()
    estimates = replace(estimates, effective_channel=estimates.effective_channel[..., :1, :])
    search = AllocationSearch(estimates, **inputs)
    state = search.evaluate_layout(state.layout)
    monkeypatch.setattr(
        "aerial_sls.scheduler.baseline.pairing.evaluate_allocation", _reject_evaluation
    )

    assert search.try_add_layer(state, 0, candidate, harq=harq) is None
    overloaded = replace(
        state.layout.groups[0], members=(*state.layout.groups[0].members, candidate)
    )
    with pytest.raises(ValueError, match="exceeds its spatial-layer or UE limits"):
        search.evaluate_layout(replace(state.layout, groups=(overloaded,)))


def test_harq_partner_reuse_respects_layer_limits_without_changing_original_rank() -> None:
    first = _transmission(0, 0, [8])
    second = _transmission(1, 0, [8], partners=[[_ref(first)]])

    layout = _restore(first, second, bandwidth=16, layer_limits=LayerLimits(2, 2, 64))

    assert _members(layout) == [[(0, 0)], [(1, 0)]]
    assert [g.members[0].rank for g in layout.groups] == [2, 2]
    assert layout.groups[1].members[0].harq == second.identity
    assert layout.deferred_harq == ()


def test_harq_capacity_failure_defers_whole_process_then_tries_the_next() -> None:
    first = _transmission(0, 0, [12])
    second = _transmission(1, 0, [12], partners=[[_ref(first)]])
    following = _transmission(2, 0, [4])

    layout = _restore(first, second, following, bandwidth=16, layer_limits=LayerLimits(2, 2, 64))

    assert _members(layout) == [[(0, 0)], [(2, 0)]]
    assert layout.deferred_harq == (second.identity,)
    assert layout.groups[0].members[0].harq == first.identity
    assert second.allocations[0].prb_length == 12


def test_scheduler_restoration_uses_configured_limit_and_preserves_deferred_history() -> None:
    original = _transmission(0, 0, [8])

    context, _, layout = _initialize([original], parameters={"max_layers_per_allocation": 1})

    assert layout.deferred_harq == (original.identity,)
    assert layout.groups == ()
    assert context.link.harq.allocation_history is not None
    assert context.link.harq.allocation_history.get(original.identity) is original
    assert bool(context.link.harq.process_occupied[0, 0])
    assert int(context.link.harq.rank[0, 0]) == 2

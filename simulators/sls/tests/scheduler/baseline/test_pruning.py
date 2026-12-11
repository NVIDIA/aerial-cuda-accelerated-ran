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

"""Pruning updates joint estimates while preserving other processes and PRB geometry."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
import torch

from aerial_sls.scheduler.baseline.frequency_evaluation import FrequencyLayoutEvaluation
from aerial_sls.scheduler.baseline.group_evaluation import AllocationEvaluation
from aerial_sls.scheduler.baseline.groups import AllocationGroup, AllocationMember, FrequencyLayout
from aerial_sls.scheduler.baseline.pairing import AllocationSearch
from aerial_sls.scheduler.baseline.rank_evaluation import RankEstimates
from aerial_sls.state import HarqState

from ._types import _required, _SearchInputs
from .test_harq_layout import _transmission
from .test_pairing import _group, _pairing_fixture, _retain

REAL = torch.float32


def _fixture(
    *, empty_after: bool = False, harq_peer: bool = False, borrow_readonly: bool = False
) -> tuple[FrequencyLayoutEvaluation, RankEstimates, _SearchInputs, HarqState, AllocationSearch]:
    _, _, estimates, inputs, harq, _ = _pairing_fixture()
    own = AllocationMember(0, 0, 3, 1, 0)
    first = _group(0, 8, AllocationMember(1, 1, 0, 1, 0), own)
    peer = AllocationMember(2, 2, 0, 1, 0)
    if harq_peer:
        original = _transmission(2, 0, [24])
        _retain(harq, original)
        peer = replace(peer, harq=original.identity, original_allocation_index=0)
    second = _group(8, 24, own, *(() if empty_after else (peer,)))
    search = AllocationSearch(estimates, **inputs, borrow_readonly=borrow_readonly)
    state = search.evaluate_layout(FrequencyLayout((first, second), 48))
    return state, estimates, inputs, harq, search


def _prune(
    search: AllocationSearch, state: FrequencyLayoutEvaluation, harq: HarqState, *, keep: int = 0
) -> FrequencyLayoutEvaluation | None:
    return search.try_retain_single_allocation(
        state, group_index=keep, ue_id=0, process_id=3, harq=harq
    )


def test_pruning_recomputes_remaining_members_but_preserves_other_groups_and_processes() -> None:
    state, estimates, inputs, harq, search = _fixture()
    whole_tbs = tuple(
        search.evaluate_transport_block(state, ue_id=ue, process_id=process)
        for ue, process in ((0, 3), (1, 0), (2, 0))
    )
    state = replace(state, new_tb_evaluations=whole_tbs)
    assert state.allocations[1] is not None
    sinr_before = state.allocations[1].sinr.clone()

    pruned = _prune(search, state, harq)

    assert pruned is not None
    assert pruned.new_tb_evaluations is None
    assert state.new_tb_evaluations is whole_tbs
    assert pruned.layout.groups[0] is state.layout.groups[0]
    assert pruned.allocations[0] is state.allocations[0]
    assert [(m.ue_id, m.process_id) for m in pruned.layout.groups[1].members] == [(2, 0)]
    assert pruned.allocations[1] is not None
    assert pruned.allocations[1].group is pruned.layout.groups[1]
    assert pruned.allocations[1].precoder.shape == (24, 4, 1)
    torch.testing.assert_close(pruned.allocations[1].sinr, torch.full((24, 1), 36.0, dtype=REAL))
    assert pruned.allocations[1].sum_pf == float(pruned.allocations[1].supported_tbs[0])
    torch.testing.assert_close(state.allocations[1].sinr, sinr_before, rtol=0, atol=0)
    assert len(state.layout.groups[1].members) == 2


def test_empty_allocation_retains_its_position_without_a_stale_evaluation() -> None:
    state, estimates, inputs, harq, search = _fixture(empty_after=True)

    pruned = _prune(search, state, harq)

    assert pruned is not None
    assert len(pruned.layout.groups) == 2
    assert pruned.layout.groups[1].members == ()
    assert (pruned.layout.groups[1].prb_start, pruned.layout.groups[1].prb_length) == (8, 24)
    assert pruned.allocations[1] is None
    assert pruned.layout.occupied_prbs == 8


def test_pruning_uses_raw_harq_sinr_when_olla_category_changes() -> None:
    state, estimates, inputs, harq, search = _fixture(harq_peer=True)
    inputs["olla_offsets"][2, 0] = 1e-6
    search = AllocationSearch(estimates, **inputs)
    state = search.evaluate_layout(state.layout)
    original = state.layout.groups[1].members[1].harq
    assert original is not None
    assert search.supports_harq(state, original, harq=harq)

    pruned = _prune(search, state, harq)
    assert pruned is not None
    assert search.supports_harq(pruned, original, harq=harq)
    assert state.layout.groups[1].members[1].harq is original
    assert len(state.layout.groups[1].members) == 2


def test_pruning_rejects_a_loss_of_raw_harq_support(monkeypatch: pytest.MonkeyPatch) -> None:
    state, _, _, harq, search = _fixture(harq_peer=True)
    original = state.layout.groups[1].members[1].harq
    assert original is not None
    assert search.supports_harq(state, original, harq=harq)
    evaluate = search.evaluate_allocation

    def degraded(group: AllocationGroup) -> AllocationEvaluation | None:
        result = evaluate(group)
        assert result is not None
        return replace(result, harq_sinr=torch.full_like(result.harq_sinr, 1e-6))

    monkeypatch.setattr(search, "evaluate_allocation", degraded)

    assert _prune(search, state, harq) is None
    assert len(state.layout.groups[1].members) == 2


@pytest.mark.parametrize("recycled", [False, True])
def test_pruning_checks_live_harq_identity(recycled: bool) -> None:
    state, _, _, harq, search = _fixture(harq_peer=True)
    identity = state.layout.groups[1].members[1].harq
    assert identity is not None
    harq.release_process(identity.ue_id, identity.process_id)
    if recycled:
        _retain(harq, _transmission(identity.ue_id, identity.process_id, [24], slot=4))

    assert _prune(search, state, harq) is None


@pytest.mark.parametrize("borrow_readonly", [False, True])
def test_pruning_reuses_snapshot_after_caller_changes_olla_and_pf(borrow_readonly: bool) -> None:
    state, _, inputs, harq, search = _fixture(borrow_readonly=borrow_readonly)
    reference = _prune(search, state, harq)
    inputs["olla_offsets"].zero_()
    inputs["delivered_average"].fill_(1000)

    pruned = _prune(search, state, harq)

    assert pruned is not None and reference is not None
    actual, expected = pruned.allocations[1], reference.allocations[1]
    for name in ("sinr", "harq_sinr", "supported_mcs", "supported_tbs"):
        torch.testing.assert_close(getattr(actual, name), getattr(expected, name), rtol=0, atol=0)
    assert _required(actual).sum_pf == _required(expected).sum_pf
    assert search.evaluate_transport_block(pruned, ue_id=2, process_id=0) == (
        search.evaluate_transport_block(reference, ue_id=2, process_id=0)
    )


def test_run_and_harq_evaluation_reject_scores_from_another_session() -> None:
    state, estimates, inputs, harq, search = _fixture(harq_peer=True)
    other = AllocationSearch(estimates, **inputs)

    with pytest.raises(ValueError, match="evaluated by this search"):
        other.evaluate_transport_block(state, ue_id=0, process_id=3)
    with pytest.raises(ValueError, match="evaluated by this search"):
        other.supports_harq(state, _required(state.layout.groups[1].members[1].harq), harq=harq)


def test_pruning_must_not_disconnect_new_data_from_the_same_ues_retransmission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state, estimates, inputs, harq, search = _fixture()
    original = _transmission(0, 0, [8])
    _retain(harq, original)
    old = AllocationMember(0, 0, 0, 1, 0, original.identity, 0)
    new = AllocationMember(0, 0, 3, 1, 0)
    groups = (_group(0, 8, old), _group(8, 24, new), _group(32, 8, new))
    layout = replace(state.layout, groups=groups)
    search = AllocationSearch(estimates, **inputs)
    state = search.evaluate_layout(layout)

    def reject_evaluation(*args: Any, **kwargs: Any) -> None:
        pytest.fail("a geometry rejection must precede reevaluation")

    monkeypatch.setattr(search, "evaluate_allocation", reject_evaluation)

    assert _prune(search, state, harq, keep=2) is None
    assert state.layout.groups[0].members[0].harq is original.identity


def test_failed_joint_reevaluation_rejects_pruning_without_replacing_current_estimates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state, estimates, inputs, harq, search = _fixture()
    original = state.allocations[1]
    monkeypatch.setattr(
        search,
        "evaluate_allocation",
        lambda *args, **kwargs: None,
    )

    assert _prune(search, state, harq) is None
    assert state.allocations[1] is original
    assert [(m.ue_id, m.process_id) for m in state.layout.groups[1].members] == [(0, 3), (2, 0)]

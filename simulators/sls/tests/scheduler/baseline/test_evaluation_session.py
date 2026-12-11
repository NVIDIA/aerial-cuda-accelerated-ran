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

"""Admission compares scores from one fixed context, including mutable tensor inputs."""

from __future__ import annotations

import weakref
from copy import deepcopy
from dataclasses import fields, replace
from typing import Any

import pytest
import torch

from aerial_sls.link_adaptation.illa import ILLA
from aerial_sls.scheduler.baseline.frequency_evaluation import FrequencyLayoutEvaluation
from aerial_sls.scheduler.baseline.group_evaluation import evaluate_allocation
from aerial_sls.scheduler.baseline.groups import AllocationMember
from aerial_sls.scheduler.baseline.pairing import AllocationSearch
from aerial_sls.scheduler.baseline.scheduler import BaselinePfScheduler

from .test_harq_layout import _transmission
from .test_pairing import _pairing_fixture, _retain


def test_changed_pf_denominator_requires_reevaluation_before_admission() -> None:
    state, candidate, estimates, inputs, harq, original = _pairing_fixture()
    changed = inputs | {"delivered_average": torch.full_like(inputs["delivered_average"], 1000)}
    search = AllocationSearch(estimates, **changed)

    with pytest.raises(ValueError, match="evaluated by this search"):
        search.try_add_layer(state, 0, candidate, harq=harq)

    fresh = search.evaluate_layout(state.layout)
    accepted = search.try_add_layer(fresh, 0, candidate, harq=harq)
    original_accepted = original.try_add_layer(state, 0, candidate, harq=harq)

    assert accepted is not None and original_accepted is not None
    assert state.allocations[0] is not None
    assert fresh.allocations[0] is not None
    assert accepted.allocations[0] is not None
    assert state.allocations[0].sum_pf == pytest.approx(1000 * fresh.allocations[0].sum_pf)
    assert (
        fresh.allocations[0].sum_pf < accepted.allocations[0].sum_pf < state.allocations[0].sum_pf
    )
    assert original_accepted.allocations[0] is not None
    assert original_accepted.allocations[0].sum_pf == pytest.approx(
        1000 * accepted.allocations[0].sum_pf
    )


@pytest.mark.parametrize("unbound", [False, True], ids=["another-session", "unbound-state"])
def test_equal_settings_do_not_allow_a_state_to_bypass_session_ownership(unbound: bool) -> None:
    state, candidate, estimates, inputs, harq, search = _pairing_fixture()
    if unbound:
        state = FrequencyLayoutEvaluation(state.layout, state.allocations)
    else:
        search = AllocationSearch(estimates, **inputs)

    with pytest.raises(ValueError, match="evaluated by this search"):
        search.try_add_layer(state, 0, candidate, harq=harq)


@pytest.mark.parametrize("operation", ["pair_layout", "prune_allocations"])
@pytest.mark.parametrize("empty", [False, True], ids=["occupied-layout", "empty-layout"])
@pytest.mark.parametrize("unbound", [False, True], ids=["another-search", "unbound-state"])
def test_search_operations_reject_foreign_states_before_candidate_work(
    monkeypatch: pytest.MonkeyPatch, operation: str, empty: bool, unbound: bool
) -> None:
    state, _, estimates, inputs, harq, original = _pairing_fixture()
    if empty:
        state = original.evaluate_layout(replace(state.layout, groups=()))
    if unbound:
        state = FrequencyLayoutEvaluation(state.layout, state.allocations)
        search = original
    else:
        search = AllocationSearch(estimates, **inputs)

    def unexpected_work(*args: Any, **kwargs: Any) -> None:
        pytest.fail("search ownership must be checked before candidates or scores")

    monkeypatch.setattr(
        "aerial_sls.scheduler.baseline.pairing.new_data_candidates", unexpected_work
    )
    monkeypatch.setattr(search, "evaluate_transport_block", unexpected_work)

    candidate_inputs = (
        dict(
            ue_ids=torch.arange(3),
            new_processes=torch.zeros(3, dtype=torch.long),
            buffer_bits=torch.ones(3),
            harq_status=torch.ones(3, dtype=torch.long),
        )
        if operation == "pair_layout"
        else {}
    )

    with pytest.raises(ValueError, match="evaluated by this search"):
        getattr(search, operation)(state, **candidate_inputs, harq=harq)


def test_search_accepts_its_own_empty_layout_without_creating_transmissions() -> None:
    state, _, _, _, harq, search = _pairing_fixture()
    state = search.evaluate_layout(replace(state.layout, groups=()))

    paired = search.pair_layout(
        state,
        ue_ids=torch.arange(3),
        new_processes=torch.zeros(3, dtype=torch.long),
        buffer_bits=torch.ones(3),
        harq_status=torch.ones(3, dtype=torch.long),
        harq=harq,
    )
    pruned = search.prune_allocations(paired, harq=harq)

    assert paired is state
    assert state.new_tb_evaluations is None
    assert pruned.layout is state.layout
    assert pruned.allocations is state.allocations
    assert pruned.new_tb_evaluations == ()


def test_results_do_not_keep_the_search_context_alive() -> None:
    state, candidate, _, _, harq, search = _pairing_fixture()
    paired = search.try_add_layer(state, 0, candidate, harq=harq)
    assert paired is not None
    result = search.prune_allocations(paired, harq=harq)
    search_reference = weakref.ref(search)

    del search

    assert search_reference() is None
    assert result.layout is paired.layout
    assert result.allocations is paired.allocations
    assert result.new_tb_evaluations


def test_layer_admission_invalidates_whole_tb_estimates_without_changing_prior_result() -> None:
    state, candidate, _, _, harq, search = _pairing_fixture()
    evaluated = search.prune_allocations(state, harq=harq)
    before = evaluated.new_tb_evaluations

    paired = search.try_add_layer(evaluated, 0, candidate, harq=harq)

    assert paired is not None and paired.new_tb_evaluations is None
    assert evaluated.new_tb_evaluations is before
    assert len(evaluated.layout.groups[0].members) == 1
    finalized = search.finalize_transmissions(paired, harq=harq)
    assert finalized.new_tb_evaluations is not None
    assert [(tb.ue_id, tb.process_id) for tb in finalized.new_tb_evaluations] == [(0, 0), (1, 0)]
    assert finalized.new_tb_evaluations == tuple(
        search.evaluate_transport_block(finalized, ue_id=ue, process_id=0) for ue in (0, 1)
    )
    assert before is not None
    assert finalized.new_tb_evaluations[0] != before[0]


@pytest.mark.parametrize("unbound", [False, True], ids=["another-session", "unbound-evaluation"])
def test_layout_rejects_allocation_scores_from_another_context(unbound: bool) -> None:
    state, _, estimates, inputs, _, _ = _pairing_fixture()
    changed = inputs | {"delivered_average": torch.full_like(inputs["delivered_average"], 1000)}
    if unbound:
        evaluations = (
            evaluate_allocation(
                state.layout.groups[0],
                estimates,
                olla_offsets=changed["olla_offsets"],
                delivered_average=changed["delivered_average"],
                illa=changed["illa"],
                phy=changed["phy"],
                regularization=changed["regularization"],
                target_bler=changed["target_bler"],
                ce_error_adjust=changed["ce_error_adjust"],
            ),
        )
    else:
        evaluations = (
            AllocationSearch(estimates, **changed).evaluate_layout(state.layout).allocations
        )

    with pytest.raises(ValueError, match="index 0.*another search"):
        replace(state, allocations=evaluations)


@pytest.mark.parametrize("source", ["pf", "olla", "channel", "phy"])
@pytest.mark.parametrize("before_initial_evaluation", [False, True])
def test_caller_tensor_mutations_do_not_change_session_scores(
    source: str, before_initial_evaluation: bool
) -> None:
    baseline, candidate, estimates, inputs, harq, original = _pairing_fixture()
    inputs = inputs | {"phy": deepcopy(inputs["phy"])}
    search = AllocationSearch(estimates, **inputs)
    state = None if before_initial_evaluation else search.evaluate_layout(baseline.layout)
    reference = original.try_add_layer(baseline, 0, candidate, harq=harq)
    tensors = {
        "pf": inputs["delivered_average"],
        "olla": inputs["olla_offsets"],
        "channel": estimates.effective_channel,
        "phy": inputs["phy"].tbs_by_prb_count,
    }
    tensors[source].fill_(1000 if source == "pf" else 0)
    if state is None:
        state = search.evaluate_layout(baseline.layout)

    accepted = search.try_add_layer(state, 0, candidate, harq=harq)

    assert accepted is not None and reference is not None
    assert state.allocations[0] is not None
    assert baseline.allocations[0] is not None
    assert state.allocations[0].sum_pf == baseline.allocations[0].sum_pf
    assert accepted.allocations[0] is not None
    assert reference.allocations[0] is not None
    assert accepted.allocations[0].sum_pf == reference.allocations[0].sum_pf
    for name in ("precoder", "sinr", "harq_sinr", "supported_mcs", "supported_tbs"):
        torch.testing.assert_close(
            getattr(accepted.allocations[0], name),
            getattr(reference.allocations[0], name),
            rtol=0,
            atol=0,
        )


class _ScaledILLA(ILLA):
    def __init__(self) -> None:
        self.tbs_scale = 1.0

    def batched_pooled_sinr_to_mcs_to_tbs(
        self, *args: Any, **kwargs: Any
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mcs, tbs = super().batched_pooled_sinr_to_mcs_to_tbs(*args, **kwargs)
        return mcs, tbs * self.tbs_scale


@pytest.mark.parametrize("borrow_readonly", [False, True])
def test_link_adaptation_settings_are_captured_before_evaluation(borrow_readonly: bool) -> None:
    baseline, candidate, estimates, inputs, harq, _ = _pairing_fixture()
    illa = _ScaledILLA()
    search = AllocationSearch(
        estimates, **(inputs | {"illa": illa}), borrow_readonly=borrow_readonly
    )
    illa.tbs_scale = 0.0

    state = search.evaluate_layout(baseline.layout)
    accepted = search.try_add_layer(state, 0, candidate, harq=harq)

    assert state.allocations[0] is not None
    assert baseline.allocations[0] is not None
    assert state.allocations[0].sum_pf == baseline.allocations[0].sum_pf
    assert accepted is not None
    fresh = AllocationSearch(
        estimates, **(inputs | {"illa": illa}), borrow_readonly=borrow_readonly
    )
    fresh_allocation = fresh.evaluate_layout(baseline.layout).allocations[0]
    assert fresh_allocation is not None
    assert fresh_allocation.sum_pf == 0


@pytest.mark.parametrize("with_harq", [False, True])
@pytest.mark.parametrize("borrow_readonly", [False, True])
def test_adjustment_policy_is_fixed_for_initial_and_candidate_evaluations(
    with_harq: bool, borrow_readonly: bool
) -> None:
    calls = []

    class CompensatedScheduler(BaselinePfScheduler):
        def __init__(self) -> None:
            self.weight = 0.5

        def _compensate(
            self, sinr_post_zf: torch.Tensor, *, srs_sinr: torch.Tensor | None, band: list[int]
        ) -> torch.Tensor:
            calls.append((srs_sinr, tuple(band), sinr_post_zf.shape[-1]))
            return sinr_post_zf * self.weight

    baseline, candidate, estimates, inputs, harq, original = _pairing_fixture(harq=with_harq)
    scheduler = CompensatedScheduler()
    inputs = inputs | {"ce_error_adjust": scheduler._compensate}
    search = AllocationSearch(estimates, **inputs, borrow_readonly=borrow_readonly)
    state = search.evaluate_layout(baseline.layout)
    scheduler.weight = 0.001

    accepted = search.try_add_layer(state, 0, candidate, harq=harq)
    reference = original.try_add_layer(baseline, 0, candidate, harq=harq)

    assert accepted is not None and reference is not None
    assert calls == [
        (None, (0,) * 8 + (1,) * 16 + (2,) * 8, 1),
        (None, (0,) * 8 + (1,) * 16 + (2,) * 8, 2),
    ]
    for adjusted, unadjusted in ((state, baseline), (accepted, reference)):
        assert adjusted.allocations[0] is not None
        assert unadjusted.allocations[0] is not None
        torch.testing.assert_close(
            adjusted.allocations[0].sinr, unadjusted.allocations[0].sinr * 0.5
        )
        torch.testing.assert_close(
            adjusted.allocations[0].harq_sinr, unadjusted.allocations[0].harq_sinr, rtol=0, atol=0
        )
        assert adjusted.allocations[0].sum_pf < unadjusted.allocations[0].sum_pf
    fresh = AllocationSearch(estimates, **inputs, borrow_readonly=borrow_readonly).evaluate_layout(
        baseline.layout
    )
    assert fresh.allocations[0] is not None
    assert baseline.allocations[0] is not None
    torch.testing.assert_close(fresh.allocations[0].sinr, baseline.allocations[0].sinr * 0.001)


def test_accepted_state_preserves_search_provenance_for_later_additions() -> None:
    state, candidate, _, _, harq, search = _pairing_fixture()
    first = search.try_add_layer(state, 0, candidate, harq=harq)
    assert first is not None

    second = search.try_add_layer(first, 0, AllocationMember(2, 2, 0, 1, 0), harq=harq)

    assert second is not None
    assert [member.ue_id for member in second.layout.groups[0].members] == [0, 1, 2]
    assert first.allocations[0] is not None
    assert second.allocations[0] is not None
    assert second.allocations[0].sum_pf > first.allocations[0].sum_pf


@pytest.mark.parametrize("recycled", [False, True])
@pytest.mark.parametrize("borrow_readonly", [False, True])
def test_session_uses_current_harq_lifecycle_state(recycled: bool, borrow_readonly: bool) -> None:
    baseline, candidate, estimates, inputs, harq, _ = _pairing_fixture(harq=True)
    search = AllocationSearch(estimates, **inputs, borrow_readonly=borrow_readonly)
    state = search.evaluate_layout(baseline.layout)
    identity = state.layout.groups[0].members[0].harq
    assert search.try_add_layer(state, 0, candidate, harq=harq) is not None
    assert identity is not None
    harq.release_process(identity.ue_id, identity.process_id)
    if recycled:
        _retain(harq, _transmission(identity.ue_id, identity.process_id, [32], slot=4))

    assert search.try_add_layer(state, 0, candidate, harq=harq) is None


@pytest.mark.parametrize("with_harq", [False, True])
@pytest.mark.parametrize("usable_candidate", [False, True])
def test_readonly_borrowing_preserves_scores_decisions_and_inputs(
    with_harq: bool, usable_candidate: bool
) -> None:
    baseline, candidate, estimates, inputs, harq, _ = _pairing_fixture(harq=with_harq)
    if not usable_candidate:
        estimates.effective_channel[candidate.queue_index].mul_(1e-8)
    estimates_before, phy_before = deepcopy(estimates), deepcopy(inputs["phy"])
    copied = AllocationSearch(estimates, **inputs)
    borrowed = AllocationSearch(estimates, **inputs, borrow_readonly=True)
    assert borrowed._estimates is estimates
    assert borrowed._phy is inputs["phy"]
    assert borrowed._olla_offsets.data_ptr() != inputs["olla_offsets"].data_ptr()
    assert borrowed._delivered_average.data_ptr() != inputs["delivered_average"].data_ptr()
    inputs["olla_offsets"].zero_()
    inputs["delivered_average"].fill_(1000)

    before = [search.evaluate_layout(baseline.layout) for search in (copied, borrowed)]
    after = [
        search.try_add_layer(state, 0, candidate, harq=harq)
        for search, state in zip((copied, borrowed), before, strict=True)
    ]

    assert (after[0] is not None) == (after[1] is not None) == usable_candidate
    for first, second in (before, after) if usable_candidate else (before,):
        assert first is not None
        assert second is not None
        assert first.layout == second.layout
        first, second = first.allocations[0], second.allocations[0]
        assert first is not None
        assert second is not None
        assert first.sum_pf == second.sum_pf
        for name in ("precoder", "sinr", "harq_sinr", "supported_mcs", "supported_tbs"):
            torch.testing.assert_close(getattr(first, name), getattr(second, name), rtol=0, atol=0)
    for source, saved in ((estimates, estimates_before), (inputs["phy"], phy_before)):
        for item in fields(source):
            actual = getattr(source, item.name)
            expected = getattr(saved, item.name)
            if isinstance(actual, torch.Tensor):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            elif isinstance(actual, list) and actual and isinstance(actual[0], torch.Tensor):
                for actual_tensor, expected_tensor in zip(actual, expected, strict=True):
                    torch.testing.assert_close(actual_tensor, expected_tensor, rtol=0, atol=0)
            else:
                assert actual == expected
    with pytest.raises(ValueError, match="evaluated by this search"):
        borrowed.try_add_layer(before[0], 0, candidate, harq=harq)

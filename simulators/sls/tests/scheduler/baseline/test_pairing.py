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

"""Allocation search preserves shared HARQ state and physical PRB ranges."""

from __future__ import annotations

from dataclasses import replace
from typing import TypedDict

import pytest
import torch

from aerial_sls.harq.history import HarqAllocationHistory
from aerial_sls.harq.transmission import HarqTransmissionId, record_transmission
from aerial_sls.link_adaptation.illa import ILLA
from aerial_sls.phy import default_phy_params
from aerial_sls.scheduler.baseline.frequency import nominal_overlaps
from aerial_sls.scheduler.baseline.frequency_evaluation import FrequencyLayoutEvaluation
from aerial_sls.scheduler.baseline.group_evaluation import AllocationEvaluation
from aerial_sls.scheduler.baseline.groups import AllocationGroup, AllocationMember, FrequencyLayout
from aerial_sls.scheduler.baseline.limits import LayerLimits
from aerial_sls.scheduler.baseline.pairing import (
    AllocationSearch,
    new_data_candidates,
    supports_harq_transmission,
)
from aerial_sls.scheduler.baseline.rank_evaluation import RankEstimates
from aerial_sls.scheduler.baseline.scheduler import BaselinePfScheduler, TimeDomainSchedOutput
from aerial_sls.scheduler.baseline.writeback import write_allocations
from aerial_sls.scheduler.model import CellScheduleContext, PriorityResult
from aerial_sls.state import HarqState
from aerial_sls.traffic import ArrivalSchedule, FileArrival, detect_active_ues

from ._types import _required, _SearchInputs
from .test_harq_layout import _transmission
from .test_phase1 import _context, _params

COMPLEX = torch.complex64
REAL = torch.float32


def _group(start: int, length: int, *members: AllocationMember) -> AllocationGroup:
    return AllocationGroup(
        start,
        length,
        members,
        nominal_overlaps(start, length, allocation_size_rbs=16, max_rbs_scheduled=48),
    )


def _process_state() -> HarqState:
    p = _params()
    p.harq = replace(p.harq, mode="chase")
    return _context(p).link.harq


def _retain(
    harq: HarqState,
    original: HarqAllocationHistory,
    *,
    rank: int = 1,
    mcs: int = 8,
    coded_tbs: int = 500,
    payload_bits: int = 450,
) -> None:
    identity = original.identity
    record_transmission(
        harq,
        identity.ue_id,
        identity.process_id,
        slot=identity.initial_slot,
        rank=rank,
        mcs=mcs,
        coded_tbs=coded_tbs,
        payload_bits=payload_bits,
    )
    assert harq.allocation_history is not None
    harq.allocation_history.record(original)


def _harq_layout() -> tuple[HarqTransmissionId, FrequencyLayoutEvaluation, HarqState]:
    original = _transmission(0, 0, [8, 24])
    harq = _process_state()
    _retain(harq, original)
    groups = tuple(
        AllocationGroup(
            start,
            width,
            (AllocationMember(0, 0, 0, 1, 0, original.identity, index),),
            nominal_overlaps(start, width, allocation_size_rbs=16, max_rbs_scheduled=48),
        )
        for index, (start, width) in enumerate([(0, 8), (8, 24)])
    )
    evaluations = tuple(
        AllocationEvaluation(
            group=group,
            precoder=torch.ones(group.prb_length, 1, 1, dtype=COMPLEX),
            sinr=torch.full((group.prb_length, 1), 50.0, dtype=REAL),
            harq_sinr=torch.full((group.prb_length, 1), 50.0, dtype=REAL),
            supported_mcs=torch.tensor([20]),
            supported_tbs=torch.tensor([1000.0], dtype=REAL),
            sum_pf=1000.0,
        )
        for group in groups
    )
    return (
        original.identity,
        FrequencyLayoutEvaluation(FrequencyLayout(groups, 48), evaluations),
        harq,
    )


def _supports(
    state: FrequencyLayoutEvaluation, original: HarqTransmissionId, harq: HarqState
) -> bool:
    return supports_harq_transmission(
        state, original, harq=harq, phy=default_phy_params(), target_bler=0.1
    )


def test_original_mcs_must_be_supported_over_all_allocations_and_frequency_instances() -> None:
    original, state, harq = _harq_layout()

    assert _supports(state, original, harq)
    second = replace(
        _required(state.allocations[1]),
        harq_sinr=torch.tensor([[50.0]] * 8 + [[1e-4]] * 16, dtype=REAL),
    )
    degraded = replace(state, allocations=(state.allocations[0], second))
    assert not _supports(degraded, original, harq)
    assert _supports(state, original, harq)


def test_incomplete_harq_support_cannot_be_approved_using_only_the_available_samples() -> None:
    original, state, harq = _harq_layout()
    incomplete = FrequencyLayoutEvaluation(
        replace(state.layout, groups=state.layout.groups[:1]), state.allocations[:1]
    )

    assert not _supports(incomplete, original, harq)
    assert not _supports(replace(state, allocations=(state.allocations[0], None)), original, harq)


@pytest.mark.parametrize("invalid_sinr", [torch.nan, torch.inf, -1.0])
def test_harq_validation_rejects_invalid_sinr(
    monkeypatch: pytest.MonkeyPatch, invalid_sinr: float
) -> None:
    original, state, harq = _harq_layout()
    first = state.allocations[0]
    assert first is not None
    invalid = replace(first, harq_sinr=torch.full_like(first.harq_sinr, invalid_sinr))
    state = replace(state, allocations=(invalid, *state.allocations[1:]))
    monkeypatch.setattr(
        "aerial_sls.scheduler.baseline.pairing.eesm_bler",
        lambda *args, **kwargs: pytest.fail("Invalid SINR must be rejected before BLER evaluation"),
    )

    assert not _supports(state, original, harq)


def test_original_mcs_is_checked_directly_even_if_a_higher_mcs_is_supported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original, state, harq = _harq_layout()
    bler = torch.zeros(default_phy_params().mcs_table.shape[0], dtype=REAL)
    bler[int(harq.mcs[original.ue_id, original.process_id])] = 0.2
    monkeypatch.setattr(
        "aerial_sls.scheduler.baseline.pairing.eesm_bler", lambda *args, **kwargs: bler
    )

    assert not _supports(state, original, harq)


@pytest.mark.parametrize("recycled", [False, True])
def test_harq_protection_rejects_released_or_recycled_process_identity(recycled: bool) -> None:
    identity, state, harq = _harq_layout()
    assert _supports(state, identity, harq)

    harq.release_process(identity.ue_id, identity.process_id)
    if recycled:
        _retain(harq, _transmission(identity.ue_id, identity.process_id, [8, 24], slot=4))

    assert not _supports(state, identity, harq)


def _pairing_fixture(
    *, harq: bool = False, incumbents: int = 1
) -> tuple[
    FrequencyLayoutEvaluation,
    AllocationMember,
    RankEstimates,
    _SearchInputs,
    HarqState,
    AllocationSearch,
]:
    process_state = _process_state()
    channel = torch.zeros(3, 3, 16, 4, 2, dtype=COMPLEX)
    for row in range(3):
        channel[row, :, :, row, 0] = 6
        channel[row, :, :, 3, 1] = 6
    estimates = RankEstimates(
        channel,
        torch.zeros(3, 2, 3, 16, 2),
        torch.zeros(3, 2, 3, dtype=torch.long),
        torch.zeros(3, 2, 3),
    )
    members = []
    for ue in range(incumbents):
        original = _transmission(ue, 0, [32]) if harq else None
        if original is not None:
            _retain(process_state, original)
        members.append(
            AllocationMember(
                ue,
                ue,
                0,
                1,
                0,
                original.identity if original is not None else None,
                0 if harq else None,
            )
        )
    group = AllocationGroup(
        8, 32, tuple(members), nominal_overlaps(8, 32, allocation_size_rbs=16, max_rbs_scheduled=48)
    )
    inputs = _SearchInputs(
        layer_limits=LayerLimits(2, 16, 64),
        olla_offsets=torch.ones(3, 4, dtype=REAL),
        delivered_average=torch.ones(3, dtype=REAL),
        illa=ILLA(),
        phy=default_phy_params(),
        regularization=1e-6,
        target_bler=0.1,
        ce_error_adjust=BaselinePfScheduler().ce_error_adjust,
    )
    layout = FrequencyLayout((group,), 48)
    search = AllocationSearch(estimates, **inputs)
    state = search.evaluate_layout(layout)
    candidate = AllocationMember(incumbents, incumbents, 0, 1, 0)
    return state, candidate, estimates, inputs, process_state, search


def _finalization_fixture(
    mode: str = "chase",
) -> tuple[
    CellScheduleContext,
    PriorityResult[TimeDomainSchedOutput] | None,
    FrequencyLayoutEvaluation,
    HarqAllocationHistory,
    AllocationSearch,
    FrequencyLayoutEvaluation,
]:
    p = _params()
    p.harq = replace(p.harq, mode=mode)
    p.traffic_model = 1
    context = _context(p)
    context.link.traffic.active_mask.zero_()
    arrivals = ArrivalSchedule(
        tuple(
            FileArrival(ue, ue, 0.0, 0, size, available_slot=0)
            for ue, size in enumerate([423, 500, 700])
        ),
        num_slots=p.num_slots,
    )
    detect_active_ues(context.link.traffic, p, 0, arrivals)
    original = _transmission(0, 0, [8])
    harq = context.link.harq
    _retain(harq, original, rank=2, coded_tbs=400, payload_bits=300)
    assert context.link.traffic.payload_state is not None
    selected = context.link.traffic.payload_state.select_payload(0, 300)
    context.link.traffic.commit_payload(original.identity, selected)
    result = BaselinePfScheduler().compute_priorities(context)
    _required(result).buffer_bits = context.link.traffic.file_size_remaining[:3].clone()
    _, _, estimates, inputs, harq, _ = _pairing_fixture()
    assert result is not None
    result.policy_state.rank_estimates = estimates
    harq = context.link.harq
    old = AllocationMember(0, 0, 0, 2, 0, original.identity, 0)
    own = AllocationMember(0, 0, 3, 1, 0)
    peer = AllocationMember(1, 1, 0, 1, 0)
    groups = (_group(0, 8, old), _group(8, 8, own, peer), _group(16, 16, peer, own))
    search = AllocationSearch(estimates, **inputs)
    state = search.evaluate_layout(FrequencyLayout(groups, p.max_rbs_scheduled))
    finalized = search.finalize_transmissions(state, harq=context.link.harq)
    harq = context.link.harq
    harq.process_occupied[0, 0] = True
    harq.num_attempts[0, 0] = 1
    harq.rank[0, 0] = 2
    harq.mcs[0, 0] = 8
    harq.sinr_rows[0, 0], harq.sinr_cols[0, 0] = 8, 2
    harq.sinr_buffer[0, 0, :8, :2] = 1
    harq.allocation_mask[0, 0, 0] = True
    return context, result, finalized, original, search, state


@pytest.mark.parametrize("evaluation_count", [0, 2])
def test_evaluated_layout_requires_one_evaluation_entry_per_group(evaluation_count: int) -> None:
    state, _, _, _, _, _ = _pairing_fixture()

    with pytest.raises(ValueError, match="number of layout groups"):
        FrequencyLayoutEvaluation(state.layout, state.allocations * evaluation_count)


@pytest.mark.parametrize(
    "mismatch", ["membership", "member_order", "prb_start", "prb_length", "frequency_overlaps"]
)
def test_evaluated_layout_rejects_group_mismatches(mismatch: str) -> None:
    state, _, _, _, _, _ = _pairing_fixture(incumbents=2)
    group = state.layout.groups[0]
    changes = {
        "membership": {"members": group.members[:1]},
        "member_order": {"members": tuple(reversed(group.members))},
        "prb_start": {"prb_start": 0},
        "prb_length": {"prb_length": 16},
        "frequency_overlaps": {"frequency_overlaps": group.frequency_overlaps[:1]},
    }
    evaluation = replace(_required(state.allocations[0]), group=replace(group, **changes[mismatch]))

    with pytest.raises(ValueError, match="index 0.*layout group"):
        replace(state, allocations=(evaluation,))


def test_evaluated_layout_rejects_reordered_evaluations() -> None:
    _, state, _ = _harq_layout()

    with pytest.raises(ValueError, match="index 0.*layout group"):
        replace(state, allocations=tuple(reversed(state.allocations)))


def test_stale_evaluation_cannot_hide_an_existing_layout_member() -> None:
    state, _, _, _, _, _ = _pairing_fixture()
    group = state.layout.groups[0]
    current_group = replace(group, members=(*group.members, AllocationMember(2, 2, 0, 1, 0)))

    with pytest.raises(ValueError, match="index 0.*layout group"):
        replace(state, layout=replace(state.layout, groups=(current_group,)))


def test_unavailable_evaluation_remains_valid_and_prevents_admission() -> None:
    state, candidate, _, _, harq, search = _pairing_fixture()
    unavailable = replace(state, allocations=(None,))

    assert search.try_add_layer(unavailable, 0, candidate, harq=harq) is None
    assert unavailable.layout is state.layout


def test_equal_groups_are_allowed_and_admission_preserves_canonical_members() -> None:
    state, candidate, _, _, harq, search = _pairing_fixture(incumbents=2)
    canonical = state.layout.groups[0]
    copied = replace(canonical, members=tuple(replace(member) for member in canonical.members))
    state = replace(state, allocations=(replace(_required(state.allocations[0]), group=copied),))

    accepted = search.try_add_layer(state, 0, candidate, harq=harq)

    assert accepted is not None
    updated = accepted.layout.groups[0]
    assert [member.ue_id for member in updated.members] == [0, 1, 2]
    assert all(updated.members[i] is member for i, member in enumerate(canonical.members))
    assert accepted.allocations[0] is not None
    assert accepted.allocations[0].group is updated
    assert state.layout.groups[0] is canonical
    assert state.allocations[0] is not None
    assert state.allocations[0].group is copied


@pytest.mark.parametrize(("channel_gain", "expected"), [(1.0, False), (6.0, True)])
@pytest.mark.parametrize("olla_weight", [0.001, 1.0, 1000.0])
def test_original_mcs_feasibility_is_independent_of_olla(
    channel_gain: float, expected: bool, olla_weight: float
) -> None:
    state, _, estimates, inputs, harq, _ = _pairing_fixture(harq=True)
    identity = state.layout.groups[0].members[0].harq
    estimates.effective_channel[0, :, :, 0, 0] = channel_gain
    inputs["olla_offsets"].fill_(olla_weight)

    evaluated = AllocationSearch(estimates, **inputs).evaluate_layout(state.layout)

    assert identity is not None
    assert _supports(evaluated, identity, harq) is expected
    assert evaluated.allocations[0] is not None
    torch.testing.assert_close(
        evaluated.allocations[0].sinr,
        torch.full((32, 1), channel_gain**2 * olla_weight, dtype=REAL),
    )


def test_protected_mixing_accepts_lower_supported_mcs_when_original_mcs_remains_feasible() -> None:
    state, candidate, estimates, inputs, harq, search = _pairing_fixture(harq=True)
    offsets_before = inputs["olla_offsets"].clone()
    pf_before = inputs["delivered_average"].clone()
    channel_before = estimates.effective_channel.clone()
    original = state.layout.groups[0].members[0].harq

    retained = {
        name: getattr(harq, name).clone()
        for name in ("initial_slot", "rank", "mcs", "coded_tbs", "payload_bits", "sinr_buffer")
    }
    accepted = search.try_add_layer(state, 0, candidate, harq=harq)

    assert accepted is not None
    before, after = state.allocations[0], accepted.allocations[0]
    assert _required(after).sum_pf > _required(before).sum_pf
    assert (
        int(harq.mcs[0, 0])
        <= int(_required(after).supported_mcs[0])
        < int(_required(before).supported_mcs[0])
    )
    assert original is not None
    assert supports_harq_transmission(
        accepted, original, harq=harq, phy=inputs["phy"], target_bler=0.1
    )
    assert accepted.layout.groups[0].members[0].harq is original
    assert len(state.layout.groups[0].members) == 1
    torch.testing.assert_close(inputs["olla_offsets"], offsets_before, rtol=0, atol=0)
    torch.testing.assert_close(inputs["delivered_average"], pf_before, rtol=0, atol=0)
    torch.testing.assert_close(estimates.effective_channel, channel_before, rtol=0, atol=0)
    for name, value in retained.items():
        assert torch.equal(getattr(harq, name), value)


def test_pf_gain_cannot_override_failure_of_any_original_harq_mcs() -> None:
    state, candidate, estimates, inputs, harq, _ = _pairing_fixture(harq=True, incumbents=2)
    second = state.layout.groups[0].members[1]
    assert state.allocations[0] is not None
    harq.mcs[second.ue_id, second.process_id] = state.allocations[0].supported_mcs[1]
    group = state.layout.groups[0]
    inputs["delivered_average"][2] = 1e-3
    search = AllocationSearch(estimates, **inputs)
    state = search.evaluate_layout(replace(state.layout, groups=(group,)))
    raw = search.evaluate_layout(
        replace(state.layout, groups=(replace(group, members=(*group.members, candidate)),)),
    )
    assert _required(raw.allocations[0]).sum_pf > _required(state.allocations[0]).sum_pf
    assert supports_harq_transmission(
        raw, _required(group.members[0].harq), harq=harq, phy=inputs["phy"], target_bler=0.1
    )
    assert not supports_harq_transmission(
        raw, _required(second.harq), harq=harq, phy=inputs["phy"], target_bler=0.1
    )

    assert search.try_add_layer(state, 0, candidate, harq=harq) is None
    assert state.layout.groups[0] is group


@pytest.mark.parametrize("gain", [-1, 0])
def test_pf_must_increase_strictly(monkeypatch: pytest.MonkeyPatch, gain: int) -> None:
    state, candidate, _, _, harq, search = _pairing_fixture()
    group = replace(state.layout.groups[0], members=(*state.layout.groups[0].members, candidate))
    raw = search.evaluate_layout(replace(state.layout, groups=(group,))).allocations[0]
    assert raw is not None
    assert state.allocations[0] is not None
    raw = replace(raw, sum_pf=state.allocations[0].sum_pf + gain)
    monkeypatch.setattr(
        "aerial_sls.scheduler.baseline.pairing.evaluate_allocation", lambda *args, **kwargs: raw
    )

    assert search.try_add_layer(state, 0, candidate, harq=harq) is None
    assert len(state.layout.groups[0].members) == 1


def test_rank_one_member_can_gain_one_layer_but_harq_rank_is_frozen() -> None:
    state, _, _, _, harq, search = _pairing_fixture()
    candidate = replace(state.layout.groups[0].members[0], rank=2)

    accepted = search.try_add_layer(state, 0, candidate, harq=harq)

    assert accepted is not None
    assert len(accepted.layout.groups[0].members) == 1
    assert accepted.layout.groups[0].members[0].rank == 2
    assert state.allocations[0] is not None
    assert accepted.allocations[0] is not None
    assert accepted.allocations[0].sum_pf > state.allocations[0].sum_pf

    harq_state, _, _, _, harq, harq_search = _pairing_fixture(harq=True)
    assert harq_search.try_add_layer(harq_state, 0, candidate, harq=harq) is None


class _CandidateInputs(TypedDict):
    ue_ids: torch.Tensor
    new_processes: torch.Tensor
    buffer_bits: torch.Tensor
    harq_status: torch.Tensor
    layer_limits: LayerLimits


def test_candidate_order_follows_tds_and_respects_new_process_eligibility() -> None:
    state, _, _, _, _, _ = _pairing_fixture()
    candidate_ids = torch.tensor([2, 0, 1])
    group = replace(
        state.layout.groups[0], members=(replace(state.layout.groups[0].members[0], queue_index=1),)
    )
    layout = replace(state.layout, groups=(group,))
    args = _CandidateInputs(
        ue_ids=candidate_ids,
        new_processes=torch.tensor([4, 0, 5]),
        buffer_bits=torch.ones(3),
        harq_status=torch.tensor([1, 1, 3]),
        layer_limits=LayerLimits(2, 4, 4),
    )

    candidates = new_data_candidates(layout, 0, **args)

    assert [(c.ue_id, c.queue_index, c.process_id, c.rank) for c in candidates] == [
        (2, 0, 4, 1),
        (0, 1, 0, 2),
    ]
    assert new_data_candidates(layout, 0, **args) == candidates
    deferred = replace(layout, deferred_harq=(_transmission(2, 2, [8]).identity,))
    assert [c.ue_id for c in new_data_candidates(deferred, 0, **args)] == [0]
    assert candidate_ids.tolist() == [2, 0, 1]


@pytest.mark.parametrize("mode", ["chase", "ir"])
def test_finalization_defers_unavailable_retry_only_allocation_before_writeback(mode: str) -> None:
    context, result, _, original, _, evaluation = _finalization_fixture(mode)
    _, _, estimates, inputs, _, _ = _pairing_fixture()
    estimates.effective_channel[0].zero_()
    group = evaluation.layout.groups[0]
    search = AllocationSearch(estimates, **inputs)
    state = search.evaluate_layout(FrequencyLayout((group,), context.params.max_rbs_scheduled))
    assert state.allocations == (None,)
    harq = context.link.harq
    before_harq = {
        name: value.clone() for name, value in vars(harq).items() if isinstance(value, torch.Tensor)
    }
    assert result is not None
    assert result.buffer_bits is not None
    before_buffer = result.buffer_bits.clone()
    before_traffic = context.link.traffic.file_size_remaining.clone()

    finalized = search.finalize_transmissions(state, harq=harq)

    assert finalized.new_tb_evaluations == ()
    assert finalized.layout.groups == (replace(group, members=()),)
    assert finalized.allocations == (None,)
    assert finalized.layout.deferred_harq == (original.identity,)
    write_allocations(context, result, finalized)
    assert bool((context.link.schedule.served_ues == -1).all())
    assert bool((context.link.schedule.served_processes == -1).all())
    assert context.link.schedule.frequency_instances is not None
    assert context.link.schedule.frequency_instances[context.cell] == []
    assert state.layout.groups == (group,)
    assert harq.allocation_history is not None
    assert harq.allocation_history.get(original.identity) is original
    for name, before in before_harq.items():
        torch.testing.assert_close(getattr(harq, name), before, rtol=0, atol=0)
    torch.testing.assert_close(result.buffer_bits, before_buffer, rtol=0, atol=0)
    torch.testing.assert_close(
        context.link.traffic.file_size_remaining, before_traffic, rtol=0, atol=0
    )


def _assert_deferred_retry_preserves_new_payload(
    context: CellScheduleContext,
    result: PriorityResult[TimeDomainSchedOutput],
    original: HarqAllocationHistory,
    finalized: FrequencyLayoutEvaluation,
    before: dict[str, torch.Tensor],
) -> None:
    assert finalized.layout.deferred_harq == (original.identity,)
    assert [(tb.ue_id, tb.process_id) for tb in _required(finalized.new_tb_evaluations)] == [(1, 0)]
    for group, evaluation in zip(finalized.layout.groups, finalized.allocations, strict=True):
        if group.prb_start == 0:
            assert group.members == ()
            assert evaluation is None
        else:
            assert evaluation is not None
            assert [member.ue_id for member in evaluation.group.members] == [1]
            assert evaluation.precoder.shape[-1] == 1
            assert bool((evaluation.supported_tbs > 0).all())

    write_allocations(context, result, finalized)

    schedule = context.link.schedule
    assert not bool((schedule.served_ues[context.cell] == 0).any())
    assert bool((schedule.served_ues[context.cell] == 1).any())
    assert result.buffer_bits is not None
    assert result.buffer_bits.tolist() == [123, 0, 700]
    assert context.link.traffic.file_size_remaining[:3].tolist() == [123, 500, 700]
    harq = context.link.harq
    assert harq.allocation_history is not None
    assert harq.allocation_history.get(original.identity) is original
    for name, tensor in before.items():
        torch.testing.assert_close(getattr(harq, name), tensor, rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["chase", "ir"])
@pytest.mark.parametrize("new_groups_first", [False, True])
def test_failed_retry_cleanup_removes_own_new_tb_from_every_group(
    mode: str, new_groups_first: bool
) -> None:
    context, result, _, original, _, evaluation = _finalization_fixture(mode)
    _, _, estimates, inputs, _, _ = _pairing_fixture()
    estimates.effective_channel[0, 0, :, :, 1].zero_()
    layout = evaluation.layout
    if new_groups_first:
        layout = replace(layout, groups=tuple(reversed(layout.groups)))
    search = AllocationSearch(estimates, **inputs)
    state = search.evaluate_layout(layout)
    retry_index = 2 if new_groups_first else 0
    assert state.allocations[retry_index] is None
    assert all(e is not None for i, e in enumerate(state.allocations) if i != retry_index)
    harq = context.link.harq
    harq.num_attempts[0, 0] = 2
    dates = harq.retransmission_slots[0, 0]
    dates.copy_(torch.arange(dates.numel(), device=dates.device) * 5 + 6)
    before = {
        name: value.clone() for name, value in vars(harq).items() if isinstance(value, torch.Tensor)
    }

    finalized = search.finalize_transmissions(state, harq=harq)
    cleaned = finalized

    assert cleaned.layout.deferred_harq == (original.identity,)
    assert all(member.ue_id == 1 for group in cleaned.layout.groups for member in group.members)
    assert result is not None
    _assert_deferred_retry_preserves_new_payload(context, result, original, finalized, before)
    assert state.layout == layout


@pytest.mark.parametrize("mode", ["chase", "ir"])
def test_invalid_retry_removes_own_new_tb(mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    context, result, _, original, _, evaluation = _finalization_fixture(mode)
    _, _, estimates, inputs, _, _ = _pairing_fixture()
    estimates.effective_channel[2].mul_(1e-10)
    groups = evaluation.layout.groups
    unusable = AllocationMember(2, 2, 0, 1, 0)
    retry_group = replace(groups[0], members=(*groups[0].members, unusable))
    search = AllocationSearch(estimates, **inputs)
    evaluate = search.evaluate_allocation

    def fail_without_partner(group: AllocationGroup) -> AllocationEvaluation | None:
        evaluation = evaluate(group)
        if evaluation is not None and group.members == groups[0].members:
            return None
        return evaluation

    monkeypatch.setattr(search, "evaluate_allocation", fail_without_partner)
    state = search.evaluate_layout(replace(evaluation.layout, groups=(retry_group, *groups[1:])))
    assert all(e is not None for e in state.allocations)
    assert state.allocations[0] is not None
    assert int(state.allocations[0].supported_mcs[-1]) == -1
    harq = context.link.harq
    assert search.supports_harq(state, original.identity, harq=harq)
    harq.num_attempts[0, 0] = 2
    dates = harq.retransmission_slots[0, 0]
    dates.copy_(torch.arange(dates.numel(), device=dates.device) * 5 + 6)
    before = {
        name: value.clone() for name, value in vars(harq).items() if isinstance(value, torch.Tensor)
    }

    finalized = search.finalize_transmissions(state, harq=harq)

    assert result is not None
    _assert_deferred_retry_preserves_new_payload(context, result, original, finalized, before)
    assert state.layout.groups[0] == retry_group


def test_failed_allocation_defers_whole_retransmission_without_shortening_its_history() -> None:
    _, _, estimates, inputs, harq, _ = _pairing_fixture()
    old = _transmission(0, 0, [16, 16])
    _retain(harq, old)
    first = AllocationMember(0, 0, 0, 1, 0, old.identity, 0)
    second = replace(first, original_allocation_index=1)
    new = AllocationMember(1, 1, 0, 1, 0)
    layout = FrequencyLayout(
        (_group(0, 16, first), _group(16, 16, second), _group(32, 16, new)), 48
    )
    estimates.effective_channel[0, 1].zero_()
    search = AllocationSearch(estimates, **inputs)
    state = search.evaluate_layout(layout)
    assert state.allocations[1] is None

    updated = search._remove_failed_allocations(state, harq=harq)

    assert [len(group.members) for group in updated.layout.groups] == [0, 0, 1]
    assert updated.allocations[:2] == (None, None)
    assert updated.layout.deferred_harq == (old.identity,)
    assert tuple(a.prb_length for a in old.allocations) == (16, 16)
    assert updated.layout.groups[2].prb_start == 32


def test_failed_allocation_cleanup_repeats_when_a_surviving_group_cannot_be_evaluated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, _, estimates, inputs, harq, _ = _pairing_fixture()
    old = _transmission(0, 0, [16, 16])
    _retain(harq, old)
    first = AllocationMember(0, 0, 0, 1, 0, old.identity, 0)
    second = replace(first, original_allocation_index=1)
    new = AllocationMember(1, 1, 0, 1, 0)
    unaffected = AllocationMember(2, 2, 0, 1, 0)
    groups = (
        _group(0, 16, first, new),
        _group(16, 16, second),
        _group(32, 16, unaffected),
    )
    estimates.effective_channel[0, 1].zero_()
    search = AllocationSearch(estimates, **inputs)
    evaluate = search.evaluate_allocation

    def fail_without_the_original_partner(group: AllocationGroup) -> AllocationEvaluation | None:
        if group.members == (new,):
            return None
        return evaluate(group)

    monkeypatch.setattr(search, "evaluate_allocation", fail_without_the_original_partner)
    state = search.evaluate_layout(FrequencyLayout(groups, 48))
    assert state.allocations[0] is not None
    assert state.allocations[1] is None
    assert state.allocations[2] is not None

    updated = search._remove_failed_allocations(state, harq=harq)

    assert updated.layout.groups == (
        replace(groups[0], members=()),
        replace(groups[1], members=()),
        groups[2],
    )
    assert updated.allocations[:2] == (None, None)
    assert updated.allocations[2] is not None
    assert updated.allocations[2].group.members == (unaffected,)
    assert bool((updated.allocations[2].supported_tbs > 0).all())
    assert updated.layout.deferred_harq == (old.identity,)
    assert harq.allocation_history is not None
    assert harq.allocation_history.get(old.identity) is old


def test_unsupported_mcs_removes_new_packet_and_refreshes_surviving_joint_precoder() -> None:
    _, _, estimates, inputs, harq, _ = _pairing_fixture()
    estimates.effective_channel[0].mul_(1e-10)
    members = (AllocationMember(0, 0, 0, 1, 0), AllocationMember(1, 1, 0, 1, 0))
    search = AllocationSearch(estimates, **inputs)
    state = search.evaluate_layout(FrequencyLayout((_group(0, 16, *members),), 48))
    assert state.allocations[0] is not None
    assert state.allocations[0].supported_mcs.tolist()[0] == -1
    state = search.prune_allocations(state, harq=harq)
    assert state.new_tb_evaluations is not None
    assert state.new_tb_evaluations[0].supported_mcs == -1

    finalized = search.finalize_transmissions(state, harq=harq)

    assert [
        (run.ue_id, run.supported_mcs >= 0) for run in _required(finalized.new_tb_evaluations)
    ] == [(1, True)]
    evaluation = finalized.allocations[0]
    assert evaluation is not None
    assert [member.ue_id for member in evaluation.group.members] == [1]
    assert evaluation.precoder.shape == (16, 4, 1)
    torch.testing.assert_close(
        _required(evaluation).sinr, _required(state.allocations[0]).sinr[:, 1:] * 2
    )
    assert finalized.new_tb_evaluations == (
        search.evaluate_transport_block(finalized, ue_id=1, process_id=0),
    )
    assert state.new_tb_evaluations[0].supported_mcs == -1


def test_finalization_repeats_when_partner_removal_changes_the_survivors_olla_category() -> None:
    _, _, estimates, inputs, harq, _ = _pairing_fixture()
    estimates.effective_channel[0].mul_(1e-10)
    inputs["olla_offsets"][1, 0] = 1e-9
    members = (AllocationMember(0, 0, 0, 1, 0), AllocationMember(1, 1, 0, 1, 0))
    group = _group(0, 16, *members)
    search = AllocationSearch(estimates, **inputs)
    state = search.evaluate_layout(FrequencyLayout((group,), 48))
    assert state.allocations[0] is not None
    assert int(state.allocations[0].supported_mcs[0]) == -1
    assert int(state.allocations[0].supported_mcs[1]) >= 0

    finalized = search.finalize_transmissions(state, harq=harq)

    assert finalized.new_tb_evaluations == ()
    assert finalized.layout.groups == (replace(group, members=()),)
    assert finalized.allocations == (None,)
    assert finalized.layout.deferred_harq == ()


def test_retry_cleanup_cascades_across_allocations(monkeypatch: pytest.MonkeyPatch) -> None:
    _, _, estimates, inputs, harq, _ = _pairing_fixture()
    estimates.effective_channel[0].mul_(1e-10)
    originals = (_transmission(1, 0, [16, 16]), _transmission(2, 0, [16]))
    for old in originals:
        _retain(harq, old)
        ue = old.identity.ue_id
        harq.num_attempts[ue, 0] = 2
        dates = harq.retransmission_slots[ue, 0]
        dates.copy_(torch.arange(dates.numel(), device=dates.device) * 5 + 6)
        harq.allocation_mask[ue, 0, 0] = True
        harq.sinr_buffer[ue, 0, 0, 0] = ue + 1
        harq.sinr_rows[ue, 0] = 1
        harq.sinr_cols[ue, 0] = 1
    harq_before = {
        name: value.clone() for name, value in vars(harq).items() if isinstance(value, torch.Tensor)
    }
    members = (
        AllocationMember(0, 0, 0, 1, 0),
        AllocationMember(1, 1, 0, 1, 0, originals[0].identity, 0),
        AllocationMember(2, 2, 0, 1, 0, originals[1].identity, 0),
    )
    groups = (
        _group(0, 16, *members[:2]),
        _group(16, 16, replace(members[1], original_allocation_index=1), members[2]),
    )
    search = AllocationSearch(estimates, **inputs)
    evaluate = search.evaluate_allocation
    failed_starts = []

    def fail_without_partner(group: AllocationGroup) -> AllocationEvaluation | None:
        evaluation = evaluate(group)
        if evaluation is not None and group.members in ((members[1],), (members[2],)):
            failed_starts.append(group.prb_start)
            return None
        return evaluation

    monkeypatch.setattr(search, "evaluate_allocation", fail_without_partner)
    state = search.evaluate_layout(FrequencyLayout(groups, 48))
    assert state.allocations[0] is not None
    assert int(state.allocations[0].supported_mcs[0]) == -1
    assert all(search.supports_harq(state, old.identity, harq=harq) for old in originals)

    finalized = search.finalize_transmissions(state, harq=harq)

    assert failed_starts == [0, 16]
    assert finalized.new_tb_evaluations == ()
    assert finalized.layout.groups == tuple(replace(group, members=()) for group in groups)
    assert finalized.allocations == (None, None)
    assert finalized.layout.deferred_harq == tuple(old.identity for old in originals)
    for name, before in harq_before.items():
        torch.testing.assert_close(getattr(harq, name), before, rtol=0, atol=0)
    assert harq.allocation_history is not None
    assert all(harq.allocation_history.get(old.identity) is old for old in originals)


def test_required_cleanup_preserves_harq_despite_olla_category_change() -> None:
    _, _, estimates, inputs, harq, _ = _pairing_fixture()
    estimates.effective_channel[0].mul_(1e-10)
    inputs["olla_offsets"][1, 0] = 1e-6
    old = _transmission(1, 0, [16])
    _retain(harq, old)
    members = (AllocationMember(0, 0, 0, 1, 0), AllocationMember(1, 1, 0, 1, 0, old.identity, 0))
    search = AllocationSearch(estimates, **inputs)
    state = search.evaluate_layout(FrequencyLayout((_group(0, 16, *members),), 48))
    assert search.supports_harq(state, old.identity, harq=harq)

    finalized = search.finalize_transmissions(state, harq=harq)

    assert finalized.new_tb_evaluations == ()
    assert finalized.allocations[0] is not None
    assert finalized.allocations[0].group.members == (members[1],)
    assert finalized.layout.deferred_harq == ()
    assert search.supports_harq(finalized, old.identity, harq=harq)


@pytest.mark.parametrize("operation", ["_remove_failed_allocations", "finalize_transmissions"])
@pytest.mark.parametrize("foreign", [False, True])
def test_cleanup_requires_the_same_search_even_for_an_empty_layout(
    operation: str, foreign: bool
) -> None:
    _, _, estimates, inputs, harq, search = _pairing_fixture()
    layout = FrequencyLayout((), 48)
    if foreign:
        state = AllocationSearch(estimates, **inputs).evaluate_layout(layout)
    else:
        state = replace(search.evaluate_layout(layout), _search_token=None)

    with pytest.raises(ValueError, match="evaluated by this search"):
        getattr(search, operation)(state, harq=harq)


@pytest.mark.parametrize(("sinr", "expected_mcs"), [(0.5, 0), (0.1, -1)])
def test_finalization_retains_standard_mcs_zero_and_removes_no_selection(
    sinr: float, expected_mcs: int
) -> None:
    _, _, estimates, inputs, harq, _ = _pairing_fixture()
    estimates.effective_channel[0].mul_((sinr / 36) ** 0.5)
    member = AllocationMember(0, 0, 0, 1, 0)
    group = _group(0, 16, member)
    search = AllocationSearch(estimates, **inputs)
    state = search.evaluate_layout(FrequencyLayout((group,), 48))
    before = search.evaluate_transport_block(state, ue_id=0, process_id=0)
    assert before.supported_mcs == expected_mcs

    finalized = search.finalize_transmissions(state, harq=harq)

    if expected_mcs == 0:
        assert before.supported_tbs > 0
        assert finalized.new_tb_evaluations == (before,)
        assert finalized.layout.groups == (group,)
    else:
        assert before.supported_tbs == 0
        assert finalized.new_tb_evaluations == ()
        assert finalized.layout.groups == (replace(group, members=()),)
        assert finalized.allocations == (None,)


@pytest.mark.parametrize("widths", [(16,), (16, 16)])
@pytest.mark.parametrize("include_new_data", [False, True])
def test_finalization_keeps_high_bler_retry(
    widths: tuple[int] | tuple[int, int], include_new_data: bool
) -> None:
    _, _, estimates, inputs, harq, _ = _pairing_fixture()
    estimates.effective_channel[0].div_(6)
    original = _transmission(0, 0, widths)
    _retain(harq, original)
    retry = AllocationMember(0, 0, 0, 1, 0, original.identity, 0)
    peer = AllocationMember(1, 1, 0, 1, 0)
    own_new = AllocationMember(0, 0, 1, 1, 0)
    groups = [
        _group(
            index * 16,
            width,
            replace(retry, original_allocation_index=index),
            *((peer,) if include_new_data else ()),
        )
        for index, width in enumerate(widths)
    ]
    if include_new_data:
        groups.append(_group(sum(widths), 16, own_new, peer))
    search = AllocationSearch(estimates, **inputs)
    state = search.evaluate_layout(FrequencyLayout(tuple(groups), 48))
    assert all(evaluation is not None for evaluation in state.allocations)
    assert not search.supports_harq(state, original.identity, harq=harq)
    if include_new_data:
        own_tb = search.evaluate_transport_block(state, ue_id=0, process_id=1)
        assert own_tb.supported_mcs >= 0 and own_tb.supported_tbs > 0
    harq_before = {
        name: value.clone() for name, value in vars(harq).items() if isinstance(value, torch.Tensor)
    }

    finalized = search.finalize_transmissions(state, harq=harq)

    assert finalized.layout.deferred_harq == ()
    restored = [
        (group.prb_length, member.original_allocation_index)
        for group in finalized.layout.groups
        for member in group.members
        if member.harq == original.identity
    ]
    assert restored == [(width, index) for index, width in enumerate(widths)]
    assert not search.supports_harq(finalized, original.identity, harq=harq)
    expected_new_tbs = [(0, 1), (1, 0)] if include_new_data else []
    assert [
        (tb.ue_id, tb.process_id) for tb in _required(finalized.new_tb_evaluations)
    ] == expected_new_tbs
    assert all(
        tb.supported_mcs >= 0 and tb.supported_tbs > 0
        for tb in _required(finalized.new_tb_evaluations)
    )
    assert state.layout.groups == tuple(groups)
    for name, before in harq_before.items():
        torch.testing.assert_close(getattr(harq, name), before, rtol=0, atol=0)
    assert harq.allocation_history is not None
    assert harq.allocation_history.get(original.identity) is original

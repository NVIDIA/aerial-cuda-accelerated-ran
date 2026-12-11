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

"""SU initialization sizes the aligned candidate queue before final writeback."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import pytest
import torch

from aerial_sls.phy import PhyParams
from aerial_sls.scheduler.baseline.frequency import nominal_overlaps
from aerial_sls.scheduler.baseline.groups import AllocationGroup, AllocationMember, FrequencyLayout
from aerial_sls.scheduler.baseline.scheduler import (
    BaselinePfScheduler,
    FrequencySearchState,
    TimeDomainSchedOutput,
)
from aerial_sls.scheduler.baseline.su_ranges import select_su_group
from aerial_sls.scheduler.model import CellScheduleContext, PriorityResult
from aerial_sls.traffic import ArrivalSchedule, FileArrival, detect_active_ues

from ._types import _required
from .test_harq_layout import _transmission
from .test_pairing import _retain
from .test_phase1 import _context, _params

REAL = torch.float32


@pytest.mark.parametrize("reported_rank", [1, 2])
def test_su_layout_uses_the_selected_queue_and_converted_rank_one_tbs(
    monkeypatch: pytest.MonkeyPatch, reported_rank: int
) -> None:
    density = 210.5
    p = _params(max_total_ues=2)
    p.traffic_model = 1
    rank_conversion = 4 if reported_rank == 2 else 1
    context = _context(p, reported_rank=reported_rank, cqi=3.125519 / (2 * rank_conversion))
    link = context.link
    link.traffic.active_mask[:] = False
    sizes = [(1, math.ceil(density)), (4, int(2 * density)), (7, int(2 * density) + 1)]
    arrivals = ArrivalSchedule(
        tuple(
            FileArrival(index, ue, 0.0, 0, size, available_slot=0)
            for index, (ue, size) in enumerate(sizes)
        ),
        num_slots=p.num_slots,
    )
    detect_active_ues(link.traffic, p, 0, arrivals)
    link.pf_average_tbs[[1, 4, 7]] = torch.tensor([3.0, 1.0, 2.0])
    link.olla_offsets[:, 0] = 2
    link.harq.new_process[[1, 4, 7]] = torch.tensor([0, 5, 2])
    captured = []
    scheduler = BaselinePfScheduler()
    pair = scheduler.pair_mu_layers

    def capture_pairing(
        context: CellScheduleContext,
        result: PriorityResult[TimeDomainSchedOutput],
        order: list[int],
        layout: FrequencyLayout,
    ) -> FrequencySearchState:
        captured.append((result, layout))
        return pair(context, result, order, layout)

    monkeypatch.setattr(scheduler, "pair_mu_layers", capture_pairing)
    rng_state = torch.random.get_rng_state().clone()

    scheduler.schedule_cell(context)

    assert torch.equal(torch.random.get_rng_state(), rng_state)
    ((result, layout),) = captured
    assert result.queue_order == (4, 7)
    assert [(group.prb_start, group.prb_length) for group in layout.groups] == [(0, 3), (3, 3)]
    assert [
        (member.ue_id, member.queue_index, member.process_id, member.rank)
        for group in layout.groups
        for member in group.members
    ] == [(4, 0, 5, 1), (7, 1, 2, 1)]
    assert all(group.members[0].bits_per_prb == density for group in layout.groups)
    torch.testing.assert_close(
        result.policy_state.rank_estimates.tbs[:, 0, :], torch.full((2, 17), 3368.0)
    )
    assert int((link.schedule.rank > 0).sum()) == 2
    assert not bool(link.tx_precoder.any())


@pytest.mark.parametrize(
    ("free_width", "unusable_prb", "demand", "capacities", "expected_width"),
    [
        (1, None, 65, [0, 64, 48, 96], 0),
        (2, None, 65, [0, 64, 48, 96], 2),
        (3, None, 65, [0, 64, 48, 96], 2),
        (4, None, 65, [0, 64, 48, 96], 4),
        (4, 2, 65, [0, 64, 48, 96], 2),
        (4, None, 65, [0, 64, 64, 48], 2),
        (4, None, 64, [64, 64, 64, 96], 2),
    ],
    ids=[
        "no-supported-width",
        "partial",
        "capacity-dips",
        "capacity-recovers",
        "beam-boundary",
        "shortest-tie",
        "initial-range-fits",
    ],
)
def test_finite_su_growth_respects_bounds_and_nonmonotonic_capacity(
    monkeypatch: pytest.MonkeyPatch,
    free_width: int,
    unusable_prb: int | None,
    demand: int,
    capacities: list[int],
    expected_width: int,
) -> None:
    context = _context()
    context.link.traffic.active_mask.zero_()
    context.link.traffic.active_mask[0] = True
    result = BaselinePfScheduler().compute_priorities(context)
    assert result is not None
    result.buffer_bits = torch.full_like(result.priorities, demand)
    start, width = 15, min(2, free_width)
    p = context.params
    group = AllocationGroup(
        start,
        width,
        (AllocationMember(0, 0, 0, 1, 33),),
        nominal_overlaps(start, width, allocation_size_rbs=16, max_rbs_scheduled=272),
    )
    if unusable_prb is not None:
        result.policy_state.rank_estimates.effective_channel[0].flatten(0, 1)[
            start + unusable_prb
        ].zero_()
    evaluated = []

    def capacity(
        sinr: torch.Tensor, rank: int, phy: PhyParams, *, target_bler: float, num_physical_prbs: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        evaluated.append(num_physical_prbs)
        tbs = capacities[num_physical_prbs - 1]
        return sinr.new_tensor(0 if tbs else -1, dtype=torch.long), sinr.new_tensor(tbs)

    monkeypatch.setattr(context.illa, "batched_pooled_sinr_to_mcs_to_tbs", capacity)

    def prefix_capacity(
        sinr: torch.Tensor, phy: PhyParams, *, target_bler: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert demand > capacities[width - 1], "a sufficient initial range needs no width search"
        evaluated.append(len(sinr))
        tbs = sinr.new_tensor(capacities[: len(sinr)])
        return torch.where(tbs > 0, 0, -1), tbs

    monkeypatch.setattr(context.illa, "prefix_sinr_to_mcs_to_tbs", prefix_capacity)

    selected = select_su_group(
        context, result, group, keep_start=True, prb_end_limit=start + free_width
    )

    assert selected.prb_start == start
    assert max(evaluated) <= (free_width if unusable_prb is None else unusable_prb)
    assert result.buffer_bits.tolist() == [demand]
    if expected_width:
        assert selected.members == group.members
        assert selected.prb_length == expected_width
        assert selected.frequency_overlaps == nominal_overlaps(
            start,
            expected_width,
            allocation_size_rbs=p.scheduler_allocation_size_rbs,
            max_rbs_scheduled=p.max_rbs_scheduled,
        )
    else:
        assert not selected.members


def test_due_process_without_history_is_rejected_before_su_allocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = _context()
    context.link.harq.due_processes[0, 0] = 3

    def reject_su_allocation(*args: Any, **kwargs: Any) -> None:
        pytest.fail("missing HARQ history must be rejected before building SU allocations")

    monkeypatch.setattr(
        "aerial_sls.scheduler.baseline.scheduler.build_su_layout", reject_su_allocation
    )

    with pytest.raises(ValueError, match="no original HARQ allocation history"):
        BaselinePfScheduler().schedule_cell(context)


def test_initial_width_uses_all_rank_one_tbs_estimates_without_reapplying_olla(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = _context(
        reported_rank=2,
        cqi=3.125519 / 4,
    )
    link = context.link
    link.traffic.active_mask[:] = False
    link.traffic.active_mask[0] = True
    link.olla_offsets[:, 0] = 2
    link.harq.new_process[0] = 3
    values = context.feedback["srs"].singular_values
    assert values is not None
    values[:, 0, :, :8] = 1
    values[:, :, :, -1] = 0
    scheduler = BaselinePfScheduler()
    result = scheduler.compute_priorities(context)
    _required(result).queue_order = (0,)
    _required(result).buffer_bits = torch.tensor([2250.0])
    assert result is not None
    estimates = result.policy_state.rank_estimates
    reference = (40 / 17 * 16 / 17) ** 0.5
    sinr = (2 * (3.125519 / 4) / reference) * 2 * torch.tensor([1.0] * 8 + [4.0] * 8 + [0.0])
    expected_mcs, expected_tbs = context.illa.batched_pooled_sinr_to_mcs_to_tbs(
        sinr[:, None, None].expand(-1, 16, 1),
        1,
        _required(context.params.phy),
        target_bler=context.params.target_bler_pdsch,
    )
    torch.testing.assert_close(estimates.tbs[0, 0], expected_tbs)
    torch.testing.assert_close(estimates.mcs[0, 0], expected_mcs)
    estimates.tbs[:, 1].fill_(1e6)

    selected = []

    def capture_range_selection(
        context: CellScheduleContext,
        result: PriorityResult[TimeDomainSchedOutput],
        group: AllocationGroup,
        *,
        keep_start: bool,
        prb_end_limit: int | None,
    ) -> AllocationGroup:
        selected.append(group)
        return group

    monkeypatch.setattr(
        "aerial_sls.scheduler.baseline.scheduler.select_su_group", capture_range_selection
    )

    layout = scheduler.init_mu_groups(context, result, [0])

    (group,) = layout.groups
    assert group.prb_start == 0
    assert group.prb_length == math.ceil(2250 / float(expected_tbs.mean() / 16))
    assert group.members[0].rank == 1
    assert group.members[0].bits_per_prb == pytest.approx(float(expected_tbs.mean() / 16))
    assert selected == [group]


def test_su_initialization_selects_a_usable_range_before_pairing() -> None:
    context = _context()
    context.link.traffic.active_mask.zero_()
    context.link.traffic.active_mask[0] = True
    context.link.harq.new_process[0] = 3
    scheduler = BaselinePfScheduler()
    result = scheduler.compute_priorities(context)
    _required(result).queue_order = (0,)
    assert result is not None
    result.buffer_bits = torch.full_like(result.priorities, float("inf"))
    estimates = result.policy_state.rank_estimates
    estimates.effective_channel[0, 0].zero_()
    estimates.sinr[0, 0, 0].zero_()

    layout = scheduler.init_mu_groups(context, result, [0])

    (group,) = layout.groups
    assert (group.prb_start, group.prb_length) == (16, 256)
    assert [(member.ue_id, member.process_id) for member in group.members] == [(0, 3)]
    assert all(overlap.allocation_index > 0 for overlap in group.frequency_overlaps)
    assert bool((context.link.schedule.served_ues == -1).all())
    assert bool(torch.isinf(result.buffer_bits).all())


@pytest.mark.parametrize("candidate_limit", [16, 21])
def test_only_the_candidate_limit_bounds_su_groups_when_bandwidth_is_available(
    monkeypatch: pytest.MonkeyPatch, candidate_limit: int
) -> None:
    p = _params(max_total_ues=candidate_limit)
    p.num_ues = 21
    p.traffic_model = 1
    context = _context(p)
    context.link.harq.new_process.fill_(0)
    arrivals = ArrivalSchedule(
        tuple(FileArrival(ue, ue, 0.0, 0, 1, available_slot=0) for ue in range(p.num_ues)),
        num_slots=p.num_slots,
    )
    detect_active_ues(context.link.traffic, p, 0, arrivals)
    layouts = []
    scheduler = BaselinePfScheduler()
    pair = scheduler.pair_mu_layers

    def capture(
        context: CellScheduleContext,
        result: PriorityResult[TimeDomainSchedOutput],
        order: list[int],
        layout: FrequencyLayout,
    ) -> FrequencySearchState:
        layouts.append(layout)
        return pair(context, result, order, layout)

    monkeypatch.setattr(scheduler, "pair_mu_layers", capture)

    scheduler.schedule_cell(context)

    (layout,) = layouts
    assert len(layout.groups) == candidate_limit
    assert len({group.members[0].ue_id for group in layout.groups}) == candidate_limit
    assert layout.occupied_prbs == candidate_limit
    assert p.num_prbgs == 17
    assert p.max_rbs_scheduled == 272


@pytest.mark.parametrize(
    "ranges",
    [
        ((0, 16), (16, 256)),
        ((16, 256), (0, 16)),
        ((128, 16), (0, 128), (144, 128)),
        ((128, 16), (144, 128), (0, 128)),
    ],
    ids=["released-tail", "released-prefix", "both-gaps", "skip-unusable-gap"],
)
@pytest.mark.parametrize("finite_buffer", [False, True])
def test_later_candidates_use_prbs_released_by_su_selection(
    ranges: tuple[tuple[int, int], ...],
    finite_buffer: bool,
) -> None:
    p = _params(parameters={"max_layers_per_allocation": 1})
    p.traffic_model = int(finite_buffer)
    context = _context(p)
    link = context.link
    count = len(ranges)
    link.traffic.active_mask.zero_()
    if finite_buffer:
        arrivals = ArrivalSchedule(
            tuple(FileArrival(ue, ue, 0.0, 0, 100_000, available_slot=0) for ue in range(count)),
            num_slots=p.num_slots,
        )
        detect_active_ues(link.traffic, p, 0, arrivals)
    else:
        link.traffic.active_mask[:count] = True
        link.traffic.file_size_remaining[:count] = 100_000
    link.harq.new_process[:count] = 0
    link.pf_average_tbs[:count] = torch.tensor([1e-6, 1, 1e6][:count], dtype=REAL)
    values = context.feedback["srs"].singular_values
    assert values is not None
    values[:count].zero_()
    for ue, (start, length) in enumerate(ranges):
        values[ue, :, :, start // 16 : (start + length) // 16] = 1
    harq_before = {
        name: value.clone()
        for name, value in vars(link.harq).items()
        if isinstance(value, torch.Tensor)
    }

    result = BaselinePfScheduler().schedule_cell(context)

    assert result is not None
    assert result.queue_order == tuple(range(count))
    schedule = link.schedule
    expected = sorted(
        (start, 245 if finite_buffer and length == 256 else length, ue)
        for ue, (start, length) in enumerate(ranges)
    )
    assert schedule.prb_start is not None
    assert schedule.prb_length is not None
    assert [
        (
            int(schedule.prb_start[0, group]),
            int(schedule.prb_length[0, group]),
            int(schedule.served_ues[0, 0, group]),
        )
        for group in range(count)
    ] == expected
    assert int(schedule.prb_length[0].sum()) == sum(length for _, length, _ in expected)
    assert bool((schedule.served_ues[0, 1:] == -1).all())
    assert bool((schedule.served_ues[0, :, count:] == -1).all())
    for group, (start, length, ue) in enumerate(expected):
        assert int(schedule.served_processes[0, 0, group]) == 0
        tbs = float(schedule.tbs[0, 0, 0, group])
        assert schedule.payload_bits is not None
        payload = float(schedule.payload_bits[0, 0, 0, group])
        assert tbs > 0
        assert payload == (min(tbs, 100_000) if finite_buffer else tbs)
        if finite_buffer:
            assert result.buffer_bits is not None
            assert float(result.buffer_bits[ue]) == 100_000 - payload
            assert float(link.traffic.file_size_remaining[ue]) == 100_000
            assert link.traffic.payload_state is not None
            assert link.traffic.payload_state.queued_bits(ue) == 100_000
            assert link.traffic.payload_state.in_flight_bits(ue) == 0
        assert schedule.frequency_instances is not None
        instances = [
            instance for instance in schedule.frequency_instances[0] if instance.allocation == group
        ]
        assert [(instance.prb_start, instance.prb_length) for instance in instances] == [
            (prb, min(16, start + length - prb)) for prb in range(start, start + length, 16)
        ]
    for name, before in harq_before.items():
        torch.testing.assert_close(getattr(link.harq, name), before, rtol=0, atol=0)


@pytest.mark.parametrize("reject_all", [False, True])
def test_rejected_provisional_groups_do_not_reserve_prbs(reject_all: bool) -> None:
    context = _context(_params(parameters={"max_layers_per_allocation": 1}))
    link = context.link
    link.traffic.active_mask.zero_()
    link.traffic.active_mask[:2] = True
    link.harq.new_process[:2] = 0
    scheduler = BaselinePfScheduler()
    result = scheduler.compute_priorities(context)
    _required(result).queue_order = (0, 1)
    assert result is not None
    result.buffer_bits = torch.full_like(result.priorities, float("inf"))
    estimates = result.policy_state.rank_estimates
    assert bool((estimates.tbs[:, 0] > 0).all())
    estimates.effective_channel[: 2 if reject_all else 1].zero_()

    layout = scheduler.init_mu_groups(context, result, [0, 1])

    assert [(g.prb_start, g.prb_length, g.members[0].ue_id) for g in layout.groups] == (
        [] if reject_all else [(0, 272, 1)]
    )
    assert bool(torch.isinf(result.buffer_bits).all())
    assert bool((link.schedule.served_ues == -1).all())
    paired = scheduler.pair_mu_layers(context, result, [0, 1], layout)
    scheduler.finalize_cell(context, result, paired)
    served = link.schedule.served_ues[0]
    assert set(served[served >= 0].tolist()) == (set() if reject_all else {1})


def test_final_tb_rejection_replaces_earlier_su_range_reason() -> None:
    context = _context()
    link = context.link
    link.traffic.active_mask[1:] = False
    link.harq.new_process[0] = 0
    scheduler = BaselinePfScheduler()
    result = scheduler.compute_priorities(context)
    _required(result).queue_order = (0,)
    assert result is not None
    result.buffer_bits = torch.full_like(result.priorities, float("inf"))
    channel = result.policy_state.rank_estimates.effective_channel
    usable_channel = channel.clone()
    channel.zero_()

    rejected = scheduler.init_mu_groups(context, result, [0])

    assert not rejected.groups
    assert result.unserved_reasons[0] == "no_supported_su_range"
    channel.copy_(usable_channel)
    rebuilt = scheduler.init_mu_groups(context, result, [0])
    paired = scheduler.pair_mu_layers(context, result, [0], rebuilt)
    (allocation,) = paired.evaluation.allocations
    assert allocation is not None
    unsupported = replace(allocation, sinr=torch.zeros_like(allocation.sinr))
    paired = replace(paired, evaluation=replace(paired.evaluation, allocations=(unsupported,)))

    scheduler.finalize_cell(context, result, paired)

    assert bool((link.schedule.served_ues == -1).all())
    assert result.unserved_reasons[0] == "no_usable_final_tb"


@pytest.mark.parametrize("usable_adjacent", [False, True])
def test_range_selection_preserves_harq_prefix_and_new_process_contiguity(
    usable_adjacent: bool,
) -> None:
    p = _params()
    p.harq = replace(p.harq, mode="chase")
    context = _context(p)
    link = context.link
    link.traffic.active_mask.zero_()
    link.traffic.active_mask[:2] = True
    link.harq.new_process[:2] = torch.tensor([3, 0])
    original = _transmission(0, 0, [8])
    _retain(link.harq, original)
    link.harq.num_attempts[0, 0] = 1
    link.harq.retransmission_slots[0, 0, 0] = 5
    link.harq.due_processes[0, 0] = 0
    before_harq = {
        name: value.clone()
        for name, value in vars(link.harq).items()
        if isinstance(value, torch.Tensor)
    }
    scheduler = BaselinePfScheduler()
    result = scheduler.compute_priorities(context)
    _required(result).queue_order = (0, 1)
    assert result is not None
    result.buffer_bits = torch.full_like(result.priorities, float("inf"))
    estimates = result.policy_state.rank_estimates
    retained = 0 if usable_adjacent else 1
    saved = estimates.effective_channel[0, retained].clone()
    estimates.effective_channel[0].zero_()
    estimates.effective_channel[0, retained] = saved

    layout = scheduler.init_mu_groups(context, result, [0, 1])

    retry = layout.groups[0]
    assert (retry.prb_start, retry.prb_length) == (0, 8)
    assert retry.members[0].harq == original.identity
    assert retry.members[0].original_allocation_index == 0
    assert [(g.prb_start, g.prb_length, g.members[0].ue_id) for g in layout.groups[1:]] == (
        [(8, 8, 0), (16, 256, 1)] if usable_adjacent else [(8, 264, 1)]
    )
    assert layout.occupied_prbs == 272
    assert link.harq.allocation_history is not None
    assert link.harq.allocation_history.get(original.identity) is original
    for name, before in before_harq.items():
        torch.testing.assert_close(getattr(link.harq, name), before, rtol=0, atol=0)

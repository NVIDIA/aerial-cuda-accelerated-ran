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

"""Restoration preserves whole TBs and contiguity across each UE's processes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from itertools import pairwise

import pytest
import torch

from aerial_sls.harq.history import (
    HarqAllocationHistory,
    HarqAllocationRef,
    OriginalHarqAllocation,
)
from aerial_sls.harq.transmission import HarqTransmissionId, record_transmission
from aerial_sls.scheduler.baseline.groups import FrequencyLayout
from aerial_sls.scheduler.baseline.harq import HarqCandidate, restore_harq_allocations
from aerial_sls.scheduler.baseline.limits import LayerLimits
from aerial_sls.scheduler.baseline.scheduler import BaselinePfScheduler, TimeDomainSchedOutput
from aerial_sls.scheduler.metadata import SchedulerDecisionHistory
from aerial_sls.scheduler.model import CellScheduleContext, PriorityResult

from ._types import _required
from .test_phase1 import _context, _params


def _transmission(
    ue: int,
    process: int,
    widths: Sequence[int],
    *,
    partners: Sequence[Sequence[HarqAllocationRef]] | None = None,
    slot: int = 0,
) -> HarqAllocationHistory:
    partners = partners or [()] * len(widths)
    return HarqAllocationHistory(
        HarqTransmissionId(ue, process, slot),
        allocations=tuple(
            OriginalHarqAllocation(width, tuple(peers))
            for width, peers in zip(widths, partners, strict=True)
        ),
    )


def _ref(transmission: HarqAllocationHistory, index: int = 0) -> HarqAllocationRef:
    return HarqAllocationRef(transmission.identity, index)


def _restore(
    *transmissions: HarqAllocationHistory,
    bandwidth: int = 80,
    layer_limits: LayerLimits | None = None,
) -> FrequencyLayout:
    return restore_harq_allocations(
        tuple(HarqCandidate(t.identity.ue_id, 1, t, rank=2) for t in transmissions),
        max_rbs_scheduled=bandwidth,
        allocation_size_rbs=8,
        layer_limits=LayerLimits(2, 16, 64) if layer_limits is None else layer_limits,
    )


def _members(layout: FrequencyLayout) -> list[list[tuple[int, int]]]:
    return [
        [(member.ue_id, member.process_id) for member in group.members] for group in layout.groups
    ]


def _assert_contiguous(layout: FrequencyLayout) -> None:
    end = 0
    ue_ranges = {}
    for group in layout.groups:
        assert group.prb_start == end
        end += group.prb_length
        assert len({m.ue_id for m in group.members}) == len(group.members)
        assert sum(overlap.prb_length for overlap in group.frequency_overlaps) == group.prb_length
        for member in group.members:
            ue_ranges.setdefault(member.ue_id, []).append((group.prb_start, end))
    assert end <= layout.max_rbs_scheduled
    for ranges in ue_ranges.values():
        assert all(left[1] == right[0] for left, right in pairwise(ranges))


def test_partial_restoration_reuses_two_original_allocations_and_appends_the_third() -> None:
    partner = _transmission(1, 2, [7, 9])
    original = _transmission(0, 0, [7, 9, 5], partners=[[_ref(partner, 0)], [_ref(partner, 1)], []])

    layout = _restore(partner, original)

    assert _members(layout) == [[(1, 2), (0, 0)], [(1, 2), (0, 0)], [(0, 0)]]
    assert [(g.prb_start, g.prb_length) for g in layout.groups] == [(0, 7), (7, 9), (16, 5)]
    members = [g.members[-1] for g in layout.groups]
    assert [m.original_allocation_index for m in members] == [0, 1, 2]
    assert all(m.harq == original.identity and m.rank == 2 for m in members)
    assert layout.deferred_harq == ()
    assert _restore(partner, original) == layout
    _assert_contiguous(layout)


@pytest.mark.parametrize("recycled", [False, True])
def test_equal_widths_do_not_substitute_for_original_partner_identity(recycled: bool) -> None:
    old = _transmission(1, 0, [8])
    original = _transmission(0, 0, [8], partners=[[_ref(old)]])
    other = replace(old, identity=HarqTransmissionId(1 if recycled else 2, 0, 4))

    layout = _restore(other, original)

    assert len(layout.groups) == 2
    assert all(len(g.members) == 1 for g in layout.groups)
    _assert_contiguous(layout)


def test_multiple_original_partners_in_one_group_do_not_duplicate_the_restored_member() -> None:
    first = _transmission(0, 0, [8])
    second = _transmission(1, 0, [8], partners=[[_ref(first)]])
    third = _transmission(2, 0, [8], partners=[[_ref(first), _ref(second)]])

    layout = _restore(first, second, third)

    assert _members(layout) == [[(0, 0), (1, 0), (2, 0)]]
    _assert_contiguous(layout)


def test_second_process_may_reuse_original_partner_adjacent_to_first_process() -> None:
    first = _transmission(0, 0, [20])
    partner = _transmission(1, 0, [20])
    second = _transmission(0, 1, [20], partners=[[_ref(partner)]])

    layout = _restore(first, partner, second)

    assert _members(layout) == [[(0, 0)], [(1, 0), (0, 1)]]
    assert [(g.prb_start, g.prb_length) for g in layout.groups] == [(0, 20), (20, 20)]
    assert layout.deferred_harq == ()
    _assert_contiguous(layout)


def test_nonadjacent_original_partner_cannot_break_ue_wide_contiguity() -> None:
    first = _transmission(0, 0, [20])
    intervening = _transmission(2, 0, [10])
    partner = _transmission(1, 0, [20])
    second = _transmission(0, 1, [20], partners=[[_ref(partner)]])
    following = _transmission(3, 0, [8])

    layout = _restore(first, intervening, partner, second, following)

    assert _members(layout) == [[(0, 0)], [(2, 0)], [(1, 0)], [(3, 0)]]
    assert layout.deferred_harq == (second.identity,)
    _assert_contiguous(layout)


def test_same_ue_processes_cannot_overlap_even_when_they_reference_the_same_partner() -> None:
    partner = _transmission(1, 0, [8])
    first = _transmission(0, 0, [8], partners=[[_ref(partner)]])
    second = _transmission(0, 1, [8], partners=[[_ref(partner)]])

    layout = _restore(partner, first, second)

    assert _members(layout) == [[(1, 0), (0, 0)], [(0, 1)]]
    _assert_contiguous(layout)


def test_overflow_defers_whole_process_without_partial_pairing_and_tries_next() -> None:
    partner = _transmission(1, 0, [8])
    intervening = _transmission(2, 0, [8])
    oversized = _transmission(0, 0, [8, 8], partners=[[_ref(partner)], []])
    following = _transmission(3, 0, [8])

    layout = _restore(partner, intervening, oversized, following, bandwidth=24)

    assert _members(layout) == [[(1, 0)], [(2, 0)], [(3, 0)]]
    assert layout.deferred_harq == (oversized.identity,)
    assert layout.occupied_prbs == 24
    _assert_contiguous(layout)


def test_original_allocations_are_not_capped_by_ue_count_or_nominal_grid_size() -> None:
    original = _transmission(0, 0, [1] * 24)

    layout = _restore(original, bandwidth=24)

    assert len(layout.groups) == 24
    assert [g.members[0].original_allocation_index for g in layout.groups] == list(range(24))
    _assert_contiguous(layout)


def _initialize(
    transmissions: list[HarqAllocationHistory],
    *,
    new_process: int = 5,
    demand: int = 1,
    weak_link: bool = False,
    parameters: dict[str, int | float | str] | None = None,
) -> tuple[CellScheduleContext, PriorityResult[TimeDomainSchedOutput] | None, FrequencyLayout]:
    p = _params(parameters=parameters)
    p.harq = replace(p.harq, mode="chase")
    context = _context(p, cqi=0 if weak_link else 8)
    context.link.traffic.active_mask[:] = False
    context.link.traffic.active_mask[0] = True
    harq = context.link.harq
    for index, transmission in enumerate(transmissions):
        identity = transmission.identity
        assert harq.allocation_history is not None
        harq.allocation_history.record(transmission)
        record_transmission(
            harq,
            identity.ue_id,
            identity.process_id,
            slot=identity.initial_slot,
            rank=2,
            mcs=9,
            coded_tbs=500,
            payload_bits=450,
        )
        harq.due_processes[identity.ue_id, index] = identity.process_id
        harq.num_attempts[identity.ue_id, identity.process_id] = 1
        harq.retransmission_slots[identity.ue_id, identity.process_id, 0] = 3
        harq.sinr_buffer[identity.ue_id, identity.process_id].fill_(3)
    harq.new_process[0] = new_process
    before = harq.sinr_buffer.clone()
    scheduler = BaselinePfScheduler()
    result = scheduler.compute_priorities(context)
    _required(result).queue_order = (0,)
    _required(result).buffer_bits = torch.tensor([float(demand)])

    assert result is not None
    layout = scheduler.init_mu_groups(context, result, [0])

    assert torch.equal(harq.sinr_buffer, before)
    assert harq.allocation_history is not None
    assert [harq.allocation_history.get(t.identity) for t in transmissions] == list(transmissions)
    return context, result, layout


def test_one_restored_process_can_precede_one_new_tb_but_two_due_processes_exclude_new_data() -> (
    None
):
    first = _transmission(0, 0, [8])
    second = _transmission(0, 1, [8])

    _, _, one = _initialize([first])
    _, _, two = _initialize([first, second])

    assert _members(one) == [[(0, 0)], [(0, 5)]]
    assert one.groups[-1].members[0].harq is None
    assert _members(two) == [[(0, 0)], [(0, 1)]]
    _assert_contiguous(one)
    _assert_contiguous(two)


def test_a_deferred_process_keeps_its_history_and_does_not_receive_new_data() -> None:
    original = _transmission(0, 0, [280])

    context, result, layout = _initialize([original])

    assert layout.groups == ()
    assert layout.deferred_harq == (original.identity,)
    assert bool(context.link.harq.process_occupied[0, 0])
    assert int(context.link.harq.due_processes[0, 0]) == 0
    p = context.params
    history = SchedulerDecisionHistory.allocate(p.num_ues, p.max_tb_rank, p.num_prbgs, 1)
    history.record_slot(0, [result], context.link)

    assert history.queue_position[0, 0] == 0
    assert history.transmission_state is not None
    assert history.transmission_state[0, 0] == 3
    assert bool((history.process_id == -1).all())


def test_restoration_does_not_require_a_positive_new_data_tbs_estimate() -> None:
    original = _transmission(0, 0, [8])

    _, result, layout = _initialize([original], weak_link=True)

    assert result is not None
    assert not bool(result.policy_state.rank_estimates.tbs.any())
    assert _members(layout) == [[(0, 0)]]
    assert layout.groups[0].members[0].harq == original.identity


def test_harq_order_keeps_tds_row_indices_and_new_data_cannot_create_a_gap_for_a_ue() -> None:
    p = _params()
    p.harq = replace(p.harq, mode="chase")
    context = _context(p)
    context.link.traffic.active_mask[:] = False
    context.link.traffic.active_mask[[1, 4, 7]] = True
    harq = context.link.harq
    for ue, widths in [(4, [8]), (7, [8, 8])]:
        assert harq.allocation_history is not None
        harq.allocation_history.record(_transmission(ue, 0, widths))
        harq.due_processes[ue, 0] = 0
        harq.num_attempts[ue, 0] = 1
        harq.retransmission_slots[ue, 0, 0] = 3
        record_transmission(harq, ue, 0, slot=0, rank=2, mcs=9, coded_tbs=500, payload_bits=450)
    harq.new_process[[1, 4, 7]] = 5
    scheduler = BaselinePfScheduler()
    result = scheduler.compute_priorities(context)
    _required(result).buffer_bits = torch.ones(3)
    _required(result).queue_order = (4, 7, 1)
    order = torch.tensor([1, 2, 0])
    assert result is not None
    result.align_queue(order)
    scheduler.align_policy_state(result.policy_state, order)

    layout = scheduler.init_mu_groups(context, result, [4, 7, 1])

    assert result.ue_ids.tolist() == [4, 7, 1]
    assert _members(layout) == [[(4, 0)], [(7, 0)], [(7, 0)], [(7, 5)], [(1, 5)]]
    assert [g.members[0].queue_index for g in layout.groups] == [0, 1, 1, 1, 2]
    assert result.buffer_bits is not None
    assert result.buffer_bits.tolist() == [1, 1, 1]
    _assert_contiguous(layout)

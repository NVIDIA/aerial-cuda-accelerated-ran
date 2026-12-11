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

"""Physical ranges retain frequency-dependent beams and one final transport block."""

from __future__ import annotations

import re
from copy import deepcopy
from dataclasses import asdict, replace

import pytest
import torch

from aerial_sls.harq import harq_model_from_params
from aerial_sls.harq.history import HarqAllocationHistory, HarqAllocationHistoryStore
from aerial_sls.harq.mac import commit_harq_schedule
from aerial_sls.harq.transmission import HarqTransmissionId, transmission_identity
from aerial_sls.receiver.receive_batch import _apply_procs, _batch_all_mmse, _collect_ue_pass1
from aerial_sls.scheduler.baseline.frequency import nominal_overlaps
from aerial_sls.scheduler.baseline.frequency_evaluation import FrequencyLayoutEvaluation
from aerial_sls.scheduler.baseline.groups import AllocationGroup, AllocationMember, FrequencyLayout
from aerial_sls.scheduler.baseline.pairing import AllocationSearch
from aerial_sls.scheduler.baseline.scheduler import BaselinePfScheduler, TimeDomainSchedOutput
from aerial_sls.scheduler.baseline.su_ranges import select_su_layout
from aerial_sls.scheduler.baseline.writeback import write_allocations
from aerial_sls.scheduler.model import CellScheduleContext, PriorityResult
from aerial_sls.scheduler.precoding import rzf_precoder
from aerial_sls.sim_params import SimParams
from aerial_sls.traffic import ArrivalSchedule, FileArrival, detect_active_ues
from aerial_sls.traffic.payload import FilePayloadState

from ._types import _required
from .test_harq_layout import _transmission
from .test_pairing import _finalization_fixture, _pairing_fixture, _retain
from .test_pairing import _group as _layout_group
from .test_phase1 import _context, _params, _queued_packets

COMPLEX = torch.complex64
REAL = torch.float32


def _group(p: SimParams, start: int = 8, length: int = 32) -> AllocationGroup:
    return AllocationGroup(
        start,
        length,
        (AllocationMember(0, 0, 3, 1, 200.0),),
        nominal_overlaps(
            start,
            length,
            allocation_size_rbs=p.scheduler_allocation_size_rbs,
            max_rbs_scheduled=p.max_rbs_scheduled,
        ),
    )


def _prepared() -> tuple[CellScheduleContext, PriorityResult[TimeDomainSchedOutput] | None]:
    context = _context(
        _params(max_total_ues=32, parameters={"max_layers_per_allocation": 1}), cqi=8
    )
    _queued_packets(context, {0: 123})
    result = BaselinePfScheduler().compute_priorities(context)
    _required(result).buffer_bits = torch.tensor([123.0], dtype=REAL)
    return context, result


def _finalize(
    context: CellScheduleContext,
    result: PriorityResult[TimeDomainSchedOutput],
    groups: list[AllocationGroup],
) -> None:
    scheduler = BaselinePfScheduler()
    layout = FrequencyLayout(tuple(groups), context.params.max_rbs_scheduled)
    layout = select_su_layout(context, result, layout)
    paired = scheduler.pair_mu_layers(context, result, [], layout)
    scheduler.finalize_cell(context, result, paired)


def test_candidate_limit_sizes_writeback_and_serves_more_than_seventeen_short_packet_ues() -> None:
    p = _params(max_total_ues=20, parameters={"max_layers_per_allocation": 1})
    p.num_ues = 22
    p.traffic_model = 1
    context = _context(p, cqi=8)
    link = context.link
    arrivals = ArrivalSchedule(
        tuple(FileArrival(ue, ue, 0.0, 0, 1, available_slot=0) for ue in range(p.num_ues)),
        num_slots=p.num_slots,
    )
    detect_active_ues(link.traffic, p, 0, arrivals)
    link.harq.new_process.zero_()

    result = BaselinePfScheduler().schedule_cell(context)

    assert result is not None
    assert len(result.queue_order) == 20
    assert p.num_prbgs == 17
    assert p.max_rbs_scheduled == 272
    assert link.schedule.served_ues.shape[-1] == 20
    assert link.harq.allocation_mask.shape[-1] == 20
    assert link.harq.ack_nack.shape[-1] == 20
    assert link.tx_precoder.shape[-1] == 17
    assert link.schedule.served_ues[0, 0].tolist() == list(result.queue_order)
    assert link.schedule.prb_start is not None
    assert link.schedule.prb_start[0].tolist() == list(range(20))
    assert link.schedule.prb_length is not None
    assert link.schedule.prb_length[0].tolist() == [1] * 20
    assert bool((link.schedule.tbs[0, 0, 0] > 0).all())
    assert link.schedule.payload_bits is not None
    assert link.schedule.payload_bits[0, 0, 0].tolist() == [1] * 20
    assert int((link.traffic.file_size_remaining == 1).sum()) == p.num_ues
    assert isinstance(link.traffic.payload_state, FilePayloadState)
    assert link.traffic.payload_state.balance().queued_bits == p.num_ues
    assert result.buffer_bits is not None
    assert not bool(result.buffer_bits.any())


def test_cross_boundary_writeback_keeps_each_beam_and_exact_transport_block() -> None:
    context, result = _prepared()
    p, link = context.params, context.link
    assert result is not None
    estimates = result.policy_state.rank_estimates
    estimates.effective_channel[0, :3].zero_()
    channel = estimates.effective_channel[0, :3, :, :, :1]
    channel.zero_()
    channel[0, :, 0, 0] = 2**0.5
    channel[1, :, 1, 0] = torch.tensor(8**0.5 * 1j, dtype=channel.dtype, device=channel.device)
    channel[2, :, 2, 0] = -(32**0.5)
    estimates.sinr[0, 0, :3, :, 0] = torch.tensor([2.0, 8.0, 32.0], dtype=REAL)[:, None]
    group = _group(p)
    before_pf = link.pf_average_tbs.clone()
    before_olla = link.olla_offsets.clone()
    expected_mcs, expected_tbs = context.illa.batched_pooled_sinr_to_mcs_to_tbs(
        torch.tensor([2.0] * 8 + [8.0] * 16 + [32.0] * 8, dtype=REAL)[:, None],
        1,
        _required(p.phy),
        target_bler=p.target_bler_pdsch,
        num_physical_prbs=32,
    )
    scheduler = BaselinePfScheduler()

    scheduler._commit_group(context, result, group)

    assert not bool(link.schedule.rank.any())
    assert link.schedule.frequency_instances is not None
    assert link.schedule.frequency_instances[0] == []
    _finalize(context, result, [group])

    schedule = link.schedule
    assert schedule.served_ues.shape[-1] == 32
    assert p.num_prbgs == 17
    assert int(schedule.served_ues[0, 0, 0]) == 0
    assert int(schedule.served_processes[0, 0, 0]) == 3
    assert schedule.prb_start is not None
    assert int(schedule.prb_start[0, 0]) == 8
    assert schedule.prb_length is not None
    assert int(schedule.prb_length[0, 0]) == 32
    assert schedule.mcs[0, 0, 0, 0] == expected_mcs
    assert schedule.tbs[0, 0, 0, 0] == expected_tbs
    assert float(schedule.tbs[0, 0, 0, 0]) > 123
    assert schedule.payload_bits is not None
    assert float(schedule.payload_bits[0, 0, 0, 0]) == 123
    assert float(link.traffic.file_size_remaining[0]) == 0
    assert result.buffer_bits is not None
    assert float(result.buffer_bits[0]) == 0
    assert schedule.frequency_instances is not None
    instances = schedule.frequency_instances[0]
    assert [(i.allocation, i.prb_start, i.prb_length) for i in instances] == [
        (0, 8, 8),
        (0, 16, 16),
        (0, 32, 8),
    ]
    torch.testing.assert_close(
        torch.cat([i.precoder for i in instances]),
        rzf_precoder(channel.flatten(0, 1)[8:40], p.scheduler.parameters.rzf_regularization),
    )
    assert not bool(link.tx_precoder.any())
    torch.testing.assert_close(link.pf_average_tbs, before_pf, rtol=0, atol=0)
    torch.testing.assert_close(link.olla_offsets, before_olla, rtol=0, atol=0)

    schedule.clear_cell(0)
    assert schedule.frequency_instances[0] == []
    assert bool((schedule.prb_start[0] == -1).all())
    assert not bool(schedule.prb_length[0].any())
    assert not bool(schedule.payload_bits[0].any())


@pytest.mark.parametrize(
    ("unusable_allocation", "expected_start", "expected_width"),
    [(0, 16, 256), (8, 0, 128), (16, 0, 256)],
)
def test_full_buffer_scheduling_retains_a_contiguous_run_when_one_srs_allocation_is_zero(
    unusable_allocation: int, expected_start: int, expected_width: int
) -> None:
    context = _context(cqi=8)
    link = context.link
    link.traffic.active_mask[:] = False
    link.traffic.active_mask[0] = True
    link.harq.new_process[0] = 0
    _required(_required(context.feedback)["srs"].singular_values)[0, :, :, unusable_allocation] = 0
    before_pf = link.pf_average_tbs.clone()

    result = BaselinePfScheduler().schedule_cell(context)

    schedule = link.schedule
    assert result is not None
    assert result.policy_state.rank_estimates.tbs[0, 0, unusable_allocation] == 0
    assert int((schedule.rank > 0).sum()) == 1
    assert int(schedule.served_ues[0, 0, 0]) == 0
    assert int(schedule.served_processes[0, 0, 0]) == 0
    assert schedule.prb_start is not None
    assert int(schedule.prb_start[0, 0]) == expected_start
    assert schedule.prb_length is not None
    assert int(schedule.prb_length[0, 0]) == expected_width
    mcs, tbs = context.illa.batched_pooled_sinr_to_mcs_to_tbs(
        torch.full((expected_width, 1), 8.0 * 17 / 16, dtype=REAL),
        1,
        _required(context.params.phy),
        target_bler=context.params.target_bler_pdsch,
        num_physical_prbs=expected_width,
    )
    assert schedule.mcs[0, 0, 0, 0] == mcs
    assert schedule.tbs[0, 0, 0, 0] == tbs
    assert schedule.payload_bits is not None
    assert schedule.payload_bits[0, 0, 0, 0] == tbs
    assert schedule.frequency_instances is not None
    assert [(i.prb_start, i.prb_length) for i in schedule.frequency_instances[0]] == [
        (start, 16) for start in range(expected_start, expected_start + expected_width, 16)
    ]
    torch.testing.assert_close(link.pf_average_tbs, before_pf, rtol=0, atol=0)


def test_fallback_preserves_partial_overlap_beams_and_credits_only_the_selected_payload() -> None:
    context, result = _prepared()
    assert result is not None
    estimates = result.policy_state.rank_estimates
    estimates.effective_channel[0, 1].zero_()
    estimates.tbs[0, 0, 1] = 0
    estimates.sinr[0, 0, :3, :, 0] = torch.tensor([2.0, 0.0, 32.0], dtype=REAL)[:, None]

    _finalize(context, result, [_group(context.params)])

    schedule = context.link.schedule
    assert schedule.prb_start is not None
    assert int(schedule.prb_start[0, 0]) == 32
    assert schedule.prb_length is not None
    assert int(schedule.prb_length[0, 0]) == 8
    assert schedule.frequency_instances is not None
    (instance,) = schedule.frequency_instances[0]
    assert (instance.prb_start, instance.prb_length) == (32, 8)
    torch.testing.assert_close(
        instance.precoder,
        rzf_precoder(
            estimates.effective_channel[0, 2, :8, :, :1],
            context.params.scheduler.parameters.rzf_regularization,
        ),
    )
    assert schedule.payload_bits is not None
    assert float(schedule.payload_bits[0, 0, 0, 0]) == 123
    assert float(context.link.traffic.file_size_remaining[0]) == 0
    assert result.buffer_bits is not None
    assert float(result.buffer_bits[0]) == 0


@pytest.mark.parametrize("usable_allocations", [1, 16])
def test_zero_nominal_tbs_clips_only_when_the_full_range_has_no_supported_mcs(
    usable_allocations: int,
) -> None:
    context, result = _prepared()
    assert result is not None
    estimates = result.policy_state.rank_estimates
    sinr = estimates.sinr[0, 0, :, :, :1]
    sinr[usable_allocations:] = 0
    estimates.mcs[0, 0], estimates.tbs[0, 0] = context.illa.batched_pooled_sinr_to_mcs_to_tbs(
        sinr, 1, _required(context.params.phy), target_bler=context.params.target_bler_pdsch
    )
    assert bool((estimates.tbs[0, 0, usable_allocations:] == 0).all())
    full_mcs, _ = context.illa.batched_pooled_sinr_to_mcs_to_tbs(
        sinr.flatten(0, 1),
        1,
        _required(context.params.phy),
        target_bler=context.params.target_bler_pdsch,
        num_physical_prbs=272,
    )
    assert (int(full_mcs) >= 0) == (usable_allocations == 16)

    _finalize(context, result, [_group(context.params, 0, 272)])

    schedule = context.link.schedule
    assert schedule.prb_start is not None
    assert int(schedule.prb_start[0, 0]) == 0
    assert schedule.prb_length is not None
    assert int(schedule.prb_length[0, 0]) == (272 if usable_allocations == 16 else 16)
    assert int(schedule.mcs[0, 0, 0, 0]) >= 0
    assert float(schedule.tbs[0, 0, 0, 0]) > 0


@pytest.mark.parametrize(
    ("profile", "nominal_tbs", "expected_start", "tied_alternative"),
    [
        ([0.5, 0.3, 0.0], [528, 0, 0], 0, False),
        ([0.5, 0.3, 0.01], [528, 0, 0], 0, False),
        ([0.01, 0.5, 0.3, 0.01, 0.0], [0, 528, 0, 0, 0], 16, False),
        ([10.0, 10.0, 0.3, 0.0], [5760, 5760, 0, 0], 0, False),
        pytest.param([0.2, 0.5, 0.2, 0.0], [0, 528, 0, 0], 0, True, id="equal-tbs-at-origin"),
        pytest.param(
            [0.0, 0.2, 0.5, 0.2, 0.0],
            [0, 0, 528, 0, 0],
            16,
            True,
            id="equal-tbs-after-unused-prbs",
        ),
    ],
)
def test_fallback_scores_subranges_without_excluding_zero_standalone_tbs(
    profile: list[float], nominal_tbs: list[int], expected_start: int, tied_alternative: bool
) -> None:
    context, result = _prepared()
    assert result is not None
    estimates = result.policy_state.rank_estimates
    values = torch.tensor(profile, dtype=REAL)
    count = len(profile)
    estimates.effective_channel[0, :count].zero_()
    channel = estimates.effective_channel[0, :count, :, :, :1]
    channel.zero_()
    channel[:, :, 0, 0] = values.sqrt()[:, None]
    estimates.sinr[0, 0, :count, :, 0] = values[:, None]
    estimates.mcs[0, 0, :count], estimates.tbs[0, 0, :count] = (
        context.illa.batched_pooled_sinr_to_mcs_to_tbs(
            values[:, None, None],
            1,
            _required(context.params.phy),
            target_bler=context.params.target_bler_pdsch,
        )
    )
    assert estimates.tbs[0, 0, :count].tolist() == nominal_tbs
    first = expected_start // 16
    expected_mcs, expected_tbs = context.illa.batched_pooled_sinr_to_mcs_to_tbs(
        values[first : first + 2].repeat_interleave(16)[:, None],
        1,
        _required(context.params.phy),
        target_bler=context.params.target_bler_pdsch,
        num_physical_prbs=32,
    )
    assert expected_tbs > max(nominal_tbs)

    _finalize(context, result, [_group(context.params, 0, 16 * count)])

    schedule = context.link.schedule
    assert schedule.prb_start is not None
    assert int(schedule.prb_start[0, 0]) == expected_start
    assert schedule.prb_length is not None
    assert int(schedule.prb_length[0, 0]) == 32
    assert schedule.mcs[0, 0, 0, 0] == expected_mcs
    assert schedule.tbs[0, 0, 0, 0] == expected_tbs
    assert schedule.frequency_instances is not None
    assert [(i.prb_start, i.prb_length) for i in schedule.frequency_instances[0]] == [
        (expected_start, 16),
        (expected_start + 16, 16),
    ]
    if tied_alternative:
        earlier, later = schedule.frequency_instances[0]
        alternative_first = later.prb_start // 16
        _, alternative_tbs = context.illa.batched_pooled_sinr_to_mcs_to_tbs(
            values[alternative_first : alternative_first + 2].repeat_interleave(16)[:, None],
            1,
            _required(context.params.phy),
            target_bler=context.params.target_bler_pdsch,
            num_physical_prbs=earlier.prb_length + later.prb_length,
        )
        assert alternative_tbs == expected_tbs > 0
        assert earlier.prb_start == expected_start < later.prb_start
        longer_mcs, _ = context.illa.batched_pooled_sinr_to_mcs_to_tbs(
            values[first : first + 3].repeat_interleave(16)[:, None],
            1,
            _required(context.params.phy),
            target_bler=context.params.target_bler_pdsch,
            num_physical_prbs=48,
        )
        assert int(longer_mcs) == -1
    assert schedule.payload_bits is not None
    assert float(schedule.payload_bits[0, 0, 0, 0]) == 123
    assert float(context.link.traffic.file_size_remaining[0]) == 0


def test_exact_width_curve_keeps_the_longer_usable_run_when_it_meets_the_bler_target() -> None:
    context = _context(cqi=0.374)
    link = context.link
    link.traffic.active_mask[:] = False
    link.traffic.active_mask[0] = True
    link.harq.new_process[0] = 0
    _required(_required(context.feedback)["srs"].singular_values)[0, :, :, -1] = 0
    expected_mcs, expected_tbs = context.illa.batched_pooled_sinr_to_mcs_to_tbs(
        torch.full((256, 1), 0.374, dtype=REAL),
        1,
        _required(context.params.phy),
        target_bler=context.params.target_bler_pdsch,
        num_physical_prbs=256,
    )

    result = BaselinePfScheduler().schedule_cell(context)

    assert result is not None
    assert bool((result.policy_state.rank_estimates.tbs[0, 0, :-1] > 0).all())
    assert link.schedule.prb_start is not None
    assert int(link.schedule.prb_start[0, 0]) == 0
    assert link.schedule.prb_length is not None
    assert int(link.schedule.prb_length[0, 0]) == 256
    assert link.schedule.tbs[0, 0, 0, 0] == expected_tbs
    assert link.schedule.mcs[0, 0, 0, 0] == expected_mcs == 0


@pytest.mark.parametrize("buffer_fraction", [0.5, 1.0, 2.0, float("inf")])
def test_underfill_changes_only_payload_not_the_selected_transmission(
    buffer_fraction: float,
) -> None:
    full_context, full_result = _prepared()
    full_context.params.traffic_model = 0
    full_context.link.traffic.file_queues = None
    assert full_result is not None
    assert full_result.buffer_bits is not None
    full_result.buffer_bits.fill_(float("inf"))
    _finalize(full_context, full_result, [_group(full_context.params)])
    full = full_context.link.schedule
    tbs = float(full.tbs[0, 0, 0, 0])
    assert tbs > 0

    context, result = _prepared()
    demand = buffer_fraction * tbs
    if buffer_fraction == float("inf"):
        context.params.traffic_model = 0
        context.link.traffic.file_queues = None
        context.link.traffic.file_size_remaining[0] = demand
    else:
        _queued_packets(context, {0: int(demand)})
    assert result is not None
    assert result.buffer_bits is not None
    result.buffer_bits.fill_(demand)

    _finalize(context, result, [_group(context.params)])

    schedule = context.link.schedule
    for name in ("rank", "mcs", "tbs", "prb_start", "prb_length"):
        torch.testing.assert_close(getattr(schedule, name), getattr(full, name), rtol=0, atol=0)
    for actual, expected in zip(
        _required(schedule.frequency_instances)[0],
        _required(full.frequency_instances)[0],
        strict=True,
    ):
        torch.testing.assert_close(actual.precoder, expected.precoder, rtol=0, atol=0)
    payload = min(demand, tbs)
    assert schedule.payload_bits is not None
    assert float(schedule.payload_bits[0, 0, 0, 0]) == payload
    assert float(context.link.traffic.file_size_remaining[0]) == demand - payload
    assert float(result.buffer_bits[0]) == demand - payload


@pytest.mark.parametrize(
    "failure_case", ["zero_channel", "zero_tds_sinr", "near_zero_joint_channel"]
)
def test_an_unusable_group_leaves_its_prbs_idle_and_preserves_buffer(failure_case: str) -> None:
    context, result = _prepared()
    assert result is not None
    estimates = result.policy_state.rank_estimates
    if failure_case == "zero_channel":
        estimates.effective_channel.zero_()
    elif failure_case == "zero_tds_sinr":
        estimates.sinr.zero_()
        assert bool(estimates.effective_channel[0, 0].abs().any())
    else:
        estimates.effective_channel.mul_(1e-10)

    _finalize(context, result, [_group(context.params)])

    assert not bool(context.link.schedule.rank.any())
    assert context.link.schedule.frequency_instances is not None
    assert context.link.schedule.frequency_instances[0] == []
    assert float(context.link.traffic.file_size_remaining[0]) == 123
    assert result.buffer_bits is not None
    assert float(result.buffer_bits[0]) == 123


@pytest.mark.parametrize("mode", ["chase", "ir"])
def test_missing_harq_history_storage_is_rejected_before_clearing_a_schedule(mode: str) -> None:
    context, _ = _prepared()
    context.params.harq = replace(context.params.harq, mode=mode)
    context.link.schedule.served_ues[0, 0, 0] = 2

    with pytest.raises(ValueError, match="requires original allocation history"):
        BaselinePfScheduler().schedule_cell(context)

    assert int(context.link.schedule.served_ues[0, 0, 0]) == 2


def test_retransmission_preserves_original_values_beside_new_data() -> None:
    context, result = _prepared()
    new_data = _group(context.params, start=0, length=8)
    original = HarqTransmissionId(0, 0, 0)
    context.link.harq.allocation_history = HarqAllocationHistoryStore()
    _retain(context.link.harq, _transmission(0, 0, [8], slot=0), coded_tbs=100, payload_bits=90)
    retransmission = replace(
        _group(context.params, start=8, length=8),
        members=(AllocationMember(0, 0, 0, 1, 0, original, 0),),
    )

    assert result is not None
    _finalize(context, result, [new_data, retransmission])

    schedule = context.link.schedule
    assert int(schedule.mcs[0, 0, 0, 1]) == 8
    assert float(schedule.tbs[0, 0, 0, 1]) == 100
    assert schedule.payload_bits is not None
    assert float(schedule.payload_bits[0, 0, 0, 1]) == 90
    assert float(schedule.payload_bits[0, 0, 0, 0]) == 123
    assert float(context.link.traffic.file_size_remaining[0]) == 0


@pytest.mark.parametrize("first_gain, expected_width", [(0.0, 0), (0.5, 16)])
def test_su_fallback_cannot_separate_new_data_from_its_ues_retransmission(
    first_gain: float, expected_width: int
) -> None:
    context, result = _prepared()
    assert result is not None
    estimates = result.policy_state.rank_estimates
    estimates.effective_channel.zero_()
    estimates.effective_channel[0, :4, :, 0, 0] = torch.tensor(
        [8.0, first_gain, 0.0, 10.0], dtype=REAL
    ).sqrt()[:, None]
    estimates.sinr[0, 0, :4, :, 0] = torch.tensor([8.0, first_gain, 0.0, 10.0], dtype=REAL)[:, None]
    old = replace(
        _group(context.params, 0, 16),
        members=(AllocationMember(0, 0, 0, 1, 0, HarqTransmissionId(0, 0, 0), 0),),
    )
    new = _group(context.params, 16, 48)
    layout = FrequencyLayout((old, new), context.params.max_rbs_scheduled)

    selected = select_su_layout(context, result, layout)

    assert selected.groups[0] is old
    if expected_width:
        assert (selected.groups[1].prb_start, selected.groups[1].prb_length) == (16, expected_width)
        assert selected.groups[1].members == new.members
    else:
        assert selected.groups[1].members == ()


def test_spanning_new_tb_is_counted_once_beside_its_rank_two_retransmission() -> None:
    context, result, finalized, original, _, _ = _finalization_fixture()
    before_pf = context.link.pf_average_tbs.clone()
    before_olla = context.link.olla_offsets.clone()

    assert result is not None
    write_allocations(context, result, finalized)
    commit_harq_schedule(context.link.harq, context.link.schedule, slot=7)

    schedule = context.link.schedule
    assert schedule.served_processes[0, :2, :3].tolist() == [[0, 3, 0], [-1, 0, 3]]
    assert (int(schedule.rank[0, 0, 0, 0]), int(schedule.mcs[0, 0, 0, 0])) == (2, 8)
    assert float(schedule.tbs[0, 0, 0, 0]) == 400
    assert schedule.payload_bits is not None
    assert float(schedule.payload_bits[0, 0, 0, 0]) == 300
    for run in _required(finalized.new_tb_evaluations):
        for index in run.group_indices:
            position = int((schedule.served_ues[0, :, index] == run.ue_id).nonzero()[0])
            assert int(schedule.mcs[0, 0, position, index]) == run.supported_mcs
            assert float(schedule.tbs[0, 0, position, index]) == run.supported_tbs
            assert float(schedule.payload_bits[0, 0, position, index]) == [123, 500][run.ue_id]
    assert result.buffer_bits is not None
    assert result.buffer_bits.tolist() == [0, 0, 700]
    assert context.link.traffic.file_size_remaining[:3].tolist() == [123, 500, 700]
    assert context.link.harq.allocation_history is not None
    assert context.link.harq.allocation_history.get(original.identity) is original
    history = context.link.harq.allocation_history.get(
        transmission_identity(context.link.harq, 0, 3)
    )
    assert history is not None
    assert tuple(a.prb_length for a in history.allocations) == (8, 16)
    torch.testing.assert_close(context.link.pf_average_tbs, before_pf, rtol=0, atol=0)
    torch.testing.assert_close(context.link.olla_offsets, before_olla, rtol=0, atol=0)
    for instance in _required(schedule.frequency_instances)[0]:
        evaluation = finalized.allocations[instance.allocation]
        assert evaluation is not None
        torch.testing.assert_close(
            instance.precoder,
            evaluation.precoder[
                instance.prb_start - evaluation.group.prb_start : instance.prb_start
                - evaluation.group.prb_start
                + instance.prb_length
            ],
            rtol=0,
            atol=0,
        )


@pytest.mark.parametrize("retransmission", [False, True])
def test_mcs_zero_is_written_and_committed_for_new_and_retry_transport_blocks(
    retransmission: bool,
) -> None:
    context, result, finalized, _, _, _ = _finalization_fixture()
    harq = context.link.harq
    if retransmission:
        ue, process = 0, 0
        harq.mcs[ue, process] = 0
    else:
        first, *others = _required(finalized.new_tb_evaluations)
        ue, process = first.ue_id, first.process_id
        finalized = replace(
            finalized, new_tb_evaluations=(replace(first, supported_mcs=0), *others)
        )

    assert result is not None
    write_allocations(context, result, finalized)
    commit_harq_schedule(harq, context.link.schedule, slot=7)

    schedule = context.link.schedule
    selected = (schedule.served_ues[context.cell] == ue) & (
        schedule.served_processes[context.cell] == process
    )
    assert bool(selected.any())
    assert bool((schedule.mcs[context.cell, 0][selected] == 0).all())
    assert bool((schedule.tbs[context.cell, 0][selected] > 0).all())
    assert int(harq.mcs[ue, process]) == 0
    assert result.buffer_bits is not None
    assert result.buffer_bits.tolist() == [0, 0, 700]


@pytest.mark.parametrize("order", [(0, 2, 1), (2, 0, 1)])
def test_unordered_new_tb_groups_preserve_schedule_indices_and_payload_accounting(
    order: tuple[int, int, int],
) -> None:
    context, result, finalized, original, search, evaluation = _finalization_fixture()
    assert result is not None
    _populate_previous_schedule(context, result, finalized)
    schedule = context.link.schedule
    expected = {
        name: getattr(schedule, name)[..., list(order)].clone()
        for name in (
            "served_ues",
            "served_processes",
            "rank",
            "mcs",
            "tbs",
            "payload_bits",
            "prb_start",
            "prb_length",
        )
    }
    layout = replace(evaluation.layout, groups=tuple(evaluation.layout.groups[i] for i in order))
    state = search.evaluate_layout(layout)
    finalized = search.finalize_transmissions(state, harq=context.link.harq)

    write_allocations(context, result, finalized)

    for name, values in expected.items():
        torch.testing.assert_close(getattr(schedule, name)[..., :3], values, rtol=0, atol=0)
    assert result.buffer_bits is not None
    assert result.buffer_bits.tolist() == [0, 0, 700]
    assert context.link.traffic.file_size_remaining[:3].tolist() == [123, 500, 700]
    expected_instances = [
        (
            group_index,
            overlap.prb_start,
            overlap.prb_length,
            _required(evaluation).precoder[
                overlap.prb_start - _required(evaluation).group.prb_start : overlap.prb_start
                - _required(evaluation).group.prb_start
                + overlap.prb_length
            ],
        )
        for group_index, evaluation in enumerate(finalized.allocations)
        for overlap in _required(evaluation).group.frequency_overlaps
    ]
    assert schedule.frequency_instances is not None
    actual_instances = [
        (instance.allocation, instance.prb_start, instance.prb_length, instance.precoder)
        for instance in schedule.frequency_instances[context.cell]
    ]
    torch.testing.assert_close(actual_instances, expected_instances, rtol=0, atol=0)
    commit_harq_schedule(context.link.harq, schedule, slot=7)
    assert context.link.harq.allocation_history is not None
    assert context.link.harq.allocation_history.get(original.identity) is original
    for tb in _required(finalized.new_tb_evaluations):
        history = context.link.harq.allocation_history.get(
            transmission_identity(context.link.harq, tb.ue_id, tb.process_id)
        )
        assert history is not None
        assert tuple(allocation.prb_length for allocation in history.allocations) == (8, 16)


def _unordered_retry_fixture() -> tuple[
    CellScheduleContext,
    PriorityResult[TimeDomainSchedOutput] | None,
    FrequencyLayoutEvaluation,
    HarqAllocationHistory,
]:
    p = _params()
    p.harq = replace(p.harq, mode="chase")
    context = _context(p)
    result = BaselinePfScheduler().compute_priorities(context)
    _required(result).buffer_bits = context.link.traffic.file_size_remaining.clone()
    original = _transmission(0, 0, [8, 8])
    _retain(context.link.harq, original)
    context.link.harq.num_attempts[0, 0] = 1
    groups = tuple(
        _layout_group(position * 8, 8, AllocationMember(0, 0, 0, 1, 0, original.identity, index))
        for position, index in enumerate((0, 1))
    )
    _, _, estimates, inputs, _, _ = _pairing_fixture()
    search = AllocationSearch(estimates, **inputs)
    state = search.evaluate_layout(FrequencyLayout(tuple(reversed(groups)), p.max_rbs_scheduled))
    finalized = search.finalize_transmissions(state, harq=context.link.harq)
    return context, result, finalized, original


def test_unordered_retry_groups_preserve_original_allocation_history() -> None:
    context, result, finalized, original = _unordered_retry_fixture()
    assert result is not None
    assert result.buffer_bits is not None
    before_buffer = result.buffer_bits.clone()

    write_allocations(context, result, finalized)
    commit_harq_schedule(context.link.harq, context.link.schedule, slot=7)

    schedule = context.link.schedule
    assert schedule.prb_start is not None
    assert schedule.prb_start[context.cell, :2].tolist() == [8, 0]
    assert schedule.prb_length is not None
    assert schedule.prb_length[context.cell, :2].tolist() == [8, 8]
    assert schedule.served_processes[context.cell, 0, :2].tolist() == [0, 0]
    assert schedule.mcs[context.cell, 0, 0, :2].tolist() == [8, 8]
    assert schedule.tbs[context.cell, 0, 0, :2].tolist() == [500, 500]
    assert schedule.payload_bits is not None
    assert schedule.payload_bits[context.cell, 0, 0, :2].tolist() == [450, 450]
    assert context.link.harq.allocation_history is not None
    assert context.link.harq.allocation_history.get(original.identity) is original
    torch.testing.assert_close(result.buffer_bits, before_buffer, rtol=0, atol=0)


@pytest.mark.parametrize("original_indices", [(0,), (0, 0), (1, 0)])
def test_retry_writeback_rejects_missing_duplicate_or_physically_reversed_allocations(
    original_indices: tuple[int] | tuple[int, int],
) -> None:
    context, result, finalized, _ = _unordered_retry_fixture()
    assert result is not None
    _populate_previous_schedule(context, result, finalized)
    allocations = []
    ordered = sorted(finalized.allocations, key=lambda item: _required(item).group.prb_start)
    for evaluation, index in zip(ordered, original_indices):
        assert evaluation is not None
        member = replace(evaluation.group.members[0], original_allocation_index=index)
        group = replace(evaluation.group, members=(member,))
        allocations.append(replace(evaluation, group=group))
    finalized = replace(
        finalized,
        layout=replace(finalized.layout, groups=tuple(e.group for e in allocations)),
        allocations=tuple(allocations),
    )
    before = _writeback_snapshot(context, result)

    with pytest.raises(
        ValueError, match="HARQ writeback requires every original allocation in order"
    ):
        write_allocations(context, result, finalized)

    _assert_writeback_unchanged(context, result, before)


@pytest.mark.parametrize("mode", ["chase", "ir"])
def test_receiver_combines_old_packet_and_delivers_each_payload_once(mode: str) -> None:
    context, result, finalized, _, _, _ = _finalization_fixture(mode)
    p, link = context.params, context.link
    assert result is not None
    write_allocations(context, result, finalized)
    commit_harq_schedule(link.harq, link.schedule, slot=7)
    p.freq_granularity = "prbg"
    p.total_res = p.num_prbgs
    p.noise_floor_sc = 1.0
    channel = torch.eye(4, dtype=COMPLEX).expand(p.num_cells, p.total_res, 4, 4).clone()
    channels, covariances, metadata, _ = _collect_ue_pass1(
        7,
        p,
        link,
        context.serving_cell_ues,
        torch.zeros(p.num_cells, dtype=REAL),
        0,
        0,
        0,
        torch.empty(0, dtype=torch.long),
        channel_cache={0: (0, channel)},
    )
    assert [(meta.cp, meta.harq_retr, meta.physical_prbs) for meta in metadata] == [
        (0, True, 8),
        (3, False, 24),
    ]
    model = harq_model_from_params(p.harq)
    outcomes = _apply_procs(
        metadata, _batch_all_mmse(channels, covariances, 4), p, model, rand_draws=torch.ones(2)
    )
    delivered = model.step(
        link.harq, [outcome.harq for outcome in outcomes], retx_delay=4, max_retrans=4
    )

    assert delivered == [300, 123]
    assert not bool(link.harq.process_occupied[0, 0])
    assert not bool(link.harq.process_occupied[0, 3])
    assert link.harq.allocation_history is not None
    assert link.harq.allocation_history.get(transmission_identity(link.harq, 1, 0)) is not None


def _replace_joint_evaluation(
    finalized: FrequencyLayoutEvaluation, group_index: int, **changes: object
) -> FrequencyLayoutEvaluation:
    allocations = list(finalized.allocations)
    allocations[group_index] = replace(_required(allocations[group_index]), **changes)
    groups = list(finalized.layout.groups)
    groups[group_index] = _required(allocations[group_index]).group
    return replace(
        finalized,
        layout=replace(finalized.layout, groups=tuple(groups)),
        allocations=tuple(allocations),
    )


def _corrupt_writeback_input(
    finalized: FrequencyLayoutEvaluation, corruption: str
) -> FrequencyLayoutEvaluation:
    first_tb, second_tb = _required(finalized.new_tb_evaluations)
    if corruption in {"missing_estimate", "new_rank", "invalid_mcs", "missing_group"}:
        if corruption == "missing_estimate":
            estimates = (second_tb,)
        elif corruption == "new_rank":
            estimates = (replace(first_tb, rank=2), second_tb)
        elif corruption == "invalid_mcs":
            estimates = (replace(first_tb, supported_mcs=-1), second_tb)
        else:
            estimates = (replace(first_tb, group_indices=first_tb.group_indices[1:]), second_tb)
        return replace(finalized, new_tb_evaluations=estimates)
    if corruption in {"retry_rank", "retry_index"}:
        evaluation = finalized.allocations[0]
        assert evaluation is not None
        member = evaluation.group.members[0]
        if corruption == "retry_rank":
            group = replace(evaluation.group, members=(replace(member, rank=1),))
            return _replace_joint_evaluation(
                finalized,
                0,
                group=group,
                precoder=evaluation.precoder[..., :1],
                sinr=evaluation.sinr[:, :1],
                harq_sinr=evaluation.harq_sinr[:, :1],
            )
        group = replace(evaluation.group, members=(replace(member, original_allocation_index=1),))
        return _replace_joint_evaluation(finalized, 0, group=group)
    if corruption == "nan_precoder":
        evaluation = finalized.allocations[1]
        assert evaluation is not None
        return _replace_joint_evaluation(
            finalized, 1, precoder=torch.full_like(evaluation.precoder, float("nan"))
        )
    assert corruption == "second_new_tb"
    group = finalized.layout.groups[2]
    replacement = replace(
        group,
        members=tuple(
            replace(member, process_id=1) if member.ue_id == second_tb.ue_id else member
            for member in group.members
        ),
    )
    return replace(
        _replace_joint_evaluation(finalized, 2, group=replacement),
        new_tb_evaluations=(
            first_tb,
            replace(second_tb, group_indices=(1,)),
            replace(second_tb, process_id=1, group_indices=(2,)),
        ),
    )


def _populate_previous_schedule(
    context: CellScheduleContext,
    result: PriorityResult[TimeDomainSchedOutput],
    finalized: FrequencyLayoutEvaluation,
) -> None:
    assert result.buffer_bits is not None
    buffered = result.buffer_bits.clone()
    remaining = context.link.traffic.file_size_remaining.clone()
    queues = deepcopy(context.link.traffic.file_queues)
    write_allocations(context, result, finalized)
    result.buffer_bits.copy_(buffered)
    context.link.traffic.file_size_remaining.copy_(remaining)
    context.link.traffic.file_queues = queues


def _writeback_snapshot(
    context: CellScheduleContext, result: PriorityResult[TimeDomainSchedOutput]
) -> tuple[dict[str, object], torch.Tensor, torch.Tensor]:
    assert result.buffer_bits is not None
    return (
        asdict(context.link.schedule),
        result.buffer_bits.clone(),
        context.link.traffic.file_size_remaining.clone(),
    )


def _assert_writeback_unchanged(
    context: CellScheduleContext,
    result: PriorityResult[TimeDomainSchedOutput],
    before: tuple[dict[str, object], torch.Tensor, torch.Tensor],
) -> None:
    torch.testing.assert_close(_writeback_snapshot(context, result), before, rtol=0, atol=0)


@pytest.mark.parametrize("layout_kind", ["mixed", "empty", "retry_only"])
def test_writeback_requires_completed_tb_evaluation_before_mutation(layout_kind: str) -> None:
    context, result, finalized, _, search, _ = _finalization_fixture()
    assert result is not None
    _populate_previous_schedule(context, result, finalized)
    groups = finalized.layout.groups
    if layout_kind != "mixed":
        groups = () if layout_kind == "empty" else groups[:1]
    unevaluated = search.evaluate_layout(replace(finalized.layout, groups=groups))
    before = _writeback_snapshot(context, result)

    assert unevaluated.new_tb_evaluations is None
    with pytest.raises(ValueError, match="whole-TB estimates must be calculated before writeback"):
        write_allocations(context, result, unevaluated)

    _assert_writeback_unchanged(context, result, before)
    evaluated = search.finalize_transmissions(unevaluated, harq=context.link.harq)
    if layout_kind != "mixed":
        assert evaluated.new_tb_evaluations == ()
    write_allocations(context, result, evaluated)
    if layout_kind != "mixed":
        torch.testing.assert_close(result.buffer_bits, before[1], rtol=0, atol=0)
        torch.testing.assert_close(
            context.link.traffic.file_size_remaining, before[2], rtol=0, atol=0
        )
        assert int((context.link.schedule.served_ues >= 0).sum()) == (layout_kind == "retry_only")


@pytest.mark.parametrize(
    ("corruption", "message"),
    [
        (
            "invalid_mcs",
            "UE 0 process 3 group_index 1: final writeback requires usable transport-block values",
        ),
        (
            "retry_rank",
            "UE 0 process 0 group_index 0: retransmission rank 1 differs from original rank 2",
        ),
        (
            "retry_index",
            "UE 0 process 0 group_index 0: original_allocation_index 1 is outside [0, 1)",
        ),
        (
            "missing_group",
            "UE 0 process 3 group_index 1: whole-TB estimate does not include this group: (2,)",
        ),
        ("missing_estimate", "UE 0 process 3 group_index 1: whole-TB estimate is missing"),
        (
            "new_rank",
            "UE 0 process 3 group_index 1: new-data rank 1 differs from estimated rank 2",
        ),
        (
            "second_new_tb",
            "the baseline scheduler permits at most one new transport block per UE per slot",
        ),
        (
            "nan_precoder",
            "joint precoders must match the allocation's frequency and layer axes",
        ),
    ],
)
def test_invalid_writeback_fails_before_schedule_or_buffer_mutation(
    corruption: str, message: str
) -> None:
    context, result, finalized, _, _, _ = _finalization_fixture()
    assert result is not None
    _populate_previous_schedule(context, result, finalized)
    bad = _corrupt_writeback_input(finalized, corruption)
    before = _writeback_snapshot(context, result)

    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        write_allocations(context, result, bad)

    _assert_writeback_unchanged(context, result, before)


@pytest.mark.parametrize(
    ("corruption", "message"),
    [
        ("missing_store", "HARQ allocation history is unavailable"),
        ("missing_record", "original HARQ allocation record is missing"),
        ("identity_mismatch", "HARQ identity belongs to UE 0 process 1"),
        (
            "stale_process",
            "HARQ identity is stale: initial slot 0 differs from current initial slot 1",
        ),
        (
            "stale_history",
            "UE 0 process 0 has HARQ allocation history for a different TB generation",
        ),
        ("uncommitted_process", "UE 0 process 0 has no committed HARQ transmission"),
        (
            "width_mismatch",
            "retransmission width 8 PRBs differs from original width 7 PRBs at original_allocation_index 0",
        ),
    ],
)
def test_retry_validation_identifies_process_group_and_failure_before_writeback(
    corruption: str, message: str
) -> None:
    context, result, finalized, original = _unordered_retry_fixture()
    assert result is not None
    _populate_previous_schedule(context, result, finalized)
    harq = context.link.harq
    if corruption == "missing_store":
        harq.allocation_history = None
    elif corruption == "missing_record":
        assert harq.allocation_history is not None
        harq.allocation_history.release(original.identity)
    elif corruption in {"identity_mismatch", "stale_history"}:
        evaluation = finalized.allocations[1]
        assert evaluation is not None
        member = evaluation.group.members[0]
        identity = replace(
            _required(member.harq),
            **({"process_id": 1} if corruption == "identity_mismatch" else {"initial_slot": 1}),
        )
        group = replace(evaluation.group, members=(replace(member, harq=identity),))
        finalized = _replace_joint_evaluation(finalized, 1, group=group)
    elif corruption == "stale_process":
        harq.initial_slot[0, 0] = 1
    elif corruption == "uncommitted_process":
        harq.process_occupied[0, 0] = False
    else:
        assert corruption == "width_mismatch"
        assert harq.allocation_history is not None
        harq.allocation_history.release(original.identity)
        harq.allocation_history.record(
            replace(
                original,
                allocations=(
                    replace(original.allocations[0], prb_length=7),
                    original.allocations[1],
                ),
            )
        )
    before = _writeback_snapshot(context, result)
    before_harq = {
        name: value.clone() for name, value in vars(harq).items() if isinstance(value, torch.Tensor)
    }
    history = harq.allocation_history
    before_history = None if history is None else history.get(original.identity)

    expected = f"UE 0 process 0 group_index 1: {message}"
    with pytest.raises(ValueError, match=f"^{re.escape(expected)}$") as error:
        write_allocations(context, result, finalized)

    assert isinstance(error.value.__cause__, ValueError)
    _assert_writeback_unchanged(context, result, before)
    for name, value in before_harq.items():
        torch.testing.assert_close(getattr(harq, name), value, rtol=0, atol=0)
    assert harq.allocation_history is history
    if history is not None:
        assert history.get(original.identity) == before_history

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

"""Baseline scheduler downlink delivery and MU retransmission lifecycle integration."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import fields, replace
from itertools import pairwise
from typing import Any

import pytest
import torch

import aerial_sls as sls
import aerial_sls.sim as sim_module
from aerial_sls.api.simulation import Simulation
from aerial_sls.harq.history import (
    HarqAllocationHistory,
    HarqAllocationHistoryStore,
    HarqAllocationRef,
)
from aerial_sls.harq.mac import pending_processes
from aerial_sls.harq.protocol import HarqModel, HarqStepInput
from aerial_sls.harq.transmission import transmission_identity
from aerial_sls.link_adaptation.olla import OLLA, OllaFeedback
from aerial_sls.results import SchedulerStats
from aerial_sls.runtime import RuntimeContext
from aerial_sls.scheduler.baseline.config import BaselineParameters
from aerial_sls.scheduler.baseline.frequency_evaluation import FrequencyLayoutEvaluation
from aerial_sls.scheduler.baseline.groups import FrequencyLayout
from aerial_sls.scheduler.baseline.pairing import AllocationSearch
from aerial_sls.scheduler.baseline.scheduler import (
    BaselinePfScheduler,
    FrequencySearchState,
    TimeDomainSchedOutput,
)
from aerial_sls.scheduler.metadata import SchedulerDecisionHistory
from aerial_sls.scheduler.model import CellScheduleContext, PriorityResult
from aerial_sls.sim_params import SimParams
from aerial_sls.state import PF_AVERAGE_FLOOR, HarqState, LinkState, ScheduleState

from ._types import _required

_EXPECTED_UNUSED_ALLOCATION_VALUES = {
    "spatial_position": -1,
    "process_id": -1,
    "is_retransmission": False,
    "rank": 0,
    "mcs": -1,
    "tbs": 0,
    "prb_start": -1,
    "prb_length": 0,
}


@pytest.fixture
def completed_allocations(
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[int, int, int, dict[str, torch.Tensor | int | bool]]]:
    completed = []
    record_slot = SchedulerDecisionHistory.record_slot

    def capture_schedule(
        self: SchedulerDecisionHistory,
        slot: int,
        cells: list[PriorityResult[Any] | None],
        link: LinkState,
    ) -> None:
        schedule = link.schedule
        for cell, position, group in (schedule.served_ues >= 0).nonzero().tolist():
            ue = int(schedule.served_ues[cell, position, group])
            process = int(schedule.served_processes[cell, position, group])
            values = {
                name: getattr(schedule, name)[cell, :, position, group].cpu().clone()
                for name in ("rank", "mcs", "tbs")
            }
            assert schedule.prb_start is not None
            assert schedule.prb_length is not None
            values.update(
                prb_start=int(schedule.prb_start[cell, group]),
                prb_length=int(schedule.prb_length[cell, group]),
                process_id=process,
                spatial_position=int(schedule.rank[cell, :, :position, group].sum()),
                is_retransmission=process in link.harq.due_processes[ue].tolist(),
            )
            completed.append((slot, ue, group, values))
        record_slot(self, slot, _required(cells), link)

    monkeypatch.setattr(SchedulerDecisionHistory, "record_slot", capture_schedule)
    return completed


def _assert_allocation_history(
    history: SchedulerStats | None,
    completed: list[tuple[int, int, int, dict[str, torch.Tensor | int | bool]]],
    params: SimParams,
) -> None:
    """Check capacity and all allocation fields against completed transmissions."""
    assert completed
    capacity_bound = (
        params.scheduler.max_total_ues if params.harq.mode == "off" else params.max_rbs_scheduled
    )
    last_group = max(group for _, _, group, _ in completed)
    expected_capacity = min(capacity_bound, 1 << last_group.bit_length())
    for name in _EXPECTED_UNUSED_ALLOCATION_VALUES:
        assert getattr(history, name).shape[-2] == expected_capacity

    assert history is not None
    occupied = torch.zeros_like(_required(history.process_id), dtype=torch.bool)
    for slot, ue, group, values in completed:
        occupied[ue, group, slot] = True
        for name, expected in values.items():
            tensor = getattr(history, name)
            if tensor.ndim == 4:
                assert isinstance(expected, torch.Tensor)
                torch.testing.assert_close(
                    tensor[ue, :, group, slot], expected.to(tensor.dtype), rtol=0, atol=0
                )
            else:
                assert tensor[ue, group, slot] == expected

    for name, unused_value in _EXPECTED_UNUSED_ALLOCATION_VALUES.items():
        tensor = getattr(history, name)
        unoccupied = (~occupied)[:, None].expand_as(tensor) if tensor.ndim == 4 else ~occupied
        assert bool((tensor[unoccupied] == unused_value).all()), name


def _simulation(
    mode: str,
    *,
    num_ues_cell: int = 1,
    num_slots: int = 11,
    threads: int = 1,
    rank: int = 2,
    pf_window_slots: int = 100,
    seed: int = 7,
    sinr_gap_cqi_db: float = 0.5,
    precoding_size_rbs: int = 1,
) -> Simulation:
    return sls.Simulation(
        sls.Scene(
            num_tiers=0,
            num_ues_cell=num_ues_cell,
            bs_ant=(2, 2),
            bs_subarray=(1, 1),
            ue_ant=(1, 1),
        ),
        runtime=RuntimeContext(device="cpu"),
        channel=sls.Channel(backend="native"),
        csi=(
            sls.Csi(type="csirs", max_rank=rank, availability_rate_ms=2.5),
            sls.Csi(type="srs", max_rank=rank, availability_rate_ms=2.5),
        ),
        scheduler=sls.Scheduler(
            algorithm="baseline",
            num_threads=threads,
            parameters={
                "pf_window_slots": pf_window_slots,
                "precoding_size_rbs": precoding_size_rbs,
            },
        ),
        harq=sls.Harq(mode=mode),
        phy=sls.Phy(bandwidth_mhz=20, receiver_num_threads=1, sinr_gap_cqi_db=sinr_gap_cqi_db),
        sim=sls.SimConfig(
            duplex="TDD", direction="dl", tdd_pattern="DDDSU", num_slots=num_slots, seed=seed
        ),
    )


def test_configured_precoding_blocks_reach_writeback_and_reception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    simulation = _simulation("chase", precoding_size_rbs=4)
    finalized = BaselinePfScheduler.finalize_cell
    shared_pairs = []

    def check_precoders(
        self: BaselinePfScheduler,
        context: CellScheduleContext,
        result: PriorityResult[TimeDomainSchedOutput],
        groups: FrequencySearchState,
    ) -> None:
        finalized(self, context, result, groups)
        for instance in _required(context.link.schedule.frequency_instances)[context.cell]:
            for offset in range(1, instance.prb_length):
                prb = instance.prb_start + offset
                if prb // 4 == (prb - 1) // 4:
                    torch.testing.assert_close(
                        instance.precoder[offset], instance.precoder[offset - 1], rtol=0, atol=0
                    )
                    shared_pairs.append(prb)

    monkeypatch.setattr(BaselinePfScheduler, "finalize_cell", check_precoders)
    results = simulation.run()
    assert shared_pairs
    assert results.downlink is not None
    assert bool((results.downlink.user_tbs > 0).any())


@pytest.mark.parametrize("mode", ["off", "chase", "ir"])
def test_baseline_receiver_deliveries_advance_the_pf_window(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    completed_allocations: list[tuple[int, int, int, dict[str, torch.Tensor | int | bool]]],
) -> None:
    simulation = _simulation(mode, sinr_gap_cqi_db=-3.0)
    deliveries = []
    links = []
    observe = BaselinePfScheduler.observe_delivered_tbs

    def capture_delivery(
        self: BaselinePfScheduler,
        params: SimParams,
        link: LinkState,
        delivered: torch.Tensor,
        slot: int,
    ) -> None:
        if not links:
            assert bool((link.pf_average_tbs == PF_AVERAGE_FLOOR).all())
            links.append(link)
        deliveries.append((slot, delivered.detach().clone()))
        return observe(self, params, link, delivered, slot)

    monkeypatch.setattr(BaselinePfScheduler, "observe_delivered_tbs", capture_delivery)

    results = simulation.run()

    assert [slot for slot, _ in deliveries] == [0, 1, 2, 5, 6, 7, 10]
    delivered = torch.stack([bits for _, bits in deliveries]).sum(dim=0)
    assert results.downlink is not None
    torch.testing.assert_close(delivered, results.downlink.user_tbs[0])
    assert bool((delivered > 0).any())
    params = simulation.build_params()
    assert isinstance(params.scheduler.parameters, BaselineParameters)
    window_slots = params.scheduler.parameters.pf_window_slots
    assert params.num_slots <= window_slots, "whole-run PF expectation requires an unexpired window"
    expected = (delivered / window_slots).clamp_min(PF_AVERAGE_FLOOR)
    torch.testing.assert_close(links[0].pf_average_tbs, expected)
    assert bool((links[0].pf_average_tbs > PF_AVERAGE_FLOOR).any())
    if mode == "off":
        assert not bool(links[0].harq.process_occupied.any())
    else:
        assert results.downlink.scheduler is not None
        assert results.downlink.scheduler.is_retransmission is not None
        assert bool(results.downlink.scheduler.is_retransmission.any())
        assert bool((links[0].harq.due_processes == -1).all())
        assert bool((links[0].harq.new_process == -1).all())
    _assert_allocation_history(results.downlink.scheduler, completed_allocations, params)
    history = results.downlink.scheduler
    assert history is not None
    assert history.transmission_state is not None
    assert history.queue_position is not None
    assert bool((history.transmission_state[history.queue_position >= 0] >= 0).all())
    assert results.downlink.num_layers.shape[1] == params.num_prbgs


@pytest.mark.slow
def test_baseline_history_grows_without_losing_completed_allocations(
    monkeypatch: pytest.MonkeyPatch,
    completed_allocations: list[tuple[int, int, int, dict[str, torch.Tensor | int | bool]]],
) -> None:
    """Grow history when retries of initially restricted ranges share the band with new TBs."""
    simulation = _simulation("chase", num_ues_cell=4, num_slots=21)
    compute = BaselinePfScheduler.compute_priorities
    update_harq = sim_module._slot_harq_update

    def fail_initial_transmissions(
        model: HarqModel, link: LinkState, params: SimParams, outcomes: list[HarqStepInput]
    ) -> list[float]:
        # Initial NACKs make history growth independent of random decoder outcomes.
        outcomes = [replace(event, is_harq=1) if event.slot == 0 else event for event in outcomes]
        return update_harq(model, link, params, outcomes)

    monkeypatch.setattr(sim_module, "_slot_harq_update", fail_initial_transmissions)

    def restrict_initial_estimates(
        self: BaselinePfScheduler, context: CellScheduleContext
    ) -> PriorityResult[TimeDomainSchedOutput] | None:
        result = compute(self, context)
        if result is not None and context.num_valid_slots == 0:
            estimates = result.policy_state.rank_estimates
            estimates.effective_channel[:, 1:].zero_()
            estimates.sinr[:, :, 1:].zero_()
            estimates.mcs[:, :, 1:].fill_(-1)
            estimates.tbs[:, :, 1:].zero_()
        return result

    monkeypatch.setattr(BaselinePfScheduler, "compute_priorities", restrict_initial_estimates)
    growth = []
    ensure_capacity = SchedulerDecisionHistory._ensure_allocation_capacity

    def capture_growth(self: SchedulerDecisionHistory, required: int, *, slot: int) -> None:
        before = self.process_id.shape[1]
        ensure_capacity(self, required, slot=slot)
        after = self.process_id.shape[1]
        if after > before:
            growth.append((slot, before, after))

    monkeypatch.setattr(SchedulerDecisionHistory, "_ensure_allocation_capacity", capture_growth)

    results = simulation.run()

    assert growth, "simulation must exercise dynamic history growth"
    assert growth[0][1] == 1
    assert any(slot < growth[0][0] for slot, _, _, _ in completed_allocations)
    assert any(group > 0 for _, _, group, _ in completed_allocations)
    assert results.downlink is not None
    _assert_allocation_history(
        results.downlink.scheduler, completed_allocations, simulation.build_params()
    )


def _assert_slot_invariants(p: SimParams, link: LinkState) -> None:
    """Check disjoint PRB ranges, layer limits and transport-block consistency."""
    schedule = link.schedule
    assert isinstance(p.scheduler.parameters, BaselineParameters)
    for cell in range(p.num_cells):
        group_intervals = []
        for group in (_required(schedule.prb_length)[cell] > 0).nonzero().flatten().tolist():
            assert schedule.prb_start is not None
            start = int(schedule.prb_start[cell, group])
            assert schedule.prb_length is not None
            width = int(schedule.prb_length[cell, group])
            assert 0 <= start < start + width <= p.max_rbs_scheduled
            group_intervals.append((start, start + width))
            ranks = schedule.rank[cell, 0, :, group]
            assert int(ranks.max()) <= p.max_ue_rank
            assert int(ranks.sum()) <= min(
                p.max_bs_rank, p.scheduler.parameters.max_layers_per_allocation
            )
            assert schedule.frequency_instances is not None
            instances = [
                item for item in schedule.frequency_instances[cell] if item.allocation == group
            ]
            assert sum(item.prb_length for item in instances) == width
            assert all(
                item.precoder.shape
                == (item.prb_length, p.num_antenna_ports_report, int(ranks.sum()))
                for item in instances
            )
        assert all(
            end <= following_start
            for (_, end), (following_start, _) in pairwise(sorted(group_intervals))
        ), f"allocation groups overlap in cell {cell}"
        for ue in schedule.served_ues[cell].unique().tolist():
            if ue < 0:
                continue
            locations = (schedule.served_ues[cell] == ue).nonzero().tolist()
            intervals = sorted(
                (
                    int(_required(schedule.prb_start)[cell, group]),
                    int(_required(schedule.prb_length)[cell, group]),
                )
                for _, group in locations
            )
            assert all(
                start + width == following[0] for (start, width), following in pairwise(intervals)
            )
            for process in {
                int(schedule.served_processes[cell, position, group])
                for position, group in locations
            }:
                assert schedule.payload_bits is not None
                values = {
                    (
                        int(schedule.rank[cell, 0, position, group]),
                        int(schedule.mcs[cell, 0, position, group]),
                        float(schedule.tbs[cell, 0, position, group]),
                        float(schedule.payload_bits[cell, 0, position, group]),
                    )
                    for position, group in locations
                    if int(schedule.served_processes[cell, position, group]) == process
                }
                assert len(values) == 1


def _observe_reception(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> tuple[list[int], list[tuple[bool, float]]]:
    """Observe real decoder outcomes, shared HARQ state and OLLA updates."""
    attempts, olla_changes = [], []
    update_olla = OLLA.apply_feedback_batch
    update_harq = sim_module._slot_harq_update

    def capture_olla(
        params: SimParams, offsets: torch.Tensor, feedback: Iterable[OllaFeedback]
    ) -> None:
        feedback = tuple(feedback)
        before = offsets.clone()
        update_olla(params, offsets, feedback)
        for event in feedback:
            for order in set(event.mu_orders):
                change = float(offsets[event.ue, order - 1] - before[event.ue, order - 1])
                olla_changes.append((event.nack, change))

    def capture_harq(
        model: HarqModel, link: LinkState, params: SimParams, outcomes: list[HarqStepInput]
    ) -> list[float]:
        keys = [(event.uu, event.cp) for event in outcomes]
        assert len(keys) == len(set(keys))
        identities = {
            key: transmission_identity(link.harq, *key)
            for key in keys
            if link.harq.allocation_history is not None
        }
        delivered = update_harq(model, link, params, outcomes)
        for event, bits in zip(outcomes, delivered, strict=True):
            assert bits == (0 if event.is_harq else event.payload_bits)
            attempts.append(event.n_attempts)
            if mode != "off":
                retained = bool(
                    event.is_harq and event.n_attempts < params.harq.max_harq_retransmission
                )
                identity = identities[event.uu, event.cp]
                assert link.harq.allocation_history is not None
                assert (link.harq.allocation_history.get(identity) is not None) == retained
        return delivered

    monkeypatch.setattr(OLLA, "apply_feedback_batch", staticmethod(capture_olla))
    monkeypatch.setattr(sim_module, "_slot_harq_update", capture_harq)
    return attempts, olla_changes


@pytest.mark.parametrize("mode", ["off", "chase", "ir"])
def test_native_mu_run_updates_harq_olla_and_windowed_delivered_throughput(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    completed_allocations: list[tuple[int, int, int, dict[str, torch.Tensor | int | bool]]],
) -> None:
    simulation = _simulation(mode, num_ues_cell=3, num_slots=21, pf_window_slots=5, seed=0)
    deliveries, links, admissions = [], [], []
    observe = BaselinePfScheduler.observe_delivered_tbs
    finalize = BaselinePfScheduler.finalize_cell
    admit = AllocationSearch.try_add_layer
    attempts, olla_changes = _observe_reception(monkeypatch, mode)

    def capture_delivery(
        self: BaselinePfScheduler,
        params: SimParams,
        link: LinkState,
        delivered: torch.Tensor,
        slot: int,
    ) -> None:
        if not links:
            assert bool((link.pf_average_tbs == PF_AVERAGE_FLOOR).all())
            links.append(link)
        deliveries.append((slot, delivered.detach().clone()))
        return observe(self, params, link, delivered, slot)

    def inspect_schedule(
        self: BaselinePfScheduler,
        context: CellScheduleContext,
        result: PriorityResult[TimeDomainSchedOutput],
        paired: FrequencySearchState,
    ) -> None:
        finalize(self, context, result, paired)
        _assert_slot_invariants(context.params, context.link)

    def capture_admission(
        self: AllocationSearch, *args: Any, **kwargs: Any
    ) -> FrequencyLayoutEvaluation | None:
        result = admit(self, *args, **kwargs)
        admissions.append(result is not None)
        return result

    monkeypatch.setattr(BaselinePfScheduler, "observe_delivered_tbs", capture_delivery)
    monkeypatch.setattr(BaselinePfScheduler, "finalize_cell", inspect_schedule)
    monkeypatch.setattr(AllocationSearch, "try_add_layer", capture_admission)

    results = simulation.run()

    assert len(links) == 1
    delivered = torch.stack([bits for _, bits in deliveries]).sum(dim=0)
    assert results.downlink is not None
    torch.testing.assert_close(delivered, results.downlink.user_tbs[0])
    assert bool((delivered > 0).any())
    assert bool((results.downlink.num_ues > 1).any())
    assert set(admissions) == {False, True}
    assert any(not nack and delta > 0 for nack, delta in olla_changes)
    assert any(nack and delta < 0 for nack, delta in olla_changes)
    params = simulation.build_params()
    assert isinstance(params.scheduler.parameters, BaselineParameters)
    window = params.scheduler.parameters.pf_window_slots
    recent = sum(bits for slot, bits in deliveries if slot >= params.num_slots - window)
    torch.testing.assert_close(
        links[0].pf_average_tbs, (recent / window).clamp_min(PF_AVERAGE_FLOOR)
    )
    if mode == "off":
        assert not bool(links[0].harq.process_occupied.any())
    else:
        assert max(attempts) > 0
        assert results.downlink.scheduler is not None
        assert results.downlink.scheduler.is_retransmission is not None
        assert bool(results.downlink.scheduler.is_retransmission.any())
    assert bool((links[0].harq.due_processes == -1).all())
    assert bool((links[0].harq.new_process == -1).all())
    assert results.uplink is None
    assert results.feedback.occasion_slots == {"csirs": (0, 5, 10, 15, 20), "srs": (4, 9, 14, 19)}
    _assert_allocation_history(results.downlink.scheduler, completed_allocations, params)


@pytest.mark.parametrize("mode", ["chase", "ir"])
def test_seeded_baseline_replays_exactly_with_serial_and_threaded_cell_scheduling(
    mode: str,
) -> None:
    """Require equal delivered results and scheduler statistics across thread counts.

    Args:
        mode: HARQ combining mode, ``"chase"`` or ``"ir"``.
    """
    serial = _simulation(mode, num_ues_cell=3, threads=0).run()
    for threads in (1, 3):
        replay = _simulation(mode, num_ues_cell=3, threads=threads).run()
        for field in fields(_required(serial.downlink)):
            expected = getattr(serial.downlink, field.name)
            if isinstance(expected, torch.Tensor):
                torch.testing.assert_close(
                    getattr(replay.downlink, field.name), expected, rtol=0, atol=0, equal_nan=True
                )
        for field in fields(_required(_required(serial.downlink).scheduler)):
            assert serial.downlink is not None
            expected = getattr(serial.downlink.scheduler, field.name)
            if isinstance(expected, torch.Tensor):
                assert replay.downlink is not None
                torch.testing.assert_close(
                    getattr(replay.downlink.scheduler, field.name),
                    expected,
                    rtol=0,
                    atol=0,
                    equal_nan=True,
                )
            else:
                assert replay.downlink is not None
                assert getattr(replay.downlink.scheduler, field.name) == expected, field.name
        assert serial.feedback.occasion_slots == replay.feedback.occasion_slots


def _pending_retry_snapshots(
    harq: HarqState, slot: int
) -> dict[tuple[int, int], tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]]:
    return {
        (ue, process): (
            int(harq.num_attempts[ue, process]),
            harq.retransmission_slots[ue, process].clone(),
            harq.allocation_mask[ue, process].clone(),
            harq.sinr_buffer[ue, process].clone(),
        )
        for ue in range(harq.process_occupied.shape[0])
        for process in pending_processes(harq, ue, slot)
    }


def _assert_completed_retry_state(
    harq: HarqState,
    schedule: ScheduleState,
    pending: dict[tuple[int, int], tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]],
    slot: int,
    coverage: set[str],
    *,
    retx_delay: int,
    pattern: tuple[str, ...] | None,
) -> None:
    scheduled = {}
    for cell, position, group in (schedule.served_ues >= 0).nonzero().tolist():
        key = (
            int(schedule.served_ues[cell, position, group]),
            int(schedule.served_processes[cell, position, group]),
        )
        scheduled.setdefault(key, []).append((position, group))

    assert bool((harq.due_processes == -1).all())
    assert bool((harq.new_process == -1).all())
    for ue, process in scheduled:
        if int(harq.num_attempts[ue, process]) > 0:
            assert (ue, process) in pending, "scheduled retransmission is not due"

    for (ue, process), (attempt, dates, mask, sinr) in pending.items():
        assert int(harq.num_attempts[ue, process]) == attempt
        torch.testing.assert_close(harq.sinr_buffer[ue, process], sinr, rtol=0, atol=0)
        if (ue, process) in scheduled:
            locations = scheduled[ue, process]
            expected_dates = dates.tolist()
            expected_dates[attempt - 1] = slot
            for index in range(attempt, len(expected_dates)):
                next_slot = expected_dates[index - 1] + retx_delay
                if pattern is not None:
                    while pattern[next_slot % len(pattern)] != "D":
                        next_slot += 1
                expected_dates[index] = next_slot
            assert harq.retransmission_slots[ue, process].tolist() == expected_dates
            if expected_dates[attempt:] != dates[attempt:].tolist():
                coverage.add("retry_dates_changed")
            assert set(harq.allocation_mask[ue, process].nonzero().flatten().tolist()) == {
                group for _, group in locations
            }
            if any(position > 0 for position, _ in locations):
                coverage.add("mu_retry")
            if attempt >= 2:
                coverage.add("later_retry")
        else:
            torch.testing.assert_close(
                harq.retransmission_slots[ue, process], dates, rtol=0, atol=0
            )
            torch.testing.assert_close(harq.allocation_mask[ue, process], mask, rtol=0, atol=0)
            assert process in pending_processes(harq, ue, slot + 1)
            coverage.add("deferred_retry")


def _record_restoration_coverage(
    layout: FrequencyLayout, harq: HarqState, coverage: set[str]
) -> None:
    harq_prbs = sum(
        group.prb_length
        for group in layout.groups
        if any(member.harq is not None for member in group.members)
    )
    if layout.deferred_harq and harq_prbs == layout.max_rbs_scheduled:
        coverage.add("band_contention")
    for group in layout.groups:
        restored = {
            HarqAllocationRef(member.harq, _required(member.original_allocation_index))
            for member in group.members
            if member.harq is not None
        }
        for reference in restored:
            assert harq.allocation_history is not None
            original = harq.allocation_history.get(reference.transmission)
            assert original is not None
            if restored.intersection(original.allocations[reference.allocation_index].partners):
                coverage.add("partner_restoration")


@pytest.mark.parametrize(
    "mode,seed,rank,slots,cqi_gap",
    [("chase", 6, 1, 31, -3.0), ("ir", 7, 2, 41, -10.0)],
    ids=["chase", "ir"],
)
def test_baseline_mu_retries_preserve_lifecycle_through_reception(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    seed: int,
    rank: int,
    slots: int,
    cqi_gap: float,
    completed_allocations: list[tuple[int, int, int, dict[str, torch.Tensor | int | bool]]],
) -> None:
    """Check MU retry timing and final masks; allocation-index moves are unit-tested."""
    # Optimistic CQI exercises repeated failures without replacing PHY reception.
    simulation = _simulation(
        mode, num_ues_cell=4, num_slots=slots, rank=rank, seed=seed, sinr_gap_cqi_db=cqi_gap
    )
    coverage = set()
    links = []
    recorded_identities = {}
    initialize = BaselinePfScheduler.init_mu_groups
    finish = sim_module.commit_dynamic_schedule
    receive = sim_module._slot_harq_update
    record = HarqAllocationHistoryStore.record

    def capture_history(store: HarqAllocationHistoryStore, *records: HarqAllocationHistory) -> None:
        record(store, *records)
        latest = recorded_identities.setdefault(store, {})
        for entry in records:
            identity = entry.identity
            latest[identity.ue_id, identity.process_id] = identity

    def capture_restoration(
        self: BaselinePfScheduler,
        context: CellScheduleContext,
        result: PriorityResult[TimeDomainSchedOutput],
        ordered_ues: list[int],
    ) -> FrequencyLayout:
        if not links:
            links.append(context.link)
        layout = initialize(self, context, result, ordered_ues)
        _record_restoration_coverage(layout, context.link.harq, coverage)
        return layout

    def check_completion(
        harq: HarqState,
        schedule: ScheduleState,
        *,
        slot: int,
        retx_delay: int,
        pattern: tuple[str, ...] | None,
    ) -> None:
        pending = _pending_retry_snapshots(harq, slot)
        finish(harq, schedule, slot=slot, retx_delay=retx_delay, pattern=pattern)
        _assert_completed_retry_state(
            harq, schedule, pending, slot, coverage, retx_delay=retx_delay, pattern=pattern
        )

    def capture_reception(
        harq_model: HarqModel, link: LinkState, params: SimParams, inputs: list[HarqStepInput]
    ) -> list[float]:
        identities = {
            (entry.uu, entry.cp): transmission_identity(link.harq, entry.uu, entry.cp)
            for entry in inputs
        }
        delivered = receive(harq_model, link, params, inputs)
        for entry, bits in zip(inputs, delivered, strict=True):
            if entry.n_attempts > 0 and bits > 0:
                assert entry.is_harq == 0
                assert bits == entry.payload_bits
                assert not bool(link.harq.process_occupied[entry.uu, entry.cp])
                assert link.harq.allocation_history is not None
                assert link.harq.allocation_history.get(identities[entry.uu, entry.cp]) is None
                coverage.add("delivered_retry")
        return delivered

    monkeypatch.setattr(BaselinePfScheduler, "init_mu_groups", capture_restoration)
    monkeypatch.setattr(HarqAllocationHistoryStore, "record", capture_history)
    monkeypatch.setattr(sim_module, "commit_dynamic_schedule", check_completion)
    monkeypatch.setattr(sim_module, "_slot_harq_update", capture_reception)

    results = simulation.run()

    expected_coverage = {
        "mu_retry",
        "later_retry",
        "deferred_retry",
        "band_contention",
        "partner_restoration",
        "delivered_retry",
        "retry_dates_changed",
    }
    missing = expected_coverage - coverage
    assert not missing, f"scenario no longer reaches {sorted(missing)}; retune seed/config"
    harq = links[0].harq
    occupied = {
        transmission_identity(harq, ue, process)
        for ue, process in harq.process_occupied.nonzero().tolist()
    }
    retained = {
        identity
        for identity in recorded_identities[harq.allocation_history].values()
        if harq.allocation_history.get(identity) is not None
    }
    assert retained == occupied
    assert results.downlink is not None
    _assert_allocation_history(
        results.downlink.scheduler, completed_allocations, simulation.build_params()
    )

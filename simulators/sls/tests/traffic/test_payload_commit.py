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

"""Final scheduling binds file ranges once per transport block."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import fields
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from _sim_params import sim_params
from aerial_sls import sim
from aerial_sls.harq import commit_harq_schedule
from aerial_sls.harq.outcome import HarqOutcome
from aerial_sls.harq.transmission import HarqTransmissionId
from aerial_sls.link_adaptation.model import LinkAdaptationModel
from aerial_sls.runtime import RuntimeContext
from aerial_sls.scheduler.model import SchedulerModel
from aerial_sls.sim import _commit_file_payloads, _prepare_file_payloads
from aerial_sls.sim_params import SimParams
from aerial_sls.state import LinkState, init_link_state
from aerial_sls.traffic import ArrivalSchedule, FileArrival, detect_active_ues
from aerial_sls.traffic.payload import FilePayloadState, FileRange


@pytest.fixture
def params() -> SimParams:
    return sim_params(
        num_tiers=0,
        num_ues_cell=1,
        num_slots=3,
        traffic_model=1,
        build_codebook=False,
        build_phy=False,
        runtime=RuntimeContext(device="cpu"),
    )


@pytest.fixture
def link(params: SimParams) -> LinkState:
    link = init_link_state(params, "dl")
    arrivals = ArrivalSchedule(
        (
            FileArrival(0, 0, 0.0, 0, 45, available_slot=0),
            FileArrival(1, 0, 0.0, 0, 95, available_slot=0),
        ),
        3,
    )
    detect_active_ues(link.traffic, params, 0, arrivals)
    return link


def _allocation(link: LinkState, allocation: int, process: int) -> None:
    schedule = link.schedule
    schedule.served_ues[0, 0, allocation] = 0
    schedule.served_processes[0, 0, allocation] = process
    schedule.rank[0, 0, 0, allocation] = 1
    schedule.mcs[0, 0, 0, allocation] = 1
    schedule.tbs[0, 0, 0, allocation] = 100


def _commit(link: LinkState, slot: int) -> None:
    transmissions = _prepare_file_payloads(link)
    commit_harq_schedule(link.harq, link.schedule, slot=slot)
    _commit_file_payloads(link, transmissions)


def test_multiple_tbs_partition_fifo_once_despite_repeated_allocations(link: LinkState) -> None:
    _allocation(link, 0, 0)
    _allocation(link, 1, 0)
    _allocation(link, 2, 1)
    owner = link.traffic.payload_state
    transmissions = _prepare_file_payloads(link)
    assert owner is not None
    assert owner.queued_bits(0) == 140
    assert link.schedule.payload_bits is not None
    assert link.schedule.payload_bits[0, 0, 0, :3].tolist() == [100, 100, 40]

    commit_harq_schedule(link.harq, link.schedule, slot=0)
    _commit_file_payloads(link, transmissions)
    first = owner.payload_for(HarqTransmissionId(0, 0, 0))
    second = owner.payload_for(HarqTransmissionId(0, 1, 0))
    assert first.ranges == (FileRange(0, 0, 45), FileRange(1, 0, 55))
    assert second.ranges == (FileRange(1, 55, 40),)
    assert isinstance(owner, FilePayloadState)
    assert owner.balance().queued_bits == 0
    assert owner.balance().in_flight_bits == 140
    assert bool(link.traffic.active_mask[0])


def test_retry_retains_original_payload_without_dequeuing_again(link: LinkState) -> None:
    _allocation(link, 0, 0)
    _commit(link, 0)
    owner = link.traffic.payload_state
    assert isinstance(owner, FilePayloadState)
    balance = owner.balance()
    selection = owner.payload_for(HarqTransmissionId(0, 0, 0))

    link.schedule.clear_cell(0)
    assert link.schedule.payload_bits is not None
    assert not bool(link.schedule.payload_bits.any())
    link.harq.num_attempts[0, 0] = 1
    link.harq.allocation_mask[0, 0, 0] = True
    _allocation(link, 0, 0)
    _commit(link, 1)
    assert owner.balance() == balance
    assert owner.payload_for(HarqTransmissionId(0, 0, 0)) == selection
    assert int(link.schedule.payload_bits[0, 0, 0, 0]) == 100


def test_missing_prepared_retry_binding_never_selects_new_payload(
    monkeypatch: pytest.MonkeyPatch, link: LinkState
) -> None:
    _allocation(link, 0, 0)
    _commit(link, 0)
    owner = link.traffic.payload_state
    assert isinstance(owner, FilePayloadState)
    before = owner.balance()
    transmissions = _prepare_file_payloads(link)
    commit_harq_schedule(link.harq, link.schedule, slot=1)

    def missing_binding(identity: HarqTransmissionId) -> None:
        raise KeyError(identity)

    monkeypatch.setattr(owner, "payload_for", missing_binding)
    with pytest.raises(KeyError):
        _commit_file_payloads(link, transmissions)
    assert owner.balance() == before
    assert link.traffic.file_size_remaining[0] == before.queued_bits


def test_invalid_final_tb_parameters_leave_fifo_unconsumed(link: LinkState) -> None:
    _allocation(link, 0, 0)
    _allocation(link, 1, 0)
    link.schedule.mcs[0, 0, 0, 1] = 2
    assert isinstance(link.traffic.payload_state, FilePayloadState)
    before = link.traffic.payload_state.balance()
    with pytest.raises(ValueError, match="all allocations of one HARQ TB"):
        _commit(link, 0)
    assert link.traffic.payload_state.balance() == before
    assert not bool((link.harq.initial_slot >= 0).any())


@pytest.mark.parametrize("failure", ["payload", "finalization", None])
def test_cpu_slot_publishes_payload_and_harq_only_after_finalization(
    monkeypatch: pytest.MonkeyPatch, params: SimParams, link: LinkState, failure: str | None
) -> None:
    owner = link.traffic.payload_state
    if failure == "payload":
        # An inconsistent process release must not consume the preceding TB's payload.
        assert owner is not None
        link.traffic.commit_payload(HarqTransmissionId(0, 1, 0), owner.select_payload(0, 10))
    assert isinstance(owner, FilePayloadState)
    before = owner.balance()
    reporting_before = owner.scheduling.snapshot()
    snapshots = [
        (state, field.name, value.clone())
        for state in (link, link.harq, link.schedule, link.traffic)
        for field in fields(state)
        if isinstance(value := getattr(state, field.name), torch.Tensor)
    ]
    finish = sim.commit_fixed_schedule

    def schedule(p: SimParams, staged: LinkState, *args: Any) -> list[None]:
        _allocation(staged, 0, 0)
        _allocation(staged, 1, 1)
        staged.pf_average_tbs[0] += 100
        return [None] * p.num_cells

    def finalize(*args: Any, **kwargs: Any) -> None:
        finish(*args, **kwargs)
        if failure == "finalization":
            raise ValueError("finalization failed")

    monkeypatch.setattr(sim, "_run_cells", schedule)
    monkeypatch.setattr(sim, "commit_fixed_schedule", finalize)
    expected = "unresolved payload" if failure == "payload" else "finalization failed"
    with pytest.raises(ValueError, match=expected) if failure else nullcontext():
        sim._slot_schedule(
            params,
            link,
            torch.zeros(params.num_ues),
            params.num_cells,
            0,
            slot=1,
            feedback={},
            scheduler_model=cast(SchedulerModel, None),
            link_adaptation_model=cast(LinkAdaptationModel, SimpleNamespace(illa=None)),
        )

    assert link.traffic.payload_state is owner
    if failure:
        assert owner.balance() == before
        assert owner.scheduling.snapshot() == reporting_before
        for state, name, original in snapshots:
            torch.testing.assert_close(getattr(state, name), original, rtol=0, atol=0)
        with pytest.raises(KeyError):
            owner.payload_for(HarqTransmissionId(0, 0, 1))
    else:
        assert len(owner.scheduling.snapshot().transmissions) == 2
        assert owner.queued_bits(0) == link.traffic.file_size_remaining[0] == 0
        assert owner.in_flight_bits(0) == 140
        assert link.harq.initial_slot[0, :2].tolist() == [1, 1]
        assert link.schedule.payload_bits is not None
        assert link.schedule.payload_bits[0, 0, 0, :2].tolist() == [100, 40]
        for process, size in ((0, 100), (1, 40)):
            assert owner.payload_for(HarqTransmissionId(0, process, 1)).payload_bits == size


def test_prepared_outcomes_update_in_flight_counts_and_traffic_views_together(
    link: LinkState,
) -> None:
    _allocation(link, 0, 0)
    _allocation(link, 1, 1)
    _commit(link, 0)
    traffic = link.traffic
    owner = traffic.payload_state
    first = HarqOutcome(HarqTransmissionId(0, 0, 0), "ack", 1, 100)
    retry = HarqOutcome(HarqTransmissionId(0, 1, 0), "retry", 1, 40)
    assert isinstance(owner, FilePayloadState)
    before = owner.balance()
    reporting_before = owner.scheduling.snapshot()
    views = [traffic.active_mask, traffic.file_size_remaining, traffic.arrival_slot]
    snapshots = [value.clone() for value in views]

    with pytest.raises(ValueError, match="payload size"):
        traffic.prepare_payload_outcomes((first, HarqOutcome(retry.transmission, "ack", 1, 39)))
    prepared = traffic.prepare_payload_outcomes((first, retry))
    assert owner.balance() == before
    assert owner.scheduling.snapshot() == reporting_before
    assert owner.in_flight_bits(0) == 140
    for actual, expected in zip(views, snapshots, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    prepared()
    assert [tb.outcome for tb in owner.scheduling.snapshot().transmissions] == ["ack", "retry"]
    assert owner.in_flight_bits(0) == owner.balance().in_flight_bits == 40
    assert bool(traffic.active_mask[0])
    last = HarqOutcome(retry.transmission, "ack", 2, 40)
    traffic.prepare_payload_outcomes((last,))()
    traffic.prepare_payload_outcomes((last,))()
    assert [tb.attempts_sent for tb in owner.scheduling.snapshot().transmissions] == [1, 2]
    assert owner.in_flight_bits(0) == owner.balance().in_flight_bits == 0
    assert owner.balance().delivered_bits == 140
    assert not bool(traffic.active_mask[0])
    assert int(traffic.arrival_slot[0]) == -1

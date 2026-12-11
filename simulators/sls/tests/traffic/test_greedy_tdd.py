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

"""Finite downlink queues use TDD wall-clock slots, including the final U/S tail."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pytest
import torch

import aerial_sls as sls
from aerial_sls import engine, sim
from aerial_sls.engine import _SlotRuntimes
from aerial_sls.harq.protocol import HarqStepInput
from aerial_sls.harq.transmission import HarqTransmissionId, transmission_identity
from aerial_sls.receiver.receive_batch import _ProcessOutcome
from aerial_sls.results import SimResults
from aerial_sls.sim import DownlinkSlotRuntime
from aerial_sls.sim_params import SimParams
from aerial_sls.traffic.arrivals import ArrivalSchedule, FileArrival
from aerial_sls.traffic.payload import FilePayloadState, PayloadBalance

from ._greedy_assertions import _assert_payload_balance


def _run_files(
    monkeypatch: pytest.MonkeyPatch,
    files: list[tuple[int, float, int]],
    *,
    slots: int = 10,
    mode: str = "off",
    nack: Callable[[HarqStepInput], bool] | None = None,
    srs: bool = True,
    num_ues_cell: int = 1,
    max_mu: int = 64,
    allocations: dict[tuple[int, int], list[int]] | None = None,
    algorithm: str = "greedy",
    seed: int = 7,
) -> tuple[
    SimResults,
    DownlinkSlotRuntime,
    list[tuple[HarqStepInput, HarqTransmissionId]],
    list[tuple[int, PayloadBalance]],
    list[int],
]:
    feedback = (sls.Csi(type="csirs", max_rank=1, availability_rate_ms=2.5),)
    if srs:
        feedback += (sls.Csi(type="srs", availability_rate_ms=2.5),)
    simulation = sls.Simulation(
        sls.Scene(
            num_tiers=0,
            num_ues_cell=num_ues_cell,
            bs_ant=(2, 2),
            bs_subarray=(1, 1),
            ue_ant=(1, 1),
        ),
        channel=sls.Channel(backend="native"),
        csi=feedback,
        scheduler=sls.Scheduler(algorithm=algorithm, num_threads=1, max_mu_ues=max_mu),
        traffic=sls.Traffic(model="nfb"),
        harq=sls.Harq(mode=mode, max_retx=1),
        phy=sls.Phy(bandwidth_mhz=20, receiver_num_threads=1),
        sim=sls.SimConfig(
            duplex="TDD", direction="dl", tdd_pattern="DDDSU", num_slots=slots, seed=seed
        ),
        runtime=sls.RuntimeContext(device="cpu"),
    )
    prepare = engine._prepare_slot_runtimes
    ingest = FilePayloadState.ingest
    run_slot = engine.run_downlink_slot
    apply_procs = sim._apply_procs
    captured, attempts, ingested, downlink_slots = {}, [], [], []

    def arrivals(p: SimParams, generator: torch.Generator | None = None) -> ArrivalSchedule:
        return ArrivalSchedule(
            tuple(
                FileArrival(
                    index,
                    ue,
                    time_in_slots * p.slot_duration,
                    int(time_in_slots),
                    size,
                    available_slot=math.ceil(time_in_slots),
                )
                for index, (ue, time_in_slots, size) in enumerate(files)
            ),
            p.num_slots,
        )

    def capture_runtime(*args: Any, **kwargs: Any) -> _SlotRuntimes:
        runtimes = prepare(*args, **kwargs)
        assert runtimes.uplink is None
        captured["runtime"] = runtimes.downlink
        return runtimes

    def capture_ingestion(
        owner: FilePayloadState, arrivals: ArrivalSchedule, slot: int
    ) -> tuple[int, ...]:
        changed = ingest(owner, arrivals, slot)
        balance = _assert_payload_balance(
            captured["runtime"], sum(size for _, time, size in files if math.ceil(time) <= slot)
        )
        ingested.append((slot, balance))
        return changed

    def receive(*args: Any, **kwargs: Any) -> list[_ProcessOutcome]:
        outcomes = apply_procs(*args, **kwargs)
        controlled = []
        for outcome in outcomes:
            is_nack = bool(nack(outcome.harq)) if nack is not None else False
            entry = replace(outcome.harq, is_harq=int(is_nack))
            link = captured["runtime"].link
            identity = transmission_identity(link.harq, entry.uu, entry.cp)
            selection = link.traffic.payload_state.payload_for(identity)
            assert selection.payload_bits == entry.payload_bits
            assert 0 < entry.payload_bits <= entry.coded_tbs
            if allocations is not None:
                schedule = link.schedule
                served = (schedule.served_ues == entry.uu) & (schedule.served_processes == entry.cp)
                prbgs = served.any(dim=1).any(dim=0).nonzero().flatten().tolist()
                allocations[entry.slot, entry.uu] = prbgs
            attempts.append((entry, identity))
            controlled.append(
                replace(
                    outcome,
                    harq=entry,
                    olla=replace(outcome.olla, nack=is_nack) if outcome.olla else None,
                )
            )
        return controlled

    def capture_slot(
        p: SimParams, runtime: DownlinkSlotRuntime, *args: Any, slot: int, **kwargs: Any
    ) -> None:
        downlink_slots.append(slot)
        run_slot(p, runtime, *args, slot=slot, **kwargs)
        _assert_payload_balance(
            runtime, sum(size for _, time, size in files if math.ceil(time) <= slot)
        )

    def reject_uplink(*args: Any, **kwargs: Any) -> None:
        pytest.fail("downlink finite traffic invoked an uplink payload path")

    monkeypatch.setattr(engine, "ue_arrival", arrivals)
    monkeypatch.setattr(engine, "_prepare_slot_runtimes", capture_runtime)
    monkeypatch.setattr(FilePayloadState, "ingest", capture_ingestion)
    monkeypatch.setattr(engine, "run_downlink_slot", capture_slot)
    monkeypatch.setattr(sim, "_apply_procs", receive)
    monkeypatch.setattr(engine, "initialize_uplink_slots", reject_uplink)
    monkeypatch.setattr(engine, "run_uplink_slot", reject_uplink)
    results = simulation.run()
    return results, captured["runtime"], attempts, ingested, downlink_slots


@pytest.mark.parametrize("slots,tail", [(9, [(7.5, 37)]), (10, [(7.5, 37), (8.25, 43)])])
def test_arrivals_wait_through_u_s_slots_and_survive_the_final_tail(
    monkeypatch: pytest.MonkeyPatch, slots: int, tail: list[tuple[float, int]]
) -> None:
    files = [(3.25, 19), (4.75, 29), *tail]
    results, runtime, attempts, ingested, downlink_slots = _run_files(
        monkeypatch, [(0, time, size) for time, size in files], slots=slots, srs=False
    )
    assert [slot for slot, _ in ingested] == list(range(slots))
    assert downlink_slots == [0, 1, 2, 5, 6, 7]
    assert [(entry.slot, entry.payload_bits) for entry, _ in attempts] == [(5, 48)]
    assert ingested[3][1].queued_bits == 0
    assert ingested[4][1].queued_bits == 19
    assert ingested[5][1].queued_bits == 48
    owner = runtime.link.traffic.payload_state
    duration = results.metadata.slot_duration
    for file_id, (arrival_time, _) in enumerate(files):
        assert isinstance(owner, FilePayloadState)
        progress = owner.file_progress(file_id)
        assert progress.arrival.arrival_time == arrival_time * duration
        assert progress.completion_slot == (5 if file_id < 2 else None)
    assert isinstance(owner, FilePayloadState)
    balance = owner.balance()
    assert balance.arrived_bits == sum(size for _, size in files)
    assert balance.queued_bits == sum(size for _, size in tail)
    assert balance.delivered_bits == 48
    assert balance.in_flight_bits == balance.discarded_bits == 0
    assert runtime.link.traffic.active_mask.tolist() == [True, False, False]
    downlink = results.downlink
    assert results.total_time == pytest.approx(slots * duration)
    assert downlink is not None
    assert downlink.ue_throughput()[0] == pytest.approx(48 / (slots * duration))
    assert torch.isnan(downlink.cell_tbs[..., ~downlink.active_slot_mask]).all()
    assert downlink.serving_cell is not None
    cell = int(downlink.serving_cell[0, 0])
    assert downlink.cell_tbs[0, cell, downlink.active_slot_mask].tolist() == [0, 0, 0, 48, 0, 0]


def test_empty_queues_keep_srs_and_reuse_csi_rs_without_uplink_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    results, runtime, attempts, ingested, downlink_slots = _run_files(monkeypatch, [], slots=11)
    assert [slot for slot, _ in ingested] == list(range(11))
    assert downlink_slots == [0, 1, 2, 5, 6, 7, 10]
    assert not attempts
    assert isinstance(runtime.link.traffic.payload_state, FilePayloadState)
    assert runtime.link.traffic.payload_state.balance().arrived_bits == 0
    assert not runtime.link.traffic.active_mask.any()
    assert results.downlink is not None
    assert not results.downlink.user_tbs.any()
    assert results.downlink.cell_tbs.nansum() == 0
    assert results.uplink is None
    assert results.feedback.occasion_slots == {"csirs": (), "srs": (4, 9)}
    assert runtime.feedback.reports["csirs"].updated_slot == -1


@pytest.mark.parametrize("mode", ["chase", "ir"])
def test_retry_waits_for_a_downlink_slot_while_new_files_arrive(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    results, runtime, attempts, ingested, _ = _run_files(
        monkeypatch,
        [(0, 0.25, 37), (0, 3.5, 43)],
        mode=mode,
        slots=8,
        nack=lambda entry: entry.slot == 1,
    )
    first = attempts[0]
    retries = [(entry, identity) for entry, identity in attempts[1:] if identity == first[1]]
    assert len(retries) == 1
    retry, identity = retries[0]
    assert (first[0].slot, retry.slot) == (1, 5)
    assert retry.payload_bits == first[0].payload_bits == 37
    assert retry.coded_tbs == first[0].coded_tbs
    assert [ingested[slot][1].in_flight_bits for slot in (2, 3, 4)] == [37] * 3
    assert ingested[4][1].queued_bits == 43
    owner = runtime.link.traffic.payload_state
    assert isinstance(owner, FilePayloadState)
    assert owner.file_progress(0).completion_slot == 5
    assert owner.file_progress(1).completion_slot == 6
    assert owner.balance().delivered_bits == 80
    assert results.downlink is not None
    assert results.downlink.user_tbs.sum() == 80
    assert not runtime.link.harq.process_occupied.any()


@pytest.mark.parametrize("mode", ["chase", "ir"])
@pytest.mark.parametrize("max_mu", [1, 2])
def test_cross_ue_retries_keep_payload_when_tdd_due_slots_coincide(
    monkeypatch: pytest.MonkeyPatch, mode: str, max_mu: int
) -> None:
    """Retry capacity changes service time without losing or reassigning packet payload.

    Args:
        monkeypatch: Fixture controlling arrivals and reception outcomes.
        mode: Chase or incremental-redundancy combining mode.
        max_mu: Maximum co-scheduled UEs per PRBG.
    """
    results, runtime, attempts, ingested, _ = _run_files(
        monkeypatch,
        [(0, 0.0, 37), (1, 1.0, 43)],
        slots=8,
        mode=mode,
        nack=lambda entry: entry.slot in (0, 1),
        num_ues_cell=2,
        max_mu=max_mu,
        # On this drop UEs 0 and 1 both attach to cell 0.
        seed=1,
    )
    assert results.downlink is not None
    assert results.downlink.serving_cell is not None
    assert results.downlink.serving_cell[0, :2].tolist() == [0, 0]
    for ue, payload in ((0, 37), (1, 43)):
        transmissions = [(entry, identity) for entry, identity in attempts if entry.uu == ue]
        assert len(transmissions) == 2
        (first, original), (retry, retained) = transmissions
        assert retained == original
        assert first.slot == ue
        expected_slot = 6 if ue == 1 and max_mu == 1 else 5
        assert retry.slot == expected_slot
        assert first.payload_bits == retry.payload_bits == payload
        assert first.coded_tbs == retry.coded_tbs
        assert isinstance(runtime.link.traffic.payload_state, FilePayloadState)
        assert runtime.link.traffic.payload_state.file_progress(ue).completion_slot == expected_slot
    assert ingested[5][1].in_flight_bits == 80
    assert ingested[6][1].in_flight_bits == (43 if max_mu == 1 else 0)
    assert results.downlink.user_tbs.sum() == 80
    assert not runtime.link.harq.process_occupied.any()


@pytest.mark.parametrize("mode", ["chase", "ir"])
def test_same_ue_superset_retry_waits_whole_when_tdd_due_slots_coincide(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """A UE's second retry, covering more PRBGs than its first, waits whole with its payload.

    Args:
        monkeypatch: Fixture controlling arrivals and reception outcomes.
        mode: Chase or incremental-redundancy combining mode.
    """
    allocations = {}
    results, runtime, attempts, ingested, _ = _run_files(
        monkeypatch,
        [(0, 0.0, 37), (1, 0.0, 41), (0, 1.0, 43)],
        slots=8,
        mode=mode,
        nack=lambda entry: (entry.slot, entry.uu) in ((0, 0), (1, 0)),
        num_ues_cell=2,
        allocations=allocations,
        # On this drop UE 0's second grant covers strictly more PRBGs than its first.
        seed=20,
    )
    assert results.downlink is not None
    assert results.downlink.serving_cell is not None
    assert results.downlink.serving_cell[0, :2].tolist() == [0, 0]
    transmissions = [(entry, identity) for entry, identity in attempts if entry.uu == 0]
    assert [entry.slot for entry, _ in transmissions] == [0, 1, 5, 6]
    initial, retries = transmissions[:2], transmissions[2:]
    first_prbgs, second_prbgs = allocations[0, 0], allocations[1, 0]
    assert set(first_prbgs) < set(second_prbgs)
    assert [allocations[5, 0], allocations[6, 0]] == [first_prbgs, second_prbgs]
    assert [identity for _, identity in retries] == [identity for _, identity in initial]
    for (retry, _), (first, _), payload in zip(retries, initial, (37, 43), strict=True):
        assert first.payload_bits == retry.payload_bits == payload
        assert first.coded_tbs == retry.coded_tbs
    owner = runtime.link.traffic.payload_state
    assert isinstance(owner, FilePayloadState)
    assert [owner.file_progress(file_id).completion_slot for file_id in range(3)] == [5, 0, 6]
    assert ingested[6][1].in_flight_bits == 43
    assert results.downlink.user_tbs.sum() == 37 + 41 + 43
    assert not runtime.link.harq.process_occupied.any()


@pytest.mark.parametrize("algorithm", ["greedy", "baseline"])
def test_both_schedulers_wait_for_arrival_availability(
    monkeypatch: pytest.MonkeyPatch, algorithm: str
) -> None:
    results, runtime, attempts, ingested, _ = _run_files(
        monkeypatch,
        [(0, 0.25, 37), (0, 0.75, 43)],
        slots=8,
        algorithm=algorithm,
        mode="chase",
        nack=lambda entry: entry.slot == 1,
    )
    assert ingested[0][1].arrived_bits == 0
    assert ingested[1][1].arrived_bits == 80
    assert attempts and all(entry.slot >= 1 for entry, _ in attempts)
    assert isinstance(runtime.link.traffic.payload_state, FilePayloadState)
    assert runtime.link.traffic.payload_state.balance().delivered_bits == 80
    assert results.traffic is not None
    for record in results.traffic.files[0]:
        assert record.available_slot == 1
        assert record.completion_time is not None
        assert record.latency == record.completion_time - record.arrival_time

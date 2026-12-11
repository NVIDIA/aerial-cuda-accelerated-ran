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

"""Public FDD runs preserve file payload through real scheduling and HARQ."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pytest
import torch

import aerial_sls as sls
from aerial_sls import engine, sim
from aerial_sls.harq.protocol import HarqStepInput
from aerial_sls.harq.transmission import HarqTransmissionId, transmission_identity
from aerial_sls.receiver.receive_batch import _ProcessOutcome
from aerial_sls.results import SimResults
from aerial_sls.runtime import RuntimeContext
from aerial_sls.sim import DownlinkSlotRuntime
from aerial_sls.sim_params import SimParams
from aerial_sls.traffic.arrivals import ArrivalSchedule, FileArrival
from aerial_sls.traffic.payload import FilePayloadState, PayloadBalance, PayloadSelection

from ._greedy_assertions import _assert_payload_balance


def _run_files(
    monkeypatch: pytest.MonkeyPatch,
    files: list[tuple[int, int]],
    *,
    mode: str = "off",
    slots: int = 7,
    max_retx: int = 1,
    max_rank: int = 1,
    source: str = "csirs",
    nack: Callable[[HarqStepInput], bool] | None = None,
    runtime: RuntimeContext | None = None,
    payloads: dict[HarqTransmissionId, PayloadSelection] | None = None,
    seed: int = 7,
) -> tuple[
    SimResults,
    DownlinkSlotRuntime,
    list[tuple[HarqStepInput, HarqTransmissionId, int]],
    list[PayloadBalance],
]:
    simulation = sls.Simulation(
        sls.Scene(
            num_tiers=0,
            num_ues_cell=1,
            bs_ant=(2, 2),
            bs_subarray=(1, 1),
            ue_ant=(1, 1),
        ),
        channel=sls.Channel(backend="native"),
        csi=sls.Csi(type=source, max_rank=max_rank),
        scheduler=sls.Scheduler(algorithm="greedy", num_threads=1),
        traffic=sls.Traffic(model="nfb"),
        harq=sls.Harq(mode=mode, max_retx=max_retx),
        phy=sls.Phy(bandwidth_mhz=20, receiver_num_threads=1),
        sim=sls.SimConfig(duplex="FDD", direction="dl", num_slots=slots, seed=seed),
        runtime=runtime,
    )
    initialize = engine.initialize_downlink_slots
    run_slot = engine.run_downlink_slot
    apply_procs = sim._apply_procs
    captured, attempts, snapshots = {}, [], []

    def arrivals(p: SimParams, generator: torch.Generator | None = None) -> ArrivalSchedule:
        return ArrivalSchedule(
            tuple(
                FileArrival(index, 0, slot * p.slot_duration, slot, size, available_slot=slot)
                for index, (slot, size) in enumerate(files)
            ),
            p.num_slots,
        )

    def capture_runtime(*args: Any, **kwargs: Any) -> DownlinkSlotRuntime:
        runtime = initialize(*args, **kwargs)
        captured["runtime"] = runtime
        return runtime

    def receive(*args: Any, **kwargs: Any) -> list[_ProcessOutcome]:
        outcomes = apply_procs(*args, **kwargs)
        link = captured["runtime"].link
        controlled = []
        for outcome in outcomes:
            entry = outcome.harq
            is_nack = bool(nack(entry)) if nack is not None else False
            entry = replace(entry, is_harq=int(is_nack))
            identity = transmission_identity(link.harq, entry.uu, entry.cp)
            selection = link.traffic.payload_state.payload_for(identity)
            if payloads is not None:
                payloads[identity] = selection
            assert selection.payload_bits == entry.payload_bits
            assert 0 < entry.payload_bits <= entry.coded_tbs
            attempts.append((entry, identity, int(link.harq.process_occupied[entry.uu].sum())))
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
        run_slot(p, runtime, *args, slot=slot, **kwargs)
        balance = _assert_payload_balance(
            runtime, sum(size for arrival_slot, size in files if arrival_slot <= slot)
        )
        snapshots.append(balance)

    monkeypatch.setattr(engine, "ue_arrival", arrivals)
    monkeypatch.setattr(engine, "initialize_downlink_slots", capture_runtime)
    monkeypatch.setattr(engine, "run_downlink_slot", capture_slot)
    monkeypatch.setattr(sim, "_apply_procs", receive)
    results = simulation.run()
    return results, captured["runtime"], attempts, snapshots


@pytest.mark.parametrize("mode", ["off", "chase", "ir"])
def test_packed_files_deliver_payload_without_padding_or_idle_cell_traffic(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    payloads = {}
    results, runtime, attempts, snapshots = _run_files(
        monkeypatch, [(0, 19), (0, 29), (2, 17)], mode=mode, slots=4, payloads=payloads
    )
    assert [(entry.slot, entry.payload_bits) for entry, _, _ in attempts] == [(0, 48), (2, 17)]
    assert all(entry.coded_tbs > entry.payload_bits for entry, _, _ in attempts)
    owner = runtime.link.traffic.payload_state
    first = payloads[attempts[0][1]]
    assert [(part.file_id, part.size_bits) for part in first.ranges] == [(0, 19), (1, 29)]
    assert isinstance(owner, FilePayloadState)
    assert [owner.file_progress(file).completion_slot for file in range(3)] == [0, 0, 2]
    assert snapshots[-1].delivered_bits == 65
    assert snapshots[-1].queued_bits == snapshots[-1].in_flight_bits == 0
    assert not runtime.link.traffic.active_mask.any()
    downlink = results.downlink
    assert downlink is not None
    assert downlink.user_tbs.tolist() == [[65, 0, 0]]
    assert downlink.cell_tbs.sum() == 65
    assert downlink.serving_cell is not None
    cell = int(downlink.serving_cell[0, 0])
    assert downlink.cell_tbs[0, cell].tolist() == [48, 0, 17, 0]
    assert not downlink.cell_tbs[0, [other for other in range(3) if other != cell]].any()
    assert torch.isfinite(downlink.ue_throughput()).all()
    assert downlink.ue_throughput()[0] == pytest.approx(65 / results.total_time)


def test_queued_file_is_segmented_before_a_later_file(monkeypatch: pytest.MonkeyPatch) -> None:
    payloads = {}
    results, runtime, attempts, snapshots = _run_files(
        monkeypatch,
        [(0, 100003), (1, 29)],
        payloads=payloads,
        # On this drop UE 0 finishes both files within the run, over several grants.
        seed=3,
    )
    owner = runtime.link.traffic.payload_state
    ranges = [part for _, identity, _ in attempts for part in payloads[identity].ranges]
    assert len(attempts) > 1
    assert [part.file_id for part in ranges] == sorted(part.file_id for part in ranges)
    for file, size in ((0, 100003), (1, 29)):
        cursor = 0
        for part in (part for part in ranges if part.file_id == file):
            assert part.offset_bits == cursor
            cursor += part.size_bits
        assert cursor == size
        assert isinstance(owner, FilePayloadState)
        assert owner.file_progress(file).completion_slot is not None
    assert snapshots[0].queued_bits > 0
    assert results.downlink is not None
    assert results.downlink.user_tbs.sum() == 100032
    assert snapshots[-1].queued_bits == snapshots[-1].in_flight_bits == 0


def test_run_without_arrivals_keeps_all_cells_idle(monkeypatch: pytest.MonkeyPatch) -> None:
    results, runtime, attempts, snapshots = _run_files(monkeypatch, [], slots=2)
    assert not attempts
    assert all(snapshot.arrived_bits == 0 for snapshot in snapshots)
    assert not runtime.link.traffic.active_mask.any()
    assert results.downlink is not None
    assert not results.downlink.user_tbs.any()
    assert not results.downlink.cell_tbs.any()
    assert results.downlink.ru_factor is not None
    assert not results.downlink.ru_factor.any()


@pytest.mark.parametrize("mode", ["chase", "ir"])
@pytest.mark.parametrize("rank", [1, 2])
def test_last_bytes_retry_survives_empty_queue_and_later_file_ack(
    monkeypatch: pytest.MonkeyPatch, mode: str, rank: int
) -> None:
    results, runtime, attempts, snapshots = _run_files(
        monkeypatch,
        [(0, 37), (1, 43), (5, 59)],
        mode=mode,
        max_rank=rank,
        # Perfect feedback reports the configured rank instead of selecting a lower CSI-RS rank.
        source="perfect" if rank == 2 else "csirs",
        nack=lambda entry: entry.slot == 0,
        # UE 0 sits deep inside its cell on this drop, so a rank-2 grant fits in slot 0.
        seed=79,
    )
    assert [(entry.slot, entry.payload_bits) for entry, _, _ in attempts] == [
        (0, 37),
        (1, 43),
        (4, 37),
        (5, 59),
    ]
    first, later, retry, reused = attempts
    assert {entry.ri_harq for entry, _, _ in attempts} == {rank}
    assert first[1] == retry[1]
    assert later[1].process_id != first[1].process_id
    assert later[2] == 2
    assert reused[1].process_id == first[1].process_id
    assert reused[1].initial_slot == 5
    assert first[0].coded_tbs == retry[0].coded_tbs
    assert [snapshot.in_flight_bits for snapshot in snapshots] == [37, 37, 37, 37, 0, 0, 0]
    owner = runtime.link.traffic.payload_state
    assert isinstance(owner, FilePayloadState)
    assert [owner.file_progress(file).completion_slot for file in range(3)] == [4, 1, 5]
    assert results.downlink is not None
    assert results.downlink.user_tbs.sum() == 139
    assert not runtime.link.harq.process_occupied.any()


@pytest.mark.parametrize(
    "mode,slots,expected_slots,discarded",
    [
        ("off", 3, [0], 31),
        ("chase", 6, [0, 4], 31),
        ("ir", 6, [0, 4], 31),
        ("chase", 3, [0], 0),
    ],
)
def test_failures_drop_once_or_remain_outstanding_at_end(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    slots: int,
    expected_slots: list[int],
    discarded: int,
) -> None:
    results, runtime, attempts, snapshots = _run_files(
        monkeypatch, [(0, 31)], mode=mode, slots=slots, nack=lambda entry: True
    )
    assert [entry.slot for entry, _, _ in attempts] == expected_slots
    assert len({identity for _, identity, _ in attempts}) == 1
    balance = snapshots[-1]
    assert balance.delivered_bits == balance.queued_bits == 0
    assert balance.discarded_bits == discarded
    assert balance.in_flight_bits == 31 - discarded
    assert isinstance(runtime.link.traffic.payload_state, FilePayloadState)
    assert runtime.link.traffic.payload_state.file_progress(0).completion_slot is None
    assert results.downlink is not None
    assert results.downlink.user_tbs.sum() == results.downlink.cell_tbs.sum() == 0
    assert bool(runtime.link.harq.process_occupied.any()) == (discarded == 0)


@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("mode", ["off", "chase", "ir"])
def test_cuda_payload_workspaces_preserve_delivery_retries_and_process_reuse(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    results, runtime, attempts, snapshots = _run_files(
        monkeypatch,
        [(0, 37), (1, 43), (5, 59)],
        mode=mode,
        nack=lambda entry: entry.slot == 0,
        runtime=sls.RuntimeContext(device="cuda"),
    )
    assert runtime.link.schedule.served_ues.device.type == "cuda"
    expected_slots = [0, 1, 5] if mode == "off" else [0, 1, 4, 5]
    assert [entry.slot for entry, _, _ in attempts] == expected_slots
    assert snapshots[-1].delivered_bits == (102 if mode == "off" else 139)
    assert snapshots[-1].discarded_bits == (37 if mode == "off" else 0)
    assert snapshots[-1].queued_bits == snapshots[-1].in_flight_bits == 0
    assert results.downlink is not None
    assert results.downlink.user_tbs.sum() == snapshots[-1].delivered_bits
    assert not bool(runtime.link.harq.process_occupied.any())

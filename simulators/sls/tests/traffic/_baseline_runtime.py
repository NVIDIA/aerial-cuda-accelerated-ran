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

"""Shared real-engine fixture for finite baseline MU and HARQ integration."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pytest
import torch

import aerial_sls as sls
from aerial_sls import engine, sim
from aerial_sls.channel.model import ChannelDrop
from aerial_sls.harq.protocol import HarqStepInput
from aerial_sls.harq.transmission import HarqTransmissionId, transmission_identity
from aerial_sls.receiver.receive_batch import _ProcessOutcome, _ProcMeta
from aerial_sls.results import SimResults
from aerial_sls.scheduler.baseline.scheduler import BaselinePfScheduler, TimeDomainSchedOutput
from aerial_sls.scheduler.model import CellScheduleContext, PriorityResult
from aerial_sls.sim import DownlinkSlotRuntime
from aerial_sls.sim_params import SimParams
from aerial_sls.state import FrequencyInstance
from aerial_sls.traffic.arrivals import ArrivalSchedule, FileArrival
from aerial_sls.traffic.payload import FilePayloadState, FileProgress, PayloadBalance


def _snapshot(
    runtime: DownlinkSlotRuntime, files: list[tuple[int, int, int]], slot: int
) -> dict[
    str,
    PayloadBalance
    | tuple[FileProgress, ...]
    | torch.Tensor
    | tuple[tuple[FrequencyInstance, ...], ...],
]:
    link = runtime.link
    owner = link.traffic.payload_state
    assert isinstance(owner, FilePayloadState)
    balance = owner.balance()
    assert balance.arrived_bits == (
        balance.queued_bits
        + balance.in_flight_bits
        + balance.delivered_bits
        + balance.discarded_bits
    )
    progress = tuple(
        owner.file_progress(index) for index in range(len(files)) if files[index][1] <= slot
    )
    for file in progress:
        assert file.arrival.size_bits == (
            file.queued_bits + file.in_flight_bits + file.delivered_bits + file.discarded_bits
        )
    assert link.schedule.prb_start is not None
    assert link.schedule.prb_length is not None
    assert link.schedule.frequency_instances is not None
    return {
        "balance": balance,
        "files": progress,
        "queued": link.traffic.file_size_remaining.clone(),
        "active": link.traffic.active_mask.clone(),
        "occupied": link.harq.process_occupied.clone(),
        "initial_slot": link.harq.initial_slot.clone(),
        "num_attempts": link.harq.num_attempts.clone(),
        "retry_slots": link.harq.retransmission_slots.clone(),
        "sinr": link.harq.sinr_buffer.clone(),
        "sinr_rows": link.harq.sinr_rows.clone(),
        "sinr_cols": link.harq.sinr_cols.clone(),
        "pf": link.pf_average_tbs.clone(),
        "user_tbs": runtime.user_tbs.clone(),
        "served_ues": link.schedule.served_ues.clone(),
        "served_processes": link.schedule.served_processes.clone(),
        "prb_start": link.schedule.prb_start.clone(),
        "prb_length": link.schedule.prb_length.clone(),
        "frequency_instances": tuple(tuple(cell) for cell in link.schedule.frequency_instances),
    }


def _orthogonal_estimates(
    context: CellScheduleContext, result: PriorityResult[TimeDomainSchedOutput], ues: list[int]
) -> None:
    values = result.policy_state.rank_estimates
    values.tbs[:, 0].fill_(100 * context.params.scheduler_allocation_size_rbs)
    values.sinr[:, 0].fill_(100)
    channel = values.effective_channel[..., :1]
    channel.zero_()
    for row, ue in enumerate(result.ue_ids.tolist()):
        channel[row, ..., ues.index(ue) % channel.shape[-2], 0] = 10
    result.priorities.copy_(result.ue_ids.to(result.priorities) + 1)


def _run_files(
    monkeypatch: pytest.MonkeyPatch,
    files: list[tuple[int, int, int]],
    *,
    mode: str = "off",
    slots: int = 1,
    max_retx: int = 2,
    max_layers: int = 1,
    parameters: dict[str, bool | int | float | str] | None = None,
    controlled_estimates: Callable[
        [BaselinePfScheduler, CellScheduleContext, PriorityResult[TimeDomainSchedOutput]], None
    ]
    | None = None,
    before_slot: Callable[[SimParams, DownlinkSlotRuntime, int, dict[str, Any]], None]
    | None = None,
    nack: Callable[[_ProcMeta, HarqStepInput, HarqTransmissionId], bool] | None = None,
) -> tuple[SimResults, dict[str, Any], list[dict[str, Any]], SimParams]:
    """Run known file arrivals through the public native TDD baseline API."""
    simulation = sls.Simulation(
        sls.Scene(
            num_tiers=0,
            num_ues_cell=3,
            bs_ant=(2, 2),
            bs_subarray=(1, 1),
            ue_ant=(1, 1),
        ),
        channel=sls.Channel(backend="native"),
        csi=(sls.Csi(type="csirs", max_rank=1), sls.Csi(type="srs", max_rank=1)),
        scheduler=sls.Scheduler(
            algorithm="baseline",
            num_threads=1,
            parameters={"max_layers_per_allocation": max_layers, **(parameters or {})},
        ),
        traffic=sls.Traffic(model="nfb"),
        harq=sls.Harq(mode=mode, max_retx=max_retx),
        phy=sls.Phy(bandwidth_mhz=20, receiver_num_threads=1),
        sim=sls.SimConfig(
            duplex="TDD", direction="dl", tdd_pattern="DDDSU", num_slots=slots, seed=7
        ),
        runtime=sls.RuntimeContext(device="cpu"),
    )
    initialize = engine.initialize_downlink_slots
    compute = BaselinePfScheduler.compute_priorities
    apply_procs = sim._apply_procs
    run_slot = engine.run_downlink_slot
    captured: dict[str, Any] = {"snapshots": {}}
    attempts: list[dict[str, Any]] = []

    def arrivals(p: SimParams, generator: torch.Generator | None = None) -> ArrivalSchedule:
        assert simulation.drop is not None
        serving_cell = simulation.drop.serving_cell
        cell = int(torch.bincount(serving_cell.long()).argmax())
        ues = (serving_cell == cell).nonzero().flatten().tolist()
        assert len(ues) >= max((file[0] for file in files), default=-1) + 1
        captured.update(ues=ues, cell=cell)
        return ArrivalSchedule(
            tuple(
                FileArrival(index, ues[ue], slot * p.slot_duration, slot, size, available_slot=slot)
                for index, (ue, slot, size) in enumerate(files)
            ),
            p.num_slots,
        )

    def capture_runtime(p: SimParams, *args: Any, **kwargs: Any) -> DownlinkSlotRuntime:
        runtime = initialize(p, *args, **kwargs)
        captured.update(runtime=runtime, params=p)
        return runtime

    def estimates(
        self: BaselinePfScheduler, context: CellScheduleContext
    ) -> PriorityResult[TimeDomainSchedOutput] | None:
        result = compute(self, context)
        if result is not None:
            _orthogonal_estimates(context, result, captured["ues"])
            if controlled_estimates is not None:
                controlled_estimates(self, context, result)
        return result

    def receive(metas: list[_ProcMeta], *args: Any, **kwargs: Any) -> list[_ProcessOutcome]:
        outcomes = apply_procs(metas, *args, **kwargs)
        owner = captured["runtime"].link.traffic.payload_state
        harq = captured["runtime"].link.harq
        controlled = []
        for meta, outcome in zip(metas, outcomes, strict=True):
            identity = transmission_identity(harq, meta.ue, meta.cp)
            selection = owner.payload_for(identity)
            assert selection.payload_bits == meta.payload_bits
            reject = False if nack is None else nack(meta, outcome.harq, identity)
            entry = replace(outcome.harq, is_harq=int(reject))
            attempts.append(
                {
                    "meta": replace(
                        meta,
                        stored_sinr=None if meta.stored_sinr is None else meta.stored_sinr.clone(),
                    ),
                    "entry": entry,
                    "identity": identity,
                    "payload": selection,
                }
            )
            controlled.append(
                replace(
                    outcome,
                    harq=entry,
                    olla=replace(outcome.olla, nack=bool(reject)) if outcome.olla else None,
                )
            )
        return controlled

    def track_slot(
        p: SimParams, runtime: DownlinkSlotRuntime, drop: ChannelDrop, *, slot: int, **kwargs: Any
    ) -> None:
        if before_slot is not None:
            before_slot(p, runtime, slot, captured)
        run_slot(p, runtime, drop, slot=slot, **kwargs)
        captured["snapshots"][slot] = _snapshot(runtime, files, slot)

    monkeypatch.setattr(engine, "ue_arrival", arrivals)
    monkeypatch.setattr(engine, "initialize_downlink_slots", capture_runtime)
    monkeypatch.setattr(BaselinePfScheduler, "compute_priorities", estimates)
    monkeypatch.setattr(sim, "_apply_procs", receive)
    monkeypatch.setattr(engine, "run_downlink_slot", track_slot)
    results = simulation.run()
    return results, captured, attempts, captured["params"]

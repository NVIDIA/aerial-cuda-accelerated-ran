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

"""Finite baseline SU schedules commit file payload only after final allocation selection."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
import torch

import aerial_sls as sls
from aerial_sls import engine, sim
from aerial_sls.harq.protocol import HarqStepInput
from aerial_sls.harq.transmission import transmission_identity
from aerial_sls.receiver.receive_batch import _ProcessOutcome, _ProcMeta
from aerial_sls.results import SimResults
from aerial_sls.scheduler.baseline import pairing
from aerial_sls.scheduler.baseline.config import BaselineParameters
from aerial_sls.scheduler.baseline.rank_evaluation import RankEstimates
from aerial_sls.scheduler.baseline.scheduler import BaselinePfScheduler, TimeDomainSchedOutput
from aerial_sls.scheduler.baseline.tb_eval import TransportBlockEvaluation
from aerial_sls.scheduler.model import CellScheduleContext, PriorityResult
from aerial_sls.sim import DownlinkSlotRuntime
from aerial_sls.sim_params import SimParams
from aerial_sls.state import PF_AVERAGE_FLOOR
from aerial_sls.traffic.arrivals import ArrivalSchedule, FileArrival


def _set_rank_one_estimates(
    context: CellScheduleContext,
    estimates: RankEstimates,
    sinr: float | list[float] | tuple[float, ...] | None,
) -> None:
    if sinr is None:
        estimates.tbs[:, 0].fill_(100 * context.params.scheduler_allocation_size_rbs)
        estimates.sinr[:, 0].fill_(100)
        channel = estimates.effective_channel[..., :1]
        channel.div_(channel.abs().square().sum(-2, keepdim=True).sqrt()).mul_(10)
        return
    estimates.effective_channel.zero_()
    sinr_tensor = torch.as_tensor(
        sinr, device=estimates.sinr.device, dtype=estimates.sinr.dtype
    ).reshape(-1, 1, 1)
    estimates.effective_channel[..., 0, 0] = sinr_tensor.sqrt()
    estimates.sinr[:, 0] = sinr_tensor.unsqueeze(-1)
    assert context.params.phy is not None
    estimates.mcs[:, 0], estimates.tbs[:, 0] = context.illa.batched_pooled_sinr_to_mcs_to_tbs(
        estimates.sinr[:, 0],
        1,
        context.params.phy,
        target_bler=context.params.target_bler_pdsch,
    )


def _run_files(
    monkeypatch: pytest.MonkeyPatch,
    sizes: list[int],
    *,
    nack: bool = False,
    reject: str | None = None,
    controlled: bool = True,
    predicted_sinr: float | list[float] | tuple[float, ...] | None = None,
    num_slots: int = 1,
) -> tuple[SimResults, dict[str, Any], list[tuple[HarqStepInput, int]], SimParams]:
    simulation = sls.Simulation(
        sls.Scene(
            num_tiers=0,
            num_ues_cell=2,
            bs_ant=(2, 2),
            bs_subarray=(1, 1),
            ue_ant=(1, 1),
        ),
        channel=sls.Channel(backend="native"),
        csi=(sls.Csi(type="csirs", max_rank=1), sls.Csi(type="srs", max_rank=1)),
        scheduler=sls.Scheduler(
            algorithm="baseline",
            num_threads=1,
            parameters={"max_layers_per_allocation": 1},
        ),
        traffic=sls.Traffic(model="nfb"),
        harq=sls.Harq(mode="off"),
        phy=sls.Phy(bandwidth_mhz=20, receiver_num_threads=1),
        sim=sls.SimConfig(
            duplex="TDD", direction="dl", tdd_pattern="DDDSU", num_slots=num_slots, seed=7
        ),
        runtime=sls.RuntimeContext(device="cpu"),
    )
    initialize = engine.initialize_downlink_slots
    compute = BaselinePfScheduler.compute_priorities
    apply_procs = sim._apply_procs
    evaluate_tb = pairing.evaluate_transport_block
    captured, attempts = {}, []

    def arrivals(p: SimParams, generator: torch.Generator | None = None) -> ArrivalSchedule:
        assert simulation.drop is not None
        serving_cell = simulation.drop.serving_cell
        cell = int(torch.bincount(serving_cell.long()).argmax())
        ues = (serving_cell == cell).nonzero().flatten().tolist()[:2]
        captured.update(ues=ues, cell=cell)
        return ArrivalSchedule(
            tuple(
                FileArrival(index, ues[index], 0.0, 0, size, available_slot=0)
                for index, size in enumerate(sizes)
            ),
            p.num_slots,
        )

    def capture_runtime(p: SimParams, *args: Any, **kwargs: Any) -> DownlinkSlotRuntime:
        runtime = initialize(p, *args, **kwargs)
        captured.update(runtime=runtime, params=p)
        return runtime

    def controlled_estimates(
        self: BaselinePfScheduler, context: CellScheduleContext
    ) -> PriorityResult[TimeDomainSchedOutput] | None:
        result = compute(self, context)
        if result is not None:
            # Fixed quality and sizing isolate queue alignment from frequency-selective fading.
            estimates = result.policy_state.rank_estimates
            _set_rank_one_estimates(context, estimates, predicted_sinr)
            result.priorities.copy_(result.ue_ids.to(result.priorities) + 1)
            if reject == "beam":
                estimates.effective_channel[..., :1].zero_()
        return result

    def reject_final_tb(*args: Any, **kwargs: Any) -> TransportBlockEvaluation:
        estimate = evaluate_tb(*args, **kwargs)
        assert estimate.supported_tbs > 0
        return replace(estimate, supported_mcs=-1, supported_tbs=0)

    def receive(metas: list[_ProcMeta], *args: Any, **kwargs: Any) -> list[_ProcessOutcome]:
        outcomes = apply_procs(metas, *args, **kwargs)
        link = captured["runtime"].link
        controlled = []
        for meta, outcome in zip(metas, outcomes, strict=True):
            entry = replace(outcome.harq, is_harq=int(nack))
            identity = transmission_identity(link.harq, entry.uu, entry.cp)
            selection = link.traffic.payload_state.payload_for(identity)
            assert selection.payload_bits == entry.payload_bits
            assert meta.physical_prbs is not None
            assert meta.n_matrices == 12 * meta.physical_prbs
            attempts.append((entry, meta.physical_prbs))
            controlled.append(
                replace(
                    outcome,
                    harq=entry,
                    olla=replace(outcome.olla, nack=nack) if outcome.olla else None,
                )
            )
        return controlled

    monkeypatch.setattr(engine, "ue_arrival", arrivals)
    monkeypatch.setattr(engine, "initialize_downlink_slots", capture_runtime)
    if controlled:
        monkeypatch.setattr(BaselinePfScheduler, "compute_priorities", controlled_estimates)
    monkeypatch.setattr(sim, "_apply_procs", receive)
    if reject == "tbs":
        monkeypatch.setattr(pairing, "evaluate_transport_block", reject_final_tb)
    results = simulation.run()
    return results, captured, attempts, captured["params"]


@pytest.mark.parametrize(
    ("bits", "predicted_sinr", "width", "coded_tbs"),
    [
        (65, 0.41, 3, 96),
        (32, 0.41, 2, 64),
        (1, 0.41, 2, 64),
        (200, 10**-0.5, 13, 432),
        (200, 10**-0.515, 15, 504),
    ],
)
def test_exact_tbs_sizing_delivers_small_payloads_without_stranding_a_tail(
    monkeypatch: pytest.MonkeyPatch,
    bits: int,
    predicted_sinr: float | int,
    width: int,
    coded_tbs: int,
) -> None:
    results, captured, attempts, _ = _run_files(
        monkeypatch, [bits], predicted_sinr=predicted_sinr, num_slots=6
    )
    ((entry, actual_width),) = attempts
    assert (actual_width, entry.coded_tbs, entry.payload_bits) == (width, coded_tbs, bits)
    owner = captured["runtime"].link.traffic.payload_state
    assert owner.file_progress(0).completion_slot == 0
    assert owner.balance().delivered_bits == bits
    assert owner.balance().queued_bits == owner.balance().in_flight_bits == 0
    assert results.downlink is not None
    assert results.downlink.user_tbs.sum() == bits


def test_shorter_supported_width_is_used_at_the_free_interval_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    results, captured, attempts, p = _run_files(
        monkeypatch, [430, 11881], predicted_sinr=(10**-0.5, 10)
    )
    first, second = captured["ues"]
    assert sorted((entry.uu, width, entry.payload_bits) for entry, width in attempts) == [
        (first, 13, 430),
        (second, 34, 11881),
    ]
    schedule = captured["runtime"].link.schedule
    assert schedule.prb_start[captured["cell"], :2].tolist() == [0, 34]
    assert schedule.prb_length.sum() == 47 < p.max_rbs_scheduled
    owner = captured["runtime"].link.traffic.payload_state
    assert [owner.file_progress(index).completion_slot for index in range(2)] == [0, 0]
    assert owner.balance().queued_bits == owner.balance().in_flight_bits == 0
    assert results.downlink is not None
    assert results.downlink.user_tbs.sum() == 12311


def test_band_limited_partial_payload_finishes_on_the_next_downlink_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    results, captured, attempts, _ = _run_files(
        monkeypatch, [65, 1486], predicted_sinr=0.41, num_slots=2
    )
    first, second = captured["ues"]
    assert [
        (entry.payload_bits, entry.coded_tbs, width)
        for entry, width in attempts
        if entry.uu == first
    ] == [
        (64, 64, 2),
        (1, 64, 2),
    ]
    assert [(entry.payload_bits, width) for entry, width in attempts if entry.uu == second] == [
        (1486, 46)
    ]
    owner = captured["runtime"].link.traffic.payload_state
    assert [owner.file_progress(index).completion_slot for index in range(2)] == [1, 0]
    assert owner.balance().queued_bits == owner.balance().in_flight_bits == 0
    assert results.downlink is not None
    assert owner.balance().delivered_bits == results.downlink.user_tbs.sum() == 1551


def test_finite_queues_follow_tds_order_and_leave_unused_prbs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    results, captured, attempts, p = _run_files(monkeypatch, [401, 1901])
    runtime, cell = captured["runtime"], captured["cell"]
    first, second = captured["ues"]
    schedule = runtime.link.schedule
    assert schedule.served_ues[cell, 0, :2].tolist() == [second, first]
    assert schedule.prb_start[cell, :2].tolist() == [0, 20]
    assert schedule.prb_length[cell, :2].tolist() == [20, 5]
    assert schedule.prb_length.sum() == 25 < p.max_rbs_scheduled
    assert [instance.prb_length for instance in schedule.frequency_instances[cell]] == [16, 4, 5]
    assert sorted((entry.uu, width) for entry, width in attempts) == [(first, 5), (second, 20)]
    assert all(entry.payload_bits < entry.coded_tbs for entry, _ in attempts)
    assert sorted(entry.payload_bits for entry, _ in attempts) == [401, 1901]
    owner = runtime.link.traffic.payload_state
    assert owner.balance().delivered_bits == 2302
    assert owner.balance().queued_bits == owner.balance().in_flight_bits == 0
    assert [owner.file_progress(index).completion_slot for index in range(2)] == [0, 0]
    assert not runtime.link.traffic.active_mask.any()
    assert results.downlink is not None
    assert results.downlink.user_tbs.sum() == 2302
    assert isinstance(p.scheduler.parameters, BaselineParameters)
    expected = (runtime.user_tbs / p.scheduler.parameters.pf_window_slots).clamp_min(
        PF_AVERAGE_FLOOR
    )
    torch.testing.assert_close(runtime.link.pf_average_tbs.cpu(), expected)
    torch.testing.assert_close(runtime.num_layers[:, cell, 0], torch.tensor([1.0, 9 / 16, 0]))
    torch.testing.assert_close(runtime.num_ues[:, cell, 0], runtime.num_layers[:, cell, 0])
    assert runtime.ru_factor[cell, 0] == 25 / 16
    assert runtime.ue_sched_prbgs[first, 0] == 5 / 16
    assert runtime.ue_sched_prbgs[second, 0] == 20 / 16
    history = results.downlink.scheduler
    assert history is not None
    assert history.queue_position is not None
    assert history.queue_position[first, 0] == 1
    assert history.queue_position[second, 0] == 0
    assert history.buffer_bits is not None
    assert history.buffer_bits[first, 0] == 401
    assert history.buffer_bits[second, 0] == 1901


def test_clipped_last_allocation_commits_only_the_supported_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, captured, attempts, p = _run_files(monkeypatch, [100003, 401])
    runtime, cell = captured["runtime"], captured["cell"]
    first, second = captured["ues"]
    schedule = runtime.link.schedule
    assert schedule.served_ues[cell, 0, :2].tolist() == [second, first]
    assert schedule.prb_start[cell, :2].tolist() == [0, 5]
    assert schedule.prb_length[cell, :2].tolist() == [5, p.max_rbs_scheduled - 5]
    large = next(entry for entry, _ in attempts if entry.uu == first)
    assert 0 < large.payload_bits == large.coded_tbs < 100003
    progress = runtime.link.traffic.payload_state.file_progress(0)
    assert progress.queued_bits == 100003 - large.payload_bits
    assert progress.delivered_bits == large.payload_bits
    assert progress.completion_slot is None
    assert runtime.link.traffic.file_size_remaining[first] == progress.queued_bits
    assert runtime.link.traffic.active_mask[first]


@pytest.mark.parametrize("reject", [None, "beam", "tbs"])
def test_empty_or_rejected_allocations_leave_payload_queued(
    monkeypatch: pytest.MonkeyPatch, reject: str | None
) -> None:
    sizes = [] if reject is None else [401, 1901]
    results, captured, attempts, _ = _run_files(monkeypatch, sizes, reject=reject)
    runtime = captured["runtime"]
    balance = runtime.link.traffic.payload_state.balance()
    assert not attempts
    assert balance.arrived_bits == balance.queued_bits == sum(sizes)
    assert balance.in_flight_bits == balance.delivered_bits == balance.discarded_bits == 0
    assert (runtime.link.schedule.served_ues == -1).all()
    assert not runtime.link.schedule.prb_length.any()
    assert not runtime.link.harq.process_occupied.any()
    assert results.downlink is not None
    assert not results.downlink.user_tbs.any()
    assert not runtime.ru_factor.any()
    assert (runtime.link.pf_average_tbs == PF_AVERAGE_FLOOR).all()


@pytest.mark.parametrize("nack", [False, True])
def test_native_feedback_transmissions_credit_only_acknowledged_file_payload(
    monkeypatch: pytest.MonkeyPatch, nack: bool
) -> None:
    results, captured, attempts, p = _run_files(monkeypatch, [19, 29], nack=nack, controlled=False)
    runtime = captured["runtime"]
    owner = runtime.link.traffic.payload_state
    assert len(attempts) == 2
    assert owner.balance().discarded_bits == (48 if nack else 0)
    assert owner.balance().queued_bits == owner.balance().in_flight_bits == 0
    assert owner.balance().delivered_bits == (0 if nack else 48)
    assert all(
        owner.file_progress(index).completion_slot == (None if nack else 0) for index in range(2)
    )
    assert not runtime.link.traffic.active_mask.any()
    assert not runtime.link.harq.process_occupied.any()
    assert results.downlink is not None
    assert results.downlink.user_tbs.sum() == (0 if nack else 48)
    assert isinstance(p.scheduler.parameters, BaselineParameters)
    expected = (runtime.user_tbs / p.scheduler.parameters.pf_window_slots).clamp_min(
        PF_AVERAGE_FLOOR
    )
    torch.testing.assert_close(runtime.link.pf_average_tbs.cpu(), expected)

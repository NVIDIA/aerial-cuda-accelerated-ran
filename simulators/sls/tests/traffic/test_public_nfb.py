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

"""Seeded public runs conserve finite payload through real feedback and reception."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

import aerial_sls as sls
from aerial_sls.api.simulation import Simulation
from aerial_sls.feedback.config import Csi
from aerial_sls.results import SimResults

pytestmark = pytest.mark.slow

_POLICIES = [
    pytest.param("greedy", "FDD", 2, "reported", id="greedy-fdd"),
    pytest.param("greedy", "TDD", 2, "reported", id="greedy-tdd"),
    pytest.param("greedy", "TDD", 2, "perfect", id="greedy-tdd-perfect"),
    pytest.param("greedy", "TDD", 2, "srs-channel", id="greedy-tdd-srs-channel"),
    pytest.param("baseline", "TDD", 1, "reported", id="baseline-su"),
    pytest.param("baseline", "TDD", 16, "reported", id="baseline-mu"),
]
# Sparse files complete within a short run; saturated files exceed cell capacity.
_LOADS = [
    pytest.param(5, 300, 64 * 1024, id="sparse"),
    pytest.param(1000, 60, 512 * 1024, id="saturated"),
]


def _feedback(duplex: str, kind: str) -> tuple[Csi, ...]:
    if kind == "perfect":
        return (sls.Csi(type="perfect", max_rank=2, availability_rate_ms=2.5),)
    feedback = (sls.Csi(type="csirs", max_rank=2, availability_rate_ms=2.5),)
    if duplex == "TDD":
        feedback += (sls.Csi(type="srs", max_rank=2, availability_rate_ms=2.5),)
    return feedback


def _scheduler_parameters(
    algorithm: str, layers: int, feedback: str
) -> dict[str, int] | dict[str, bool] | None:
    if algorithm == "baseline":
        return {"max_layers_per_allocation": layers}
    return {"use_srs_channel": True} if feedback == "srs-channel" else None


def _simulation(
    algorithm: str,
    duplex: str,
    layers: int,
    mode: str,
    rate: float,
    *,
    feedback: str = "reported",
    slots: int = 300,
    file_size_bytes: int = 512 * 1024,
    device: str = "cpu",
) -> Simulation:
    return sls.Simulation(
        sls.Scene(
            num_tiers=0,
            num_ues_cell=3,
            bs_ant=(2, 2),
            bs_subarray=(1, 1),
            ue_ant=(1, 2),
        ),
        runtime=sls.RuntimeContext(device=device),
        channel=sls.Channel(backend="native"),
        csi=_feedback(duplex, feedback),
        scheduler=sls.Scheduler(
            algorithm=algorithm,
            num_threads=1,
            allocation_size_rbs=4,
            parameters=_scheduler_parameters(algorithm, layers, feedback),
        ),
        traffic=sls.Traffic(model="nfb", arrival_lambda=rate, file_size_bytes=file_size_bytes),
        harq=sls.Harq(mode=mode, max_retx=3),
        phy=sls.Phy(bandwidth_mhz=20, receiver_num_threads=1),
        sim=sls.SimConfig(
            duplex=duplex,
            direction="dl",
            tdd_pattern="DDDSU" if duplex == "TDD" else None,
            num_slots=slots,
            # The sparse load needs fewer than 10 arrivals, which this seed's drop gives.
            seed=8,
        ),
    )


def _assert_payload_results(simulation: Simulation, results: SimResults) -> None:
    traffic, link = results.traffic, results.downlink
    assert results.uplink is None
    assert link is not None
    assert traffic is not None and link.traffic is traffic
    totals = traffic.summary()
    assert totals["arrived_files"] > 0
    assert totals["arrived_bits"] == sum(
        totals[name]
        for name in ("queued_bits", "in_flight_bits", "delivered_bits", "discarded_bits")
    )
    assert totals["arrived_files"] == sum(
        totals[name] for name in ("completed_files", "failed_files", "unfinished_files")
    )
    assert totals["delivered_bits"] > 0
    assert link.user_tbs.double().sum().item() == totals["delivered_bits"]
    assert link.cell_tbs.double().nansum().item() == totals["delivered_bits"]
    assert traffic.delivered_payload_throughput() == pytest.approx(
        totals["delivered_bits"] / results.total_time
    )
    assert len(traffic.completion_latencies()) == totals["completed_files"]
    for file in traffic.files[0]:
        assert file.size_bits == 8 * simulation.traffic.file_size_bytes
        assert file.size_bits == (
            file.queued_bits + file.in_flight_bits + file.delivered_bits + file.discarded_bits
        )
        assert 0 <= file.arrival_time < results.total_time
        if file.completion_slot is not None:
            assert results.metadata.slot_types[file.completion_slot] == "D"
            assert file.completion_time == (file.completion_slot + 1) * results.slot_duration
            assert file.completion_time is not None
            assert file.latency == file.completion_time - file.arrival_time
    assert simulation.drop is not None
    assert torch.bincount(simulation.drop.serving_cell.long(), minlength=3).min() > 0
    assert all(interferers.numel() > 0 for interferers in simulation.drop.strong_interferers)
    active = link.active_slot_mask
    assert torch.isfinite(link.cell_tbs[..., active]).all()
    assert torch.isnan(link.cell_tbs[..., ~active]).all()
    assert not link.num_ues[..., ~active].nan_to_num().any()


@pytest.mark.parametrize("algorithm,duplex,layers,feedback", _POLICIES)
@pytest.mark.parametrize("mode", ["off", "chase", "ir"])
@pytest.mark.parametrize("rate,slots,file_size_bytes", _LOADS)
def test_public_poisson_files_with_real_feedback_and_multicell_reception(
    algorithm: str,
    duplex: str,
    layers: int,
    feedback: str,
    mode: str,
    rate: int,
    slots: int,
    file_size_bytes: int,
) -> None:
    simulation = _simulation(
        algorithm,
        duplex,
        layers,
        mode,
        rate,
        feedback=feedback,
        slots=slots,
        file_size_bytes=file_size_bytes,
    )
    results = simulation.run()
    _assert_payload_results(simulation, results)
    link = results.downlink
    assert results.traffic is not None
    summary = results.traffic.summary()
    assert link is not None
    occupied = link.num_ues[0].nan_to_num().sum(dim=0) > 0
    if rate == 5:
        assert summary["arrived_files"] < 10
        assert summary["completed_files"] > 0
        assert not occupied[:, link.active_slot_mask].all()
    else:
        assert summary["queued_bits"] > 0
        assert occupied.any(dim=1).all()
        assert (occupied.sum(dim=0) >= 2).any()
        if algorithm == "baseline" and layers > 1:
            assert link.num_ues.nan_to_num().max() >= 2
    if algorithm == "baseline" and layers == 1:
        assert link.num_ues.nan_to_num().max() == 1


def _assert_replay(first: SimResults, second: SimResults) -> None:
    assert first.feedback == second.feedback
    assert first.traffic is not None
    assert second.traffic is not None
    assert replace(first.traffic, history=()) == replace(second.traffic, history=())
    for left, right in zip(first.traffic.history, second.traffic.history, strict=True):
        for name in ("queued_bits", "in_flight_bits", "serving_cell"):
            torch.testing.assert_close(
                getattr(left, name), getattr(right, name), equal_nan=True, rtol=0, atol=0
            )
    for name in ("user_tbs", "cell_tbs", "num_layers", "num_ues", "ru_factor"):
        torch.testing.assert_close(
            getattr(first.downlink, name),
            getattr(second.downlink, name),
            equal_nan=True,
            rtol=0,
            atol=0,
        )
    for name in (
        "process_id",
        "is_retransmission",
        "rank",
        "mcs",
        "tbs",
        "prb_start",
        "prb_length",
    ):
        assert first.downlink is not None
        assert second.downlink is not None
        torch.testing.assert_close(
            getattr(first.downlink.scheduler, name),
            getattr(second.downlink.scheduler, name),
            equal_nan=True,
            rtol=0,
            atol=0,
        )


def _arrivals(results: SimResults) -> list[tuple[int, int, float, int, int]]:
    assert results.traffic is not None
    return [
        (file.file_id, file.ue_id, file.arrival_time, file.arrival_slot, file.size_bits)
        for file in results.traffic.files[0]
    ]


def test_seeded_public_baseline_mu_harq_replays_without_global_rng_draws() -> None:
    global_state = torch.random.get_rng_state().clone()
    first = _simulation("baseline", "TDD", 16, "chase", 1000, slots=60).run()
    second = _simulation("baseline", "TDD", 16, "chase", 1000, slots=60).run()
    _assert_replay(first, second)
    assert torch.equal(torch.random.get_rng_state(), global_state)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime is unavailable")
@pytest.mark.parametrize("algorithm,duplex,layers,feedback", _POLICIES)
def test_seeded_public_cuda_runs_share_arrivals_and_conserve_payload(
    algorithm: str, duplex: str, layers: int, feedback: str
) -> None:
    # Seeded CUDA kernels are not bit-reproducible, so scheduling outcomes are not compared.
    cpu = _simulation(algorithm, duplex, layers, "chase", 1000, feedback=feedback, slots=60).run()
    simulation = _simulation(
        algorithm, duplex, layers, "chase", 1000, device="cuda", feedback=feedback, slots=60
    )
    results = simulation.run()
    _assert_payload_results(simulation, results)
    assert simulation.drop is not None
    assert simulation.drop.serving_cell.device.type == "cuda"
    assert _arrivals(results) == _arrivals(cpu)

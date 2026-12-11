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

"""Representative persistent performance replay parity gates."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest
import torch

from aerial_lls.prach import PrachPerformancePlan, resolve_performance_case
from aerial_lls.pucch import (
    PucchPerformancePlan,
)
from aerial_lls.pucch import (
    resolve_performance_case as resolve_pucch_performance_case,
)
from aerial_lls.pusch import PuschPerformancePlan, performance_case_config
from aerial_lls.runtime import ExecutionPolicy
from aerial_lls.runtime.numerical_policy import RuntimeConfig
from aerial_lls.srs.performance import run_srs_performance_point

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable"),
]


def _run_pusch(
    backend: str,
    *,
    case_id: int = 7001,
    frames: int = 1,
    slots: int | None = None,
    include_noise: bool = False,
    snr_db: float | None = None,
):
    if slots is not None:
        frames = max(frames, math.ceil(slots / 20))
    runtime = RuntimeConfig.create(
        device="cuda:0",
        fidelity="fast",
        precision="fp32",
        noise_backend="torch",
        backend=backend,
        require_graph=backend == "graph",
        graph_warmup=1,
    )
    policy = ExecutionPolicy(
        device="cuda:0",
        fidelity="fast",
        precision="fp32",
        noise_backend="torch",
        mode="graph" if backend == "graph" else "eager",
    )
    with runtime.activated():
        config = performance_case_config(case_id, frame_count=frames)
        if snr_db is not None:
            config = replace(config, channel=replace(config.channel, snr_db=snr_db))
        plan = PuschPerformancePlan(
            config,
            policy,
            slot_count=slots,
        )
        result = plan.run(None)
        values = (
            result.transport_blocks.clone(),
            result.transport_block_errors.clone(),
            result.code_blocks.clone(),
            result.code_block_errors.clone(),
            result.csi1_bit_errors.clone(),
            result.csi1_ber.clone(),
            result.csi2_bit_errors.clone(),
            result.csi2_ber.clone(),
            result.slots[-1].rng_final_offset.clone(),
        )
        if include_noise:
            values += (
                torch.stack([slot.channel_noise.clone() for slot in result.slots]),
            )
        counters = dict(plan.telemetry.snapshot().counters)
        plan.close()
    return values, counters


def test_pusch_performance_graph_preserves_one_frame_statistics() -> None:
    expected, _ = _run_pusch("prepared")
    actual, counters = _run_pusch("graph")
    for index, (left, right) in enumerate(zip(expected, actual, strict=True)):
        assert torch.equal(left, right), (
            index,
            float((left - right).abs().max()),
        )
    assert counters["graph_capture_count"] == 6
    assert counters["graph_replay_count"] >= 60


def test_pusch_7101_graph_preserves_torch_noise_and_statistics() -> None:
    expected, _ = _run_pusch("prepared", case_id=7101, include_noise=True)
    actual, counters = _run_pusch("graph", case_id=7101, include_noise=True)
    for index, (left, right) in enumerate(zip(expected, actual, strict=True)):
        assert torch.equal(left, right), (
            index,
            float((left - right).abs().max()),
        )
    assert counters["graph_capture_count"] == 6
    assert counters["graph_replay_count"] >= 60
    assert counters["pusch_awgn_radio_graph_signature_count"] == 2


def test_pusch_7101_batched_decode_preserves_two_frame_statistics() -> None:
    expected, _ = _run_pusch("prepared", case_id=7101, frames=2)
    actual, counters = _run_pusch("graph", case_id=7101, frames=2)
    assert all(torch.equal(left, right) for left, right in zip(expected, actual))
    assert counters["graph_capture_count"] == 7
    assert counters["graph_replay_count"] >= 120


def test_pusch_7101_batched_decode_preserves_errors_and_partial_batch() -> None:
    expected, _ = _run_pusch("prepared", case_id=7101, frames=2, slots=23, snr_db=-12.0)
    actual, _ = _run_pusch("graph", case_id=7101, frames=2, slots=23, snr_db=-12.0)
    assert int(expected[1]) > 0
    assert all(torch.equal(left, right) for left, right in zip(expected, actual))


@pytest.mark.parametrize("case_id", (7051, 7052))
def test_pusch_705x_batched_uci_multiblock_decode_preserves_partial_batch(
    case_id: int,
) -> None:
    expected, _ = _run_pusch("prepared", case_id=case_id, frames=2, slots=23)
    actual, counters = _run_pusch("graph", case_id=case_id, frames=2, slots=23)
    assert all(torch.equal(left, right) for left, right in zip(expected, actual))
    assert counters["graph_capture_count"] >= 6


def test_pusch_performance_reuses_slot_graphs_across_frames() -> None:
    values, counters = _run_pusch("graph", frames=2)
    assert int(values[0]) == 40
    # TX, channel application, and OFDM/RX frontend each have two bounded
    # within-subframe signatures. Absolute-slot DMRS and TDL coefficients cross
    # the boundary through dynamic device inputs rather than new executables.
    # Frame streaming adds one cached TDL coefficient-generation leaf when the
    # second frame is materialized; it is reused for all later frames.
    assert counters["graph_capture_count"] == 7
    assert counters["graph_replay_count"] >= 120


@pytest.mark.parametrize("slots", (1, 2, 20, 200))
def test_pusch_performance_graph_parity_and_capture_bound(
    slots: int,
) -> None:
    expected, _ = _run_pusch("prepared", slots=slots)
    actual, counters = _run_pusch("graph", slots=slots)
    assert all(torch.equal(left, right) for left, right in zip(expected, actual))
    # Frame streaming owns at most two additional coefficient-generation leaf
    # signatures (interior and terminal frame extents); the three slot stages
    # themselves remain fixed at two signatures each.
    expected_captures = 3 if slots == 1 else 6 if slots <= 20 else 8
    assert counters["graph_capture_count"] == expected_captures
    assert counters["graph_replay_count"] >= 3 * slots


def _run_prach(backend: str, *, frames: int = 1, case_id: int = 5001):
    runtime = RuntimeConfig.create(
        device="cuda:0",
        fidelity="fast",
        precision="fp32",
        noise_backend="torch",
        backend=backend,
        require_graph=backend == "graph",
        graph_warmup=1,
    )
    policy = ExecutionPolicy(
        device="cuda:0",
        fidelity="fast",
        precision="fp32",
        noise_backend="torch",
        mode="graph" if backend == "graph" else "eager",
    )
    with runtime.activated():
        plan = PrachPerformancePlan(
            resolve_performance_case(case_id, frames=frames, false_detection=False),
            policy,
        )
        result = plan.run(None)
        values = (
            result.total_count.clone(),
            result.miss_count.clone(),
            result.false_count.clone(),
            plan._noise_generator.get_state().clone(),
        )
        counters = dict(plan.telemetry.snapshot().counters)
        plan.close()
    return values, counters


def test_prach_performance_graph_preserves_one_frame_statistics() -> None:
    expected, _ = _run_prach("prepared")
    actual, counters = _run_prach("graph")
    assert all(torch.equal(left, right) for left, right in zip(expected, actual))
    assert counters["graph_capture_count"] == 1
    assert counters["graph_replay_count"] >= 1


@pytest.mark.parametrize("frames", (1, 2))
def test_prach_tdl_graph_preserves_opportunity_statistics(frames) -> None:
    # Case 5002 exercises a two-slot B4 opportunity through TDL filtering;
    # two frames require refreshed channel coefficients and absolute origins.
    expected, _ = _run_prach("prepared", frames=frames, case_id=5002)
    actual, counters = _run_prach("graph", frames=frames, case_id=5002)
    assert all(torch.equal(left, right) for left, right in zip(expected, actual))
    assert counters["graph_capture_count"] == 1
    assert counters["graph_replay_count"] >= 10 * frames


def test_prach_performance_reuses_opportunity_graph_across_frames() -> None:
    values, counters = _run_prach("graph", frames=2)
    # This PRACH configuration schedules ten opportunities per radio frame.
    assert int(values[0]) == 20
    assert counters["graph_capture_count"] == 1
    assert counters["graph_replay_count"] >= 20


def _run_pucch(backend: str, *, frames: int = 1):
    runtime = RuntimeConfig.create(
        device="cuda:0",
        fidelity="fast",
        precision="fp32",
        noise_backend="torch",
        backend=backend,
        require_graph=backend == "graph",
        graph_warmup=1,
    )
    policy = ExecutionPolicy(
        device="cuda:0",
        fidelity="fast",
        precision="fp32",
        noise_backend="torch",
        mode="graph" if backend == "graph" else "eager",
    )
    with runtime.activated():
        plan = PucchPerformancePlan(
            resolve_pucch_performance_case(
                6211, format_type=2, test_mode=4, frames=frames
            ),
            policy,
        )
        result = plan.run(None)
        values = (
            result.total,
            result.errors,
            result.false_count,
            result.nack_to_ack,
            result.missed_ack,
            result.uci_errors,
            result.timing_rmse_seconds,
            result.sinr_rmse_db,
        )
        counters = dict(plan.telemetry.snapshot().counters)
        plan.close()
    return values, counters


def test_pucch_performance_graph_preserves_one_frame_statistics() -> None:
    expected, _ = _run_pucch("prepared")
    actual, counters = _run_pucch("graph")
    assert actual[:6] == expected[:6]
    assert actual[6:] == pytest.approx(expected[6:], rel=2e-6, abs=1e-12)
    assert counters.get("pucch_performance_graph_signature_count", 0) == 0
    assert counters["graph_capture_count"] == 20


def test_pucch_performance_reuses_slot_graphs_across_frames() -> None:
    expected, _ = _run_pucch("prepared", frames=2)
    values, counters = _run_pucch("graph", frames=2)
    assert values[:6] == expected[:6]
    assert values[6:] == pytest.approx(expected[6:], rel=2e-6, abs=1e-12)
    assert values[0] == 200
    assert counters["pucch_performance_graph_signature_count"] == 20
    assert counters["graph_capture_count"] == 20
    assert counters["graph_replay_count"] >= 40


def _run_srs(backend: str, *, frames: int = 1):
    runtime = RuntimeConfig.create(
        device="cuda:0",
        fidelity="fast",
        precision="fp32",
        noise_backend="torch",
        backend=backend,
        require_graph=backend == "graph",
        graph_warmup=1,
    )
    policy = ExecutionPolicy(
        device="cuda:0",
        fidelity="fast",
        precision="fp32",
        noise_backend="torch",
        mode="graph" if backend == "graph" else "eager",
    )
    with runtime.activated():
        result = run_srs_performance_point(
            8001, 0.0, frames=frames, channel_type="AWGN", policy=policy
        )
    return result


def test_srs_performance_graph_preserves_multiframe_metrics() -> None:
    expected = _run_srs("prepared", frames=2)
    actual = _run_srs("graph", frames=2)
    assert actual.detected == expected.detected
    assert (
        actual.snr_error_db,
        actual.timing_error_microseconds,
        actual.hest_error_db,
    ) == pytest.approx(
        (
            expected.snr_error_db,
            expected.timing_error_microseconds,
            expected.hest_error_db,
        ),
        rel=3e-5,
        abs=1e-7,
    )

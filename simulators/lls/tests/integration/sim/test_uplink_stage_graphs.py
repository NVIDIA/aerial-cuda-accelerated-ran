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

"""Accepted representative uplink stage-graph parity gates."""

from __future__ import annotations

import pytest
import torch

from aerial_lls.bfw import BfwCasePlan
from aerial_lls.bfw import resolve_gentv_case as resolve_bfw
from aerial_lls.prach import PrachCasePlan
from aerial_lls.prach import resolve_gentv_case as resolve_prach
from aerial_lls.pucch import PucchCasePlan
from aerial_lls.pucch import resolve_gentv_case as resolve_pucch
from aerial_lls.pusch import PuschCaseConfig, performance_manifest
from aerial_lls.pusch.performance_config import (
    mmimo_performance_config,
    performance_case_config,
)
from aerial_lls.pusch.plan import PuschTxPlan
from aerial_lls.pusch.workflow import PuschCasePlan
from aerial_lls.runtime import ExecutionPolicy, ThreefryStream
from aerial_lls.runtime.numerical_policy import RuntimeConfig
from aerial_lls.sim.slots.pusch_mmimo import PuschMmimoPerformancePlan
from aerial_lls.srs import SrsCasePlan
from aerial_lls.srs import resolve_gentv_case as resolve_srs
from aerial_lls.srs.receiver_tables import derive_srs_receiver_tables

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable"),
]


def _policy(mode: str) -> ExecutionPolicy:
    return ExecutionPolicy(
        device="cuda:0",
        fidelity="exact",
        precision="fp64",
        mode=mode,
        noise_backend="threefry",
    )


def _runtime(backend: str):
    return RuntimeConfig.create(
        device="cuda:0",
        fidelity="exact",
        precision="fp64",
        noise_backend="threefry",
        backend=backend,
        require_graph=backend == "graph",
    ).activated()


def test_pusch_7001_tx_graph_is_exact_for_dynamic_payload() -> None:
    config = PuschCaseConfig.from_semantic_manifest(performance_manifest(7001))
    stream = ThreefryStream(config.channel.rng_seed, device="cuda:0")
    stream.seek(config.channel.payload_rng_offset)
    payload = stream.payload_bits(config.coding.transport_block_size)
    with _runtime("prepared"):
        eager = PuschTxPlan(config, _policy("eager")).run(payload)
    with _runtime("graph"):
        plan = PuschTxPlan(config, _policy("graph"))
        graph = plan.run(payload)
        graph_grid = graph.resource_grid.clone()
        changed = payload.clone()
        changed[:256].bitwise_xor_(1)
        changed_graph = plan.run(changed).resource_grid.clone()
    with _runtime("prepared"):
        changed_eager = PuschTxPlan(config, _policy("eager")).run(changed).resource_grid
    assert torch.equal(graph_grid, eager.resource_grid)
    assert torch.equal(changed_graph, changed_eager)
    assert plan.telemetry.snapshot().counters["graph_capture_count"] == 1


@pytest.mark.parametrize(
    ("resolver", "plan_type", "case_id", "projection"),
    (
        (
            resolve_pucch,
            PucchCasePlan,
            6001,
            lambda result: result.detections[0].sequence1,
        ),
        (
            resolve_pucch,
            PucchCasePlan,
            6101,
            lambda result: result.detections[0].sequence1,
        ),
        (
            resolve_pucch,
            PucchCasePlan,
            6201,
            lambda result: result.detections[0].sequence1,
        ),
        (
            resolve_pucch,
            PucchCasePlan,
            6301,
            lambda result: result.detections[0].sequence1,
        ),
        (
            resolve_srs,
            SrsCasePlan,
            8001,
            lambda result: result.detections[0].channel_estimate,
        ),
        (resolve_bfw, BfwCasePlan, 9000, lambda result: result.groups[0].weights),
        (
            resolve_prach,
            PrachCasePlan,
            5001,
            lambda result: result.occasions[0].detection.zone_maximum,
        ),
    ),
)
def test_uplink_stage_graph_matches_prepared(
    resolver, plan_type, case_id: int, projection
) -> None:
    config = resolver(case_id)
    with _runtime("prepared"):
        expected = projection(plan_type(config, _policy("eager")).run(None)).clone()
    with _runtime("graph"):
        plan = plan_type(config, _policy("graph"))
        actual = projection(plan.run(None)).clone()
    assert torch.equal(actual, expected)


def _clear_srs_receiver_tensor_cache() -> None:
    table = derive_srs_receiver_tables()
    if hasattr(table, "_lls_tensor_cache"):
        delattr(table, "_lls_tensor_cache")


def _srs_cyclic_shift_stats(result) -> tuple[torch.Tensor, ...]:
    output = result.cuphy_outputs[0]
    return tuple(
        getattr(output, name).clone()
        for name in (
            "widebandCsCorrUse",
            "widebandCsCorrNotUse",
            "widebandCsCorrRatioDb",
        )
    )


@pytest.mark.parametrize("backend", ("prepared", "graph"))
def test_srs_cyclic_shift_weights_are_isolated_between_cases(
    backend: str,
) -> None:
    """TC8051 (CS1) must not poison TC8201's shared-table CS0 weights."""

    _clear_srs_receiver_tensor_cache()
    with _runtime("prepared"):
        expected_plan = SrsCasePlan(resolve_srs(8201), _policy("eager"))
        expected = _srs_cyclic_shift_stats(expected_plan.run(None))
        expected_plan.close()

    _clear_srs_receiver_tensor_cache()
    mode = "graph" if backend == "graph" else "eager"
    with _runtime(backend):
        poison_plan = SrsCasePlan(resolve_srs(8051), _policy(mode))
        poison_plan.run(None)
        poison_plan.close()
        actual_plan = SrsCasePlan(resolve_srs(8201), _policy(mode))
        actual = _srs_cyclic_shift_stats(actual_plan.run(None))
        actual_plan.close()

    assert all(
        torch.equal(expected_value, actual_value)
        for expected_value, actual_value in zip(expected, actual, strict=True)
    )


def test_pusch_7001_full_rx_graph_is_bit_exact() -> None:
    config = performance_case_config(7001, frame_count=1)
    with _runtime("prepared"):
        expected = PuschCasePlan(config, _policy("eager")).run(None)
        expected_llrs = expected.receiver.soft_demapper.sequence.clone()
        expected_bits = expected.receiver.decoded_transport_block.clone()
        expected_error = expected.receiver.transport_block_error.clone()
    with _runtime("graph"):
        plan = PuschCasePlan(config, _policy("graph"))
        actual = plan.run(None)
        actual_llrs = actual.receiver.soft_demapper.sequence.clone()
        actual_bits = actual.receiver.decoded_transport_block.clone()
        actual_error = actual.receiver.transport_block_error.clone()
    assert torch.equal(actual_llrs, expected_llrs)
    assert torch.equal(actual_bits, expected_bits)
    assert torch.equal(actual_error, expected_error)
    assert plan.telemetry.snapshot().counters["graph_capture_count"] == 2


def _run_mmimo_tx_harq_sequence(backend: str):
    config = mmimo_performance_config(7702).pusch[0]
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
    stream = ThreefryStream(config.channel.rng_seed, device="cuda:0")
    payload = stream.payload_bits(config.coding.transport_block_size)
    outputs = []
    with runtime.activated():
        plan = PuschCasePlan(config, policy)
        plan.prepare()
        for slot, redundancy_version in ((0, 0), (1, 2), (2, 3), (3, 1), (0, 0)):
            plan.configure_slot(slot)
            plan.configure_redundancy_version(redundancy_version)
            transmit = plan.transmit_payload(payload).transmit
            outputs.append(
                (
                    transmit.resource_grid.clone(),
                    transmit.trace["rate_matched_bits"].clone(),
                )
            )
        counters = dict(plan.telemetry.snapshot().counters)
    return tuple(outputs), counters


def test_pusch_mmimo_tx_graph_tracks_slot_and_harq_rv() -> None:
    expected, _ = _run_mmimo_tx_harq_sequence("prepared")
    actual, counters = _run_mmimo_tx_harq_sequence("graph")
    assert all(
        torch.equal(expected_value, actual_value)
        for expected_slot, actual_slot in zip(expected, actual, strict=True)
        for expected_value, actual_value in zip(expected_slot, actual_slot, strict=True)
    )
    assert counters["graph_capture_count"] == 5
    assert counters["graph_replay_count"] == 5


def _run_pusch_mmimo_performance(backend: str) -> tuple[int, int]:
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
        plan = PuschMmimoPerformancePlan(
            mmimo_performance_config(7702, frame_count=2), policy
        )
        execution = plan.run()
        result = execution.metrics
        values = (
            int(result.code_block_errors.item()),
            int(result.transport_block_errors.item()),
        )
        plan.close()
    return values


def test_pusch_mmimo_multiframe_graph_preserves_retained_srs_and_harq() -> None:
    graph = _run_pusch_mmimo_performance("graph")
    prepared = _run_pusch_mmimo_performance("prepared")
    assert graph == prepared


def test_auto_promotes_accepted_pusch_signature_to_graph() -> None:
    config = PuschCaseConfig.from_semantic_manifest(performance_manifest(7001))
    stream = ThreefryStream(config.channel.rng_seed, device="cuda:0")
    stream.seek(config.channel.payload_rng_offset)
    payload = stream.payload_bits(config.coding.transport_block_size)
    with _runtime("auto"):
        plan = PuschTxPlan(config, _policy("auto"))
        plan.run(payload)
    counters = plan.telemetry.snapshot().counters
    assert counters["graph_capture_count"] == 1
    assert counters["backend_auto_graph_count"] == 1

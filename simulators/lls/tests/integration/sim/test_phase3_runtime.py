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

"""Phase-3 signature, arena, batch, backend, cache, and lifetime gates."""

from __future__ import annotations

import pytest
import torch

from aerial_lls.runtime import (
    BatchLayout,
    BatchSpec,
    DeviceRuntime,
    EntityIds,
    ExecutionPlanCache,
    ExecutionPolicy,
    ExecutionSignature,
    GraphCapabilityError,
    PlanSignature,
    PreparedPlan,
    RuntimeTelemetry,
    SignatureCapability,
    SignatureCapabilityRegistry,
    SlotExecutionPlan,
    SweepPlan,
)
from aerial_lls.sim.control.dependency_graph import uplink_dependency_graph


class _DoubleBufferPlan(PreparedPlan[int, torch.Tensor]):
    def _prepare(self) -> None:
        self.arena.reserve_double_buffer("result", (1,), dtype=torch.int64)

    def _run(self, value: int) -> torch.Tensor:
        target = self.arena.result_buffer("result", self.result_generation)
        target.fill_(value)
        return target


def _signature(*, layout: BatchLayout | None = None) -> ExecutionSignature:
    policy = ExecutionPolicy()
    plan = PlanSignature.create("phase3-test", {"shape": 4}, policy)
    return ExecutionSignature.create(plan, device="cpu", batch_layout=layout)


def test_batch_layout_and_sweep_preserve_serial_lane_order() -> None:
    spec = BatchSpec.from_mapping({"snr_db": (-1.0, 0.0), "seed": (7, 9)})
    layout = BatchLayout.expand(spec)
    assert layout.axes.shape == (2, 2)
    assert [lane.coordinates for lane in layout.lanes] == [
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 1),
    ]
    sweep = SweepPlan(spec, lambda lane: (lane.value("snr_db"), lane.value("seed")))
    result = sweep.run()
    assert result.values == ((-1.0, 7), (-1.0, 9), (0.0, 7), (0.0, 9))


def test_execution_signature_covers_batch_rng_stream_and_trace_contracts() -> None:
    base = _signature()
    changed = ExecutionSignature.create(
        base.plan,
        device="cpu",
        batch_layout=BatchLayout.expand(BatchSpec.from_mapping({"snr": (0, 1)})),
        stream_assignment=(("tx", "ue-0"),),
        rng_schedule=("payload", "noise"),
        trace_storage=("grid",),
    )
    assert base.cache_key != changed.cache_key


def test_signature_capability_registry_fails_closed() -> None:
    signature = _signature()
    registry = SignatureCapabilityRegistry()
    with pytest.raises(RuntimeError, match="no accepted capability"):
        registry.require(signature)
    registry.register(
        SignatureCapability(
            signature,
            graph_rejection_reason="CPU reference signature is eager-only",
            evidence=("tests/integration/sim/test_phase3_runtime.py",),
        )
    )
    assert registry.require(signature).executor == "eager"
    with pytest.raises(RuntimeError, match="graph capability"):
        registry.require(signature, backend="graph")


def test_auto_backend_promotes_only_registered_graph_signatures() -> None:
    signature = _signature()
    registry = SignatureCapabilityRegistry()
    decision = registry.select(signature, requested="auto")
    assert decision.selected == "eager"
    assert decision.reason == "unregistered signature is fail-closed"
    with pytest.raises(RuntimeError, match="no registered qualification"):
        registry.select(signature, requested="graph")
    registry.register(
        SignatureCapability(
            signature,
            executor="graph",
            graph_supported=True,
            level="graph_slot",
            evidence=("forced-graph slot parity",),
        )
    )
    promoted = registry.select(signature, requested="auto")
    assert promoted.selected == "graph"
    assert promoted.capability is not None


def test_device_runtime_uses_registry_for_auto_plan_construction() -> None:
    runtime = DeviceRuntime(ExecutionPolicy())
    signature = _signature()
    plan, decision = runtime.qualified_execution_plan(
        signature, lambda value: value + 1, requested="auto"
    )
    assert decision.selected == "eager"
    assert torch.equal(
        plan.execute(torch.tensor([1]), backend=decision.selected),
        torch.tensor([2]),
    )
    runtime.close()


def test_auto_backend_reports_eager_and_forced_graph_fails_closed() -> None:
    plan = SlotExecutionPlan(_signature(), lambda tree: tree + 1, graph_enabled=False)
    assert torch.equal(
        plan.execute(torch.tensor([1]), backend="auto"), torch.tensor([2])
    )
    assert plan.last_decision is not None
    assert plan.last_decision.selected == "eager"
    with pytest.raises(GraphCapabilityError, match="forced graph backend"):
        plan.execute(torch.tensor([1]), backend="graph")


def test_optimized_candidate_validation_failure_restores_state() -> None:
    plan = SlotExecutionPlan(_signature(), lambda tree: tree + 1, graph_enabled=False)
    state = {"clock": 3, "rng": 17, "results": []}
    original = {"clock": 3, "rng": 17, "results": []}

    def restore(snapshot):
        state.clear()
        state.update(snapshot)

    with pytest.raises(RuntimeError, match="reject candidate"):
        plan.execute_candidate(
            torch.tensor([1]),
            snapshot=lambda: {
                "clock": state["clock"],
                "rng": state["rng"],
                "results": list(state["results"]),
            },
            restore=restore,
            validate=lambda _result: (_ for _ in ()).throw(
                RuntimeError("reject candidate")
            ),
            commit=lambda result: state["results"].append(result),
        )
    assert state == original


def test_execution_plan_cache_is_bounded_and_closes_evictions() -> None:
    telemetry = RuntimeTelemetry()
    cache = ExecutionPlanCache(max_entries=1, telemetry=telemetry)
    first_signature = _signature()
    second_plan_signature = PlanSignature.create(
        "phase3-test-2", {"shape": 4}, ExecutionPolicy()
    )
    second_signature = ExecutionSignature.create(second_plan_signature, device="cpu")
    first = cache.resolve(
        first_signature,
        lambda: SlotExecutionPlan(
            first_signature, lambda tree: tree, graph_enabled=False
        ),
    )
    cache.resolve(
        second_signature,
        lambda: SlotExecutionPlan(
            second_signature, lambda tree: tree, graph_enabled=False
        ),
    )
    with pytest.raises(RuntimeError, match="closed"):
        first.execute(torch.tensor([1]))
    assert len(cache) == 1
    assert telemetry.snapshot().counters["cache_eviction_count"] == 1


def test_tensor_arena_double_buffer_extends_view_by_one_run() -> None:
    plan = _DoubleBufferPlan(ExecutionPolicy())
    first = plan.run(1)
    lease = plan.lease_result(retain_next_run=True)
    first_pointer = first.data_ptr()
    second = plan.run(2)
    assert lease.valid
    assert second.data_ptr() != first_pointer
    plan.run(3)
    assert not lease.valid
    assert plan.arena.sealed
    assert plan.arena.allocated_bytes == 16
    with plan.arena.allocation_census():
        plan.arena.tensor("result.0").add_(1)
    assert plan.telemetry.snapshot().counters["arena_allocation_census_count"] == 1


def test_dependency_graph_derives_deterministic_multistream_levels() -> None:
    graph = uplink_dependency_graph(
        "pusch",
        (
            EntityIds(ue_id="ue-0", radio_link_id="link-0"),
            EntityIds(ue_id="ue-1", radio_link_id="link-1"),
        ),
    )
    levels = graph.dependency_levels()
    assert tuple(node.operation for node in levels[0]) == ("transmit", "transmit")
    assignment = graph.stream_assignment(max_streams=2)
    assert assignment[0][1] == "slot-0"
    assert assignment[1][1] == "slot-1"


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_graph_backend_matches_eager_and_reuses_stable_output() -> None:
    device = torch.device("cuda:0")
    policy = ExecutionPolicy(device="cuda:0", fidelity="fast", precision="fp32")
    signature = ExecutionSignature.create(
        PlanSignature.create("phase3-graph", {"shape": 1024}, policy),
        device=device,
    )
    plan = SlotExecutionPlan(
        signature,
        lambda tree: torch.sin(tree) * 2.0 + 1.0,
        graph_enabled=True,
        warmup=1,
    )
    values = torch.linspace(-1, 1, 1024, device=device)
    eager = plan.execute(values, backend="eager").clone()
    graph = plan.execute(values, backend="graph")
    torch.testing.assert_close(graph, eager)
    pointer = graph.data_ptr()
    replay = plan.execute(values + 1, backend="auto")
    torch.testing.assert_close(replay, torch.sin(values + 1) * 2.0 + 1.0)
    assert replay.data_ptr() == pointer
    plan.reset()
    assert not plan.graph_captured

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

"""Cross-channel contracts delivered by optimization phases 0 through 8."""

from __future__ import annotations

import time
from dataclasses import dataclass

import pytest
import torch

from aerial_lls.runtime import (
    BatchLayout,
    ChannelOptimizationLevel,
    DeviceContext,
    ExecutionPolicy,
    ExecutionSignature,
    GraphInputArena,
    NumericalStage,
    NumericalTracePack,
    PersistentTensorState,
    PlanSignature,
    PreparedPlan,
    RuntimeTelemetry,
    SignatureCapability,
    SlotExecutionPlan,
    StageGraphPlan,
    channel_optimization_profile,
    channel_optimization_profiles,
    execute_gentv_source,
    request_artifact,
)
from aerial_lls.runtime.gentv import WorkflowGentvExecutionSource
from aerial_lls.runtime.numerical_policy import active_optimization_backend


def _signature() -> ExecutionSignature:
    policy = ExecutionPolicy()
    return ExecutionSignature.create(
        PlanSignature.create("phase-0-8", {"shape": (4,)}, policy),
        device="cpu",
        batch_layout=BatchLayout.serial(),
    )


def test_phase_profiles_cover_every_single_and_mixed_channel() -> None:
    profiles = channel_optimization_profiles()
    assert {value.channel for value in profiles} == {
        "ssb",
        "pdcch",
        "csirs",
        "pdsch",
        "pusch",
        "pucch",
        "prach",
        "srs",
        "bfw",
        "dl_rx",
        "ul_rx",
        "dlmix",
        "ulmix",
    }
    assert channel_optimization_profile("prach").phase == 5
    assert channel_optimization_profile("ulmix").planes == (
        "resource_grid",
        "prach_grid",
        "time_waveform",
    )
    assert ChannelOptimizationLevel.GRAPH_STAGE.value == "graph_stage"


def test_phase_zero_telemetry_reports_latency_percentiles() -> None:
    telemetry = RuntimeTelemetry()
    for value in (0.004, 0.001, 0.003, 0.002):
        telemetry.add_sample("slot", value)
    snapshot = telemetry.snapshot()
    assert snapshot.percentiles("slot") == {"p50": 0.002, "p95": 0.004, "p99": 0.004}


def test_persistent_channel_state_rolls_back_without_pointer_changes() -> None:
    counter = torch.tensor([3, 7], dtype=torch.int64)
    phase = torch.tensor(0.25, dtype=torch.float64)
    state = PersistentTensorState({"counter": counter, "cfo_phase": phase})
    pointers = tuple(state.tensor(name).data_ptr() for name in state.names)
    snapshot = state.snapshot()
    counter.add_(10)
    phase.fill_(1.5)
    state.restore(snapshot)
    assert counter.tolist() == [3, 7]
    assert phase.item() == 0.25
    assert tuple(state.tensor(name).data_ptr() for name in state.names) == pointers
    state.commit()
    assert state.generation == 1


def test_stage_graph_plan_keeps_orchestration_outside_tensor_stages() -> None:
    context = DeviceContext.create(ExecutionPolicy())
    plan = StageGraphPlan(
        _signature(),
        (
            NumericalStage("tx", lambda value: value + 2),
            NumericalStage("rx", lambda value: value * 3),
        ),
        context,
        graph_enabled=False,
    )
    assert torch.equal(plan.run(torch.tensor([1]), backend="eager"), torch.tensor([9]))
    counters = plan.telemetry.snapshot().counters
    assert counters["stage.tx.count"] == 1
    assert counters["stage.rx.count"] == 1


def test_capability_levels_distinguish_prepared_stage_and_slot_graphs() -> None:
    signature = _signature()
    eager = SignatureCapability(
        signature,
        graph_rejection_reason="dynamic authored PDU count",
        level="prepared_eager",
    )
    graph = SignatureCapability(
        signature,
        executor="graph",
        graph_supported=True,
        level="graph_slot",
    )
    assert eager.level == "prepared_eager"
    assert graph.level == "graph_slot"


@dataclass(frozen=True)
class _Accepted:
    grid: torch.Tensor


@dataclass(frozen=True)
class _Execution:
    accepted: _Accepted


def test_gentv_source_returns_device_trace_and_deferred_artifacts() -> None:
    def execute() -> _Execution:
        request_artifact("h5", "slot-0")
        return _Execution(_Accepted(torch.arange(4)))

    accepted = execute_gentv_source(WorkflowGentvExecutionSource(91, execute))
    assert isinstance(accepted.trace_pack, NumericalTracePack)
    assert not accepted.trace_pack.is_materialized
    assert "execution.accepted.grid" in accepted.trace_pack.tensors
    assert accepted.trace_pack.is_materialized
    assert accepted.trace_pack.deferred_artifacts[0].kind == "h5"
    snapshot = accepted.trace_pack.host_snapshot(("execution.accepted.grid",))
    assert torch.equal(snapshot["execution.accepted.grid"], torch.arange(4))


def test_gentv_trace_pack_creation_does_not_scan_large_scalar_payloads() -> None:
    execution = _Execution(_Accepted(torch.arange(4)))
    large_scalar_payload = [7] * 1_000_000

    @dataclass(frozen=True)
    class LargeExecution:
        accepted: _Accepted
        compatibility_payload: list[int]

    started = time.perf_counter()
    trace = NumericalTracePack.from_execution(
        92, LargeExecution(execution.accepted, large_scalar_payload)
    )
    elapsed = time.perf_counter() - started

    assert elapsed < 0.05
    assert not trace.is_materialized


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_graph_input_arena_owns_stable_gpu_and_pinned_cpu_pointers() -> None:
    policy = ExecutionPolicy(device="cuda:0", fidelity="fast", precision="fp32")
    context = DeviceContext.create(policy)
    arena = GraphInputArena(context)
    gpu = arena.reserve("gpu", (4,), torch.float32)
    cpu = arena.reserve("cpu", (4,), torch.float32, cpu_producer=True)
    arena.seal()
    gpu_pointer = gpu.device_value.data_ptr()
    cpu_pointer = cpu.source.data_ptr()
    gpu.load(torch.ones(4, device=context.device))
    cpu.load(torch.full((4,), 2.0))
    with context.activate():
        cpu.stage()
    context.synchronize()
    assert gpu.device_value.data_ptr() == gpu_pointer
    assert cpu.source.data_ptr() == cpu_pointer
    torch.testing.assert_close(cpu.device_value.cpu(), torch.full((4,), 2.0))


class _ExplicitCapturePlan(PreparedPlan[torch.Tensor, torch.Tensor]):
    def __init__(self) -> None:
        policy = ExecutionPolicy(
            device="cuda:0", fidelity="fast", precision="fp32", mode="graph"
        )
        super().__init__(
            policy, context=DeviceContext.create(policy, create_stream=True)
        )
        self._execution: SlotExecutionPlan[torch.Tensor] | None = None
        self._counter: torch.Tensor | None = None

    @property
    def graph_supported(self) -> bool:
        return True

    def _prepare(self) -> None:
        self._counter = self.workspace.reserve("counter", (), dtype=torch.float32)
        signature = ExecutionSignature.create(
            PlanSignature.create("explicit-capture", {"shape": (4,)}, self.policy),
            device=self.context.device,
        )

        def execute(values):
            assert self._counter is not None
            return values["value"] * 2 + self._counter

        self._execution = SlotExecutionPlan(
            signature,
            execute,
            graph_enabled=True,
            telemetry=self.telemetry,
            warmup=1,
            stream=self.context.stream,
        )

    def _run(self, inputs: torch.Tensor) -> torch.Tensor:
        assert self._counter is not None and self._execution is not None
        self._counter.add_(1)
        backend = active_optimization_backend()
        return self._execution.execute(
            {"value": inputs},
            backend="graph" if backend in ("graph", "auto") else "eager",
        )

    def _snapshot_runtime_state(self) -> object:
        assert self._counter is not None
        return self._counter.clone()

    def _restore_runtime_state(self, snapshot: object) -> None:
        assert self._counter is not None and isinstance(snapshot, torch.Tensor)
        self._counter.copy_(snapshot)

    def _reset(self) -> None:
        if self._execution is not None:
            self._execution.reset()
        self._execution = None
        self._counter = None


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_explicit_pre_capture_is_transactional_and_reuses_one_graph() -> None:
    plan = _ExplicitCapturePlan()
    value = torch.arange(4, dtype=torch.float32, device="cuda:0")
    first = plan.pre_capture(value, warmup_iterations=2)
    assert first.warmup_iterations == 2
    assert first.capture_count == 1
    assert not first.capture_reused
    assert plan._counter is not None and plan._counter.item() == 0
    second = plan.capture(value)
    assert second.capture_count == 0
    assert second.capture_reused
    assert plan.telemetry.snapshot().counters["graph_capture_count"] == 1

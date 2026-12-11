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

"""Contract coverage for policy, batch, workspace, registry, and results."""

from __future__ import annotations

import pytest
import torch

from aerial_lls.runtime import (
    BatchAxes,
    DeviceBackendCapabilities,
    DeviceContext,
    ExecutionPolicy,
    ExecutionResult,
    PreparedPlan,
    RuntimeTelemetry,
    ScenarioKey,
    ScenarioRegistry,
    TensorWorkspace,
    resolve_execution_device,
)
from aerial_lls.runtime.channel_graph_cache import (
    active_channel_graph_telemetry_snapshot,
)
from aerial_lls.runtime.numerical_policy import RuntimeConfig


class _LeasePlan(PreparedPlan[bool, torch.Tensor]):
    def _prepare(self) -> None:
        self.workspace.reserve("result", (1,), dtype=torch.int64)

    def _run(self, fail: bool) -> torch.Tensor:
        result = self.workspace.tensor("result")
        result.add_(1)
        if fail:
            raise RuntimeError("candidate failed")
        return result


def test_execution_policy_has_stable_dtype_and_fingerprint() -> None:
    policy = ExecutionPolicy(device="cpu", fidelity="exact", precision="fp64")
    assert policy.real_dtype is torch.float64
    assert policy.complex_dtype is torch.complex128
    assert policy.resolved_noise_backend == "threefry"
    assert policy.fingerprint == (
        "cpu",
        "exact",
        "fp64",
        "auto",
        "auto",
        1,
        "registered",
        "auto",
        "stage",
        3,
        1024,
        False,
        False,
    )

    fast = ExecutionPolicy(
        device="cpu", fidelity="fast", precision="fp32", noise_backend="auto"
    )
    assert fast.real_dtype is torch.float32
    assert fast.complex_dtype is torch.complex64
    assert fast.resolved_noise_backend == "torch"


def test_cuda_graph_policy_rejects_cpu_device() -> None:
    with pytest.raises(ValueError, match="requires a CUDA device"):
        ExecutionPolicy(device="cpu", mode="cuda_graph")


def test_cpu_backend_capabilities_are_synchronous() -> None:
    capabilities = DeviceBackendCapabilities.for_device("cpu")
    assert capabilities.device == torch.device("cpu")
    assert not capabilities.asynchronous
    assert not capabilities.streams
    assert not capabilities.graphs
    assert not capabilities.device_timing


def test_explicit_cpu_selection_does_not_probe_cuda(monkeypatch) -> None:
    def unexpected_probe() -> bool:
        raise AssertionError("explicit CPU selection probed CUDA")

    monkeypatch.setattr(torch.cuda, "is_available", unexpected_probe)
    assert resolve_execution_device("cpu") == torch.device("cpu")


def test_auto_device_falls_back_to_cpu(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_execution_device("auto") == torch.device("cpu")
    assert ExecutionPolicy(device="auto").device == "cpu"


def test_runtime_plan_cache_budget_is_positive_and_inherited() -> None:
    runtime = RuntimeConfig.create(
        device="cpu", require_available=False, plan_cache_mib=64
    )
    with runtime.activated():
        nested = RuntimeConfig.create(device="cpu", require_available=False)
    assert nested.plan_cache_mib == 64
    with pytest.raises(ValueError, match="cache size must be positive"):
        RuntimeConfig.create(device="cpu", require_available=False, plan_cache_mib=0)


def test_batch_axes_preserve_names_order_and_cardinality() -> None:
    axes = BatchAxes.from_mapping({"frame": 3, "snr": 5})
    assert axes.names == ("frame", "snr")
    assert axes.shape == (3, 5)
    assert axes.numel == 15
    assert axes.size("snr") == 5
    assert axes.index("frame") == 0
    assert axes.to_dict() == {"frame": 3, "snr": 5}


@pytest.mark.parametrize(
    "pairs, message",
    [
        ((("", 1),), "must not be empty"),
        ((("frame", 0),), "positive size"),
        ((("frame", 1), ("frame", 2)), "duplicate"),
    ],
)
def test_batch_axes_reject_invalid_contracts(
    pairs: tuple[tuple[str, int], ...], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        BatchAxes(pairs)


def test_workspace_reuses_storage_and_rejects_hot_path_allocation() -> None:
    telemetry = RuntimeTelemetry()
    context = DeviceContext.create(ExecutionPolicy())
    workspace = TensorWorkspace(context, telemetry)
    first = workspace.reserve("output", (2, 3), zero=True)
    second = workspace.reserve("output", (2, 3), zero=False)
    assert first.data_ptr() == second.data_ptr()
    workspace.seal()
    with pytest.raises(RuntimeError, match="sealed"):
        workspace.reserve("late", (1,))
    with pytest.raises(ValueError, match="already has spec"):
        workspace.reserve("output", (3, 2))
    snapshot = telemetry.snapshot()
    assert snapshot.counters["workspace_allocation_count"] == 1
    assert snapshot.counters["workspace_allocated_bytes"] == 48


def test_failed_run_attempt_invalidates_prior_workspace_result_lease() -> None:
    plan = _LeasePlan(ExecutionPolicy())
    plan.run(False)
    lease = plan.lease_result()
    assert lease.valid
    assert lease.valid_until == "next_run_attempt_or_reset"
    with pytest.raises(RuntimeError, match="candidate failed"):
        plan.run(True)
    assert not lease.valid


def test_device_context_sync_is_explicit_and_visible() -> None:
    telemetry = RuntimeTelemetry()
    context = DeviceContext.create(ExecutionPolicy())
    context.synchronize(telemetry)
    assert "explicit_synchronization_count" not in telemetry.snapshot().counters


def test_scenario_registry_and_typed_result_share_one_boundary() -> None:
    registry: ScenarioRegistry[dict[str, int]] = ScenarioRegistry()
    key = ScenarioKey("pilot", 7201)
    registry.register(key, lambda: {"case": 7201})
    assert registry.resolve(key) == {"case": 7201}
    with pytest.raises(KeyError, match="already registered"):
        registry.register(key, lambda: {"case": 0})
    telemetry = RuntimeTelemetry().snapshot()
    result = ExecutionResult(
        scenario="pilot:7201",
        device="cpu",
        batch_axes=BatchAxes.from_mapping({"case": 1}),
        payload=registry.resolve(key),
        telemetry=telemetry,
    )
    assert result.payload["case"] == 7201


def test_runtime_scope_owns_channel_graph_telemetry() -> None:
    assert active_channel_graph_telemetry_snapshot() is None
    with RuntimeConfig.create(
        device="cpu",
        fidelity="exact",
        precision="fp64",
        noise_backend="threefry",
        require_available=False,
    ).activated():
        snapshot = active_channel_graph_telemetry_snapshot()
        assert snapshot is not None
        assert dict(snapshot.counters) == {}
    assert active_channel_graph_telemetry_snapshot() is None

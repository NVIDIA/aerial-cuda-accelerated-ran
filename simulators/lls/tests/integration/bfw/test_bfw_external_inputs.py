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

"""External BFW preparation must remove work without changing numerical state."""

from dataclasses import replace

import pytest
import torch

from aerial_lls.bfw import BfwCasePlan, resolve_gentv_case
from aerial_lls.bfw.contracts import AcceptedBfwWorkflowAdapter, BfwRequest
from aerial_lls.bfw.workflow import BfwEstimateInput, build_synthetic_estimates
from aerial_lls.runtime import DeviceRuntime, ExecutionPolicy


def _policy(device: str) -> ExecutionPolicy:
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return ExecutionPolicy(
        device=device, fidelity="exact", precision="fp64", noise_backend="threefry"
    )


@pytest.mark.parametrize("case_id", [9000, 9469, 9306])
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_external_plan_preserves_weights_and_next_rng_draw(
    case_id: int, monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    from aerial_lls.bfw import workflow

    policy = _policy(device)
    config = resolve_gentv_case(case_id)
    inputs = build_synthetic_estimates(config, policy)
    baseline = BfwCasePlan(config, policy)
    candidate = None
    try:
        expected = baseline.run(inputs)
        expected_weights = tuple(g.weights.clone() for g in expected.groups)
        expected_offset = expected.rng_final_offset.clone()
        expected_next = baseline._stream.randn(8)

        def forbidden(*_args: object) -> None:
            raise AssertionError(
                "external preparation generated unused synthetic inputs"
            )

        monkeypatch.setattr(workflow, "_synthetic_estimates", forbidden)
        candidate = BfwCasePlan(config, policy, external_estimates=True)
        actual = candidate.run(inputs)
        assert torch.equal(actual.rng_final_offset, expected_offset)
        assert torch.equal(candidate._stream.randn(8), expected_next)
        for group, weights in zip(actual.groups, expected_weights, strict=True):
            assert torch.equal(group.weights, weights)
        for value, original in zip(
            actual.channel_truth, inputs.channel_truth, strict=True
        ):
            assert torch.equal(value, original)
        candidate.reset()
        rerun = candidate.run(inputs)
        assert torch.equal(rerun.rng_final_offset, expected_offset)
    finally:
        if candidate is not None:
            candidate.close()
        baseline.close()


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_external_plan_supports_later_standalone_request(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from aerial_lls.bfw import workflow

    policy = _policy(device)
    config = resolve_gentv_case(9000)
    baseline = BfwCasePlan(config, policy)
    plan = BfwCasePlan(config, policy, external_estimates=True)
    try:
        cached = None
        for iteration in range(2):
            expected = baseline.run(None)
            actual = plan.run(None)
            assert torch.equal(actual.rng_final_offset, expected.rng_final_offset)
            for group, original in zip(actual.groups, expected.groups, strict=True):
                assert torch.equal(group.weights, original.weights)
            assert torch.equal(plan._stream.randn(8), baseline._stream.randn(8))
            assert plan._synthetic is not None
            if iteration == 0:
                cached = plan._synthetic

                def forbidden(*_args: object) -> None:
                    raise AssertionError("standalone fallback was regenerated")

                monkeypatch.setattr(workflow, "build_synthetic_estimates", forbidden)
            else:
                assert plan._synthetic is cached
        plan.reset()
        assert plan._synthetic is None
    finally:
        plan.close()
        baseline.close()


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("external_first", [True, False])
@pytest.mark.parametrize("backend", ["original", "graph"])
def test_adapter_reuses_one_signature_for_external_and_standalone_requests(
    device: str,
    external_first: bool,
    backend: str,
) -> None:
    if backend == "graph" and device == "cpu":
        pytest.skip("CUDA graph requires CUDA")
    policy = replace(
        _policy(device),
        optimization_backend=backend,
        mode="eager" if backend == "original" else "graph",
    )
    config = resolve_gentv_case(9000)
    synthetic = build_synthetic_estimates(config, policy)
    # Vary antenna gains so normalization cannot erase the input difference.
    inputs = BfwEstimateInput(
        tuple(
            value
            * torch.linspace(
                0.3, 1.7, value.shape[1], dtype=value.real.dtype, device=device
            )[None, :, None]
            for value in synthetic.buffers
        ),
        synthetic.channel_truth,
    )
    reference = BfwCasePlan(config, policy)
    runtime = DeviceRuntime(policy)
    try:
        expected = {}
        for name, estimates in (("external", inputs), ("standalone", None)):
            result = reference.run(estimates)
            expected[name] = tuple(group.weights.clone() for group in result.groups)
        assert any(
            not torch.equal(left, right)
            for left, right in zip(
                expected["external"], expected["standalone"], strict=True
            )
        )
        adapter = AcceptedBfwWorkflowAdapter(runtime, config)
        requests = {
            "external": BfwRequest(config, inputs),
            "standalone": BfwRequest(config),
        }
        order = (
            ("external", "standalone") if external_first else ("standalone", "external")
        )
        prepared = {name: adapter.prepare(requests[name]) for name in order}
        external = prepared["external"]
        standalone = prepared["standalone"]
        assert external.plan is standalone.plan
        assert external.signature == standalone.signature == adapter.signature
        if external_first:
            assert external.plan._synthetic is None
        for name in (*order, *order):
            result = adapter.apply(prepared[name])
            for group, weights in zip(result.groups, expected[name], strict=True):
                assert torch.equal(group.weights, weights)
            assert torch.equal(result.rng_final_offset, reference._stream.offset)
        assert standalone.plan._synthetic is not None
        registered = runtime.resources.records
        cached = standalone.plan._synthetic
        adapter.apply(standalone)
        assert standalone.plan._synthetic is cached
        assert runtime.resources.records == registered
    finally:
        runtime.close()
        reference.close()


def test_fallback_cache_is_accounted_and_rejected_without_leaking() -> None:
    policy = _policy("cpu")
    config = resolve_gentv_case(9000)
    inputs = build_synthetic_estimates(config, policy)
    runtime = DeviceRuntime(policy)
    try:
        adapter = AcceptedBfwWorkflowAdapter(runtime, config)
        external = adapter.prepare(BfwRequest(config, inputs))
        standalone = adapter.prepare(BfwRequest(config))
        registered = runtime.resources.records
        resident = runtime.resources.total_bytes
        budget = runtime.resources.max_bytes
        runtime.resources.max_bytes = resident
        runtime.resources.seal()
        with pytest.raises(MemoryError, match="budget"):
            adapter.apply(standalone)
        assert external.plan._synthetic is None
        assert runtime.resources.records == registered
        runtime.resources.max_bytes = budget
        adapter.apply(standalone)
        assert standalone.plan._synthetic is not None
        assert runtime.resources.total_bytes > resident
    finally:
        runtime.close()


def test_fallback_cache_does_not_charge_unrelated_runtime_resources() -> None:
    policy = _policy("cpu")
    config = resolve_gentv_case(9000)
    inputs = build_synthetic_estimates(config, policy)
    runtime = DeviceRuntime(policy)
    try:
        adapter = AcceptedBfwWorkflowAdapter(runtime, config)
        adapter.prepare(BfwRequest(config, inputs))
        standalone = adapter.prepare(BfwRequest(config))
        # The unrelated 32 MiB table must not consume the fallback's 8 MiB allowance.
        runtime.resources.own(
            "unrelated-table",
            torch.zeros(8 * 1024 * 1024),
            kind="device-table",
            family="test",
        )
        resident = runtime.resources.total_bytes
        runtime.resources.max_bytes = resident + 8 * 1024 * 1024
        runtime.resources.seal()
        result = adapter.apply(standalone)
        assert standalone.plan._synthetic is not None
        assert all(torch.isfinite(group.weights).all() for group in result.groups)
        assert resident < runtime.resources.total_bytes <= runtime.resources.max_bytes
    finally:
        runtime.close()

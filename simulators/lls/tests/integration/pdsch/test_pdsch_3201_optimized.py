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

"""Case-3201 prepared eager and CUDA-graph execution contracts."""

from __future__ import annotations

import pytest
import torch

from aerial_lls.pdsch.workflow import PdschCasePlan, PdschTxPlan
from aerial_lls.runtime import ExecutionPolicy
from aerial_lls.runtime.numerical_policy import RuntimeConfig


def _policy(mode: str) -> ExecutionPolicy:
    return ExecutionPolicy(
        device="cuda:0",
        fidelity="exact",
        precision="fp64",
        mode=mode,
        noise_backend="threefry",
    )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("case_id", (3201, 3202, 3301, 3401))
def test_single_pdu_pdsch_eager_and_graph_are_exact(case_id: int) -> None:
    eager = PdschTxPlan(case_id, _policy("eager"))
    graph = PdschTxPlan(case_id, _policy("graph"))
    with torch.inference_mode():
        eager_default = eager.run(None)
        graph_default = graph.run(None)
        assert torch.equal(graph_default.resource_grid, eager_default.resource_grid)

        changed = eager_default.payloads[0].clone()
        changed[:256].bitwise_xor_(1)
        eager_changed = eager.run_grid(changed).clone()
        graph_changed = graph.run_grid(changed).clone()
        assert torch.equal(graph_changed, eager_changed)

        eager_waveform = eager.run_waveform(changed).clone()
        graph_waveform = graph.run_waveform(changed).clone()
        assert torch.equal(graph_waveform, eager_waveform)

        restored = graph.run_grid(eager_default.payloads[0])
        assert torch.equal(restored, eager_default.resource_grid)

    counters = graph.telemetry.snapshot().counters
    assert counters["graph_capture_count"] == 2
    assert counters.get("graph_fallback_count", 0) == 0


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_pdsch_3201_graph_replay_memory_is_stable_and_resettable() -> None:
    plan = PdschTxPlan(3201, _policy("graph"))
    with torch.inference_mode():
        expected = plan.run_grid().clone()
        torch.cuda.synchronize()
        allocated = torch.cuda.memory_allocated()
        for _ in range(10_000):
            output = plan.run_grid()
        torch.cuda.synchronize()
        assert torch.equal(output, expected)
        assert torch.cuda.memory_allocated() == allocated

        plan.reset()
        replayed = plan.run_grid()
        assert torch.equal(replayed, expected)

    counters = plan.telemetry.snapshot().counters
    assert counters["graph_capture_count"] == 2
    assert counters["graph_reset_count"] >= 1


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_pdsch_3201_accepts_only_pinned_cpu_payloads() -> None:
    plan = PdschTxPlan(3201, _policy("graph"))
    default = plan.run(None)
    pageable = default.payloads[0].cpu()
    with pytest.raises(ValueError, match="must use pinned memory"):
        plan.run_grid(pageable)

    pinned = torch.empty_like(pageable, pin_memory=True)
    pinned.copy_(pageable)
    with torch.inference_mode():
        staged = plan.run_grid(pinned)
    assert torch.equal(staged, default.resource_grid)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_pdsch_3201_full_receiver_stage_graph_matches_prepared() -> None:
    def run(backend: str):
        runtime = RuntimeConfig.create(
            device="cuda:0",
            fidelity="exact",
            precision="fp64",
            noise_backend="threefry",
            backend=backend,
            require_graph=backend == "graph",
            graph_warmup=1,
        )
        with runtime.activated():
            plan = PdschCasePlan(
                3201, _policy("graph" if backend == "graph" else "eager")
            )
            result = plan.run(None)
            return (
                result.resource_grid.clone(),
                result.passed,
                result.detected,
                result.detection_error_count,
                dict(plan.telemetry.snapshot().counters),
            )

    expected = run("prepared")
    actual = run("graph")
    assert torch.equal(actual[0], expected[0])
    assert actual[1:4] == expected[1:4] == (True, True, 0)
    assert actual[4]["graph_capture_count"] >= 1
    assert actual[4].get("graph_fallback_count", 0) == 0

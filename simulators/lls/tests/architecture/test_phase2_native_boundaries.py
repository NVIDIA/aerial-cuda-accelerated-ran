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

"""Phase-2 native-orchestration and sink invariance gates."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

from tests._paths import PROJECT_ROOT

_ROOT = PROJECT_ROOT
_PRODUCTION_PATHS = (
    "src/aerial_lls/pdsch/workflow.py",
    "src/aerial_lls/pdcch/workflow.py",
    "src/aerial_lls/ssb/workflow.py",
    "src/aerial_lls/csirs/workflow.py",
    "src/aerial_lls/sim/slots/downlink_plan.py",
    "src/aerial_lls/sim/slots/downlink.py",
    "src/aerial_lls/sim/slots/native_downlink.py",
    "src/aerial_lls/sim/runsim/executor.py",
    "src/aerial_lls/sim/runsim/native_executor.py",
    "src/aerial_lls/regression/applications/performance/testPerformance_pdsch.py",
    "src/aerial_lls/regression/launch_patterns/genCfgTV_perf_ss_bwc.py",
)


def test_production_dl_and_runsim_do_not_invoke_nrsimulator() -> None:
    violations = []
    for relative in _PRODUCTION_PATHS:
        path = _ROOT / relative
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and any(
                alias.name == "nrSimulator" for alias in node.names
            ):
                violations.append(f"{relative}:{node.lineno}: import")
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "nrSimulator"
            ):
                violations.append(f"{relative}:{node.lineno}: call")
    assert violations == []


@pytest.mark.gpu
def test_pdsch_artifact_sink_does_not_change_numerics_or_rng(
    tmp_path: Path,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    from aerial_lls.pdsch import PdschCasePlan
    from aerial_lls.runtime import ExecutionPolicy, capture_artifact_requests

    policy = ExecutionPolicy(
        device="cuda:0",
        fidelity="exact",
        precision="fp64",
        noise_backend="threefry",
    )
    plain = PdschCasePlan(3201, policy)
    plain.prepare()
    plain_result = plain.run(None)
    captured = PdschCasePlan(3201, policy, capture_artifacts=True)
    captured.prepare()
    with capture_artifact_requests():
        captured_result = captured.run(None)
    assert torch.equal(plain_result.resource_grid, captured_result.resource_grid)
    assert plain_result.rng_final_offset == captured_result.rng_final_offset
    assert (
        plain_result.detection_error_count == captured_result.detection_error_count == 0
    )


@pytest.mark.gpu
def test_pdsch_repeated_execution_and_rollback_preserve_session_state() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    from aerial_lls.runtime import ExecutionPolicy
    from aerial_lls.sim import (
        DownlinkCaseWorkflow,
        PdschWorkflowDriver,
        SimulationSession,
    )

    policy = ExecutionPolicy(
        device="cuda:0",
        fidelity="exact",
        precision="fp64",
        noise_backend="threefry",
    )
    workflow = DownlinkCaseWorkflow("pdsch", 3201, 1)
    injected = False

    def fail_once(checkpoint: str) -> None:
        nonlocal injected
        if checkpoint == "transaction.after_apply" and not injected:
            injected = True
            raise RuntimeError("injected native DL failure")

    with SimulationSession(
        policy,
        channel_drivers=(PdschWorkflowDriver(),),
        failure_injector=fail_once,
        rng_shadow_validation=False,
    ) as session:
        with pytest.raises(RuntimeError, match="injected native DL failure"):
            session.run_channel("pdsch", workflow)
        assert session.clock.absolute_slot == 0
        assert session.results.records == ()
        first = session.run_channel("pdsch", workflow)
        second = session.run_channel("pdsch", workflow)
        assert first.accepted.passed and second.accepted.passed
        assert session.clock.absolute_slot == 2
        assert len(session.results.records) == 2

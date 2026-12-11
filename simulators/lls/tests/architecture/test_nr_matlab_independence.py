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

"""Hermetic checks for aerial_lls operation without the sibling nr_matlab tree."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests._paths import PROJECT_ROOT

ROOT = PROJECT_ROOT


def _isolated_project(tmp_path: Path) -> Path:
    project = tmp_path / "aerial_lls"
    (project / "src").parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(ROOT / "src", project / "src")
    shutil.copy2(ROOT / "pyproject.toml", project / "pyproject.toml")
    assert not (project.parent / "nr_matlab").exists()
    return project


def _run_isolated(project: Path, source: str, **environment: str) -> None:
    process_environment = os.environ.copy()
    process_environment.update(environment)
    process_environment["PYTHONPATH"] = str(project / "src")
    result = subprocess.run(
        [sys.executable, "-c", source],
        cwd=project,
        env=process_environment,
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_packaged_patterns_poc2_and_runsim_are_nr_matlab_independent(
    tmp_path: Path,
) -> None:
    project = _isolated_project(tmp_path)
    _run_isolated(
        project,
        """
from pathlib import Path
from tempfile import TemporaryDirectory

from aerial_lls.catalogs.mixed_downlink.config import compact_dlmix_case_ids
from aerial_lls.catalogs.mixed_uplink.config import compact_ulmix_case_ids
from aerial_lls.catalogs.patterns import resolve_perf_pattern
from aerial_lls.project_paths import PERF_PATTERN_ROOT, RUNSIM_CONFIG_ROOT
from aerial_lls.regression.launch_patterns.genCfgTV_demo import CASES as DEMO_CASES
from aerial_lls.regression.launch_patterns.genCfgTV_nvbug import CASES as NVBUG_CASES
from aerial_lls.regression.launch_patterns.genLP_POC2 import genLP_POC2
from aerial_lls.regression.runsim_campaign import (
    RunSimRequest,
    build_runsim_campaign_plan,
)
from aerial_lls.runtime import ExecutionPolicy

assert "nr_matlab" not in str(PERF_PATTERN_ROOT)
assert "nr_matlab" not in str(RUNSIM_CONFIG_ROOT)
assert resolve_perf_pattern("103").pattern_id == "103"
assert 7520 in compact_dlmix_case_ids()
assert 8712 in compact_ulmix_case_ids()
assert all((RUNSIM_CONFIG_ROOT / name).is_file() for name, _ in DEMO_CASES)
assert all((RUNSIM_CONFIG_ROOT / name).is_file() for name, _ in NVBUG_CASES)
assert (RUNSIM_CONFIG_ROOT / "cfg_HARQ_MIX_list.yaml").is_file()

with TemporaryDirectory(prefix="aerial_lls-poc2-") as directory:
    genLP_POC2([103], 1, tv_dir=directory, workers=1)
    assert (Path(directory) / "launch_pattern_F08_1C_103.yaml").is_file()

policy = ExecutionPolicy(
    device="cpu",
    fidelity="exact",
    precision="fp64",
    noise_backend="threefry",
    torch_threads=1,
)
for level in (1, 2, 3):
    plan = build_runsim_campaign_plan(
        level,
        execution_policy=policy,
        output_root=Path("output") / f"level{level}",
    )
    requests = tuple(
        item.resolved
        for item in plan.presentation_order
        if isinstance(item.resolved, RunSimRequest)
    )
    assert requests
    for request in requests:
        configuration = request.configuration
        if configuration is not None and configuration.is_absolute():
            assert RUNSIM_CONFIG_ROOT in configuration.parents
            assert configuration.is_file()
        if request.capture_name is not None:
            capture = Path(request.capture_name)
            assert RUNSIM_CONFIG_ROOT in capture.parents
            assert capture.is_file()
""",
    )


@pytest.mark.matlab
@pytest.mark.skipif(
    os.environ.get("LLS_RUN_MATLAB_INTEGRATION") != "1",
    reason="set LLS_RUN_MATLAB_INTEGRATION=1 for the live R2026a smoke test",
)
def test_isolated_lls_starts_r2026a_compliance_backend(tmp_path: Path) -> None:
    project = _isolated_project(tmp_path)
    engine_python = ROOT / ".venv-matlab-r2026a" / "bin" / "python"
    if not engine_python.is_file():
        pytest.skip("aerial_lls R2026a Engine environment is not installed")
    _run_isolated(
        project,
        """
import os
from pathlib import Path

from aerial_lls.compliance.matlab_session import Matlab5GToolboxSession

with Matlab5GToolboxSession(
    engine_python=Path(os.environ["LLS_MATLAB_ENGINE_PYTHON"]),
) as session:
    assert session.matlab_release == "2026a"
""",
        LLS_MATLAB_ENGINE_PYTHON=str(engine_python),
    )

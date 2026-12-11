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

"""User workspace ownership for installed and checkout invocations."""

from pathlib import Path

import pytest

import aerial_lls.regression.runRegression as regression
import aerial_lls.test.runRegression as regression_cli
from aerial_lls import project_paths


def test_workspace_is_resolved_at_invocation(monkeypatch, tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    monkeypatch.chdir(first)
    assert project_paths.resolve_workspace() == first
    monkeypatch.chdir(second)
    assert project_paths.resolve_workspace() == second


@pytest.mark.parametrize("absolute", [False, True])
def test_explicit_workspace_keeps_path_semantics(
    monkeypatch, tmp_path: Path, absolute: bool
) -> None:
    monkeypatch.chdir(tmp_path)
    target = tmp_path / "chosen workspace"
    requested = target if absolute else Path("chosen workspace")
    assert project_paths.resolve_workspace(requested) == target
    assert not target.exists()


@pytest.mark.parametrize("explicit", [False, True])
def test_regression_api_passes_invocation_workspace_to_runner(
    monkeypatch, tmp_path: Path, explicit: bool
) -> None:
    monkeypatch.chdir(tmp_path)
    calls = []

    def runner(selection, mode, args):
        calls.append(args.workdir)
        return "tvs=5 det_errors=0"

    monkeypatch.setitem(regression.CHANNEL_RUNNERS, "pusch", runner)
    requested = Path("chosen") if explicit else None
    result = regression.runRegression(
        3, channels="pusch", mode="gentv", workers=1, workdir=requested
    )
    assert result.passed
    assert calls == [tmp_path / "chosen" if explicit else tmp_path]


@pytest.mark.parametrize("explicit", [False, True])
def test_regression_cli_resolves_workspace_at_invocation(
    monkeypatch, tmp_path: Path, explicit: bool
) -> None:
    monkeypatch.chdir(tmp_path)
    parser = regression_cli._parser()
    argv = ["--device", "cpu", "--workers", "1", "--mode", "gentv"]
    if explicit:
        argv += ["--workdir", "chosen"]
    args = parser.parse_args(argv)
    regression_cli._resolve_cli(parser, args)
    assert args.workdir == (tmp_path / "chosen" if explicit else tmp_path)


def _write_comparison_inputs(root: Path) -> None:
    root.mkdir(parents=True)
    (root / "Cfg_6013.yaml").write_text("carrier: 1\nports: [0, 1]\n")
    (root / "refPerf.txt").write_text(
        "Test PUCCH format-0 ACK false detection with UCI multiplexing:\n"
        "6013 1 1 273 TDLC300-100-Low 2 1 9.2 0.0 200 0.0 1000 1 0.0010 0.0 0.0\n"
    )


@pytest.mark.parametrize("explicit", [False, True])
def test_artifact_comparison_uses_user_candidate(
    monkeypatch, tmp_path: Path, explicit: bool
) -> None:
    from aerial_lls.validation import artifact_compare

    monkeypatch.chdir(tmp_path)
    reference = tmp_path / "reference"
    candidate = tmp_path / ("chosen" if explicit else "GPU_test_input")
    _write_comparison_inputs(reference)
    _write_comparison_inputs(candidate)
    argv = [
        "--reference",
        str(reference),
        "--output",
        "comparison/results.csv",
        "--kind",
        "yaml",
        "--workers",
        "1",
        "--no-progress",
    ]
    if explicit:
        argv += ["--candidate", "chosen"]
    assert artifact_compare.main(argv) == 0
    assert "PASS" in (tmp_path / "comparison/results.csv").read_text()


@pytest.mark.parametrize("explicit", [False, True])
def test_performance_comparison_uses_user_candidate(
    monkeypatch, tmp_path: Path, explicit: bool
) -> None:
    from aerial_lls.validation import performance_report

    monkeypatch.chdir(tmp_path)
    reference = tmp_path / "reference"
    candidate = tmp_path / ("chosen" if explicit else "GPU_test_input")
    _write_comparison_inputs(reference)
    _write_comparison_inputs(candidate)
    assert performance_report.parse_report(candidate / "refPerf.txt")[0].rows
    argv = ["--reference", str(reference / "refPerf.txt")]
    if explicit:
        argv += ["--candidate", "chosen/refPerf.txt"]
    assert performance_report.main(argv) == 0


@pytest.mark.parametrize("explicit", [False, True])
def test_unified_comparison_uses_user_candidate_and_output(
    monkeypatch, tmp_path: Path, explicit: bool
) -> None:
    from aerial_lls.validation import runregression_validation

    monkeypatch.chdir(tmp_path)
    reference = tmp_path / "reference"
    candidate = tmp_path / ("chosen" if explicit else "GPU_test_input")
    _write_comparison_inputs(reference)
    _write_comparison_inputs(candidate)
    argv = [
        "--mode",
        "fast",
        "--reference",
        str(reference),
        "--workers",
        "1",
        "--no-progress",
    ]
    output = tmp_path / "validation/fast_mode_comparison.csv"
    if explicit:
        argv += ["--candidate", "chosen", "--output", "chosen-results/report.csv"]
        output = tmp_path / "chosen-results/report.csv"
    assert runregression_validation.main(argv) == 0
    assert output.is_file()
    assert output.with_suffix(".md").is_file()


def test_qualification_defaults_use_invocation_workspace(
    monkeypatch, tmp_path: Path
) -> None:
    import aerial_lls.test.qualify_group2_graph as qualification_cli

    monkeypatch.chdir(tmp_path)
    args = qualification_cli._parser().parse_args([])
    assert args.component_dir == tmp_path
    assert args.output_dir == tmp_path / "aerial_lls-perfsim/group2_graph_qualification"
    assert args.report == tmp_path / "group2_graph_qualification.md"


def test_qualification_relative_outputs_keep_invocation_owner(
    monkeypatch, tmp_path: Path
) -> None:
    import json
    from types import SimpleNamespace

    import aerial_lls.regression.applications.qualification.qualify_group2_graph as qualification
    import aerial_lls.test.qualify_group2_graph as qualification_cli2

    monkeypatch.chdir(tmp_path)
    component = tmp_path / "different child cwd"
    component.mkdir()
    args = qualification_cli2._parser().parse_args(
        [
            "--component-dir",
            str(component),
            "--output-dir",
            "results",
            "--report",
            "reports/qualification.md",
            "--backend",
            "original",
        ]
    )

    def run(command, *, cwd, check):
        assert Path(cwd) == component
        for flag in ["--output-log", "--result-json", "--doc"]:
            target = Path(command[command.index(flag) + 1])
            assert target.is_absolute()
            assert target.parent == tmp_path / "results"
        target = Path(command[command.index("--result-json") + 1])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps({"points": []}))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(qualification.subprocess, "run", run)
    assert qualification.execute(args) == 0
    assert (tmp_path / "results/group2_original_r1.json").is_file()
    assert not (component / "results").exists()


def test_qualification_creates_explicit_report_parent(
    monkeypatch, tmp_path: Path
) -> None:
    import aerial_lls.regression.applications.qualification.qualify_group2_graph as qualification
    import aerial_lls.test.qualify_group2_graph as qualification_cli3

    monkeypatch.chdir(tmp_path)
    captured = tmp_path / "captured.json"
    captured.write_text("{}")
    args = qualification_cli3._parser().parse_args(
        [
            "--output-dir",
            "results",
            "--report",
            "nested/reports/qualification.md",
            "--repetitions",
            "1",
        ]
    )
    monkeypatch.setattr(qualification, "_run_command", lambda *args: (captured, 0))
    monkeypatch.setattr(
        qualification, "_format_report", lambda *args: ("qualification complete", False)
    )
    assert qualification.execute(args) == 0
    assert (
        tmp_path / "nested/reports/qualification.md"
    ).read_text() == "qualification complete"

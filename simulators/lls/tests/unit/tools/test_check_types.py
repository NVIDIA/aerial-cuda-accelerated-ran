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

"""Contributor typing checks must fail honestly at their tool/source boundaries."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests._paths import PROJECT_ROOT, TEST_ROOT

CHECK = PROJECT_ROOT / "tools" / "check_types.py"


def _project(tmp_path: Path, source: str = "value: int = 1\n") -> Path:
    root = tmp_path / "project"
    (root / "src" / "aerial_lls").mkdir(parents=True)
    (root / "tools").mkdir()
    (root / "pyproject.toml").write_text(
        '[project]\nname = "synthetic-typing-contract"\nversion = "0.1.0"\n'
        'requires-python = ">=3.12"\n'
    )
    (root / "src" / "aerial_lls" / "contracts.py").write_text(source)
    (root / "tools" / "typing_scope.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "modules": ["src/aerial_lls/contracts.py"],
            }
        )
    )
    return root


def _check(root: Path, tmp_path: Path, *arguments: str) -> tuple[int, dict]:
    output = tmp_path / "reports"
    result = subprocess.run(
        [
            sys.executable,
            str(CHECK),
            "--project-root",
            str(root),
            "--output-root",
            str(output),
            *arguments,
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    report = output / "typing-report.json"
    return result.returncode, json.loads(report.read_text()) if report.exists() else {}


def test_qualified_contract_accepts_valid_source(tmp_path: Path) -> None:
    code, report = _check(_project(tmp_path), tmp_path, "--scope", "qualified")
    assert code == 0
    assert report["passed"] and report["diagnostics"] == 0


def test_qualified_contract_rejects_wrong_assignment(tmp_path: Path) -> None:
    code, report = _check(
        _project(tmp_path, 'value: int = "wrong"\n'), tmp_path, "--scope", "qualified"
    )
    assert code == 1
    assert not report["passed"]
    assert report["by_rule"]["invalid-assignment"] == 1


def test_component_interpreter_keeps_its_dependency_environment(tmp_path: Path) -> None:
    code, report = _check(
        _project(tmp_path, "import torch\nvalue: int = 1\n"),
        tmp_path,
        "--scope",
        "qualified",
    )
    assert code == 0, report


def test_full_report_keeps_unqualified_errors_and_complete_discovery(
    tmp_path: Path,
) -> None:
    root = _project(tmp_path)
    (root / "src" / "aerial_lls" / "unqualified.py").write_text(
        'value: int = "wrong"\n'
    )
    code, report = _check(root, tmp_path, "--scope", "all")
    assert code == 1
    assert not report["passed"]
    assert report["files"] == [
        "src/aerial_lls/contracts.py",
        "src/aerial_lls/unqualified.py",
    ]
    assert report["by_rule"]["invalid-assignment"] == 1


@pytest.mark.parametrize(
    "modules",
    [
        [],
        ["src/aerial_lls/missing.py"],
        ["../escape.py"],
        ["src/aerial_lls/contracts.py", "src/aerial_lls/contracts.py"],
        [17],
    ],
)
def test_invalid_scope_never_passes(tmp_path: Path, modules: list[object]) -> None:
    root = _project(tmp_path)
    (root / "tools" / "typing_scope.json").write_text(
        json.dumps({"schema_version": 2, "modules": modules})
    )
    code, report = _check(root, tmp_path, "--scope", "qualified")
    assert code == 2 and not report["passed"]
    assert "error" in report


def test_missing_interpreter_never_passes(tmp_path: Path) -> None:
    code, report = _check(
        _project(tmp_path),
        tmp_path,
        "--scope",
        "all",
        "--python",
        str(tmp_path / "missing-python"),
    )
    assert code == 2 and not report["passed"]


def test_invalid_configuration_never_passes(tmp_path: Path) -> None:
    root = _project(tmp_path)
    (root / "pyproject.toml").write_text("[broken configuration\n")
    code, report = _check(root, tmp_path, "--scope", "all")
    assert code == 2 and not report["passed"]


@pytest.mark.parametrize(
    "source,rule",
    [
        ("value: list = []\n", "missing-type-argument"),
        ('value: int = "wrong"  # ty: ignore\n', "blanket-ignore-comment"),
        ("value: int = 1  # ty: ignore[invalid-assignment]\n", "unused-ignore-comment"),
    ],
)
def test_qualified_scope_rejects_information_erasure(
    tmp_path: Path, source: str, rule: str
) -> None:
    code, report = _check(_project(tmp_path, source), tmp_path, "--scope", "qualified")
    assert code == 1 and report["by_rule"][rule] >= 1


@pytest.mark.parametrize("mode", ["version", "json", "schema", "status"])
def test_wrong_tool_or_invalid_output_never_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    root = _project(tmp_path)
    binary = tmp_path / "bin"
    binary.mkdir()
    tool = binary / "ty"
    payload = {
        "version": "invalid json",
        "json": "invalid json",
        "schema": '[{"check_name": "invalid-assignment"}]',
        "status": json.dumps(
            [
                {
                    "check_name": "invalid-assignment",
                    "description": "Wrong assignment",
                    "severity": "major",
                    "location": {
                        "path": "src/aerial_lls/contracts.py",
                        "positions": {"begin": {"line": 1, "column": 1}},
                    },
                }
            ]
        ),
    }[mode]
    version = "ty 0.0.1" if mode == "version" else "ty 0.0.89"
    tool.write_text(
        f"#!{sys.executable}\nimport sys\n"
        f"print({version!r} if '--version' in sys.argv else {payload!r})\n"
    )
    tool.chmod(0o755)
    monkeypatch.setenv("PATH", str(binary) + os.pathsep + os.environ["PATH"])
    code, report = _check(root, tmp_path, "--scope", "all")
    assert code == 2 and not report["passed"]


def test_missing_tool_never_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _project(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path / "empty-bin"))
    code, report = _check(root, tmp_path, "--scope", "all")
    assert code == 2 and not report["passed"]


def _consumer(tmp_path: Path, source: str) -> list[dict]:
    path = tmp_path / "consumer.py"
    path.write_text(source)
    result = subprocess.run(
        [
            "ty",
            "check",
            "--project",
            str(CHECK.parents[1]),
            "--python",
            sys.executable,
            "--output-format",
            "gitlab",
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode in (0, 1), result.stderr
    return json.loads(result.stdout)


def test_public_root_authoring_imports_are_statically_callable(tmp_path: Path) -> None:
    findings = _consumer(
        tmp_path,
        "from aerial_lls import Carrier, Grid, Pusch\n"
        "carrier = Carrier(mu=1, n_id_cell=0)\ngrid = Grid()\nchannel = Pusch(mcs=1)\n",
    )
    assert findings == []


def test_public_root_rejects_invalid_configuration_field(tmp_path: Path) -> None:
    findings = _consumer(
        tmp_path, 'from aerial_lls import Carrier\nCarrier(mu="wrong")\n'
    )
    assert any(x["check_name"] == "invalid-argument-type" for x in findings)


def test_gold_sequence_return_flag_preserves_static_result_type(tmp_path: Path) -> None:
    findings = _consumer(
        tmp_path,
        "from aerial_lls.common.gold import build_Gold_sequence\n"
        "wrong: str = build_Gold_sequence(0, 8)\n",
    )
    assert any(x["check_name"] == "invalid-assignment" for x in findings)


def test_validation_helper_does_not_produce_a_result(tmp_path: Path) -> None:
    findings = _consumer(
        tmp_path,
        "from aerial_lls.runtime.numerical_policy import _validate_runtime_graph_settings\n"
        'value: str = _validate_runtime_graph_settings("auto", "stage", 0, 1, False)\n',
    )
    assert any(x["check_name"] == "invalid-assignment" for x in findings)


def test_qpsk_tensor_input_has_tensor_result(tmp_path: Path) -> None:
    findings = _consumer(
        tmp_path,
        "import torch\nfrom typing import assert_type\n"
        "from aerial_lls.common.qpsk import qpsk_modulate\n"
        "assert_type(qpsk_modulate(torch.tensor([0, 1]), 2), torch.Tensor)\n",
    )
    assert findings == []


def test_supported_consumer_fixture_retains_precise_types(tmp_path: Path) -> None:
    source = (TEST_ROOT / "fixtures" / "typing_contracts" / "valid.py").read_text()
    assert _consumer(tmp_path, source) == []


def test_consumer_fixture_rejects_bad_config_callback_and_result(
    tmp_path: Path,
) -> None:
    source = (TEST_ROOT / "fixtures" / "typing_contracts" / "invalid.py").read_text()
    rules = [x["check_name"] for x in _consumer(tmp_path, source)]
    assert rules.count("invalid-argument-type") >= 3
    assert "invalid-assignment" in rules


def test_artifact_sink_retains_its_public_static_contract(
    tmp_path: Path,
) -> None:
    findings = _consumer(
        tmp_path,
        "from typing import assert_type\n"
        "from aerial_lls.artifacts.simulation import ArtifactSink, CallableArtifactSink, emit_to_sinks\n"
        "def write(value: int) -> str: return str(value)\n"
        "sink: ArtifactSink[int, str] = CallableArtifactSink(write)\n"
        "assert_type(sink.emit(1), str)\n"
        "assert_type(emit_to_sinks(1, (sink,)), tuple[object, ...])\n",
    )
    assert findings == []


def test_artifact_sink_rejects_wrong_emission_input(tmp_path: Path) -> None:
    findings = _consumer(
        tmp_path,
        "from aerial_lls.artifacts.simulation import CallableArtifactSink\n"
        "def write(value: int) -> str: return str(value)\n"
        "sink = CallableArtifactSink(write)\n"
        'sink.emit("wrong")\n',
    )
    assert any(x["check_name"] == "invalid-argument-type" for x in findings)

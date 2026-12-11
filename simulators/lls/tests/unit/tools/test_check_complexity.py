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

"""Admission checks for the complete source cognitive-complexity policy."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from tests._paths import PROJECT_ROOT

pytest.importorskip(
    "complexipy", reason="install the quality extra to test developer tooling"
)


RUNNER = PROJECT_ROOT / "tools" / "check_complexity.py"


def _write_branch_function(path: Path, name: str, branches: int) -> None:
    body = "".join(
        f"    if value == {index}:\n        value += 1\n" for index in range(branches)
    )
    path.write_text(f"def {name}(value):\n{body}    return value\n")


def _run_policy(
    source: Path, output: Path, mode: str = "check"
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(RUNNER),
            "--source-root",
            str(source),
            "--output-root",
            str(output),
            "--mode",
            mode,
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def test_complexity_twenty_is_accepted(tmp_path: Path) -> None:
    source = tmp_path / "src"
    source.mkdir()
    _write_branch_function(source / "boundary.py", "calculate_allocation", 20)
    result = _run_policy(source, tmp_path / "reports")
    assert result.returncode == 0, result.stderr
    report = json.loads((tmp_path / "reports" / "complexity.json").read_text())
    assert report["maximum_allowed"] == 20
    assert report["violations"] == []
    assert report["functions"][0]["complexity"] == 20


def test_complexity_twenty_one_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "src"
    source.mkdir()
    _write_branch_function(source / "boundary.py", "calculate_allocation", 21)
    result = _run_policy(source, tmp_path / "reports")
    assert result.returncode == 1, result.stderr
    report = json.loads((tmp_path / "reports" / "complexity.json").read_text())
    assert [(row["function"], row["complexity"]) for row in report["violations"]] == [
        ("calculate_allocation", 21),
    ]


def test_private_generated_helpers_are_not_exempt(tmp_path: Path) -> None:
    source = tmp_path / "src"
    source.mkdir()
    _write_branch_function(
        source / "_generated_compatibility_builder.py",
        "_resolve_slot_allocation",
        21,
    )
    result = _run_policy(source, tmp_path / "reports")
    assert result.returncode == 1, result.stderr
    report = json.loads((tmp_path / "reports" / "complexity.json").read_text())
    assert report["violations"][0]["function"] == "_resolve_slot_allocation"


def test_report_mode_records_debt_without_modifying_sources(tmp_path: Path) -> None:
    source = tmp_path / "src"
    source.mkdir()
    path = source / "receiver.py"
    _write_branch_function(path, "decode_payload", 21)
    original = path.read_bytes()
    result = _run_policy(source, tmp_path / "reports", mode="report")
    assert result.returncode == 0, result.stderr
    assert path.read_bytes() == original
    assert set(source.iterdir()) == {path}
    report = json.loads((tmp_path / "reports" / "complexity.json").read_text())
    assert len(report["violations"]) == 1


def test_invalid_source_cannot_pass_as_an_empty_scan(tmp_path: Path) -> None:
    source = tmp_path / "src"
    source.mkdir()
    (source / "invalid.py").write_text("def incomplete(\n")
    result = _run_policy(source, tmp_path / "reports", mode="report")
    assert result.returncode == 2, result.stderr
    report = json.loads((tmp_path / "reports" / "complexity.json").read_text())
    assert report["errors"]


def test_reports_cannot_be_written_into_source(tmp_path: Path) -> None:
    source = tmp_path / "src"
    source.mkdir()
    _write_branch_function(source / "receiver.py", "decode_payload", 1)
    result = _run_policy(source, source / "reports")
    assert result.returncode == 2
    assert "outside" in result.stderr
    assert not (source / "reports").exists()

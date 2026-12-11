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

"""The quality command rejects new debt without hiding known correctness findings."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from tests._paths import PROJECT_ROOT

_COMMAND = PROJECT_ROOT / "tools" / "check_ruff.py"
_KNOWN = {
    "path": "sample.py",
    "code": "F821",
    "message": "Undefined name `missing_name`",
    "line": 2,
    "source_line": "    return missing_name",
    "reason": "Deferred correctness finding in a controlled test project",
    "tracking": "test-fixture",
}


def _run_policy(
    tmp_path: Path,
    source: str,
    known: Sequence[Mapping[str, object]] = (),
    *,
    tool_source: str | None = None,
    baseline_document: object = None,
    formatter_excludes: Sequence[str] = (),
) -> tuple[subprocess.CompletedProcess[str], dict[str, Any] | None]:
    project = tmp_path / "project"
    project.mkdir()
    (project / "sample.py").write_text(source)
    (project / "pyproject.toml").write_text(
        '[tool.ruff]\ntarget-version = "py312"\n'
        '[tool.ruff.lint]\nselect = ["E4", "E7", "E9", "F", "I"]\n'
        'ignore = ["E731"]\n'
        + (
            "[tool.ruff.format]\nexclude = " + json.dumps(formatter_excludes) + "\n"
            if formatter_excludes
            else ""
        )
    )
    tools = project / "tools"
    tools.mkdir()
    (tools / "ruff_known_findings.json").write_text(
        json.dumps(
            {"schema_version": 1, "findings": list(known)}
            if baseline_document is None
            else baseline_document
        )
    )
    environment = dict(os.environ)
    if tool_source is not None:
        binary = tmp_path / "bin"
        binary.mkdir()
        executable = binary / "ruff"
        executable.write_text(f"#!{sys.executable}\n" + tool_source)
        executable.chmod(0o755)
        environment["PATH"] = str(binary) + os.pathsep + environment["PATH"]
    output = tmp_path / "report"
    result = subprocess.run(
        [
            sys.executable,
            str(_COMMAND),
            "--project-root",
            str(project),
            "--output-root",
            str(output),
        ],
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
    )
    report = output / "ruff-policy.json"
    return result, json.loads(report.read_text()) if report.exists() else None


def test_clean_project_passes_without_a_defect_baseline(tmp_path):
    result, report = _run_policy(tmp_path, "answer = 42\n")
    assert result.returncode == 0, result.stdout + result.stderr
    assert report["lint_clean"] is True
    assert report["known_findings"] == 0


def test_compact_data_block_passes_formatting_and_lint(tmp_path: Path) -> None:
    source = (
        "# fmt: off\n"
        "rows = [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12], [13, 14, 15], [16, 17, 18], [19, 20, 21], [22, 23, 24]]\n"
        "# fmt: on\n"
    )
    result, report = _run_policy(tmp_path, source)
    assert result.returncode == 0, result.stdout + result.stderr
    assert report["format_passed"] is True
    assert report["lint_clean"] is True


def test_compact_data_block_does_not_hide_lint_findings(tmp_path: Path) -> None:
    source = "# fmt: off\nrows = [[missing_name, 2, 3], [4, 5, 6]]\n# fmt: on\n"
    result, report = _run_policy(tmp_path, source)
    assert result.returncode == 1
    assert report["format_passed"] is True
    assert [finding["code"] for finding in report["new_findings"]] == ["F821"]


def test_formatter_exclusion_does_not_hide_lint_findings(tmp_path: Path) -> None:
    result, report = _run_policy(
        tmp_path, "rows=[missing_name,2]\n", formatter_excludes=["sample.py"]
    )
    assert result.returncode == 1
    assert report["format_passed"] is True
    assert [finding["code"] for finding in report["new_findings"]] == ["F821"]


def test_exact_known_finding_passes_but_is_reported_as_existing_debt(tmp_path):
    result, report = _run_policy(
        tmp_path, "def sample():\n    return missing_name\n", [_KNOWN]
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert report["lint_clean"] is False
    assert report["known_findings"] == 1
    assert report["new_findings"] == []


@pytest.mark.parametrize(
    "source",
    [
        "def sample():\n    return missing_name\n\n\ndef second():\n    return another_name\n",
        "def sample():\n    return missing_name + 1\n",
    ],
)
def test_new_finding_or_changed_offending_statement_fails(tmp_path, source):
    result, report = _run_policy(tmp_path, source, [_KNOWN])
    assert result.returncode == 1
    assert len(report["new_findings"]) == 1


def test_repaired_finding_requires_removing_the_stale_baseline_entry(tmp_path):
    result, report = _run_policy(tmp_path, "def sample():\n    return 42\n", [_KNOWN])
    assert result.returncode == 1
    assert len(report["stale_findings"]) == 1


def test_duplicate_defect_entries_are_rejected(tmp_path):
    result, report = _run_policy(
        tmp_path, "def sample():\n    return missing_name\n", [_KNOWN, _KNOWN]
    )
    assert result.returncode == 2
    assert "duplicate" in report["error"].lower()


def test_formatter_failure_is_not_accepted_as_a_clean_lint_run(tmp_path):
    result, report = _run_policy(tmp_path, "answer=42\n")
    assert result.returncode == 1
    assert report["format_passed"] is False


@pytest.mark.parametrize("failure", ["execution", "json", "version"])
def test_tool_failures_are_reported_and_fail_closed(tmp_path, failure):
    # A controlled executable models corrupt output and failures that a real
    # successful Ruff installation cannot be asked to produce.
    behavior = {
        "execution": "raise SystemExit(2)",
        "json": "print('not JSON')",
        "version": "print('ruff 0.0.0')",
    }[failure]
    stub = (
        "import sys\n"
        "if '--version' in sys.argv and " + repr(failure != "version") + ":\n"
        "    print('ruff 0.16.9')\n"
        "else:\n    " + behavior + "\n"
    )
    result, report = _run_policy(tmp_path, "answer = 42\n", tool_source=stub)
    assert result.returncode == 2
    assert report["error"]


@pytest.mark.parametrize("document", [[], "invalid baseline"])
def test_invalid_baseline_root_is_reported_as_an_error(tmp_path, document):
    result, report = _run_policy(tmp_path, "answer = 42\n", baseline_document=document)
    assert result.returncode == 2
    assert report["error"]

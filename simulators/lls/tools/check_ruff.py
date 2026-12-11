#!/usr/bin/env python3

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

"""Enforce formatting and reject Ruff findings outside the reviewed defect baseline."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

_VERSION = "ruff 0.16.9"
_KEY_FIELDS = ("path", "code", "message", "line", "source_line")


def _finding_key(finding: dict) -> tuple:
    return tuple(finding[field] for field in _KEY_FIELDS)


def _read_known_findings(project_root: Path) -> list[dict]:
    path = project_root / "tools" / "ruff_known_findings.json"
    if not path.exists():
        return []
    document = json.loads(path.read_text())
    if (
        not isinstance(document, dict)
        or document.get("schema_version") != 1
        or not isinstance(document.get("findings"), list)
    ):
        raise ValueError("unsupported Ruff defect baseline schema")
    findings = document["findings"]
    for finding in findings:
        _validate_known_finding(finding)
    keys = [_finding_key(finding) for finding in findings]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate Ruff defect baseline entry")
    return findings


def _validate_known_finding(finding: dict) -> None:
    if not isinstance(finding, dict):
        raise ValueError("Ruff defect entry must be an object")
    strings = ("path", "code", "message", "source_line", "reason", "tracking")
    if any(
        not isinstance(finding.get(field), str) or not finding[field]
        for field in strings
    ):
        raise ValueError(
            "Ruff defect entry requires exact fields and a tracking reason"
        )
    path = Path(finding["path"])
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Ruff defect path must be project-relative")
    if finding["code"] not in {"F821", "F822"}:
        raise ValueError(
            "only reviewed unresolved-name/export defects may be baselined"
        )
    if type(finding.get("line")) is not int or finding["line"] < 1:
        raise ValueError("Ruff defect line must be a positive integer")


def _normalize_finding(finding: dict, project_root: Path) -> dict:
    path = Path(finding["filename"]).resolve()
    relative = path.relative_to(project_root).as_posix()
    line = finding["location"]["row"]
    source = path.read_text().splitlines()
    if type(line) is not int or not 1 <= line <= len(source):
        raise ValueError("Ruff returned an invalid source location")
    return {
        "path": relative,
        "code": finding["code"],
        "message": finding["message"],
        "line": line,
        "source_line": source[line - 1],
    }


def _run_ruff(
    executable: str,
    arguments: list[str],
    project_root: Path,
    output: Path,
    label: str,
    allowed_codes: tuple[int, ...],
) -> subprocess.CompletedProcess:
    result = subprocess.run(
        [executable, *arguments],
        cwd=project_root,
        capture_output=True,
        text=True,
        timeout=60,
    )
    (output / f"{label}.stdout").write_text(result.stdout)
    (output / f"{label}.stderr").write_text(result.stderr)
    if result.returncode not in allowed_codes:
        raise RuntimeError(
            f"Ruff {label} failed with exit {result.returncode}; see retained logs"
        )
    return result


def _assess_findings(raw: list[dict], known: list[dict], project_root: Path) -> dict:
    current = [_normalize_finding(finding, project_root) for finding in raw]
    actual = {_finding_key(finding): finding for finding in current}
    expected = {_finding_key(finding): finding for finding in known}
    if len(actual) != len(current):
        raise ValueError("duplicate Ruff diagnostic location")
    return {
        "lint_clean": not current,
        "known_findings": len(actual.keys() & expected.keys()),
        "new_findings": [value for key, value in actual.items() if key not in expected],
        "stale_findings": [
            value for key, value in expected.items() if key not in actual
        ],
    }


def _check_project(project_root: Path, output: Path) -> dict:
    executable = shutil.which("ruff")
    if executable is None:
        raise RuntimeError(
            "Ruff is missing; install the project's pinned quality extra"
        )
    version = _run_ruff(
        executable, ["--version"], project_root, output, "version", (0,)
    )
    if version.stdout.strip() != _VERSION:
        raise RuntimeError(f"expected {_VERSION}, got {version.stdout.strip()!r}")
    known = _read_known_findings(project_root)
    lint = _run_ruff(
        executable,
        ["check", "--no-cache", "--output-format", "json", "."],
        project_root,
        output,
        "lint",
        (0, 1),
    )
    raw = json.loads(lint.stdout)
    if not isinstance(raw, list) or bool(raw) != (lint.returncode == 1):
        raise ValueError("Ruff diagnostics and exit code disagree")
    report = _assess_findings(raw, known, project_root)
    formatted = _run_ruff(
        executable,
        ["format", "--check", "--no-cache", "."],
        project_root,
        output,
        "format",
        (0, 1),
    )
    report.update({"tool": _VERSION, "format_passed": formatted.returncode == 0})
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    project_root = args.project_root.resolve()
    output = args.output_root.resolve()
    if output.is_relative_to(project_root):
        parser.error("--output-root must be outside the project directory")
    output.mkdir(parents=True, exist_ok=True)
    try:
        report = _check_project(project_root, output)
        passed = (
            report["format_passed"]
            and not report["new_findings"]
            and not report["stale_findings"]
        )
        report["passed"] = passed
        code = 0 if passed else 1
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
        subprocess.TimeoutExpired,
    ) as error:
        report = {"passed": False, "error": str(error)}
        code = 2
    (output / "ruff-policy.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, sort_keys=True))
    return code


if __name__ == "__main__":
    raise SystemExit(main())

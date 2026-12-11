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

"""Run pinned ty, retaining honest full-source or qualified-scope diagnostics."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

VERSION = "ty 0.0.89"
QUALIFIED_RULES = (
    "missing-type-argument",
    "blanket-ignore-comment",
    "unused-ignore-comment",
    "unused-type-ignore-comment",
)


def _qualified_files(root: Path, source: list[str]) -> list[str]:
    document = json.loads((root / "tools" / "typing_scope.json").read_text())
    if not isinstance(document, dict) or document.get("schema_version") != 2:
        raise ValueError("unsupported typing scope schema")
    modules = document.get("modules")
    if not isinstance(modules, list) or not modules:
        raise ValueError("qualified typing scope must contain reviewed modules")
    paths = []
    for path in modules:
        if not isinstance(path, str):
            raise ValueError("typing scope entry requires a relative source path")
        if path not in source or not (root / path).resolve().is_relative_to(root):
            raise ValueError(f"qualified path is not an authored source module: {path}")
        paths.append(path)
    if len(set(paths)) != len(paths):
        raise ValueError("duplicate qualified source module")
    return sorted(paths)


def _run(
    command: list[str], root: Path, output: Path, label: str
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        command, cwd=root, capture_output=True, text=True, timeout=60
    )
    (output / f"{label}.stdout").write_text(result.stdout)
    (output / f"{label}.stderr").write_text(result.stderr)
    return result


def _validate_diagnostics(
    raw: object, files: list[str], code: int, scope: str
) -> list[dict[str, object]]:
    if not isinstance(raw, list):
        raise ValueError("ty diagnostics must be a JSON list")
    for finding in raw:
        if not isinstance(finding, dict):
            raise ValueError("invalid ty diagnostic entry")
        if any(
            not isinstance(finding.get(key), str)
            for key in ("check_name", "description")
        ):
            raise ValueError("ty diagnostic requires a rule and description")
        if finding.get("severity") not in {
            "info",
            "minor",
            "major",
            "critical",
            "blocker",
        }:
            raise ValueError("invalid ty diagnostic severity")
        location = finding.get("location")
        if not isinstance(location, dict) or location.get("path") not in files:
            raise ValueError("ty diagnostic is outside the requested source scope")
        line = location["positions"]["begin"]["line"]
        if type(line) is not int or line < 1:
            raise ValueError("invalid ty source location")
    errors = any(x["severity"] in {"major", "critical", "blocker"} for x in raw)
    if (code == 1 and not raw) or (
        code == 0 and (errors or (scope == "qualified" and raw))
    ):
        raise ValueError("ty diagnostics and exit status disagree")
    return raw


def _check(
    root: Path, output: Path, scope: str, python: Path
) -> tuple[dict[str, object], int]:
    executable = shutil.which("ty")
    if executable is None:
        raise RuntimeError("ty is missing; install the project's pinned quality extra")
    if not python.is_file():
        raise ValueError("configured Python interpreter does not exist")
    version = _run([executable, "--version"], root, output, "version")
    if version.returncode or version.stdout.strip() != VERSION:
        raise RuntimeError(f"expected {VERSION}, got {version.stdout.strip()!r}")
    source = sorted(
        p.relative_to(root).as_posix()
        for p in (root / "src" / "aerial_lls").rglob("*.py")
    )
    if not source:
        raise ValueError("no authored aerial_lls source modules discovered")
    files = source if scope == "all" else _qualified_files(root, source)
    command = [
        executable,
        "check",
        "--python",
        str(python),
        "--python-version",
        "3.12",
        "--output-format",
        "gitlab",
        "--no-progress",
        "--color",
        "never",
    ]
    if scope == "qualified":
        command.append("--error-on-warning")
        for rule in QUALIFIED_RULES:
            command.extend(["--error", rule])
    # Explicit files avoid accidental omission through inherited ignore files.
    command.extend(files)
    start = time.perf_counter()
    result = _run(command, root, output, "ty")
    duration = time.perf_counter() - start
    if result.returncode not in (0, 1):
        raise RuntimeError(
            f"ty failed with exit {result.returncode}; see retained logs"
        )
    raw = _validate_diagnostics(
        json.loads(result.stdout), files, result.returncode, scope
    )
    return {
        "tool": VERSION,
        "scope": scope,
        "files": files,
        "source_files": len(source),
        "command": command,
        "python": str(python),
        "seconds": round(duration, 3),
        "diagnostics": len(raw),
        "by_rule": dict(sorted(Counter(x["check_name"] for x in raw).items())),
        "source_clean": scope == "all" and not raw,
        "passed": result.returncode == 0,
        "ty_exit_code": result.returncode,
    }, result.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--scope", choices=("all", "qualified"), default="qualified")
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    args = parser.parse_args()
    root, output = args.project_root.resolve(), args.output_root.resolve()
    if output.is_relative_to(root):
        parser.error("--output-root must be outside the project directory")
    output.mkdir(parents=True, exist_ok=True)
    try:
        report, code = _check(root, output, args.scope, args.python.absolute())
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
        subprocess.TimeoutExpired,
    ) as error:
        report, code = {"scope": args.scope, "passed": False, "error": str(error)}, 2
    (output / "typing-report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                key: value
                for key, value in report.items()
                if key not in {"files", "command"}
            }
        )
    )
    return code


if __name__ == "__main__":
    raise SystemExit(main())

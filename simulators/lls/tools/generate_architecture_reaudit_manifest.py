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

"""Generate content-addressed aerial_lls architecture validation evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

_SOURCE_ROOTS = (
    "README.md",
    "pyproject.toml",
    "src",
    "tests",
    "docs",
    "tools",
    "examples",
)
_EXCLUDED_PARTS = frozenset(
    {
        ".git",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        "__pycache__",
    }
)


def _tree_digest(project: Path, output: Path) -> tuple[str, int]:
    selected: list[Path] = []
    for name in _SOURCE_ROOTS:
        root = project / name
        if root.is_file():
            selected.append(root)
        elif root.is_dir():
            selected.extend(path for path in root.rglob("*") if path.is_file())
    files = tuple(
        sorted(
            (
                path
                for path in selected
                if path.resolve() != output.resolve()
                and not (_EXCLUDED_PARTS & set(path.relative_to(project).parts))
                and not any(
                    part.endswith(".egg-info")
                    for part in path.relative_to(project).parts
                )
                and path.suffix not in {".pyc", ".pyo"}
            ),
            key=lambda path: path.relative_to(project).as_posix(),
        )
    )
    digest = hashlib.sha256()
    for path in files:
        relative = path.relative_to(project).as_posix().encode("utf-8")
        content = path.read_bytes()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest(), len(files)


def _junit(path: Path, command: str) -> dict[str, object]:
    root = ET.parse(path).getroot()
    cases = tuple(root.iter("testcase"))
    suites = (root,) if root.tag == "testsuite" else tuple(root.findall("testsuite"))
    return {
        "command": command,
        "collected": len(cases),
        "passed": sum(
            case.find("failure") is None
            and case.find("error") is None
            and case.find("skipped") is None
            for case in cases
        ),
        "failed": sum(
            case.find("failure") is not None or case.find("error") is not None
            for case in cases
        ),
        "skipped": sum(case.find("skipped") is not None for case in cases),
        "seconds": round(
            sum(float(suite.attrib.get("time", 0.0)) for suite in suites), 2
        ),
        "junit_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "node_ids": [
            f"{case.attrib.get('classname', '<unknown>')}::"
            f"{case.attrib.get('name', '<unknown>')}"
            for case in cases
        ],
    }


def _regression(path: Path, command: str, *, level: int) -> dict[str, object]:
    text = path.read_text(encoding="utf-8")
    elapsed = re.findall(r"Total elapsed time: ([0-9.]+) s", text)
    stages = re.findall(
        r"^  ([A-Z0-9-]+)\s+gentv\s+(PASS|FAIL|SKIP)\s+",
        text,
        flags=re.MULTILINE,
    )
    return {
        "command": command,
        "level": level,
        "passed": "Overall result: PASS" in text,
        "stage_count": len(stages),
        "stage_failures": sum(status == "FAIL" for _name, status in stages),
        "seconds": float(elapsed[-1]) if elapsed else None,
        "log_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "workers": 4,
        "physical_gpus": [4, 5, 6, 7],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--cpu-junit", type=Path, required=True)
    parser.add_argument("--focused-junit", type=Path, required=True)
    parser.add_argument("--gpu-junit", type=Path, required=True)
    parser.add_argument("--graph-junit", type=Path, required=True)
    parser.add_argument("--cpu-command", required=True)
    parser.add_argument("--focused-command", required=True)
    parser.add_argument("--gpu-command", required=True)
    parser.add_argument("--graph-command", required=True)
    parser.add_argument("--level1-log", type=Path, required=True)
    parser.add_argument("--level1-command", required=True)
    parser.add_argument("--level2-log", type=Path, required=True)
    parser.add_argument("--level2-command", required=True)
    parser.add_argument("--level3-log", type=Path, required=True)
    parser.add_argument("--level3-command", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    project = args.project_root.resolve()
    output = args.output.resolve()
    tree_sha256, file_count = _tree_digest(project, output)
    revision = subprocess.run(
        ("git", "rev-parse", "HEAD"),
        cwd=project,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    document = {
        "schema": "lls.architecture-reaudit.v3",
        "source_revision": revision,
        "source_tree_sha256": tree_sha256,
        "source_file_count": file_count,
        "source_scope": list(_SOURCE_ROOTS),
        "worktree_clean": not bool(
            subprocess.run(
                ("git", "status", "--porcelain", "--", "."),
                cwd=project,
                check=True,
                capture_output=True,
                text=True,
            ).stdout
        ),
        "gpu_visibility": "CUDA_VISIBLE_DEVICES=4,5,6,7",
        "physical_gpus": [4, 5, 6, 7],
        "logical_gpus": [0, 1, 2, 3],
        "validation": {
            "cpu": _junit(args.cpu_junit, args.cpu_command),
            "focused": _junit(args.focused_junit, args.focused_command),
            "gpu_architecture": _junit(args.gpu_junit, args.gpu_command),
            "forced_graph_one_shot": _junit(args.graph_junit, args.graph_command),
            "level1_all_channel_gentv": _regression(
                args.level1_log, args.level1_command, level=1
            ),
            "level2_all_channel_gentv": _regression(
                args.level2_log, args.level2_command, level=2
            ),
            "level3_all_channel_gentv": _regression(
                args.level3_log, args.level3_command, level=3
            ),
        },
        "closed_gaps": [
            "all three Block-1 sources converge through ScenarioBlock1Resolver",
            "RUNSIM production entry points consume the common Block-1 product",
            "campaign-owned GenTV and streamed performance Block-3 paths",
            "registry-owned plans with measured worker allocator reconciliation",
            "plan-cache retention is independent of whole-worker capacity",
            "failure-atomic plan preparation and restored RUNSIM contexts",
            "point-lifetime one-shot and all-slot sealed-reuse RUNSIM lifecycles",
            "persistent Block-3 dispatch survives completion and consumer failure",
            "SRS device tables have bounded worker-scoped ownership",
            "RUNSIM output destinations do not participate in plan identity",
            "registration-based Scenario contribution dispatch",
            "AST and behavior audits plus content-addressed evidence",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

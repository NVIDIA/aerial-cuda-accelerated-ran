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

"""Report source cognitive complexity and enforce the maximum of 20."""

from __future__ import annotations

import argparse
import ast
import json
from importlib.metadata import version
from pathlib import Path

from complexipy import file_complexity

MAXIMUM_ALLOWED = 20


def _scan_source(source_root: Path) -> dict[str, object]:
    functions: list[dict[str, object]] = []
    errors: list[dict[str, str]] = []
    paths = sorted(source_root.rglob("*.py"))
    if not paths:
        errors.append({"path": ".", "error": "no Python source files found"})
    for path in paths:
        relative = path.relative_to(source_root).as_posix()
        try:
            ast.parse(path.read_text(encoding="utf-8"), filename=relative)
            result = file_complexity(str(path), check_script=True, no_ignore=True)
        except Exception as error:
            errors.append({"path": relative, "error": str(error)})
            continue
        for function in result.functions:
            functions.append(
                {
                    "path": relative,
                    "function": function.name,
                    "complexity": function.complexity,
                    "line_start": function.line_start,
                    "line_end": function.line_end,
                }
            )
    return {
        "tool": f"complexipy {version('complexipy')}",
        "maximum_allowed": MAXIMUM_ALLOWED,
        "source_files": len(paths),
        "functions": functions,
        "violations": [row for row in functions if row["complexity"] > MAXIMUM_ALLOWED],
        "errors": errors,
    }


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("report", "check"), default="check")
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "src",
    )
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    args.source_root = args.source_root.resolve()
    args.output_root = args.output_root.resolve()
    if not args.source_root.is_dir():
        parser.error("--source-root must be an existing source directory")
    if args.output_root.is_relative_to(args.source_root):
        parser.error("--output-root must be outside the source directory")
    return args


def main() -> int:
    args = _parse_arguments()
    report = _scan_source(args.source_root)
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "complexity.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    violations = len(report["violations"])
    errors = len(report["errors"])
    print(
        f"{report['source_files']} source files; {violations} above 20; {errors} errors"
    )
    if errors:
        return 2
    return int(args.mode == "check" and violations > 0)


if __name__ == "__main__":
    raise SystemExit(main())

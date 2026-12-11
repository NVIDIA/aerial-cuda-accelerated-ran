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

"""Report dedicated test ownership, execution evidence and assertion review candidates."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

_SUITES = {"unit", "integration", "regression", "architecture"}
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def _test_functions(tree: ast.Module) -> list:
    """Count discoverable definitions, excluding nested functions and helpers."""
    functions = []
    for node in tree.body:
        if isinstance(node, _FUNCTIONS) and node.name.startswith("test_"):
            functions.append(node)
        elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            functions.extend(
                child
                for child in node.body
                if isinstance(child, _FUNCTIONS) and child.name.startswith("test_")
            )
    return functions


def _has_behavior(tree: ast.Module) -> bool:
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            if isinstance(node.value.value, str):
                continue
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            continue
        if not isinstance(node, ast.Pass):
            return True
    return False


def _review_candidates(relative: str, functions: list) -> list[dict]:
    candidates = []
    for function in functions:
        reasons = set()
        body_nodes = [
            node for statement in function.body for node in ast.walk(statement)
        ]
        if not any(isinstance(node, (ast.Assert, ast.Call)) for node in body_nodes):
            reasons.add("no direct checks")
        for node in ast.walk(function):
            if isinstance(node, ast.Call):
                call = ast.unparse(node.func)
                if call in {"ast.parse", "inspect.getsource"}:
                    reasons.add("source inspection")
            if isinstance(node, ast.Assert):
                expression = node.test
                if isinstance(expression, ast.Constant):
                    reasons.add("constant assertion")
                elif isinstance(expression, ast.Compare):
                    operands = [expression.left, *expression.comparators]
                    if (
                        len(operands) == 2
                        and ast.dump(operands[0]) == ast.dump(operands[1])
                        and not any(
                            isinstance(child, ast.Call)
                            for child in ast.walk(expression)
                        )
                    ):
                        reasons.add("self comparison")
                    if "line_count" in ast.unparse(expression):
                        reasons.add("line-count limit")
        for reason in sorted(reasons):
            candidates.append(
                {
                    "path": relative,
                    "test": function.name,
                    "line": function.lineno,
                    "reason": reason,
                }
            )
    return candidates


def _coverage_files(coverage: dict | None, root: Path) -> dict:
    if coverage is None:
        return {}
    if not isinstance(coverage, dict) or not isinstance(coverage.get("files"), dict):
        raise ValueError("coverage JSON must contain a files object")
    files = {}
    for name, data in coverage["files"].items():
        path = Path(name)
        if path.is_absolute():
            if not path.is_relative_to(root):
                continue
            path = path.relative_to(root)
        if not isinstance(data, dict) or not isinstance(data.get("summary"), dict):
            raise ValueError(f"coverage file {name} must contain a summary object")
        files[path.as_posix()] = {
            "summary": data["summary"],
            "missing_lines": data.get("missing_lines", []),
            "missing_branches": data.get("missing_branches", []),
        }
    return files


def build_inventory(project_root: Path, coverage: dict | None = None) -> dict:
    """Build a static inventory without importing numerical modules or tests."""
    root = project_root.resolve()
    source_root = root / "src/aerial_lls"
    if not source_root.is_dir():
        raise ValueError(f"missing source directory: {source_root}")
    evidence = _coverage_files(coverage, root)
    owners = {}
    for base, prefix in ((source_root, Path()), (root / "tools", Path("tools"))):
        for source in sorted(base.rglob("*.py")):
            owner = prefix / source.relative_to(base)
            test = Path("tests/unit") / owner.parent / f"test_{owner.name}"
            owners[test.as_posix()] = source

    tests = {}
    errors = []
    candidates = []
    suites = {name: 0 for name in sorted(_SUITES)}
    for test in sorted((root / "tests").rglob("test_*.py")):
        relative = test.relative_to(root)
        if "fixtures" in relative.parts or "__pycache__" in relative.parts:
            continue
        name = relative.as_posix()
        functions = _test_functions(ast.parse(test.read_text(), filename=name))
        tests[name] = len(functions)
        suite = relative.parts[1]
        if suite not in _SUITES:
            errors.append(
                f"{name}: choose unit, integration, regression or architecture"
            )
        else:
            suites[suite] += len(functions)
        if suite == "unit":
            if name not in owners:
                errors.append(f"{name}: no matching source module")
            if not functions:
                errors.append(f"{name}: no test definitions")
        candidates.extend(_review_candidates(name, functions))

    modules = []
    for test, source in sorted(owners.items(), key=lambda item: str(item[1])):
        relative = source.relative_to(root).as_posix()
        if test in tests:
            status = "present" if tests[test] else "empty"
        else:
            tree = ast.parse(source.read_text(), filename=relative)
            status = "missing" if _has_behavior(tree) else "no_behavior"
        modules.append(
            {
                "source": relative,
                "unit_test": test,
                "status": status,
                "test_definitions": tests.get(test, 0),
                "coverage": evidence.get(relative),
            }
        )
    return {
        "schema_version": 1,
        "execution_coverage_supplied": coverage is not None,
        "summary": {
            "source_modules": len(modules),
            "dedicated_unit_modules": sum(m["status"] == "present" for m in modules),
            "missing_unit_modules": sum(m["status"] == "missing" for m in modules),
            "test_modules": len(tests),
            "test_definitions": sum(tests.values()),
            "suites": suites,
        },
        "modules": modules,
        "review_candidates": candidates,
        "errors": sorted(errors),
    }


def render_markdown(report: dict) -> str:
    """Render gaps explicitly, without treating filenames as numerical assurance."""
    summary = report["summary"]
    lines = [
        "# Test inventory",
        "",
        f"{summary['dedicated_unit_modules']} dedicated unit modules; "
        f"{summary['missing_unit_modules']} source modules without dedicated unit tests.",
        "",
        "Static test definitions are not parametrized pytest item counts. "
        "A missing unit file does not mean a module is unexecuted or untested.",
        "",
        (
            "Execution coverage supplied; missing entries remain unknown."
            if report["execution_coverage_supplied"]
            else "No execution coverage supplied."
        ),
        "",
        "| Source | Canonical unit test | Status | Execution coverage |",
        "|---|---|---|---|",
    ]
    for module in report["modules"]:
        coverage = module["coverage"]
        percent = (
            None if coverage is None else coverage["summary"].get("percent_covered")
        )
        rendered = "unknown" if percent is None else f"{percent:.1f}%"
        lines.append(
            f"| {module['source']} | {module['unit_test']} | {module['status']} | {rendered} |"
        )
    lines += [
        "",
        "## Assertion review candidates",
        "",
        "These heuristics are not proof of low-value tests. Check whether each "
        "assertion catches a real regression or enforces a justified architecture rule.",
        "",
    ]
    lines.extend(
        f"- {row['path']}:{row['line']} `{row['test']}`: {row['reason']}"
        for row in report["review_candidates"]
    )
    if report["errors"]:
        lines += ["", "## Layout errors", ""]
        lines.extend(f"- {error}" for error in report["errors"])
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--coverage-json", type=Path)
    args = parser.parse_args(argv)
    try:
        coverage = (
            json.loads(args.coverage_json.read_text()) if args.coverage_json else None
        )
        report = build_inventory(args.project_root, coverage)
    except (OSError, ValueError, SyntaxError) as error:
        parser.error(str(error))
    if args.output_root:
        args.output_root.mkdir(parents=True, exist_ok=True)
        (args.output_root / "tests.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        (args.output_root / "tests.md").write_text(render_markdown(report))
    print(json.dumps(report["summary"], sort_keys=True))
    for error in report["errors"]:
        print(error)
    return int(bool(report["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())

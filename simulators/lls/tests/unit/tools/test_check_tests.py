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

"""Exercise the inventory against small, independent source/test trees."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tests._paths import PROJECT_ROOT

CHECK = PROJECT_ROOT / "tools/check_tests.py"


def _write(root: Path, relative: str, source: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source)


def _run(
    root: Path, *, coverage: dict[str, Any] | None = None
) -> tuple[subprocess.CompletedProcess[str], dict[str, Any], str]:
    output = root / "report"
    command = [
        sys.executable,
        str(CHECK),
        "--project-root",
        str(root),
        "--output-root",
        str(output),
    ]
    if coverage is not None:
        coverage_path = root / "coverage.json"
        coverage_path.write_text(json.dumps(coverage))
        command += ["--coverage-json", str(coverage_path)]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert (output / "tests.json").is_file(), result.stderr
    return (
        result,
        json.loads((output / "tests.json").read_text()),
        (output / "tests.md").read_text(),
    )


def test_canonical_owners_allow_duplicate_basenames(tmp_path: Path) -> None:
    for package in ("pdcch", "pusch"):
        _write(tmp_path, f"src/aerial_lls/{package}/config.py", "VALUE = 1\n")
        _write(
            tmp_path,
            f"tests/unit/{package}/test_config.py",
            "def test_value():\n    assert 1 == 1\n",
        )
    _write(tmp_path, "tools/check_types.py", "VALUE = 1\n")
    _write(
        tmp_path,
        "tests/unit/tools/test_check_types.py",
        "def test_rejects_bad_input():\n    assert True\n",
    )
    result, report, _ = _run(tmp_path)
    assert result.returncode == 0, result.stderr
    assert {m["source"]: m["unit_test"] for m in report["modules"]} == {
        "src/aerial_lls/pdcch/config.py": "tests/unit/pdcch/test_config.py",
        "src/aerial_lls/pusch/config.py": "tests/unit/pusch/test_config.py",
        "tools/check_types.py": "tests/unit/tools/test_check_types.py",
    }


def test_missing_unit_files_do_not_claim_missing_execution(tmp_path: Path) -> None:
    _write(tmp_path, "src/aerial_lls/noise.py", "def add_noise():\n    return 1\n")
    _write(tmp_path, "src/aerial_lls/__init__.py", '"""Empty package."""\n')
    result, report, markdown = _run(tmp_path)
    assert result.returncode == 0
    modules = {m["source"]: m for m in report["modules"]}
    assert modules["src/aerial_lls/noise.py"]["status"] == "missing"
    assert modules["src/aerial_lls/noise.py"]["coverage"] is None
    assert modules["src/aerial_lls/__init__.py"]["status"] == "no_behavior"
    assert "No execution coverage supplied" in markdown


@pytest.mark.parametrize("source", ["", "def helper():\n    return 1\n"])
def test_empty_unit_file_cannot_satisfy_ownership(tmp_path: Path, source: str) -> None:
    _write(tmp_path, "src/aerial_lls/noise.py", "VALUE = 1\n")
    _write(tmp_path, "tests/unit/test_noise.py", source)
    result, report, _ = _run(tmp_path)
    assert result.returncode == 1
    assert report["errors"] == ["tests/unit/test_noise.py: no test definitions"]
    assert report["modules"][0]["status"] == "empty"


def test_orphan_and_flat_tests_fail_with_actionable_paths(tmp_path: Path) -> None:
    _write(tmp_path, "src/aerial_lls/noise.py", "VALUE = 1\n")
    _write(tmp_path, "tests/unit/test_removed.py", "def test_removed():\n    pass\n")
    _write(tmp_path, "tests/test_old.py", "def test_old():\n    pass\n")
    result, report, _ = _run(tmp_path)
    assert result.returncode == 1
    assert report["errors"] == [
        "tests/test_old.py: choose unit, integration, regression or architecture",
        "tests/unit/test_removed.py: no matching source module",
    ]


def test_class_and_async_tests_count_but_helpers_do_not(tmp_path: Path) -> None:
    _write(tmp_path, "src/aerial_lls/noise.py", "VALUE = 1\n")
    _write(
        tmp_path,
        "tests/unit/test_noise.py",
        "class TestNoise:\n    def test_value(self):\n        assert True\n\nasync def test_async():\n    assert True\n\ndef helper():\n    def test_nested():\n        pass\n",
    )
    result, report, _ = _run(tmp_path)
    assert result.returncode == 0
    assert report["modules"][0]["test_definitions"] == 2


def test_source_inspection_is_a_review_candidate_not_a_failure(tmp_path: Path) -> None:
    _write(tmp_path, "src/aerial_lls/noise.py", "VALUE = 1\n")
    _write(
        tmp_path,
        "tests/architecture/test_imports.py",
        "import ast\nimport inspect\n\ndef test_import_direction():\n    ast.parse('VALUE = 1')\n\ndef test_source_spelling():\n    inspect.getsource(ast.parse)\n",
    )
    result, report, markdown = _run(tmp_path)
    assert result.returncode == 0
    assert [(r["test"], r["reason"]) for r in report["review_candidates"]] == [
        ("test_import_direction", "source inspection"),
        ("test_source_spelling", "source inspection"),
    ]
    assert "not proof of low-value tests" in markdown


def test_placeholders_and_tautologies_need_review(tmp_path: Path) -> None:
    _write(tmp_path, "src/aerial_lls/noise.py", "VALUE = 1\n")
    _write(
        tmp_path,
        "tests/unit/test_noise.py",
        "def test_placeholder():\n    pass\n\n"
        "def test_constant():\n    assert True\n\n"
        "def test_itself():\n    result = 1\n    assert result == result\n",
    )
    result, report, _ = _run(tmp_path)
    assert result.returncode == 0
    assert [(r["test"], r["reason"]) for r in report["review_candidates"]] == [
        ("test_placeholder", "no direct checks"),
        ("test_constant", "constant assertion"),
        ("test_itself", "self comparison"),
    ]


def test_repeated_calls_can_check_determinism(tmp_path: Path) -> None:
    _write(tmp_path, "src/aerial_lls/noise.py", "VALUE = 1\n")
    _write(
        tmp_path,
        "tests/unit/test_noise.py",
        "def test_deterministic():\n    assert draw(seed=1) == draw(seed=1)\n",
    )
    result, report, _ = _run(tmp_path)
    assert result.returncode == 0
    assert report["review_candidates"] == []


def test_coverage_preserves_zero_execution_and_missing_branches(tmp_path: Path) -> None:
    _write(tmp_path, "src/aerial_lls/noise.py", "VALUE = 1\n")
    _write(tmp_path, "src/aerial_lls/filter.py", "VALUE = 2\n")
    summary = {
        "covered_lines": 0,
        "num_statements": 1,
        "missing_lines": 1,
        "percent_covered": 0,
        "num_branches": 2,
        "covered_branches": 0,
        "missing_branches": 2,
    }
    result, report, markdown = _run(
        tmp_path,
        coverage={
            "files": {
                "src/aerial_lls/noise.py": {
                    "summary": summary,
                    "missing_lines": [1],
                    "missing_branches": [[1, 2], [1, 3]],
                }
            }
        },
    )
    assert result.returncode == 0
    modules = {m["source"]: m for m in report["modules"]}
    assert modules["src/aerial_lls/noise.py"]["coverage"] == {
        "summary": summary,
        "missing_lines": [1],
        "missing_branches": [[1, 2], [1, 3]],
    }
    assert modules["src/aerial_lls/filter.py"]["coverage"] is None
    assert "0.0%" in markdown


def test_invalid_coverage_document_fails_clearly(tmp_path: Path) -> None:
    _write(tmp_path, "src/aerial_lls/noise.py", "VALUE = 1\n")
    coverage = tmp_path / "coverage.json"
    coverage.write_text('{"files": []}')
    result = subprocess.run(
        [
            sys.executable,
            str(CHECK),
            "--project-root",
            str(tmp_path),
            "--coverage-json",
            str(coverage),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "coverage JSON must contain a files object" in result.stderr

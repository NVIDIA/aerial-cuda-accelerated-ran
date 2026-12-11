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

"""Static fences for reviewed architecture compatibility seams."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from aerial_lls.runtime import REFERENCE_HOST_NUMERICAL_EXCEPTIONS
from tests._paths import PROJECT_ROOT

ROOT = PROJECT_ROOT
SOURCE = ROOT / "src" / "aerial_lls"
INVENTORY = (
    ROOT
    / "tests"
    / "fixtures"
    / "governance"
    / "lls_architecture_exception_inventory.json"
)
NUMERICAL_ROOTS = (
    "bfw",
    "csirs",
    "pdcch",
    "pdsch",
    "prach",
    "pucch",
    "pusch",
    "srs",
    "ssb",
    "sim",
)


def _imports(path: Path) -> tuple[str, ...]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    values = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            values.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            values.append(node.module)
    return tuple(values)


def _relative(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def test_interop_namespace_contains_only_matlab_bridge() -> None:
    interop = SOURCE / "interop"
    assert {path.name for path in interop.iterdir() if path.is_dir()} == {"matlab"}

    violations: list[str] = []
    for path in SOURCE.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        references = [*_imports(path)]
        references.extend(
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        )
        for reference in references:
            if reference.startswith("aerial_lls.interop.") and not (
                reference == "aerial_lls.interop.matlab"
                or reference.startswith("aerial_lls.interop.matlab.")
            ):
                violations.append(f"{_relative(path)} -> {reference}")

    assert not violations, "unexpected interop namespace references:\n" + "\n".join(
        violations
    )


def test_numerical_packages_do_not_import_artifact_writers() -> None:
    document = json.loads(INVENTORY.read_text(encoding="utf-8"))
    allowed = {entry["path"] for entry in document["direct_writer_exceptions"]}
    violations = []
    for root_name in NUMERICAL_ROOTS:
        for path in (SOURCE / root_name).rglob("*.py"):
            relative = _relative(path)
            if "/catalogs/" in relative or relative in allowed:
                continue
            imports = _imports(path)
            forbidden = tuple(
                value
                for value in imports
                if value == "h5py"
                or value.startswith("aerial_lls.artifacts")
                or ".artifacts.hdf5_write" in value
            )
            if forbidden:
                violations.append((relative, forbidden))
    assert not violations


def test_exception_records_have_no_empty_justification() -> None:
    document = json.loads(INVENTORY.read_text(encoding="utf-8"))
    records = tuple(document["direct_writer_exceptions"])
    for record in records:
        for field in ("owner", "reason", "evidence", "retirement_condition"):
            assert str(record[field]).strip(), (record["path"], field)

    for record in document["host_numerical_exceptions"]:
        for field in (
            "name",
            "owner",
            "reason",
            "evidence",
            "retirement_condition",
        ):
            assert str(record[field]).strip(), (record["name"], field)
        assert record["paths"], record["name"]
        assert record["modes"], record["name"]
        for relative in record["paths"]:
            assert (ROOT / relative).is_file(), (record["name"], relative)

    assert {value.name for value in REFERENCE_HOST_NUMERICAL_EXCEPTIONS} == {
        record["name"] for record in document["host_numerical_exceptions"]
    }

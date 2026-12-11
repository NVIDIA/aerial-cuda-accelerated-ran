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

"""Fail-closed source-tree governance for architecture cleanup."""

from __future__ import annotations

import ast
import hashlib
import importlib
import inspect
import json
from collections import defaultdict
from fnmatch import fnmatchcase
from pathlib import Path

from tests._paths import PROJECT_ROOT

ROOT = PROJECT_ROOT
PACKAGE_ROOT = ROOT / "src" / "aerial_lls"
INVENTORY = json.loads(
    (
        ROOT
        / "tests/fixtures/governance/lls_source_governance_inventory_2026-08-25.json"
    ).read_text(encoding="utf-8")
)


def _absolute_imports(path: Path) -> tuple[str, ...]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    values: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            values.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            values.append(node.module)
    return tuple(values)


def _translated_sources() -> set[str]:
    markers = (
        "Generated with SMOP",
        "Executable line-to-line translation",
        "SMOP-derived runtime",
    )
    return {
        path.relative_to(PACKAGE_ROOT).as_posix()
        for path in PACKAGE_ROOT.rglob("*.py")
        if any(marker in path.read_text(encoding="utf-8")[:2048] for marker in markers)
    }


def _host_numerical_candidates() -> set[str]:
    """Discover host transfers, host decisions, and NumPy numerical islands."""

    scanned_packages = {"fronthaul", "pdcch", "prach", "sim", "ssb"}
    candidates: set[str] = set()
    for path in PACKAGE_ROOT.rglob("*.py"):
        relative = path.relative_to(PACKAGE_ROOT)
        if relative.parts[0] not in scanned_packages:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(
                node.func, ast.Attribute
            ):
                continue
            operation = node.func.attr
            kind: str | None = None
            if operation in {"cpu", "numpy", "item", "tolist"}:
                kind = operation
            elif operation in {
                "fft",
                "ifft",
                "fftshift",
                "ifftshift",
                "inv",
                "solve",
                "lstsq",
            }:
                base = ast.unparse(node.func.value)
                if base.startswith(("np.", "numpy.")):
                    kind = f"numpy-{operation}"
            if kind is not None:
                candidates.add(f"{relative.as_posix()}::{kind}")
    return candidates


def _path_layer(relative: Path, package_layer: dict[str, str]) -> str:
    rendered = relative.as_posix()
    for rule in INVENTORY.get("path_layer_rules", ()):
        if fnmatchcase(rendered, rule["glob"]):
            return str(rule["layer"])
    return package_layer[relative.parts[0]]


def _imported_path(imported: str) -> Path | None:
    parts = imported.split(".")
    if len(parts) < 2 or parts[0] != "aerial_lls":
        return None
    candidate = PACKAGE_ROOT.joinpath(*parts[1:]).with_suffix(".py")
    if candidate.is_file():
        return candidate.relative_to(PACKAGE_ROOT)
    package = PACKAGE_ROOT.joinpath(*parts[1:]) / "__init__.py"
    if package.is_file():
        return package.relative_to(PACKAGE_ROOT)
    return None


def test_layer_matrix_covers_packages_and_new_upward_edges_fail() -> None:
    layers = INVENTORY["dependency_layers"]
    order = {name: index for index, name in enumerate(INVENTORY["layer_order"])}
    package_layer = {
        package: layer for layer, packages in layers.items() for package in packages
    }
    installed = {
        path.name
        for path in PACKAGE_ROOT.iterdir()
        if path.is_dir() and path.name != "__pycache__"
    }
    assert set(package_layer) == installed

    upward: set[str] = set()
    for path in PACKAGE_ROOT.rglob("*.py"):
        relative = path.relative_to(PACKAGE_ROOT)
        source_package = relative.parts[0]
        if source_package not in package_layer:
            continue
        source_layer = _path_layer(relative, package_layer)
        for imported in _absolute_imports(path):
            target_relative = _imported_path(imported)
            if target_relative is None:
                continue
            target_package = target_relative.parts[0]
            if target_package not in package_layer:
                continue
            target_layer = _path_layer(target_relative, package_layer)
            if order[target_layer] > order[source_layer]:
                upward.add(f"{relative.as_posix()} -> {imported}")

    declared = set(INVENTORY["transitional_upward_imports"])
    assert upward <= declared, "new upward dependency edges:\n" + "\n".join(
        sorted(upward - declared)
    )
    assert declared <= upward, (
        "remove migrated upward dependency edges from the exact inventory:\n"
        + "\n".join(sorted(declared - upward))
    )
    assert len(upward) == int(INVENTORY["transitional_upward_import_count"])


def test_translated_source_manifest_is_exact_and_owned() -> None:
    declared = INVENTORY["translated_generated_sources"]
    assert _translated_sources() == set(declared)
    assert all(
        value["owner"] and value["generator"] and value["status"]
        for value in declared.values()
    )


def test_exact_duplicate_inventory_cannot_grow() -> None:
    hashes: dict[str, list[str]] = defaultdict(list)
    for path in PACKAGE_ROOT.rglob("*.py"):
        hashes[hashlib.sha256(path.read_bytes()).hexdigest()].append(
            path.relative_to(PACKAGE_ROOT).as_posix()
        )
    observed = {tuple(sorted(paths)) for paths in hashes.values() if len(paths) > 1}
    declared = {tuple(sorted(paths)) for paths in INVENTORY["exact_duplicate_groups"]}
    assert observed <= declared, "new exact duplicate groups:\n" + "\n".join(
        " | ".join(value) for value in sorted(observed - declared)
    )


def test_legacy_python_filename_allowlist_can_only_shrink() -> None:
    observed = {
        path.relative_to(PACKAGE_ROOT).as_posix()
        for path in PACKAGE_ROOT.rglob("*.py")
        if any(character.isupper() for character in path.stem)
    }
    declared = set(INVENTORY["legacy_python_filenames"])
    assert observed <= declared, "new MATLAB/CamelCase Python filenames:\n" + "\n".join(
        sorted(observed - declared)
    )


def test_relocated_serialization_helpers_use_typed_snake_case_modules() -> None:
    serialization = PACKAGE_ROOT / "artifacts" / "serialization"
    snake_case = {
        "force1d_array.py",
        "format_u32_struct.py",
        "save_carrier_chan_pars.py",
    }
    camel_case = {
        "force1dArray.py",
        "formatU32Struct.py",
        "saveCarrierChanPars.py",
    }

    assert all((serialization / name).is_file() for name in snake_case)
    assert not any((serialization / name).exists() for name in camel_case)

    module = importlib.import_module("aerial_lls.artifacts.serialization.force1d_array")
    signature = inspect.signature(module.force1dArray)
    assert signature.parameters["value"].annotation is not inspect.Signature.empty
    assert signature.return_annotation is not inspect.Signature.empty


def test_new_host_numerical_candidates_fail_closed() -> None:
    observed = _host_numerical_candidates()
    declared = set(INVENTORY["host_numerical_candidates"])
    assert observed <= declared, (
        "new unclassified host numerical candidates:\n"
        + "\n".join(sorted(observed - declared))
    )


def test_tv_and_launch_pattern_generators_do_not_read_retired_snapshots() -> None:
    assert not (PACKAGE_ROOT / "regression" / "cfg_asset.py").exists()
    retired = {
        "launch_patterns.json.gz",
        "perf_pattern_catalog.json",
        "perf_pattern_tv_tables.json",
        "ulmix_perf_pattern_tv_tables.json",
        "runsim_dlmix_harq_configs.json.gz",
        "runsim_ulmix_harq_configs.json.gz",
        "pusch_cfg_yaml_template.json",
    }
    violations: list[str] = []
    for path in PACKAGE_ROOT.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for name in sorted(retired):
            if name in text:
                violations.append(
                    f"{path.relative_to(PACKAGE_ROOT).as_posix()} -> {name}"
                )
    assert not violations, "runtime snapshot dependencies:\n" + "\n".join(violations)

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

"""Freeze the first-slice package layers and retirement inventories."""

from __future__ import annotations

import ast
import json
import re
import tomllib
from importlib import import_module
from pathlib import Path

from tests._paths import PROJECT_ROOT

ROOT = PROJECT_ROOT
PACKAGE_ROOT = ROOT / "src" / "aerial_lls"
INVENTORY = json.loads(
    (
        ROOT
        / "tests/fixtures/governance/lls_package_migration_inventory_2026-08-24.json"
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


def _module_aliases() -> set[str]:
    aliases: set[str] = set()
    for path in PACKAGE_ROOT.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if "sys.modules[__name__] =" in text:
            aliases.add(path.relative_to(PACKAGE_ROOT).as_posix())
    return aliases


def test_dependency_layer_matrix_covers_every_installed_package() -> None:
    layers = INVENTORY["dependency_layers"]
    declared = [name for values in layers.values() for name in values]
    assert len(declared) == len(set(declared))
    installed = {
        path.name
        for path in PACKAGE_ROOT.iterdir()
        if path.is_dir() and path.name != "__pycache__"
    }
    assert set(declared) == installed


def test_compatibility_alias_inventory_is_exact_and_cannot_grow() -> None:
    assert _module_aliases() == set(INVENTORY["module_aliases"])
    assert not INVENTORY["package_facades"]


def test_syspar_interop_bridges_are_fully_retired() -> None:
    assert not tuple((PACKAGE_ROOT / "interop").rglob("syspar_channels"))
    assert not INVENTORY["syspar_interop_bridges"]
    for channel in ("prach", "pucch", "pusch", "srs"):
        assert not tuple((PACKAGE_ROOT / channel).glob("*syspar*.py"))


def test_generated_source_inventory_is_exact_and_owned() -> None:
    discovered = {
        path.parent.relative_to(PACKAGE_ROOT).as_posix()
        for path in PACKAGE_ROOT.rglob("_generated/__init__.py")
    }
    declared = INVENTORY["generated_source_roots"]
    assert set(declared) == discovered
    assert all(
        value["owner"]
        and value["generator"]
        and value["source_revision"]
        and value["status"]
        for value in declared.values()
    )


def test_phase_zero_root_export_baseline_remains_historical_evidence() -> None:
    assert INVENTORY["phase_0_baselines"]["public_exports"] == [
        "BatchAxes",
        "ExecutionPolicy",
    ]


def test_commands_are_leaves_under_the_cli_owner() -> None:
    assert not (PACKAGE_ROOT / "cli").exists()
    assert (PACKAGE_ROOT / "test" / "__init__.py").is_file()
    violations: list[str] = []
    for path in PACKAGE_ROOT.rglob("*.py"):
        relative = path.relative_to(PACKAGE_ROOT).as_posix()
        if relative.startswith("test/"):
            continue
        for imported in _absolute_imports(path):
            if imported in {"aerial_lls.test", "aerial_lls.cli"} or imported.startswith(
                ("aerial_lls.test.", "aerial_lls.cli.")
            ):
                violations.append(f"{relative} -> {imported}")
    assert not violations, "production imports command modules:\n" + "\n".join(
        violations
    )


def test_regression_applications_do_not_import_commands() -> None:
    violations: list[str] = []
    for path in (PACKAGE_ROOT / "regression").rglob("*.py"):
        for imported in _absolute_imports(path):
            if imported in {"aerial_lls.test", "aerial_lls.cli"} or imported.startswith(
                ("aerial_lls.test.", "aerial_lls.cli.")
            ):
                violations.append(f"{path.relative_to(PACKAGE_ROOT)} -> {imported}")
    assert not violations


def test_launch_pattern_namespace_has_one_command_and_one_library_owner() -> None:
    assert not (PACKAGE_ROOT / "launch_patterns").exists()
    application_package = (
        PACKAGE_ROOT / "regression" / "launch_patterns" / "__init__.py"
    )
    assert application_package.is_file()
    command_names = {
        path.name
        for path in (PACKAGE_ROOT / "test").glob("*.py")
        if path.name.startswith(("genCfgTV_", "genLP_", "genLaunchPattern"))
        or path.name == "_launch_matlab_runtime.py"
    }
    assert not command_names
    assert (PACKAGE_ROOT / "test" / "genPerfPattern.py").is_file()


def test_retired_top_level_namespaces_and_root_commands_are_absent() -> None:
    for name in ("dlmix", "perf_pattern", "testcases", "ulmix"):
        assert not (PACKAGE_ROOT / name).exists()
    for name in ("genCfgTemplate.py", "runSim.py", "runSim_multiSlot.py"):
        assert not (PACKAGE_ROOT / name).exists()


def test_source_tree_contains_no_bytecode_caches() -> None:
    assert not tuple(PACKAGE_ROOT.rglob("__pycache__"))


def test_commands_expose_only_supported_root_options() -> None:
    supported = {
        "--lls-root",
        "--matlab-refgen-root",
        "--matlab-root",
        "--output-root",
        "--project-root",
        "--reference-tv-root",
        "--source-root",
    }
    violations: list[str] = []
    for root in (PACKAGE_ROOT, ROOT / "tests", ROOT / "tools"):
        for path in root.rglob("*.py"):
            source = path.read_text(encoding="utf-8")
            options = set(re.findall(r"--[a-z0-9-]+-root\b", source))
            for option in sorted(options - supported):
                violations.append(f"{path.relative_to(ROOT)} exposes {option}")
    assert not violations, "\n".join(violations)


def test_every_console_entrypoint_uses_the_canonical_test_namespace() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    scripts = project["project"]["scripts"]
    assert scripts
    assert all(target.startswith("aerial_lls.test.") for target in scripts.values())
    for target in scripts.values():
        module_name, function_name = target.split(":", 1)
        assert callable(getattr(import_module(module_name), function_name))

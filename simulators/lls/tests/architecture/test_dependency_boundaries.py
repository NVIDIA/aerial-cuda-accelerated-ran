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

"""Enforce the channel-neutral runtime dependency direction."""

from __future__ import annotations

import ast
import sys
import tomllib
from pathlib import Path

from tests._paths import PROJECT_ROOT

_CURRENT_PRODUCTION_DONOR_IMPORTERS: set[str] = set()

_APPROVED_PRODUCTION_IMPORT_ROOTS = {
    "aerial_lls",
    "cupy",
    "gpu3gppchan",
    "h5py",
    "matlab",  # Optional MATLAB Engine bridge.
    "matplotlib",
    "numpy",
    "pandas",
    "randomgen",
    "scipy",
    "tensorflow",  # Optional reference channel backend.
    "torch",
    "yaml",
}


_NUMERICAL_PACKAGE_ROOTS = {
    "bfw",
    "channel",
    "common",
    "csirs",
    "fec",
    "fronthaul",
    "pdcch",
    "pdsch",
    "prach",
    "pucch",
    "pusch",
    "rf",
    "runtime",
    "sim",
    "srs",
    "ssb",
}

_OBSERVER_PREFIXES = (
    "aerial_lls.artifacts",
    "aerial_lls.regression.applications",
    "aerial_lls.compliance",
    "aerial_lls.regression",
    "aerial_lls.test",
    "aerial_lls.cli",
    "aerial_lls.validation",
)

# Exact migration debt. Do not add package-wide exceptions here.
_TRANSITIONAL_REVERSE_IMPORTS: set[tuple[str, str]] = set()


def _absolute_imports(path: Path) -> tuple[str, ...]:
    tree = ast.parse(path.read_text(), filename=str(path))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            imported.append(node.module)
    return tuple(imported)


def _belongs_to(imported: str, package: str) -> bool:
    return imported == package or imported.startswith(package + ".")


def test_sources_import_only_owned_or_approved_packages() -> None:
    """Keep production, commands, and tests independent of sibling source trees."""

    package_root = PROJECT_ROOT / "src" / "aerial_lls"
    allowed = sys.stdlib_module_names | _APPROVED_PRODUCTION_IMPORT_ROOTS
    tooling = {"PIL", "complexipy", "ml", "pytest", "tests", "tools"}
    tooling.update(path.stem for path in (PROJECT_ROOT / "tools").rglob("*.py"))
    violations: list[str] = []
    for root in (package_root, PROJECT_ROOT / "tests", PROJECT_ROOT / "tools"):
        approved = allowed if root == package_root else allowed | tooling
        for path in root.rglob("*.py"):
            for imported in _absolute_imports(path):
                if imported.split(".", 1)[0] not in approved:
                    relative = path.relative_to(PROJECT_ROOT)
                    violations.append(f"{relative.as_posix()} -> {imported}")
    assert not violations, "unowned source imports:\n" + "\n".join(violations)


def test_imported_runtime_libraries_are_runtime_dependencies() -> None:
    """Ensure libraries imported by production code ship with the wheel."""

    project_root = PROJECT_ROOT
    project = tomllib.loads((project_root / "pyproject.toml").read_text())
    runtime_dependencies = {
        requirement.split("==", 1)[0].lower()
        for requirement in project["project"]["dependencies"]
    }
    assert {"randomgen", "scipy"} <= runtime_dependencies


def test_runtime_does_not_import_reference_or_channel_packages() -> None:
    runtime_root = PROJECT_ROOT / "src" / "aerial_lls" / "runtime"
    forbidden = ("aerial_lls.pusch", "aerial_lls.pdsch", "aerial_lls.test")
    for path in runtime_root.glob("*.py"):
        tree = ast.parse(path.read_text(), filename=str(path))
        imported: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                imported.append(node.module)
        assert not [name for name in imported if name.startswith(forbidden)], path


def test_numerical_packages_do_not_import_observer_layers() -> None:
    """Enforce the documented production dependency direction."""

    package_root = PROJECT_ROOT / "src" / "aerial_lls"
    observed: set[tuple[str, str]] = set()
    for path in package_root.rglob("*.py"):
        relative = path.relative_to(package_root)
        if relative.parts[0] not in _NUMERICAL_PACKAGE_ROOTS:
            continue
        # Channel-local catalogs own testcase selection and artifact-facing
        # adapters.  They are part of the top selection layer, not channel
        # numerical execution, despite living beside their owning channel.
        if len(relative.parts) > 1 and relative.parts[1] == "catalogs":
            continue
        for imported in _absolute_imports(path):
            if any(_belongs_to(imported, package) for package in _OBSERVER_PREFIXES):
                observed.add((relative.as_posix(), imported))

    unexpected = observed - _TRANSITIONAL_REVERSE_IMPORTS
    assert not unexpected, "new reverse production imports:\n" + "\n".join(
        f"{path} -> {target}" for path, target in sorted(unexpected)
    )
    stale = _TRANSITIONAL_REVERSE_IMPORTS - observed
    assert not stale, "remove migrated dependency exceptions:\n" + "\n".join(
        f"{path} -> {target}" for path, target in sorted(stale)
    )


def test_production_uses_shared_uci_fec_ownership() -> None:
    """Prevent callers from bypassing the neutral ``fec.uci`` package."""

    package_root = PROJECT_ROOT / "src" / "aerial_lls"
    legacy_modules = (
        "aerial_lls.pusch.polar_bit_types",
        "aerial_lls.pusch.polar_constants",
        "aerial_lls.pusch.uci_polar",
        "aerial_lls.pusch.uci_polar_decoder",
    )
    violations: list[str] = []
    for path in package_root.rglob("*.py"):
        relative = path.relative_to(package_root)
        if relative.parts[0] == "test":
            continue
        for imported in _absolute_imports(path):
            if any(_belongs_to(imported, module) for module in legacy_modules):
                violations.append(f"{relative.as_posix()} -> {imported}")
    assert not violations, "legacy UCI FEC imports:\n" + "\n".join(violations)


def test_pdsch_and_pusch_use_shared_ldpc_and_pxsch_ownership() -> None:
    """Keep exact coding and shared bit processing out of channel packages."""

    package_root = PROJECT_ROOT / "src" / "aerial_lls"
    retired_channel_modules = {
        "LDPC_decode.py",
        "LDPC_encode.py",
        "block_desegment.py",
        "build_freq_scrambling_sequence.py",
        "code_block_segment.py",
        "compute_check.py",
        "compute_core_pairity.py",
        "compute_ext_pairity.py",
        "derate_match.py",
        "derive_coding_main.py",
        "descramble_bits.py",
        "layer_mapping_nr.py",
        "load_Tanner.py",
        "modulate_bits.py",
        "rate_match.py",
        "scramble_bits.py",
    }
    for channel in ("pdsch", "pusch"):
        present = {
            path.name
            for path in (package_root / channel).glob("*.py")
            if path.name in retired_channel_modules
        }
        assert not present, (
            f"{channel} retains shared coding modules: {sorted(present)}"
        )

    assert not (package_root / "common" / "ldpc.py").exists()
    assert (package_root / "fec" / "ldpc" / "__init__.py").is_file()
    for module in (
        "coding.py",
        "descrambling.py",
        "frequency_scrambling.py",
        "mapping.py",
        "modulation.py",
        "scrambling.py",
    ):
        assert (package_root / "common" / "pxsch" / module).is_file(), module

    forbidden_prefixes = tuple(
        f"aerial_lls.{channel}.{Path(module).stem}"
        for channel in ("pdsch", "pusch")
        for module in retired_channel_modules
    ) + ("aerial_lls.common.ldpc",)
    violations: list[str] = []
    for path in package_root.rglob("*.py"):
        relative = path.relative_to(package_root)
        for imported in _absolute_imports(path):
            if any(_belongs_to(imported, prefix) for prefix in forbidden_prefixes):
                violations.append(f"{relative.as_posix()} -> {imported}")
    assert not violations, "retired shared-coding imports:\n" + "\n".join(violations)

    for path in (package_root / "fec" / "ldpc").glob("*.py"):
        imported = _absolute_imports(path)
        assert not [
            name
            for name in imported
            if _belongs_to(name, "aerial_lls.pdsch")
            or _belongs_to(name, "aerial_lls.pusch")
        ], path


def test_retired_central_testcase_namespace_has_no_importers() -> None:
    """Keep the removed central ``testcases`` namespace from returning."""

    package_root = PROJECT_ROOT / "src" / "aerial_lls"
    violations: list[str] = []
    for path in package_root.rglob("*.py"):
        relative = path.relative_to(package_root)
        if relative.parts[0] == "test":
            continue
        for imported in _absolute_imports(path):
            if _belongs_to(imported, "aerial_lls.testcases"):
                violations.append(f"{relative.as_posix()} -> {imported}")
    assert not violations, "central testcase imports:\n" + "\n".join(violations)


def test_donor_package_is_absent_and_has_no_production_importers() -> None:
    """Keep the completed donor migration from regressing."""

    package_root = PROJECT_ROOT / "src" / "aerial_lls"
    assert not (package_root / "_donor").exists()

    importers: set[str] = set()
    for path in package_root.rglob("*.py"):
        relative = path.relative_to(package_root)
        if relative.parts[0] in {"_donor", "test"}:
            continue
        if any(
            name.startswith("aerial_lls._donor") for name in _absolute_imports(path)
        ):
            importers.add(relative.as_posix())

    unexpected = importers - _CURRENT_PRODUCTION_DONOR_IMPORTERS
    assert not unexpected, f"new production donor imports: {sorted(unexpected)}"
    assert importers == _CURRENT_PRODUCTION_DONOR_IMPORTERS


def test_literal_dynamic_module_targets_exist() -> None:
    """Catch missing compatibility leaves hidden behind runtime imports."""

    package_root = PROJECT_ROOT / "src" / "aerial_lls"
    missing: list[str] = []
    for path in package_root.rglob("*.py"):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not node.args:
                continue
            function_name = (
                node.func.id
                if isinstance(node.func, ast.Name)
                else node.func.attr
                if isinstance(node.func, ast.Attribute)
                else ""
            )
            module = node.args[0]
            if (
                function_name not in {"_required", "import_module"}
                or not isinstance(module, ast.Constant)
                or not isinstance(module.value, str)
                or not module.value.startswith("aerial_lls.")
            ):
                continue
            relative = Path(*module.value.split(".")[1:])
            if not (
                (package_root / relative).with_suffix(".py").is_file()
                or (package_root / relative / "__init__.py").is_file()
            ):
                missing.append(
                    f"{path.relative_to(package_root)}:{node.lineno}: {module.value}"
                )
    assert not missing, "missing dynamic module targets:\n" + "\n".join(missing)


def test_retired_internal_namespace_vocabulary_is_absent() -> None:
    """Keep migration-provenance directories out of installed source."""

    package_root = PROJECT_ROOT / "src" / "aerial_lls"
    forbidden_names = {"_compat", "_kernels", "_runtime", "_standalone"}
    assert not [
        path.relative_to(package_root).as_posix()
        for path in package_root.rglob("*")
        if path.is_dir() and path.name in forbidden_names
    ]

    assert not [
        path.relative_to(package_root).as_posix()
        for path in package_root.rglob("_generated")
        if path.is_dir()
    ]


def test_channel_numerics_do_not_import_other_physical_channels() -> None:
    """Keep shared math neutral and cross-channel references on explicit leaves."""

    package_root = PROJECT_ROOT / "src" / "aerial_lls"
    channels = {
        "bfw",
        "csirs",
        "pdcch",
        "pdsch",
        "prach",
        "pucch",
        "pusch",
        "srs",
        "ssb",
    }
    nonnumerical = {
        "__init__.py",
        "config.py",
        "config_catalog.py",
        "contracts.py",
        "pdu.py",
        "performance.py",
        "performance_config.py",
        "workflow.py",
    }
    reference_dependencies = {
        ("bfw/dependencies.py", "aerial_lls.srs.tables"),
        ("pdsch/detector.py", "aerial_lls.csirs.remapping"),
        ("pdsch/waveform.py", "aerial_lls.csirs.remapping"),
    }
    observed: set[tuple[str, str]] = set()
    for channel in sorted(channels):
        for path in (package_root / channel).rglob("*.py"):
            relative = path.relative_to(package_root)
            if "catalogs" in relative.parts or path.name in nonnumerical:
                continue
            for imported in _absolute_imports(path):
                parts = imported.split(".")
                if (
                    len(parts) > 1
                    and parts[0] == "aerial_lls"
                    and parts[1] in channels
                    and parts[1] != channel
                ):
                    observed.add((relative.as_posix(), imported))
    unexpected = observed - reference_dependencies
    assert not unexpected, "cross-channel numerical imports:\n" + "\n".join(
        f"{path} -> {target}" for path, target in sorted(unexpected)
    )
    stale = reference_dependencies - observed
    assert not stale, "remove unused cross-channel reference declarations: " + repr(
        stale
    )


def test_simulation_phase_six_layout_has_no_flat_driver_aggregates() -> None:
    package_root = PROJECT_ROOT / "src" / "aerial_lls"
    simulation = package_root / "sim"
    for package in ("session", "topology", "control", "drivers", "slots", "runsim"):
        assert (simulation / package / "__init__.py").is_file(), package
    retired = {
        "downlink_driver.py",
        "prach_driver.py",
        "pucch_driver.py",
        "pusch_driver.py",
        "srs_driver.py",
        "bfw_driver.py",
        "driver_contract.py",
        "runsim_driver.py",
    }
    assert not retired.intersection(path.name for path in simulation.glob("*.py"))
    common = (simulation / "drivers" / "downlink" / "common.py").read_text()
    assert 'workflow.channel == "' not in common

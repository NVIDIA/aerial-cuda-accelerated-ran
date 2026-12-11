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

"""Governance and compatibility contracts for installed aerial_lls resources."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import aerial_lls
from aerial_lls.package_data import (
    iter_resources,
    resource_directory,
    resource_exists,
    resource_inventory,
    resource_path,
    resource_spec,
    validate_resources,
)

RETIRED_PACKAGED_CONFIGURATIONS = (
    "tc7201_semantic_manifest.json",
    "tc7293_semantic_manifest.json",
    "tc7501_semantic_manifest.json",
    "tc7868_semantic_manifest.json",
    "tc7912_performance_manifest.json",
    "tc7992_performance_manifest.json",
    "csirs_level1_catalog.json",
    "pdcch_level1_catalog.json",
    "pdsch_level1_manifest_catalog.json",
    "pusch_level1_manifest_catalog.json",
    "pusch_level2_manifest_catalog.json",
    "ssb_level1_manifest_catalog.json",
    "tc7001_performance_manifest.json",
    "launch_patterns.json.gz",
    "perf_pattern_catalog.json",
    "perf_pattern_tv_tables.json",
    "ulmix_perf_pattern_tv_tables.json",
    "runsim_dlmix_harq_configs.json.gz",
    "runsim_ulmix_harq_configs.json.gz",
    "pusch_cfg_yaml_template.json",
)


def test_registry_declares_every_packaged_asset_exactly_once() -> None:
    package_root = Path(aerial_lls.__file__).parent
    data_root = package_root / "data"
    actual = {
        path.relative_to(data_root).as_posix()
        for path in data_root.rglob("*")
        if path.is_file() and path.name != "resource_registry.json"
    }
    specs = resource_inventory()
    declared = {spec.path for spec in specs}
    assert len(declared) == len(specs)
    assert actual == declared


def test_every_resource_has_schema_owner_provenance_and_valid_checksum() -> None:
    expected_categories = {
        "reference_docs",
        "manifests/assurance",
        "receiver_tables",
        "perf_pattern",
        "runsim",
        "standards/ldpc",
        "phy_abstraction",
    }
    specs = resource_inventory()
    assert {spec.category for spec in specs} == expected_categories
    assert all(spec.content_schema for spec in specs)
    assert all(spec.owner for spec in specs)
    assert all(spec.provenance_source for spec in specs)
    assert all(spec.provenance_generator for spec in specs)
    assert validate_resources() == ()


def test_legacy_and_canonical_resource_names_resolve_identically() -> None:
    spec = resource_spec("pxsch_tables.json")
    canonical = resource_path(spec.path)
    assert resource_path(spec.key).read_bytes() == canonical.read_bytes()
    assert resource_path(f"data/{spec.key}").read_bytes() == canonical.read_bytes()
    assert resource_path(f"data/{spec.path}").read_bytes() == canonical.read_bytes()
    assert (
        resource_path(f"aerial_lls.data/{spec.key}").read_bytes()
        == canonical.read_bytes()
    )


@pytest.mark.parametrize(
    "category", sorted({spec.category for spec in resource_inventory()})
)
def test_resource_category_directories_contain_their_declared_assets(
    category: str,
) -> None:
    directory = resource_directory(category)
    for spec in iter_resources(category):
        assert (
            directory.joinpath(Path(spec.path).name).read_bytes()
            == resource_path(spec.key).read_bytes()
        )


def test_authored_resource_directories_resolve_centrally() -> None:
    assert (
        resource_directory("perf_pattern")
        .joinpath("perf_pattern_helper.yaml")
        .is_file()
    )
    assert resource_directory("runsim").joinpath("cfg_list.yaml").is_file()
    with pytest.raises(KeyError, match="unknown aerial_lls resource category"):
        resource_directory("not-a-category")


def test_resource_queries_fail_closed() -> None:
    assert resource_exists("pxsch_tables.json")
    assert not any(resource_exists(name) for name in RETIRED_PACKAGED_CONFIGURATIONS)
    assert not resource_exists("pusch_level1_config_table.json")
    assert not resource_exists("not-a-real-resource.json")
    with pytest.raises(KeyError, match="unknown aerial_lls packaged resource"):
        resource_path("not-a-real-resource.json")


def test_production_has_no_dependency_on_retired_configuration_oracles() -> None:
    package_root = Path(aerial_lls.__file__).parent
    violations = []
    for path in package_root.rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        for name in RETIRED_PACKAGED_CONFIGURATIONS:
            if name in source:
                violations.append(f"{path.relative_to(package_root)}: {name}")
    assert not violations, "retired configuration-oracle dependencies:\n" + "\n".join(
        violations
    )


def test_category_iteration_is_stable_and_prefix_aware() -> None:
    tables = tuple(iter_resources("receiver_tables"))
    assert tables
    assert all(spec.category == "receiver_tables" for spec in tables)
    assert tuple(iter_resources()) == resource_inventory()


def test_production_resource_access_uses_the_central_resolver() -> None:
    package_root = Path(aerial_lls.__file__).parent
    violations: list[str] = []
    for path in package_root.rglob("*.py"):
        if path.name == "package_data.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.ImportFrom)
                and node.module == "importlib.resources"
                and any(alias.name == "files" for alias in node.names)
            ):
                violations.append(f"{path.relative_to(package_root)}:{node.lineno}")
            if isinstance(node, ast.Import) and any(
                alias.name == "importlib.resources" for alias in node.names
            ):
                violations.append(f"{path.relative_to(package_root)}:{node.lineno}")
            if (
                isinstance(node, ast.BinOp)
                and isinstance(node.op, ast.Div)
                and isinstance(node.right, ast.Constant)
                and node.right.value == "data"
            ):
                violations.append(f"{path.relative_to(package_root)}:{node.lineno}")
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "joinpath"
                and any(
                    isinstance(argument, ast.Constant) and argument.value == "data"
                    for argument in node.args
                )
            ):
                violations.append(f"{path.relative_to(package_root)}:{node.lineno}")
    assert not violations, "direct packaged-resource access:\n" + "\n".join(violations)

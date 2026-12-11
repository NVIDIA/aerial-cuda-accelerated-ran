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

"""Package bootstrap tests."""

import ast
import subprocess
import sys
from importlib import import_module
from pathlib import Path

import pytest

import aerial_lls
from tests._paths import PROJECT_ROOT

ROOT = PROJECT_ROOT

PUBLIC_API_CHANGESET = (
    "examples/run_custom_scenario.py",
    "examples/run_downlink_scenario.py",
    "examples/run_multislot_scenario.py",
    "examples/run_ulmix_case.py",
    "src/aerial_lls/__init__.py",
    "src/aerial_lls/authoring.py",
    "src/aerial_lls/compatibility.py",
    "src/aerial_lls/sim/scenario.py",
    "src/aerial_lls/sim/session/scenario_execution.py",
    "tests/integration/api/test_api_support_completion.py",
    "tests/architecture/test_architecture_improvement_contracts.py",
    "tests/integration/cli/test_examples.py",
    "tests/integration/packaging/test_package.py",
    "tests/architecture/test_package_migration_inventory.py",
    "tests/integration/sim/test_scenario_execution.py",
)

SPDX_COPYRIGHT = (
    "# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & "
    "AFFILIATES. All rights reserved."
)

EXPECTED_ROOT_EXPORTS = (
    "Carrier",
    "Grid",
    "Scenario",
    "Pusch",
    "Prach",
    "Pucch",
    "Srs",
    "Ssb",
    "Pdcch",
    "Pdsch",
    "Csirs",
    "Bfw",
    "AwgnRadioLink",
    "TdlRadioLink",
    "CdlRadioLink",
    "Cell",
    "Gnb",
    "Du",
    "RadioUnit",
    "Ue",
)

CANONICAL_ROOT_EXPORTS = {
    "Carrier": ("aerial_lls.sim.topology.config", "Carrier"),
    "Grid": ("aerial_lls.sim.topology.config", "Grid"),
    "Scenario": ("aerial_lls.sim.scenario", "Scenario"),
    "Pusch": ("aerial_lls.sim.topology.channels", "Pusch"),
    "Prach": ("aerial_lls.sim.topology.channels", "Prach"),
    "Pucch": ("aerial_lls.sim.topology.channels", "Pucch"),
    "Srs": ("aerial_lls.sim.topology.channels", "Srs"),
    "Ssb": ("aerial_lls.sim.topology.channels", "Ssb"),
    "Pdcch": ("aerial_lls.sim.topology.channels", "Pdcch"),
    "Pdsch": ("aerial_lls.sim.topology.channels", "Pdsch"),
    "Csirs": ("aerial_lls.sim.topology.channels", "Csirs"),
    "Bfw": ("aerial_lls.sim.topology.channels", "Bfw"),
    "AwgnRadioLink": ("aerial_lls.sim.topology.entities", "AwgnRadioLink"),
    "TdlRadioLink": ("aerial_lls.sim.topology.entities", "TdlRadioLink"),
    "CdlRadioLink": ("aerial_lls.sim.topology.entities", "CdlRadioLink"),
    "Cell": ("aerial_lls.sim.topology.entities", "Cell"),
    "Gnb": ("aerial_lls.sim.topology.entities", "Gnb"),
    "Du": ("aerial_lls.sim.topology.entities", "Du"),
    "RadioUnit": ("aerial_lls.sim.topology.entities", "RadioUnit"),
    "Ue": ("aerial_lls.sim.topology.entities", "Ue"),
}


def test_package_has_distinct_identity() -> None:
    assert aerial_lls.__version__ == "0.1.0"
    assert aerial_lls.__name__ == "aerial_lls"


def test_package_dunders_precede_imports() -> None:
    module = ast.parse((ROOT / "src/aerial_lls/__init__.py").read_text())
    first_import = min(
        index
        for index, statement in enumerate(module.body)
        if isinstance(statement, (ast.Import, ast.ImportFrom))
    )
    assignments = {
        target.id: index
        for index, statement in enumerate(module.body)
        if isinstance(statement, ast.Assign)
        for target in statement.targets
        if isinstance(target, ast.Name)
    }

    assert assignments["__all__"] < first_import
    assert assignments["__version__"] < first_import


def test_public_api_changeset_has_spdx_headers() -> None:
    missing = [
        path
        for path in PUBLIC_API_CHANGESET
        if (ROOT / path).read_text().splitlines()[0] != SPDX_COPYRIGHT
    ]

    assert not missing


def test_root_exports_exact_scenario_authoring_allowlist() -> None:
    assert tuple(aerial_lls.__all__) == EXPECTED_ROOT_EXPORTS
    assert not {"BatchAxes", "ExecutionPolicy", "research", "primitives"} & set(
        aerial_lls.__all__
    )


def test_root_exports_are_canonical_class_objects() -> None:
    for name, (module_name, attribute_name) in CANONICAL_ROOT_EXPORTS.items():
        canonical = getattr(import_module(module_name), attribute_name)
        assert getattr(aerial_lls, name) is canonical


def test_root_public_names_appear_in_dir() -> None:
    assert set(EXPECTED_ROOT_EXPORTS) <= set(dir(aerial_lls))


def test_root_has_no_unreviewed_discoverable_names() -> None:
    discoverable = {name for name in dir(aerial_lls) if not name.startswith("_")}

    assert discoverable == set(EXPECTED_ROOT_EXPORTS)


def test_unknown_root_attribute_raises_attribute_error() -> None:
    with pytest.raises(AttributeError, match="not_a_public_api"):
        missing = aerial_lls.not_a_public_api
        assert missing is None


def test_root_import_and_attribute_resolution_do_not_load_sim_api(
    tmp_path: Path,
) -> None:
    script = """
import sys
import aerial_lls
assert "aerial_lls.sim.api" not in sys.modules
assert aerial_lls.Carrier.__name__ == "Carrier"
assert "aerial_lls.sim.api" not in sys.modules
assert set(aerial_lls.__all__) <= set(dir(aerial_lls))
assert "aerial_lls.sim.api" not in sys.modules
"""
    result = subprocess.run(
        (sys.executable, "-c", script),
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "first",
    [
        "aerial_lls.sim.topology.config",
        "aerial_lls.artifacts.simulation",
        "aerial_lls.sim.api",
        "aerial_lls.catalogs.mixed_downlink.live_support",
    ],
)
def test_simulation_and_artifact_import_orders_preserve_initialization(
    first: str,
) -> None:
    script = """
import importlib
import sys
import torch
first = sys.argv[1]
importlib.import_module(first)
if first == "aerial_lls.sim.topology.config":
    assert "aerial_lls.sim.api" not in sys.modules
import aerial_lls
import aerial_lls.sim as sim
from aerial_lls.artifacts.simulation import CallableArtifactSink, emit_to_sinks
assert sim.Carrier is aerial_lls.Carrier
assert sim.Scenario is aerial_lls.Scenario
assert emit_to_sinks(3, (CallableArtifactSink(str),)) == ("3",)
assert not torch.cuda.is_initialized()
assert "matlab.engine" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", script, first],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr

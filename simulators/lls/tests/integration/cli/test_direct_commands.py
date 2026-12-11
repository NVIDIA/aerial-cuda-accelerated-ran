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

"""Direct CLI ownership and supported module entrypoint contracts."""

import importlib
import re
import subprocess
import sys
import tomllib

import pytest

from tests._paths import PROJECT_ROOT


def test_command_entrypoints_do_not_depend_on_launchers_or_retired_imports():
    root = PROJECT_ROOT
    script = r"""import contextlib, importlib, importlib.abc, io, json, sys, tomllib
from pathlib import Path
old = ['aerial_lls.regression.applications.benchmark_pdsch_3201', 'aerial_lls.regression.applications.benchmark_pusch_7201', 'aerial_lls.regression.applications.benchmark_pusch_bler_graph', 'aerial_lls.regression.applications.generate_group2_perfsim_report', 'aerial_lls.regression.applications.group2_mcs_search', 'aerial_lls.regression.applications.group3_mcs_search', 'aerial_lls.regression.applications.qualify_group2_graph', 'aerial_lls.regression.applications.report_group2_graph_lifecycle', 'aerial_lls.regression.applications.run_perfsim', 'aerial_lls.regression.applications.testCompGenTV_bfw', 'aerial_lls.regression.applications.testCompGenTV_csirs', 'aerial_lls.regression.applications.testCompGenTV_dlmix', 'aerial_lls.regression.applications.testCompGenTV_pdcch', 'aerial_lls.regression.applications.testCompGenTV_pdsch', 'aerial_lls.regression.applications.testCompGenTV_prach', 'aerial_lls.regression.applications.testCompGenTV_pucch', 'aerial_lls.regression.applications.testCompGenTV_pusch', 'aerial_lls.regression.applications.testCompGenTV_srs', 'aerial_lls.regression.applications.testCompGenTV_ssb', 'aerial_lls.regression.applications.testCompGenTV_ulmix', 'aerial_lls.regression.applications.testPerformance_pdsch', 'aerial_lls.regression.applications.testPerformance_prach', 'aerial_lls.regression.applications.testPerformance_pucch', 'aerial_lls.regression.applications.testPerformance_pusch', 'aerial_lls.regression.applications.testPerformance_srs', 'aerial_lls.regression.applications.tune_prach_thr0']
class RejectLaunchersAndRetired(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'aerial_lls.cli' or fullname.startswith('aerial_lls.cli.') or fullname in old:
            raise ImportError('CLI imported a launch module or retired owner: ' + fullname)
sys.meta_path.insert(0, RejectLaunchersAndRetired())
scripts = tomllib.loads(Path(sys.argv[1]).read_text())['project']['scripts']
assert len(scripts) == 28
for command, target in scripts.items():
    module, name = target.split(':')
    entry = getattr(importlib.import_module(module), name)
    assert entry.__module__.startswith('aerial_lls.test.'), (command, entry.__module__)
    for arguments, wanted in [(['--help'], 0), (['--synthetic-invalid-option'], 2)]:
        sys.argv = [command, *arguments]
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            try:
                code = entry()
            except SystemExit as error:
                code = error.code
        assert code == wanted, (command, arguments, code)
print('28 direct commands: help and invalid arguments verified')
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(root / "pyproject.toml")],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_documented_command_modules_have_supported_entrypoints():
    root = PROJECT_ROOT
    reference = (root / "docs/lls_command_reference.md").read_text(encoding="utf-8")
    documented = set(re.findall(r"\bpython -m (aerial_lls\.[\w.]+)", reference))
    scripts = tomllib.loads((root / "pyproject.toml").read_text())["project"]["scripts"]
    installed = {target.split(":")[0] for target in scripts.values()}
    assert documented
    supported = installed | {"aerial_lls.test.runRegression"}
    assert documented <= supported, sorted(documented - supported)


def test_supported_regression_module_owns_its_command_main():
    command = importlib.import_module("aerial_lls.test.runRegression")
    assert command.main.__module__ == command.__name__


@pytest.mark.parametrize(
    "arguments, expected", [(["--help"], 0), (["--synthetic-invalid-option"], 2)]
)
def test_supported_regression_module_runs_from_terminal(arguments, expected, tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "aerial_lls.test.runRegression", *arguments],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == expected, result.stdout + result.stderr
    output = result.stdout if expected == 0 else result.stderr
    assert "usage: runRegression.py" in output
    if expected:
        assert "unrecognized arguments: --synthetic-invalid-option" in output


@pytest.mark.parametrize(
    "name,owner",
    [
        (
            "testCompGenTV_bfw",
            "aerial_lls.regression.applications.gentv.testCompGenTV_bfw",
        ),
        (
            "testCompGenTV_csirs",
            "aerial_lls.regression.applications.gentv.testCompGenTV_csirs",
        ),
        (
            "testCompGenTV_dlmix",
            "aerial_lls.regression.applications.gentv.testCompGenTV_dlmix",
        ),
        (
            "testCompGenTV_pdcch",
            "aerial_lls.regression.applications.gentv.testCompGenTV_pdcch",
        ),
        (
            "testCompGenTV_pdsch",
            "aerial_lls.regression.applications.gentv.testCompGenTV_pdsch",
        ),
        (
            "testCompGenTV_prach",
            "aerial_lls.regression.applications.gentv.testCompGenTV_prach",
        ),
        (
            "testCompGenTV_pucch",
            "aerial_lls.regression.applications.gentv.testCompGenTV_pucch",
        ),
        (
            "testCompGenTV_pusch",
            "aerial_lls.regression.applications.gentv.testCompGenTV_pusch",
        ),
        (
            "testCompGenTV_srs",
            "aerial_lls.regression.applications.gentv.testCompGenTV_srs",
        ),
        (
            "testCompGenTV_ssb",
            "aerial_lls.regression.applications.gentv.testCompGenTV_ssb",
        ),
        (
            "testCompGenTV_ulmix",
            "aerial_lls.regression.applications.gentv.testCompGenTV_ulmix",
        ),
        (
            "testPerformance_pdsch",
            "aerial_lls.regression.applications.performance.testPerformance_pdsch",
        ),
        (
            "testPerformance_prach",
            "aerial_lls.regression.applications.performance.testPerformance_prach",
        ),
        (
            "testPerformance_pucch",
            "aerial_lls.regression.applications.performance.testPerformance_pucch",
        ),
        (
            "testPerformance_pusch",
            "aerial_lls.regression.applications.performance.testPerformance_pusch",
        ),
        (
            "testPerformance_srs",
            "aerial_lls.regression.applications.performance.testPerformance_srs",
        ),
        ("genCfgTemplate", "aerial_lls.sim.runsim.config_template"),
        ("runSim", "aerial_lls.regression.runsim_application"),
        ("runSim_multiSlot", "aerial_lls.regression.runsim_application"),
    ],
)
def test_original_command_function_exports_retain_the_service_object(name, owner):
    command = importlib.import_module("aerial_lls.test." + name)
    service = importlib.import_module(owner)
    assert getattr(command, name) is getattr(service, name)
    assert callable(command.main)
    assert name in command.__all__

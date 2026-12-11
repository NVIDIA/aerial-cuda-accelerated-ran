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

"""CLI-owned parsing, library dispatch, and cold-import boundaries."""

import importlib
import json
import subprocess
import sys

import pytest

from tests._paths import PROJECT_ROOT

COMMAND_MODULES = (
    (
        "aerial_lls.regression.applications.gentv.testCompGenTV_ssb",
        "aerial_lls.test.testCompGenTV_ssb",
    ),
    (
        "aerial_lls.regression.applications.gentv.testCompGenTV_pdcch",
        "aerial_lls.test.testCompGenTV_pdcch",
    ),
    (
        "aerial_lls.regression.applications.gentv.testCompGenTV_pdsch",
        "aerial_lls.test.testCompGenTV_pdsch",
    ),
    (
        "aerial_lls.regression.applications.gentv.testCompGenTV_csirs",
        "aerial_lls.test.testCompGenTV_csirs",
    ),
    (
        "aerial_lls.regression.applications.gentv.testCompGenTV_prach",
        "aerial_lls.test.testCompGenTV_prach",
    ),
    (
        "aerial_lls.regression.applications.gentv.testCompGenTV_pucch",
        "aerial_lls.test.testCompGenTV_pucch",
    ),
    (
        "aerial_lls.regression.applications.gentv.testCompGenTV_srs",
        "aerial_lls.test.testCompGenTV_srs",
    ),
    (
        "aerial_lls.regression.applications.gentv.testCompGenTV_bfw",
        "aerial_lls.test.testCompGenTV_bfw",
    ),
    (
        "aerial_lls.regression.applications.gentv.testCompGenTV_ulmix",
        "aerial_lls.test.testCompGenTV_ulmix",
    ),
    (
        "aerial_lls.regression.applications.gentv.testCompGenTV_dlmix",
        "aerial_lls.test.testCompGenTV_dlmix",
    ),
    (
        "aerial_lls.regression.applications.gentv.testCompGenTV_pusch",
        "aerial_lls.test.testCompGenTV_pusch",
    ),
    (
        "aerial_lls.regression.applications.performance.testPerformance_prach",
        "aerial_lls.test.testPerformance_prach",
    ),
    (
        "aerial_lls.regression.applications.performance.testPerformance_pucch",
        "aerial_lls.test.testPerformance_pucch",
    ),
    (
        "aerial_lls.regression.applications.performance.testPerformance_srs",
        "aerial_lls.test.testPerformance_srs",
    ),
    (
        "aerial_lls.regression.applications.performance.testPerformance_pusch",
        "aerial_lls.test.testPerformance_pusch",
    ),
    (
        "aerial_lls.regression.applications.performance.testPerformance_pdsch",
        "aerial_lls.test.testPerformance_pdsch",
    ),
    (
        "aerial_lls.regression.applications.reporting.generate_group2_perfsim_report",
        "aerial_lls.test.generate_group2_perfsim_report",
    ),
    (
        "aerial_lls.regression.applications.qualification.qualify_group2_graph",
        "aerial_lls.test.qualify_group2_graph",
    ),
    (
        "aerial_lls.regression.applications.reporting.report_group2_graph_lifecycle",
        "aerial_lls.test.report_group2_graph_lifecycle",
    ),
    (
        "aerial_lls.regression.applications.performance.run_perfsim",
        "aerial_lls.test.run_perfsim",
    ),
    (
        "aerial_lls.regression.applications.performance.tune_prach_thr0",
        "aerial_lls.test.tune_prach_thr0",
    ),
    ("aerial_lls.regression.runRegression", "aerial_lls.test.runRegression"),
    ("aerial_lls.regression.runsim_application", "aerial_lls.test.runSim"),
    ("aerial_lls.regression.runsim_application", "aerial_lls.test.runSim_multiSlot"),
    ("aerial_lls.phy_abstraction.workflow", "aerial_lls.test.phy_abstraction"),
    ("aerial_lls.sim.runsim.config_template", "aerial_lls.test.genCfgTemplate"),
    (
        "aerial_lls.regression.launch_patterns.genPerfPattern",
        "aerial_lls.test.genPerfPattern",
    ),
    (
        "aerial_lls.validation.validate_runregression",
        "aerial_lls.test.validate_runregression",
    ),
)


def test_cli_dispatch_resolves_current_service_callback(monkeypatch) -> None:
    service = importlib.import_module(
        "aerial_lls.regression.applications.gentv.testCompGenTV_pusch"
    )
    cli = importlib.import_module("aerial_lls.test.testCompGenTV_pusch")
    calls = []

    def run(args):
        calls.append(args.caseSet)
        return 17

    monkeypatch.setattr(service, "_run", run)
    argv = ["7201", "--device", "cpu", "--workers", "1"]
    assert cli.main(argv) == 17
    assert calls == [[7201]]


def test_service_imports_do_not_load_cli() -> None:
    modules = [old for old, _new in COMMAND_MODULES]
    script = "import importlib,sys; [importlib.import_module(name) for name in sys.argv[1:]]; assert not any(name == 'aerial_lls.test' or name.startswith('aerial_lls.test.') for name in sys.modules)"
    result = subprocess.run(
        [sys.executable, "-c", script, *modules],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_canonical_cli_imports_do_not_load_services() -> None:
    modules = [new for _old, new in COMMAND_MODULES]
    forbidden = [old for old, _new in COMMAND_MODULES]
    script = "import importlib,json,sys; modules=json.loads(sys.argv[1]); forbidden=json.loads(sys.argv[2]); [importlib.import_module(name) for name in modules]; assert not any(name in sys.modules for name in forbidden); assert 'torch' not in sys.modules"
    result = subprocess.run(
        [sys.executable, "-c", script, json.dumps(modules), json.dumps(forbidden)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("helper", ["_parser", "_resolve_arguments"])
def test_cli_parser_and_resolver_bindings_control_dispatch(monkeypatch, helper):
    cli = importlib.import_module("aerial_lls.test.testCompGenTV_pusch")
    service = importlib.import_module(
        "aerial_lls.regression.applications.gentv.testCompGenTV_pusch"
    )
    original = getattr(cli, helper)
    calls = []
    if helper == "_parser":

        def parser():
            value = original()
            value.set_defaults(workers=7)
            return value

        monkeypatch.setattr(cli, helper, parser)
    else:

        def resolve(parser, args):
            value = original(parser, args)
            value.caseSetLabel = "custom-resolved"
            return value

        monkeypatch.setattr(cli, helper, resolve)

    def run(args):
        calls.append((args.workers, args.caseSetLabel))
        return 0

    monkeypatch.setattr(service, "_run", run)
    assert cli.main(["7201", "--device", "cpu"]) == 0
    assert calls == ([(7, "7201")] if helper == "_parser" else [(1, "custom-resolved")])


def test_cli_normalizer_binding_controls_parsing(monkeypatch):
    cli = importlib.import_module("aerial_lls.test.testPerformance_pusch")
    monkeypatch.setattr(cli, "_normalize_cli_argv", lambda argv: ["--help"])
    with pytest.raises(SystemExit) as error:
        cli.main(["--synthetic-invalid-option"])
    assert error.value.code == 0


def test_cli_runtime_resolver_controls_runtime_config(monkeypatch):
    cli = importlib.import_module("aerial_lls.test.runRegression")
    parser = cli._parser()
    args = parser.parse_args(
        ["--device", "cpu", "--workers", "1", "--mode", "gentv", "--torch-threads", "7"]
    )
    cli._resolve_cli(parser, args)
    assert args.runtime_configs["gentv"].torch_threads == 7


def test_cli_argument_converters_control_generate_request(monkeypatch):
    cli = importlib.import_module("aerial_lls.test.phy_abstraction")
    service = importlib.import_module("aerial_lls.phy_abstraction.workflow")
    calls = []
    monkeypatch.setattr(service, "generate_awgn", lambda **kwargs: calls.append(kwargs))
    assert (
        cli.main(
            [
                "generate",
                "--mcs",
                "0:1",
                "--snr",
                "0,1.5",
                "--output",
                "synthetic.json",
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    assert calls[0]["mcs"] == (0, 1)
    assert calls[0]["snr_db"] == (0.0, 1.5)


def test_relocated_qualified_implementations_remain_in_blocking_scope() -> None:

    root = PROJECT_ROOT
    scope = json.loads((root / "tools/typing_scope.json").read_text())
    paths = set(scope["modules"])
    assert {
        "src/aerial_lls/test/runSim.py",
        "src/aerial_lls/test/genCfgTemplate.py",
        "src/aerial_lls/test/validate_runregression.py",
    } <= paths

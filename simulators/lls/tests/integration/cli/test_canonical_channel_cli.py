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

"""Execution contracts for the supported ``aerial_lls.test`` channel commands."""

from __future__ import annotations

import subprocess
import sys

import pytest

CHANNEL_COMMANDS = (
    "testCompGenTV_ssb",
    "testCompGenTV_pdcch",
    "testCompGenTV_pdsch",
    "testCompGenTV_csirs",
    "testCompGenTV_prach",
    "testCompGenTV_pucch",
    "testCompGenTV_pusch",
    "testCompGenTV_srs",
    "testCompGenTV_bfw",
    "testCompGenTV_ulmix",
    "testCompGenTV_dlmix",
    "testPerformance_pdsch",
    "testPerformance_prach",
    "testPerformance_pucch",
    "testPerformance_pusch",
    "testPerformance_srs",
)


@pytest.mark.parametrize("command", CHANNEL_COMMANDS)
def test_canonical_channel_module_executes_main(
    command: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    modules = {
        "phy_abstraction": "aerial_lls.test.phy_abstraction",
        "genCfgTemplate": "aerial_lls.test.genCfgTemplate",
        "testCompGenTV_ssb": "aerial_lls.test.testCompGenTV_ssb",
        "testCompGenTV_pdcch": "aerial_lls.test.testCompGenTV_pdcch",
        "testCompGenTV_pdsch": "aerial_lls.test.testCompGenTV_pdsch",
        "testCompGenTV_csirs": "aerial_lls.test.testCompGenTV_csirs",
        "testCompGenTV_prach": "aerial_lls.test.testCompGenTV_prach",
        "testPerformance_prach": "aerial_lls.test.testPerformance_prach",
        "testCompGenTV_pucch": "aerial_lls.test.testCompGenTV_pucch",
        "testPerformance_pucch": "aerial_lls.test.testPerformance_pucch",
        "testCompGenTV_srs": "aerial_lls.test.testCompGenTV_srs",
        "testPerformance_srs": "aerial_lls.test.testPerformance_srs",
        "testCompGenTV_bfw": "aerial_lls.test.testCompGenTV_bfw",
        "testCompGenTV_ulmix": "aerial_lls.test.testCompGenTV_ulmix",
        "testCompGenTV_dlmix": "aerial_lls.test.testCompGenTV_dlmix",
        "genPerfPattern": "aerial_lls.test.genPerfPattern",
        "runSim": "aerial_lls.test.runSim",
        "runSim_multiSlot": "aerial_lls.test.runSim_multiSlot",
        "testCompGenTV_pusch": "aerial_lls.test.testCompGenTV_pusch",
        "testPerformance_pusch": "aerial_lls.test.testPerformance_pusch",
        "testPerformance_pdsch": "aerial_lls.test.testPerformance_pdsch",
        "runRegression": "aerial_lls.test.runRegression",
        "run_perfsim": "aerial_lls.test.run_perfsim",
        "generate_group2_perfsim_report": "aerial_lls.test.generate_group2_perfsim_report",
        "qualify_group2_graph": "aerial_lls.test.qualify_group2_graph",
        "report_group2_graph_lifecycle": "aerial_lls.test.report_group2_graph_lifecycle",
        "tune_prach_thr0": "aerial_lls.test.tune_prach_thr0",
        "validate_runregression": "aerial_lls.test.validate_runregression",
    }
    module = modules[command]
    result = subprocess.run(
        [sys.executable, "-m", module, "--help"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    output = result.stdout
    assert "usage:" in output
    if command.startswith("testCompGenTV_"):
        assert "--gpu-ids" in output
        assert "--contexts-per-gpu" in output

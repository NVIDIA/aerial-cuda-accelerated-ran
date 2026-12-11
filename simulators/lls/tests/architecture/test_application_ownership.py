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

"""Grouped applications own callable state and serialized references."""

import importlib
import inspect
import pickle
import subprocess
import sys

import pytest

from tests._paths import PROJECT_ROOT

_MODULES = (
    "aerial_lls.regression.applications.reporting.generate_group2_perfsim_report",
    "aerial_lls.regression.applications.performance.group2_mcs_search",
    "aerial_lls.regression.applications.performance.group3_mcs_search",
    "aerial_lls.regression.applications.qualification.qualify_group2_graph",
    "aerial_lls.regression.applications.reporting.report_group2_graph_lifecycle",
    "aerial_lls.regression.applications.performance.run_perfsim",
    "aerial_lls.regression.applications.gentv.testCompGenTV_bfw",
    "aerial_lls.regression.applications.gentv.testCompGenTV_csirs",
    "aerial_lls.regression.applications.gentv.testCompGenTV_dlmix",
    "aerial_lls.regression.applications.gentv.testCompGenTV_pdcch",
    "aerial_lls.regression.applications.gentv.testCompGenTV_pdsch",
    "aerial_lls.regression.applications.gentv.testCompGenTV_prach",
    "aerial_lls.regression.applications.gentv.testCompGenTV_pucch",
    "aerial_lls.regression.applications.gentv.testCompGenTV_pusch",
    "aerial_lls.regression.applications.gentv.testCompGenTV_srs",
    "aerial_lls.regression.applications.gentv.testCompGenTV_ssb",
    "aerial_lls.regression.applications.gentv.testCompGenTV_ulmix",
    "aerial_lls.regression.applications.performance.testPerformance_pdsch",
    "aerial_lls.regression.applications.performance.testPerformance_prach",
    "aerial_lls.regression.applications.performance.testPerformance_pucch",
    "aerial_lls.regression.applications.performance.testPerformance_pusch",
    "aerial_lls.regression.applications.performance.testPerformance_srs",
    "aerial_lls.regression.applications.performance.tune_prach_thr0",
)


@pytest.mark.parametrize("canonical", _MODULES)
def test_grouped_service_owns_callable_globals_and_pickle_references(canonical):
    owner = importlib.import_module(canonical)
    assert owner.__name__ == canonical
    owned = [
        value
        for value in vars(owner).values()
        if (inspect.isfunction(value) or inspect.isclass(value))
        and value.__module__ == canonical
    ]
    assert owned
    for value in owned:
        assert pickle.loads(pickle.dumps(value)) is value
        if inspect.isfunction(value):
            assert inspect.unwrap(value).__globals__ is vars(owner)


@pytest.mark.parametrize(
    "script",
    (
        "benchmark_pdsch_3201.py",
        "benchmark_pusch_7201.py",
        "benchmark_pusch_bler_graph.py",
    ),
)
def test_developer_benchmark_help_from_checkout(script):
    path = PROJECT_ROOT / "tools" / "benchmarks" / script
    result = subprocess.run(
        [sys.executable, str(path), "--help"],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "usage:" in result.stdout

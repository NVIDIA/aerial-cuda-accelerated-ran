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

"""End-to-end acceptance gates for the supported CPU execution backend."""

from __future__ import annotations

import pytest

from aerial_lls.bfw import BfwCasePlan
from aerial_lls.bfw import resolve_gentv_case as resolve_bfw_case
from aerial_lls.csirs.catalogs.gentv import csirs_gentv_case
from aerial_lls.pdcch.catalogs.gentv import pdcch_gentv_case
from aerial_lls.pdsch.catalogs.gentv import pdsch_gentv_case
from aerial_lls.prach.catalogs.gentv import prach_gentv_case
from aerial_lls.pucch.catalogs.gentv import pucch_gentv_case
from aerial_lls.pusch.catalogs.gentv import pusch_gentv_case
from aerial_lls.runtime import ExecutionPolicy
from aerial_lls.sim import Scenario
from aerial_lls.srs.catalogs.gentv import srs_gentv_case
from aerial_lls.ssb.catalogs.gentv import ssb_gentv_case


@pytest.mark.parametrize(
    "case",
    (
        ssb_gentv_case(1001),
        pdcch_gentv_case(2001),
        pdsch_gentv_case(3001),
        csirs_gentv_case(4001),
    ),
    ids=("ssb", "pdcch", "pdsch", "csirs"),
)
def test_downlink_gentv_cases_run_on_cpu(case) -> None:
    result = case.run(device="cpu")
    assert result.passed
    assert result.detected


@pytest.mark.parametrize(
    "scenario",
    (
        pusch_gentv_case(7201).scenario,
        prach_gentv_case(5001).scenario,
        pucch_gentv_case(6001).scenario,
        srs_gentv_case(8001).scenario,
    ),
    ids=("pusch", "prach", "pucch", "srs"),
)
def test_uplink_gentv_cases_run_on_cpu(scenario: Scenario) -> None:
    result = scenario.run(device="cpu")
    assert len(result.slots) == 1
    assert result.allocations
    assert all(
        view.tensor.device.type == "cpu"
        for allocation in result.allocations
        for view in allocation.analysis.tensors
    )


@pytest.mark.parametrize(
    "scenario",
    (Scenario.from_dlmix_case(100), Scenario.from_ulmix_case(504)),
    ids=("dlmix", "ulmix"),
)
def test_mixed_cases_run_on_cpu(scenario: Scenario) -> None:
    result = scenario.run(device="cpu")
    assert len(result.slots) == 1
    assert result.allocations
    assert all(allocation.analysis.tensors for allocation in result.allocations)


def test_bfw_case_runs_on_cpu() -> None:
    policy = ExecutionPolicy(
        device="cpu",
        fidelity="exact",
        precision="fp64",
        noise_backend="threefry",
    )
    plan = BfwCasePlan(resolve_bfw_case(9000), policy)
    try:
        result = plan.run(None)
    finally:
        plan.close()
    assert result.passed
    assert result.groups[0].weights.device.type == "cpu"

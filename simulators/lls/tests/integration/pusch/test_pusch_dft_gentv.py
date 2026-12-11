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

"""PUSCH DFT GenTV cases remain outside the active case inventory."""

from pathlib import Path

import pytest

from aerial_lls.pusch.catalogs.gentv import pusch_gentv_case
from aerial_lls.pusch.gentv_catalog import gentv_case_ids
from aerial_lls.pusch.gentv_registry import DFT_GENTV_CASE_IDS, gentv_registrations
from aerial_lls.regression.applications.gentv.testCompGenTV_pusch import (
    _parse_case_selection,
    _validate_run_arguments,
)
from aerial_lls.regression.regression_profile import coverage_profile
from aerial_lls.regression.runregression_gentv import build_runregression_gentv_plan
from aerial_lls.runtime import ExecutionPolicy


@pytest.mark.parametrize("case_id", (7377, 7378))
def test_dft_gentv_case_is_not_registered(case_id: int) -> None:
    assert DFT_GENTV_CASE_IDS == ()
    assert case_id not in gentv_case_ids()
    assert case_id not in {entry.case_id for entry in gentv_registrations()}
    with pytest.raises(ValueError, match="not in the catalog"):
        pusch_gentv_case(case_id)


def test_dft_gentv_cases_are_excluded_from_symbolic_and_compliance_selections() -> None:
    assert {7377, 7378}.isdisjoint(_parse_case_selection(["selected"]))
    assert {7377, 7378}.isdisjoint(_parse_case_selection(["compact"]))
    assert _parse_case_selection(["7377-7378"]) == [7377, 7378]

    class Arguments:
        workers = 1
        caseSet = [7377]
        subset = [0, 1]
        rel_num = 10000
        mode = "both"
        precision = "fp64"
        noise_backend = "threefry"
        compliance_backend = "matlab"

    with pytest.raises(SystemExit, match="PUSCH cases not registered: 7377"):
        _validate_run_arguments(Arguments())


@pytest.mark.parametrize("mode", ("gentv", "compliance"))
def test_level1_plans_exclude_dft_cases(tmp_path: Path, mode: str) -> None:
    plan = build_runregression_gentv_plan(
        coverage_profile(1),
        selected_channels=("pusch",),
        selected_modes=(mode,),
        policy=ExecutionPolicy(device="cpu"),
        workdir=tmp_path,
        dependency_tv_dir=tmp_path,
    )
    identities = {item.identity for item in plan.campaign.items}
    assert {"pusch:7377", "pusch:7378"}.isdisjoint(identities)

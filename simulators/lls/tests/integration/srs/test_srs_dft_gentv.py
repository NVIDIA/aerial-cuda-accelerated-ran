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

"""SRS DFT cases follow the disabled RKHS selection policy."""

from pathlib import Path

import pytest

from aerial_lls.artifacts.srs import srs_config_document
from aerial_lls.regression.applications.gentv.testCompGenTV_srs import _parse
from aerial_lls.regression.regression_profile import coverage_profile
from aerial_lls.regression.runregression_gentv import build_runregression_gentv_plan
from aerial_lls.runtime import ExecutionPolicy
from aerial_lls.srs.catalogs.gentv import srs_gentv_case
from aerial_lls.srs.config_catalog import gentv_case_ids, resolve_gentv_case
from aerial_lls.srs.gentv_registry import DFT_GENTV_CASE_IDS


@pytest.mark.parametrize("case_id", DFT_GENTV_CASE_IDS)
def test_dft_case_matches_rkhs_geometry_and_is_disabled(case_id: int) -> None:
    dft = srs_gentv_case(case_id)
    rkhs = resolve_gentv_case(case_id - 9)

    assert case_id in gentv_case_ids(include_disabled=True)
    assert dft.config.algorithm.estimator == 2
    assert dft.config.pdus == rkhs.pdus
    assert dft.config.carrier == rkhs.carrier
    assert dft.config.time_domain_simulation == rkhs.time_domain_simulation
    assert dft.config.channels[0].snr_db == rkhs.channels[0].snr_db
    assert dft.config.channels[0].channel_type == "CDL"
    assert dft.status.state == "disabled"
    assert dft.resolved_test_case.identity.status.value == "disabled"
    assert (
        dft.resolved_test_case.provenance.authored_source
        == "aerial_lls.srs.config_catalog"
    )
    prefix = f"disabled_TVnr_{case_id}"
    assert srs_config_document(dft.config)["SimCtrl"]["genTV"]["TVname"] == prefix
    h5_names = (
        item.path.name
        for item in dft.artifact_inventory(Path("/tmp")).declarations
        if item.path.suffix == ".h5"
    )
    assert all(name.startswith(f"{prefix}_") for name in h5_names)


def test_dft_cases_are_excluded_from_level0_and_level1(tmp_path: Path) -> None:
    for selection in ("full", "compact", "selected"):
        assert set(DFT_GENTV_CASE_IDS).isdisjoint(_parse([selection]))
    assert _parse(["8568"]) == [8568]

    for level in (0, 1):
        for mode in ("gentv", "compliance"):
            plan = build_runregression_gentv_plan(
                coverage_profile(level),
                selected_channels=("srs",),
                selected_modes=(mode,),
                policy=ExecutionPolicy(device="cpu"),
                workdir=tmp_path,
                dependency_tv_dir=tmp_path,
            )
            identities = {item.identity for item in plan.campaign.items}
            assert {f"srs:{case_id}" for case_id in DFT_GENTV_CASE_IDS}.isdisjoint(
                identities
            )

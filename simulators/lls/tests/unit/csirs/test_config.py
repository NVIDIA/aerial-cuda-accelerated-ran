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

"""CSI-RS complete-table and real-time resolver gates."""

from __future__ import annotations

from aerial_lls.csirs import (
    CFG_FIELD_NAMES,
    build_system,
    compliance_bypassed,
    config_case_ids,
    config_manifest,
    config_row,
    detection_bypassed,
)
from aerial_lls.regression.applications.gentv.testCompGenTV_csirs import (
    _gentv_configuration,
    _parse_case_selection,
)


def test_complete_csirs_inventory_and_typed_rows() -> None:
    cases = config_case_ids()
    assert len(cases) == 103
    assert len(set(cases)) == 103
    assert cases[0] == 4001
    assert cases[-1] == 4905
    assert tuple(config_row(4001).as_mapping()) == CFG_FIELD_NAMES
    assert tuple(_parse_case_selection(["full"])) == cases
    assert tuple(_parse_case_selection(["compact"])) == cases
    assert tuple(_parse_case_selection(["selected"])) == cases


def test_every_csirs_manifest_builds_deterministically() -> None:
    for case_id in config_case_ids():
        assert config_manifest(case_id) == config_manifest(case_id)


def test_csirs_real_time_resolver_covers_composite_branches() -> None:
    assert len(build_system(4052).csirs) == 2
    assert len(build_system(4059).csirs) == 16
    assert len(build_system(4060).csirs) == 32
    assert len(build_system(4061).csirs) == 4
    assert build_system(4057).SimCtrl.alg.enablePrcdBf == 1
    assert build_system(4064).SimCtrl.genTV.fhMsgMode == 2
    assert build_system(4214).carrier.mu == 0
    assert build_system(4804).prach[0].configurationIndex == 198


def test_csirs_bypass_contract_matches_lls() -> None:
    assert compliance_bypassed(4021)
    assert compliance_bypassed(4057)
    assert not compliance_bypassed(4001)
    assert detection_bypassed(4057)


def test_csirs_gentv_materialization_preserves_profile_specific_ue_rx() -> None:
    numeric = config_manifest(4802, full_or_compact=False)
    full = config_manifest(4802, full_or_compact=True)
    assert numeric["configuration"]["SimCtrl"]["enableUeRx"] == 0
    assert full["configuration"]["SimCtrl"]["enableUeRx"] == 1

    numeric_materialized = _gentv_configuration(numeric)
    full_materialized = _gentv_configuration(full)

    assert numeric_materialized["SimCtrl"]["enableUeRx"] == 0
    assert full_materialized["SimCtrl"]["enableUeRx"] == 1
    assert numeric_materialized is not numeric["configuration"]
    assert full_materialized is not full["configuration"]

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

"""PDCCH complete-table and real-time resolver gates."""

from __future__ import annotations

from aerial_lls.pdcch import (
    CFG_FIELD_NAMES,
    build_system,
    compliance_bypassed,
    config_case_ids,
    config_manifest,
    config_row,
    detection_bypassed,
)
from aerial_lls.regression.applications.gentv.testCompGenTV_pdcch import (
    _parse_case_selection,
)


def test_complete_pdcch_inventory_and_typed_rows() -> None:
    cases = config_case_ids()
    assert len(cases) == 95
    assert len(set(cases)) == 95
    assert cases[0] == 2001
    assert cases[-1] == 2909
    assert tuple(config_row(2001).as_mapping()) == CFG_FIELD_NAMES
    assert tuple(_parse_case_selection(["full"])) == cases
    assert tuple(_parse_case_selection(["compact"])) == cases
    assert tuple(_parse_case_selection(["selected"])) == cases


def test_every_pdcch_manifest_builds_deterministically() -> None:
    for case_id in config_case_ids():
        assert config_manifest(case_id) == config_manifest(case_id)


def test_pdcch_real_time_resolver_covers_composite_branches() -> None:
    assert len(build_system(2033).pdcch) == 2
    assert len(build_system(2034).pdcch) == 4
    assert len(build_system(2035).pdcch) == 3
    assert len(build_system(2035).pdcch[1].DCI) == 16
    assert build_system(2031).SimCtrl.alg.enablePrcdBf == 1
    assert build_system(2032).SimCtrl.genTV.fhMsgMode == 2
    assert build_system(2214).carrier.mu == 0
    assert build_system(2809).prach[0].configurationIndex == 198


def test_pdcch_bypasses_match_lls() -> None:
    bypasses = {case for case in config_case_ids() if compliance_bypassed(case)}
    assert bypasses == ({2031, 2035, 2036, *range(2801, 2812)} & set(config_case_ids()))
    assert detection_bypassed(2036)
    assert not detection_bypassed(2035)

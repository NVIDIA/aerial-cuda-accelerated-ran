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

"""SSB table/resolver and selection acceptance gates."""

from __future__ import annotations

from aerial_lls.regression.applications.gentv.testCompGenTV_ssb import (
    _parse_case_selection,
)
from aerial_lls.ssb import (
    build_system,
    compliance_bypassed,
    config_case_ids,
    config_manifest,
    config_row,
)


def test_complete_ssb_inventory_and_symbolic_selectors() -> None:
    cases = config_case_ids()
    assert len(cases) == 49
    assert len(set(cases)) == 49
    assert cases[0] == 1001
    assert cases[-1] == 1905
    assert tuple(_parse_case_selection(["full"])) == cases
    assert tuple(_parse_case_selection(["compact"])) == cases
    assert tuple(_parse_case_selection(["selected"])) == cases


def test_every_ssb_configuration_builds_deterministically() -> None:
    for case_id in config_case_ids():
        assert config_manifest(case_id) == config_manifest(case_id)


def test_ssb_real_time_resolver_covers_special_branches() -> None:
    assert config_row(1103).blocks == (0, 1)
    assert build_system(1004).SimCtrl.genTV.slotIdx == 10
    assert build_system(1010).SimCtrl.alg.enablePrcdBf == 1
    assert build_system(1012).SimCtrl.genTV.fhMsgMode == 2
    assert build_system(1202).carrier.N_grid_size_mu == 24
    assert build_system(1802).prach[0].configurationIndex == 198
    assert build_system(1901).ssb.mib[7] == 1


def test_ssb_compliance_bypass_matches_lls_precoding_cases() -> None:
    bypassed = {case for case in config_case_ids() if compliance_bypassed(case)}
    assert bypassed == {1010, 1105, 1106, 1107, 1108}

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

"""Complete LLS PDSCH Level-1 configuration reconstruction gates."""

from __future__ import annotations

from aerial_lls.pdsch import (
    CFG_FIELD_NAMES,
    PdschConfigBuilder,
    config_case_ids,
    config_manifest,
    config_row,
    selected_case_ids,
)
from aerial_lls.pdsch.workflow import _apply_case_mode, _prepare_case
from aerial_lls.regression.applications.gentv.testCompGenTV_pdsch import (
    _parse_case_selection,
)


def test_complete_pdsch_cfg_inventory_is_available_without_execution() -> None:
    cases = config_case_ids()
    assert len(cases) == 502
    assert len(set(cases)) == len(cases)
    assert cases[0] == 3001
    assert cases[-1] == 3999
    assert len(selected_case_ids()) == 353


def test_pdsch_cfg_rows_are_typed_and_preserve_donor_field_order() -> None:
    row = config_row(3201)
    assert tuple(row.as_mapping()) == CFG_FIELD_NAMES
    assert row.as_sequence() == (
        3201,
        1,
        1,
        1,
        0,
        273,
        2,
        12,
        0,
        0,
        273,
        0,
        0,
        0,
        2,
        1,
        0,
        0,
        2,
        0,
        4,
        0,
    )


def test_every_pdsch_manifest_builds_deterministically() -> None:
    for case_id in config_case_ids():
        assert config_manifest(case_id) == config_manifest(case_id)


def test_pdsch_builder_has_explicit_ordered_authoring_stages() -> None:
    assert PdschConfigBuilder.stages == (
        "base_defaults",
        "cfg_table_row",
        "case_overrides",
        "finalize",
    )


def test_pdsch_multi_ue_and_disabled_branches_are_in_the_resolver() -> None:
    assert len(config_manifest(3330)["configuration"]["pdsch"]) == 2
    assert len(config_manifest(3850)["configuration"]["pdsch"]) == 8
    from aerial_lls.sim import downlink_ue_count

    assert downlink_ue_count(config_manifest(3869)["configuration"]) == 16
    assert config_manifest(3300)["disabled"]
    assert 3300 not in selected_case_ids()


def test_pdsch_full_and_selected_execution_scopes_match_lls() -> None:
    assert tuple(_parse_case_selection(["full"])) == config_case_ids()
    assert tuple(_parse_case_selection(["compact"])) == config_case_ids()
    assert tuple(_parse_case_selection(["selected"])) == selected_case_ids()


def test_pdsch_compliance_does_not_expand_through_the_gentv_slot() -> None:
    _manifest, compliance, _mac = _prepare_case(3903, None)
    _apply_case_mode(compliance, generate_tv=False, enable_ue_rx=True)
    assert compliance.SimCtrl.N_slot_run == 1
    assert compliance.SimCtrl.genTV.slotIdx == [0]

    _manifest, gentv, _mac = _prepare_case(3903, "/tmp/pdsch-mode-test")
    _apply_case_mode(gentv, generate_tv=True, enable_ue_rx=True)
    assert gentv.SimCtrl.N_slot_run == 12
    assert gentv.SimCtrl.genTV.slotIdx == [11]

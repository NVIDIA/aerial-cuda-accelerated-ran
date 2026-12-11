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

"""Readable PUSCH GenTV authoring and gate-ledger tests."""

from __future__ import annotations

from dataclasses import replace

from aerial_lls.pusch import (
    CFG_FIELD_NAMES,
    PuschCaseConfig,
    PuschConfigBuilder,
    PuschConfigOverride,
)
from aerial_lls.pusch.gentv_catalog import (
    DAILY_GENTV_CASES,
    SOURCE_BLOB,
    SOURCE_SHA256,
    build_gentv_manifest,
    completed_gentv_case_ids,
    disabled_gentv_case_ids,
    gentv_case_gates,
    gentv_case_ids,
    gentv_cfg_row,
    gentv_manifest,
)
from aerial_lls.regression.applications.gentv.testCompGenTV_pusch import _case_configs


def test_full_cfg_is_the_readable_676_row_authoring_inventory() -> None:
    cases = gentv_case_ids()
    assert len(cases) == 676
    assert len(set(cases)) == 676


def test_every_readable_cfg_row_resolves_deterministically() -> None:
    pdu_count = 0
    disabled_count = 0
    for case_id in gentv_case_ids():
        manifest = gentv_manifest(case_id)
        pdu_count += len(manifest["configuration"]["pusch_all"])
        disabled_count += bool(manifest["disabled"])
        assert manifest == gentv_manifest(case_id)
        assert tuple(config.case_id for config in _case_configs(manifest)) == (
            case_id,
        ) * len(manifest["configuration"]["pusch_all"])
    assert pdu_count == 1237
    assert disabled_count == 21


def test_cfg_row_can_author_a_new_case_with_ordered_overrides() -> None:
    row = replace(
        gentv_cfg_row(7201),
        caseNum=8999,
        mcs=2,
        Nrb=100,
        slotIdx=1,
    )
    manifest = build_gentv_manifest(
        row,
        overrides=(
            PuschConfigOverride.from_mapping(
                "family-default", {"configuration": {"channel": {"SNR": 15}}}
            ),
            PuschConfigOverride.from_mapping(
                "case-override", {"configuration": {"channel": {"SNR": 20}}}
            ),
        ),
    )
    configuration = manifest["configuration"]
    assert tuple(configuration["case_table_row"]) == CFG_FIELD_NAMES
    assert configuration["pusch"]["mcsIndex"] == 2
    assert configuration["pusch"]["rbSize"] == 100
    assert configuration["pusch_all"] == [configuration["pusch"]]
    assert configuration["rng"]["seed"] == 8999
    assert configuration["simulation"]["N_slot_run"] == 2
    assert configuration["simulation"]["genTV"] == {
        "TVname": "TVnr_8999",
        "enable": 1,
        "enableUE": 1,
        "genYamlCfg": 0,
        "slotIdx": [1],
    }
    assert configuration["channel"]["SNR"] == 20
    resolved = PuschCaseConfig.from_semantic_manifest(manifest)
    assert resolved.case_id == 8999
    assert resolved.coding.mcs_index == 2
    assert resolved.allocation.rb_size == 100
    assert PuschConfigBuilder.stages == (
        "base_defaults",
        "cfg_table_row",
        "case_overrides",
        "finalize",
    )


def test_representative_donor_pdus_resolve_without_importing_lls() -> None:
    # The all-case semantic-oracle test above resolves every PDU. Keep this
    # provenance gate representative to avoid constructing all 1,237 PDUs a
    # second time in the same process.
    for case in DAILY_GENTV_CASES:
        manifest = gentv_manifest(case)
        assert manifest["source_identity"] == {
            "blob": SOURCE_BLOB,
            "sha256": SOURCE_SHA256,
        }
        assert len(_case_configs(manifest)) == len(
            manifest["configuration"]["pusch_all"]
        )


def test_datalake_and_max_code_block_matrix_matches_lls() -> None:
    datalake = [_case_configs(gentv_manifest(case))[0] for case in range(7800, 7816)]
    assert [config.carrier.slot_index for config in datalake] == [4, 9, 14, 19] * 4
    assert [config.rnti for config in datalake] == [0] * 4 + [1] * 4 + [2] * 4 + [3] * 4
    assert [config.allocation.start_symbol_one_based for config in datalake] == (
        [1] * 4 + [5] * 4 + [9] * 4 + [11] * 4
    )
    max_cb = [_case_configs(gentv_manifest(case))[0] for case in range(7816, 7832)]
    assert [config.coding.code_blocks for config in max_cb] == [76] * 8 + [38] * 8
    assert [config.carrier.slot_index for config in max_cb] == [4, 9, 14, 19] * 4


def test_ledger_enables_only_cases_with_all_applicable_gates_closed() -> None:
    completed = completed_gentv_case_ids()
    expected = (
        set(DAILY_GENTV_CASES)
        | set(range(7019, 7024))
        | set(range(7026, 7032))
        | set(range(7033, 7039))
        | set(range(7041, 7045))
        | set(range(7046, 7057))
        | set(range(7058, 7067))
        | set(range(7067, 7096))
        | set(range(7096, 7124))
        | set(range(7124, 7153))
        | {7153, 7154}
        | set(range(7156, 7161))
        | set(range(7202, 7233))
        | set(range(7234, 7251))
        | set(range(7251, 7261))
        | set(range(7261, 7273))
        | set(range(7273, 7280))
        | set(range(7280, 7289))
        | set(range(7289, 7300))
        | set(range(7301, 7324))
        | {7325, 7326}
        | set(range(7327, 7341))
        | set(range(7341, 7354))
        | set(range(7354, 7358))
        | set(range(7358, 7365))
        | set(range(7365, 7373))
        | set(range(7373, 7377))
        | set(range(7401, 7420))
        | set(range(7420, 7427))
        | set(range(7427, 7433))
        | set(range(7433, 7445))
        | set(range(7445, 7476))
        | set(range(7476, 7486))
        | set(range(7486, 7491))
        | set(range(7491, 7501))
        | set(range(7501, 7587))
        | set(range(7587, 7599))
        | set(range(7599, 7626))
        | set(range(7702, 7714))
        | set(range(7800, 7832))
        | set(range(7851, 7855))
        | set(range(7868, 7890))
        | {7890, 7892, 7893, 7894, 7895, 7896, 7897, 7899}
        | {7900, 7902, 7903, 7904, 7905}
        | set(range(7911, 7933))
        | set(range(7933, 7936))
        | set(range(7950, 7957))
        | set(range(7957, 7964))
        | set(range(7965, 7971))
    )
    assert len(completed) == len(expected) == 670
    assert set(completed) == expected
    assert len(disabled_gentv_case_ids()) == 21
    assert all(
        status in {"pass", "not_applicable"}
        for status in gentv_case_gates(7201).values()
    )
    assert gentv_case_gates(7202)["typed_resolution"] == "pass"
    assert gentv_case_gates(7202)["gpu_tx"] == "pass"
    assert gentv_case_gates(7234)["gpu_tx"] == "pass"
    assert gentv_case_gates(7252)["gpu_tx"] == "pass"
    assert gentv_case_gates(7252)["matlab_compliance"] == "not_applicable"
    assert gentv_case_gates(7259)["matlab_compliance"] == "pass"
    assert gentv_case_gates(7261)["gpu_tx"] == "pass"
    assert gentv_case_gates(7272)["received_iq"] == "pass"
    assert gentv_case_gates(7274)["gpu_tx"] == "pass"
    assert gentv_case_gates(7279)["fapi_artifact"] == "pass"
    assert gentv_case_gates(7280)["gpu_tx"] == "pass"
    assert gentv_case_gates(7288)["gnb_cuphy_artifact"] == "pass"
    assert gentv_case_gates(7289)["gpu_tx"] == "pass"
    assert gentv_case_gates(7299)["fapi_artifact"] == "pass"
    assert gentv_case_gates(7302)["gpu_tx"] == "pass"
    assert gentv_case_gates(7323)["fapi_artifact"] == "pass"
    assert gentv_case_gates(7325)["gpu_tx"] == "pass"
    assert gentv_case_gates(7325)["matlab_compliance"] == "not_applicable"
    assert gentv_case_gates(7326)["received_iq"] == "pass"
    assert gentv_case_gates(7326)["matlab_compliance"] == "not_applicable"
    assert gentv_case_gates(7327)["gpu_tx"] == "pass"
    assert gentv_case_gates(7339)["received_iq"] == "pass"
    assert gentv_case_gates(7340)["matlab_compliance"] == "pass"
    assert gentv_case_gates(7343)["received_iq"] == "pass"
    assert gentv_case_gates(7349)["gnb_cuphy_artifact"] == "pass"
    assert gentv_case_gates(7353)["matlab_compliance"] == "pass"
    assert gentv_case_gates(7354)["matlab_compliance"] == "not_applicable"
    assert gentv_case_gates(7356)["received_iq"] == "pass"
    assert gentv_case_gates(7357)["fapi_artifact"] == "pass"
    assert gentv_case_gates(7359)["gpu_tx"] == "pass"
    assert gentv_case_gates(7364)["matlab_compliance"] == "pass"
    assert gentv_case_gates(7367)["received_iq"] == "pass"
    assert gentv_case_gates(7372)["matlab_compliance"] == "pass"
    assert gentv_case_gates(7373)["fapi_artifact"] == "pass"
    assert gentv_case_gates(7376)["matlab_compliance"] == "pass"
    assert gentv_case_gates(7411)["received_iq"] == "pass"
    assert gentv_case_gates(7417)["fapi_artifact"] == "pass"
    assert gentv_case_gates(7419)["matlab_compliance"] == "pass"
    assert gentv_case_gates(7421)["received_iq"] == "pass"
    assert gentv_case_gates(7426)["matlab_compliance"] == "pass"
    assert gentv_case_gates(7430)["received_iq"] == "pass"
    assert gentv_case_gates(7432)["matlab_compliance"] == "pass"
    assert gentv_case_gates(7436)["gnb_cuphy_artifact"] == "pass"
    assert gentv_case_gates(7444)["matlab_compliance"] == "pass"
    assert gentv_case_gates(7462)["received_iq"] == "pass"
    assert gentv_case_gates(7475)["matlab_compliance"] == "pass"
    assert gentv_case_gates(7481)["gnb_cuphy_artifact"] == "pass"
    assert gentv_case_gates(7485)["matlab_compliance"] == "pass"
    assert gentv_case_gates(7489)["received_iq"] == "pass"
    assert gentv_case_gates(7490)["matlab_compliance"] == "pass"
    assert gentv_case_gates(7496)["received_iq"] == "pass"
    assert gentv_case_gates(7500)["matlab_compliance"] == "pass"
    assert gentv_case_gates(7527)["gnb_cuphy_artifact"] == "pass"
    assert gentv_case_gates(7531)["matlab_compliance"] == "pass"
    assert gentv_case_gates(7568)["fapi_artifact"] == "pass"
    assert gentv_case_gates(7586)["received_iq"] == "pass"
    assert gentv_case_gates(7590)["gnb_cuphy_artifact"] == "pass"
    assert gentv_case_gates(7594)["matlab_compliance"] == "pass"
    assert gentv_case_gates(7598)["received_iq"] == "pass"
    assert gentv_case_gates(7600)["fapi_artifact"] == "pass"
    assert gentv_case_gates(7622)["matlab_compliance"] == "pass"
    assert gentv_case_gates(7624)["gnb_cuphy_artifact"] == "pass"
    assert gentv_case_gates(7625)["received_iq"] == "pass"
    assert gentv_case_gates(7705)["fapi_artifact"] == "pass"
    assert gentv_case_gates(7710)["matlab_compliance"] == "not_applicable"
    assert gentv_case_gates(7711)["gnb_cuphy_artifact"] == "pass"
    assert gentv_case_gates(7712)["matlab_compliance"] == "pass"
    assert gentv_case_gates(7713)["matlab_compliance"] == "not_applicable"
    assert gentv_case_gates(7804)["received_iq"] == "pass"
    assert gentv_case_gates(7815)["fapi_artifact"] == "pass"
    assert gentv_case_gates(7823)["matlab_compliance"] == "pass"
    assert gentv_case_gates(7831)["gnb_cuphy_artifact"] == "pass"
    assert gentv_case_gates(7852)["received_iq"] == "pass"
    assert gentv_case_gates(7853)["matlab_compliance"] == "pass"
    assert gentv_case_gates(7854)["fapi_artifact"] == "pass"
    assert gentv_case_gates(7881)["gnb_cuphy_artifact"] == "pass"
    assert gentv_case_gates(7889)["matlab_compliance"] == "pass"
    assert gentv_case_gates(7890)["fapi_artifact"] == "pass"
    assert gentv_case_gates(7892)["received_iq"] == "pass"
    assert gentv_case_gates(7894)["matlab_compliance"] == "pass"
    assert gentv_case_gates(7895)["matlab_compliance"] == "not_applicable"
    assert gentv_case_gates(7896)["matlab_compliance"] == "pass"
    assert gentv_case_gates(7897)["received_iq"] == "pass"
    assert gentv_case_gates(7899)["matlab_compliance"] == "not_applicable"
    assert gentv_case_gates(7900)["gnb_cuphy_artifact"] == "pass"
    assert gentv_case_gates(7903)["matlab_compliance"] == "pass"
    assert gentv_case_gates(7904)["fapi_artifact"] == "pass"
    assert gentv_case_gates(7905)["received_iq"] == "pass"
    assert gentv_case_gates(7911)["gnb_cuphy_artifact"] == "pass"
    assert gentv_case_gates(7914)["matlab_compliance"] == "pass"
    assert gentv_case_gates(7919)["received_iq"] == "pass"
    assert gentv_case_gates(7926)["fapi_artifact"] == "pass"
    assert gentv_case_gates(7932)["gnb_cuphy_artifact"] == "pass"
    assert gentv_case_gates(7933)["received_iq"] == "pass"
    assert gentv_case_gates(7935)["matlab_compliance"] == "pass"
    assert gentv_case_gates(7952)["received_iq"] == "pass"
    assert gentv_case_gates(7956)["fapi_artifact"] == "pass"
    assert gentv_case_gates(7957)["gpu_channel"] == "pass"
    assert gentv_case_gates(7963)["gnb_cuphy_artifact"] == "pass"
    assert gentv_case_gates(7965)["received_iq"] == "pass"
    assert gentv_case_gates(7970)["matlab_compliance"] == "pass"
    assert gentv_case_gates(7019)["received_iq"] == "pass"
    assert gentv_case_gates(7066)["matlab_compliance"] == "pass"
    assert gentv_case_gates(7067)["gpu_tx"] == "pass"
    assert gentv_case_gates(7095)["matlab_compliance"] == "pass"
    assert gentv_case_gates(7096)["received_iq"] == "pass"
    assert gentv_case_gates(7123)["matlab_compliance"] == "pass"
    assert gentv_case_gates(7124)["received_iq"] == "pass"
    assert gentv_case_gates(7152)["matlab_compliance"] == "pass"
    assert gentv_case_gates(7153)["received_iq"] == "pass"
    assert gentv_case_gates(7160)["matlab_compliance"] == "pass"

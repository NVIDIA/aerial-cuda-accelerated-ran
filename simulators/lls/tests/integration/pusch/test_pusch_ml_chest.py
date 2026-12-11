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

"""PUSCH ML channel-estimation configurations and public DMRS-port authoring."""

from __future__ import annotations

import pytest

from aerial_lls.pusch.catalogs.gentv import pusch_gentv_case
from aerial_lls.pusch.gentv_catalog import gentv_manifest
from aerial_lls.regression.applications.gentv.testCompGenTV_pusch import (
    _parse_case_selection,
)

# Literal expectations transcribed from MATLAB's mlChestUeCfg/mlChestPorts.
# Each group is (rbStart, rbSize, mcs, layers, zero-based ports, DMRS symbols).
ML_CHEST_GROUPS = {
    7994: (
        (0, 16, 1, 2, (0, 1), (2, 11)),
        (16, 33, 1, 2, (0, 1), (2, 11)),
        (49, 65, 1, 2, (0, 1), (2, 11)),
        (114, 159, 1, 2, (0, 1), (2, 11)),
    ),
    7995: (
        (0, 8, 1, 2, (0, 1), (2, 11)),
        (8, 12, 1, 2, (0, 1), (2, 11)),
        (20, 16, 1, 2, (0, 1), (2, 11)),
        (36, 24, 1, 2, (0, 1), (2, 11)),
        (60, 32, 1, 2, (0, 1), (2, 11)),
        (92, 40, 1, 2, (0, 1), (2, 11)),
        (132, 56, 1, 2, (0, 1), (2, 11)),
        (188, 85, 1, 2, (0, 1), (2, 11)),
    ),
    7996: (
        (0, 129, 1, 1, (2,), (2, 11)),
        (129, 144, 1, 2, (0, 1), (2, 11)),
    ),
    7997: (
        (0, 16, 1, 1, (0,), (2, 11)),
        (16, 33, 1, 2, (0, 1), (2, 11)),
        (49, 65, 1, 1, (2,), (2, 11)),
        (114, 159, 1, 2, (0, 2), (2, 11)),
    ),
    7998: (
        (0, 16, 1, 1, (0,), (2, 11)),
        (16, 33, 1, 1, (2,), (2, 11)),
        (49, 65, 1, 1, (0,), (2, 11)),
        (114, 159, 1, 1, (2,), (2, 11)),
    ),
    7999: (
        (18, 8, 5, 1, (0,), (2, 7, 11)),
        (0, 8, 1, 2, (0, 1), (2,)),
        (8, 10, 1, 1, (2,), (2, 11)),
        (26, 8, 1, 2, (0, 1), (2, 11)),
        (34, 12, 1, 1, (0,), (2,)),
        (46, 33, 1, 2, (0, 1), (2,)),
        (79, 65, 1, 1, (2,), (2, 11)),
        (144, 129, 1, 2, (0, 2), (2, 11)),
    ),
}


@pytest.mark.parametrize("case_id, groups", ML_CHEST_GROUPS.items())
def test_ml_chest_case_preserves_ordered_groups_ports_and_dmrs(
    case_id: int, groups: tuple
) -> None:
    configuration = gentv_manifest(case_id)["configuration"]
    pdus = configuration["pusch_all"]
    assert len(pdus) == len(groups)
    assert [
        (
            pdu["rbStart"],
            pdu["rbSize"],
            pdu["mcsIndex"],
            pdu["nrOfLayers"],
            tuple(pdu["_yaml_portIdx"]),
            tuple(index for index, present in enumerate(pdu["DmrsSymbPos"]) if present),
        )
        for pdu in pdus
    ] == list(groups)
    assert [pdu["idxUeg"] for pdu in pdus] == list(range(len(groups)))
    assert [pdu["idxUE"] for pdu in pdus] == list(range(len(groups)))
    assert [pdu["seed"] for pdu in pdus] == list(range(case_id, case_id + len(groups)))
    rnti_base = 20000 if case_id == 7999 else 0
    assert [pdu["RNTI"] for pdu in pdus] == list(
        range(rnti_base, rnti_base + len(groups))
    )
    assert configuration["simulation"]["alg"]["ChEst_alg_selector"] == 1
    assert configuration["simulation"]["subslot_proc_option"] == 0
    assert [pdu["portIdx"] for pdu in configuration["_yaml_document"]["pusch"]] == [
        ports[0] if len(ports) == 1 else list(ports) for *_, ports, _ in groups
    ]

    case = pusch_gentv_case(case_id)
    assert len(case.configs) == len(groups)
    assert case.workflow.kind == "multi_ue"
    for index, (config, group) in enumerate(zip(case.configs, groups, strict=True)):
        rb_start, rb_size, mcs, layers, ports, dmrs_symbols = group
        assert config.allocation.rb_start == rb_start
        assert config.allocation.rb_size == rb_size
        assert config.allocation.layers == layers
        assert config.coding.mcs_index == mcs
        assert config.dmrs.port_indices == tuple(port + 1 for port in ports)
        assert config.dmrs.symbols == tuple(symbol + 1 for symbol in dmrs_symbols)
        assert config.ue_group_index == index
        assert config.receiver.channel_estimator == 1
        assert config.receiver.subslot_processing_option == 0


@pytest.mark.parametrize("selection", ("selected", "compact", "full"))
def test_ml_chest_cases_are_in_regression_selections(selection: str) -> None:
    assert set(ML_CHEST_GROUPS) <= set(_parse_case_selection([selection]))


@pytest.mark.parametrize("case_id", (7997, 7999))
def test_ml_chest_fdm_ports_survive_public_authoring(case_id: int) -> None:
    from aerial_lls.sim.topology.mapping import resolve_pusch_config

    case = pusch_gentv_case(case_id)
    scenario = case.scenario
    for authored, expected in zip(scenario.channels, case.configs, strict=True):
        actual = resolve_pusch_config(
            authored,
            scenario.carrier,
            scenario.grid,
            gnb_antennas=scenario.gnb.antennas,
        )
        assert actual.dmrs.port_indices == expected.dmrs.port_indices


@pytest.mark.parametrize("ports", ((0,), (0, 0), (-1, 2), (0, 8), (0, True)))
def test_public_pusch_rejects_invalid_explicit_ports(ports: tuple) -> None:
    from aerial_lls.sim.topology.channels import Pusch

    with pytest.raises(ValueError, match="DMRS ports"):
        Pusch(layers=2, dmrs_port_indices=ports)

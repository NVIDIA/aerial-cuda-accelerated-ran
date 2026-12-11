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

"""PDU/TBS ownership and exact policy boundaries for the DL migration."""

from __future__ import annotations

import ast
import math

import numpy as np

from aerial_lls.pdsch.config_catalog import selected_case_ids
from aerial_lls.pdsch.pdu import build_pdsch_pdu
from aerial_lls.pdsch.tbs import (
    derive_pdsch_tbs,
    gnb_pdsch_rb_count,
    ue_pdsch_rb_count,
)
from aerial_lls.pdsch.workflow import _prepare_case
from aerial_lls.sim.slots.downlink_receiver import UeDlGenMac2PhyPdu
from aerial_lls.sim.slots.downlink_transmitter import gNbDlGenMac2PhyPdu
from tests._paths import PROJECT_ROOT

ROOT = PROJECT_ROOT


def _clone_exact(value):
    if isinstance(value, np.ndarray):
        return (str(value.dtype), value.shape, value.tolist())
    if isinstance(value, dict):
        return tuple((key, _clone_exact(item)) for key, item in value.items())
    if isinstance(value, (list, tuple)):
        return tuple(_clone_exact(item) for item in value)
    return value


def _legacy_tbs(pdsch, table, rb_count):
    mcs = int(pdsch.mcsIndex)
    table_index = int(pdsch.mcsTable)
    tables = {
        0: table.McsTable1,
        1: table.McsTable2,
        2: table.McsTable3,
        3: table.McsTable4,
    }
    authored = (
        (table_index == 3 and mcs > 26)
        or (table_index in (1, 4, 5) and mcs > 27)
        or (table_index in (0, 2) and mcs > 28)
    )
    if mcs == 100:
        qam, rate = 2, 1.0
    elif authored:
        qam = int(pdsch.qamModOrder)
        rate = float(pdsch.targetCodeRate) / 10 / 1024
    else:
        qam, rate_x1024 = tables[table_index][mcs]
        rate = rate_x1024 / 1024
    start = int(pdsch.StartSymbolIndex)
    count = int(pdsch.NrOfSymbols)
    dmrs = sum(pdsch.DmrsSymbPos[start : start + count])
    if int(pdsch.numDmrsCdmGrpsNoData) == 1:
        dmrs /= 2
    n_info = (
        rb_count * min(156, 12 * (count - dmrs)) * int(pdsch.nrOfLayers) * rate * qam
    )
    if n_info <= 3824:
        exponent = max(3, math.floor(math.log2(n_info)) - 6)
        rounded = max(24, 2**exponent * math.floor(n_info / 2**exponent))
        tbs = next(value for value in table.TBS_table if value >= rounded)
    else:
        exponent = math.floor(math.log2(n_info - 24)) - 5
        matlab_round = math.floor((n_info - 24) / 2**exponent + 0.5)
        rounded = max(3840, 2**exponent * matlab_round)
        if rate < 1 / 4:
            blocks = math.ceil((n_info + 24) / 3816)
        elif rounded > 8424:
            blocks = math.ceil((rounded + 24) / 8424)
        else:
            blocks = 1
        tbs = 8 * blocks * math.ceil((rounded + 24) / (8 * blocks)) - 24
    return (
        int(qam),
        float(rate),
        float(n_info),
        int(tbs),
        int(pdsch.TBSize) if authored else math.ceil(tbs / 8),
    )


def test_shared_tbs_helper_preserves_distinct_gnb_and_ue_rb_policies() -> None:
    _manifest, configuration, _mac = _prepare_case(3279, None)
    pdsch = configuration.pdsch[0]
    gnb_rb_count = gnb_pdsch_rb_count(pdsch)
    ue_rb_count = ue_pdsch_rb_count(pdsch)

    assert gnb_rb_count == 22
    assert ue_rb_count == 73
    gnb = derive_pdsch_tbs(pdsch, configuration.table, rb_count=gnb_rb_count)
    ue = derive_pdsch_tbs(pdsch, configuration.table, rb_count=ue_rb_count)
    assert gnb.n_info != ue.n_info
    assert gnb.tb_size_bytes != ue.tb_size_bytes


def test_shared_tbs_helper_matches_both_legacy_policies_for_all_pdsch_pdus() -> None:
    compared = 0
    for case_id in selected_case_ids():
        _manifest, configuration, _mac = _prepare_case(case_id, None)
        for pdsch in configuration.pdsch:
            for rb_count in (gnb_pdsch_rb_count(pdsch), ue_pdsch_rb_count(pdsch)):
                expected = _legacy_tbs(pdsch, configuration.table, rb_count)
                actual = derive_pdsch_tbs(pdsch, configuration.table, rb_count=rb_count)
                assert (
                    actual.qam_mod_order,
                    actual.code_rate,
                    actual.n_info,
                    actual.tbs_bits,
                    actual.tb_size_bytes,
                ) == expected, (case_id, rb_count)
                compared += 1
    assert compared == 1820


def test_compatibility_facade_is_exactly_the_channel_owned_pdsch_builder() -> None:
    _manifest, _configuration, direct_mac = _prepare_case(3201, None)
    _manifest, _configuration, facade_mac = _prepare_case(3201, None)

    direct = build_pdsch_pdu(direct_mac, 1, generate_payload=True)
    facade, returned_mac = gNbDlGenMac2PhyPdu(
        facade_mac, "pdsch", 1, generate_payload=True
    )

    assert returned_mac is facade_mac
    assert _clone_exact(direct) == _clone_exact(facade)
    assert direct_mac.Config.SimCtrl.matlabRngStream.offset == (
        facade_mac.Config.SimCtrl.matlabRngStream.offset
    )


def test_native_1024qam_table_uses_qam10_lbrm_ceiling() -> None:
    for case_id in range(3363, 3371):
        _manifest, _configuration, mac = _prepare_case(case_id, None)
        pdu = build_pdsch_pdu(mac, 1, generate_payload=False)

        assert pdu.qamModOrder == 10
        assert pdu.maxQm == 10


def test_ue_builder_consumes_shared_tbs_helper_with_ue_policy() -> None:
    _manifest, configuration, mac = _prepare_case(3279, None)
    expected = derive_pdsch_tbs(
        configuration.pdsch[0],
        configuration.table,
        rb_count=ue_pdsch_rb_count(configuration.pdsch[0]),
    )

    pdu, returned_mac = UeDlGenMac2PhyPdu(mac, "pdsch", 1)

    assert returned_mac is mac
    assert pdu.TBSize == expected.tb_size_bytes
    assert "payload" not in pdu
    assert "idxUeg" not in pdu


def test_channel_owned_pdu_modules_do_not_import_sim() -> None:
    for channel in ("ssb", "pdcch", "pdsch", "csirs", "bfw"):
        path = ROOT / "src" / "aerial_lls" / channel / "pdu.py"
        tree = ast.parse(path.read_text())
        imports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.append(node.module)
        assert not any(name.startswith("aerial_lls.sim") for name in imports)


def test_channel_owned_tx_contributions_do_not_import_sim() -> None:
    for channel in ("ssb", "pdcch", "pdsch", "csirs", "bfw"):
        path = ROOT / "src" / "aerial_lls" / channel / "contribution.py"
        tree = ast.parse(path.read_text())
        imports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.append(node.module)
        assert not any(name.startswith("aerial_lls.sim") for name in imports)


def test_ue_projection_no_longer_imports_downlink_transmitter() -> None:
    path = ROOT / "src" / "aerial_lls" / "sim" / "slots" / "downlink_receiver.py"
    assert "aerial_lls.sim.slots.downlink_transmitter" not in path.read_text()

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

"""Spreadsheet performance cases preserve authored group ordering and final metadata."""

import importlib
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("downlink", [False, True])
def test_spreadsheet_groups_keep_all_pdus_and_final_group_metadata(
    monkeypatch, tmp_path, grouped, downlink
):
    pd = pytest.importorskip("pandas")
    suffix = "_ueg" if grouped else ""
    module = importlib.import_module(
        f"aerial_lls.regression.launch_patterns.genCfgTV_perf_ss_vf{suffix}"
    )
    usecase, name = ("V08", "V08-DS-42") if downlink else ("V16", "V16-US-03")
    pipeline = "PDSCH" if downlink else "PUSCH"
    sheet = f"{usecase}_synthetic_{pipeline}"
    raw = pd.DataFrame(np.zeros((19, 5), dtype=object))
    raw.iloc[1, 2:] = [name, np.nan, np.nan]
    # Carrier fields deliberately differ; the last group owns the final metadata.
    for column, (
        grid,
        mu,
        rf,
        prb,
        symbols,
        dmrs,
        maximum,
        mcs,
        users,
        layers,
    ) in enumerate(
        [
            (51, 0, 2, 3, 6, 1, 1, 0, 1, 1),
            (106, 1, 4, 5, 10, 1, 1, 10, 2, 2),
            (273, 1, 8, 7, 14, 2, 2, 20, 1, 4),
        ],
        2,
    ):
        for row, value in {
            1: grid,
            3: column - 1,
            5: mu,
            6: rf,
            8: prb,
            9: symbols,
            10: dmrs,
            11: maximum,
            13: 1,
            14: mcs,
            15: users,
            16: layers,
        }.items():
            raw.iloc[row + 2, column] = value
    monkeypatch.setattr(pd, "ExcelFile", lambda _: SimpleNamespace(sheet_names=[sheet]))
    monkeypatch.setattr(pd, "read_excel", lambda *args, **kwargs: raw.copy())
    monkeypatch.chdir(tmp_path)
    workbook = tmp_path / "synthetic.xlsm"
    workbook.touch()
    emitted = []
    monkeypatch.setattr(
        module,
        "WriteYaml",
        lambda path, system: emitted.append((str(path), deepcopy(system))),
    )
    runs = []
    monkeypatch.setattr(
        module, "runSim", lambda path, base: runs.append((path, base)) or (2,)
    )
    if grouped:
        module._sheet_data.cache_clear()
        module._sheet_names.cache_clear()
    else:
        monkeypatch.setattr(module, "updateAlgFlag", lambda system: system)
    assert getattr(module, f"genCfgTV_perf_ss_vf{suffix}")(str(workbook)) == (2, 1)
    assert len(emitted) == len(runs) == 1
    path, system = emitted[0]
    link = "slot0" if downlink else "snrdb40.00"
    base = f"TV_cuphy_{name}_{link}_MIMO4x8_PRB7_DataSyms12_qam64"
    assert runs == [(path, base)]
    assert path == f"GPU_test_input/{base}.yaml"
    assert dict(system.carrier) == {
        "N_grid_size_mu": 273,
        "mu": 1,
        "Nant_gNB": 8,
        "Nant_UE": 4,
    }
    pdus = system.pdsch if downlink else system.pusch
    assert [pdu.idxUE for pdu in pdus] == [0, 1, 2, 3]
    assert [pdu.idxUeg for pdu in pdus] == [0, 1, 1, 2]
    assert [pdu.rbStart for pdu in pdus] == [0, 3, 3, 8]
    assert [pdu.rbSize for pdu in pdus] == [3, 5, 5, 7]
    assert [pdu.seed for pdu in pdus] == [sum(map(ord, name)) + i for i in range(4)]
    assert [pdu.portIdx for pdu in pdus] == [0, [0, 1], [2, 3], [0, 1, 2, 3]]
    assert system.SimCtrl.N_UE == 4
    assert pdus[-1].DmrsSymbPos == [0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    if grouped and not downlink:
        assert [pdu.TransformPrecoding for pdu in pdus] == [0, 0, 0, 1]
        assert [pdu.csiPart1BitLength for pdu in pdus] == [33] * 4
    if grouped and downlink:
        assert len(system.csirs) == system.testAlloc.csirs == 1

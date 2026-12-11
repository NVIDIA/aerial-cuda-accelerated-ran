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

"""Complete translation of ``test/genCfgTV_perf_ss.m`` using pandas for XLSM I/O."""

from copy import deepcopy
from pathlib import Path
from types import ModuleType as _ModuleType

import numpy as np

from aerial_lls.interop.matlab.payload import matlab_parfor_client_isolated
from aerial_lls.interop.matlab.structure import struct
from aerial_lls.interop.matlab.yaml_io import WriteYaml
from aerial_lls.regression.parallel_cases import (
    replay_output,
    run_case_calls,
    validate_workers,
)

_MOD = {
    1: [2] * 10 + [4] * 7 + [6] * 12,
    2: [2] * 5 + [4] * 6 + [6] * 9 + [8] * 8,
    3: [2] * 15 + [4] * 6 + [6] * 8,
}


def _append_spreadsheet_channel_cases(
    is_fapi: int,
    pandas_module: _ModuleType,
    workbook_path: Path,
    sheet_name: str,
    cases: list[tuple[str, str, list[object], int]],
    sheet_parts: list[str],
) -> None:
    """Read one selected worksheet and append its authored channel cases in column order."""
    data = pandas_module.read_excel(workbook_path, sheet_name=sheet_name, header=1)
    while data.shape[1] and data.iloc[:, 0].isna().all():
        data = data.iloc[:, 1:]
    data = data.iloc[:14, 2:]
    for column in data.columns:
        cases.append((sheet_parts[1], str(column), data[column].tolist(), is_fapi))


@matlab_parfor_client_isolated
def genCfgTV_perf_ss(spreadsheet, tc_list=None, is_fapi=0, *, workers=1):
    validate_workers(workers)
    path = Path(spreadsheet)
    if not path.is_file():
        raise FileNotFoundError(f"Unable to find spreadsheet {spreadsheet}")
    try:
        import pandas as pd
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "pandas and openpyxl are required for XLSM performance generation"
        ) from exc
    workbook = pd.ExcelFile(path)
    selected = list(workbook.sheet_names if not tc_list else tc_list)
    cases = []
    for sheet in workbook.sheet_names:
        if not any(str(name) in sheet for name in selected) or len(sheet) < 5:
            continue
        parts = [x.strip() for x in sheet.split("-")]
        if len(parts) < 2 or parts[1] not in ("PUSCH", "PDSCH"):
            continue
        print(f"\n**** Start Processing Sheet: {sheet} ****")
        # MATLAB readtable detects row 2 as the variable-name row and starts
        # its table range at column B.  Keep the intentionally blank spacer
        # column C, then select table columns 3:end (raw column D onward).
        _append_spreadsheet_channel_cases(
            is_fapi=is_fapi,
            pandas_module=pd,
            workbook_path=path,
            sheet_name=sheet,
            cases=cases,
            sheet_parts=parts,
        )
    if workers == 1:
        return sum(_spreadsheet_case(*case) for case in cases), len(cases)
    calls = [
        (
            "aerial_lls.regression.launch_patterns.genCfgTV_perf_ss",
            "_spreadsheet_case",
            case,
            {},
        )
        for case in cases
    ]
    errors = 0
    for result, output in run_case_calls(calls, workers):
        replay_output(output)
        errors += int(result)
    return errors, len(cases)


def _spreadsheet_case(pipeline, name, values, is_fapi):
    from aerial_lls.regression.runsim_application import runSim
    from aerial_lls.sim.configuration.initSysPar import initSysPar
    from aerial_lls.sim.configuration.updateAlgFlag import updateAlgFlag

    mu = int(values[1])
    rf = int(values[2])
    prb = int(values[4])
    symbols = int(values[5])
    dmrs_symbols = int(values[6])
    max_len = int(values[7])
    mcs_table = int(values[9])
    mcs_index = int(values[10])
    users = int(values[12])
    layers = int(values[13])
    modulation = _MOD[mcs_table][mcs_index]
    default = initSysPar()
    downlink = pipeline == "PDSCH"
    prototype = default.pdsch[0] if downlink else default.pusch[0]
    allocation = struct(
        dl=int(downlink),
        ul=int(not downlink),
        pdsch=users if downlink else 0,
        pusch=users if not downlink else 0,
        ssb=0,
        pdcch=0,
        csirs=0,
        prach=0,
        pucch=0,
        srs=0,
    )
    system = struct(
        testAlloc=allocation,
        carrier=struct(
            N_grid_size_mu={0: 106, 1: 273}[mu], mu=mu, Nant_gNB=rf, Nant_UE=layers
        ),
        SimCtrl=struct(N_UE=users, N_slot_run=1, genTV=struct(slotIdx=0, FAPI=is_fapi)),
    )
    pdus = []
    for user in range(users):
        pdu = deepcopy(prototype)
        pdu.rbStart = 0
        pdu.rbSize = prb
        pdu.StartSymbolIndex = 14 - symbols
        pdu.NrOfSymbols = symbols
        pdu.DmrsSymbPos = [0, 0, 1, max_len - 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        pdu.nrOfLayers = layers
        pdu.mcsTable = mcs_table - 1
        pdu.mcsIndex = mcs_index
        pdu.portIdx = [
            (user * layers + port) % 8 if downlink else user * layers + port
            for port in range(layers)
        ]
        pdu.idxUE = user
        pdu.seed = sum(ord(c) for c in name) + user
        if downlink:
            pdu.SCID = user * layers // 8
        if isinstance(pdu.portIdx, (list, tuple)) and len(pdu.portIdx) == 1:
            pdu.portIdx = pdu.portIdx[0]
        if not downlink:
            _normalize_pusch_yaml_shape(pdu)
        pdus.append(pdu)
    system["pdsch" if downlink else "pusch"] = pdus
    if not downlink:
        # MATLAB creates this nested structure on first dotted assignment in
        # updateAlgFlag; make that value-semantics behavior explicit.
        system.SimCtrl.alg = struct()
    system = updateAlgFlag(system)
    if downlink:
        base = f"TV_cuphy_{name}_slot0_MIMO{users * layers}x{rf}_PRB{prb}_DataSyms{symbols - dmrs_symbols}_qam{2**modulation}"
    else:
        base = f"TV_cuphy_{name}_snrdb40.00_MIMO{users * layers}x{rf}_PRB{prb}_DataSyms{symbols - dmrs_symbols}_qam{2**modulation}"
    path = Path("GPU_test_input") / f"{base}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    WriteYaml(path, system)
    return runSim(str(path), base)[0]


def _normalize_pusch_yaml_shape(pdu) -> None:
    """Match WriteYaml shapes produced by the MATLAB cfgPusch prototype."""

    if isinstance(pdu.portIdx, (list, tuple)) and len(pdu.portIdx) == 1:
        pdu.portIdx = pdu.portIdx[0]
    for name in (
        "calcCsi2Size_csi2MapIdx",
        "calcCsi2Size_nPart1Prms",
        "calcCsi2Size_prmOffsets",
        "calcCsi2Size_prmSizes",
        "calcCsi2Size_prmValues",
    ):
        if name in pdu:
            pdu[name] = [
                [item] for item in np.asarray(pdu[name]).reshape(-1, order="F").tolist()
            ]
    pdu.pop("rbBitmap", None)

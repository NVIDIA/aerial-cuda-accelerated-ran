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

"""Complete translation of ``genCfgTV_perf_ss_vf_ueg.m``."""

from __future__ import annotations

import math
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

from aerial_lls.interop.matlab.structure import struct
from aerial_lls.interop.matlab.yaml_io import WriteYaml
from aerial_lls.regression.launch_patterns.genCfgTV_perf_ss import (
    _normalize_pusch_yaml_shape,
)
from aerial_lls.regression.launch_patterns.genCfgTV_perf_ss_vf import (
    _parse_perf_ue_group,
    _PerfCase,
)
from aerial_lls.regression.parallel_cases import (
    replay_output,
    run_case_calls,
    validate_workers,
)
from aerial_lls.regression.runsim_application import runSim
from aerial_lls.sim.configuration.cfgCsirs import cfgCsirs
from aerial_lls.sim.configuration.initSysPar import initSysPar

_DFT_CASES = {
    f"{prefix}-US-{number:02d}"
    for prefix in ("V15", "V16")
    for number in (3, 4, 13, 14, 23, 24)
}


@lru_cache(maxsize=8)
def _sheet_names(path: str) -> tuple[str, ...]:
    import pandas as pd

    return tuple(pd.ExcelFile(path).sheet_names)


@lru_cache(maxsize=32)
def _sheet_data(path: str, sheet: str):
    import pandas as pd

    raw = pd.read_excel(path, sheet_name=sheet, header=None)
    while raw.shape[1] and raw.iloc[:, 0].isna().all():
        raw = raw.iloc[:, 1:]
    return tuple(raw.iloc[1, 2:].tolist()), raw.iloc[2:19, 2:]


def _sheet_case_names(path: str, sheet: str) -> list[str]:
    import pandas as pd

    headers, data = _sheet_data(path, sheet)
    names = []
    tc = 0
    while tc < data.shape[1]:
        if pd.isna(headers[tc]):
            tc += 1
            continue
        names.append(str(headers[tc]))
        groups = _perf_ueg_case_column_count(pd=pd, tc=tc, data=data, headers=headers)
        tc += groups
    return names


def _uci(pdu, usecase) -> None:
    part1 = {"U08": 33, "V16": 33, "U09": 6, "V15": 6, "U14": 37}.get(usecase)
    if part1 is None:
        return
    pdu.pduBitmap = 2**0 + 2**1 + 2**5
    pdu.harqAckBitLength = 4
    pdu.csiPart1BitLength = part1
    pdu.alphaScaling = 3
    pdu.betaOffsetHarqAck = 11
    pdu.betaOffsetCsi1 = 13
    pdu.betaOffsetCsi2 = 13
    pdu.rank = 1
    pdu.rankBitOffset = 0
    pdu.rankBitSize = 2


def _generate_perf_ueg_cases_parallel(
    matched_sheets, workers, _emit_header, path, case_names, is_fapi
):
    """Schedule selected spreadsheet cases and replay their ordered worker results."""
    selected_cases = [
        (sheet, name)
        for sheet in matched_sheets
        for name in _sheet_case_names(str(path), sheet)
        if case_names is None or name in {str(item) for item in case_names}
    ]
    calls = [
        (
            "aerial_lls.regression.launch_patterns.genCfgTV_perf_ss_vf_ueg",
            "genCfgTV_perf_ss_vf_ueg",
            (str(path), [sheet], is_fapi),
            {"case_names": [name], "workers": 1, "_emit_header": False},
        )
        for (sheet, name) in selected_cases
    ]
    errCnt = 0
    nTV = 0
    previous_sheet = None
    for (sheet, _name), (result, output) in zip(
        selected_cases, run_case_calls(calls, workers), strict=True
    ):
        if _emit_header and sheet != previous_sheet:
            print(f"\n**** Start Processing Sheet: {sheet} ****")
        previous_sheet = sheet
        replay_output(output)
        (case_errors, case_count) = result
        errCnt += int(case_errors)
        nTV += int(case_count)
    return (errCnt, nTV)


def _generate_perf_ueg_cases_serial(
    is_fapi, case_names, matched_sheets, _emit_header, path, pd
):
    """Scan selected sheet case columns, generate each case, and accumulate its errors."""
    requested_cases = None if case_names is None else {str(name) for name in case_names}
    errCnt = 0
    nTV = 0
    for sheet in matched_sheets:
        usecase = sheet[:3]
        pipeline = sheet[-5:]
        if _emit_header:
            print(f"\n**** Start Processing Sheet: {sheet} ****")
        (headers, data) = _sheet_data(str(path), sheet)
        tc = 0
        while tc < data.shape[1]:
            if pd.isna(headers[tc]):
                tc += 1
                continue
            name = str(headers[tc])
            groups = _perf_ueg_case_column_count(
                pd=pd, tc=tc, data=data, headers=headers
            )
            if requested_cases is not None and name not in requested_cases:
                tc += groups
                continue
            nTV += 1
            system, base = _build_perf_ueg_case_system(
                is_fapi=is_fapi,
                pipeline=pipeline,
                tc=tc,
                groups=groups,
                data=data,
                usecase=usecase,
                name=name,
            )
            cfg = Path("GPU_test_input") / f"{base}.yaml"
            WriteYaml(cfg, system)
            errCnt += runSim(str(cfg), base)[0]
            for file in Path("GPU_test_input").glob(f"*{base}*CSIRS_gNB_CUPHY*"):
                file.unlink()
            tc += groups
    return (errCnt, nTV)


def _build_perf_ueg_case_system(is_fapi, pipeline, tc, groups, data, usecase, name):
    """Build the selected case PDUs, CSI-RS, allocation, carrier, and final group TV name."""
    default = initSysPar()
    down = pipeline == "PDSCH"
    prototype = default.pdsch[0] if down else default.pusch[0]
    system = struct(pdsch=[]) if down else struct(pusch=[])
    case = _PerfCase(name, down, usecase)
    idx_ue = 0
    prb_pre = 0
    for group in range(tc, tc + groups):
        group_spec = _parse_perf_ue_group(data, group)
        idx_ue = _append_perf_ueg_user_pdus(
            group_spec, prototype, case, system, idx_ue, prb_pre
        )
        prb_pre += group_spec.prb
    # The final authored group determines the case carrier and artifact name.
    base = group_spec.tv_name(case)
    if down and usecase in ("V08", "F08"):
        csirs_rows = [
            (0, 1, 0, 3, 0, 273, 6, 8, 41),
            (0, 1, 0, 3, 0, 273, 10, 8, 41),
            (1, 4, 1, 2, 0, 273, 12, 8, 41),
        ]
        if name in ("V08-DS-42", "V08-DS-43"):
            csirs_rows = [(1, 4, 1, 2, 0, 51, 12, 8, 41)]
        system.csirs = []
        for idx, row in enumerate(csirs_rows):
            c = cfgCsirs()
            (
                c.CSIType,
                c.Row,
                c.CDMType,
                c.FreqDensity,
                c.StartRB,
                c.NrOfRBs,
                c.SymbL0,
                c.SymbL1,
                c.ScrambId,
            ) = row
            c.FreqDomain = [1] * 12
            c.idxUE = idx
            system.csirs.append(c)
    alloc = struct(
        dl=int(down),
        ul=int(not down),
        ssb=0,
        pdcch=0,
        pdsch=idx_ue if down else 0,
        prach=0,
        pucch=0,
        pusch=0 if down else idx_ue,
        srs=0,
    )
    if down:
        alloc.csirs = len(getattr(system, "csirs", []))
    system.testAlloc = alloc
    if "SimCtrl" not in system:
        system.SimCtrl = struct()
    system.SimCtrl.N_slot_run = 1
    system.SimCtrl.genTV = struct(slotIdx=0, FAPI=is_fapi)
    system.SimCtrl.N_UE = idx_ue
    system.carrier = struct(
        N_grid_size_mu=group_spec.grid,
        mu=group_spec.mu,
        Nant_gNB=group_spec.rf,
        Nant_UE=4,
    )
    return (system, base)


def _append_perf_ueg_user_pdus(group, prototype, case, system, idx_ue, prb_pre):
    """Append the parsed group's users with precoding, UCI, port and seed ordering."""
    for user in range(group.users):
        pdu = deepcopy(prototype)
        _configure_perf_ueg_precoding(
            case.downlink,
            case.usecase,
            group.layers,
            case.name,
            system,
            group.index,
            pdu,
        )
        pdu.rbStart = prb_pre
        pdu.rbSize = group.prb
        pdu.StartSymbolIndex = 14 - group.symbols
        pdu.NrOfSymbols = group.symbols
        pdu.DmrsSymbPos = [0, 0, 1, group.max_len - 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        pdu.nrOfLayers = group.layers
        pdu.mcsTable = group.mcs_table - 1
        pdu.mcsIndex = group.mcs_index
        pdu.portIdx = [user * group.layers + x for x in range(group.layers)]
        if case.downlink:
            pdu.portIdx = [x % 8 for x in pdu.portIdx]
            pdu.SCID = math.floor(user * group.layers / 8)
        else:
            _uci(pdu, case.usecase)
        if isinstance(pdu.portIdx, (list, tuple)) and len(pdu.portIdx) == 1:
            pdu.portIdx = pdu.portIdx[0]
        if not case.downlink:
            _normalize_pusch_yaml_shape(pdu)
        pdu.idxUeg = group.index
        pdu.idxUE = idx_ue
        pdu.seed = sum(map(ord, case.name)) + idx_ue
        system.pdsch.append(pdu) if case.downlink else system.pusch.append(pdu)
        idx_ue += 1
    return idx_ue


def _configure_perf_ueg_precoding(
    down, usecase, layers, name, system, idx_ueg, pdu
) -> None:
    """Apply the existing downlink beamforming and uplink DFT precoding controls."""
    if down and usecase in ("V08", "V15", "V16"):
        pdu.prcdBf = {4: 12, 2: 8, 1: 4}.get(layers, 0)
    if not down and name in _DFT_CASES:
        if "SimCtrl" not in system:
            system.SimCtrl = struct(alg=struct())
        if "alg" not in system.SimCtrl:
            system.SimCtrl.alg = struct()
        system.SimCtrl.alg.enableDftSOfdm = 1
        pdu.TransformPrecoding = 0 if idx_ueg < 2 else 1


def _perf_ueg_case_column_count(pd, tc, data, headers):
    """Count the labeled case column and its following unlabeled UE-group columns."""
    groups = 1
    while tc + groups < data.shape[1] and pd.isna(headers[tc + groups]):
        groups += 1
    return groups


def genCfgTV_perf_ss_vf_ueg(
    spreadsheet=None,
    tc_list=None,
    is_fapi=0,
    *,
    case_names=None,
    workers=1,
    _emit_header=True,
):
    validate_workers(workers)
    if spreadsheet is None:
        raise TypeError("Please specify the spreadsheet to use for the generation")
    path = Path(spreadsheet)
    if not path.is_file():
        raise FileNotFoundError(f"Unable to find spreadsheet {spreadsheet}")
    try:
        import pandas as pd
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "pandas and openpyxl are required for XLSM performance generation"
        ) from exc
    Path("GPU_test_input").mkdir(exist_ok=True)
    sheet_names = _sheet_names(str(path))
    selected = sheet_names if not tc_list else list(tc_list)
    matched_sheets = [
        sheet
        for sheet in sheet_names
        if any(str(x) in sheet for x in selected)
        and len(sheet) >= 5
        and sheet[-5:] in ("PUSCH", "PDSCH")
    ]
    if workers > 1:
        return _generate_perf_ueg_cases_parallel(
            matched_sheets=matched_sheets,
            workers=workers,
            _emit_header=_emit_header,
            path=path,
            case_names=case_names,
            is_fapi=is_fapi,
        )
    return _generate_perf_ueg_cases_serial(
        is_fapi=is_fapi,
        case_names=case_names,
        matched_sheets=matched_sheets,
        _emit_header=_emit_header,
        path=path,
        pd=pd,
    )


__all__ = ["genCfgTV_perf_ss_vf_ueg"]

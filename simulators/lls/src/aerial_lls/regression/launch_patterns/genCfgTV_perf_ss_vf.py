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

"""Complete translation of ``genCfgTV_perf_ss_vf.m``."""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass as _dataclass
from pathlib import Path

from aerial_lls.interop.matlab.payload import matlab_parfor_client_isolated
from aerial_lls.interop.matlab.structure import struct
from aerial_lls.interop.matlab.yaml_io import WriteYaml
from aerial_lls.regression.launch_patterns.genCfgTV_perf_ss import (
    _MOD,
    _normalize_pusch_yaml_shape,
)
from aerial_lls.regression.parallel_cases import (
    replay_output,
    run_case_calls,
    validate_workers,
)
from aerial_lls.regression.runsim_application import runSim
from aerial_lls.sim.configuration.initSysPar import initSysPar
from aerial_lls.sim.configuration.updateAlgFlag import updateAlgFlag


@_dataclass(frozen=True, slots=True)
class _PerfCase:
    name: str
    downlink: bool
    usecase: str


@_dataclass(frozen=True, slots=True)
class _PerfUeGroup:
    """The related carrier, allocation and user fields from one spreadsheet column."""

    grid: int
    index: int
    mu: int
    rf: int
    prb: int
    symbols: int
    dmrs_symbols: int
    max_len: int
    mcs_table: int
    mcs_index: int
    users: int
    layers: int
    modulation: int

    def tv_name(self, case):
        link = "slot0" if case.downlink else "snrdb40.00"
        return (
            f"TV_cuphy_{case.name}_{link}_MIMO{self.users * self.layers}x{self.rf}"
            f"_PRB{self.prb}_DataSyms{self.symbols - self.dmrs_symbols}_qam{2**self.modulation}"
        )


def _parse_perf_ue_group(data, column):
    values = data.iloc[:, column].tolist()
    return _PerfUeGroup(
        grid=int(values[1]),
        index=int(values[3]) - 1,
        mu=int(values[5]),
        rf=int(values[6]),
        prb=int(values[8]),
        symbols=int(values[9]),
        dmrs_symbols=int(values[10]),
        max_len=int(values[11]),
        mcs_table=int(values[13]),
        mcs_index=int(values[14]),
        users=int(values[15]),
        layers=int(values[16]),
        modulation=_MOD[int(values[13])][int(values[14])],
    )


def _generate_perf_vf_sheets_parallel(matched_sheets, workers, path, is_fapi):
    """Dispatch selected sheets and replay each worker result in the existing order."""
    calls = [
        (
            "aerial_lls.regression.launch_patterns.genCfgTV_perf_ss_vf",
            "genCfgTV_perf_ss_vf",
            (str(path), [sheet], is_fapi),
            {"workers": 1},
        )
        for sheet in matched_sheets
    ]
    errCnt = 0
    nTV = 0
    for result, output in run_case_calls(calls, workers):
        replay_output(output)
        (case_errors, case_count) = result
        errCnt += int(case_errors)
        nTV += int(case_count)
    return (errCnt, nTV)


def _generate_perf_vf_sheet(is_fapi, sheet, pd, path, errCnt, nTV):
    """Read one selected sheet and generate its three-column cases with the existing count accumulation."""
    pipeline = sheet[-5:]
    print(f"\n**** Start Processing Sheet: {sheet} ****")
    raw = pd.read_excel(path, sheet_name=sheet, header=None)
    while raw.shape[1] and raw.iloc[:, 0].isna().all():
        raw = raw.iloc[:, 1:]
    headers = raw.iloc[1, 2:].tolist()
    data = raw.iloc[2:19, 2:]
    for tc in range(0, data.shape[1], 3):
        nTV += 1
        name = str(headers[tc])
        case = _PerfCase(name, pipeline == "PDSCH", sheet[:3])
        default = initSysPar()
        down = case.downlink
        prototype = default.pdsch[0] if down else default.pusch[0]
        system = struct(pdsch=[]) if down else struct(pusch=[])
        idx_ue = 0
        prb_pre = 0
        for group in range(tc, min(tc + 3, data.shape[1])):
            group_spec = _parse_perf_ue_group(data, group)
            idx_ue = _append_perf_vf_group_users(
                group_spec, prototype, case, system, idx_ue, prb_pre
            )
            prb_pre += group_spec.prb
        # The final authored group determines the case carrier and artifact name.
        base = group_spec.tv_name(case)
        system.testAlloc = struct(
            dl=int(down),
            ul=int(not down),
            ssb=0,
            pdcch=0,
            pdsch=idx_ue if down else 0,
            csirs=0,
            prach=0,
            pucch=0,
            pusch=0 if down else idx_ue,
            srs=0,
        )
        system.SimCtrl = struct(
            N_slot_run=1, genTV=struct(slotIdx=0, FAPI=is_fapi), N_UE=idx_ue
        )
        system.carrier = struct(
            N_grid_size_mu=group_spec.grid,
            mu=group_spec.mu,
            Nant_gNB=group_spec.rf,
            Nant_UE=4,
        )
        if not down:
            system.SimCtrl.alg = struct()
        system = updateAlgFlag(system)
        cfg = Path("GPU_test_input") / f"{base}.yaml"
        WriteYaml(cfg, system)
        errCnt += runSim(str(cfg), base)[0]
    return (errCnt, nTV)


def _append_perf_vf_group_users(group, prototype, case, system, idx_ue, prb_pre):
    """Append the parsed group's users with its existing port and seed ordering."""
    for user in range(group.users):
        pdu = deepcopy(prototype)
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


@matlab_parfor_client_isolated
def genCfgTV_perf_ss_vf(spreadsheet=None, tc_list=None, is_fapi=0, *, workers=1):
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
    workbook = pd.ExcelFile(path)
    selected = workbook.sheet_names if not tc_list else list(tc_list)
    matched_sheets = [
        sheet
        for sheet in workbook.sheet_names
        if any((str(name) in sheet for name in selected))
        and len(sheet) >= 5
        and (sheet[-5:] in ("PUSCH", "PDSCH"))
    ]
    if workers > 1:
        return _generate_perf_vf_sheets_parallel(
            matched_sheets=matched_sheets, workers=workers, path=path, is_fapi=is_fapi
        )
    errCnt = 0
    nTV = 0
    for sheet in matched_sheets:
        errCnt, nTV = _generate_perf_vf_sheet(
            is_fapi=is_fapi, sheet=sheet, pd=pd, path=path, errCnt=errCnt, nTV=nTV
        )
    return (errCnt, nTV)


__all__ = ["genCfgTV_perf_ss_vf"]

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

"""Complete translation of ``genLP_cuphycp.m``."""

from __future__ import annotations

from pathlib import Path

from aerial_lls.interop.matlab.structure import struct
from aerial_lls.interop.matlab.yaml_io import WriteYaml
from aerial_lls.regression.parallel_cases import (
    adaptive_chunksize,
    replay_output,
    run_case_calls,
    validate_workers,
)


def init_launchPattern(LP, nSlot, nCell):
    LP.SCHED = []
    for slot in range(nSlot):
        LP.SCHED.append(
            struct(
                slot=slot,
                config=[struct(cell_index=cell, channels=[]) for cell in range(nCell)],
            )
        )
    return LP


def _fill_f08(lp, ncell) -> None:
    ul = "TVnr_CP_F08_US_01.1_gNB_FAPI_s5.h5"
    d1 = "TVnr_CP_F08_DS_01.1_gNB_FAPI_s5.h5"
    d2 = "TVnr_CP_F08_DS_01.2_gNB_FAPI_s5.h5"
    d3 = "TVnr_CP_F08_DS_01.1_126_gNB_FAPI_s5.h5"
    pbch = "TVnr_1902_gNB_FAPI_s0.h5"
    pcu = "demo_msg4_4_ant_pdcch_ul_gNB_FAPI_s7.h5"
    pcd = "demo_msg2_4_ant_pdcch_dl_gNB_FAPI_s7.h5"
    slots = [
        [pbch, d3],
        [d1],
        [d1],
        [d2],
        [ul],
        [d1],
        [d1],
        [pcd, pcu, d1],
        [d2],
        [ul],
        [d1],
        [d1],
        [d1],
        [d2],
        [ul],
        [d1],
        [d1],
        [d1],
        [d2],
        [ul],
    ]
    for cell in range(ncell):
        for idx, channels in enumerate(slots):
            lp.SCHED[idx].config[cell].channels = channels.copy()


def _fill_f14(lp, ncell) -> None:
    suffix = ["01", "33", "34", "35"]
    for cell in range(ncell):
        ul = f"TVnr_CP_F14_US_{suffix[cell]}_gNB_FAPI_s5.h5"
        dl = f"TVnr_CP_F14_DS_{suffix[cell]}_gNB_FAPI_s5.h5"
        for slot in range(20):
            lp.SCHED[slot].config[cell].channels = [
                ul if slot in (4, 9, 14, 19) else dl
            ]


def gen_launch_pattern_cuphycp(caseNum):
    if caseNum == 1:
        ncell = 3
        ul = "TV_fapi_V12-US-08_snrdb40.00_MIMO4x16_PRB82_DataSyms10_qam16.h5"
        dl = "TV_fapi_V14-DS-08_slot0_MIMO2x16_PRB82_DataSyms10_qam64.h5"
        lp = init_launchPattern(struct(Cell_Configs=[ul] * ncell), 20, ncell)
        for slot in range(20):
            for cell in range(ncell):
                lp.SCHED[slot].config[cell].channels = [
                    ul if slot in (4, 9, 14, 19) else dl
                ]
        filename = "V_M3"
    elif 2 <= caseNum <= 5:
        ncell = caseNum - 1
        ul = "TVnr_CP_F08_US_01.1_gNB_FAPI_s5.h5"
        lp = init_launchPattern(struct(Cell_Configs=[ul] * ncell), 20, ncell)
        _fill_f08(lp, ncell)
        filename = f"F08_{ncell}C"
    elif 6 <= caseNum <= 9:
        ncell = caseNum - 5
        suffix = ["01", "33", "34", "35"]
        configs = [f"TVnr_CP_F14_US_{suffix[x]}_gNB_FAPI_s5.h5" for x in range(ncell)]
        lp = init_launchPattern(struct(Cell_Configs=configs), 20, ncell)
        _fill_f14(lp, ncell)
        filename = f"F13_{ncell}C"
    else:
        raise ValueError("caseNum is not supported")
    target = Path("GPU_test_input") / f"launch_pattern_{filename}.yaml"
    target.parent.mkdir(exist_ok=True)
    WriteYaml(target, lp)
    return lp


def genLP_cuphycp(caseSet=None, *, workers=1):
    del caseSet
    validate_workers(workers)
    cases = list(range(1, 10))
    if workers == 1:
        for case in cases:
            gen_launch_pattern_cuphycp(case)
        return 0
    calls = [
        (
            "aerial_lls.regression.launch_patterns.genLP_cuphycp",
            "gen_launch_pattern_cuphycp",
            (case,),
            {},
        )
        for case in cases
    ]
    chunksize = adaptive_chunksize(len(calls), workers, target_chunks_per_worker=16)
    for _, output in run_case_calls(calls, workers, chunksize=chunksize):
        replay_output(output)
    return 0


__all__ = ["genLP_cuphycp", "gen_launch_pattern_cuphycp", "init_launchPattern"]

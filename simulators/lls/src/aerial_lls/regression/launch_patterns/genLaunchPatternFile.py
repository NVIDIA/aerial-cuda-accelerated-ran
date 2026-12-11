# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Executable line-to-line translation of ``genLaunchPatternFile.m``.

Each MATLAB switch arm is translated into a shallow Python builder to avoid
Python's static nesting limit while retaining every source branch.
"""

# Preserve compatibility initialization and rebinding order.
# isort: off
from __future__ import annotations

from pathlib import Path
import shutil

from aerial_lls.regression.launch_patterns._matlab_runtime import (
    WriteYaml,
    arange,
    cellarray,
    char,
    concat,
    copy,
    dot,
    function,
    isfield,
    length,
    mod,
    np,
    size,
    sprintf,
    string,
    struct,
    sum,
    warning,
)
from aerial_lls.regression.launch_patterns._matlab_runtime import (
    cellarray as _MatlabCellArray,
)
from aerial_lls.regression.launch_patterns._matlab_runtime import (
    struct as _LaunchPattern,
)
from aerial_lls.regression.parallel_cases import (
    adaptive_chunksize,
    replay_output,
    run_case_calls,
    validate_workers,
)
# isort: on


@function
def case_1(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 49-53
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_1001_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_1001_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_2(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 55-59
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_2001_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_2001_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_3(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 61-65
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_3201_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_3201_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_4(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 67-71
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_4001_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_4001_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_5(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 73-77
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_5001_gNB_FAPI_s1.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_5001_gNB_FAPI_s1.h5"]))
    return LP


@function
def case_6(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 79-83
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_6301_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_6301_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_7(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 85-89
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_7201_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_7201_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_11(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 91-95
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_12(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 97-101
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_0603_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_0603_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_13(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 103-107
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_14(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 109-133
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_0660_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_0603_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_0644_gNB_FAPI_s0.h5"]))
    LP.SCHED[7].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[9].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[11].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[12].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[13].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_0652_gNB_FAPI_s0.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_0660_gNB_FAPI_s0.h5"]))
    LP.SCHED[17].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[18].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[19].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_15(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 135-159
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_0660_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_0603_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_0644_gNB_FAPI_s0.h5"]))
    LP.SCHED[7].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[9].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[11].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[12].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[13].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_0652_gNB_FAPI_s0.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_0660_gNB_FAPI_s0.h5"]))
    LP.SCHED[17].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[18].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[19].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_16(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 161-166
    nCell = 2
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5","TVnr_0205_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[1].config[2].channels = copy(cellarray(["TVnr_0205_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_17(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 168-173
    nCell = 2
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_0644_gNB_FAPI_s0.h5","TVnr_0645_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_0644_gNB_FAPI_s0.h5"]))
    LP.SCHED[1].config[2].channels = copy(cellarray(["TVnr_0645_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_18(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 175-219
    nCell = 2
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5","TVnr_0205_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_0660_gNB_FAPI_s0.h5","TVnr_0661_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[1].config[2].channels = copy(cellarray(["TVnr_0205_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[2].channels = copy(cellarray(["TVnr_0205_gNB_FAPI_s0.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[3].config[2].channels = copy(cellarray(["TVnr_0205_gNB_FAPI_s0.h5"]))
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[4].config[2].channels = copy(cellarray(["TVnr_0205_gNB_FAPI_s0.h5"]))
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_0636_gNB_FAPI_s0.h5"]))
    LP.SCHED[5].config[2].channels = copy(cellarray(["TVnr_0637_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_0644_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[2].channels = copy(cellarray(["TVnr_0645_gNB_FAPI_s0.h5"]))
    LP.SCHED[7].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[7].config[2].channels = copy(cellarray(["TVnr_0205_gNB_FAPI_s0.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[8].config[2].channels = copy(cellarray(["TVnr_0205_gNB_FAPI_s0.h5"]))
    LP.SCHED[9].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[9].config[2].channels = copy(cellarray(["TVnr_0205_gNB_FAPI_s0.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[10].config[2].channels = copy(cellarray(["TVnr_0205_gNB_FAPI_s0.h5"]))
    LP.SCHED[11].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[11].config[2].channels = copy(cellarray(["TVnr_0229_gNB_FAPI_s0.h5"]))
    LP.SCHED[12].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[12].config[2].channels = copy(cellarray(["TVnr_0229_gNB_FAPI_s0.h5"]))
    LP.SCHED[13].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[13].config[2].channels = copy(cellarray(["TVnr_0229_gNB_FAPI_s0.h5"]))
    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[14].config[2].channels = copy(cellarray(["TVnr_0229_gNB_FAPI_s0.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_0652_gNB_FAPI_s0.h5"]))
    LP.SCHED[15].config[2].channels = copy(cellarray(["TVnr_0653_gNB_FAPI_s0.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_0660_gNB_FAPI_s0.h5"]))
    LP.SCHED[16].config[2].channels = copy(cellarray(["TVnr_0661_gNB_FAPI_s0.h5"]))
    LP.SCHED[17].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[17].config[2].channels = copy(cellarray(["TVnr_0229_gNB_FAPI_s0.h5"]))
    LP.SCHED[18].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[18].config[2].channels = copy(cellarray(["TVnr_0229_gNB_FAPI_s0.h5"]))
    LP.SCHED[19].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[19].config[2].channels = copy(cellarray(["TVnr_0229_gNB_FAPI_s0.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[20].config[2].channels = copy(cellarray(["TVnr_0229_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_19(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 221-226
    nCell = 2
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_3201_gNB_FAPI_s0.h5","TVnr_3249_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_3201_gNB_FAPI_s0.h5"]))
    LP.SCHED[1].config[2].channels = copy(cellarray(["TVnr_3249_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_20(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 228-233
    nCell = 2
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_7342_gNB_FAPI_s0.h5","TVnr_7343_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_7342_gNB_FAPI_s0.h5"]))
    LP.SCHED[1].config[2].channels = copy(cellarray(["TVnr_7343_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_21(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 235-243
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnrPUSCH_HARQ4_7324_gNB_FAPI_s0.h5"]))
    LP.config_static_harq_proc_id = copy(1)

    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnrPUSCH_HARQ4_7324_gNB_FAPI_s0.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnrPUSCH_HARQ4_7324_gNB_FAPI_s1.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnrPUSCH_HARQ4_7324_gNB_FAPI_s2.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnrPUSCH_HARQ4_7324_gNB_FAPI_s3.h5"]))
    return LP


@function
def case_22(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 245-251
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnrPUSCH_HARQ2_7326_gNB_FAPI_s0.h5"]))
    LP.config_static_harq_proc_id = copy(1)

    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnrPUSCH_HARQ2_7326_gNB_FAPI_s0.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnrPUSCH_HARQ2_7326_gNB_FAPI_s1.h5"]))
    return LP


@function
def case_23(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 253-297
    nCell = 2
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5","TVnr_0205_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_0660_gNB_FAPI_s0.h5","TVnr_0661_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[1].config[2].channels = copy(cellarray(["TVnr_0205_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[2].channels = copy(cellarray(["TVnr_0205_gNB_FAPI_s0.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[3].config[2].channels = copy(cellarray(["TVnr_0205_gNB_FAPI_s0.h5"]))
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[4].config[2].channels = copy(cellarray(["TVnr_0205_gNB_FAPI_s0.h5"]))
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_0636_gNB_FAPI_s0.h5"]))
    LP.SCHED[5].config[2].channels = copy(cellarray(["TVnr_0637_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_0644_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[2].channels = copy(cellarray(["TVnr_0645_gNB_FAPI_s0.h5"]))
    LP.SCHED[7].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[7].config[2].channels = copy(cellarray(["TVnr_0205_gNB_FAPI_s0.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[8].config[2].channels = copy(cellarray(["TVnr_0205_gNB_FAPI_s0.h5"]))
    LP.SCHED[9].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[9].config[2].channels = copy(cellarray(["TVnr_0205_gNB_FAPI_s0.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[10].config[2].channels = copy(cellarray(["TVnr_0205_gNB_FAPI_s0.h5"]))
    LP.SCHED[11].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[11].config[2].channels = copy(cellarray(["TVnr_0229_gNB_FAPI_s0.h5"]))
    LP.SCHED[12].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[12].config[2].channels = copy(cellarray(["TVnr_0229_gNB_FAPI_s0.h5"]))
    LP.SCHED[13].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[13].config[2].channels = copy(cellarray(["TVnr_0229_gNB_FAPI_s0.h5"]))
    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[14].config[2].channels = copy(cellarray(["TVnr_0229_gNB_FAPI_s0.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_0652_gNB_FAPI_s0.h5"]))
    #         LP.SCHED{15}.config{2}.channels = {'TVnr_0653_gNB_FAPI_s0.h5'};
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_0660_gNB_FAPI_s0.h5"]))
    LP.SCHED[16].config[2].channels = copy(cellarray(["TVnr_0661_gNB_FAPI_s0.h5"]))
    LP.SCHED[17].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[17].config[2].channels = copy(cellarray(["TVnr_0229_gNB_FAPI_s0.h5"]))
    #         LP.SCHED{18}.config{1}.channels = {'TVnr_0228_gNB_FAPI_s0.h5'};
    LP.SCHED[18].config[2].channels = copy(cellarray(["TVnr_0229_gNB_FAPI_s0.h5"]))
    LP.SCHED[19].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[19].config[2].channels = copy(cellarray(["TVnr_0229_gNB_FAPI_s0.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[20].config[2].channels = copy(cellarray(["TVnr_0229_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_24(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 299-323
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_0612_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_0612_gNB_FAPI_s0.h5"]))
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_0613_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_0614_gNB_FAPI_s0.h5"]))
    LP.SCHED[7].config[1].channels = copy(cellarray(["TVnr_0615_gNB_FAPI_s0.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["TVnr_0616_gNB_FAPI_s0.h5"]))
    LP.SCHED[9].config[1].channels = copy(cellarray(["TVnr_0617_gNB_FAPI_s0.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_0618_gNB_FAPI_s0.h5"]))
    LP.SCHED[11].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[12].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[13].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_0652_gNB_FAPI_s0.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_0653_gNB_FAPI_s0.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_0654_gNB_FAPI_s0.h5"]))
    LP.SCHED[17].config[1].channels = copy(cellarray(["TVnr_0655_gNB_FAPI_s0.h5"]))
    LP.SCHED[18].config[1].channels = copy(cellarray(["TVnr_0656_gNB_FAPI_s0.h5"]))
    LP.SCHED[19].config[1].channels = copy(cellarray(["TVnr_0657_gNB_FAPI_s0.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_0658_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_25(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 325-349
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_0612_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_0612_gNB_FAPI_s0.h5"]))
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_0613_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_0614_gNB_FAPI_s0.h5"]))
    LP.SCHED[7].config[1].channels = copy(cellarray(["TVnr_0615_gNB_FAPI_s0.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["TVnr_0616_gNB_FAPI_s0.h5"]))
    LP.SCHED[9].config[1].channels = copy(cellarray(["TVnr_0617_gNB_FAPI_s0.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_0618_gNB_FAPI_s0.h5"]))
    LP.SCHED[11].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[12].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[13].config[1].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_0652_gNB_FAPI_s0.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_0653_gNB_FAPI_s0.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_0654_gNB_FAPI_s0.h5"]))
    LP.SCHED[17].config[1].channels = copy(cellarray(["TVnr_0655_gNB_FAPI_s0.h5"]))
    LP.SCHED[18].config[1].channels = copy(cellarray(["TVnr_0656_gNB_FAPI_s0.h5"]))
    LP.SCHED[19].config[1].channels = copy(cellarray(["TVnr_0657_gNB_FAPI_s0.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_0658_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_26(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 351-395
    nCell = 2
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5","TVnr_0205_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_0612_gNB_FAPI_s0.h5","TVnr_0612_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[1].config[2].channels = copy(cellarray(["TVnr_0205_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[2].channels = copy(cellarray(["TVnr_0205_gNB_FAPI_s0.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[3].config[2].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_0612_gNB_FAPI_s0.h5"]))
    LP.SCHED[4].config[2].channels = copy(cellarray(["TVnr_0612_gNB_FAPI_s0.h5"]))
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_0613_gNB_FAPI_s0.h5"]))
    LP.SCHED[5].config[2].channels = copy(cellarray(["TVnr_0613_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_0614_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[2].channels = copy(cellarray(["TVnr_0614_gNB_FAPI_s0.h5"]))
    LP.SCHED[7].config[1].channels = copy(cellarray(["TVnr_0615_gNB_FAPI_s0.h5"]))
    LP.SCHED[7].config[2].channels = copy(cellarray(["TVnr_0615_gNB_FAPI_s0.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["TVnr_0616_gNB_FAPI_s0.h5"]))
    LP.SCHED[8].config[2].channels = copy(cellarray(["TVnr_0616_gNB_FAPI_s0.h5"]))
    LP.SCHED[9].config[1].channels = copy(cellarray(["TVnr_0617_gNB_FAPI_s0.h5"]))
    LP.SCHED[9].config[2].channels = copy(cellarray(["TVnr_0617_gNB_FAPI_s0.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_0618_gNB_FAPI_s0.h5"]))
    LP.SCHED[10].config[2].channels = copy(cellarray(["TVnr_0618_gNB_FAPI_s0.h5"]))
    LP.SCHED[11].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[11].config[2].channels = copy(cellarray(["TVnr_0229_gNB_FAPI_s0.h5"]))
    LP.SCHED[12].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[12].config[2].channels = copy(cellarray(["TVnr_0229_gNB_FAPI_s0.h5"]))
    LP.SCHED[13].config[1].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[13].config[2].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_0652_gNB_FAPI_s0.h5"]))
    LP.SCHED[14].config[2].channels = copy(cellarray(["TVnr_0652_gNB_FAPI_s0.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_0653_gNB_FAPI_s0.h5"]))
    LP.SCHED[15].config[2].channels = copy(cellarray(["TVnr_0653_gNB_FAPI_s0.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_0654_gNB_FAPI_s0.h5"]))
    LP.SCHED[16].config[2].channels = copy(cellarray(["TVnr_0654_gNB_FAPI_s0.h5"]))
    LP.SCHED[17].config[1].channels = copy(cellarray(["TVnr_0655_gNB_FAPI_s0.h5"]))
    LP.SCHED[17].config[2].channels = copy(cellarray(["TVnr_0655_gNB_FAPI_s0.h5"]))
    LP.SCHED[18].config[1].channels = copy(cellarray(["TVnr_0656_gNB_FAPI_s0.h5"]))
    LP.SCHED[18].config[2].channels = copy(cellarray(["TVnr_0656_gNB_FAPI_s0.h5"]))
    LP.SCHED[19].config[1].channels = copy(cellarray(["TVnr_0657_gNB_FAPI_s0.h5"]))
    LP.SCHED[19].config[2].channels = copy(cellarray(["TVnr_0657_gNB_FAPI_s0.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_0658_gNB_FAPI_s0.h5"]))
    LP.SCHED[20].config[2].channels = copy(cellarray(["TVnr_0658_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_27(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 397-421
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_0612_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_0612_gNB_FAPI_s0.h5"]))
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_0613_gNB_FAPI_s0.h5"]))
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_0614_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[7].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["TVnr_0615_gNB_FAPI_s0.h5"]))
    LP.SCHED[9].config[1].channels = copy(cellarray(["TVnr_0616_gNB_FAPI_s0.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_0617_gNB_FAPI_s0.h5"]))
    LP.SCHED[11].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[12].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[13].config[1].channels = copy(cellarray(["TVnr_0652_gNB_FAPI_s0.h5"]))
    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_0653_gNB_FAPI_s0.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_0654_gNB_FAPI_s0.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[17].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[18].config[1].channels = copy(cellarray(["TVnr_0655_gNB_FAPI_s0.h5"]))
    LP.SCHED[19].config[1].channels = copy(cellarray(["TVnr_0656_gNB_FAPI_s0.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_0657_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_28(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 423-447
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_0612_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_0612_gNB_FAPI_s0.h5"]))
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_0613_gNB_FAPI_s0.h5"]))
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_0614_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[7].config[1].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["TVnr_0615_gNB_FAPI_s0.h5"]))
    LP.SCHED[9].config[1].channels = copy(cellarray(["TVnr_0616_gNB_FAPI_s0.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_0617_gNB_FAPI_s0.h5"]))
    LP.SCHED[11].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[12].config[1].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[13].config[1].channels = copy(cellarray(["TVnr_0652_gNB_FAPI_s0.h5"]))
    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_0653_gNB_FAPI_s0.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_0654_gNB_FAPI_s0.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[17].config[1].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[18].config[1].channels = copy(cellarray(["TVnr_0655_gNB_FAPI_s0.h5"]))
    LP.SCHED[19].config[1].channels = copy(cellarray(["TVnr_0656_gNB_FAPI_s0.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_0657_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_29(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 449-493
    nCell = 2
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5","TVnr_0205_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_0612_gNB_FAPI_s0.h5","TVnr_0612_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[1].config[2].channels = copy(cellarray(["TVnr_0205_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[2].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_0612_gNB_FAPI_s0.h5"]))
    LP.SCHED[3].config[2].channels = copy(cellarray(["TVnr_0612_gNB_FAPI_s0.h5"]))
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_0613_gNB_FAPI_s0.h5"]))
    LP.SCHED[4].config[2].channels = copy(cellarray(["TVnr_0613_gNB_FAPI_s0.h5"]))
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_0614_gNB_FAPI_s0.h5"]))
    LP.SCHED[5].config[2].channels = copy(cellarray(["TVnr_0614_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[2].channels = copy(cellarray(["TVnr_0205_gNB_FAPI_s0.h5"]))
    LP.SCHED[7].config[1].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[7].config[2].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["TVnr_0615_gNB_FAPI_s0.h5"]))
    LP.SCHED[8].config[2].channels = copy(cellarray(["TVnr_0615_gNB_FAPI_s0.h5"]))
    LP.SCHED[9].config[1].channels = copy(cellarray(["TVnr_0616_gNB_FAPI_s0.h5"]))
    LP.SCHED[9].config[2].channels = copy(cellarray(["TVnr_0616_gNB_FAPI_s0.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_0617_gNB_FAPI_s0.h5"]))
    LP.SCHED[10].config[2].channels = copy(cellarray(["TVnr_0617_gNB_FAPI_s0.h5"]))
    LP.SCHED[11].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[11].config[2].channels = copy(cellarray(["TVnr_0229_gNB_FAPI_s0.h5"]))
    LP.SCHED[12].config[1].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[12].config[2].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[13].config[1].channels = copy(cellarray(["TVnr_0652_gNB_FAPI_s0.h5"]))
    LP.SCHED[13].config[2].channels = copy(cellarray(["TVnr_0652_gNB_FAPI_s0.h5"]))
    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_0653_gNB_FAPI_s0.h5"]))
    LP.SCHED[14].config[2].channels = copy(cellarray(["TVnr_0653_gNB_FAPI_s0.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_0654_gNB_FAPI_s0.h5"]))
    LP.SCHED[15].config[2].channels = copy(cellarray(["TVnr_0654_gNB_FAPI_s0.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[16].config[2].channels = copy(cellarray(["TVnr_0229_gNB_FAPI_s0.h5"]))
    LP.SCHED[17].config[1].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[17].config[2].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[18].config[1].channels = copy(cellarray(["TVnr_0655_gNB_FAPI_s0.h5"]))
    LP.SCHED[18].config[2].channels = copy(cellarray(["TVnr_0655_gNB_FAPI_s0.h5"]))
    LP.SCHED[19].config[1].channels = copy(cellarray(["TVnr_0656_gNB_FAPI_s0.h5"]))
    LP.SCHED[19].config[2].channels = copy(cellarray(["TVnr_0656_gNB_FAPI_s0.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_0657_gNB_FAPI_s0.h5"]))
    LP.SCHED[20].config[2].channels = copy(cellarray(["TVnr_0657_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_30(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 495-501
    nCell = 2
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_0190_gNB_FAPI_s0.h5","TVnr_0195_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_0190_gNB_FAPI_s0.h5"]))
    LP.SCHED[1].config[2].channels = copy(cellarray(["TVnr_0195_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_32(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 503-511
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_2001_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_2001_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_2028_gNB_FAPI_s0.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_2033_gNB_FAPI_s0.h5"]))
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_2803_gNB_FAPI_s0.h5"]))
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_2025_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_33(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 513-522
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_3201_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_3201_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_3230_gNB_FAPI_s0.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_3255_gNB_FAPI_s0.h5"]))
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_3321_gNB_FAPI_s0.h5"]))
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_3323_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_3004_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_34(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 524-530
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_4008_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_4008_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_4052_gNB_FAPI_s0.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_4801_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_36(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 532-539
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_6001_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_6001_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_6101_gNB_FAPI_s0.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_6201_gNB_FAPI_s0.h5"]))
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_6301_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_37(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 541-548
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_7201_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_7201_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_7280_gNB_FAPI_s0.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_7321_gNB_FAPI_s0.h5"]))
    return LP


def _build_case_41_168_pattern(nSlot: object) -> struct:

    LP = struct()
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_0530_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_8301_gNB_FAPI_s0.h5"]))

    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_0531_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_0530_gNB_FAPI_s0.h5"]))

    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_8302_gNB_FAPI_s0.h5"]))

    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_0531_gNB_FAPI_s0.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_0531_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_41(caseNum=None, nSlot=None, *args, **kwargs):
    # Original source lines 550-559
    return _build_case_41_168_pattern(nSlot)


def _build_case_42_169_pattern(nSlot: object) -> struct:

    LP = struct()
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_0530_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_0130_gNB_FAPI_s0.h5"]))

    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_0131_gNB_FAPI_s0.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_0131_gNB_FAPI_s0.h5"]))
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_8301_gNB_FAPI_s0.h5"]))

    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_0531_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_0530_gNB_FAPI_s0.h5"]))

    LP.SCHED[7].config[1].channels = copy(cellarray(["TVnr_0131_gNB_FAPI_s0.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["TVnr_0131_gNB_FAPI_s0.h5"]))
    LP.SCHED[9].config[1].channels = copy(cellarray(["TVnr_0131_gNB_FAPI_s0.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_0131_gNB_FAPI_s0.h5"]))
    LP.SCHED[11].config[1].channels = copy(cellarray(["TVnr_0131_gNB_FAPI_s0.h5"]))
    LP.SCHED[12].config[1].channels = copy(cellarray(["TVnr_0131_gNB_FAPI_s0.h5"]))
    LP.SCHED[13].config[1].channels = copy(cellarray(["TVnr_0131_gNB_FAPI_s0.h5"]))
    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_8302_gNB_FAPI_s0.h5"]))

    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_0531_gNB_FAPI_s0.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_0531_gNB_FAPI_s0.h5"]))
    LP.SCHED[17].config[1].channels = copy(cellarray(["TVnr_0131_gNB_FAPI_s0.h5"]))
    LP.SCHED[18].config[1].channels = copy(cellarray(["TVnr_0131_gNB_FAPI_s0.h5"]))
    LP.SCHED[19].config[1].channels = copy(cellarray(["TVnr_0131_gNB_FAPI_s0.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_0131_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_42(caseNum=None, nSlot=None, *args, **kwargs):
    # Original source lines 561-584
    return _build_case_42_169_pattern(nSlot)


def _build_case_43_170_pattern(nSlot: object) -> struct:

    LP = struct()
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_0532_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_8301_gNB_FAPI_s0.h5"]))

    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_0533_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_0532_gNB_FAPI_s0.h5"]))

    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_8302_gNB_FAPI_s0.h5"]))

    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_0533_gNB_FAPI_s0.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_0533_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_43(caseNum=None, nSlot=None, *args, **kwargs):
    # Original source lines 586-595
    return _build_case_43_170_pattern(nSlot)


def _build_case_44_171_pattern(nSlot: object) -> struct:

    LP = struct()
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_0532_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_0132_gNB_FAPI_s0.h5"]))

    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_0133_gNB_FAPI_s0.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_0133_gNB_FAPI_s0.h5"]))
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_8301_gNB_FAPI_s0.h5"]))

    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_0533_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_0532_gNB_FAPI_s0.h5"]))

    LP.SCHED[7].config[1].channels = copy(cellarray(["TVnr_0133_gNB_FAPI_s0.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["TVnr_0133_gNB_FAPI_s0.h5"]))
    LP.SCHED[9].config[1].channels = copy(cellarray(["TVnr_0133_gNB_FAPI_s0.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_0133_gNB_FAPI_s0.h5"]))
    LP.SCHED[11].config[1].channels = copy(cellarray(["TVnr_0133_gNB_FAPI_s0.h5"]))
    LP.SCHED[12].config[1].channels = copy(cellarray(["TVnr_0133_gNB_FAPI_s0.h5"]))
    LP.SCHED[13].config[1].channels = copy(cellarray(["TVnr_0133_gNB_FAPI_s0.h5"]))
    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_8302_gNB_FAPI_s0.h5"]))

    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_0533_gNB_FAPI_s0.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_0533_gNB_FAPI_s0.h5"]))
    LP.SCHED[17].config[1].channels = copy(cellarray(["TVnr_0133_gNB_FAPI_s0.h5"]))
    LP.SCHED[18].config[1].channels = copy(cellarray(["TVnr_0133_gNB_FAPI_s0.h5"]))
    LP.SCHED[19].config[1].channels = copy(cellarray(["TVnr_0133_gNB_FAPI_s0.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_0133_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_44(caseNum=None, nSlot=None, *args, **kwargs):
    # Original source lines 597-620
    return _build_case_44_171_pattern(nSlot)


@function
def case_45(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 622-645
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_0534_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_0134_gNB_FAPI_s0.h5"]))

    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_0135_gNB_FAPI_s0.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_0135_gNB_FAPI_s0.h5"]))
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_8401_gNB_FAPI_s0.h5"]))

    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_0535_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_0534_gNB_FAPI_s0.h5"]))

    LP.SCHED[7].config[1].channels = copy(cellarray(["TVnr_0135_gNB_FAPI_s0.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["TVnr_0135_gNB_FAPI_s0.h5"]))
    LP.SCHED[9].config[1].channels = copy(cellarray(["TVnr_0135_gNB_FAPI_s0.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_0135_gNB_FAPI_s0.h5"]))
    LP.SCHED[11].config[1].channels = copy(cellarray(["TVnr_0135_gNB_FAPI_s0.h5"]))
    LP.SCHED[12].config[1].channels = copy(cellarray(["TVnr_0135_gNB_FAPI_s0.h5"]))
    LP.SCHED[13].config[1].channels = copy(cellarray(["TVnr_0135_gNB_FAPI_s0.h5"]))
    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_8402_gNB_FAPI_s0.h5"]))

    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_0535_gNB_FAPI_s0.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_0535_gNB_FAPI_s0.h5"]))
    LP.SCHED[17].config[1].channels = copy(cellarray(["TVnr_0135_gNB_FAPI_s0.h5"]))
    LP.SCHED[18].config[1].channels = copy(cellarray(["TVnr_0135_gNB_FAPI_s0.h5"]))
    LP.SCHED[19].config[1].channels = copy(cellarray(["TVnr_0135_gNB_FAPI_s0.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_0135_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_46(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 647-656
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_0534_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_8401_gNB_FAPI_s0.h5"]))

    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_0535_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_0534_gNB_FAPI_s0.h5"]))

    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_8402_gNB_FAPI_s0.h5"]))

    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_0535_gNB_FAPI_s0.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_0535_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_51(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 658-664
    nCell = 3
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_0126_gNB_FAPI_s0.h5","TVnr_3201_gNB_FAPI_s0.h5","TVnr_3340_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_0126_gNB_FAPI_s0.h5"]))
    LP.SCHED[1].config[2].channels = copy(cellarray(["TVnr_3201_gNB_FAPI_s0.h5"]))
    LP.SCHED[1].config[3].channels = copy(cellarray(["TVnr_3340_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_52(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 666-674
    nCell = 4
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_0144_gNB_FAPI_s0.h5","TVnr_0142_gNB_FAPI_s0.h5","TVnr_0143_gNB_FAPI_s0.h5","TVnr_0141_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_0144_gNB_FAPI_s0.h5"]))
    LP.SCHED[1].config[2].channels = copy(cellarray(["TVnr_0142_gNB_FAPI_s0.h5"]))
    LP.SCHED[1].config[3].channels = copy(cellarray(["TVnr_0143_gNB_FAPI_s0.h5"]))
    LP.SCHED[1].config[4].channels = copy(cellarray(["TVnr_0141_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_53(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 676-720
    nCell = 2
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5","TVnr_0205_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_0636_gNB_FAPI_s0.h5","TVnr_0637_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[1].config[2].channels = copy(cellarray(["TVnr_0205_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[2].channels = copy(cellarray(["TVnr_0205_gNB_FAPI_s0.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[3].config[2].channels = copy(cellarray(["TVnr_0205_gNB_FAPI_s0.h5"]))
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))

    LP.SCHED[4].config[2].channels = copy(cellarray(["TVnr_3343_gNB_FAPI_s0.h5","TVnr_7299_gNB_FAPI_s0.h5"]))

    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_0636_gNB_FAPI_s0.h5"]))
    LP.SCHED[5].config[2].channels = copy(cellarray(["TVnr_0637_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_0644_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[2].channels = copy(cellarray(["TVnr_0645_gNB_FAPI_s0.h5"]))
    LP.SCHED[7].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[7].config[2].channels = copy(cellarray(["TVnr_0205_gNB_FAPI_s0.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[8].config[2].channels = copy(cellarray(["TVnr_0205_gNB_FAPI_s0.h5"]))
    LP.SCHED[9].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[9].config[2].channels = copy(cellarray(["TVnr_0205_gNB_FAPI_s0.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_0204_gNB_FAPI_s0.h5"]))
    LP.SCHED[10].config[2].channels = copy(cellarray(["TVnr_0205_gNB_FAPI_s0.h5"]))
    LP.SCHED[11].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[11].config[2].channels = copy(cellarray(["TVnr_0229_gNB_FAPI_s0.h5"]))
    LP.SCHED[12].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[12].config[2].channels = copy(cellarray(["TVnr_0229_gNB_FAPI_s0.h5"]))
    LP.SCHED[13].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[13].config[2].channels = copy(cellarray(["TVnr_0229_gNB_FAPI_s0.h5"]))
    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))

    LP.SCHED[14].config[2].channels = copy(cellarray(["TVnr_7299_gNB_FAPI_s0.h5"]))

    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_0652_gNB_FAPI_s0.h5"]))
    LP.SCHED[15].config[2].channels = copy(cellarray(["TVnr_0653_gNB_FAPI_s0.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_0660_gNB_FAPI_s0.h5"]))
    LP.SCHED[16].config[2].channels = copy(cellarray(["TVnr_0661_gNB_FAPI_s0.h5"]))
    LP.SCHED[17].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[17].config[2].channels = copy(cellarray(["TVnr_0229_gNB_FAPI_s0.h5"]))
    LP.SCHED[18].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[18].config[2].channels = copy(cellarray(["TVnr_0229_gNB_FAPI_s0.h5"]))
    LP.SCHED[19].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[19].config[2].channels = copy(cellarray(["TVnr_0229_gNB_FAPI_s0.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_0228_gNB_FAPI_s0.h5"]))
    LP.SCHED[20].config[2].channels = copy(cellarray(["TVnr_0229_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_54(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 722-729
    nCell = 4
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_7201_gNB_FAPI_s0.h5","TVnr_7350_gNB_FAPI_s0.h5","TVnr_7351_gNB_FAPI_s0.h5","TVnr_7352_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_7201_gNB_FAPI_s0.h5"]))
    LP.SCHED[1].config[2].channels = copy(cellarray(["TVnr_7350_gNB_FAPI_s0.h5"]))
    LP.SCHED[1].config[3].channels = copy(cellarray(["TVnr_7351_gNB_FAPI_s0.h5"]))
    LP.SCHED[1].config[4].channels = copy(cellarray(["TVnr_7352_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_55(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 731-736
    nCell = 2
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_7201_gNB_FAPI_s0.h5","TVnr_7353_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_7201_gNB_FAPI_s0.h5"]))
    LP.SCHED[1].config[2].channels = copy(cellarray(["TVnr_7353_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_56(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 738-747
    nCell = 2
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_6375_gNB_FAPI_s0.h5","TVnr_6380_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_6375_gNB_FAPI_s0.h5"]))
    LP.SCHED[1].config[2].channels = copy(cellarray(["TVnr_6380_gNB_FAPI_s0.h5"]))
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_6301_gNB_FAPI_s0.h5"]))
    LP.SCHED[5].config[2].channels = copy(cellarray(["TVnr_6604_gNB_FAPI_s0.h5"]))
    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_6598_gNB_FAPI_s0.h5"]))
    LP.SCHED[14].config[2].channels = copy(cellarray(["TVnr_6101_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_57(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 749-755
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnrPUSCH_HARQ2_7357_gNB_FAPI_s0.h5"]))
    LP.config_static_harq_proc_id = copy(1)

    LP = init_launchPattern(LP, 20, nCell)
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnrPUSCH_HARQ2_7357_gNB_FAPI_s0.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnrPUSCH_HARQ2_7357_gNB_FAPI_s1.h5"]))
    return LP


@function
def case_58(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 757-765
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnrPUSCH_HARQ4_7910_gNB_FAPI_s0.h5"]))
    LP.config_static_harq_proc_id = copy(1)

    LP = init_launchPattern(LP, 40, nCell)
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnrPUSCH_HARQ4_7910_gNB_FAPI_s0.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnrPUSCH_HARQ4_7910_gNB_FAPI_s1.h5"]))
    LP.SCHED[25].config[1].channels = copy(cellarray(["TVnrPUSCH_HARQ4_7910_gNB_FAPI_s2.h5"]))
    LP.SCHED[35].config[1].channels = copy(cellarray(["TVnrPUSCH_HARQ4_7910_gNB_FAPI_s3.h5"]))
    return LP


@function
def case_59(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 767-775
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnrPUSCH_HARQ4_7710_gNB_FAPI_s0.h5"]))
    LP.config_static_harq_proc_id = copy(1)

    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnrPUSCH_HARQ4_7710_gNB_FAPI_s0.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnrPUSCH_HARQ4_7710_gNB_FAPI_s1.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnrPUSCH_HARQ4_7710_gNB_FAPI_s2.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnrPUSCH_HARQ4_7710_gNB_FAPI_s3.h5"]))
    return LP


@function
def case_60(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 777-783
    nCell = 1
    LP = struct()
    nSlot = 40
    LP.Cell_Configs = copy(cellarray(["TVnr_8025_gNB_FAPI_s5.h5"]))

    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_8025_gNB_FAPI_s5.h5"]))

    LP.SCHED[26].config[1].channels = copy(cellarray(["TVnr_8034_gNB_FAPI_s5.h5"]))

    return LP


@function
def case_61(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 785-809
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_3201_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_7201_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_3201_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_7201_gNB_FAPI_s0.h5"]))
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_7201_gNB_FAPI_s0.h5"]))
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_7201_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_3201_gNB_FAPI_s0.h5"]))
    LP.SCHED[7].config[1].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["TVnr_7201_gNB_FAPI_s0.h5"]))
    LP.SCHED[9].config[1].channels = copy(cellarray(["TVnr_7201_gNB_FAPI_s0.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_7201_gNB_FAPI_s0.h5"]))
    LP.SCHED[11].config[1].channels = copy(cellarray(["TVnr_3201_gNB_FAPI_s0.h5"]))
    LP.SCHED[12].config[1].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[13].config[1].channels = copy(cellarray(["TVnr_7201_gNB_FAPI_s0.h5"]))
    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_7201_gNB_FAPI_s0.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_7201_gNB_FAPI_s0.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_3201_gNB_FAPI_s0.h5"]))
    LP.SCHED[17].config[1].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[18].config[1].channels = copy(cellarray(["TVnr_7201_gNB_FAPI_s0.h5"]))
    LP.SCHED[19].config[1].channels = copy(cellarray(["TVnr_7201_gNB_FAPI_s0.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_7201_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_62(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 811-835
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_3201_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_7235_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_3201_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_7235_gNB_FAPI_s0.h5"]))
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_7235_gNB_FAPI_s0.h5"]))
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_7235_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_3201_gNB_FAPI_s0.h5"]))
    LP.SCHED[7].config[1].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["TVnr_7235_gNB_FAPI_s0.h5"]))
    LP.SCHED[9].config[1].channels = copy(cellarray(["TVnr_7235_gNB_FAPI_s0.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_7235_gNB_FAPI_s0.h5"]))
    LP.SCHED[11].config[1].channels = copy(cellarray(["TVnr_3201_gNB_FAPI_s0.h5"]))
    LP.SCHED[12].config[1].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[13].config[1].channels = copy(cellarray(["TVnr_7235_gNB_FAPI_s0.h5"]))
    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_7235_gNB_FAPI_s0.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_7235_gNB_FAPI_s0.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_3201_gNB_FAPI_s0.h5"]))
    LP.SCHED[17].config[1].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[18].config[1].channels = copy(cellarray(["TVnr_7235_gNB_FAPI_s0.h5"]))
    LP.SCHED[19].config[1].channels = copy(cellarray(["TVnr_7235_gNB_FAPI_s0.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_7235_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_63(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 837-861
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_3201_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_7250_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_3201_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_7250_gNB_FAPI_s0.h5"]))
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_7250_gNB_FAPI_s0.h5"]))
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_7250_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_3201_gNB_FAPI_s0.h5"]))
    LP.SCHED[7].config[1].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["TVnr_7250_gNB_FAPI_s0.h5"]))
    LP.SCHED[9].config[1].channels = copy(cellarray(["TVnr_7250_gNB_FAPI_s0.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_7250_gNB_FAPI_s0.h5"]))
    LP.SCHED[11].config[1].channels = copy(cellarray(["TVnr_3201_gNB_FAPI_s0.h5"]))
    LP.SCHED[12].config[1].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[13].config[1].channels = copy(cellarray(["TVnr_7250_gNB_FAPI_s0.h5"]))
    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_7250_gNB_FAPI_s0.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_7250_gNB_FAPI_s0.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_3201_gNB_FAPI_s0.h5"]))
    LP.SCHED[17].config[1].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[18].config[1].channels = copy(cellarray(["TVnr_7250_gNB_FAPI_s0.h5"]))
    LP.SCHED[19].config[1].channels = copy(cellarray(["TVnr_7250_gNB_FAPI_s0.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_7250_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_64(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 863-887
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_3201_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_7327_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_3201_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_7327_gNB_FAPI_s0.h5"]))

    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_7328_gNB_FAPI_s0.h5"]))

    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_7329_gNB_FAPI_s0.h5"]))

    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_3201_gNB_FAPI_s0.h5"]))
    LP.SCHED[7].config[1].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["TVnr_7327_gNB_FAPI_s0.h5"]))

    LP.SCHED[9].config[1].channels = copy(cellarray(["TVnr_7328_gNB_FAPI_s0.h5"]))

    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_7329_gNB_FAPI_s0.h5"]))

    LP.SCHED[11].config[1].channels = copy(cellarray(["TVnr_3201_gNB_FAPI_s0.h5"]))
    LP.SCHED[12].config[1].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[13].config[1].channels = copy(cellarray(["TVnr_7327_gNB_FAPI_s0.h5"]))

    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_7328_gNB_FAPI_s0.h5"]))

    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_7329_gNB_FAPI_s0.h5"]))

    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_3201_gNB_FAPI_s0.h5"]))
    LP.SCHED[17].config[1].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[18].config[1].channels = copy(cellarray(["TVnr_7327_gNB_FAPI_s0.h5"]))

    LP.SCHED[19].config[1].channels = copy(cellarray(["TVnr_7328_gNB_FAPI_s0.h5"]))

    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_7329_gNB_FAPI_s0.h5"]))

    return LP


@function
def case_65(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 889-913
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_3201_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_0508_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_3201_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_0508_gNB_FAPI_s0.h5"]))

    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_0509_gNB_FAPI_s0.h5"]))
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_0510_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_3201_gNB_FAPI_s0.h5"]))
    LP.SCHED[7].config[1].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["TVnr_0511_gNB_FAPI_s0.h5"]))
    LP.SCHED[9].config[1].channels = copy(cellarray(["TVnr_0512_gNB_FAPI_s0.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_0513_gNB_FAPI_s0.h5"]))
    LP.SCHED[11].config[1].channels = copy(cellarray(["TVnr_3201_gNB_FAPI_s0.h5"]))
    LP.SCHED[12].config[1].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[13].config[1].channels = copy(cellarray(["TVnr_0514_gNB_FAPI_s0.h5"]))
    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_0515_gNB_FAPI_s0.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_0516_gNB_FAPI_s0.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_3201_gNB_FAPI_s0.h5"]))
    LP.SCHED[17].config[1].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[18].config[1].channels = copy(cellarray(["TVnr_0517_gNB_FAPI_s0.h5"]))
    LP.SCHED[19].config[1].channels = copy(cellarray(["TVnr_0518_gNB_FAPI_s0.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_0519_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_66(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 915-939
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_3201_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_0619_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_3201_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_0619_gNB_FAPI_s0.h5"]))

    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_0620_gNB_FAPI_s0.h5"]))
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_0621_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_3201_gNB_FAPI_s0.h5"]))
    LP.SCHED[7].config[1].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["TVnr_0622_gNB_FAPI_s0.h5"]))
    LP.SCHED[9].config[1].channels = copy(cellarray(["TVnr_0623_gNB_FAPI_s0.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_0624_gNB_FAPI_s0.h5"]))
    LP.SCHED[11].config[1].channels = copy(cellarray(["TVnr_3201_gNB_FAPI_s0.h5"]))
    LP.SCHED[12].config[1].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[13].config[1].channels = copy(cellarray(["TVnr_0625_gNB_FAPI_s0.h5"]))
    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_0626_gNB_FAPI_s0.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_0627_gNB_FAPI_s0.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_3201_gNB_FAPI_s0.h5"]))
    LP.SCHED[17].config[1].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[18].config[1].channels = copy(cellarray(["TVnr_0628_gNB_FAPI_s0.h5"]))
    LP.SCHED[19].config[1].channels = copy(cellarray(["TVnr_0629_gNB_FAPI_s0.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_0630_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_67(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 941-965
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_3201_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_0536_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_3201_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_0536_gNB_FAPI_s0.h5"]))

    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_0537_gNB_FAPI_s0.h5"]))
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_0538_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_3201_gNB_FAPI_s0.h5"]))
    LP.SCHED[7].config[1].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["TVnr_0539_gNB_FAPI_s0.h5"]))
    LP.SCHED[9].config[1].channels = copy(cellarray(["TVnr_0540_gNB_FAPI_s0.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_0541_gNB_FAPI_s0.h5"]))
    LP.SCHED[11].config[1].channels = copy(cellarray(["TVnr_3201_gNB_FAPI_s0.h5"]))
    LP.SCHED[12].config[1].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[13].config[1].channels = copy(cellarray(["TVnr_0542_gNB_FAPI_s0.h5"]))
    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_0543_gNB_FAPI_s0.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_0544_gNB_FAPI_s0.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_3201_gNB_FAPI_s0.h5"]))
    LP.SCHED[17].config[1].channels = copy(cellarray(["TVnr_3212_gNB_FAPI_s0.h5","TVnr_7258_gNB_FAPI_s0.h5"]))
    LP.SCHED[18].config[1].channels = copy(cellarray(["TVnr_0545_gNB_FAPI_s0.h5"]))
    LP.SCHED[19].config[1].channels = copy(cellarray(["TVnr_0546_gNB_FAPI_s0.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_0547_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_68(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 967-975
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnrPUSCH_HARQ4_7711_gNB_FAPI_s0.h5"]))
    LP.config_static_harq_proc_id = copy(1)

    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnrPUSCH_HARQ4_7711_gNB_FAPI_s0.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnrPUSCH_HARQ4_7711_gNB_FAPI_s1.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnrPUSCH_HARQ4_7711_gNB_FAPI_s2.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnrPUSCH_HARQ4_7711_gNB_FAPI_s3.h5"]))
    return LP


@function
def case_69(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 977-984
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_0191_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_0191_gNB_FAPI_s0.h5","TVnr_7598_gNB_FAPI_s0.h5"]))
    # 32T32R launch patterns (70-89)

    return LP


@function
def case_70(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 986-992
    nCell = 1
    LP = struct()
    nSlot = 20
    LP.Cell_Configs = copy(cellarray(["TVnr_3850_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_3850_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_73(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 994-1023
    # Slot #     # 0   1   2   3   4   5   6   7   8   9  10  11  12  13  14  15  16  17  18  19
    # Slot type  # D   D   D   S   U   U   D   D   D   D   D   D   D   S   U   U   D   D   D   D
    # BFW type   # B   B   -   -   -   B   B   B   B   B   B   B   -   -   -   B   B   B   B   B
    # BFW map    #   \   \       \   \   \   \   \   \   \   \   \       \   \   \   \   \   \   \
    # PXSCH type # D   D   D   -   -   -   D   D   D   D   D   D   D   -   -   -   D   D   D   D

    nCell = 1
    LP = struct()
    nSlot = 20
    LP.Cell_Configs = copy(cellarray(["TVnr_3850_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)

    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5"]))
    LP.SCHED[7].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[9].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))

    LP.SCHED[11].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[12].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[13].config[1].channels = copy(cellarray(["TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5"]))
    LP.SCHED[17].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[18].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[19].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_74(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 1025-1044
    # Slot #     # 0   1   2   3   4   5   6   7   8   9  10  11  12  13  14  15  16  17  18  19
    # Slot type  # D   D   D   S   U   U   D   D   D   D   D   D   D   S   U   U   D   D   D   D
    # BFW type   # -   -   -   UB  UB  -   -   -   -   -   -   -   -   UB  UB  -   -   -   -   -
    # BFW map    #   \   \       \   \   \   \   \   \   \   \   \       \   \   \   \   \   \   \
    # PXSCH type # -   -   -   -   U   U   -   -   -   -   -   -   -   -   U   U   -   -   -   -

    nCell = 1
    LP = struct()
    nSlot = 20
    LP.Cell_Configs = copy(cellarray(["TVnr_7851_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)

    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_9001_gNB_FAPI_s0.h5"]))
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_9001_gNB_FAPI_s0.h5","TVnr_7851_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_7851_gNB_FAPI_s0.h5"]))

    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_9001_gNB_FAPI_s0.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_9001_gNB_FAPI_s0.h5","TVnr_7851_gNB_FAPI_s0.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_7851_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_75(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 1046-1075
    # Slot #     # 0   1   2   3   4   5   6   7   8   9  10  11  12  13  14  15  16  17  18  19
    # Slot type  # D   D   D   S   U   U   D   D   D   D   D   D   D   S   U   U   D   D   D   D
    # BFW type   # B   B   -   -   -   B   B   B   B   B   B   B   -   -   -   B   B   B   B   B
    # BFW map    #   \   \       \   \   \   \   \   \   \   \   \       \   \   \   \   \   \   \
    # PXSCH type # D   D   D   -   -   -   D   D   D   D   D   D   D   -   -   -   D   D   D   D

    nCell = 1
    LP = struct()
    nSlot = 20
    LP.Cell_Configs = copy(cellarray(["TVnr_3851_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)

    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_9228_gNB_FAPI_s0.h5","TVnr_3851_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_9228_gNB_FAPI_s0.h5","TVnr_3851_gNB_FAPI_s0.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_3851_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_9228_gNB_FAPI_s0.h5"]))
    LP.SCHED[7].config[1].channels = copy(cellarray(["TVnr_9228_gNB_FAPI_s0.h5","TVnr_3851_gNB_FAPI_s0.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["TVnr_9228_gNB_FAPI_s0.h5","TVnr_3851_gNB_FAPI_s0.h5"]))
    LP.SCHED[9].config[1].channels = copy(cellarray(["TVnr_9228_gNB_FAPI_s0.h5","TVnr_3851_gNB_FAPI_s0.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_9228_gNB_FAPI_s0.h5","TVnr_3851_gNB_FAPI_s0.h5"]))

    LP.SCHED[11].config[1].channels = copy(cellarray(["TVnr_9228_gNB_FAPI_s0.h5","TVnr_3851_gNB_FAPI_s0.h5"]))
    LP.SCHED[12].config[1].channels = copy(cellarray(["TVnr_9228_gNB_FAPI_s0.h5","TVnr_3851_gNB_FAPI_s0.h5"]))
    LP.SCHED[13].config[1].channels = copy(cellarray(["TVnr_3851_gNB_FAPI_s0.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_9228_gNB_FAPI_s0.h5"]))
    LP.SCHED[17].config[1].channels = copy(cellarray(["TVnr_9228_gNB_FAPI_s0.h5","TVnr_3851_gNB_FAPI_s0.h5"]))
    LP.SCHED[18].config[1].channels = copy(cellarray(["TVnr_9228_gNB_FAPI_s0.h5","TVnr_3851_gNB_FAPI_s0.h5"]))
    LP.SCHED[19].config[1].channels = copy(cellarray(["TVnr_9228_gNB_FAPI_s0.h5","TVnr_3851_gNB_FAPI_s0.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_9228_gNB_FAPI_s0.h5","TVnr_3851_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_76(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 1077-1095
    # Slot #     # 0   1   2   3   4   5   6   7   8   9  10  11  12  13  14  15  16  17  18  19
    # Slot type  # D   D   D   S   U   U   D   D   D   D   D   D   D   S   U   U   D   D   D   D
    # BFW type   # -   -   -   UB  UB  -   -   -   -   -   -   -   -   UB  UB  -   -   -   -   -
    # BFW map    #   \   \       \   \   \   \   \   \   \   \   \       \   \   \   \   \   \   \
    # PXSCH type # -   -   -   -   U   U   -   -   -   -   -   -   -   -   U   U   -   -   -   -

    nCell = 1
    LP = struct()
    nSlot = 20
    LP.Cell_Configs = copy(cellarray(["TVnr_7852_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)

    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_9229_gNB_FAPI_s0.h5"]))
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_9229_gNB_FAPI_s0.h5","TVnr_7852_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_7852_gNB_FAPI_s0.h5"]))

    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_9229_gNB_FAPI_s0.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_9229_gNB_FAPI_s0.h5","TVnr_7852_gNB_FAPI_s0.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_7852_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_77(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 1097-1126
    # Slot #     # 0   1   2   3   4   5   6   7   8   9  10  11  12  13  14  15  16  17  18  19
    # Slot type  # D   D   D   S   U   U   D   D   D   D   D   D   D   S   U   U   D   D   D   D
    # BFW type   # B   B   -   -   -   B   B   B   B   B   B   B   -   -   -   B   B   B   B   B
    # BFW map    #   \   \       \   \   \   \   \   \   \   \   \       \   \   \   \   \   \   \
    # PXSCH type # D   D   D   -   -   -   D   D   D   D   D   D   D   -   -   -   D   D   D   D

    nCell = 1
    LP = struct()
    nSlot = 20
    LP.Cell_Configs = copy(cellarray(["TVnr_3852_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)

    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_9230_gNB_FAPI_s0.h5","TVnr_3852_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_9230_gNB_FAPI_s0.h5","TVnr_3852_gNB_FAPI_s0.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_3852_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_9230_gNB_FAPI_s0.h5"]))
    LP.SCHED[7].config[1].channels = copy(cellarray(["TVnr_9230_gNB_FAPI_s0.h5","TVnr_3852_gNB_FAPI_s0.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["TVnr_9230_gNB_FAPI_s0.h5","TVnr_3852_gNB_FAPI_s0.h5"]))
    LP.SCHED[9].config[1].channels = copy(cellarray(["TVnr_9230_gNB_FAPI_s0.h5","TVnr_3852_gNB_FAPI_s0.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_9230_gNB_FAPI_s0.h5","TVnr_3852_gNB_FAPI_s0.h5"]))

    LP.SCHED[11].config[1].channels = copy(cellarray(["TVnr_9230_gNB_FAPI_s0.h5","TVnr_3852_gNB_FAPI_s0.h5"]))
    LP.SCHED[12].config[1].channels = copy(cellarray(["TVnr_9230_gNB_FAPI_s0.h5","TVnr_3852_gNB_FAPI_s0.h5"]))
    LP.SCHED[13].config[1].channels = copy(cellarray(["TVnr_3852_gNB_FAPI_s0.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_9230_gNB_FAPI_s0.h5"]))
    LP.SCHED[17].config[1].channels = copy(cellarray(["TVnr_9230_gNB_FAPI_s0.h5","TVnr_3852_gNB_FAPI_s0.h5"]))
    LP.SCHED[18].config[1].channels = copy(cellarray(["TVnr_9230_gNB_FAPI_s0.h5","TVnr_3852_gNB_FAPI_s0.h5"]))
    LP.SCHED[19].config[1].channels = copy(cellarray(["TVnr_9230_gNB_FAPI_s0.h5","TVnr_3852_gNB_FAPI_s0.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_9230_gNB_FAPI_s0.h5","TVnr_3852_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_78(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 1128-1146
    # Slot #     # 0   1   2   3   4   5   6   7   8   9  10  11  12  13  14  15  16  17  18  19
    # Slot type  # D   D   D   S   U   U   D   D   D   D   D   D   D   S   U   U   D   D   D   D
    # BFW type   # -   -   -   UB  UB  -   -   -   -   -   -   -   -   UB  UB  -   -   -   -   -
    # BFW map    #   \   \       \   \   \   \   \   \   \   \   \       \   \   \   \   \   \   \
    # PXSCH type # -   -   -   -   U   U   -   -   -   -   -   -   -   -   U   U   -   -   -   -

    nCell = 1
    LP = struct()
    nSlot = 20
    LP.Cell_Configs = copy(cellarray(["TVnr_7853_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)

    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_9231_gNB_FAPI_s0.h5"]))
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_9231_gNB_FAPI_s0.h5","TVnr_7853_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_7853_gNB_FAPI_s0.h5"]))

    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_9231_gNB_FAPI_s0.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_9231_gNB_FAPI_s0.h5","TVnr_7853_gNB_FAPI_s0.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_7853_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_79(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 1148-1177
    # Slot #     # 0   1   2   3   4   5   6   7   8   9  10  11  12  13  14  15  16  17  18  19
    # Slot type  # D   D   D   S   U   U   D   D   D   D   D   D   D   S   U   U   D   D   D   D
    # BFW type   # B   B   -   -   -   B   B   B   B   B   B   B   -   -   -   B   B   B   B   B
    # BFW map    #   \   \       \   \   \   \   \   \   \   \   \       \   \   \   \   \   \   \
    # PXSCH type # D   D   D   -   -   -   D   D   D   D   D   D   D   -   -   -   D   D   D   D

    nCell = 1
    LP = struct()
    nSlot = 20
    LP.Cell_Configs = copy(cellarray(["TVnr_3853_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)

    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3853_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3853_gNB_FAPI_s0.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_3853_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5"]))
    LP.SCHED[7].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3853_gNB_FAPI_s0.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3853_gNB_FAPI_s0.h5"]))
    LP.SCHED[9].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3853_gNB_FAPI_s0.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3853_gNB_FAPI_s0.h5"]))

    LP.SCHED[11].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3853_gNB_FAPI_s0.h5"]))
    LP.SCHED[12].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3853_gNB_FAPI_s0.h5"]))
    LP.SCHED[13].config[1].channels = copy(cellarray(["TVnr_3853_gNB_FAPI_s0.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5"]))
    LP.SCHED[17].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3853_gNB_FAPI_s0.h5"]))
    LP.SCHED[18].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3853_gNB_FAPI_s0.h5"]))
    LP.SCHED[19].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3853_gNB_FAPI_s0.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3853_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_80(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 1179-1208
    # Slot #     # 0   1   2   3   4   5   6   7   8   9  10  11  12  13  14  15  16  17  18  19
    # Slot type  # D   D   D   S   U   U   D   D   D   D   D   D   D   S   U   U   D   D   D   D
    # BFW type   # B   B   -   -   -   B   B   B   B   B   B   B   -   -   -   B   B   B   B   B
    # BFW map    #   \   \       \   \   \   \   \   \   \   \   \       \   \   \   \   \   \   \
    # PXSCH type # D   D   D   -   -   -   D   D   D   D   D   D   D   -   -   -   D   D   D   D

    nCell = 1
    LP = struct()
    nSlot = 20
    LP.Cell_Configs = copy(cellarray(["TVnr_3854_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)

    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_9234_gNB_FAPI_s0.h5","TVnr_3854_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_9234_gNB_FAPI_s0.h5","TVnr_3854_gNB_FAPI_s0.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_3854_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_9234_gNB_FAPI_s0.h5"]))
    LP.SCHED[7].config[1].channels = copy(cellarray(["TVnr_9234_gNB_FAPI_s0.h5","TVnr_3854_gNB_FAPI_s0.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["TVnr_9234_gNB_FAPI_s0.h5","TVnr_3854_gNB_FAPI_s0.h5"]))
    LP.SCHED[9].config[1].channels = copy(cellarray(["TVnr_9234_gNB_FAPI_s0.h5","TVnr_3854_gNB_FAPI_s0.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_9234_gNB_FAPI_s0.h5","TVnr_3854_gNB_FAPI_s0.h5"]))

    LP.SCHED[11].config[1].channels = copy(cellarray(["TVnr_9234_gNB_FAPI_s0.h5","TVnr_3854_gNB_FAPI_s0.h5"]))
    LP.SCHED[12].config[1].channels = copy(cellarray(["TVnr_9234_gNB_FAPI_s0.h5","TVnr_3854_gNB_FAPI_s0.h5"]))
    LP.SCHED[13].config[1].channels = copy(cellarray(["TVnr_3854_gNB_FAPI_s0.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_9234_gNB_FAPI_s0.h5"]))
    LP.SCHED[17].config[1].channels = copy(cellarray(["TVnr_9234_gNB_FAPI_s0.h5","TVnr_3854_gNB_FAPI_s0.h5"]))
    LP.SCHED[18].config[1].channels = copy(cellarray(["TVnr_9234_gNB_FAPI_s0.h5","TVnr_3854_gNB_FAPI_s0.h5"]))
    LP.SCHED[19].config[1].channels = copy(cellarray(["TVnr_9234_gNB_FAPI_s0.h5","TVnr_3854_gNB_FAPI_s0.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_9234_gNB_FAPI_s0.h5","TVnr_3854_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_81(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 1210-1232
    # Slot #     # 0   1   2   3   4   5   6   7   8   9  10  11  12  13  14  15  16  17  18  19
    # Slot type  # D   D   D   S   U   U   D   D   D   D   D   D   D   S   U   U   D   D   D   D
    # BFW type   # -   -   -   UB  UB  -   -   -   -   -   -   -   -   UB  UB  -   -   -   -   -
    # BFW map    #   \   \       \   \   \   \   \   \   \   \   \       \   \   \   \   \   \   \
    # PXSCH type # -   -   -   -   U   U   -   -   -   -   -   -   -   -   U   U   -   -   -   -

    nCell = 1
    LP = struct()
    nSlot = 20
    LP.Cell_Configs = copy(cellarray(["TVnr_7854_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)

    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_9235_gNB_FAPI_s0.h5"]))
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_9235_gNB_FAPI_s0.h5","TVnr_7854_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_7854_gNB_FAPI_s0.h5"]))

    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_9235_gNB_FAPI_s0.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_9235_gNB_FAPI_s0.h5","TVnr_7854_gNB_FAPI_s0.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_7854_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_82(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 1234-1267
    # Slot #     # 0   1   2   3   4   5   6   7   8   9  10  11  12  13  14  15  16  17  18  19
    # Slot type  # D   D   D   S   U   U   D   D   D   D   D   D   D   S   U   U   D   D   D   D
    # BFW type   # B   B   -   UB  UB  B   B   B   B   B   B   B   -   UB  UB  B   B   B   B   B
    # BFW map    #   \   \       \   \   \   \   \   \   \   \   \       \   \   \   \   \   \   \
    # PXSCH type # D   D   D   -   U   U   D   D   D   D   D   D   D   -   U   U   D   D   D   D

    nCell = 1
    LP = struct()
    nSlot = 20
    LP.Cell_Configs = copy(cellarray(["TVnr_3850_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)

    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_9001_gNB_FAPI_s0.h5"]))
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_9001_gNB_FAPI_s0.h5","TVnr_7851_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_7851_gNB_FAPI_s0.h5"]))
    LP.SCHED[7].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[9].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))

    LP.SCHED[11].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[12].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[13].config[1].channels = copy(cellarray(["TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_9001_gNB_FAPI_s0.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_9001_gNB_FAPI_s0.h5","TVnr_7851_gNB_FAPI_s0.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_7851_gNB_FAPI_s0.h5"]))
    LP.SCHED[17].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[18].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[19].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    return LP


def _build_case_83_84_85_pattern(nSlot: object) -> struct:

    LP = struct()
    # SRS TVs 8412 & 8413 to match BFW 9000 & 9001
    nCell = 1
    LP = struct()
    nSlot = 40
    LP.Cell_Configs = copy(cellarray(["TVnr_9226_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)

    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_8412_gNB_FAPI_s0.h5"]))

    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_8413_gNB_FAPI_s0.h5"]))

    LP.SCHED[21].config[1].channels = copy(cellarray(["TVnr_9226_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[22].config[1].channels = copy(cellarray(["TVnr_9226_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[23].config[1].channels = copy(cellarray(["TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[24].config[1].channels = copy(cellarray(["TVnr_9227_gNB_FAPI_s0.h5"]))
    LP.SCHED[25].config[1].channels = copy(cellarray(["TVnr_9227_gNB_FAPI_s0.h5","TVnr_7851_gNB_FAPI_s0.h5"]))
    LP.SCHED[26].config[1].channels = copy(cellarray(["TVnr_9226_gNB_FAPI_s0.h5","TVnr_7851_gNB_FAPI_s0.h5"]))
    LP.SCHED[27].config[1].channels = copy(cellarray(["TVnr_9226_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[28].config[1].channels = copy(cellarray(["TVnr_9226_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[29].config[1].channels = copy(cellarray(["TVnr_9226_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[30].config[1].channels = copy(cellarray(["TVnr_9226_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))

    LP.SCHED[31].config[1].channels = copy(cellarray(["TVnr_9226_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[32].config[1].channels = copy(cellarray(["TVnr_9226_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[33].config[1].channels = copy(cellarray(["TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[34].config[1].channels = copy(cellarray(["TVnr_9227_gNB_FAPI_s0.h5"]))
    LP.SCHED[35].config[1].channels = copy(cellarray(["TVnr_9227_gNB_FAPI_s0.h5","TVnr_7851_gNB_FAPI_s0.h5"]))
    LP.SCHED[36].config[1].channels = copy(cellarray(["TVnr_9226_gNB_FAPI_s0.h5","TVnr_7851_gNB_FAPI_s0.h5"]))
    LP.SCHED[37].config[1].channels = copy(cellarray(["TVnr_9226_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[38].config[1].channels = copy(cellarray(["TVnr_9226_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[39].config[1].channels = copy(cellarray(["TVnr_9226_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[40].config[1].channels = copy(cellarray(["TVnr_9226_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_83(caseNum=None, nSlot=None, *args, **kwargs):
    # Original source lines 1269-1301
    return _build_case_83_84_85_pattern(nSlot)


@function
def case_84(caseNum=None, nSlot=None, *args, **kwargs):
    # Original source lines 1303-1335
    return _build_case_83_84_85_pattern(nSlot)


@function
def case_85(caseNum=None, nSlot=None, *args, **kwargs):
    # Original source lines 1337-1368
    return _build_case_83_84_85_pattern(nSlot)


@function
def case_86(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 1370-1444
    # SRS TVs 8412 & 8413 to match BFW 9000 & 9001
    nCell = 1
    LP = struct()
    nSlot = 80
    LP.Cell_Configs = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)

    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_8412_gNB_FAPI_s0.h5"]))

    # Subframe 2
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5"]))
    LP.SCHED[21].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[22].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[23].config[1].channels = copy(cellarray(["TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[24].config[1].channels = copy(cellarray(["TVnr_8413_gNB_FAPI_s0.h5"]))
    LP.SCHED[26].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5"]))
    LP.SCHED[27].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[28].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[29].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[30].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))

    LP.SCHED[31].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[32].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[33].config[1].channels = copy(cellarray(["TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[36].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5"]))
    LP.SCHED[37].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[38].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[39].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[40].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))

    LP.SCHED[41].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[42].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[43].config[1].channels = copy(cellarray(["TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[44].config[1].channels = copy(cellarray(["TVnr_9001_gNB_FAPI_s0.h5"]))
    LP.SCHED[45].config[1].channels = copy(cellarray(["TVnr_9001_gNB_FAPI_s0.h5","TVnr_7851_gNB_FAPI_s0.h5"]))
    LP.SCHED[46].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_7851_gNB_FAPI_s0.h5"]))
    LP.SCHED[47].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[48].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[49].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[50].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))

    LP.SCHED[51].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[52].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[53].config[1].channels = copy(cellarray(["TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[54].config[1].channels = copy(cellarray(["TVnr_9001_gNB_FAPI_s0.h5"]))
    LP.SCHED[55].config[1].channels = copy(cellarray(["TVnr_9001_gNB_FAPI_s0.h5","TVnr_7851_gNB_FAPI_s0.h5"]))
    LP.SCHED[56].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_7851_gNB_FAPI_s0.h5"]))
    LP.SCHED[57].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[58].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[59].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[60].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))

    LP.SCHED[61].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[62].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[63].config[1].channels = copy(cellarray(["TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[64].config[1].channels = copy(cellarray(["TVnr_8412_gNB_FAPI_s0.h5","TVnr_9001_gNB_FAPI_s0.h5"]))
    LP.SCHED[65].config[1].channels = copy(cellarray(["TVnr_9001_gNB_FAPI_s0.h5","TVnr_7851_gNB_FAPI_s0.h5"]))
    LP.SCHED[66].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_7851_gNB_FAPI_s0.h5"]))
    LP.SCHED[67].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[68].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[69].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[70].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))

    LP.SCHED[71].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[72].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[73].config[1].channels = copy(cellarray(["TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[74].config[1].channels = copy(cellarray(["TVnr_9001_gNB_FAPI_s0.h5"]))
    LP.SCHED[75].config[1].channels = copy(cellarray(["TVnr_9001_gNB_FAPI_s0.h5","TVnr_7851_gNB_FAPI_s0.h5"]))
    LP.SCHED[76].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_7851_gNB_FAPI_s0.h5"]))
    LP.SCHED[77].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[78].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[79].config[1].channels = copy(cellarray(["TVnr_9000_gNB_FAPI_s0.h5","TVnr_3850_gNB_FAPI_s0.h5"]))
    LP.SCHED[80].config[1].channels = copy(cellarray(["TVnr_3850_gNB_FAPI_s0.h5"]))
    # 64T64R launch patterns (90-120)

    return LP


@function
def case_90(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 1446-1453
    nCell = 1
    LP = struct()
    nSlot = 20
    LP.Cell_Configs = copy(cellarray(["TVnr_3870_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_9236_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_3870_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_91(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 1455-1462
    nCell = 1
    LP = struct()
    nSlot = 20
    LP.Cell_Configs = copy(cellarray(["TVnr_7870_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_9237_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_7870_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_92(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 1464-1471
    nCell = 1
    LP = struct()
    nSlot = 20
    LP.Cell_Configs = copy(cellarray(["TVnr_3871_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_9238_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_3871_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_93(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 1473-1480
    nCell = 1
    LP = struct()
    nSlot = 20
    LP.Cell_Configs = copy(cellarray(["TVnr_7871_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_9239_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_7871_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_94(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 1482-1489
    nCell = 1
    LP = struct()
    nSlot = 20
    LP.Cell_Configs = copy(cellarray(["TVnr_3872_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_9240_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_3872_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_95(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 1491-1498
    nCell = 1
    LP = struct()
    nSlot = 20
    LP.Cell_Configs = copy(cellarray(["TVnr_7872_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_9241_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_7872_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_96(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 1500-1507
    nCell = 1
    LP = struct()
    nSlot = 20
    LP.Cell_Configs = copy(cellarray(["TVnr_3873_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_9242_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_3873_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_97(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 1509-1516
    nCell = 1
    LP = struct()
    nSlot = 20
    LP.Cell_Configs = copy(cellarray(["TVnr_7873_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_9243_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_7873_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_98(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 1518-1525
    nCell = 1
    LP = struct()
    nSlot = 20
    LP.Cell_Configs = copy(cellarray(["TVnr_3874_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_9244_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_3874_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_99(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 1527-1534
    nCell = 1
    LP = struct()
    nSlot = 20
    LP.Cell_Configs = copy(cellarray(["TVnr_7874_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_9245_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_7874_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_100(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 1536-1543
    nCell = 1
    LP = struct()
    nSlot = 20
    LP.Cell_Configs = copy(cellarray(["TVnr_3875_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_9246_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_3875_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_101(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 1545-1552
    nCell = 1
    LP = struct()
    nSlot = 20
    LP.Cell_Configs = copy(cellarray(["TVnr_7875_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_9247_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_7875_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_102(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 1554-1562
    nCell = 1
    LP = struct()
    nSlot = 20
    LP.Cell_Configs = copy(cellarray(["TVnr_3876_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_9248_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_3876_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_103(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1564-1570
    params.PDSCH_TV = copy("TVnr_3870_gNB_FAPI_s0.h5")
    params.SRS_DL_TV = copy("TVnr_8512_gNB_FAPI_s0.h5")
    params.BFW_DL_TV = copy("TVnr_9236_gNB_FAPI_s0.h5")
    params.PUSCH_TV = copy("TVnr_7870_gNB_FAPI_s0.h5")
    params.BFW_UL_TV = copy("TVnr_9237_gNB_FAPI_s0.h5")
    LP = populateLPhelper40Slot(params)
    return LP


@function
def case_104(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1572-1578
    params.PDSCH_TV = copy("TVnr_3871_gNB_FAPI_s0.h5")
    params.SRS_DL_TV = copy("TVnr_8514_gNB_FAPI_s0.h5")
    params.BFW_DL_TV = copy("TVnr_9238_gNB_FAPI_s0.h5")
    params.PUSCH_TV = copy("TVnr_7871_gNB_FAPI_s0.h5")
    params.BFW_UL_TV = copy("TVnr_9239_gNB_FAPI_s0.h5")
    LP = populateLPhelper40Slot(params)
    return LP


@function
def case_105(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1580-1586
    params.PDSCH_TV = copy("TVnr_3872_gNB_FAPI_s0.h5")
    params.SRS_DL_TV = copy("TVnr_8516_gNB_FAPI_s0.h5")
    params.BFW_DL_TV = copy("TVnr_9240_gNB_FAPI_s0.h5")
    params.PUSCH_TV = copy("TVnr_7872_gNB_FAPI_s0.h5")
    params.BFW_UL_TV = copy("TVnr_9241_gNB_FAPI_s0.h5")
    LP = populateLPhelper40Slot(params)
    return LP


@function
def case_106(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1588-1595
    params.PDSCH_TV = copy("TVnr_3873_gNB_FAPI_s0.h5")
    params.SRS_DL_TV = copy("TVnr_8518_gNB_FAPI_s0.h5")
    params.BFW_DL_TV = copy("TVnr_9242_gNB_FAPI_s0.h5")
    params.PUSCH_TV = copy("TVnr_7873_gNB_FAPI_s0.h5")
    params.BFW_UL_TV = copy("TVnr_9243_gNB_FAPI_s0.h5")
    LP = populateLPhelper40Slot(params)
    return LP


@function
def case_107(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1597-1603
    params.PDSCH_TV = copy("TVnr_3874_gNB_FAPI_s0.h5")
    params.SRS_DL_TV = copy("TVnr_8520_gNB_FAPI_s0.h5")
    params.BFW_DL_TV = copy("TVnr_9244_gNB_FAPI_s0.h5")
    params.PUSCH_TV = copy("TVnr_7874_gNB_FAPI_s0.h5")
    params.BFW_UL_TV = copy("TVnr_9245_gNB_FAPI_s0.h5")
    LP = populateLPhelper40Slot(params)
    return LP


@function
def case_108(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1605-1611
    params.PDSCH_TV = copy("TVnr_3875_gNB_FAPI_s0.h5")
    params.SRS_DL_TV = copy("TVnr_8522_gNB_FAPI_s0.h5")
    params.BFW_DL_TV = copy("TVnr_9246_gNB_FAPI_s0.h5")
    params.PUSCH_TV = copy("TVnr_7875_gNB_FAPI_s0.h5")
    params.BFW_UL_TV = copy("TVnr_9247_gNB_FAPI_s0.h5")
    LP = populateLPhelper40Slot(params)
    return LP


@function
def case_109(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1613-1619
    params.PDSCH_TV = copy("TVnr_3876_gNB_FAPI_s0.h5")
    params.SRS_DL_TV = copy("TVnr_8524_gNB_FAPI_s0.h5")
    params.BFW_DL_TV = copy("TVnr_9248_gNB_FAPI_s0.h5")
    params.PUSCH_TV = copy("TVnr_7875_gNB_FAPI_s0.h5")
    params.BFW_UL_TV = copy("TVnr_9249_gNB_FAPI_s0.h5")
    LP = populateLPhelper40Slot(params)
    return LP


@function
def case_110(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1621-1623
    params.data_TV = copy("TVnr_7879_gNB_FAPI_s0.h5")
    params.bfw_TV = copy("TVnr_9259_gNB_FAPI_s0.h5")
    LP = populateLPhelper2Slot(params)
    return LP


@function
def case_111(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1625-1627
    params.data_TV = copy("TVnr_7880_gNB_FAPI_s0.h5")
    params.bfw_TV = copy("TVnr_9261_gNB_FAPI_s0.h5")
    LP = populateLPhelper2Slot(params)
    return LP


@function
def case_112(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1629-1631
    params.data_TV = copy("TVnr_3879_gNB_FAPI_s0.h5")
    params.bfw_TV = copy("TVnr_9260_gNB_FAPI_s0.h5")
    LP = populateLPhelper2Slot(params)
    return LP


@function
def case_113(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1633-1635
    params.data_TV = copy("TVnr_3880_gNB_FAPI_s0.h5")
    params.bfw_TV = copy("TVnr_9262_gNB_FAPI_s0.h5")
    LP = populateLPhelper2Slot(params)
    return LP


@function
def case_114(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1637-1642
    params.PDSCH_TV = copy("TVnr_3879_gNB_FAPI_s0.h5")
    params.SRS_DL_TV = copy("TVnr_8536_gNB_FAPI_s0.h5")
    params.BFW_DL_TV = copy("TVnr_9260_gNB_FAPI_s0.h5")
    params.PUSCH_TV = copy("TVnr_7879_gNB_FAPI_s0.h5")
    params.BFW_UL_TV = copy("TVnr_9259_gNB_FAPI_s0.h5")
    LP = populateLPhelper40Slot(params)
    return LP


@function
def case_115(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1644-1651
    params.PDSCH_TV = copy("TVnr_3880_gNB_FAPI_s0.h5")
    params.SRS_DL_TV = copy("TVnr_8538_gNB_FAPI_s0.h5")
    params.BFW_DL_TV = copy("TVnr_9262_gNB_FAPI_s0.h5")
    params.PUSCH_TV = copy("TVnr_7880_gNB_FAPI_s0.h5")
    params.BFW_UL_TV = copy("TVnr_9261_gNB_FAPI_s0.h5")
    LP = populateLPhelper40Slot(params)
    return LP


@function
def case_116(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1653-1655
    params.data_TV = copy("TVnr_7881_gNB_FAPI_s0.h5")
    params.bfw_TV = copy("TVnr_9265_gNB_FAPI_s0.h5")
    LP = populateLPhelper2Slot(params)
    return LP


@function
def case_117(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1657-1659
    params.data_TV = copy("TVnr_3882_gNB_FAPI_s0.h5")
    params.bfw_TV = copy("TVnr_9266_gNB_FAPI_s0.h5")
    LP = populateLPhelper2Slot(params)
    return LP


@function
def case_118(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1661-1663
    params.data_TV = copy("TVnr_7882_gNB_FAPI_s0.h5")
    params.bfw_TV = copy("TVnr_9267_gNB_FAPI_s0.h5")
    LP = populateLPhelper2Slot(params)
    return LP


@function
def case_119(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1665-1667
    params.data_TV = copy("TVnr_3883_gNB_FAPI_s0.h5")
    params.bfw_TV = copy("TVnr_9268_gNB_FAPI_s0.h5")
    LP = populateLPhelper2Slot(params)
    return LP


@function
def case_120(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1669-1671
    params.data_TV = copy("TVnr_7883_gNB_FAPI_s0.h5")
    params.bfw_TV = copy("TVnr_9269_gNB_FAPI_s0.h5")
    LP = populateLPhelper2Slot(params)
    return LP


@function
def case_121(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1673-1675
    params.data_TV = copy("TVnr_3884_gNB_FAPI_s0.h5")
    params.bfw_TV = copy("TVnr_9270_gNB_FAPI_s0.h5")
    LP = populateLPhelper2Slot(params)
    return LP


@function
def case_122(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1677-1679
    params.data_TV = copy("TVnr_7884_gNB_FAPI_s0.h5")
    params.bfw_TV = copy("TVnr_9271_gNB_FAPI_s0.h5")
    LP = populateLPhelper2Slot(params)
    return LP


@function
def case_123(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1681-1683
    params.data_TV = copy("TVnr_3885_gNB_FAPI_s0.h5")
    params.bfw_TV = copy("TVnr_9272_gNB_FAPI_s0.h5")
    LP = populateLPhelper2Slot(params)
    return LP


@function
def case_124(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1685-1687
    params.data_TV = copy("TVnr_7885_gNB_FAPI_s0.h5")
    params.bfw_TV = copy("TVnr_9273_gNB_FAPI_s0.h5")
    LP = populateLPhelper2Slot(params)
    return LP


@function
def case_125(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1689-1691
    params.data_TV = copy("TVnr_3886_gNB_FAPI_s0.h5")
    params.bfw_TV = copy("TVnr_9274_gNB_FAPI_s0.h5")
    LP = populateLPhelper2Slot(params)
    return LP


@function
def case_126(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1693-1695
    params.data_TV = copy("TVnr_7886_gNB_FAPI_s0.h5")
    params.bfw_TV = copy("TVnr_9275_gNB_FAPI_s0.h5")
    LP = populateLPhelper2Slot(params)
    return LP


@function
def case_127(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1697-1699
    params.data_TV = copy("TVnr_3887_gNB_FAPI_s0.h5")
    params.bfw_TV = copy("TVnr_9276_gNB_FAPI_s0.h5")
    LP = populateLPhelper2Slot(params)
    return LP


@function
def case_128(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1701-1703
    params.data_TV = copy("TVnr_7887_gNB_FAPI_s0.h5")
    params.bfw_TV = copy("TVnr_9277_gNB_FAPI_s0.h5")
    LP = populateLPhelper2Slot(params)
    return LP


@function
def case_129(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1705-1707
    params.data_TV = copy("TVnr_3888_gNB_FAPI_s0.h5")
    params.bfw_TV = copy("TVnr_9278_gNB_FAPI_s0.h5")
    LP = populateLPhelper2Slot(params)
    return LP


@function
def case_130(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1709-1714
    params.BFW_UL_TV = copy("TVnr_9265_gNB_FAPI_s0.h5")
    params.PUSCH_TV = copy("TVnr_7881_gNB_FAPI_s0.h5")
    params.SRS_DL_TV = copy("TVnr_8542_gNB_FAPI_s0.h5")
    params.BFW_DL_TV = copy("TVnr_9266_gNB_FAPI_s0.h5")
    params.PDSCH_TV = copy("TVnr_3882_gNB_FAPI_s0.h5")
    LP = populateLPhelper40Slot(params)
    return LP


@function
def case_131(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1716-1721
    params.BFW_UL_TV = copy("TVnr_9267_gNB_FAPI_s0.h5")
    params.PUSCH_TV = copy("TVnr_7882_gNB_FAPI_s0.h5")
    params.SRS_DL_TV = copy("TVnr_8544_gNB_FAPI_s0.h5")
    params.BFW_DL_TV = copy("TVnr_9268_gNB_FAPI_s0.h5")
    params.PDSCH_TV = copy("TVnr_3883_gNB_FAPI_s0.h5")
    LP = populateLPhelper40Slot(params)
    return LP


@function
def case_132(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1723-1728
    params.BFW_UL_TV = copy("TVnr_9269_gNB_FAPI_s0.h5")
    params.PUSCH_TV = copy("TVnr_7883_gNB_FAPI_s0.h5")
    params.SRS_DL_TV = copy("TVnr_8546_gNB_FAPI_s0.h5")
    params.BFW_DL_TV = copy("TVnr_9270_gNB_FAPI_s0.h5")
    params.PDSCH_TV = copy("TVnr_3884_gNB_FAPI_s0.h5")
    LP = populateLPhelper40Slot(params)
    return LP


@function
def case_133(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1730-1735
    params.BFW_UL_TV = copy("TVnr_9271_gNB_FAPI_s0.h5")
    params.PUSCH_TV = copy("TVnr_7884_gNB_FAPI_s0.h5")
    params.SRS_DL_TV = copy("TVnr_8548_gNB_FAPI_s0.h5")
    params.BFW_DL_TV = copy("TVnr_9272_gNB_FAPI_s0.h5")
    params.PDSCH_TV = copy("TVnr_3885_gNB_FAPI_s0.h5")
    LP = populateLPhelper40Slot(params)
    return LP


@function
def case_134(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1737-1742
    params.BFW_UL_TV = copy("TVnr_9273_gNB_FAPI_s0.h5")
    params.PUSCH_TV = copy("TVnr_7885_gNB_FAPI_s0.h5")
    params.SRS_DL_TV = copy("TVnr_8550_gNB_FAPI_s0.h5")
    params.BFW_DL_TV = copy("TVnr_9274_gNB_FAPI_s0.h5")
    params.PDSCH_TV = copy("TVnr_3886_gNB_FAPI_s0.h5")
    LP = populateLPhelper40Slot(params)
    return LP


@function
def case_135(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1744-1749
    params.BFW_UL_TV = copy("TVnr_9275_gNB_FAPI_s0.h5")
    params.PUSCH_TV = copy("TVnr_7886_gNB_FAPI_s0.h5")
    params.SRS_DL_TV = copy("TVnr_8552_gNB_FAPI_s0.h5")
    params.BFW_DL_TV = copy("TVnr_9276_gNB_FAPI_s0.h5")
    params.PDSCH_TV = copy("TVnr_3887_gNB_FAPI_s0.h5")
    LP = populateLPhelper40Slot(params)
    return LP


@function
def case_136(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1751-1757
    params.BFW_UL_TV = copy("TVnr_9277_gNB_FAPI_s0.h5")
    params.PUSCH_TV = copy("TVnr_7887_gNB_FAPI_s0.h5")
    params.SRS_DL_TV = copy("TVnr_8555_gNB_FAPI_s0.h5")
    params.BFW_DL_TV = copy("TVnr_9278_gNB_FAPI_s0.h5")
    params.PDSCH_TV = copy("TVnr_3888_gNB_FAPI_s0.h5")
    LP = populateLPhelper40Slot(params)
    return LP


@function
def case_137(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1759-1761
    params.data_TV = copy("TVnr_3881_gNB_FAPI_s0.h5")
    params.bfw_TV = copy("TVnr_9264_gNB_FAPI_s0.h5")
    LP = populateLPhelper2Slot(params)
    return LP


@function
def case_138(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1763-1765
    params.data_TV = copy("TVnr_7878_gNB_FAPI_s0.h5")
    params.bfw_TV = copy("TVnr_9263_gNB_FAPI_s0.h5")
    LP = populateLPhelper2Slot(params)
    return LP


@function
def case_139(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1767-1769
    params.data_TV = copy("TVnr_7876_gNB_FAPI_s0.h5")
    params.bfw_TV = copy("TVnr_9251_gNB_FAPI_s0.h5")
    LP = populateLPhelper2Slot(params)
    return LP


@function
def case_140(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1771-1773
    params.data_TV = copy("TVnr_3877_gNB_FAPI_s0.h5")
    params.bfw_TV = copy("TVnr_9250_gNB_FAPI_s0.h5")
    LP = populateLPhelper2Slot(params)
    return LP


@function
def case_141(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1775-1777
    params.data_TV = copy("TVnr_7877_gNB_FAPI_s0.h5")
    params.bfw_TV = copy("TVnr_9257_gNB_FAPI_s0.h5")
    LP = populateLPhelper2Slot(params)
    return LP


@function
def case_142(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1779-1781
    params.data_TV = copy("TVnr_3878_gNB_FAPI_s0.h5")
    params.bfw_TV = copy("TVnr_9256_gNB_FAPI_s0.h5")
    LP = populateLPhelper2Slot(params)
    return LP


@function
def case_143(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1783-1788
    params.BFW_UL_TV = copy("TVnr_9263_gNB_FAPI_s0.h5")
    params.PUSCH_TV = copy("TVnr_7878_gNB_FAPI_s0.h5")
    params.SRS_DL_TV = copy("TVnr_8540_gNB_FAPI_s0.h5")
    params.BFW_DL_TV = copy("TVnr_9264_gNB_FAPI_s0.h5")
    params.PDSCH_TV = copy("TVnr_3881_gNB_FAPI_s0.h5")
    LP = populateLPhelper40Slot(params)
    return LP


@function
def case_144(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1790-1795
    params.BFW_UL_TV = copy("TVnr_9251_gNB_FAPI_s0.h5")
    params.PUSCH_TV = copy("TVnr_7876_gNB_FAPI_s0.h5")
    params.SRS_DL_TV = copy("TVnr_8526_gNB_FAPI_s0.h5")
    params.BFW_DL_TV = copy("TVnr_9250_gNB_FAPI_s0.h5")
    params.PDSCH_TV = copy("TVnr_3877_gNB_FAPI_s0.h5")
    LP = populateLPhelper40Slot(params)
    return LP


@function
def case_145(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1797-1802
    params.BFW_UL_TV = copy("TVnr_9257_gNB_FAPI_s0.h5")
    params.PUSCH_TV = copy("TVnr_7877_gNB_FAPI_s0.h5")
    params.SRS_DL_TV = copy("TVnr_8532_gNB_FAPI_s0.h5")
    params.BFW_DL_TV = copy("TVnr_9256_gNB_FAPI_s0.h5")
    params.PDSCH_TV = copy("TVnr_3878_gNB_FAPI_s0.h5")
    LP = populateLPhelper40Slot(params)
    return LP


@function
def case_146(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1804-1806
    params.data_TV = copy("TVnr_3889_gNB_FAPI_s0.h5")
    params.bfw_TV = copy("TVnr_9306_gNB_FAPI_s0.h5")
    LP = populateLPhelper2Slot(params)
    return LP


@function
def case_147(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1808-1810
    params.data_TV = copy("TVnr_7888_gNB_FAPI_s0.h5")
    params.bfw_TV = copy("TVnr_9307_gNB_FAPI_s0.h5")
    LP = populateLPhelper2Slot(params)
    return LP


@function
def case_148(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1812-1817
    params.BFW_UL_TV = copy("TVnr_9307_gNB_FAPI_s0.h5")
    params.PUSCH_TV = copy("TVnr_7888_gNB_FAPI_s0.h5")
    params.SRS_DL_TV = copy("TVnr_8558_gNB_FAPI_s0.h5")
    params.BFW_DL_TV = copy("TVnr_9306_gNB_FAPI_s0.h5")
    params.PDSCH_TV = copy("TVnr_3889_gNB_FAPI_s0.h5")
    LP = populateLPhelper40Slot(params)
    return LP


@function
def case_149(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1819-1821
    params.data_TV = copy("TVnr_3890_gNB_FAPI_s0.h5")
    params.bfw_TV = copy("TVnr_9294_gNB_FAPI_s0.h5")
    LP = populateLPhelper2Slot(params)
    return LP


@function
def case_150(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1823-1828
    params.BFW_UL_TV = copy("TVnr_9277_gNB_FAPI_s0.h5")
    params.PUSCH_TV = copy("TVnr_7887_gNB_FAPI_s0.h5")
    params.SRS_DL_TV = copy("TVnr_8555_gNB_FAPI_s0.h5")
    params.BFW_DL_TV = copy("TVnr_9294_gNB_FAPI_s0.h5")
    params.PDSCH_TV = copy("TVnr_3890_gNB_FAPI_s0.h5")
    LP = populateLPhelper40Slot(params)
    return LP


@function
def case_151(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1830-1832
    params.data_TV = copy("TVnr_3897_gNB_FAPI_s0.h5")
    params.bfw_TV = copy("TVnr_9812_gNB_FAPI_s0.h5")
    LP = populateLPhelper2Slot(params)
    return LP


@function
def case_152(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1834-1836
    params.data_TV = copy("TVnr_3898_gNB_FAPI_s0.h5")
    params.bfw_TV = copy("TVnr_9814_gNB_FAPI_s0.h5")
    LP = populateLPhelper2Slot(params)
    return LP


@function
def case_153(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1838-1840
    params.data_TV = copy("TVnr_DLMIX_20830_gNB_FAPI_s1.h5")
    params.bfw_TV = copy("TVnr_9812_gNB_FAPI_s0.h5")
    LP = populateLPhelper2Slot(params)
    return LP


@function
def case_154(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1842-1844
    params.data_TV = copy("TVnr_7896_gNB_FAPI_s0.h5")
    params.bfw_TV = copy("TVnr_9811_gNB_FAPI_s0.h5")
    LP = populateLPhelper2Slot(params)
    return LP


@function
def case_155(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 1846-1854
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnrPUSCH_HARQ4_7895_gNB_FAPI_s0.h5"]))
    LP.config_static_harq_proc_id = copy(1)

    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnrPUSCH_HARQ4_7895_gNB_FAPI_s0.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnrPUSCH_HARQ4_7895_gNB_FAPI_s1.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnrPUSCH_HARQ4_7895_gNB_FAPI_s2.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnrPUSCH_HARQ4_7895_gNB_FAPI_s3.h5"]))
    return LP


@function
def case_156(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1856-1858
    params.data_TV = copy("TVnr_3899_gNB_FAPI_s0.h5")
    params.bfw_TV = copy("TVnr_9816_gNB_FAPI_s0.h5")
    LP = populateLPhelper2Slot(params)
    return LP


@function
def case_157(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1860-1862
    params.data_TV = copy("TVnr_3900_gNB_FAPI_s0.h5")
    params.bfw_TV = copy("TVnr_9818_gNB_FAPI_s0.h5")
    LP = populateLPhelper2Slot(params)
    return LP


@function
def case_158(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 1864-1866
    params.data_TV = copy("TVnr_DLMIX_20831_gNB_FAPI_s1.h5")
    params.bfw_TV = copy("TVnr_9818_gNB_FAPI_s0.h5")
    LP = populateLPhelper2Slot(params)
    return LP


@function
def case_159(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 1868-1881
    nCell = 1
    nSlot = 40
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnrPUSCH_HARQ4_7898_gNB_FAPI_s0.h5"]))
    LP.config_static_harq_proc_id = copy(1)

    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnrPUSCH_HARQ4_7898_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnrPUSCH_HARQ4_7898_gNB_FAPI_s1.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnrPUSCH_HARQ4_7898_gNB_FAPI_s2.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnrPUSCH_HARQ4_7898_gNB_FAPI_s3.h5"]))
    LP.SCHED[25].config[1].channels = copy(cellarray(["TVnrPUSCH_HARQ4_7898_gNB_FAPI_s4.h5"]))
    LP.SCHED[26].config[1].channels = copy(cellarray(["TVnrPUSCH_HARQ4_7898_gNB_FAPI_s5.h5"]))
    LP.SCHED[35].config[1].channels = copy(cellarray(["TVnrPUSCH_HARQ4_7898_gNB_FAPI_s6.h5"]))
    LP.SCHED[36].config[1].channels = copy(cellarray(["TVnrPUSCH_HARQ4_7898_gNB_FAPI_s3.h5"]))
    return LP


@function
def case_160(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 1883-1893
    nCell = 1
    nSlot = 20
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnrPUSCH_HARQ4_7899_gNB_FAPI_s0.h5"]))
    LP.config_static_harq_proc_id = copy(1)

    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnrPUSCH_HARQ4_7899_gNB_FAPI_s0.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnrPUSCH_HARQ4_7899_gNB_FAPI_s1.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnrPUSCH_HARQ4_7899_gNB_FAPI_s2.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnrPUSCH_HARQ4_7899_gNB_FAPI_s3.h5"]))
    return LP


@function
def case_165(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 1895-1903
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnrPUSCH_HARQ4_7897_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnrPUSCH_HARQ4_7897_gNB_FAPI_s0.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnrPUSCH_HARQ4_7897_gNB_FAPI_s1.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnrPUSCH_HARQ4_7897_gNB_FAPI_s2.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnrPUSCH_HARQ4_7897_gNB_FAPI_s3.h5"]))
    return LP


@function
def case_166(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 1905-1930
    nCell = 1
    LP = struct()
    nSlot = 40
    LP.Cell_Configs = copy(cellarray(["TVnr_9308_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)

    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_8046_gNB_FAPI_s0.h5"]))

    LP.SCHED[21].config[1].channels = copy(cellarray(["TVnr_9308_gNB_FAPI_s0.h5","TVnr_3869_gNB_FAPI_s0.h5"]))
    LP.SCHED[22].config[1].channels = copy(cellarray(["TVnr_9308_gNB_FAPI_s0.h5","TVnr_3869_gNB_FAPI_s0.h5"]))
    LP.SCHED[23].config[1].channels = copy(cellarray(["TVnr_3869_gNB_FAPI_s0.h5"]))
    LP.SCHED[26].config[1].channels = copy(cellarray(["TVnr_9308_gNB_FAPI_s0.h5"]))
    LP.SCHED[27].config[1].channels = copy(cellarray(["TVnr_9308_gNB_FAPI_s0.h5","TVnr_3869_gNB_FAPI_s0.h5"]))
    LP.SCHED[28].config[1].channels = copy(cellarray(["TVnr_9308_gNB_FAPI_s0.h5","TVnr_3869_gNB_FAPI_s0.h5"]))
    LP.SCHED[29].config[1].channels = copy(cellarray(["TVnr_9308_gNB_FAPI_s0.h5","TVnr_3869_gNB_FAPI_s0.h5"]))
    LP.SCHED[30].config[1].channels = copy(cellarray(["TVnr_9308_gNB_FAPI_s0.h5","TVnr_3869_gNB_FAPI_s0.h5"]))

    LP.SCHED[31].config[1].channels = copy(cellarray(["TVnr_9308_gNB_FAPI_s0.h5","TVnr_3869_gNB_FAPI_s0.h5"]))
    LP.SCHED[32].config[1].channels = copy(cellarray(["TVnr_9308_gNB_FAPI_s0.h5","TVnr_3869_gNB_FAPI_s0.h5"]))
    LP.SCHED[33].config[1].channels = copy(cellarray(["TVnr_3869_gNB_FAPI_s0.h5"]))
    LP.SCHED[36].config[1].channels = copy(cellarray(["TVnr_9308_gNB_FAPI_s0.h5"]))
    LP.SCHED[37].config[1].channels = copy(cellarray(["TVnr_9308_gNB_FAPI_s0.h5","TVnr_3869_gNB_FAPI_s0.h5"]))
    LP.SCHED[38].config[1].channels = copy(cellarray(["TVnr_9308_gNB_FAPI_s0.h5","TVnr_3869_gNB_FAPI_s0.h5"]))
    LP.SCHED[39].config[1].channels = copy(cellarray(["TVnr_9308_gNB_FAPI_s0.h5","TVnr_3869_gNB_FAPI_s0.h5"]))
    LP.SCHED[40].config[1].channels = copy(cellarray(["TVnr_3869_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_167(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 1932-1939
    nCell = 3
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_7889_gNB_FAPI_s0.h5","TVnr_7889_gNB_FAPI_s0.h5","TVnr_7889_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_7869_gNB_FAPI_s0.h5"]))

    LP.SCHED[1].config[2].channels = copy(cellarray(["TVnr_7204_gNB_FAPI_s0.h5"]))

    LP.SCHED[1].config[3].channels = copy(cellarray(["TVnr_7889_gNB_FAPI_s0.h5"]))

    return LP


@function
def case_168(caseNum=None, nSlot=None, *args, **kwargs):
    # Original source lines 1941-1950
    return _build_case_41_168_pattern(nSlot)


@function
def case_169(caseNum=None, nSlot=None, *args, **kwargs):
    # Original source lines 1952-1975
    return _build_case_42_169_pattern(nSlot)


@function
def case_170(caseNum=None, nSlot=None, *args, **kwargs):
    # Original source lines 1977-1986
    return _build_case_43_170_pattern(nSlot)


@function
def case_171(caseNum=None, nSlot=None, *args, **kwargs):
    # Original source lines 1988-2012
    return _build_case_44_171_pattern(nSlot)


@function
def case_190(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 2014-2112
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_0190_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_0190_gNB_FAPI_s0.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_9280_gNB_FAPI_s0.h5"]))
    # 20 slot PDSCH template ##64TR BFW + PDSCH on all slots (DDDSUUDDDD)
    #         #Slot #     # 0   1   2   3   4   5   6   7   8   9  10  11  12  13  14  15  16  17  18  19
    #         #Slot type  # D   D   D   S   U   U   D   D   D   D   D   D   D   S   U   U   D   D   D   D
    #         #BFW type   # B   B   -   -   -   B   B   B   B   B   B   B   -   -   -   B   B   B   B   B
    #         #BFW map    #   \   \       \   \   \   \   \   \   \   \   \       \   \   \   \   \   \   \
    #         #PXSCH type # D   D   D   -   -   -   D   D   D   D   D   D   D   -   -   -   D   D   D   D
    #         #
    #         nCell = 1;
    #         LP = struct();
    #         nSlot = 20;
    #         LP.Cell_Configs = {'TVnr_3870_gNB_FAPI_s0.h5',};
    #         LP = init_launchPattern(LP, nSlot, nCell);
    #         # Subframe 0
    #         LP.SCHED{1}.config{1}.channels = {'TVnr_9236_gNB_FAPI_s0.h5', 'TVnr_3870_gNB_FAPI_s0.h5'};
    #         LP.SCHED{2}.config{1}.channels = {'TVnr_9236_gNB_FAPI_s0.h5', 'TVnr_3870_gNB_FAPI_s0.h5'};
    #         LP.SCHED{3}.config{1}.channels = {'TVnr_3870_gNB_FAPI_s0.h5'};
    #         LP.SCHED{6}.config{1}.channels = {'TVnr_9236_gNB_FAPI_s0.h5',};
    #         LP.SCHED{7}.config{1}.channels = {'TVnr_9236_gNB_FAPI_s0.h5', 'TVnr_3870_gNB_FAPI_s0.h5'};
    #         LP.SCHED{8}.config{1}.channels = {'TVnr_9236_gNB_FAPI_s0.h5', 'TVnr_3870_gNB_FAPI_s0.h5'};
    #         LP.SCHED{9}.config{1}.channels = {'TVnr_9236_gNB_FAPI_s0.h5', 'TVnr_3870_gNB_FAPI_s0.h5'};
    #         LP.SCHED{10}.config{1}.channels = {'TVnr_9236_gNB_FAPI_s0.h5', 'TVnr_3870_gNB_FAPI_s0.h5'};
    #         #Subframe 1
    #         LP.SCHED{11}.config{1}.channels = {'TVnr_9236_gNB_FAPI_s0.h5', 'TVnr_3870_gNB_FAPI_s0.h5'};
    #         LP.SCHED{12}.config{1}.channels = {'TVnr_9236_gNB_FAPI_s0.h5', 'TVnr_3870_gNB_FAPI_s0.h5'};
    #         LP.SCHED{13}.config{1}.channels = {'TVnr_3870_gNB_FAPI_s0.h5'};
    #         LP.SCHED{16}.config{1}.channels = {'TVnr_9236_gNB_FAPI_s0.h5'};
    #         LP.SCHED{17}.config{1}.channels = {'TVnr_9236_gNB_FAPI_s0.h5', 'TVnr_3870_gNB_FAPI_s0.h5'};
    #         LP.SCHED{18}.config{1}.channels = {'TVnr_9236_gNB_FAPI_s0.h5', 'TVnr_3870_gNB_FAPI_s0.h5'};
    #         LP.SCHED{19}.config{1}.channels = {'TVnr_9236_gNB_FAPI_s0.h5', 'TVnr_3870_gNB_FAPI_s0.h5'};
    #         LP.SCHED{20}.config{1}.channels = {'TVnr_9236_gNB_FAPI_s0.h5', 'TVnr_3870_gNB_FAPI_s0.h5'};
    #

    #     20 slot PUSCH template ##64TR BFW + PUSCH on all slots (DDDSUUDDDD)
    #         #Slot #     # 0   1   2   3   4   5   6   7   8   9  10  11  12  13  14  15  16  17  18  19
    #         #Slot type  # D   D   D   S   U   U   D   D   D   D   D   D   D   S   U   U   D   D   D   D
    #         #BFW type   # -   -   -   UB  UB  -   -   -   -   -   -   -   -   UB  UB  -   -   -   -   -
    #         #BFW map    #   \   \       \   \   \   \   \   \   \   \   \       \   \   \   \   \   \   \
    #         #PXSCH type # -   -   -   -   U   U   -   -   -   -   -   -   -   -   U   U   -   -   -   -
    #         #
    #         nCell = 1;
    #         LP = struct();
    #         nSlot = 20;
    #         LP.Cell_Configs = {'TVnr_79001_gNB_FAPI_s0.h5'};
    #         LP = init_launchPattern(LP, nSlot, nCell);
    #         # Subframe 0
    #         LP.SCHED{4}.config{1}.channels = {'TVnr_9001_gNB_FAPI_s0.h5'};
    #         LP.SCHED{5}.config{1}.channels = {'TVnr_9001_gNB_FAPI_s0.h5', 'TVnr_79001_gNB_FAPI_s0.h5'};
    #         LP.SCHED{6}.config{1}.channels = {'TVnr_79001_gNB_FAPI_s0.h5'};
    #         #Subframe 1
    #         LP.SCHED{14}.config{1}.channels = {'TVnr_9001_gNB_FAPI_s0.h5'};
    #         LP.SCHED{15}.config{1}.channels = {'TVnr_9001_gNB_FAPI_s0.h5', 'TVnr_79001_gNB_FAPI_s0.h5'};
    #         LP.SCHED{16}.config{1}.channels = {'TVnr_79001_gNB_FAPI_s0.h5'};
    #
    #     40 slot template  SRS + BFW + PDSCH/PUSCH on all slots (DDDSUUDDDD)
    #         # SRS TVs 8412 & 8413 to match BFW 9000 & 9001
    #         nCell = 1;
    #         LP = struct();
    #         nSlot = 40;
    #         LP.Cell_Configs = {'TVnr_9226_gNB_FAPI_s0.h5'};
    #         LP = init_launchPattern(LP, nSlot, nCell);
    #         #Subframe 0
    #         LP.SCHED{4}.config{1}.channels = {'TVnr_8412_gNB_FAPI_s0.h5'};
    #         #Subframe 1
    #         LP.SCHED{14}.config{1}.channels = {'TVnr_8418_gNB_FAPI_s0.h5'};
    #         #Subframe 2
    #         LP.SCHED{21}.config{1}.channels = {'TVnr_9226_gNB_FAPI_s0.h5', 'TVnr_39000_gNB_FAPI_s0.h5'};
    #         LP.SCHED{22}.config{1}.channels = {'TVnr_9226_gNB_FAPI_s0.h5', 'TVnr_39000_gNB_FAPI_s0.h5'};
    #         LP.SCHED{23}.config{1}.channels = {'TVnr_39000_gNB_FAPI_s0.h5'};
    #         LP.SCHED{24}.config{1}.channels = {'TVnr_9227_gNB_FAPI_s0.h5'};
    #         LP.SCHED{25}.config{1}.channels = {'TVnr_9227_gNB_FAPI_s0.h5', 'TVnr_79001_gNB_FAPI_s0.h5'};
    #         LP.SCHED{26}.config{1}.channels = {'TVnr_9226_gNB_FAPI_s0.h5', 'TVnr_79001_gNB_FAPI_s0.h5'};
    #         LP.SCHED{27}.config{1}.channels = {'TVnr_9226_gNB_FAPI_s0.h5', 'TVnr_39000_gNB_FAPI_s0.h5'};
    #         LP.SCHED{28}.config{1}.channels = {'TVnr_9226_gNB_FAPI_s0.h5', 'TVnr_39000_gNB_FAPI_s0.h5'};
    #         LP.SCHED{29}.config{1}.channels = {'TVnr_9226_gNB_FAPI_s0.h5', 'TVnr_39000_gNB_FAPI_s0.h5'};
    #         LP.SCHED{30}.config{1}.channels = {'TVnr_9226_gNB_FAPI_s0.h5', 'TVnr_39000_gNB_FAPI_s0.h5'};
    #         #Subframe 3
    #         LP.SCHED{31}.config{1}.channels = {'TVnr_9226_gNB_FAPI_s0.h5', 'TVnr_39000_gNB_FAPI_s0.h5'};
    #         LP.SCHED{32}.config{1}.channels = {'TVnr_9226_gNB_FAPI_s0.h5', 'TVnr_39000_gNB_FAPI_s0.h5'};
    #         LP.SCHED{33}.config{1}.channels = {'TVnr_39000_gNB_FAPI_s0.h5'};
    #         LP.SCHED{34}.config{1}.channels = {'TVnr_9227_gNB_FAPI_s0.h5'};
    #         LP.SCHED{35}.config{1}.channels = {'TVnr_9227_gNB_FAPI_s0.h5', 'TVnr_79001_gNB_FAPI_s0.h5'};
    #         LP.SCHED{36}.config{1}.channels = {'TVnr_9226_gNB_FAPI_s0.h5', 'TVnr_79001_gNB_FAPI_s0.h5'};
    #         LP.SCHED{37}.config{1}.channels = {'TVnr_9226_gNB_FAPI_s0.h5', 'TVnr_39000_gNB_FAPI_s0.h5'};
    #         LP.SCHED{38}.config{1}.channels = {'TVnr_9226_gNB_FAPI_s0.h5', 'TVnr_39000_gNB_FAPI_s0.h5'};
    #         LP.SCHED{39}.config{1}.channels = {'TVnr_9226_gNB_FAPI_s0.h5', 'TVnr_39000_gNB_FAPI_s0.h5'};
    #         LP.SCHED{40}.config{1}.channels = {'TVnr_9226_gNB_FAPI_s0.h5', 'TVnr_39000_gNB_FAPI_s0.h5'};

    return LP


@function
def case_200(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 2114-2117
    params.nCell = copy(2)
    params.neg_slot = copy([])
    params.neg_cell = copy([])
    LP = buildMixedCellPattern(params)
    return LP


@function
def case_201(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 2119-2122
    params.nCell = copy(2)
    params.neg_slot = copy(concat([14]))
    params.neg_cell = copy(concat([1]))
    LP = buildMixedCellPattern(params)
    return LP


@function
def case_202(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 2124-2133
    nCell = 2
    LP = struct()
    nSlot = 20
    LP.data_buf_opt = copy(0)
    LP.Cell_Configs = copy(cellarray(["TVnr_5202_gNB_FAPI_s1.h5","TVnr_5205_gNB_FAPI_s1.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_5202_gNB_FAPI_s1.h5"]))
    LP.SCHED[2].config[2].channels = copy(cellarray(["TVnr_5205_gNB_FAPI_s1.h5"]))

    return LP


@function
def case_300(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 2135-2147
    nCell = 1
    nSlot = 40
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["demo_msg3_gNB_FAPI_s5.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["demo_msg1_gNB_FAPI_s15.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["demo_ssb_gNB_FAPI_s0.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["demo_coreset0_gNB_FAPI_s2.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["demo_msg1_gNB_FAPI_s15.h5"]))
    LP.SCHED[22].config[1].channels = copy(cellarray(["demo_msg2_gNB_FAPI_s1.h5"]))
    LP.SCHED[26].config[1].channels = copy(cellarray(["demo_msg3_gNB_FAPI_s5.h5"]))
    LP.SCHED[32].config[1].channels = copy(cellarray(["demo_msg4_gNB_FAPI_s11.h5"]))
    return LP


@function
def case_301(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 2149-2156
    nCell = 1
    nSlot = 40
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["demo_coreset0_gNB_FAPI_s2.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["demo_ssb_gNB_FAPI_s0.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["demo_coreset0_gNB_FAPI_s2.h5"]))
    return LP


@function
def case_302(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 2158-2169
    nCell = 1
    nSlot = 40
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["demo_msg3_fxn_gNB_FAPI_s15.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["demo_msg1_gNB_FAPI_s15.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["demo_ssb_fxn_gNB_FAPI_s0.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["demo_sib1_fxn_gNB_FAPI_s2.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["demo_msg1_gNB_FAPI_s15.h5"]))
    LP.SCHED[22].config[1].channels = copy(cellarray(["demo_msg2_fxn_gNB_FAPI_s1.h5"]))
    LP.SCHED[36].config[1].channels = copy(cellarray(["demo_msg3_fxn_gNB_FAPI_s15.h5","demo_msg1_gNB_FAPI_s15.h5"]))
    return LP


@function
def case_501(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 2171-2175
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["bug3901585_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["bug3901585_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_502(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 2177-2196
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["bug3862516_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["bug3862516_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["bug3862516_gNB_FAPI_s0.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["bug3862516_gNB_FAPI_s0.h5"]))
    LP.SCHED[4].config[1].channels = copy(cellarray(["bug3862516_gNB_FAPI_s0.h5"]))
    LP.SCHED[7].config[1].channels = copy(cellarray(["bug3862516_gNB_FAPI_s0.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["bug3862516_gNB_FAPI_s0.h5"]))
    LP.SCHED[9].config[1].channels = copy(cellarray(["bug3862516_gNB_FAPI_s0.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["bug3862516_gNB_FAPI_s0.h5"]))
    LP.SCHED[11].config[1].channels = copy(cellarray(["bug3862516_gNB_FAPI_s0.h5"]))
    LP.SCHED[12].config[1].channels = copy(cellarray(["bug3862516_gNB_FAPI_s0.h5"]))
    LP.SCHED[13].config[1].channels = copy(cellarray(["bug3862516_gNB_FAPI_s0.h5"]))
    LP.SCHED[14].config[1].channels = copy(cellarray(["bug3862516_gNB_FAPI_s0.h5"]))
    LP.SCHED[17].config[1].channels = copy(cellarray(["bug3862516_gNB_FAPI_s0.h5"]))
    LP.SCHED[18].config[1].channels = copy(cellarray(["bug3862516_gNB_FAPI_s0.h5"]))
    LP.SCHED[19].config[1].channels = copy(cellarray(["bug3862516_gNB_FAPI_s0.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["bug3862516_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_503(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 2198-2205
    nCell = 3
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["bug4011756_cell0_gNB_FAPI_s0.h5","bug4011756_cell2_gNB_FAPI_s0.h5","bug4011756_cell3_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["bug4011756_cell0_gNB_FAPI_s0.h5"]))
    LP.SCHED[1].config[2].channels = copy(cellarray(["bug4011756_cell2_gNB_FAPI_s0.h5"]))
    LP.SCHED[1].config[3].channels = copy(cellarray(["bug4011756_cell3_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_504(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 2207-2211
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["bug3951344_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["bug3951344_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_505(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 2213-2217
    nCell = 1
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["bug4185251_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["bug4185251_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_506(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 2219-2228
    nCell = 2
    nSlot = 40
    LP = struct()
    LP.Cell_Configs = copy(
        cellarray(["TVnr_0609_gNB_FAPI_s24.h5", "TVnr_0482_gNB_FAPI_s0.h5"])
    )
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[2].channels = copy(cellarray(["TVnr_0482_gNB_FAPI_s0.h5"]))
    LP.SCHED[7].config[1].channels = copy(cellarray(["TVnr_0480_gNB_FAPI_s6.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["TVnr_0481_gNB_FAPI_s7.h5"]))
    LP.SCHED[25].config[1].channels = copy(cellarray(["TVnr_0609_gNB_FAPI_s24.h5"]))
    LP.SCHED[35].config[1].channels = copy(cellarray(["TVnr_0611_gNB_FAPI_s34.h5"]))
    return LP


@function
def case_507(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 2230-2236
    nCell = 1
    nSlot = 40
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["bug5098017_PUSCH_sfn944_15_gNB_FAPI_s15.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[16].config[1].channels = copy(cellarray(["bug5098017_PUSCH_sfn943_15_gNB_FAPI_s15.h5"]))
    LP.SCHED[36].config[1].channels = copy(cellarray(["bug5098017_PUSCH_sfn944_15_gNB_FAPI_s15.h5"]))
    return LP


@function
def case_508(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 2238-2244
    nCell = 1
    nSlot = 20
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["bug5714275_PUSCH_gNB_FAPI_s14.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[15].config[1].channels = copy(cellarray(["bug5714275_PUSCH_gNB_FAPI_s14.h5"]))
    return LP


@function
def case_601(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 2246-2290
    nCell = 1
    LP = struct()
    nSlot = 40
    LP.Cell_Configs = copy(cellarray(["TVnr_0150_gNB_FAPI_s0.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_0150_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_0151_gNB_FAPI_s1.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_0152_gNB_FAPI_s2.h5"]))
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_0153_gNB_FAPI_s3.h5"]))
    #         LP.SCHED{5}.config{1}.channels = {'TVnr_0154_gNB_FAPI_s4.h5'};
    #         LP.SCHED{6}.config{1}.channels = {'TVnr_0155_gNB_FAPI_s5.h5'};
    LP.SCHED[7].config[1].channels = copy(cellarray(["TVnr_0156_gNB_FAPI_s6.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["TVnr_0157_gNB_FAPI_s7.h5"]))
    LP.SCHED[9].config[1].channels = copy(cellarray(["TVnr_0158_gNB_FAPI_s8.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_0159_gNB_FAPI_s9.h5"]))
    LP.SCHED[11].config[1].channels = copy(cellarray(["TVnr_0160_gNB_FAPI_s10.h5"]))
    LP.SCHED[12].config[1].channels = copy(cellarray(["TVnr_0161_gNB_FAPI_s11.h5"]))
    LP.SCHED[13].config[1].channels = copy(cellarray(["TVnr_0162_gNB_FAPI_s12.h5"]))
    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_0163_gNB_FAPI_s13.h5"]))
    #         LP.SCHED{15}.config{1}.channels = {'TVnr_0164_gNB_FAPI_s14.h5'};
    #         LP.SCHED{16}.config{1}.channels = {'TVnr_0165_gNB_FAPI_s15.h5'};
    LP.SCHED[17].config[1].channels = copy(cellarray(["TVnr_0166_gNB_FAPI_s16.h5"]))
    LP.SCHED[18].config[1].channels = copy(cellarray(["TVnr_0167_gNB_FAPI_s17.h5"]))
    LP.SCHED[19].config[1].channels = copy(cellarray(["TVnr_0168_gNB_FAPI_s18.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_0169_gNB_FAPI_s19.h5"]))
    LP.SCHED[21].config[1].channels = copy(cellarray(["TVnr_0170_gNB_FAPI_s20.h5"]))
    LP.SCHED[22].config[1].channels = copy(cellarray(["TVnr_0171_gNB_FAPI_s21.h5"]))
    LP.SCHED[23].config[1].channels = copy(cellarray(["TVnr_0172_gNB_FAPI_s22.h5"]))
    LP.SCHED[24].config[1].channels = copy(cellarray(["TVnr_0173_gNB_FAPI_s23.h5"]))
    #         LP.SCHED{25}.config{1}.channels = {'TVnr_0174_gNB_FAPI_s24.h5'};
    #         LP.SCHED{26}.config{1}.channels = {'TVnr_0175_gNB_FAPI_s25.h5'};
    LP.SCHED[27].config[1].channels = copy(cellarray(["TVnr_0176_gNB_FAPI_s26.h5"]))
    LP.SCHED[28].config[1].channels = copy(cellarray(["TVnr_0177_gNB_FAPI_s27.h5"]))
    LP.SCHED[29].config[1].channels = copy(cellarray(["TVnr_0178_gNB_FAPI_s28.h5"]))
    LP.SCHED[30].config[1].channels = copy(cellarray(["TVnr_0179_gNB_FAPI_s29.h5"]))
    LP.SCHED[31].config[1].channels = copy(cellarray(["TVnr_0180_gNB_FAPI_s30.h5"]))
    LP.SCHED[32].config[1].channels = copy(cellarray(["TVnr_0181_gNB_FAPI_s31.h5"]))
    LP.SCHED[33].config[1].channels = copy(cellarray(["TVnr_0182_gNB_FAPI_s32.h5"]))
    LP.SCHED[34].config[1].channels = copy(cellarray(["TVnr_0183_gNB_FAPI_s33.h5"]))
    #         LP.SCHED{35}.config{1}.channels = {'TVnr_0184_gNB_FAPI_s34.h5'};
    #         LP.SCHED{36}.config{1}.channels = {'TVnr_0185_gNB_FAPI_s35.h5'};
    LP.SCHED[37].config[1].channels = copy(cellarray(["TVnr_0186_gNB_FAPI_s36.h5"]))
    LP.SCHED[38].config[1].channels = copy(cellarray(["TVnr_0187_gNB_FAPI_s37.h5"]))
    LP.SCHED[39].config[1].channels = copy(cellarray(["TVnr_0188_gNB_FAPI_s38.h5"]))
    LP.SCHED[40].config[1].channels = copy(cellarray(["TVnr_0189_gNB_FAPI_s39.h5"]))
    return LP


@function
def case_602(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 2292-2337
    nCell = 1
    LP = struct()
    nSlot = 40
    LP.Cell_Configs = copy(cellarray(["TVnr_0150_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_0555_gNB_FAPI_s5.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    #         LP.SCHED{1}.config{1}.channels = {'TVnr_0150_gNB_FAPI_s0.h5'};
    #         LP.SCHED{2}.config{1}.channels = {'TVnr_0151_gNB_FAPI_s1.h5'};
    #         LP.SCHED{3}.config{1}.channels = {'TVnr_0152_gNB_FAPI_s2.h5'};
    #         LP.SCHED{4}.config{1}.channels = {'TVnr_0553_gNB_FAPI_s3.h5'};
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_0554_gNB_FAPI_s4.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_0555_gNB_FAPI_s5.h5"]))
    #         LP.SCHED{7}.config{1}.channels = {'TVnr_0156_gNB_FAPI_s6.h5'};
    #         LP.SCHED{8}.config{1}.channels = {'TVnr_0157_gNB_FAPI_s7.h5'};
    #         LP.SCHED{9}.config{1}.channels = {'TVnr_0158_gNB_FAPI_s8.h5'};
    #         LP.SCHED{10}.config{1}.channels = {'TVnr_0159_gNB_FAPI_s9.h5'};
    #         LP.SCHED{11}.config{1}.channels = {'TVnr_0160_gNB_FAPI_s10.h5'};
    #         LP.SCHED{12}.config{1}.channels = {'TVnr_0161_gNB_FAPI_s11.h5'};
    #         LP.SCHED{13}.config{1}.channels = {'TVnr_0162_gNB_FAPI_s12.h5'};
    #         LP.SCHED{14}.config{1}.channels = {'TVnr_0563_gNB_FAPI_s13.h5'};
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_0564_gNB_FAPI_s14.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_0565_gNB_FAPI_s15.h5"]))
    #         LP.SCHED{17}.config{1}.channels = {'TVnr_0166_gNB_FAPI_s16.h5'};
    #         LP.SCHED{18}.config{1}.channels = {'TVnr_0167_gNB_FAPI_s17.h5'};
    #         LP.SCHED{19}.config{1}.channels = {'TVnr_0168_gNB_FAPI_s18.h5'};
    #         LP.SCHED{20}.config{1}.channels = {'TVnr_0169_gNB_FAPI_s19.h5'};
    #         LP.SCHED{21}.config{1}.channels = {'TVnr_0170_gNB_FAPI_s20.h5'};
    #         LP.SCHED{22}.config{1}.channels = {'TVnr_0171_gNB_FAPI_s21.h5'};
    #         LP.SCHED{23}.config{1}.channels = {'TVnr_0172_gNB_FAPI_s22.h5'};
    #         LP.SCHED{24}.config{1}.channels = {'TVnr_0573_gNB_FAPI_s23.h5'};
    LP.SCHED[25].config[1].channels = copy(cellarray(["TVnr_0574_gNB_FAPI_s24.h5"]))
    LP.SCHED[26].config[1].channels = copy(cellarray(["TVnr_0575_gNB_FAPI_s25.h5"]))
    #         LP.SCHED{27}.config{1}.channels = {'TVnr_0176_gNB_FAPI_s26.h5'};
    #         LP.SCHED{28}.config{1}.channels = {'TVnr_0177_gNB_FAPI_s27.h5'};
    #         LP.SCHED{29}.config{1}.channels = {'TVnr_0178_gNB_FAPI_s28.h5'};
    #         LP.SCHED{30}.config{1}.channels = {'TVnr_0179_gNB_FAPI_s29.h5'};
    #         LP.SCHED{31}.config{1}.channels = {'TVnr_0180_gNB_FAPI_s30.h5'};
    #         LP.SCHED{32}.config{1}.channels = {'TVnr_0181_gNB_FAPI_s31.h5'};
    #         LP.SCHED{33}.config{1}.channels = {'TVnr_0182_gNB_FAPI_s32.h5'};
    #         LP.SCHED{34}.config{1}.channels = {'TVnr_0583_gNB_FAPI_s33.h5'};
    LP.SCHED[35].config[1].channels = copy(cellarray(["TVnr_0584_gNB_FAPI_s34.h5"]))
    LP.SCHED[36].config[1].channels = copy(cellarray(["TVnr_0585_gNB_FAPI_s35.h5"]))
    #         LP.SCHED{37}.config{1}.channels = {'TVnr_0186_gNB_FAPI_s36.h5'};
    #         LP.SCHED{38}.config{1}.channels = {'TVnr_0187_gNB_FAPI_s37.h5'};
    #         LP.SCHED{39}.config{1}.channels = {'TVnr_0188_gNB_FAPI_s38.h5'};
    #         LP.SCHED{40}.config{1}.channels = {'TVnr_0189_gNB_FAPI_s39.h5'};

    return LP


@function
def case_603(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 2339-2409
    nCell = 1
    LP = struct()
    nSlot = 40
    LP.Cell_Configs = copy(cellarray(["HARQ_MIX_DL_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["HARQ_MIX_UL_gNB_FAPI_s4.h5"]))
    LP.config_static_harq_proc_id = copy(1)

    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["HARQ_MIX_DL_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["HARQ_MIX_DL_gNB_FAPI_s1.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["HARQ_MIX_DL_gNB_FAPI_s2.h5"]))
    LP.SCHED[4].config[1].channels = copy(cellarray(["HARQ_MIX_DL_gNB_FAPI_s3.h5","HARQ_MIX_UL_gNB_FAPI_s3.h5"]))
    LP.SCHED[5].config[1].channels = copy(cellarray(["HARQ_MIX_UL_gNB_FAPI_s4.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["HARQ_MIX_UL_gNB_FAPI_s5.h5"]))
    LP.SCHED[7].config[1].channels = copy(cellarray(["HARQ_MIX_DL_gNB_FAPI_s6.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["HARQ_MIX_DL_gNB_FAPI_s7.h5"]))
    LP.SCHED[9].config[1].channels = copy(cellarray(["HARQ_MIX_DL_gNB_FAPI_s8.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["HARQ_MIX_DL_gNB_FAPI_s9.h5"]))
    LP.SCHED[11].config[1].channels = copy(cellarray(["HARQ_MIX_DL_gNB_FAPI_s10.h5"]))
    LP.SCHED[12].config[1].channels = copy(cellarray(["HARQ_MIX_DL_gNB_FAPI_s11.h5"]))
    LP.SCHED[13].config[1].channels = copy(cellarray(["HARQ_MIX_DL_gNB_FAPI_s12.h5"]))
    LP.SCHED[14].config[1].channels = copy(cellarray(["HARQ_MIX_DL_gNB_FAPI_s13.h5","HARQ_MIX_UL_gNB_FAPI_s13.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["HARQ_MIX_UL_gNB_FAPI_s14.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["HARQ_MIX_UL_gNB_FAPI_s15.h5"]))
    LP.SCHED[17].config[1].channels = copy(cellarray(["HARQ_MIX_DL_gNB_FAPI_s16.h5"]))
    LP.SCHED[18].config[1].channels = copy(cellarray(["HARQ_MIX_DL_gNB_FAPI_s17.h5"]))
    LP.SCHED[19].config[1].channels = copy(cellarray(["HARQ_MIX_DL_gNB_FAPI_s18.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["HARQ_MIX_DL_gNB_FAPI_s19.h5"]))
    LP.SCHED[21].config[1].channels = copy(cellarray(["HARQ_MIX_DL_gNB_FAPI_s20.h5"]))
    LP.SCHED[22].config[1].channels = copy(cellarray(["HARQ_MIX_DL_gNB_FAPI_s21.h5"]))
    LP.SCHED[23].config[1].channels = copy(cellarray(["HARQ_MIX_DL_gNB_FAPI_s22.h5"]))
    LP.SCHED[24].config[1].channels = copy(cellarray(["HARQ_MIX_DL_gNB_FAPI_s23.h5","HARQ_MIX_UL_gNB_FAPI_s23.h5"]))
    LP.SCHED[25].config[1].channels = copy(cellarray(["HARQ_MIX_UL_gNB_FAPI_s24.h5"]))
    LP.SCHED[26].config[1].channels = copy(cellarray(["HARQ_MIX_UL_gNB_FAPI_s25.h5"]))
    LP.SCHED[27].config[1].channels = copy(cellarray(["HARQ_MIX_DL_gNB_FAPI_s26.h5"]))
    LP.SCHED[28].config[1].channels = copy(cellarray(["HARQ_MIX_DL_gNB_FAPI_s27.h5"]))
    LP.SCHED[29].config[1].channels = copy(cellarray(["HARQ_MIX_DL_gNB_FAPI_s28.h5"]))
    LP.SCHED[30].config[1].channels = copy(cellarray(["HARQ_MIX_DL_gNB_FAPI_s29.h5"]))
    LP.SCHED[31].config[1].channels = copy(cellarray(["HARQ_MIX_DL_gNB_FAPI_s30.h5"]))
    LP.SCHED[32].config[1].channels = copy(cellarray(["HARQ_MIX_DL_gNB_FAPI_s31.h5"]))
    LP.SCHED[33].config[1].channels = copy(cellarray(["HARQ_MIX_DL_gNB_FAPI_s32.h5"]))
    LP.SCHED[34].config[1].channels = copy(cellarray(["HARQ_MIX_DL_gNB_FAPI_s33.h5","HARQ_MIX_UL_gNB_FAPI_s33.h5"]))
    LP.SCHED[35].config[1].channels = copy(cellarray(["HARQ_MIX_UL_gNB_FAPI_s34.h5"]))
    LP.SCHED[36].config[1].channels = copy(cellarray(["HARQ_MIX_UL_gNB_FAPI_s35.h5"]))
    LP.SCHED[37].config[1].channels = copy(cellarray(["HARQ_MIX_DL_gNB_FAPI_s36.h5"]))
    LP.SCHED[38].config[1].channels = copy(cellarray(["HARQ_MIX_DL_gNB_FAPI_s37.h5"]))
    LP.SCHED[39].config[1].channels = copy(cellarray(["HARQ_MIX_DL_gNB_FAPI_s38.h5"]))
    LP.SCHED[40].config[1].channels = copy(cellarray(["HARQ_MIX_DL_gNB_FAPI_s39.h5"]))

    # remove 90605 since we already have 90701
    # case 605 # multi-cell: PUCCH+SRS in one cell and only PUCCH for second cell (GT-8777), modified from 90056 heterogeneous PUCCH
    #         # PUCCH and SRS are on part of the following
    #         # S-slot (Slot 3/13) -> Symbols 10-13
    #         # UL slots (4, 5, 14, 15)
    #         nCell = 2;
    #         nSlot = 20;
    #         LP = struct();
    #         LP.Cell_Configs = {'TVnr_ULMIX_3925_gNB_FAPI_s3.h5', 'TVnr_6001_gNB_FAPI_s0.h5'};
    #         LP = init_launchPattern(LP, nSlot, nCell);
    #         LP.SCHED{4}.config{1}.channels = {'TVnr_ULMIX_3925_gNB_FAPI_s3.h5'};
    #         LP.SCHED{4}.config{2}.channels = {'TVnr_6001_gNB_FAPI_s0.h5'};
    #         LP.SCHED{5}.config{1}.channels = {'TVnr_ULMIX_3925_gNB_FAPI_s3.h5'};
    #         LP.SCHED{6}.config{1}.channels = {'TVnr_ULMIX_3925_gNB_FAPI_s3.h5'};
    #         LP.SCHED{6}.config{2}.channels = {'TVnr_6002_gNB_FAPI_s0.h5'};
    #         LP.SCHED{14}.config{1}.channels = {'TVnr_ULMIX_3925_gNB_FAPI_s3.h5'};
    #         LP.SCHED{14}.config{2}.channels = {'TVnr_6204_gNB_FAPI_s0.h5'};
    #         LP.SCHED{15}.config{2}.channels = {'TVnr_6205_gNB_FAPI_s0.h5'};
    #         LP.SCHED{16}.config{1}.channels = {'TVnr_8301_gNB_FAPI_s0.h5'};
    #         LP.SCHED{16}.config{2}.channels = {'TVnr_ULMIX_3925_gNB_FAPI_s3.h5'};

    return LP


@function
def case_606(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 2411-2437
    nCell = 1
    LP = struct()
    nSlot = 20
    LP.Cell_Configs = copy(cellarray(["TVnr_0300_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_0705_gNB_FAPI_s5.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_0300_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_0301_gNB_FAPI_s1.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_0302_gNB_FAPI_s2.h5"]))
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_0703_gNB_FAPI_s3.h5"]))
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_0704_gNB_FAPI_s4.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_0705_gNB_FAPI_s5.h5"]))
    LP.SCHED[7].config[1].channels = copy(cellarray(["TVnr_0306_gNB_FAPI_s6.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["TVnr_0307_gNB_FAPI_s7.h5"]))
    LP.SCHED[9].config[1].channels = copy(cellarray(["TVnr_0308_gNB_FAPI_s8.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_0309_gNB_FAPI_s9.h5"]))
    LP.SCHED[11].config[1].channels = copy(cellarray(["TVnr_0310_gNB_FAPI_s10.h5"]))
    LP.SCHED[12].config[1].channels = copy(cellarray(["TVnr_0311_gNB_FAPI_s11.h5"]))
    LP.SCHED[13].config[1].channels = copy(cellarray(["TVnr_0312_gNB_FAPI_s12.h5"]))
    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_0713_gNB_FAPI_s13.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_0714_gNB_FAPI_s14.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_0715_gNB_FAPI_s15.h5"]))
    LP.SCHED[17].config[1].channels = copy(cellarray(["TVnr_0316_gNB_FAPI_s16.h5"]))
    LP.SCHED[18].config[1].channels = copy(cellarray(["TVnr_0317_gNB_FAPI_s17.h5"]))
    LP.SCHED[19].config[1].channels = copy(cellarray(["TVnr_0318_gNB_FAPI_s18.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_0319_gNB_FAPI_s19.h5"]))
    return LP


@function
def case_607(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 2439-2465
    nCell = 1
    LP = struct()
    nSlot = 20
    LP.Cell_Configs = copy(cellarray(["TVnr_0320_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_0725_gNB_FAPI_s5.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_0320_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_0321_gNB_FAPI_s1.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_0322_gNB_FAPI_s2.h5"]))
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_0723_gNB_FAPI_s3.h5"]))
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_0724_gNB_FAPI_s4.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_0725_gNB_FAPI_s5.h5"]))
    LP.SCHED[7].config[1].channels = copy(cellarray(["TVnr_0326_gNB_FAPI_s6.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["TVnr_0327_gNB_FAPI_s7.h5"]))
    LP.SCHED[9].config[1].channels = copy(cellarray(["TVnr_0328_gNB_FAPI_s8.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_0329_gNB_FAPI_s9.h5"]))
    LP.SCHED[11].config[1].channels = copy(cellarray(["TVnr_0330_gNB_FAPI_s10.h5"]))
    LP.SCHED[12].config[1].channels = copy(cellarray(["TVnr_0331_gNB_FAPI_s11.h5"]))
    LP.SCHED[13].config[1].channels = copy(cellarray(["TVnr_0332_gNB_FAPI_s12.h5"]))
    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_0733_gNB_FAPI_s13.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_0734_gNB_FAPI_s14.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_0735_gNB_FAPI_s15.h5"]))
    LP.SCHED[17].config[1].channels = copy(cellarray(["TVnr_0336_gNB_FAPI_s16.h5"]))
    LP.SCHED[18].config[1].channels = copy(cellarray(["TVnr_0337_gNB_FAPI_s17.h5"]))
    LP.SCHED[19].config[1].channels = copy(cellarray(["TVnr_0338_gNB_FAPI_s18.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_0339_gNB_FAPI_s19.h5"]))
    return LP


@function
def case_608(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 2467-2494
    nCell = 1
    LP = struct()
    nSlot = 40
    LP.Cell_Configs = copy(cellarray(["TVnr_0340_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_0745_gNB_FAPI_s5.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_0743_gNB_FAPI_s3.h5"]))
    LP.SCHED[21].config[1].channels = copy(cellarray(["TVnr_9280_gNB_FAPI_s0.h5","TVnr_0340_gNB_FAPI_s0.h5"]))
    LP.SCHED[22].config[1].channels = copy(cellarray(["TVnr_9280_gNB_FAPI_s0.h5","TVnr_0341_gNB_FAPI_s1.h5"]))
    LP.SCHED[23].config[1].channels = copy(cellarray(["TVnr_0342_gNB_FAPI_s2.h5"]))
    LP.SCHED[24].config[1].channels = copy(cellarray(["TVnr_9279_gNB_FAPI_s0.h5"]))
    LP.SCHED[25].config[1].channels = copy(cellarray(["TVnr_9821_gNB_FAPI_s0.h5","TVnr_0744_gNB_FAPI_s4.h5"]))
    LP.SCHED[26].config[1].channels = copy(cellarray(["TVnr_9280_gNB_FAPI_s0.h5","TVnr_0745_gNB_FAPI_s5.h5"]))
    LP.SCHED[27].config[1].channels = copy(cellarray(["TVnr_9280_gNB_FAPI_s0.h5","TVnr_0346_gNB_FAPI_s6.h5"]))
    LP.SCHED[28].config[1].channels = copy(cellarray(["TVnr_9280_gNB_FAPI_s0.h5","TVnr_0347_gNB_FAPI_s7.h5"]))
    LP.SCHED[29].config[1].channels = copy(cellarray(["TVnr_9280_gNB_FAPI_s0.h5","TVnr_0348_gNB_FAPI_s8.h5"]))
    LP.SCHED[30].config[1].channels = copy(cellarray(["TVnr_9280_gNB_FAPI_s0.h5","TVnr_0349_gNB_FAPI_s9.h5"]))
    LP.SCHED[31].config[1].channels = copy(cellarray(["TVnr_9280_gNB_FAPI_s0.h5","TVnr_0350_gNB_FAPI_s10.h5"]))
    LP.SCHED[32].config[1].channels = copy(cellarray(["TVnr_9280_gNB_FAPI_s0.h5","TVnr_0351_gNB_FAPI_s11.h5"]))
    LP.SCHED[33].config[1].channels = copy(cellarray(["TVnr_0352_gNB_FAPI_s12.h5"]))
    LP.SCHED[34].config[1].channels = copy(cellarray(["TVnr_9823_gNB_FAPI_s0.h5"]))
    LP.SCHED[35].config[1].channels = copy(cellarray(["TVnr_9825_gNB_FAPI_s0.h5","TVnr_0754_gNB_FAPI_s14.h5"]))
    LP.SCHED[36].config[1].channels = copy(cellarray(["TVnr_9280_gNB_FAPI_s0.h5","TVnr_0755_gNB_FAPI_s15.h5"]))
    LP.SCHED[37].config[1].channels = copy(cellarray(["TVnr_9280_gNB_FAPI_s0.h5","TVnr_0356_gNB_FAPI_s16.h5"]))
    LP.SCHED[38].config[1].channels = copy(cellarray(["TVnr_9280_gNB_FAPI_s0.h5","TVnr_0357_gNB_FAPI_s17.h5"]))
    LP.SCHED[39].config[1].channels = copy(cellarray(["TVnr_9280_gNB_FAPI_s0.h5","TVnr_0358_gNB_FAPI_s18.h5"]))
    LP.SCHED[40].config[1].channels = copy(cellarray(["TVnr_0359_gNB_FAPI_s19.h5"]))
    return LP


@function
def case_609(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 2496-2523
    nCell = 1
    LP = struct()
    nSlot = 40
    LP.Cell_Configs = copy(cellarray(["TVnr_0360_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_0765_gNB_FAPI_s5.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_0763_gNB_FAPI_s3.h5"]))
    LP.SCHED[21].config[1].channels = copy(cellarray(["TVnr_9284_gNB_FAPI_s0.h5","TVnr_0360_gNB_FAPI_s0.h5"]))
    LP.SCHED[22].config[1].channels = copy(cellarray(["TVnr_9284_gNB_FAPI_s0.h5","TVnr_0361_gNB_FAPI_s1.h5"]))
    LP.SCHED[23].config[1].channels = copy(cellarray(["TVnr_0362_gNB_FAPI_s2.h5"]))
    LP.SCHED[24].config[1].channels = copy(cellarray(["TVnr_9283_gNB_FAPI_s0.h5"]))
    LP.SCHED[25].config[1].channels = copy(
        cellarray(["TVnr_9827_gNB_FAPI_s0.h5", "TVnr_0764_gNB_FAPI_s4.h5"])
    )
    LP.SCHED[26].config[1].channels = copy(
        cellarray(["TVnr_9284_gNB_FAPI_s0.h5", "TVnr_0765_gNB_FAPI_s5.h5"])
    )
    LP.SCHED[27].config[1].channels = copy(
        cellarray(["TVnr_9284_gNB_FAPI_s0.h5", "TVnr_0366_gNB_FAPI_s6.h5"])
    )
    LP.SCHED[28].config[1].channels = copy(
        cellarray(["TVnr_9284_gNB_FAPI_s0.h5", "TVnr_0367_gNB_FAPI_s7.h5"])
    )
    LP.SCHED[29].config[1].channels = copy(
        cellarray(["TVnr_9284_gNB_FAPI_s0.h5", "TVnr_0368_gNB_FAPI_s8.h5"])
    )
    LP.SCHED[30].config[1].channels = copy(
        cellarray(["TVnr_9284_gNB_FAPI_s0.h5", "TVnr_0369_gNB_FAPI_s9.h5"])
    )
    LP.SCHED[31].config[1].channels = copy(
        cellarray(["TVnr_9284_gNB_FAPI_s0.h5", "TVnr_0370_gNB_FAPI_s10.h5"])
    )
    LP.SCHED[32].config[1].channels = copy(
        cellarray(["TVnr_9284_gNB_FAPI_s0.h5", "TVnr_0371_gNB_FAPI_s11.h5"])
    )
    LP.SCHED[33].config[1].channels = copy(cellarray(["TVnr_0372_gNB_FAPI_s12.h5"]))
    LP.SCHED[34].config[1].channels = copy(cellarray(["TVnr_9829_gNB_FAPI_s0.h5"]))
    LP.SCHED[35].config[1].channels = copy(
        cellarray(["TVnr_9831_gNB_FAPI_s0.h5", "TVnr_0774_gNB_FAPI_s14.h5"])
    )
    LP.SCHED[36].config[1].channels = copy(
        cellarray(["TVnr_9284_gNB_FAPI_s0.h5", "TVnr_0775_gNB_FAPI_s15.h5"])
    )
    LP.SCHED[37].config[1].channels = copy(
        cellarray(["TVnr_9284_gNB_FAPI_s0.h5", "TVnr_0376_gNB_FAPI_s16.h5"])
    )
    LP.SCHED[38].config[1].channels = copy(
        cellarray(["TVnr_9284_gNB_FAPI_s0.h5", "TVnr_0377_gNB_FAPI_s17.h5"])
    )
    LP.SCHED[39].config[1].channels = copy(
        cellarray(["TVnr_9284_gNB_FAPI_s0.h5", "TVnr_0378_gNB_FAPI_s18.h5"])
    )
    LP.SCHED[40].config[1].channels = copy(cellarray(["TVnr_0379_gNB_FAPI_s19.h5"]))
    return LP


@function
def case_610(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 2525-2552
    nCell = 1
    LP = struct()
    nSlot = 40
    LP.Cell_Configs = copy(cellarray(["TVnr_0380_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_0785_gNB_FAPI_s5.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_0783_gNB_FAPI_s3.h5"]))
    LP.SCHED[21].config[1].channels = copy(cellarray(["TVnr_9286_gNB_FAPI_s0.h5","TVnr_0380_gNB_FAPI_s0.h5"]))
    LP.SCHED[22].config[1].channels = copy(cellarray(["TVnr_9286_gNB_FAPI_s0.h5","TVnr_0381_gNB_FAPI_s1.h5"]))
    LP.SCHED[23].config[1].channels = copy(cellarray(["TVnr_0382_gNB_FAPI_s2.h5"]))
    LP.SCHED[24].config[1].channels = copy(cellarray(["TVnr_9285_gNB_FAPI_s0.h5"]))
    LP.SCHED[25].config[1].channels = copy(
        cellarray(["TVnr_9833_gNB_FAPI_s0.h5", "TVnr_0784_gNB_FAPI_s4.h5"])
    )
    LP.SCHED[26].config[1].channels = copy(
        cellarray(["TVnr_9286_gNB_FAPI_s0.h5", "TVnr_0785_gNB_FAPI_s5.h5"])
    )
    LP.SCHED[27].config[1].channels = copy(
        cellarray(["TVnr_9286_gNB_FAPI_s0.h5", "TVnr_0386_gNB_FAPI_s6.h5"])
    )
    LP.SCHED[28].config[1].channels = copy(
        cellarray(["TVnr_9286_gNB_FAPI_s0.h5", "TVnr_0387_gNB_FAPI_s7.h5"])
    )
    LP.SCHED[29].config[1].channels = copy(
        cellarray(["TVnr_9286_gNB_FAPI_s0.h5", "TVnr_0388_gNB_FAPI_s8.h5"])
    )
    LP.SCHED[30].config[1].channels = copy(
        cellarray(["TVnr_9286_gNB_FAPI_s0.h5", "TVnr_0389_gNB_FAPI_s9.h5"])
    )
    LP.SCHED[31].config[1].channels = copy(
        cellarray(["TVnr_9286_gNB_FAPI_s0.h5", "TVnr_0390_gNB_FAPI_s10.h5"])
    )
    LP.SCHED[32].config[1].channels = copy(
        cellarray(["TVnr_9286_gNB_FAPI_s0.h5", "TVnr_0391_gNB_FAPI_s11.h5"])
    )
    LP.SCHED[33].config[1].channels = copy(cellarray(["TVnr_0392_gNB_FAPI_s12.h5"]))
    LP.SCHED[34].config[1].channels = copy(cellarray(["TVnr_9835_gNB_FAPI_s0.h5"]))
    LP.SCHED[35].config[1].channels = copy(
        cellarray(["TVnr_9837_gNB_FAPI_s0.h5", "TVnr_0794_gNB_FAPI_s14.h5"])
    )
    LP.SCHED[36].config[1].channels = copy(
        cellarray(["TVnr_9286_gNB_FAPI_s0.h5", "TVnr_0795_gNB_FAPI_s15.h5"])
    )
    LP.SCHED[37].config[1].channels = copy(
        cellarray(["TVnr_9286_gNB_FAPI_s0.h5", "TVnr_0396_gNB_FAPI_s16.h5"])
    )
    LP.SCHED[38].config[1].channels = copy(
        cellarray(["TVnr_9286_gNB_FAPI_s0.h5", "TVnr_0397_gNB_FAPI_s17.h5"])
    )
    LP.SCHED[39].config[1].channels = copy(
        cellarray(["TVnr_9286_gNB_FAPI_s0.h5", "TVnr_0398_gNB_FAPI_s18.h5"])
    )
    LP.SCHED[40].config[1].channels = copy(cellarray(["TVnr_0399_gNB_FAPI_s19.h5"]))
    return LP


@function
def case_611(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 2554-2581
    nCell = 1
    LP = struct()
    nSlot = 40
    LP.Cell_Configs = copy(cellarray(["TVnr_0400_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_0805_gNB_FAPI_s5.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_0803_gNB_FAPI_s3.h5"]))
    LP.SCHED[21].config[1].channels = copy(cellarray(["TVnr_9288_gNB_FAPI_s0.h5","TVnr_0400_gNB_FAPI_s0.h5"]))
    LP.SCHED[22].config[1].channels = copy(cellarray(["TVnr_9288_gNB_FAPI_s0.h5","TVnr_0401_gNB_FAPI_s1.h5"]))
    LP.SCHED[23].config[1].channels = copy(cellarray(["TVnr_0402_gNB_FAPI_s2.h5"]))
    LP.SCHED[24].config[1].channels = copy(cellarray(["TVnr_9287_gNB_FAPI_s0.h5"]))
    LP.SCHED[25].config[1].channels = copy(
        cellarray(["TVnr_9839_gNB_FAPI_s0.h5", "TVnr_0804_gNB_FAPI_s4.h5"])
    )
    LP.SCHED[26].config[1].channels = copy(
        cellarray(["TVnr_9288_gNB_FAPI_s0.h5", "TVnr_0805_gNB_FAPI_s5.h5"])
    )
    LP.SCHED[27].config[1].channels = copy(
        cellarray(["TVnr_9288_gNB_FAPI_s0.h5", "TVnr_0406_gNB_FAPI_s6.h5"])
    )
    LP.SCHED[28].config[1].channels = copy(
        cellarray(["TVnr_9288_gNB_FAPI_s0.h5", "TVnr_0407_gNB_FAPI_s7.h5"])
    )
    LP.SCHED[29].config[1].channels = copy(
        cellarray(["TVnr_9288_gNB_FAPI_s0.h5", "TVnr_0408_gNB_FAPI_s8.h5"])
    )
    LP.SCHED[30].config[1].channels = copy(
        cellarray(["TVnr_9288_gNB_FAPI_s0.h5", "TVnr_0409_gNB_FAPI_s9.h5"])
    )
    LP.SCHED[31].config[1].channels = copy(
        cellarray(["TVnr_9288_gNB_FAPI_s0.h5", "TVnr_0410_gNB_FAPI_s10.h5"])
    )
    LP.SCHED[32].config[1].channels = copy(
        cellarray(["TVnr_9288_gNB_FAPI_s0.h5", "TVnr_0411_gNB_FAPI_s11.h5"])
    )
    LP.SCHED[33].config[1].channels = copy(cellarray(["TVnr_0412_gNB_FAPI_s12.h5"]))
    LP.SCHED[34].config[1].channels = copy(cellarray(["TVnr_9841_gNB_FAPI_s0.h5"]))
    LP.SCHED[35].config[1].channels = copy(
        cellarray(["TVnr_9843_gNB_FAPI_s0.h5", "TVnr_0814_gNB_FAPI_s14.h5"])
    )
    LP.SCHED[36].config[1].channels = copy(
        cellarray(["TVnr_9288_gNB_FAPI_s0.h5", "TVnr_0815_gNB_FAPI_s15.h5"])
    )
    LP.SCHED[37].config[1].channels = copy(
        cellarray(["TVnr_9288_gNB_FAPI_s0.h5", "TVnr_0416_gNB_FAPI_s16.h5"])
    )
    LP.SCHED[38].config[1].channels = copy(
        cellarray(["TVnr_9288_gNB_FAPI_s0.h5", "TVnr_0417_gNB_FAPI_s17.h5"])
    )
    LP.SCHED[39].config[1].channels = copy(
        cellarray(["TVnr_9288_gNB_FAPI_s0.h5", "TVnr_0418_gNB_FAPI_s18.h5"])
    )
    LP.SCHED[40].config[1].channels = copy(cellarray(["TVnr_0419_gNB_FAPI_s19.h5"]))
    return LP


@function
def case_612(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 2583-2611
    nCell = 1
    LP = struct()
    nSlot = 40
    LP.Cell_Configs = copy(cellarray(["TVnr_0420_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_0825_gNB_FAPI_s5.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_0823_gNB_FAPI_s3.h5"]))
    LP.SCHED[21].config[1].channels = copy(cellarray(["TVnr_0420_gNB_FAPI_s0.h5"]))
    LP.SCHED[22].config[1].channels = copy(cellarray(["TVnr_9290_gNB_FAPI_s0.h5","TVnr_0421_gNB_FAPI_s1.h5"]))
    LP.SCHED[23].config[1].channels = copy(cellarray(["TVnr_0422_gNB_FAPI_s2.h5"]))

    LP.SCHED[24].config[1].channels = copy(cellarray([]))
    LP.SCHED[25].config[1].channels = copy(cellarray(["TVnr_0824_gNB_FAPI_s4.h5"]))
    LP.SCHED[26].config[1].channels = copy(cellarray(["TVnr_9290_gNB_FAPI_s0.h5","TVnr_0825_gNB_FAPI_s5.h5"]))
    LP.SCHED[27].config[1].channels = copy(cellarray(["TVnr_9290_gNB_FAPI_s0.h5","TVnr_0426_gNB_FAPI_s6.h5"]))
    LP.SCHED[28].config[1].channels = copy(cellarray(["TVnr_9290_gNB_FAPI_s0.h5","TVnr_0427_gNB_FAPI_s7.h5"]))
    LP.SCHED[29].config[1].channels = copy(cellarray(["TVnr_9290_gNB_FAPI_s0.h5","TVnr_0428_gNB_FAPI_s8.h5"]))
    LP.SCHED[30].config[1].channels = copy(cellarray(["TVnr_9290_gNB_FAPI_s0.h5","TVnr_0429_gNB_FAPI_s9.h5"]))
    LP.SCHED[31].config[1].channels = copy(cellarray(["TVnr_9290_gNB_FAPI_s0.h5","TVnr_0430_gNB_FAPI_s10.h5"]))
    LP.SCHED[32].config[1].channels = copy(cellarray(["TVnr_9290_gNB_FAPI_s0.h5","TVnr_0431_gNB_FAPI_s11.h5"]))
    LP.SCHED[33].config[1].channels = copy(cellarray(["TVnr_0432_gNB_FAPI_s12.h5"]))

    LP.SCHED[34].config[1].channels = copy(cellarray([]))
    LP.SCHED[35].config[1].channels = copy(cellarray(["TVnr_0834_gNB_FAPI_s14.h5"]))
    LP.SCHED[36].config[1].channels = copy(cellarray(["TVnr_9290_gNB_FAPI_s0.h5","TVnr_0835_gNB_FAPI_s15.h5"]))
    LP.SCHED[37].config[1].channels = copy(cellarray(["TVnr_9290_gNB_FAPI_s0.h5","TVnr_0436_gNB_FAPI_s16.h5"]))
    LP.SCHED[38].config[1].channels = copy(cellarray(["TVnr_9290_gNB_FAPI_s0.h5","TVnr_0437_gNB_FAPI_s17.h5"]))
    LP.SCHED[39].config[1].channels = copy(cellarray(["TVnr_9290_gNB_FAPI_s0.h5","TVnr_0438_gNB_FAPI_s18.h5"]))
    LP.SCHED[40].config[1].channels = copy(cellarray(["TVnr_0439_gNB_FAPI_s19.h5"]))
    return LP


@function
def case_613(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 2613-2615
    params.data_TV = copy("TVnr_0297_gNB_FAPI_s0.h5")
    params.bfw_TV = copy("TVnr_9248_gNB_FAPI_s0.h5")
    LP = populateLPhelper2Slot(params)
    return LP


@function
def case_614(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 2617-2619
    params.data_TV = copy("TVnr_0298_gNB_FAPI_s0.h5")
    params.bfw_TV = copy("TVnr_9248_gNB_FAPI_s0.h5")
    LP = populateLPhelper2Slot(params)
    return LP


@function
def case_615(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 2621-2623
    params.data_TV = copy("TVnr_0299_gNB_FAPI_s0.h5")
    params.bfw_TV = copy("TVnr_9248_gNB_FAPI_s0.h5")
    LP = populateLPhelper2Slot(params)
    return LP


@function
def case_616(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    params = struct()
    # Original source lines 2625-2627
    params.data_TV = copy("TVnr_0296_gNB_FAPI_s0.h5")
    params.bfw_TV = copy("TVnr_9296_gNB_FAPI_s0.h5")
    LP = populateLPhelper2Slot(params)
    return LP


@function
def case_617(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 2629-2657
    nCell = 1
    LP = struct()
    nSlot = 40
    LP.Cell_Configs = copy(cellarray(["TVnr_0440_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_0845_gNB_FAPI_s5.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_0843_gNB_FAPI_s3.h5"]))
    LP.SCHED[21].config[1].channels = copy(cellarray(["TVnr_0440_gNB_FAPI_s0.h5"]))
    LP.SCHED[22].config[1].channels = copy(cellarray(["TVnr_9342_gNB_FAPI_s0.h5","TVnr_0441_gNB_FAPI_s1.h5"]))
    LP.SCHED[23].config[1].channels = copy(cellarray(["TVnr_0442_gNB_FAPI_s2.h5"]))

    LP.SCHED[24].config[1].channels = copy(cellarray([]))
    LP.SCHED[25].config[1].channels = copy(cellarray(["TVnr_0844_gNB_FAPI_s4.h5"]))
    LP.SCHED[26].config[1].channels = copy(cellarray(["TVnr_9342_gNB_FAPI_s0.h5","TVnr_0845_gNB_FAPI_s5.h5"]))
    LP.SCHED[27].config[1].channels = copy(cellarray(["TVnr_9342_gNB_FAPI_s0.h5","TVnr_0446_gNB_FAPI_s6.h5"]))
    LP.SCHED[28].config[1].channels = copy(cellarray(["TVnr_9342_gNB_FAPI_s0.h5","TVnr_0447_gNB_FAPI_s7.h5"]))
    LP.SCHED[29].config[1].channels = copy(cellarray(["TVnr_9342_gNB_FAPI_s0.h5","TVnr_0448_gNB_FAPI_s8.h5"]))
    LP.SCHED[30].config[1].channels = copy(cellarray(["TVnr_9342_gNB_FAPI_s0.h5","TVnr_0449_gNB_FAPI_s9.h5"]))
    LP.SCHED[31].config[1].channels = copy(cellarray(["TVnr_9342_gNB_FAPI_s0.h5","TVnr_0450_gNB_FAPI_s10.h5"]))
    LP.SCHED[32].config[1].channels = copy(cellarray(["TVnr_9342_gNB_FAPI_s0.h5","TVnr_0451_gNB_FAPI_s11.h5"]))
    LP.SCHED[33].config[1].channels = copy(cellarray(["TVnr_0452_gNB_FAPI_s12.h5"]))

    LP.SCHED[34].config[1].channels = copy(cellarray([]))
    LP.SCHED[35].config[1].channels = copy(cellarray(["TVnr_0854_gNB_FAPI_s14.h5"]))
    LP.SCHED[36].config[1].channels = copy(cellarray(["TVnr_9342_gNB_FAPI_s0.h5","TVnr_0855_gNB_FAPI_s15.h5"]))
    LP.SCHED[37].config[1].channels = copy(cellarray(["TVnr_9342_gNB_FAPI_s0.h5","TVnr_0456_gNB_FAPI_s16.h5"]))
    LP.SCHED[38].config[1].channels = copy(cellarray(["TVnr_9342_gNB_FAPI_s0.h5","TVnr_0457_gNB_FAPI_s17.h5"]))
    LP.SCHED[39].config[1].channels = copy(cellarray(["TVnr_9342_gNB_FAPI_s0.h5","TVnr_0458_gNB_FAPI_s18.h5"]))
    LP.SCHED[40].config[1].channels = copy(cellarray(["TVnr_0459_gNB_FAPI_s19.h5"]))
    return LP


@function
def case_618(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 2659-2687
    nCell = 1
    LP = struct()
    nSlot = 40
    LP.Cell_Configs = copy(cellarray(["TVnr_0460_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_0825_gNB_FAPI_s5.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_0823_gNB_FAPI_s3.h5"]))
    LP.SCHED[21].config[1].channels = copy(cellarray(["TVnr_0460_gNB_FAPI_s0.h5"]))

    LP.SCHED[22].config[1].channels = copy(cellarray(["TVnr_9290_gNB_FAPI_s0.h5","TVnr_0461_gNB_FAPI_s1.h5"]))

    LP.SCHED[23].config[1].channels = copy(cellarray(["TVnr_0422_gNB_FAPI_s2.h5"]))

    LP.SCHED[24].config[1].channels = copy(cellarray([]))
    LP.SCHED[25].config[1].channels = copy(cellarray(["TVnr_0824_gNB_FAPI_s4.h5"]))
    LP.SCHED[26].config[1].channels = copy(cellarray(["TVnr_9290_gNB_FAPI_s0.h5","TVnr_0825_gNB_FAPI_s5.h5"]))
    LP.SCHED[27].config[1].channels = copy(cellarray(["TVnr_9290_gNB_FAPI_s0.h5","TVnr_0426_gNB_FAPI_s6.h5"]))
    LP.SCHED[28].config[1].channels = copy(cellarray(["TVnr_9290_gNB_FAPI_s0.h5","TVnr_0427_gNB_FAPI_s7.h5"]))
    LP.SCHED[29].config[1].channels = copy(cellarray(["TVnr_9290_gNB_FAPI_s0.h5","TVnr_0428_gNB_FAPI_s8.h5"]))
    LP.SCHED[30].config[1].channels = copy(cellarray(["TVnr_9290_gNB_FAPI_s0.h5","TVnr_0429_gNB_FAPI_s9.h5"]))
    LP.SCHED[31].config[1].channels = copy(cellarray(["TVnr_9290_gNB_FAPI_s0.h5","TVnr_0430_gNB_FAPI_s10.h5"]))
    LP.SCHED[32].config[1].channels = copy(cellarray(["TVnr_9290_gNB_FAPI_s0.h5","TVnr_0431_gNB_FAPI_s11.h5"]))
    LP.SCHED[33].config[1].channels = copy(cellarray(["TVnr_0432_gNB_FAPI_s12.h5"]))

    LP.SCHED[34].config[1].channels = copy(cellarray([]))
    LP.SCHED[35].config[1].channels = copy(cellarray(["TVnr_0834_gNB_FAPI_s14.h5"]))
    LP.SCHED[36].config[1].channels = copy(cellarray(["TVnr_9290_gNB_FAPI_s0.h5","TVnr_0835_gNB_FAPI_s15.h5"]))
    LP.SCHED[37].config[1].channels = copy(cellarray(["TVnr_9290_gNB_FAPI_s0.h5","TVnr_0436_gNB_FAPI_s16.h5"]))
    LP.SCHED[38].config[1].channels = copy(cellarray(["TVnr_9290_gNB_FAPI_s0.h5","TVnr_0437_gNB_FAPI_s17.h5"]))
    LP.SCHED[39].config[1].channels = copy(cellarray(["TVnr_9290_gNB_FAPI_s0.h5","TVnr_0438_gNB_FAPI_s18.h5"]))
    LP.SCHED[40].config[1].channels = copy(cellarray(["TVnr_0439_gNB_FAPI_s19.h5"]))
    return LP


@function
def case_619(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 2689-2720
    nCell = 1
    LP = struct()
    nSlot = 40
    LP.Cell_Configs = copy(cellarray(["TVnr_0420_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_0825_gNB_FAPI_s5.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_0863_gNB_FAPI_s3.h5"]))
    LP.SCHED[21].config[1].channels = copy(cellarray(["TVnr_0420_gNB_FAPI_s0.h5"]))
    LP.SCHED[22].config[1].channels = copy(cellarray(["TVnr_9346_gNB_FAPI_s0.h5","TVnr_0421_gNB_FAPI_s1.h5"]))
    LP.SCHED[23].config[1].channels = copy(cellarray(["TVnr_0422_gNB_FAPI_s2.h5"]))

    LP.SCHED[24].config[1].channels = copy(cellarray([]))
    LP.SCHED[25].config[1].channels = copy(cellarray(["TVnr_0824_gNB_FAPI_s4.h5"]))
    LP.SCHED[26].config[1].channels = copy(cellarray(["TVnr_9346_gNB_FAPI_s0.h5","TVnr_0825_gNB_FAPI_s5.h5"]))
    LP.SCHED[27].config[1].channels = copy(cellarray(["TVnr_9346_gNB_FAPI_s0.h5","TVnr_0426_gNB_FAPI_s6.h5"]))
    LP.SCHED[28].config[1].channels = copy(cellarray(["TVnr_9346_gNB_FAPI_s0.h5","TVnr_0427_gNB_FAPI_s7.h5"]))
    LP.SCHED[29].config[1].channels = copy(cellarray(["TVnr_9346_gNB_FAPI_s0.h5","TVnr_0428_gNB_FAPI_s8.h5"]))
    LP.SCHED[30].config[1].channels = copy(cellarray(["TVnr_9346_gNB_FAPI_s0.h5","TVnr_0429_gNB_FAPI_s9.h5"]))
    LP.SCHED[31].config[1].channels = copy(cellarray(["TVnr_9346_gNB_FAPI_s0.h5","TVnr_0430_gNB_FAPI_s10.h5"]))
    LP.SCHED[32].config[1].channels = copy(cellarray(["TVnr_9346_gNB_FAPI_s0.h5","TVnr_0431_gNB_FAPI_s11.h5"]))
    LP.SCHED[33].config[1].channels = copy(cellarray(["TVnr_0432_gNB_FAPI_s12.h5"]))

    LP.SCHED[34].config[1].channels = copy(cellarray([]))
    LP.SCHED[35].config[1].channels = copy(cellarray(["TVnr_0834_gNB_FAPI_s14.h5"]))
    LP.SCHED[36].config[1].channels = copy(cellarray(["TVnr_9346_gNB_FAPI_s0.h5","TVnr_0835_gNB_FAPI_s15.h5"]))
    LP.SCHED[37].config[1].channels = copy(cellarray(["TVnr_9346_gNB_FAPI_s0.h5","TVnr_0436_gNB_FAPI_s16.h5"]))
    LP.SCHED[38].config[1].channels = copy(cellarray(["TVnr_9346_gNB_FAPI_s0.h5","TVnr_0437_gNB_FAPI_s17.h5"]))
    LP.SCHED[39].config[1].channels = copy(cellarray(["TVnr_9346_gNB_FAPI_s0.h5","TVnr_0438_gNB_FAPI_s18.h5"]))
    LP.SCHED[40].config[1].channels = copy(cellarray(["TVnr_0439_gNB_FAPI_s19.h5"]))

    return LP


@function
def case_620(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 2722-2748
    nCell = 1
    LP = struct()
    nSlot = 40
    LP.Cell_Configs = copy(cellarray(["TVnr_DLMIX_20200_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_ULMIX_21205_gNB_FAPI_s5.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_ULMIX_21203_gNB_FAPI_s3.h5"]))
    LP.SCHED[21].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20200_gNB_FAPI_s0.h5"]))
    LP.SCHED[22].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20201_gNB_FAPI_s1.h5"]))
    LP.SCHED[23].config[1].channels = copy(cellarray(["TVnr_DLMIX_20202_gNB_FAPI_s2.h5"]))
    LP.SCHED[24].config[1].channels = copy(cellarray(["TVnr_9309_gNB_FAPI_s0.h5"]))
    LP.SCHED[25].config[1].channels = copy(cellarray(["TVnr_9309_gNB_FAPI_s0.h5","TVnr_ULMIX_21404_gNB_FAPI_s4.h5"]))
    LP.SCHED[26].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_ULMIX_21205_gNB_FAPI_s5.h5"]))
    LP.SCHED[27].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20206_gNB_FAPI_s6.h5"]))
    LP.SCHED[28].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20207_gNB_FAPI_s7.h5"]))
    LP.SCHED[29].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20208_gNB_FAPI_s8.h5"]))
    LP.SCHED[30].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20209_gNB_FAPI_s9.h5"]))
    LP.SCHED[31].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20210_gNB_FAPI_s10.h5"]))
    LP.SCHED[32].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20211_gNB_FAPI_s11.h5"]))
    LP.SCHED[33].config[1].channels = copy(cellarray(["TVnr_DLMIX_20212_gNB_FAPI_s12.h5"]))
    LP.SCHED[34].config[1].channels = copy(cellarray(["TVnr_9309_gNB_FAPI_s0.h5"]))
    LP.SCHED[35].config[1].channels = copy(cellarray(["TVnr_9309_gNB_FAPI_s0.h5","TVnr_ULMIX_21414_gNB_FAPI_s14.h5"]))
    LP.SCHED[36].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_ULMIX_21215_gNB_FAPI_s15.h5"]))
    LP.SCHED[37].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20216_gNB_FAPI_s16.h5"]))
    LP.SCHED[38].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20217_gNB_FAPI_s17.h5"]))
    LP.SCHED[39].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20218_gNB_FAPI_s18.h5"]))
    LP.SCHED[40].config[1].channels = copy(cellarray(["TVnr_DLMIX_20219_gNB_FAPI_s19.h5"]))
    return LP


@function
def case_621(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 2750-2776
    nCell = 1
    LP = struct()
    nSlot = 40
    LP.Cell_Configs = copy(cellarray(["TVnr_DLMIX_20200_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_ULMIX_21205_gNB_FAPI_s5.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_ULMIX_21203_gNB_FAPI_s3.h5"]))
    LP.SCHED[21].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20200_gNB_FAPI_s0.h5"]))
    LP.SCHED[22].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20201_gNB_FAPI_s1.h5"]))
    LP.SCHED[23].config[1].channels = copy(cellarray(["TVnr_DLMIX_20202_gNB_FAPI_s2.h5"]))
    LP.SCHED[24].config[1].channels = copy(cellarray(["TVnr_9309_gNB_FAPI_s0.h5"]))
    LP.SCHED[25].config[1].channels = copy(cellarray(["TVnr_9309_gNB_FAPI_s0.h5","TVnr_ULMIX_21204_gNB_FAPI_s4.h5"]))
    LP.SCHED[26].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_ULMIX_21405_gNB_FAPI_s5.h5"]))
    LP.SCHED[27].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20206_gNB_FAPI_s6.h5"]))
    LP.SCHED[28].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20207_gNB_FAPI_s7.h5"]))
    LP.SCHED[29].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20208_gNB_FAPI_s8.h5"]))
    LP.SCHED[30].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20209_gNB_FAPI_s9.h5"]))
    LP.SCHED[31].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20210_gNB_FAPI_s10.h5"]))
    LP.SCHED[32].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20211_gNB_FAPI_s11.h5"]))
    LP.SCHED[33].config[1].channels = copy(cellarray(["TVnr_DLMIX_20212_gNB_FAPI_s12.h5"]))
    LP.SCHED[34].config[1].channels = copy(cellarray(["TVnr_9309_gNB_FAPI_s0.h5"]))
    LP.SCHED[35].config[1].channels = copy(cellarray(["TVnr_9309_gNB_FAPI_s0.h5","TVnr_ULMIX_21214_gNB_FAPI_s14.h5"]))
    LP.SCHED[36].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_ULMIX_21415_gNB_FAPI_s15.h5"]))
    LP.SCHED[37].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20216_gNB_FAPI_s16.h5"]))
    LP.SCHED[38].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20217_gNB_FAPI_s17.h5"]))
    LP.SCHED[39].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20218_gNB_FAPI_s18.h5"]))
    LP.SCHED[40].config[1].channels = copy(cellarray(["TVnr_DLMIX_20219_gNB_FAPI_s19.h5"]))
    return LP


@function
def case_622(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 2778-2805
    nCell = 1
    LP = struct()
    nSlot = 40
    LP.Cell_Configs = copy(cellarray(["TVnr_DLMIX_20200_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_ULMIX_21205_gNB_FAPI_s5.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_ULMIX_21203_gNB_FAPI_s3.h5"]))
    LP.SCHED[21].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20200_gNB_FAPI_s0.h5"]))
    LP.SCHED[22].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20201_gNB_FAPI_s1.h5"]))
    LP.SCHED[23].config[1].channels = copy(cellarray(["TVnr_DLMIX_20202_gNB_FAPI_s2.h5"]))
    LP.SCHED[24].config[1].channels = copy(cellarray(["TVnr_9309_gNB_FAPI_s0.h5"]))
    LP.SCHED[25].config[1].channels = copy(cellarray(["TVnr_9309_gNB_FAPI_s0.h5","TVnr_ULMIX_21404_gNB_FAPI_s4.h5"]))
    LP.SCHED[26].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_ULMIX_21405_gNB_FAPI_s5.h5"]))
    LP.SCHED[27].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20206_gNB_FAPI_s6.h5"]))
    LP.SCHED[28].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20207_gNB_FAPI_s7.h5"]))
    LP.SCHED[29].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20208_gNB_FAPI_s8.h5"]))
    LP.SCHED[30].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20209_gNB_FAPI_s9.h5"]))
    LP.SCHED[31].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20210_gNB_FAPI_s10.h5"]))
    LP.SCHED[32].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20211_gNB_FAPI_s11.h5"]))
    LP.SCHED[33].config[1].channels = copy(cellarray(["TVnr_DLMIX_20212_gNB_FAPI_s12.h5"]))
    LP.SCHED[34].config[1].channels = copy(cellarray(["TVnr_9309_gNB_FAPI_s0.h5"]))
    LP.SCHED[35].config[1].channels = copy(cellarray(["TVnr_9309_gNB_FAPI_s0.h5","TVnr_ULMIX_21414_gNB_FAPI_s14.h5"]))
    LP.SCHED[36].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_ULMIX_21415_gNB_FAPI_s15.h5"]))
    LP.SCHED[37].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20216_gNB_FAPI_s16.h5"]))
    LP.SCHED[38].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20217_gNB_FAPI_s17.h5"]))
    LP.SCHED[39].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20218_gNB_FAPI_s18.h5"]))
    LP.SCHED[40].config[1].channels = copy(cellarray(["TVnr_DLMIX_20219_gNB_FAPI_s19.h5"]))
    return LP


@function
def case_623(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 2807-2853
    nCell = 1
    LP = struct()
    nSlot = 40
    LP.Cell_Configs = copy(cellarray(["TVnr_DLMIX_20520_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_ULMIX_21485_gNB_FAPI_s5.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20520_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20521_gNB_FAPI_s1.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20542_gNB_FAPI_s2.h5"]))
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_DLMIX_20543_gNB_FAPI_s3.h5","TVnr_0823_gNB_FAPI_s3.h5"]))
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_ULMIX_21484_gNB_FAPI_s4.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_ULMIX_21485_gNB_FAPI_s5.h5"]))
    LP.SCHED[7].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20546_gNB_FAPI_s6.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20547_gNB_FAPI_s7.h5"]))
    LP.SCHED[9].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20548_gNB_FAPI_s8.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20549_gNB_FAPI_s9.h5"]))
    LP.SCHED[11].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20550_gNB_FAPI_s10.h5"]))
    LP.SCHED[12].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20551_gNB_FAPI_s11.h5"]))
    LP.SCHED[13].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20552_gNB_FAPI_s12.h5"]))
    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_DLMIX_20553_gNB_FAPI_s13.h5","TVnr_0833_gNB_FAPI_s13.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_ULMIX_21494_gNB_FAPI_s14.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_ULMIX_21495_gNB_FAPI_s15.h5"]))
    LP.SCHED[17].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20556_gNB_FAPI_s16.h5"]))
    LP.SCHED[18].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20557_gNB_FAPI_s17.h5"]))
    LP.SCHED[19].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20558_gNB_FAPI_s18.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20559_gNB_FAPI_s19.h5"]))
    LP.SCHED[21].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20540_gNB_FAPI_s0.h5"]))
    LP.SCHED[22].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20541_gNB_FAPI_s1.h5"]))
    LP.SCHED[23].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20542_gNB_FAPI_s2.h5"]))
    LP.SCHED[24].config[1].channels = copy(cellarray(["TVnr_DLMIX_20543_gNB_FAPI_s3.h5","TVnr_ULMIX_21503_gNB_FAPI_s3.h5"]))
    LP.SCHED[25].config[1].channels = copy(cellarray(["TVnr_ULMIX_21484_gNB_FAPI_s4.h5"]))
    LP.SCHED[26].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_ULMIX_21485_gNB_FAPI_s5.h5"]))
    LP.SCHED[27].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20546_gNB_FAPI_s6.h5"]))
    LP.SCHED[28].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20547_gNB_FAPI_s7.h5"]))
    LP.SCHED[29].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20548_gNB_FAPI_s8.h5"]))
    LP.SCHED[30].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20549_gNB_FAPI_s9.h5"]))
    LP.SCHED[31].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20550_gNB_FAPI_s10.h5"]))
    LP.SCHED[32].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20551_gNB_FAPI_s11.h5"]))
    LP.SCHED[33].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20552_gNB_FAPI_s12.h5"]))
    LP.SCHED[34].config[1].channels = copy(cellarray(["TVnr_DLMIX_20553_gNB_FAPI_s13.h5","TVnr_ULMIX_21513_gNB_FAPI_s13.h5"]))
    LP.SCHED[35].config[1].channels = copy(cellarray(["TVnr_ULMIX_21494_gNB_FAPI_s14.h5"]))
    LP.SCHED[36].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_ULMIX_21495_gNB_FAPI_s15.h5"]))
    LP.SCHED[37].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20556_gNB_FAPI_s16.h5"]))
    LP.SCHED[38].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20557_gNB_FAPI_s17.h5"]))
    LP.SCHED[39].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20558_gNB_FAPI_s18.h5"]))
    LP.SCHED[40].config[1].channels = copy(cellarray(["TVnr_9354_gNB_FAPI_s0.h5","TVnr_DLMIX_20559_gNB_FAPI_s19.h5"]))
    return LP


@function
def case_624(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 2855-2902
    nCell = 1
    LP = struct()
    nSlot = 40
    LP.Cell_Configs = copy(cellarray(["TVnr_DLMIX_20560_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_ULMIX_21525_gNB_FAPI_s5.h5"]))
    LP.config_static_harq_proc_id = copy(1)

    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_9364_gNB_FAPI_s0.h5","TVnr_DLMIX_20560_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_9364_gNB_FAPI_s0.h5","TVnr_DLMIX_20561_gNB_FAPI_s1.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20562_gNB_FAPI_s2.h5"]))
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_9357_gNB_FAPI_s0.h5","TVnr_DLMIX_20563_gNB_FAPI_s3.h5","TVnr_ULMIX_21523_gNB_FAPI_s3.h5"]))
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_9355_gNB_FAPI_s0.h5","TVnr_ULMIX_21524_gNB_FAPI_s4.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_ULMIX_21525_gNB_FAPI_s5.h5"]))
    LP.SCHED[7].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20566_gNB_FAPI_s6.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20567_gNB_FAPI_s7.h5"]))
    LP.SCHED[9].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20568_gNB_FAPI_s8.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20569_gNB_FAPI_s9.h5"]))
    LP.SCHED[11].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20570_gNB_FAPI_s10.h5"]))
    LP.SCHED[12].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20571_gNB_FAPI_s11.h5"]))
    LP.SCHED[13].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20572_gNB_FAPI_s12.h5"]))
    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_9357_gNB_FAPI_s0.h5","TVnr_DLMIX_20573_gNB_FAPI_s13.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_9355_gNB_FAPI_s0.h5","TVnr_ULMIX_21534_gNB_FAPI_s14.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_ULMIX_21535_gNB_FAPI_s15.h5"]))
    LP.SCHED[17].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20576_gNB_FAPI_s16.h5"]))
    LP.SCHED[18].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20577_gNB_FAPI_s17.h5"]))
    LP.SCHED[19].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20578_gNB_FAPI_s18.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20579_gNB_FAPI_s19.h5"]))
    LP.SCHED[21].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20580_gNB_FAPI_s0.h5"]))
    LP.SCHED[22].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20581_gNB_FAPI_s1.h5"]))
    LP.SCHED[23].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20582_gNB_FAPI_s2.h5"]))
    LP.SCHED[24].config[1].channels = copy(cellarray(["TVnr_9357_gNB_FAPI_s0.h5","TVnr_DLMIX_20583_gNB_FAPI_s3.h5","TVnr_ULMIX_21533_gNB_FAPI_s3.h5"]))
    LP.SCHED[25].config[1].channels = copy(cellarray(["TVnr_9355_gNB_FAPI_s0.h5","TVnr_ULMIX_21524_gNB_FAPI_s4.h5"]))
    LP.SCHED[26].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_ULMIX_21525_gNB_FAPI_s5.h5"]))
    LP.SCHED[27].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20586_gNB_FAPI_s6.h5"]))
    LP.SCHED[28].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20587_gNB_FAPI_s7.h5"]))
    LP.SCHED[29].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20588_gNB_FAPI_s8.h5"]))
    LP.SCHED[30].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20589_gNB_FAPI_s9.h5"]))
    LP.SCHED[31].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20590_gNB_FAPI_s10.h5"]))
    LP.SCHED[32].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20591_gNB_FAPI_s11.h5"]))
    LP.SCHED[33].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20592_gNB_FAPI_s12.h5"]))
    LP.SCHED[34].config[1].channels = copy(cellarray(["TVnr_9357_gNB_FAPI_s0.h5","TVnr_DLMIX_20593_gNB_FAPI_s13.h5"]))
    LP.SCHED[35].config[1].channels = copy(cellarray(["TVnr_9355_gNB_FAPI_s0.h5","TVnr_ULMIX_21534_gNB_FAPI_s14.h5"]))
    LP.SCHED[36].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_ULMIX_21535_gNB_FAPI_s15.h5"]))
    LP.SCHED[37].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20596_gNB_FAPI_s16.h5"]))
    LP.SCHED[38].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20597_gNB_FAPI_s17.h5"]))
    LP.SCHED[39].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20598_gNB_FAPI_s18.h5"]))
    LP.SCHED[40].config[1].channels = copy(cellarray(["TVnr_9364_gNB_FAPI_s0.h5","TVnr_DLMIX_20599_gNB_FAPI_s19.h5"]))
    return LP


@function
def case_625(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 2904-2949
    nCell = 1
    LP = struct()
    nSlot = 40
    LP.Cell_Configs = copy(cellarray(["TVnr_DLMIX_20600_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_ULMIX_21485_gNB_FAPI_s5.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20600_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20601_gNB_FAPI_s1.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20622_gNB_FAPI_s2.h5"]))
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_DLMIX_20623_gNB_FAPI_s3.h5","TVnr_0823_gNB_FAPI_s3.h5"]))
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_ULMIX_21484_gNB_FAPI_s4.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_ULMIX_21485_gNB_FAPI_s5.h5"]))
    LP.SCHED[7].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20626_gNB_FAPI_s6.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20627_gNB_FAPI_s7.h5"]))
    LP.SCHED[9].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20628_gNB_FAPI_s8.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20629_gNB_FAPI_s9.h5"]))
    LP.SCHED[11].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20630_gNB_FAPI_s10.h5"]))
    LP.SCHED[12].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20631_gNB_FAPI_s11.h5"]))
    LP.SCHED[13].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20632_gNB_FAPI_s12.h5"]))
    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_DLMIX_20633_gNB_FAPI_s13.h5","TVnr_0833_gNB_FAPI_s13.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_ULMIX_21494_gNB_FAPI_s14.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_ULMIX_21495_gNB_FAPI_s15.h5"]))
    LP.SCHED[17].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20636_gNB_FAPI_s16.h5"]))
    LP.SCHED[18].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20637_gNB_FAPI_s17.h5"]))
    LP.SCHED[19].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20638_gNB_FAPI_s18.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20639_gNB_FAPI_s19.h5"]))
    LP.SCHED[21].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20620_gNB_FAPI_s0.h5"]))
    LP.SCHED[22].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20621_gNB_FAPI_s1.h5"]))
    LP.SCHED[23].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20622_gNB_FAPI_s2.h5"]))
    LP.SCHED[24].config[1].channels = copy(cellarray(["TVnr_DLMIX_20623_gNB_FAPI_s3.h5","TVnr_ULMIX_21503_gNB_FAPI_s3.h5"]))
    LP.SCHED[25].config[1].channels = copy(cellarray(["TVnr_ULMIX_21484_gNB_FAPI_s4.h5"]))
    LP.SCHED[26].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_ULMIX_21485_gNB_FAPI_s5.h5"]))
    LP.SCHED[27].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20626_gNB_FAPI_s6.h5"]))
    LP.SCHED[28].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20627_gNB_FAPI_s7.h5"]))
    LP.SCHED[29].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20628_gNB_FAPI_s8.h5"]))
    LP.SCHED[30].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20629_gNB_FAPI_s9.h5"]))
    LP.SCHED[31].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20630_gNB_FAPI_s10.h5"]))
    LP.SCHED[32].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20631_gNB_FAPI_s11.h5"]))
    LP.SCHED[33].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20632_gNB_FAPI_s12.h5"]))
    LP.SCHED[34].config[1].channels = copy(cellarray(["TVnr_DLMIX_20633_gNB_FAPI_s13.h5","TVnr_ULMIX_21513_gNB_FAPI_s13.h5"]))
    LP.SCHED[35].config[1].channels = copy(cellarray(["TVnr_ULMIX_21494_gNB_FAPI_s14.h5"]))
    LP.SCHED[36].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_ULMIX_21495_gNB_FAPI_s15.h5"]))
    LP.SCHED[37].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20636_gNB_FAPI_s16.h5"]))
    LP.SCHED[38].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20637_gNB_FAPI_s17.h5"]))
    LP.SCHED[39].config[1].channels = copy(cellarray(["TVnr_9350_gNB_FAPI_s0.h5","TVnr_DLMIX_20638_gNB_FAPI_s18.h5"]))
    LP.SCHED[40].config[1].channels = copy(cellarray(["TVnr_9354_gNB_FAPI_s0.h5","TVnr_DLMIX_20639_gNB_FAPI_s19.h5"]))
    return LP


@function
def case_626(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 2951-2998
    nCell = 1
    LP = struct()
    nSlot = 40
    LP.Cell_Configs = copy(cellarray(["TVnr_DLMIX_20560_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_ULMIX_21565_gNB_FAPI_s5.h5"]))
    LP.config_static_harq_proc_id = copy(1)

    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_9368_gNB_FAPI_s0.h5","TVnr_DLMIX_20560_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_9368_gNB_FAPI_s0.h5","TVnr_DLMIX_20561_gNB_FAPI_s1.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_9366_gNB_FAPI_s0.h5","TVnr_DLMIX_20562_gNB_FAPI_s2.h5"]))
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_9365_gNB_FAPI_s0.h5","TVnr_DLMIX_20563_gNB_FAPI_s3.h5","TVnr_ULMIX_21563_gNB_FAPI_s3.h5"]))
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_9367_gNB_FAPI_s0.h5","TVnr_ULMIX_21564_gNB_FAPI_s4.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_9366_gNB_FAPI_s0.h5","TVnr_ULMIX_21565_gNB_FAPI_s5.h5"]))
    LP.SCHED[7].config[1].channels = copy(cellarray(["TVnr_9366_gNB_FAPI_s0.h5","TVnr_DLMIX_20566_gNB_FAPI_s6.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["TVnr_9366_gNB_FAPI_s0.h5","TVnr_DLMIX_20567_gNB_FAPI_s7.h5"]))
    LP.SCHED[9].config[1].channels = copy(cellarray(["TVnr_9366_gNB_FAPI_s0.h5","TVnr_DLMIX_20568_gNB_FAPI_s8.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_9366_gNB_FAPI_s0.h5","TVnr_DLMIX_20569_gNB_FAPI_s9.h5"]))
    LP.SCHED[11].config[1].channels = copy(cellarray(["TVnr_9366_gNB_FAPI_s0.h5","TVnr_DLMIX_20570_gNB_FAPI_s10.h5"]))
    LP.SCHED[12].config[1].channels = copy(cellarray(["TVnr_9366_gNB_FAPI_s0.h5","TVnr_DLMIX_20571_gNB_FAPI_s11.h5"]))
    LP.SCHED[13].config[1].channels = copy(cellarray(["TVnr_9366_gNB_FAPI_s0.h5","TVnr_DLMIX_20572_gNB_FAPI_s12.h5"]))
    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_9365_gNB_FAPI_s0.h5","TVnr_DLMIX_20573_gNB_FAPI_s13.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_9367_gNB_FAPI_s0.h5","TVnr_ULMIX_21574_gNB_FAPI_s14.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_9366_gNB_FAPI_s0.h5","TVnr_ULMIX_21575_gNB_FAPI_s15.h5"]))
    LP.SCHED[17].config[1].channels = copy(cellarray(["TVnr_9366_gNB_FAPI_s0.h5","TVnr_DLMIX_20576_gNB_FAPI_s16.h5"]))
    LP.SCHED[18].config[1].channels = copy(cellarray(["TVnr_9366_gNB_FAPI_s0.h5","TVnr_DLMIX_20577_gNB_FAPI_s17.h5"]))
    LP.SCHED[19].config[1].channels = copy(cellarray(["TVnr_9366_gNB_FAPI_s0.h5","TVnr_DLMIX_20578_gNB_FAPI_s18.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_9366_gNB_FAPI_s0.h5","TVnr_DLMIX_20579_gNB_FAPI_s19.h5"]))
    LP.SCHED[21].config[1].channels = copy(cellarray(["TVnr_9366_gNB_FAPI_s0.h5","TVnr_DLMIX_20580_gNB_FAPI_s0.h5"]))
    LP.SCHED[22].config[1].channels = copy(cellarray(["TVnr_9366_gNB_FAPI_s0.h5","TVnr_DLMIX_20581_gNB_FAPI_s1.h5"]))
    LP.SCHED[23].config[1].channels = copy(cellarray(["TVnr_9366_gNB_FAPI_s0.h5","TVnr_DLMIX_20582_gNB_FAPI_s2.h5"]))
    LP.SCHED[24].config[1].channels = copy(cellarray(["TVnr_9365_gNB_FAPI_s0.h5","TVnr_DLMIX_20583_gNB_FAPI_s3.h5","TVnr_ULMIX_21573_gNB_FAPI_s3.h5"]))
    LP.SCHED[25].config[1].channels = copy(cellarray(["TVnr_9367_gNB_FAPI_s0.h5","TVnr_ULMIX_21564_gNB_FAPI_s4.h5"]))
    LP.SCHED[26].config[1].channels = copy(cellarray(["TVnr_9366_gNB_FAPI_s0.h5","TVnr_ULMIX_21565_gNB_FAPI_s5.h5"]))
    LP.SCHED[27].config[1].channels = copy(cellarray(["TVnr_9366_gNB_FAPI_s0.h5","TVnr_DLMIX_20586_gNB_FAPI_s6.h5"]))
    LP.SCHED[28].config[1].channels = copy(cellarray(["TVnr_9366_gNB_FAPI_s0.h5","TVnr_DLMIX_20587_gNB_FAPI_s7.h5"]))
    LP.SCHED[29].config[1].channels = copy(cellarray(["TVnr_9366_gNB_FAPI_s0.h5","TVnr_DLMIX_20588_gNB_FAPI_s8.h5"]))
    LP.SCHED[30].config[1].channels = copy(cellarray(["TVnr_9366_gNB_FAPI_s0.h5","TVnr_DLMIX_20589_gNB_FAPI_s9.h5"]))
    LP.SCHED[31].config[1].channels = copy(cellarray(["TVnr_9366_gNB_FAPI_s0.h5","TVnr_DLMIX_20590_gNB_FAPI_s10.h5"]))
    LP.SCHED[32].config[1].channels = copy(cellarray(["TVnr_9366_gNB_FAPI_s0.h5","TVnr_DLMIX_20591_gNB_FAPI_s11.h5"]))
    LP.SCHED[33].config[1].channels = copy(cellarray(["TVnr_9366_gNB_FAPI_s0.h5","TVnr_DLMIX_20592_gNB_FAPI_s12.h5"]))
    LP.SCHED[34].config[1].channels = copy(cellarray(["TVnr_9365_gNB_FAPI_s0.h5","TVnr_DLMIX_20593_gNB_FAPI_s13.h5"]))
    LP.SCHED[35].config[1].channels = copy(cellarray(["TVnr_9367_gNB_FAPI_s0.h5","TVnr_ULMIX_21574_gNB_FAPI_s14.h5"]))
    LP.SCHED[36].config[1].channels = copy(cellarray(["TVnr_9366_gNB_FAPI_s0.h5","TVnr_ULMIX_21575_gNB_FAPI_s15.h5"]))
    LP.SCHED[37].config[1].channels = copy(cellarray(["TVnr_9366_gNB_FAPI_s0.h5","TVnr_DLMIX_20596_gNB_FAPI_s16.h5"]))
    LP.SCHED[38].config[1].channels = copy(cellarray(["TVnr_9366_gNB_FAPI_s0.h5","TVnr_DLMIX_20597_gNB_FAPI_s17.h5"]))
    LP.SCHED[39].config[1].channels = copy(cellarray(["TVnr_9366_gNB_FAPI_s0.h5","TVnr_DLMIX_20598_gNB_FAPI_s18.h5"]))
    LP.SCHED[40].config[1].channels = copy(cellarray(["TVnr_9368_gNB_FAPI_s0.h5","TVnr_DLMIX_20599_gNB_FAPI_s19.h5"]))
    return LP


@function
def case_627(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 3000-3047
    nCell = 1
    LP = struct()
    nSlot = 40
    LP.Cell_Configs = copy(cellarray(["TVnr_DLMIX_20640_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_ULMIX_21585_gNB_FAPI_s5.h5"]))
    LP.config_static_harq_proc_id = copy(1)

    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_9370_gNB_FAPI_s0.h5","TVnr_DLMIX_20640_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_9370_gNB_FAPI_s0.h5","TVnr_DLMIX_20641_gNB_FAPI_s1.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20642_gNB_FAPI_s2.h5"]))
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_9369_gNB_FAPI_s0.h5","TVnr_DLMIX_20643_gNB_FAPI_s3.h5","TVnr_ULMIX_21583_gNB_FAPI_s3.h5"]))
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_9371_gNB_FAPI_s0.h5","TVnr_ULMIX_21584_gNB_FAPI_s4.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_ULMIX_21585_gNB_FAPI_s5.h5"]))
    LP.SCHED[7].config[1].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20646_gNB_FAPI_s6.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20647_gNB_FAPI_s7.h5"]))
    LP.SCHED[9].config[1].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20648_gNB_FAPI_s8.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20649_gNB_FAPI_s9.h5"]))
    LP.SCHED[11].config[1].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20650_gNB_FAPI_s10.h5"]))
    LP.SCHED[12].config[1].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20651_gNB_FAPI_s11.h5"]))
    LP.SCHED[13].config[1].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20652_gNB_FAPI_s12.h5"]))
    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_9369_gNB_FAPI_s0.h5","TVnr_DLMIX_20653_gNB_FAPI_s13.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_9371_gNB_FAPI_s0.h5","TVnr_ULMIX_21594_gNB_FAPI_s14.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_ULMIX_21595_gNB_FAPI_s15.h5"]))
    LP.SCHED[17].config[1].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20656_gNB_FAPI_s16.h5"]))
    LP.SCHED[18].config[1].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20657_gNB_FAPI_s17.h5"]))
    LP.SCHED[19].config[1].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20658_gNB_FAPI_s18.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20659_gNB_FAPI_s19.h5"]))
    LP.SCHED[21].config[1].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20660_gNB_FAPI_s0.h5"]))
    LP.SCHED[22].config[1].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20661_gNB_FAPI_s1.h5"]))
    LP.SCHED[23].config[1].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20662_gNB_FAPI_s2.h5"]))
    LP.SCHED[24].config[1].channels = copy(cellarray(["TVnr_9369_gNB_FAPI_s0.h5","TVnr_DLMIX_20663_gNB_FAPI_s3.h5","TVnr_ULMIX_21593_gNB_FAPI_s3.h5"]))
    LP.SCHED[25].config[1].channels = copy(cellarray(["TVnr_9371_gNB_FAPI_s0.h5","TVnr_ULMIX_21584_gNB_FAPI_s4.h5"]))
    LP.SCHED[26].config[1].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_ULMIX_21585_gNB_FAPI_s5.h5"]))
    LP.SCHED[27].config[1].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20666_gNB_FAPI_s6.h5"]))
    LP.SCHED[28].config[1].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20667_gNB_FAPI_s7.h5"]))
    LP.SCHED[29].config[1].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20668_gNB_FAPI_s8.h5"]))
    LP.SCHED[30].config[1].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20669_gNB_FAPI_s9.h5"]))
    LP.SCHED[31].config[1].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20670_gNB_FAPI_s10.h5"]))
    LP.SCHED[32].config[1].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20671_gNB_FAPI_s11.h5"]))
    LP.SCHED[33].config[1].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20672_gNB_FAPI_s12.h5"]))
    LP.SCHED[34].config[1].channels = copy(cellarray(["TVnr_9369_gNB_FAPI_s0.h5","TVnr_DLMIX_20673_gNB_FAPI_s13.h5"]))
    LP.SCHED[35].config[1].channels = copy(cellarray(["TVnr_9371_gNB_FAPI_s0.h5","TVnr_ULMIX_21594_gNB_FAPI_s14.h5"]))
    LP.SCHED[36].config[1].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_ULMIX_21595_gNB_FAPI_s15.h5"]))
    LP.SCHED[37].config[1].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20676_gNB_FAPI_s16.h5"]))
    LP.SCHED[38].config[1].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20677_gNB_FAPI_s17.h5"]))
    LP.SCHED[39].config[1].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20678_gNB_FAPI_s18.h5"]))
    LP.SCHED[40].config[1].channels = copy(cellarray(["TVnr_9370_gNB_FAPI_s0.h5","TVnr_DLMIX_20679_gNB_FAPI_s19.h5"]))
    return LP


@function
def case_628(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 3049-3182
    # reusing 100 MHz TVs from 90624 for Cell 0; 40 MHz TVs from 90627 for Cell 1 and Cell 2. SSB on all three cells
    nCell = 3
    LP = struct()
    nSlot = 40
    LP.Cell_Configs = copy(cellarray(["TVnr_DLMIX_20560_gNB_FAPI_s0.h5","TVnr_DLMIX_20740_gNB_FAPI_s0.h5","TVnr_DLMIX_20743_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_ULMIX_21525_gNB_FAPI_s5.h5","TVnr_ULMIX_21585_gNB_FAPI_s5.h5","TVnr_ULMIX_21585_gNB_FAPI_s5.h5"]))
    LP.config_static_harq_proc_id = copy(1)

    LP = init_launchPattern(LP, nSlot, nCell)

    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_9364_gNB_FAPI_s0.h5","TVnr_DLMIX_20560_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_9364_gNB_FAPI_s0.h5","TVnr_DLMIX_20561_gNB_FAPI_s1.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20562_gNB_FAPI_s2.h5"]))
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_9357_gNB_FAPI_s0.h5","TVnr_DLMIX_20563_gNB_FAPI_s3.h5","TVnr_ULMIX_21523_gNB_FAPI_s3.h5"]))
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_9355_gNB_FAPI_s0.h5","TVnr_ULMIX_21524_gNB_FAPI_s4.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_ULMIX_21525_gNB_FAPI_s5.h5"]))
    LP.SCHED[7].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20566_gNB_FAPI_s6.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20567_gNB_FAPI_s7.h5"]))
    LP.SCHED[9].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20568_gNB_FAPI_s8.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20569_gNB_FAPI_s9.h5"]))
    LP.SCHED[11].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20570_gNB_FAPI_s10.h5"]))
    LP.SCHED[12].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20571_gNB_FAPI_s11.h5"]))
    LP.SCHED[13].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20572_gNB_FAPI_s12.h5"]))
    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_9357_gNB_FAPI_s0.h5","TVnr_DLMIX_20573_gNB_FAPI_s13.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_9355_gNB_FAPI_s0.h5","TVnr_ULMIX_21534_gNB_FAPI_s14.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_ULMIX_21535_gNB_FAPI_s15.h5"]))
    LP.SCHED[17].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20576_gNB_FAPI_s16.h5"]))
    LP.SCHED[18].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20577_gNB_FAPI_s17.h5"]))
    LP.SCHED[19].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20578_gNB_FAPI_s18.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20579_gNB_FAPI_s19.h5"]))
    LP.SCHED[21].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20580_gNB_FAPI_s0.h5"]))
    LP.SCHED[22].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20581_gNB_FAPI_s1.h5"]))
    LP.SCHED[23].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20582_gNB_FAPI_s2.h5"]))
    LP.SCHED[24].config[1].channels = copy(cellarray(["TVnr_9357_gNB_FAPI_s0.h5","TVnr_DLMIX_20583_gNB_FAPI_s3.h5","TVnr_ULMIX_21533_gNB_FAPI_s3.h5"]))
    LP.SCHED[25].config[1].channels = copy(cellarray(["TVnr_9355_gNB_FAPI_s0.h5","TVnr_ULMIX_21524_gNB_FAPI_s4.h5"]))
    LP.SCHED[26].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_ULMIX_21525_gNB_FAPI_s5.h5"]))
    LP.SCHED[27].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20586_gNB_FAPI_s6.h5"]))
    LP.SCHED[28].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20587_gNB_FAPI_s7.h5"]))
    LP.SCHED[29].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20588_gNB_FAPI_s8.h5"]))
    LP.SCHED[30].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20589_gNB_FAPI_s9.h5"]))
    LP.SCHED[31].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20590_gNB_FAPI_s10.h5"]))
    LP.SCHED[32].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20591_gNB_FAPI_s11.h5"]))
    LP.SCHED[33].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20592_gNB_FAPI_s12.h5"]))
    LP.SCHED[34].config[1].channels = copy(cellarray(["TVnr_9357_gNB_FAPI_s0.h5","TVnr_DLMIX_20593_gNB_FAPI_s13.h5"]))
    LP.SCHED[35].config[1].channels = copy(cellarray(["TVnr_9355_gNB_FAPI_s0.h5","TVnr_ULMIX_21534_gNB_FAPI_s14.h5"]))
    LP.SCHED[36].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_ULMIX_21535_gNB_FAPI_s15.h5"]))
    LP.SCHED[37].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20596_gNB_FAPI_s16.h5"]))
    LP.SCHED[38].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20597_gNB_FAPI_s17.h5"]))
    LP.SCHED[39].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20598_gNB_FAPI_s18.h5"]))
    LP.SCHED[40].config[1].channels = copy(cellarray(["TVnr_9364_gNB_FAPI_s0.h5","TVnr_DLMIX_20599_gNB_FAPI_s19.h5"]))

    LP.SCHED[1].config[2].channels = copy(cellarray(["TVnr_9370_gNB_FAPI_s0.h5","TVnr_DLMIX_20740_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[2].channels = copy(cellarray(["TVnr_9370_gNB_FAPI_s0.h5","TVnr_DLMIX_20741_gNB_FAPI_s1.h5"]))
    LP.SCHED[3].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20742_gNB_FAPI_s2.h5"]))
    LP.SCHED[4].config[2].channels = copy(cellarray(["TVnr_9369_gNB_FAPI_s0.h5","TVnr_DLMIX_20643_gNB_FAPI_s3.h5","TVnr_ULMIX_21583_gNB_FAPI_s3.h5"]))
    LP.SCHED[5].config[2].channels = copy(cellarray(["TVnr_9371_gNB_FAPI_s0.h5","TVnr_ULMIX_21584_gNB_FAPI_s4.h5"]))
    LP.SCHED[6].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_ULMIX_21585_gNB_FAPI_s5.h5"]))
    LP.SCHED[7].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20646_gNB_FAPI_s6.h5"]))
    LP.SCHED[8].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20647_gNB_FAPI_s7.h5"]))
    LP.SCHED[9].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20648_gNB_FAPI_s8.h5"]))
    LP.SCHED[10].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20649_gNB_FAPI_s9.h5"]))
    LP.SCHED[11].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20650_gNB_FAPI_s10.h5"]))
    LP.SCHED[12].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20651_gNB_FAPI_s11.h5"]))
    LP.SCHED[13].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20652_gNB_FAPI_s12.h5"]))
    LP.SCHED[14].config[2].channels = copy(cellarray(["TVnr_9369_gNB_FAPI_s0.h5","TVnr_DLMIX_20653_gNB_FAPI_s13.h5"]))
    LP.SCHED[15].config[2].channels = copy(cellarray(["TVnr_9371_gNB_FAPI_s0.h5","TVnr_ULMIX_21594_gNB_FAPI_s14.h5"]))
    LP.SCHED[16].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_ULMIX_21595_gNB_FAPI_s15.h5"]))
    LP.SCHED[17].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20656_gNB_FAPI_s16.h5"]))
    LP.SCHED[18].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20657_gNB_FAPI_s17.h5"]))
    LP.SCHED[19].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20658_gNB_FAPI_s18.h5"]))
    LP.SCHED[20].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20659_gNB_FAPI_s19.h5"]))
    LP.SCHED[21].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20660_gNB_FAPI_s0.h5"]))
    LP.SCHED[22].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20661_gNB_FAPI_s1.h5"]))
    LP.SCHED[23].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20662_gNB_FAPI_s2.h5"]))
    LP.SCHED[24].config[2].channels = copy(cellarray(["TVnr_9369_gNB_FAPI_s0.h5","TVnr_DLMIX_20663_gNB_FAPI_s3.h5","TVnr_ULMIX_21593_gNB_FAPI_s3.h5"]))
    LP.SCHED[25].config[2].channels = copy(cellarray(["TVnr_9371_gNB_FAPI_s0.h5","TVnr_ULMIX_21584_gNB_FAPI_s4.h5"]))
    LP.SCHED[26].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_ULMIX_21585_gNB_FAPI_s5.h5"]))
    LP.SCHED[27].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20666_gNB_FAPI_s6.h5"]))
    LP.SCHED[28].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20667_gNB_FAPI_s7.h5"]))
    LP.SCHED[29].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20668_gNB_FAPI_s8.h5"]))
    LP.SCHED[30].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20669_gNB_FAPI_s9.h5"]))
    LP.SCHED[31].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20670_gNB_FAPI_s10.h5"]))
    LP.SCHED[32].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20671_gNB_FAPI_s11.h5"]))
    LP.SCHED[33].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20672_gNB_FAPI_s12.h5"]))
    LP.SCHED[34].config[2].channels = copy(cellarray(["TVnr_9369_gNB_FAPI_s0.h5","TVnr_DLMIX_20673_gNB_FAPI_s13.h5"]))
    LP.SCHED[35].config[2].channels = copy(cellarray(["TVnr_9371_gNB_FAPI_s0.h5","TVnr_ULMIX_21594_gNB_FAPI_s14.h5"]))
    LP.SCHED[36].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_ULMIX_21595_gNB_FAPI_s15.h5"]))
    LP.SCHED[37].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20676_gNB_FAPI_s16.h5"]))
    LP.SCHED[38].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20677_gNB_FAPI_s17.h5"]))
    LP.SCHED[39].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20678_gNB_FAPI_s18.h5"]))
    LP.SCHED[40].config[2].channels = copy(cellarray(["TVnr_9370_gNB_FAPI_s0.h5","TVnr_DLMIX_20679_gNB_FAPI_s19.h5"]))

    LP.SCHED[1].config[3].channels = copy(cellarray(["TVnr_9370_gNB_FAPI_s0.h5","TVnr_DLMIX_20743_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[3].channels = copy(cellarray(["TVnr_9370_gNB_FAPI_s0.h5","TVnr_DLMIX_20744_gNB_FAPI_s1.h5"]))
    LP.SCHED[3].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20745_gNB_FAPI_s2.h5"]))
    LP.SCHED[4].config[3].channels = copy(cellarray(["TVnr_9369_gNB_FAPI_s0.h5","TVnr_DLMIX_20643_gNB_FAPI_s3.h5","TVnr_ULMIX_21583_gNB_FAPI_s3.h5"]))
    LP.SCHED[5].config[3].channels = copy(cellarray(["TVnr_9371_gNB_FAPI_s0.h5","TVnr_ULMIX_21584_gNB_FAPI_s4.h5"]))
    LP.SCHED[6].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_ULMIX_21585_gNB_FAPI_s5.h5"]))
    LP.SCHED[7].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20646_gNB_FAPI_s6.h5"]))
    LP.SCHED[8].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20647_gNB_FAPI_s7.h5"]))
    LP.SCHED[9].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20648_gNB_FAPI_s8.h5"]))
    LP.SCHED[10].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20649_gNB_FAPI_s9.h5"]))
    LP.SCHED[11].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20650_gNB_FAPI_s10.h5"]))
    LP.SCHED[12].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20651_gNB_FAPI_s11.h5"]))
    LP.SCHED[13].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20652_gNB_FAPI_s12.h5"]))
    LP.SCHED[14].config[3].channels = copy(cellarray(["TVnr_9369_gNB_FAPI_s0.h5","TVnr_DLMIX_20653_gNB_FAPI_s13.h5"]))
    LP.SCHED[15].config[3].channels = copy(cellarray(["TVnr_9371_gNB_FAPI_s0.h5","TVnr_ULMIX_21594_gNB_FAPI_s14.h5"]))
    LP.SCHED[16].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_ULMIX_21595_gNB_FAPI_s15.h5"]))
    LP.SCHED[17].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20656_gNB_FAPI_s16.h5"]))
    LP.SCHED[18].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20657_gNB_FAPI_s17.h5"]))
    LP.SCHED[19].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20658_gNB_FAPI_s18.h5"]))
    LP.SCHED[20].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20659_gNB_FAPI_s19.h5"]))
    LP.SCHED[21].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20660_gNB_FAPI_s0.h5"]))
    LP.SCHED[22].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20661_gNB_FAPI_s1.h5"]))
    LP.SCHED[23].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20662_gNB_FAPI_s2.h5"]))
    LP.SCHED[24].config[3].channels = copy(cellarray(["TVnr_9369_gNB_FAPI_s0.h5","TVnr_DLMIX_20663_gNB_FAPI_s3.h5","TVnr_ULMIX_21593_gNB_FAPI_s3.h5"]))
    LP.SCHED[25].config[3].channels = copy(cellarray(["TVnr_9371_gNB_FAPI_s0.h5","TVnr_ULMIX_21584_gNB_FAPI_s4.h5"]))
    LP.SCHED[26].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_ULMIX_21585_gNB_FAPI_s5.h5"]))
    LP.SCHED[27].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20666_gNB_FAPI_s6.h5"]))
    LP.SCHED[28].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20667_gNB_FAPI_s7.h5"]))
    LP.SCHED[29].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20668_gNB_FAPI_s8.h5"]))
    LP.SCHED[30].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20669_gNB_FAPI_s9.h5"]))
    LP.SCHED[31].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20670_gNB_FAPI_s10.h5"]))
    LP.SCHED[32].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20671_gNB_FAPI_s11.h5"]))
    LP.SCHED[33].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20672_gNB_FAPI_s12.h5"]))
    LP.SCHED[34].config[3].channels = copy(cellarray(["TVnr_9369_gNB_FAPI_s0.h5","TVnr_DLMIX_20673_gNB_FAPI_s13.h5"]))
    LP.SCHED[35].config[3].channels = copy(cellarray(["TVnr_9371_gNB_FAPI_s0.h5","TVnr_ULMIX_21594_gNB_FAPI_s14.h5"]))
    LP.SCHED[36].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_ULMIX_21595_gNB_FAPI_s15.h5"]))
    LP.SCHED[37].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20676_gNB_FAPI_s16.h5"]))
    LP.SCHED[38].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20677_gNB_FAPI_s17.h5"]))
    LP.SCHED[39].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20678_gNB_FAPI_s18.h5"]))
    LP.SCHED[40].config[3].channels = copy(cellarray(["TVnr_9370_gNB_FAPI_s0.h5","TVnr_DLMIX_20679_gNB_FAPI_s19.h5"]))
    return LP


@function
def case_629(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 3184-3231
    nCell = 1
    LP = struct()
    nSlot = 40
    LP.Cell_Configs = copy(cellarray(["TVnr_DLMIX_20690_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_ULMIX_21605_gNB_FAPI_s5.h5"]))
    LP.config_static_harq_proc_id = copy(1)

    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_9382_gNB_FAPI_s0.h5","TVnr_DLMIX_20690_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_9382_gNB_FAPI_s0.h5","TVnr_DLMIX_20691_gNB_FAPI_s1.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_9384_gNB_FAPI_s0.h5","TVnr_DLMIX_20692_gNB_FAPI_s2.h5"]))
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_9381_gNB_FAPI_s0.h5","TVnr_DLMIX_20693_gNB_FAPI_s3.h5","TVnr_ULMIX_21603_gNB_FAPI_s3.h5"]))
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_9383_gNB_FAPI_s0.h5","TVnr_ULMIX_21604_gNB_FAPI_s4.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_9384_gNB_FAPI_s0.h5","TVnr_ULMIX_21605_gNB_FAPI_s5.h5"]))
    LP.SCHED[7].config[1].channels = copy(cellarray(["TVnr_9384_gNB_FAPI_s0.h5","TVnr_DLMIX_20696_gNB_FAPI_s6.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["TVnr_9384_gNB_FAPI_s0.h5","TVnr_DLMIX_20697_gNB_FAPI_s7.h5"]))
    LP.SCHED[9].config[1].channels = copy(cellarray(["TVnr_9384_gNB_FAPI_s0.h5","TVnr_DLMIX_20698_gNB_FAPI_s8.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_9384_gNB_FAPI_s0.h5","TVnr_DLMIX_20699_gNB_FAPI_s9.h5"]))
    LP.SCHED[11].config[1].channels = copy(cellarray(["TVnr_9384_gNB_FAPI_s0.h5","TVnr_DLMIX_20700_gNB_FAPI_s10.h5"]))
    LP.SCHED[12].config[1].channels = copy(cellarray(["TVnr_9384_gNB_FAPI_s0.h5","TVnr_DLMIX_20701_gNB_FAPI_s11.h5"]))
    LP.SCHED[13].config[1].channels = copy(cellarray(["TVnr_9384_gNB_FAPI_s0.h5","TVnr_DLMIX_20702_gNB_FAPI_s12.h5"]))
    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_9381_gNB_FAPI_s0.h5","TVnr_DLMIX_20703_gNB_FAPI_s13.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_9383_gNB_FAPI_s0.h5","TVnr_ULMIX_21614_gNB_FAPI_s14.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_9384_gNB_FAPI_s0.h5","TVnr_ULMIX_21615_gNB_FAPI_s15.h5"]))
    LP.SCHED[17].config[1].channels = copy(cellarray(["TVnr_9384_gNB_FAPI_s0.h5","TVnr_DLMIX_20706_gNB_FAPI_s16.h5"]))
    LP.SCHED[18].config[1].channels = copy(cellarray(["TVnr_9384_gNB_FAPI_s0.h5","TVnr_DLMIX_20707_gNB_FAPI_s17.h5"]))
    LP.SCHED[19].config[1].channels = copy(cellarray(["TVnr_9384_gNB_FAPI_s0.h5","TVnr_DLMIX_20708_gNB_FAPI_s18.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_9384_gNB_FAPI_s0.h5","TVnr_DLMIX_20709_gNB_FAPI_s19.h5"]))
    LP.SCHED[21].config[1].channels = copy(cellarray(["TVnr_9384_gNB_FAPI_s0.h5","TVnr_DLMIX_20710_gNB_FAPI_s0.h5"]))
    LP.SCHED[22].config[1].channels = copy(cellarray(["TVnr_9384_gNB_FAPI_s0.h5","TVnr_DLMIX_20711_gNB_FAPI_s1.h5"]))
    LP.SCHED[23].config[1].channels = copy(cellarray(["TVnr_9384_gNB_FAPI_s0.h5","TVnr_DLMIX_20712_gNB_FAPI_s2.h5"]))
    LP.SCHED[24].config[1].channels = copy(cellarray(["TVnr_9381_gNB_FAPI_s0.h5","TVnr_DLMIX_20713_gNB_FAPI_s3.h5","TVnr_ULMIX_21613_gNB_FAPI_s3.h5"]))
    LP.SCHED[25].config[1].channels = copy(cellarray(["TVnr_9383_gNB_FAPI_s0.h5","TVnr_ULMIX_21604_gNB_FAPI_s4.h5"]))
    LP.SCHED[26].config[1].channels = copy(cellarray(["TVnr_9384_gNB_FAPI_s0.h5","TVnr_ULMIX_21605_gNB_FAPI_s5.h5"]))
    LP.SCHED[27].config[1].channels = copy(cellarray(["TVnr_9384_gNB_FAPI_s0.h5","TVnr_DLMIX_20716_gNB_FAPI_s6.h5"]))
    LP.SCHED[28].config[1].channels = copy(cellarray(["TVnr_9384_gNB_FAPI_s0.h5","TVnr_DLMIX_20717_gNB_FAPI_s7.h5"]))
    LP.SCHED[29].config[1].channels = copy(cellarray(["TVnr_9384_gNB_FAPI_s0.h5","TVnr_DLMIX_20718_gNB_FAPI_s8.h5"]))
    LP.SCHED[30].config[1].channels = copy(cellarray(["TVnr_9384_gNB_FAPI_s0.h5","TVnr_DLMIX_20719_gNB_FAPI_s9.h5"]))
    LP.SCHED[31].config[1].channels = copy(cellarray(["TVnr_9384_gNB_FAPI_s0.h5","TVnr_DLMIX_20720_gNB_FAPI_s10.h5"]))
    LP.SCHED[32].config[1].channels = copy(cellarray(["TVnr_9384_gNB_FAPI_s0.h5","TVnr_DLMIX_20721_gNB_FAPI_s11.h5"]))
    LP.SCHED[33].config[1].channels = copy(cellarray(["TVnr_9384_gNB_FAPI_s0.h5","TVnr_DLMIX_20722_gNB_FAPI_s12.h5"]))
    LP.SCHED[34].config[1].channels = copy(cellarray(["TVnr_9381_gNB_FAPI_s0.h5","TVnr_DLMIX_20723_gNB_FAPI_s13.h5"]))
    LP.SCHED[35].config[1].channels = copy(cellarray(["TVnr_9383_gNB_FAPI_s0.h5","TVnr_ULMIX_21614_gNB_FAPI_s14.h5"]))
    LP.SCHED[36].config[1].channels = copy(cellarray(["TVnr_9384_gNB_FAPI_s0.h5","TVnr_ULMIX_21615_gNB_FAPI_s15.h5"]))
    LP.SCHED[37].config[1].channels = copy(cellarray(["TVnr_9384_gNB_FAPI_s0.h5","TVnr_DLMIX_20726_gNB_FAPI_s16.h5"]))
    LP.SCHED[38].config[1].channels = copy(cellarray(["TVnr_9384_gNB_FAPI_s0.h5","TVnr_DLMIX_20727_gNB_FAPI_s17.h5"]))
    LP.SCHED[39].config[1].channels = copy(cellarray(["TVnr_9384_gNB_FAPI_s0.h5","TVnr_DLMIX_20728_gNB_FAPI_s18.h5"]))
    LP.SCHED[40].config[1].channels = copy(cellarray(["TVnr_9382_gNB_FAPI_s0.h5","TVnr_DLMIX_20729_gNB_FAPI_s19.h5"]))
    return LP


@function
def case_630(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 3233-3280
    nCell = 2
    LP = struct()
    nSlot = 40
    LP.Cell_Configs = copy(cellarray(["TVnr_DLMIX_20200_gNB_FAPI_s0.h5","TVnr_DLMIX_20220_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_ULMIX_21205_gNB_FAPI_s5.h5","TVnr_ULMIX_21225_gNB_FAPI_s5.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_ULMIX_21203_gNB_FAPI_s3.h5"]))
    LP.SCHED[4].config[2].channels = copy(cellarray(["TVnr_ULMIX_21223_gNB_FAPI_s3.h5"]))
    LP.SCHED[21].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20200_gNB_FAPI_s0.h5"]))
    LP.SCHED[21].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_DLMIX_20220_gNB_FAPI_s0.h5"]))
    LP.SCHED[22].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20201_gNB_FAPI_s1.h5"]))
    LP.SCHED[22].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_DLMIX_20221_gNB_FAPI_s1.h5"]))
    LP.SCHED[23].config[1].channels = copy(cellarray(["TVnr_DLMIX_20202_gNB_FAPI_s2.h5"]))
    LP.SCHED[23].config[2].channels = copy(cellarray(["TVnr_DLMIX_20222_gNB_FAPI_s2.h5"]))
    LP.SCHED[24].config[1].channels = copy(cellarray(["TVnr_9309_gNB_FAPI_s0.h5"]))
    LP.SCHED[24].config[2].channels = copy(cellarray(["TVnr_9311_gNB_FAPI_s0.h5"]))
    LP.SCHED[25].config[1].channels = copy(cellarray(["TVnr_9309_gNB_FAPI_s0.h5","TVnr_ULMIX_21204_gNB_FAPI_s4.h5"]))
    LP.SCHED[25].config[2].channels = copy(cellarray(["TVnr_9311_gNB_FAPI_s0.h5","TVnr_ULMIX_21224_gNB_FAPI_s4.h5"]))
    LP.SCHED[26].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_ULMIX_21205_gNB_FAPI_s5.h5"]))
    LP.SCHED[26].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_ULMIX_21225_gNB_FAPI_s5.h5"]))
    LP.SCHED[27].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20206_gNB_FAPI_s6.h5"]))
    LP.SCHED[27].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_DLMIX_20226_gNB_FAPI_s6.h5"]))
    LP.SCHED[28].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20207_gNB_FAPI_s7.h5"]))
    LP.SCHED[28].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_DLMIX_20227_gNB_FAPI_s7.h5"]))
    LP.SCHED[29].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20208_gNB_FAPI_s8.h5"]))
    LP.SCHED[29].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_DLMIX_20228_gNB_FAPI_s8.h5"]))
    LP.SCHED[30].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20209_gNB_FAPI_s9.h5"]))
    LP.SCHED[30].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_DLMIX_20229_gNB_FAPI_s9.h5"]))
    LP.SCHED[31].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20210_gNB_FAPI_s10.h5"]))
    LP.SCHED[31].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_DLMIX_20230_gNB_FAPI_s10.h5"]))
    LP.SCHED[32].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20211_gNB_FAPI_s11.h5"]))
    LP.SCHED[32].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_DLMIX_20231_gNB_FAPI_s11.h5"]))
    LP.SCHED[33].config[1].channels = copy(cellarray(["TVnr_DLMIX_20212_gNB_FAPI_s12.h5"]))
    LP.SCHED[33].config[2].channels = copy(cellarray(["TVnr_DLMIX_20232_gNB_FAPI_s12.h5"]))
    LP.SCHED[34].config[1].channels = copy(cellarray(["TVnr_9309_gNB_FAPI_s0.h5"]))
    LP.SCHED[34].config[2].channels = copy(cellarray(["TVnr_9311_gNB_FAPI_s0.h5"]))
    LP.SCHED[35].config[1].channels = copy(cellarray(["TVnr_9309_gNB_FAPI_s0.h5","TVnr_ULMIX_21214_gNB_FAPI_s14.h5"]))
    LP.SCHED[35].config[2].channels = copy(cellarray(["TVnr_9311_gNB_FAPI_s0.h5","TVnr_ULMIX_21234_gNB_FAPI_s14.h5"]))
    LP.SCHED[36].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_ULMIX_21215_gNB_FAPI_s15.h5"]))
    LP.SCHED[36].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_ULMIX_21235_gNB_FAPI_s15.h5"]))
    LP.SCHED[37].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20216_gNB_FAPI_s16.h5"]))
    LP.SCHED[37].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_DLMIX_20236_gNB_FAPI_s16.h5"]))
    LP.SCHED[38].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20217_gNB_FAPI_s17.h5"]))
    LP.SCHED[38].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_DLMIX_20237_gNB_FAPI_s17.h5"]))
    LP.SCHED[39].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20218_gNB_FAPI_s18.h5"]))
    LP.SCHED[39].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_DLMIX_20238_gNB_FAPI_s18.h5"]))
    LP.SCHED[40].config[1].channels = copy(cellarray(["TVnr_DLMIX_20219_gNB_FAPI_s19.h5"]))
    LP.SCHED[40].config[2].channels = copy(cellarray(["TVnr_DLMIX_20239_gNB_FAPI_s19.h5"]))
    return LP


@function
def case_631(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 3282-3350
    nCell = 3
    LP = struct()
    nSlot = 40
    LP.Cell_Configs = copy(cellarray(["TVnr_DLMIX_20200_gNB_FAPI_s0.h5","TVnr_DLMIX_20220_gNB_FAPI_s0.h5","TVnr_DLMIX_20240_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_ULMIX_21205_gNB_FAPI_s5.h5","TVnr_ULMIX_21225_gNB_FAPI_s5.h5","TVnr_ULMIX_21245_gNB_FAPI_s5.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_ULMIX_21203_gNB_FAPI_s3.h5"]))
    LP.SCHED[4].config[2].channels = copy(cellarray(["TVnr_ULMIX_21223_gNB_FAPI_s3.h5"]))
    LP.SCHED[4].config[3].channels = copy(cellarray(["TVnr_ULMIX_21243_gNB_FAPI_s3.h5"]))
    LP.SCHED[21].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20200_gNB_FAPI_s0.h5"]))
    LP.SCHED[21].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_DLMIX_20220_gNB_FAPI_s0.h5"]))
    LP.SCHED[21].config[3].channels = copy(cellarray(["TVnr_9314_gNB_FAPI_s0.h5","TVnr_DLMIX_20240_gNB_FAPI_s0.h5"]))
    LP.SCHED[22].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20201_gNB_FAPI_s1.h5"]))
    LP.SCHED[22].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_DLMIX_20221_gNB_FAPI_s1.h5"]))
    LP.SCHED[22].config[3].channels = copy(cellarray(["TVnr_9314_gNB_FAPI_s0.h5","TVnr_DLMIX_20241_gNB_FAPI_s1.h5"]))
    LP.SCHED[23].config[1].channels = copy(cellarray(["TVnr_DLMIX_20202_gNB_FAPI_s2.h5"]))
    LP.SCHED[23].config[2].channels = copy(cellarray(["TVnr_DLMIX_20222_gNB_FAPI_s2.h5"]))
    LP.SCHED[23].config[3].channels = copy(cellarray(["TVnr_DLMIX_20242_gNB_FAPI_s2.h5"]))
    LP.SCHED[24].config[1].channels = copy(cellarray(["TVnr_9309_gNB_FAPI_s0.h5"]))
    LP.SCHED[24].config[2].channels = copy(cellarray(["TVnr_9311_gNB_FAPI_s0.h5"]))
    LP.SCHED[24].config[3].channels = copy(cellarray(["TVnr_9313_gNB_FAPI_s0.h5"]))
    LP.SCHED[25].config[1].channels = copy(cellarray(["TVnr_9309_gNB_FAPI_s0.h5","TVnr_ULMIX_21204_gNB_FAPI_s4.h5"]))
    LP.SCHED[25].config[2].channels = copy(cellarray(["TVnr_9311_gNB_FAPI_s0.h5","TVnr_ULMIX_21224_gNB_FAPI_s4.h5"]))
    LP.SCHED[25].config[3].channels = copy(cellarray(["TVnr_9313_gNB_FAPI_s0.h5","TVnr_ULMIX_21244_gNB_FAPI_s4.h5"]))
    LP.SCHED[26].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_ULMIX_21205_gNB_FAPI_s5.h5"]))
    LP.SCHED[26].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_ULMIX_21225_gNB_FAPI_s5.h5"]))
    LP.SCHED[26].config[3].channels = copy(cellarray(["TVnr_9314_gNB_FAPI_s0.h5","TVnr_ULMIX_21245_gNB_FAPI_s5.h5"]))
    LP.SCHED[27].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20206_gNB_FAPI_s6.h5"]))
    LP.SCHED[27].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_DLMIX_20226_gNB_FAPI_s6.h5"]))
    LP.SCHED[27].config[3].channels = copy(cellarray(["TVnr_9314_gNB_FAPI_s0.h5","TVnr_DLMIX_20246_gNB_FAPI_s6.h5"]))
    LP.SCHED[28].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20207_gNB_FAPI_s7.h5"]))
    LP.SCHED[28].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_DLMIX_20227_gNB_FAPI_s7.h5"]))
    LP.SCHED[28].config[3].channels = copy(cellarray(["TVnr_9314_gNB_FAPI_s0.h5","TVnr_DLMIX_20247_gNB_FAPI_s7.h5"]))
    LP.SCHED[29].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20208_gNB_FAPI_s8.h5"]))
    LP.SCHED[29].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_DLMIX_20228_gNB_FAPI_s8.h5"]))
    LP.SCHED[29].config[3].channels = copy(cellarray(["TVnr_9314_gNB_FAPI_s0.h5","TVnr_DLMIX_20248_gNB_FAPI_s8.h5"]))
    LP.SCHED[30].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20209_gNB_FAPI_s9.h5"]))
    LP.SCHED[30].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_DLMIX_20229_gNB_FAPI_s9.h5"]))
    LP.SCHED[30].config[3].channels = copy(cellarray(["TVnr_9314_gNB_FAPI_s0.h5","TVnr_DLMIX_20249_gNB_FAPI_s9.h5"]))
    LP.SCHED[31].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20210_gNB_FAPI_s10.h5"]))
    LP.SCHED[31].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_DLMIX_20230_gNB_FAPI_s10.h5"]))
    LP.SCHED[31].config[3].channels = copy(cellarray(["TVnr_9314_gNB_FAPI_s0.h5","TVnr_DLMIX_20250_gNB_FAPI_s10.h5"]))
    LP.SCHED[32].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20211_gNB_FAPI_s11.h5"]))
    LP.SCHED[32].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_DLMIX_20231_gNB_FAPI_s11.h5"]))
    LP.SCHED[32].config[3].channels = copy(cellarray(["TVnr_9314_gNB_FAPI_s0.h5","TVnr_DLMIX_20251_gNB_FAPI_s11.h5"]))
    LP.SCHED[33].config[1].channels = copy(cellarray(["TVnr_DLMIX_20212_gNB_FAPI_s12.h5"]))
    LP.SCHED[33].config[2].channels = copy(cellarray(["TVnr_DLMIX_20232_gNB_FAPI_s12.h5"]))
    LP.SCHED[33].config[3].channels = copy(cellarray(["TVnr_DLMIX_20252_gNB_FAPI_s12.h5"]))
    LP.SCHED[34].config[1].channels = copy(cellarray(["TVnr_9309_gNB_FAPI_s0.h5"]))
    LP.SCHED[34].config[2].channels = copy(cellarray(["TVnr_9311_gNB_FAPI_s0.h5"]))
    LP.SCHED[34].config[3].channels = copy(cellarray(["TVnr_9313_gNB_FAPI_s0.h5"]))
    LP.SCHED[35].config[1].channels = copy(cellarray(["TVnr_9309_gNB_FAPI_s0.h5","TVnr_ULMIX_21214_gNB_FAPI_s14.h5"]))
    LP.SCHED[35].config[2].channels = copy(cellarray(["TVnr_9311_gNB_FAPI_s0.h5","TVnr_ULMIX_21234_gNB_FAPI_s14.h5"]))
    LP.SCHED[35].config[3].channels = copy(cellarray(["TVnr_9313_gNB_FAPI_s0.h5","TVnr_ULMIX_21254_gNB_FAPI_s14.h5"]))
    LP.SCHED[36].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_ULMIX_21215_gNB_FAPI_s15.h5"]))
    LP.SCHED[36].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_ULMIX_21235_gNB_FAPI_s15.h5"]))
    LP.SCHED[36].config[3].channels = copy(cellarray(["TVnr_9314_gNB_FAPI_s0.h5","TVnr_ULMIX_21255_gNB_FAPI_s15.h5"]))
    LP.SCHED[37].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20216_gNB_FAPI_s16.h5"]))
    LP.SCHED[37].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_DLMIX_20236_gNB_FAPI_s16.h5"]))
    LP.SCHED[37].config[3].channels = copy(cellarray(["TVnr_9314_gNB_FAPI_s0.h5","TVnr_DLMIX_20256_gNB_FAPI_s16.h5"]))
    LP.SCHED[38].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20217_gNB_FAPI_s17.h5"]))
    LP.SCHED[38].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_DLMIX_20237_gNB_FAPI_s17.h5"]))
    LP.SCHED[38].config[3].channels = copy(cellarray(["TVnr_9314_gNB_FAPI_s0.h5","TVnr_DLMIX_20257_gNB_FAPI_s17.h5"]))
    LP.SCHED[39].config[1].channels = copy(cellarray(["TVnr_9310_gNB_FAPI_s0.h5","TVnr_DLMIX_20218_gNB_FAPI_s18.h5"]))
    LP.SCHED[39].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_DLMIX_20238_gNB_FAPI_s18.h5"]))
    LP.SCHED[39].config[3].channels = copy(cellarray(["TVnr_9314_gNB_FAPI_s0.h5","TVnr_DLMIX_20258_gNB_FAPI_s18.h5"]))
    LP.SCHED[40].config[1].channels = copy(cellarray(["TVnr_DLMIX_20219_gNB_FAPI_s19.h5"]))
    LP.SCHED[40].config[2].channels = copy(cellarray(["TVnr_DLMIX_20239_gNB_FAPI_s19.h5"]))
    LP.SCHED[40].config[3].channels = copy(cellarray(["TVnr_DLMIX_20259_gNB_FAPI_s19.h5"]))
    return LP


@function
def case_632(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 3352-3418
    nCell = 2
    LP = struct()
    nSlot = 40
    LP.Cell_Configs = copy(cellarray(["TVnr_DLMIX_20000_gNB_FAPI_s0.h5","TVnr_DLMIX_20220_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_ULMIX_21005_gNB_FAPI_s5.h5","TVnr_ULMIX_21225_gNB_FAPI_s5.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_DLMIX_20000_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_DLMIX_20001_gNB_FAPI_s1.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_DLMIX_20002_gNB_FAPI_s2.h5"]))
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_ULMIX_21003_gNB_FAPI_s3.h5"]))
    LP.SCHED[4].config[2].channels = copy(cellarray(["TVnr_ULMIX_21223_gNB_FAPI_s3.h5"]))
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_ULMIX_21004_gNB_FAPI_s4.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_ULMIX_21005_gNB_FAPI_s5.h5"]))
    LP.SCHED[7].config[1].channels = copy(cellarray(["TVnr_DLMIX_20006_gNB_FAPI_s6.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["TVnr_DLMIX_20007_gNB_FAPI_s7.h5"]))
    LP.SCHED[9].config[1].channels = copy(cellarray(["TVnr_DLMIX_20008_gNB_FAPI_s8.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_DLMIX_20009_gNB_FAPI_s9.h5"]))
    LP.SCHED[11].config[1].channels = copy(cellarray(["TVnr_DLMIX_20010_gNB_FAPI_s10.h5"]))
    LP.SCHED[12].config[1].channels = copy(cellarray(["TVnr_DLMIX_20011_gNB_FAPI_s11.h5"]))
    LP.SCHED[13].config[1].channels = copy(cellarray(["TVnr_DLMIX_20012_gNB_FAPI_s12.h5"]))
    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_ULMIX_21013_gNB_FAPI_s13.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_ULMIX_21014_gNB_FAPI_s14.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_ULMIX_21015_gNB_FAPI_s15.h5"]))
    LP.SCHED[17].config[1].channels = copy(cellarray(["TVnr_DLMIX_20016_gNB_FAPI_s16.h5"]))
    LP.SCHED[18].config[1].channels = copy(cellarray(["TVnr_DLMIX_20017_gNB_FAPI_s17.h5"]))
    LP.SCHED[19].config[1].channels = copy(cellarray(["TVnr_DLMIX_20018_gNB_FAPI_s18.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_DLMIX_20019_gNB_FAPI_s19.h5"]))
    LP.SCHED[21].config[1].channels = copy(cellarray(["TVnr_DLMIX_20020_gNB_FAPI_s20.h5"]))
    LP.SCHED[21].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_DLMIX_20220_gNB_FAPI_s0.h5"]))
    LP.SCHED[22].config[1].channels = copy(cellarray(["TVnr_DLMIX_20021_gNB_FAPI_s21.h5"]))
    LP.SCHED[22].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_DLMIX_20221_gNB_FAPI_s1.h5"]))
    LP.SCHED[23].config[1].channels = copy(cellarray(["TVnr_DLMIX_20022_gNB_FAPI_s22.h5"]))
    LP.SCHED[23].config[2].channels = copy(cellarray(["TVnr_DLMIX_20222_gNB_FAPI_s2.h5"]))
    LP.SCHED[24].config[1].channels = copy(cellarray(["TVnr_ULMIX_21023_gNB_FAPI_s23.h5"]))
    LP.SCHED[24].config[2].channels = copy(cellarray(["TVnr_9311_gNB_FAPI_s0.h5"]))
    LP.SCHED[25].config[1].channels = copy(cellarray(["TVnr_ULMIX_21024_gNB_FAPI_s24.h5"]))
    LP.SCHED[25].config[2].channels = copy(cellarray(["TVnr_9311_gNB_FAPI_s0.h5","TVnr_ULMIX_21224_gNB_FAPI_s4.h5"]))
    LP.SCHED[26].config[1].channels = copy(cellarray(["TVnr_ULMIX_21025_gNB_FAPI_s25.h5"]))
    LP.SCHED[26].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_ULMIX_21225_gNB_FAPI_s5.h5"]))
    LP.SCHED[27].config[1].channels = copy(cellarray(["TVnr_DLMIX_20026_gNB_FAPI_s26.h5"]))
    LP.SCHED[27].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_DLMIX_20226_gNB_FAPI_s6.h5"]))
    LP.SCHED[28].config[1].channels = copy(cellarray(["TVnr_DLMIX_20027_gNB_FAPI_s27.h5"]))
    LP.SCHED[28].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_DLMIX_20227_gNB_FAPI_s7.h5"]))
    LP.SCHED[29].config[1].channels = copy(cellarray(["TVnr_DLMIX_20028_gNB_FAPI_s28.h5"]))
    LP.SCHED[29].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_DLMIX_20228_gNB_FAPI_s8.h5"]))
    LP.SCHED[30].config[1].channels = copy(cellarray(["TVnr_DLMIX_20029_gNB_FAPI_s29.h5"]))
    LP.SCHED[30].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_DLMIX_20229_gNB_FAPI_s9.h5"]))
    LP.SCHED[31].config[1].channels = copy(cellarray(["TVnr_DLMIX_20030_gNB_FAPI_s30.h5"]))
    LP.SCHED[31].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_DLMIX_20230_gNB_FAPI_s10.h5"]))
    LP.SCHED[32].config[1].channels = copy(cellarray(["TVnr_DLMIX_20031_gNB_FAPI_s31.h5"]))
    LP.SCHED[32].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_DLMIX_20231_gNB_FAPI_s11.h5"]))
    LP.SCHED[33].config[1].channels = copy(cellarray(["TVnr_DLMIX_20032_gNB_FAPI_s32.h5"]))
    LP.SCHED[33].config[2].channels = copy(cellarray(["TVnr_DLMIX_20232_gNB_FAPI_s12.h5"]))
    LP.SCHED[34].config[1].channels = copy(cellarray(["TVnr_ULMIX_21033_gNB_FAPI_s33.h5"]))
    LP.SCHED[34].config[2].channels = copy(cellarray(["TVnr_9311_gNB_FAPI_s0.h5"]))
    LP.SCHED[35].config[1].channels = copy(cellarray(["TVnr_ULMIX_21034_gNB_FAPI_s34.h5"]))
    LP.SCHED[35].config[2].channels = copy(cellarray(["TVnr_9311_gNB_FAPI_s0.h5","TVnr_ULMIX_21234_gNB_FAPI_s14.h5"]))
    LP.SCHED[36].config[1].channels = copy(cellarray(["TVnr_ULMIX_21035_gNB_FAPI_s35.h5"]))
    LP.SCHED[36].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_ULMIX_21235_gNB_FAPI_s15.h5"]))
    LP.SCHED[37].config[1].channels = copy(cellarray(["TVnr_DLMIX_20036_gNB_FAPI_s36.h5"]))
    LP.SCHED[37].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_DLMIX_20236_gNB_FAPI_s16.h5"]))
    LP.SCHED[38].config[1].channels = copy(cellarray(["TVnr_DLMIX_20037_gNB_FAPI_s37.h5"]))
    LP.SCHED[38].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_DLMIX_20237_gNB_FAPI_s17.h5"]))
    LP.SCHED[39].config[1].channels = copy(cellarray(["TVnr_DLMIX_20038_gNB_FAPI_s38.h5"]))
    LP.SCHED[39].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_DLMIX_20238_gNB_FAPI_s18.h5"]))
    LP.SCHED[40].config[1].channels = copy(cellarray(["TVnr_DLMIX_20039_gNB_FAPI_s39.h5"]))
    LP.SCHED[40].config[2].channels = copy(cellarray(["TVnr_DLMIX_20239_gNB_FAPI_s19.h5"]))
    return LP


@function
def case_633(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 3420-3508
    nCell = 3
    LP = struct()
    nSlot = 40
    LP.Cell_Configs = copy(cellarray(["TVnr_DLMIX_20000_gNB_FAPI_s0.h5","TVnr_DLMIX_20220_gNB_FAPI_s0.h5","TVnr_DLMIX_20240_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_ULMIX_21005_gNB_FAPI_s5.h5","TVnr_ULMIX_21225_gNB_FAPI_s5.h5","TVnr_ULMIX_21245_gNB_FAPI_s5.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_DLMIX_20000_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_DLMIX_20001_gNB_FAPI_s1.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_DLMIX_20002_gNB_FAPI_s2.h5"]))
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_ULMIX_21003_gNB_FAPI_s3.h5"]))
    LP.SCHED[4].config[2].channels = copy(cellarray(["TVnr_ULMIX_21223_gNB_FAPI_s3.h5"]))
    LP.SCHED[4].config[3].channels = copy(cellarray(["TVnr_ULMIX_21243_gNB_FAPI_s3.h5"]))
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_ULMIX_21004_gNB_FAPI_s4.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_ULMIX_21005_gNB_FAPI_s5.h5"]))
    LP.SCHED[7].config[1].channels = copy(cellarray(["TVnr_DLMIX_20006_gNB_FAPI_s6.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["TVnr_DLMIX_20007_gNB_FAPI_s7.h5"]))
    LP.SCHED[9].config[1].channels = copy(cellarray(["TVnr_DLMIX_20008_gNB_FAPI_s8.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_DLMIX_20009_gNB_FAPI_s9.h5"]))
    LP.SCHED[11].config[1].channels = copy(cellarray(["TVnr_DLMIX_20010_gNB_FAPI_s10.h5"]))
    LP.SCHED[12].config[1].channels = copy(cellarray(["TVnr_DLMIX_20011_gNB_FAPI_s11.h5"]))
    LP.SCHED[13].config[1].channels = copy(cellarray(["TVnr_DLMIX_20012_gNB_FAPI_s12.h5"]))
    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_ULMIX_21013_gNB_FAPI_s13.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_ULMIX_21014_gNB_FAPI_s14.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_ULMIX_21015_gNB_FAPI_s15.h5"]))
    LP.SCHED[17].config[1].channels = copy(cellarray(["TVnr_DLMIX_20016_gNB_FAPI_s16.h5"]))
    LP.SCHED[18].config[1].channels = copy(cellarray(["TVnr_DLMIX_20017_gNB_FAPI_s17.h5"]))
    LP.SCHED[19].config[1].channels = copy(cellarray(["TVnr_DLMIX_20018_gNB_FAPI_s18.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_DLMIX_20019_gNB_FAPI_s19.h5"]))
    LP.SCHED[21].config[1].channels = copy(cellarray(["TVnr_DLMIX_20020_gNB_FAPI_s20.h5"]))
    LP.SCHED[21].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_DLMIX_20220_gNB_FAPI_s0.h5"]))
    LP.SCHED[21].config[3].channels = copy(cellarray(["TVnr_9314_gNB_FAPI_s0.h5","TVnr_DLMIX_20240_gNB_FAPI_s0.h5"]))
    LP.SCHED[22].config[1].channels = copy(cellarray(["TVnr_DLMIX_20021_gNB_FAPI_s21.h5"]))
    LP.SCHED[22].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_DLMIX_20221_gNB_FAPI_s1.h5"]))
    LP.SCHED[22].config[3].channels = copy(cellarray(["TVnr_9314_gNB_FAPI_s0.h5","TVnr_DLMIX_20241_gNB_FAPI_s1.h5"]))
    LP.SCHED[23].config[1].channels = copy(cellarray(["TVnr_DLMIX_20022_gNB_FAPI_s22.h5"]))
    LP.SCHED[23].config[2].channels = copy(cellarray(["TVnr_DLMIX_20222_gNB_FAPI_s2.h5"]))
    LP.SCHED[23].config[3].channels = copy(cellarray(["TVnr_DLMIX_20242_gNB_FAPI_s2.h5"]))
    LP.SCHED[24].config[1].channels = copy(cellarray(["TVnr_ULMIX_21023_gNB_FAPI_s23.h5"]))
    LP.SCHED[24].config[2].channels = copy(cellarray(["TVnr_9311_gNB_FAPI_s0.h5"]))
    LP.SCHED[24].config[3].channels = copy(cellarray(["TVnr_9313_gNB_FAPI_s0.h5"]))
    LP.SCHED[25].config[1].channels = copy(cellarray(["TVnr_ULMIX_21024_gNB_FAPI_s24.h5"]))
    LP.SCHED[25].config[2].channels = copy(cellarray(["TVnr_9311_gNB_FAPI_s0.h5","TVnr_ULMIX_21224_gNB_FAPI_s4.h5"]))
    LP.SCHED[25].config[3].channels = copy(cellarray(["TVnr_9313_gNB_FAPI_s0.h5","TVnr_ULMIX_21244_gNB_FAPI_s4.h5"]))
    LP.SCHED[26].config[1].channels = copy(cellarray(["TVnr_ULMIX_21025_gNB_FAPI_s25.h5"]))
    LP.SCHED[26].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_ULMIX_21225_gNB_FAPI_s5.h5"]))
    LP.SCHED[26].config[3].channels = copy(cellarray(["TVnr_9314_gNB_FAPI_s0.h5","TVnr_ULMIX_21245_gNB_FAPI_s5.h5"]))
    LP.SCHED[27].config[1].channels = copy(cellarray(["TVnr_DLMIX_20026_gNB_FAPI_s26.h5"]))
    LP.SCHED[27].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_DLMIX_20226_gNB_FAPI_s6.h5"]))
    LP.SCHED[27].config[3].channels = copy(cellarray(["TVnr_9314_gNB_FAPI_s0.h5","TVnr_DLMIX_20246_gNB_FAPI_s6.h5"]))
    LP.SCHED[28].config[1].channels = copy(cellarray(["TVnr_DLMIX_20027_gNB_FAPI_s27.h5"]))
    LP.SCHED[28].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_DLMIX_20227_gNB_FAPI_s7.h5"]))
    LP.SCHED[28].config[3].channels = copy(cellarray(["TVnr_9314_gNB_FAPI_s0.h5","TVnr_DLMIX_20247_gNB_FAPI_s7.h5"]))
    LP.SCHED[29].config[1].channels = copy(cellarray(["TVnr_DLMIX_20028_gNB_FAPI_s28.h5"]))
    LP.SCHED[29].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_DLMIX_20228_gNB_FAPI_s8.h5"]))
    LP.SCHED[29].config[3].channels = copy(cellarray(["TVnr_9314_gNB_FAPI_s0.h5","TVnr_DLMIX_20248_gNB_FAPI_s8.h5"]))
    LP.SCHED[30].config[1].channels = copy(cellarray(["TVnr_DLMIX_20029_gNB_FAPI_s29.h5"]))
    LP.SCHED[30].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_DLMIX_20229_gNB_FAPI_s9.h5"]))
    LP.SCHED[30].config[3].channels = copy(cellarray(["TVnr_9314_gNB_FAPI_s0.h5","TVnr_DLMIX_20249_gNB_FAPI_s9.h5"]))
    LP.SCHED[31].config[1].channels = copy(cellarray(["TVnr_DLMIX_20030_gNB_FAPI_s30.h5"]))
    LP.SCHED[31].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_DLMIX_20230_gNB_FAPI_s10.h5"]))
    LP.SCHED[31].config[3].channels = copy(cellarray(["TVnr_9314_gNB_FAPI_s0.h5","TVnr_DLMIX_20250_gNB_FAPI_s10.h5"]))
    LP.SCHED[32].config[1].channels = copy(cellarray(["TVnr_DLMIX_20031_gNB_FAPI_s31.h5"]))
    LP.SCHED[32].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_DLMIX_20231_gNB_FAPI_s11.h5"]))
    LP.SCHED[32].config[3].channels = copy(cellarray(["TVnr_9314_gNB_FAPI_s0.h5","TVnr_DLMIX_20251_gNB_FAPI_s11.h5"]))
    LP.SCHED[33].config[1].channels = copy(cellarray(["TVnr_DLMIX_20032_gNB_FAPI_s32.h5"]))
    LP.SCHED[33].config[2].channels = copy(cellarray(["TVnr_DLMIX_20232_gNB_FAPI_s12.h5"]))
    LP.SCHED[33].config[3].channels = copy(cellarray(["TVnr_DLMIX_20252_gNB_FAPI_s12.h5"]))
    LP.SCHED[34].config[1].channels = copy(cellarray(["TVnr_ULMIX_21033_gNB_FAPI_s33.h5"]))
    LP.SCHED[34].config[2].channels = copy(cellarray(["TVnr_9311_gNB_FAPI_s0.h5"]))
    LP.SCHED[34].config[3].channels = copy(cellarray(["TVnr_9313_gNB_FAPI_s0.h5"]))
    LP.SCHED[35].config[1].channels = copy(cellarray(["TVnr_ULMIX_21034_gNB_FAPI_s34.h5"]))
    LP.SCHED[35].config[2].channels = copy(cellarray(["TVnr_9311_gNB_FAPI_s0.h5","TVnr_ULMIX_21234_gNB_FAPI_s14.h5"]))
    LP.SCHED[35].config[3].channels = copy(cellarray(["TVnr_9313_gNB_FAPI_s0.h5","TVnr_ULMIX_21254_gNB_FAPI_s14.h5"]))
    LP.SCHED[36].config[1].channels = copy(cellarray(["TVnr_ULMIX_21035_gNB_FAPI_s35.h5"]))
    LP.SCHED[36].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_ULMIX_21235_gNB_FAPI_s15.h5"]))
    LP.SCHED[36].config[3].channels = copy(cellarray(["TVnr_9314_gNB_FAPI_s0.h5","TVnr_ULMIX_21255_gNB_FAPI_s15.h5"]))
    LP.SCHED[37].config[1].channels = copy(cellarray(["TVnr_DLMIX_20036_gNB_FAPI_s36.h5"]))
    LP.SCHED[37].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_DLMIX_20236_gNB_FAPI_s16.h5"]))
    LP.SCHED[37].config[3].channels = copy(cellarray(["TVnr_9314_gNB_FAPI_s0.h5","TVnr_DLMIX_20256_gNB_FAPI_s16.h5"]))
    LP.SCHED[38].config[1].channels = copy(cellarray(["TVnr_DLMIX_20037_gNB_FAPI_s37.h5"]))
    LP.SCHED[38].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_DLMIX_20237_gNB_FAPI_s17.h5"]))
    LP.SCHED[38].config[3].channels = copy(cellarray(["TVnr_9314_gNB_FAPI_s0.h5","TVnr_DLMIX_20257_gNB_FAPI_s17.h5"]))
    LP.SCHED[39].config[1].channels = copy(cellarray(["TVnr_DLMIX_20038_gNB_FAPI_s38.h5"]))
    LP.SCHED[39].config[2].channels = copy(cellarray(["TVnr_9312_gNB_FAPI_s0.h5","TVnr_DLMIX_20238_gNB_FAPI_s18.h5"]))
    LP.SCHED[39].config[3].channels = copy(cellarray(["TVnr_9314_gNB_FAPI_s0.h5","TVnr_DLMIX_20258_gNB_FAPI_s18.h5"]))
    LP.SCHED[40].config[1].channels = copy(cellarray(["TVnr_DLMIX_20039_gNB_FAPI_s39.h5"]))
    LP.SCHED[40].config[2].channels = copy(cellarray(["TVnr_DLMIX_20239_gNB_FAPI_s19.h5"]))
    LP.SCHED[40].config[3].channels = copy(cellarray(["TVnr_DLMIX_20259_gNB_FAPI_s19.h5"]))
    return LP


@function
def case_634(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 3510-3589
    # SRS in slot 3 with 8 PDUs, PXSCH in slot 20~39
    nCell = 3
    LP = struct()
    nSlot = 40
    LP.Cell_Configs = copy(cellarray(["TVnr_DLMIX_20460_gNB_FAPI_s0.h5","TVnr_DLMIX_20480_gNB_FAPI_s0.h5","TVnr_DLMIX_20500_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_ULMIX_21425_gNB_FAPI_s25.h5","TVnr_ULMIX_21445_gNB_FAPI_s25.h5","TVnr_ULMIX_21465_gNB_FAPI_s25.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)

    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_ULMIX_21433_gNB_FAPI_s3.h5"]))

    LP.SCHED[4].config[2].channels = copy(cellarray(["TVnr_ULMIX_21453_gNB_FAPI_s3.h5"]))
    LP.SCHED[4].config[3].channels = copy(cellarray(["TVnr_ULMIX_21473_gNB_FAPI_s3.h5"]))

    LP.SCHED[21].config[1].channels = copy(cellarray(["TVnr_9336_gNB_FAPI_s0.h5","TVnr_DLMIX_20460_gNB_FAPI_s0.h5"]))
    LP.SCHED[21].config[2].channels = copy(cellarray(["TVnr_9338_gNB_FAPI_s0.h5","TVnr_DLMIX_20480_gNB_FAPI_s0.h5"]))
    LP.SCHED[21].config[3].channels = copy(cellarray(["TVnr_9340_gNB_FAPI_s0.h5","TVnr_DLMIX_20500_gNB_FAPI_s0.h5"]))
    LP.SCHED[22].config[1].channels = copy(cellarray(["TVnr_9336_gNB_FAPI_s0.h5","TVnr_DLMIX_20461_gNB_FAPI_s1.h5"]))
    LP.SCHED[22].config[2].channels = copy(cellarray(["TVnr_9338_gNB_FAPI_s0.h5","TVnr_DLMIX_20481_gNB_FAPI_s1.h5"]))
    LP.SCHED[22].config[3].channels = copy(cellarray(["TVnr_9340_gNB_FAPI_s0.h5","TVnr_DLMIX_20501_gNB_FAPI_s1.h5"]))
    LP.SCHED[23].config[1].channels = copy(cellarray(["TVnr_DLMIX_20462_gNB_FAPI_s2.h5"]))
    LP.SCHED[23].config[2].channels = copy(cellarray(["TVnr_DLMIX_20482_gNB_FAPI_s2.h5"]))
    LP.SCHED[23].config[3].channels = copy(cellarray(["TVnr_DLMIX_20502_gNB_FAPI_s2.h5"]))

    LP.SCHED[24].config[1].channels = copy(cellarray(["TVnr_9335_gNB_FAPI_s0.h5"]))
    LP.SCHED[24].config[2].channels = copy(cellarray(["TVnr_9337_gNB_FAPI_s0.h5"]))
    LP.SCHED[24].config[3].channels = copy(cellarray(["TVnr_9339_gNB_FAPI_s0.h5"]))
    LP.SCHED[25].config[1].channels = copy(cellarray(["TVnr_9335_gNB_FAPI_s0.h5","TVnr_ULMIX_21424_gNB_FAPI_s24.h5"]))
    LP.SCHED[25].config[2].channels = copy(cellarray(["TVnr_9337_gNB_FAPI_s0.h5","TVnr_ULMIX_21444_gNB_FAPI_s24.h5"]))
    LP.SCHED[25].config[3].channels = copy(cellarray(["TVnr_9339_gNB_FAPI_s0.h5","TVnr_ULMIX_21464_gNB_FAPI_s24.h5"]))
    LP.SCHED[26].config[1].channels = copy(cellarray(["TVnr_9336_gNB_FAPI_s0.h5","TVnr_ULMIX_21425_gNB_FAPI_s25.h5"]))
    LP.SCHED[26].config[2].channels = copy(cellarray(["TVnr_9338_gNB_FAPI_s0.h5","TVnr_ULMIX_21445_gNB_FAPI_s25.h5"]))
    LP.SCHED[26].config[3].channels = copy(cellarray(["TVnr_9340_gNB_FAPI_s0.h5","TVnr_ULMIX_21465_gNB_FAPI_s25.h5"]))

    LP.SCHED[27].config[1].channels = copy(cellarray(["TVnr_9336_gNB_FAPI_s0.h5","TVnr_DLMIX_20466_gNB_FAPI_s6.h5"]))
    LP.SCHED[27].config[2].channels = copy(cellarray(["TVnr_9338_gNB_FAPI_s0.h5","TVnr_DLMIX_20486_gNB_FAPI_s6.h5"]))
    LP.SCHED[27].config[3].channels = copy(cellarray(["TVnr_9340_gNB_FAPI_s0.h5","TVnr_DLMIX_20506_gNB_FAPI_s6.h5"]))
    LP.SCHED[28].config[1].channels = copy(cellarray(["TVnr_9336_gNB_FAPI_s0.h5","TVnr_DLMIX_20467_gNB_FAPI_s7.h5"]))
    LP.SCHED[28].config[2].channels = copy(cellarray(["TVnr_9338_gNB_FAPI_s0.h5","TVnr_DLMIX_20487_gNB_FAPI_s7.h5"]))
    LP.SCHED[28].config[3].channels = copy(cellarray(["TVnr_9340_gNB_FAPI_s0.h5","TVnr_DLMIX_20507_gNB_FAPI_s7.h5"]))
    LP.SCHED[29].config[1].channels = copy(cellarray(["TVnr_9336_gNB_FAPI_s0.h5","TVnr_DLMIX_20468_gNB_FAPI_s8.h5"]))
    LP.SCHED[29].config[2].channels = copy(cellarray(["TVnr_9338_gNB_FAPI_s0.h5","TVnr_DLMIX_20488_gNB_FAPI_s8.h5"]))
    LP.SCHED[29].config[3].channels = copy(cellarray(["TVnr_9340_gNB_FAPI_s0.h5","TVnr_DLMIX_20508_gNB_FAPI_s8.h5"]))
    LP.SCHED[30].config[1].channels = copy(cellarray(["TVnr_9336_gNB_FAPI_s0.h5","TVnr_DLMIX_20469_gNB_FAPI_s9.h5"]))
    LP.SCHED[30].config[2].channels = copy(cellarray(["TVnr_9338_gNB_FAPI_s0.h5","TVnr_DLMIX_20489_gNB_FAPI_s9.h5"]))
    LP.SCHED[30].config[3].channels = copy(cellarray(["TVnr_9340_gNB_FAPI_s0.h5","TVnr_DLMIX_20509_gNB_FAPI_s9.h5"]))

    LP.SCHED[31].config[1].channels = copy(cellarray(["TVnr_9336_gNB_FAPI_s0.h5","TVnr_DLMIX_20470_gNB_FAPI_s10.h5"]))
    LP.SCHED[31].config[2].channels = copy(cellarray(["TVnr_9338_gNB_FAPI_s0.h5","TVnr_DLMIX_20490_gNB_FAPI_s10.h5"]))
    LP.SCHED[31].config[3].channels = copy(cellarray(["TVnr_9340_gNB_FAPI_s0.h5","TVnr_DLMIX_20510_gNB_FAPI_s10.h5"]))
    LP.SCHED[32].config[1].channels = copy(cellarray(["TVnr_9336_gNB_FAPI_s0.h5","TVnr_DLMIX_20471_gNB_FAPI_s11.h5"]))
    LP.SCHED[32].config[2].channels = copy(cellarray(["TVnr_9338_gNB_FAPI_s0.h5","TVnr_DLMIX_20491_gNB_FAPI_s11.h5"]))
    LP.SCHED[32].config[3].channels = copy(cellarray(["TVnr_9340_gNB_FAPI_s0.h5","TVnr_DLMIX_20511_gNB_FAPI_s11.h5"]))
    LP.SCHED[33].config[1].channels = copy(cellarray(["TVnr_DLMIX_20472_gNB_FAPI_s12.h5"]))
    LP.SCHED[33].config[2].channels = copy(cellarray(["TVnr_DLMIX_20492_gNB_FAPI_s12.h5"]))
    LP.SCHED[33].config[3].channels = copy(cellarray(["TVnr_DLMIX_20512_gNB_FAPI_s12.h5"]))

    LP.SCHED[34].config[1].channels = copy(cellarray(["TVnr_9335_gNB_FAPI_s0.h5"]))
    LP.SCHED[34].config[2].channels = copy(cellarray(["TVnr_9337_gNB_FAPI_s0.h5"]))
    LP.SCHED[34].config[3].channels = copy(cellarray(["TVnr_9339_gNB_FAPI_s0.h5"]))
    LP.SCHED[35].config[1].channels = copy(cellarray(["TVnr_9335_gNB_FAPI_s0.h5","TVnr_ULMIX_21434_gNB_FAPI_s34.h5"]))
    LP.SCHED[35].config[2].channels = copy(cellarray(["TVnr_9337_gNB_FAPI_s0.h5","TVnr_ULMIX_21454_gNB_FAPI_s34.h5"]))
    LP.SCHED[35].config[3].channels = copy(cellarray(["TVnr_9339_gNB_FAPI_s0.h5","TVnr_ULMIX_21474_gNB_FAPI_s34.h5"]))
    LP.SCHED[36].config[1].channels = copy(cellarray(["TVnr_9336_gNB_FAPI_s0.h5","TVnr_ULMIX_21435_gNB_FAPI_s35.h5"]))
    LP.SCHED[36].config[2].channels = copy(cellarray(["TVnr_9338_gNB_FAPI_s0.h5","TVnr_ULMIX_21455_gNB_FAPI_s35.h5"]))
    LP.SCHED[36].config[3].channels = copy(cellarray(["TVnr_9340_gNB_FAPI_s0.h5","TVnr_ULMIX_21475_gNB_FAPI_s35.h5"]))

    LP.SCHED[37].config[1].channels = copy(cellarray(["TVnr_9336_gNB_FAPI_s0.h5","TVnr_DLMIX_20476_gNB_FAPI_s16.h5"]))
    LP.SCHED[37].config[2].channels = copy(cellarray(["TVnr_9338_gNB_FAPI_s0.h5","TVnr_DLMIX_20496_gNB_FAPI_s16.h5"]))
    LP.SCHED[37].config[3].channels = copy(cellarray(["TVnr_9340_gNB_FAPI_s0.h5","TVnr_DLMIX_20516_gNB_FAPI_s16.h5"]))
    LP.SCHED[38].config[1].channels = copy(cellarray(["TVnr_9336_gNB_FAPI_s0.h5","TVnr_DLMIX_20477_gNB_FAPI_s17.h5"]))
    LP.SCHED[38].config[2].channels = copy(cellarray(["TVnr_9338_gNB_FAPI_s0.h5","TVnr_DLMIX_20497_gNB_FAPI_s17.h5"]))
    LP.SCHED[38].config[3].channels = copy(cellarray(["TVnr_9340_gNB_FAPI_s0.h5","TVnr_DLMIX_20517_gNB_FAPI_s17.h5"]))
    LP.SCHED[39].config[1].channels = copy(cellarray(["TVnr_9336_gNB_FAPI_s0.h5","TVnr_DLMIX_20478_gNB_FAPI_s18.h5"]))
    LP.SCHED[39].config[2].channels = copy(cellarray(["TVnr_9338_gNB_FAPI_s0.h5","TVnr_DLMIX_20498_gNB_FAPI_s18.h5"]))
    LP.SCHED[39].config[3].channels = copy(cellarray(["TVnr_9340_gNB_FAPI_s0.h5","TVnr_DLMIX_20518_gNB_FAPI_s18.h5"]))
    LP.SCHED[40].config[1].channels = copy(cellarray(["TVnr_DLMIX_20479_gNB_FAPI_s19.h5"]))
    LP.SCHED[40].config[2].channels = copy(cellarray(["TVnr_DLMIX_20499_gNB_FAPI_s19.h5"]))
    LP.SCHED[40].config[3].channels = copy(cellarray(["TVnr_DLMIX_20519_gNB_FAPI_s19.h5"]))
    return LP


@function
def case_635(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 3591-3670
    # SRS in slot 3 with 16 PDUs, PXSCH in slot 20~39
    nCell = 3
    LP = struct()
    nSlot = 40
    LP.Cell_Configs = copy(cellarray(["TVnr_DLMIX_20400_gNB_FAPI_s0.h5","TVnr_DLMIX_20420_gNB_FAPI_s0.h5","TVnr_DLMIX_20440_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_ULMIX_21425_gNB_FAPI_s25.h5","TVnr_ULMIX_21445_gNB_FAPI_s25.h5","TVnr_ULMIX_21465_gNB_FAPI_s25.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)

    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_ULMIX_21423_gNB_FAPI_s3.h5"]))

    LP.SCHED[4].config[2].channels = copy(cellarray(["TVnr_ULMIX_21443_gNB_FAPI_s3.h5"]))
    LP.SCHED[4].config[3].channels = copy(cellarray(["TVnr_ULMIX_21463_gNB_FAPI_s3.h5"]))

    LP.SCHED[21].config[1].channels = copy(cellarray(["TVnr_9330_gNB_FAPI_s0.h5","TVnr_DLMIX_20400_gNB_FAPI_s0.h5"]))
    LP.SCHED[21].config[2].channels = copy(cellarray(["TVnr_9332_gNB_FAPI_s0.h5","TVnr_DLMIX_20420_gNB_FAPI_s0.h5"]))
    LP.SCHED[21].config[3].channels = copy(cellarray(["TVnr_9334_gNB_FAPI_s0.h5","TVnr_DLMIX_20440_gNB_FAPI_s0.h5"]))
    LP.SCHED[22].config[1].channels = copy(cellarray(["TVnr_9330_gNB_FAPI_s0.h5","TVnr_DLMIX_20401_gNB_FAPI_s1.h5"]))
    LP.SCHED[22].config[2].channels = copy(cellarray(["TVnr_9332_gNB_FAPI_s0.h5","TVnr_DLMIX_20421_gNB_FAPI_s1.h5"]))
    LP.SCHED[22].config[3].channels = copy(cellarray(["TVnr_9334_gNB_FAPI_s0.h5","TVnr_DLMIX_20441_gNB_FAPI_s1.h5"]))
    LP.SCHED[23].config[1].channels = copy(cellarray(["TVnr_DLMIX_20402_gNB_FAPI_s2.h5"]))
    LP.SCHED[23].config[2].channels = copy(cellarray(["TVnr_DLMIX_20422_gNB_FAPI_s2.h5"]))
    LP.SCHED[23].config[3].channels = copy(cellarray(["TVnr_DLMIX_20442_gNB_FAPI_s2.h5"]))

    LP.SCHED[24].config[1].channels = copy(cellarray(["TVnr_9329_gNB_FAPI_s0.h5"]))
    LP.SCHED[24].config[2].channels = copy(cellarray(["TVnr_9331_gNB_FAPI_s0.h5"]))
    LP.SCHED[24].config[3].channels = copy(cellarray(["TVnr_9333_gNB_FAPI_s0.h5"]))
    LP.SCHED[25].config[1].channels = copy(cellarray(["TVnr_9329_gNB_FAPI_s0.h5","TVnr_ULMIX_21424_gNB_FAPI_s24.h5"]))
    LP.SCHED[25].config[2].channels = copy(cellarray(["TVnr_9331_gNB_FAPI_s0.h5","TVnr_ULMIX_21444_gNB_FAPI_s24.h5"]))
    LP.SCHED[25].config[3].channels = copy(cellarray(["TVnr_9333_gNB_FAPI_s0.h5","TVnr_ULMIX_21464_gNB_FAPI_s24.h5"]))
    LP.SCHED[26].config[1].channels = copy(cellarray(["TVnr_9330_gNB_FAPI_s0.h5","TVnr_ULMIX_21425_gNB_FAPI_s25.h5"]))
    LP.SCHED[26].config[2].channels = copy(cellarray(["TVnr_9332_gNB_FAPI_s0.h5","TVnr_ULMIX_21445_gNB_FAPI_s25.h5"]))
    LP.SCHED[26].config[3].channels = copy(cellarray(["TVnr_9334_gNB_FAPI_s0.h5","TVnr_ULMIX_21465_gNB_FAPI_s25.h5"]))

    LP.SCHED[27].config[1].channels = copy(cellarray(["TVnr_9330_gNB_FAPI_s0.h5","TVnr_DLMIX_20406_gNB_FAPI_s6.h5"]))
    LP.SCHED[27].config[2].channels = copy(cellarray(["TVnr_9332_gNB_FAPI_s0.h5","TVnr_DLMIX_20426_gNB_FAPI_s6.h5"]))
    LP.SCHED[27].config[3].channels = copy(cellarray(["TVnr_9334_gNB_FAPI_s0.h5","TVnr_DLMIX_20446_gNB_FAPI_s6.h5"]))
    LP.SCHED[28].config[1].channels = copy(cellarray(["TVnr_9330_gNB_FAPI_s0.h5","TVnr_DLMIX_20407_gNB_FAPI_s7.h5"]))
    LP.SCHED[28].config[2].channels = copy(cellarray(["TVnr_9332_gNB_FAPI_s0.h5","TVnr_DLMIX_20427_gNB_FAPI_s7.h5"]))
    LP.SCHED[28].config[3].channels = copy(cellarray(["TVnr_9334_gNB_FAPI_s0.h5","TVnr_DLMIX_20447_gNB_FAPI_s7.h5"]))
    LP.SCHED[29].config[1].channels = copy(cellarray(["TVnr_9330_gNB_FAPI_s0.h5","TVnr_DLMIX_20408_gNB_FAPI_s8.h5"]))
    LP.SCHED[29].config[2].channels = copy(cellarray(["TVnr_9332_gNB_FAPI_s0.h5","TVnr_DLMIX_20428_gNB_FAPI_s8.h5"]))
    LP.SCHED[29].config[3].channels = copy(cellarray(["TVnr_9334_gNB_FAPI_s0.h5","TVnr_DLMIX_20448_gNB_FAPI_s8.h5"]))
    LP.SCHED[30].config[1].channels = copy(cellarray(["TVnr_9330_gNB_FAPI_s0.h5","TVnr_DLMIX_20409_gNB_FAPI_s9.h5"]))
    LP.SCHED[30].config[2].channels = copy(cellarray(["TVnr_9332_gNB_FAPI_s0.h5","TVnr_DLMIX_20429_gNB_FAPI_s9.h5"]))
    LP.SCHED[30].config[3].channels = copy(cellarray(["TVnr_9334_gNB_FAPI_s0.h5","TVnr_DLMIX_20449_gNB_FAPI_s9.h5"]))

    LP.SCHED[31].config[1].channels = copy(cellarray(["TVnr_9330_gNB_FAPI_s0.h5","TVnr_DLMIX_20410_gNB_FAPI_s10.h5"]))
    LP.SCHED[31].config[2].channels = copy(cellarray(["TVnr_9332_gNB_FAPI_s0.h5","TVnr_DLMIX_20430_gNB_FAPI_s10.h5"]))
    LP.SCHED[31].config[3].channels = copy(cellarray(["TVnr_9334_gNB_FAPI_s0.h5","TVnr_DLMIX_20450_gNB_FAPI_s10.h5"]))
    LP.SCHED[32].config[1].channels = copy(cellarray(["TVnr_9330_gNB_FAPI_s0.h5","TVnr_DLMIX_20411_gNB_FAPI_s11.h5"]))
    LP.SCHED[32].config[2].channels = copy(cellarray(["TVnr_9332_gNB_FAPI_s0.h5","TVnr_DLMIX_20431_gNB_FAPI_s11.h5"]))
    LP.SCHED[32].config[3].channels = copy(cellarray(["TVnr_9334_gNB_FAPI_s0.h5","TVnr_DLMIX_20451_gNB_FAPI_s11.h5"]))
    LP.SCHED[33].config[1].channels = copy(cellarray(["TVnr_DLMIX_20412_gNB_FAPI_s12.h5"]))
    LP.SCHED[33].config[2].channels = copy(cellarray(["TVnr_DLMIX_20432_gNB_FAPI_s12.h5"]))
    LP.SCHED[33].config[3].channels = copy(cellarray(["TVnr_DLMIX_20452_gNB_FAPI_s12.h5"]))

    LP.SCHED[34].config[1].channels = copy(cellarray(["TVnr_9329_gNB_FAPI_s0.h5"]))
    LP.SCHED[34].config[2].channels = copy(cellarray(["TVnr_9331_gNB_FAPI_s0.h5"]))
    LP.SCHED[34].config[3].channels = copy(cellarray(["TVnr_9333_gNB_FAPI_s0.h5"]))
    LP.SCHED[35].config[1].channels = copy(cellarray(["TVnr_9329_gNB_FAPI_s0.h5","TVnr_ULMIX_21434_gNB_FAPI_s34.h5"]))
    LP.SCHED[35].config[2].channels = copy(cellarray(["TVnr_9331_gNB_FAPI_s0.h5","TVnr_ULMIX_21454_gNB_FAPI_s34.h5"]))
    LP.SCHED[35].config[3].channels = copy(cellarray(["TVnr_9333_gNB_FAPI_s0.h5","TVnr_ULMIX_21474_gNB_FAPI_s34.h5"]))
    LP.SCHED[36].config[1].channels = copy(cellarray(["TVnr_9330_gNB_FAPI_s0.h5","TVnr_ULMIX_21435_gNB_FAPI_s35.h5"]))
    LP.SCHED[36].config[2].channels = copy(cellarray(["TVnr_9332_gNB_FAPI_s0.h5","TVnr_ULMIX_21455_gNB_FAPI_s35.h5"]))
    LP.SCHED[36].config[3].channels = copy(cellarray(["TVnr_9334_gNB_FAPI_s0.h5","TVnr_ULMIX_21475_gNB_FAPI_s35.h5"]))

    LP.SCHED[37].config[1].channels = copy(cellarray(["TVnr_9330_gNB_FAPI_s0.h5","TVnr_DLMIX_20416_gNB_FAPI_s16.h5"]))
    LP.SCHED[37].config[2].channels = copy(cellarray(["TVnr_9332_gNB_FAPI_s0.h5","TVnr_DLMIX_20436_gNB_FAPI_s16.h5"]))
    LP.SCHED[37].config[3].channels = copy(cellarray(["TVnr_9334_gNB_FAPI_s0.h5","TVnr_DLMIX_20456_gNB_FAPI_s16.h5"]))
    LP.SCHED[38].config[1].channels = copy(cellarray(["TVnr_9330_gNB_FAPI_s0.h5","TVnr_DLMIX_20417_gNB_FAPI_s17.h5"]))
    LP.SCHED[38].config[2].channels = copy(cellarray(["TVnr_9332_gNB_FAPI_s0.h5","TVnr_DLMIX_20437_gNB_FAPI_s17.h5"]))
    LP.SCHED[38].config[3].channels = copy(cellarray(["TVnr_9334_gNB_FAPI_s0.h5","TVnr_DLMIX_20457_gNB_FAPI_s17.h5"]))
    LP.SCHED[39].config[1].channels = copy(cellarray(["TVnr_9330_gNB_FAPI_s0.h5","TVnr_DLMIX_20418_gNB_FAPI_s18.h5"]))
    LP.SCHED[39].config[2].channels = copy(cellarray(["TVnr_9332_gNB_FAPI_s0.h5","TVnr_DLMIX_20438_gNB_FAPI_s18.h5"]))
    LP.SCHED[39].config[3].channels = copy(cellarray(["TVnr_9334_gNB_FAPI_s0.h5","TVnr_DLMIX_20458_gNB_FAPI_s18.h5"]))
    LP.SCHED[40].config[1].channels = copy(cellarray(["TVnr_DLMIX_20419_gNB_FAPI_s19.h5"]))
    LP.SCHED[40].config[2].channels = copy(cellarray(["TVnr_DLMIX_20439_gNB_FAPI_s19.h5"]))
    LP.SCHED[40].config[3].channels = copy(cellarray(["TVnr_DLMIX_20459_gNB_FAPI_s19.h5"]))
    return LP


@function
def case_636(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 3672-3805
    # reusing 100 MHz TVs from 90624 for Cell 0; 40 MHz TVs from 90627 for Cell 1 and Cell 2, no SSB for CA, fill 20 PRBs with PDSCH in slot 0/1/2
    nCell = 3
    LP = struct()
    nSlot = 40
    LP.Cell_Configs = copy(cellarray(["TVnr_DLMIX_20560_gNB_FAPI_s0.h5","TVnr_DLMIX_20644_gNB_FAPI_s0.h5","TVnr_DLMIX_20644_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_ULMIX_21525_gNB_FAPI_s5.h5","TVnr_ULMIX_21585_gNB_FAPI_s5.h5","TVnr_ULMIX_21585_gNB_FAPI_s5.h5"]))
    LP.config_static_harq_proc_id = copy(1)

    LP = init_launchPattern(LP, nSlot, nCell)

    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_9364_gNB_FAPI_s0.h5","TVnr_DLMIX_20560_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_9364_gNB_FAPI_s0.h5","TVnr_DLMIX_20561_gNB_FAPI_s1.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20562_gNB_FAPI_s2.h5"]))
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_9357_gNB_FAPI_s0.h5","TVnr_DLMIX_20563_gNB_FAPI_s3.h5","TVnr_ULMIX_21523_gNB_FAPI_s3.h5"]))
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_9355_gNB_FAPI_s0.h5","TVnr_ULMIX_21524_gNB_FAPI_s4.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_ULMIX_21525_gNB_FAPI_s5.h5"]))
    LP.SCHED[7].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20566_gNB_FAPI_s6.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20567_gNB_FAPI_s7.h5"]))
    LP.SCHED[9].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20568_gNB_FAPI_s8.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20569_gNB_FAPI_s9.h5"]))
    LP.SCHED[11].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20570_gNB_FAPI_s10.h5"]))
    LP.SCHED[12].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20571_gNB_FAPI_s11.h5"]))
    LP.SCHED[13].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20572_gNB_FAPI_s12.h5"]))
    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_9357_gNB_FAPI_s0.h5","TVnr_DLMIX_20573_gNB_FAPI_s13.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_9355_gNB_FAPI_s0.h5","TVnr_ULMIX_21534_gNB_FAPI_s14.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_ULMIX_21535_gNB_FAPI_s15.h5"]))
    LP.SCHED[17].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20576_gNB_FAPI_s16.h5"]))
    LP.SCHED[18].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20577_gNB_FAPI_s17.h5"]))
    LP.SCHED[19].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20578_gNB_FAPI_s18.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20579_gNB_FAPI_s19.h5"]))
    LP.SCHED[21].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20580_gNB_FAPI_s0.h5"]))
    LP.SCHED[22].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20581_gNB_FAPI_s1.h5"]))
    LP.SCHED[23].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20582_gNB_FAPI_s2.h5"]))
    LP.SCHED[24].config[1].channels = copy(cellarray(["TVnr_9357_gNB_FAPI_s0.h5","TVnr_DLMIX_20583_gNB_FAPI_s3.h5","TVnr_ULMIX_21533_gNB_FAPI_s3.h5"]))
    LP.SCHED[25].config[1].channels = copy(cellarray(["TVnr_9355_gNB_FAPI_s0.h5","TVnr_ULMIX_21524_gNB_FAPI_s4.h5"]))
    LP.SCHED[26].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_ULMIX_21525_gNB_FAPI_s5.h5"]))
    LP.SCHED[27].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20586_gNB_FAPI_s6.h5"]))
    LP.SCHED[28].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20587_gNB_FAPI_s7.h5"]))
    LP.SCHED[29].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20588_gNB_FAPI_s8.h5"]))
    LP.SCHED[30].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20589_gNB_FAPI_s9.h5"]))
    LP.SCHED[31].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20590_gNB_FAPI_s10.h5"]))
    LP.SCHED[32].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20591_gNB_FAPI_s11.h5"]))
    LP.SCHED[33].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20592_gNB_FAPI_s12.h5"]))
    LP.SCHED[34].config[1].channels = copy(cellarray(["TVnr_9357_gNB_FAPI_s0.h5","TVnr_DLMIX_20593_gNB_FAPI_s13.h5"]))
    LP.SCHED[35].config[1].channels = copy(cellarray(["TVnr_9355_gNB_FAPI_s0.h5","TVnr_ULMIX_21534_gNB_FAPI_s14.h5"]))
    LP.SCHED[36].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_ULMIX_21535_gNB_FAPI_s15.h5"]))
    LP.SCHED[37].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20596_gNB_FAPI_s16.h5"]))
    LP.SCHED[38].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20597_gNB_FAPI_s17.h5"]))
    LP.SCHED[39].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20598_gNB_FAPI_s18.h5"]))
    LP.SCHED[40].config[1].channels = copy(cellarray(["TVnr_9364_gNB_FAPI_s0.h5","TVnr_DLMIX_20599_gNB_FAPI_s19.h5"]))

    LP.SCHED[1].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20644_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20654_gNB_FAPI_s1.h5"]))
    LP.SCHED[3].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20655_gNB_FAPI_s2.h5"]))
    LP.SCHED[4].config[2].channels = copy(cellarray(["TVnr_9369_gNB_FAPI_s0.h5","TVnr_DLMIX_20643_gNB_FAPI_s3.h5","TVnr_ULMIX_21583_gNB_FAPI_s3.h5"]))
    LP.SCHED[5].config[2].channels = copy(cellarray(["TVnr_9371_gNB_FAPI_s0.h5","TVnr_ULMIX_21584_gNB_FAPI_s4.h5"]))
    LP.SCHED[6].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_ULMIX_21585_gNB_FAPI_s5.h5"]))
    LP.SCHED[7].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20646_gNB_FAPI_s6.h5"]))
    LP.SCHED[8].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20647_gNB_FAPI_s7.h5"]))
    LP.SCHED[9].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20648_gNB_FAPI_s8.h5"]))
    LP.SCHED[10].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20649_gNB_FAPI_s9.h5"]))
    LP.SCHED[11].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20650_gNB_FAPI_s10.h5"]))
    LP.SCHED[12].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20651_gNB_FAPI_s11.h5"]))
    LP.SCHED[13].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20652_gNB_FAPI_s12.h5"]))
    LP.SCHED[14].config[2].channels = copy(cellarray(["TVnr_9369_gNB_FAPI_s0.h5","TVnr_DLMIX_20653_gNB_FAPI_s13.h5"]))
    LP.SCHED[15].config[2].channels = copy(cellarray(["TVnr_9371_gNB_FAPI_s0.h5","TVnr_ULMIX_21594_gNB_FAPI_s14.h5"]))
    LP.SCHED[16].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_ULMIX_21595_gNB_FAPI_s15.h5"]))
    LP.SCHED[17].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20656_gNB_FAPI_s16.h5"]))
    LP.SCHED[18].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20657_gNB_FAPI_s17.h5"]))
    LP.SCHED[19].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20658_gNB_FAPI_s18.h5"]))
    LP.SCHED[20].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20659_gNB_FAPI_s19.h5"]))
    LP.SCHED[21].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20660_gNB_FAPI_s0.h5"]))
    LP.SCHED[22].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20661_gNB_FAPI_s1.h5"]))
    LP.SCHED[23].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20662_gNB_FAPI_s2.h5"]))
    LP.SCHED[24].config[2].channels = copy(cellarray(["TVnr_9369_gNB_FAPI_s0.h5","TVnr_DLMIX_20663_gNB_FAPI_s3.h5","TVnr_ULMIX_21593_gNB_FAPI_s3.h5"]))
    LP.SCHED[25].config[2].channels = copy(cellarray(["TVnr_9371_gNB_FAPI_s0.h5","TVnr_ULMIX_21584_gNB_FAPI_s4.h5"]))
    LP.SCHED[26].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_ULMIX_21585_gNB_FAPI_s5.h5"]))
    LP.SCHED[27].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20666_gNB_FAPI_s6.h5"]))
    LP.SCHED[28].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20667_gNB_FAPI_s7.h5"]))
    LP.SCHED[29].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20668_gNB_FAPI_s8.h5"]))
    LP.SCHED[30].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20669_gNB_FAPI_s9.h5"]))
    LP.SCHED[31].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20670_gNB_FAPI_s10.h5"]))
    LP.SCHED[32].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20671_gNB_FAPI_s11.h5"]))
    LP.SCHED[33].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20672_gNB_FAPI_s12.h5"]))
    LP.SCHED[34].config[2].channels = copy(cellarray(["TVnr_9369_gNB_FAPI_s0.h5","TVnr_DLMIX_20673_gNB_FAPI_s13.h5"]))
    LP.SCHED[35].config[2].channels = copy(cellarray(["TVnr_9371_gNB_FAPI_s0.h5","TVnr_ULMIX_21594_gNB_FAPI_s14.h5"]))
    LP.SCHED[36].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_ULMIX_21595_gNB_FAPI_s15.h5"]))
    LP.SCHED[37].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20676_gNB_FAPI_s16.h5"]))
    LP.SCHED[38].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20677_gNB_FAPI_s17.h5"]))
    LP.SCHED[39].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20678_gNB_FAPI_s18.h5"]))
    LP.SCHED[40].config[2].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20679_gNB_FAPI_s19.h5"]))

    LP.SCHED[1].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20644_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20654_gNB_FAPI_s1.h5"]))
    LP.SCHED[3].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20655_gNB_FAPI_s2.h5"]))
    LP.SCHED[4].config[3].channels = copy(cellarray(["TVnr_9369_gNB_FAPI_s0.h5","TVnr_DLMIX_20643_gNB_FAPI_s3.h5","TVnr_ULMIX_21583_gNB_FAPI_s3.h5"]))
    LP.SCHED[5].config[3].channels = copy(cellarray(["TVnr_9371_gNB_FAPI_s0.h5","TVnr_ULMIX_21584_gNB_FAPI_s4.h5"]))
    LP.SCHED[6].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_ULMIX_21585_gNB_FAPI_s5.h5"]))
    LP.SCHED[7].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20646_gNB_FAPI_s6.h5"]))
    LP.SCHED[8].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20647_gNB_FAPI_s7.h5"]))
    LP.SCHED[9].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20648_gNB_FAPI_s8.h5"]))
    LP.SCHED[10].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20649_gNB_FAPI_s9.h5"]))
    LP.SCHED[11].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20650_gNB_FAPI_s10.h5"]))
    LP.SCHED[12].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20651_gNB_FAPI_s11.h5"]))
    LP.SCHED[13].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20652_gNB_FAPI_s12.h5"]))
    LP.SCHED[14].config[3].channels = copy(cellarray(["TVnr_9369_gNB_FAPI_s0.h5","TVnr_DLMIX_20653_gNB_FAPI_s13.h5"]))
    LP.SCHED[15].config[3].channels = copy(cellarray(["TVnr_9371_gNB_FAPI_s0.h5","TVnr_ULMIX_21594_gNB_FAPI_s14.h5"]))
    LP.SCHED[16].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_ULMIX_21595_gNB_FAPI_s15.h5"]))
    LP.SCHED[17].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20656_gNB_FAPI_s16.h5"]))
    LP.SCHED[18].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20657_gNB_FAPI_s17.h5"]))
    LP.SCHED[19].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20658_gNB_FAPI_s18.h5"]))
    LP.SCHED[20].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20659_gNB_FAPI_s19.h5"]))
    LP.SCHED[21].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20660_gNB_FAPI_s0.h5"]))
    LP.SCHED[22].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20661_gNB_FAPI_s1.h5"]))
    LP.SCHED[23].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20662_gNB_FAPI_s2.h5"]))
    LP.SCHED[24].config[3].channels = copy(cellarray(["TVnr_9369_gNB_FAPI_s0.h5","TVnr_DLMIX_20663_gNB_FAPI_s3.h5","TVnr_ULMIX_21593_gNB_FAPI_s3.h5"]))
    LP.SCHED[25].config[3].channels = copy(cellarray(["TVnr_9371_gNB_FAPI_s0.h5","TVnr_ULMIX_21584_gNB_FAPI_s4.h5"]))
    LP.SCHED[26].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_ULMIX_21585_gNB_FAPI_s5.h5"]))
    LP.SCHED[27].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20666_gNB_FAPI_s6.h5"]))
    LP.SCHED[28].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20667_gNB_FAPI_s7.h5"]))
    LP.SCHED[29].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20668_gNB_FAPI_s8.h5"]))
    LP.SCHED[30].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20669_gNB_FAPI_s9.h5"]))
    LP.SCHED[31].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20670_gNB_FAPI_s10.h5"]))
    LP.SCHED[32].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20671_gNB_FAPI_s11.h5"]))
    LP.SCHED[33].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20672_gNB_FAPI_s12.h5"]))
    LP.SCHED[34].config[3].channels = copy(cellarray(["TVnr_9369_gNB_FAPI_s0.h5","TVnr_DLMIX_20673_gNB_FAPI_s13.h5"]))
    LP.SCHED[35].config[3].channels = copy(cellarray(["TVnr_9371_gNB_FAPI_s0.h5","TVnr_ULMIX_21594_gNB_FAPI_s14.h5"]))
    LP.SCHED[36].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_ULMIX_21595_gNB_FAPI_s15.h5"]))
    LP.SCHED[37].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20676_gNB_FAPI_s16.h5"]))
    LP.SCHED[38].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20677_gNB_FAPI_s17.h5"]))
    LP.SCHED[39].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20678_gNB_FAPI_s18.h5"]))
    LP.SCHED[40].config[3].channels = copy(cellarray(["TVnr_9372_gNB_FAPI_s0.h5","TVnr_DLMIX_20679_gNB_FAPI_s19.h5"]))
    return LP


@function
def case_637(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 3807-3834
    nCell = 1
    LP = struct()
    nSlot = 40
    LP.Cell_Configs = copy(cellarray(["TVnr_0340_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_0745_gNB_FAPI_s5.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_0743_gNB_FAPI_s3.h5"]))
    LP.SCHED[21].config[1].channels = copy(cellarray(["TVnr_9280_gNB_FAPI_s0.h5","TVnr_0340_gNB_FAPI_s0.h5"]))
    LP.SCHED[22].config[1].channels = copy(cellarray(["TVnr_9280_gNB_FAPI_s0.h5","TVnr_0341_gNB_FAPI_s1.h5"]))
    LP.SCHED[23].config[1].channels = copy(cellarray(["TVnr_0342_gNB_FAPI_s2.h5"]))
    LP.SCHED[24].config[1].channels = copy(cellarray(["TVnr_9279_gNB_FAPI_s0.h5"]))
    LP.SCHED[25].config[1].channels = copy(
        cellarray(["TVnr_9821_gNB_FAPI_s0.h5", "TVnr_0744_gNB_FAPI_s4.h5"])
    )
    LP.SCHED[26].config[1].channels = copy(
        cellarray(["TVnr_9280_gNB_FAPI_s0.h5", "TVnr_0745_gNB_FAPI_s5.h5"])
    )
    LP.SCHED[27].config[1].channels = copy(
        cellarray(["TVnr_9280_gNB_FAPI_s0.h5", "TVnr_DLMIX_20736_gNB_FAPI_s6.h5"])
    )
    LP.SCHED[28].config[1].channels = copy(
        cellarray(["TVnr_9280_gNB_FAPI_s0.h5", "TVnr_DLMIX_20737_gNB_FAPI_s7.h5"])
    )
    LP.SCHED[29].config[1].channels = copy(
        cellarray(["TVnr_9280_gNB_FAPI_s0.h5", "TVnr_0348_gNB_FAPI_s8.h5"])
    )
    LP.SCHED[30].config[1].channels = copy(
        cellarray(["TVnr_9280_gNB_FAPI_s0.h5", "TVnr_0349_gNB_FAPI_s9.h5"])
    )
    LP.SCHED[31].config[1].channels = copy(
        cellarray(["TVnr_9280_gNB_FAPI_s0.h5", "TVnr_0350_gNB_FAPI_s10.h5"])
    )
    LP.SCHED[32].config[1].channels = copy(
        cellarray(["TVnr_9280_gNB_FAPI_s0.h5", "TVnr_0351_gNB_FAPI_s11.h5"])
    )
    LP.SCHED[33].config[1].channels = copy(cellarray(["TVnr_0352_gNB_FAPI_s12.h5"]))
    LP.SCHED[34].config[1].channels = copy(cellarray(["TVnr_9823_gNB_FAPI_s0.h5"]))
    LP.SCHED[35].config[1].channels = copy(
        cellarray(["TVnr_9825_gNB_FAPI_s0.h5", "TVnr_0754_gNB_FAPI_s14.h5"])
    )
    LP.SCHED[36].config[1].channels = copy(
        cellarray(["TVnr_9280_gNB_FAPI_s0.h5", "TVnr_0755_gNB_FAPI_s15.h5"])
    )
    LP.SCHED[37].config[1].channels = copy(
        cellarray(["TVnr_9280_gNB_FAPI_s0.h5", "TVnr_0356_gNB_FAPI_s16.h5"])
    )
    LP.SCHED[38].config[1].channels = copy(
        cellarray(["TVnr_9280_gNB_FAPI_s0.h5", "TVnr_0357_gNB_FAPI_s17.h5"])
    )
    LP.SCHED[39].config[1].channels = copy(
        cellarray(["TVnr_9280_gNB_FAPI_s0.h5", "TVnr_0358_gNB_FAPI_s18.h5"])
    )
    LP.SCHED[40].config[1].channels = copy(cellarray(["TVnr_0359_gNB_FAPI_s19.h5"]))
    return LP


@function
def case_638(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 3836-3924
    nCell = 1
    LP = struct()
    nSlot = 80
    LP.Cell_Configs = copy(cellarray(["TVnr_DLMIX_20750_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_ULMIX_21625_gNB_FAPI_s5.h5"]))
    LP.config_static_harq_proc_id = copy(1)

    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20750_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20751_gNB_FAPI_s1.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20752_gNB_FAPI_s2.h5"]))
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_9385_gNB_FAPI_s0.h5","TVnr_DLMIX_20753_gNB_FAPI_s3.h5","TVnr_ULMIX_21623_gNB_FAPI_s3.h5"]))
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_9387_gNB_FAPI_s0.h5","TVnr_ULMIX_21624_gNB_FAPI_s4.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_ULMIX_21625_gNB_FAPI_s5.h5"]))
    LP.SCHED[7].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20756_gNB_FAPI_s6.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20757_gNB_FAPI_s7.h5"]))
    LP.SCHED[9].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20758_gNB_FAPI_s8.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_9390_gNB_FAPI_s0.h5","TVnr_DLMIX_20759_gNB_FAPI_s9.h5"]))
    LP.SCHED[11].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20760_gNB_FAPI_s10.h5"]))
    LP.SCHED[12].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20761_gNB_FAPI_s11.h5"]))
    LP.SCHED[13].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20762_gNB_FAPI_s12.h5"]))
    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_9385_gNB_FAPI_s0.h5","TVnr_DLMIX_20763_gNB_FAPI_s13.h5","TVnr_ULMIX_21633_gNB_FAPI_s13.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_9387_gNB_FAPI_s0.h5","TVnr_ULMIX_21634_gNB_FAPI_s14.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_ULMIX_21635_gNB_FAPI_s15.h5"]))
    LP.SCHED[17].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20766_gNB_FAPI_s16.h5"]))
    LP.SCHED[18].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20767_gNB_FAPI_s17.h5"]))
    LP.SCHED[19].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20768_gNB_FAPI_s18.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20769_gNB_FAPI_s19.h5"]))
    LP.SCHED[21].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20770_gNB_FAPI_s0.h5"]))
    LP.SCHED[22].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20771_gNB_FAPI_s1.h5"]))
    LP.SCHED[23].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20772_gNB_FAPI_s2.h5"]))
    LP.SCHED[24].config[1].channels = copy(cellarray(["TVnr_9385_gNB_FAPI_s0.h5","TVnr_DLMIX_20773_gNB_FAPI_s3.h5","TVnr_ULMIX_21636_gNB_FAPI_s3.h5"]))
    LP.SCHED[25].config[1].channels = copy(cellarray(["TVnr_9387_gNB_FAPI_s0.h5","TVnr_ULMIX_21624_gNB_FAPI_s4.h5"]))
    LP.SCHED[26].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_ULMIX_21625_gNB_FAPI_s5.h5"]))
    LP.SCHED[27].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20776_gNB_FAPI_s6.h5"]))
    LP.SCHED[28].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20777_gNB_FAPI_s7.h5"]))
    LP.SCHED[29].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20778_gNB_FAPI_s8.h5"]))
    LP.SCHED[30].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20779_gNB_FAPI_s9.h5"]))
    LP.SCHED[31].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20780_gNB_FAPI_s10.h5"]))
    LP.SCHED[32].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20781_gNB_FAPI_s11.h5"]))
    LP.SCHED[33].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20782_gNB_FAPI_s12.h5"]))
    LP.SCHED[34].config[1].channels = copy(cellarray(["TVnr_9385_gNB_FAPI_s0.h5","TVnr_DLMIX_20783_gNB_FAPI_s13.h5","TVnr_ULMIX_21637_gNB_FAPI_s13.h5"]))
    LP.SCHED[35].config[1].channels = copy(cellarray(["TVnr_9387_gNB_FAPI_s0.h5","TVnr_ULMIX_21634_gNB_FAPI_s14.h5"]))
    LP.SCHED[36].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_ULMIX_21635_gNB_FAPI_s15.h5"]))
    LP.SCHED[37].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20786_gNB_FAPI_s16.h5"]))
    LP.SCHED[38].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20787_gNB_FAPI_s17.h5"]))
    LP.SCHED[39].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20788_gNB_FAPI_s18.h5"]))
    LP.SCHED[40].config[1].channels = copy(cellarray(["TVnr_9386_gNB_FAPI_s0.h5","TVnr_DLMIX_20789_gNB_FAPI_s19.h5"]))
    LP.SCHED[41].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20750_gNB_FAPI_s0.h5"]))
    LP.SCHED[42].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20751_gNB_FAPI_s1.h5"]))
    LP.SCHED[43].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20752_gNB_FAPI_s2.h5"]))
    LP.SCHED[44].config[1].channels = copy(cellarray(["TVnr_9385_gNB_FAPI_s0.h5","TVnr_DLMIX_20753_gNB_FAPI_s3.h5","TVnr_ULMIX_21623_gNB_FAPI_s3.h5"]))
    LP.SCHED[45].config[1].channels = copy(cellarray(["TVnr_9387_gNB_FAPI_s0.h5","TVnr_ULMIX_21624_gNB_FAPI_s4.h5"]))
    LP.SCHED[46].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_ULMIX_21625_gNB_FAPI_s5.h5"]))
    LP.SCHED[47].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20756_gNB_FAPI_s6.h5"]))
    LP.SCHED[48].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20757_gNB_FAPI_s7.h5"]))
    LP.SCHED[49].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20758_gNB_FAPI_s8.h5"]))
    LP.SCHED[50].config[1].channels = copy(cellarray(["TVnr_9390_gNB_FAPI_s0.h5","TVnr_DLMIX_20759_gNB_FAPI_s9.h5"]))
    LP.SCHED[51].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20760_gNB_FAPI_s10.h5"]))
    LP.SCHED[52].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20761_gNB_FAPI_s11.h5"]))
    LP.SCHED[53].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20762_gNB_FAPI_s12.h5"]))
    LP.SCHED[54].config[1].channels = copy(cellarray(["TVnr_9385_gNB_FAPI_s0.h5","TVnr_DLMIX_20763_gNB_FAPI_s13.h5","TVnr_ULMIX_21633_gNB_FAPI_s13.h5"]))
    LP.SCHED[55].config[1].channels = copy(cellarray(["TVnr_9387_gNB_FAPI_s0.h5","TVnr_ULMIX_21634_gNB_FAPI_s14.h5"]))
    LP.SCHED[56].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_ULMIX_21635_gNB_FAPI_s15.h5"]))
    LP.SCHED[57].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20766_gNB_FAPI_s16.h5"]))
    LP.SCHED[58].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20767_gNB_FAPI_s17.h5"]))
    LP.SCHED[59].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20768_gNB_FAPI_s18.h5"]))
    LP.SCHED[60].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20769_gNB_FAPI_s19.h5"]))
    LP.SCHED[61].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20754_gNB_FAPI_s0.h5"]))
    LP.SCHED[62].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20755_gNB_FAPI_s1.h5"]))
    LP.SCHED[63].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20772_gNB_FAPI_s2.h5"]))
    LP.SCHED[64].config[1].channels = copy(cellarray(["TVnr_9385_gNB_FAPI_s0.h5","TVnr_DLMIX_20773_gNB_FAPI_s3.h5","TVnr_ULMIX_21636_gNB_FAPI_s3.h5"]))
    LP.SCHED[65].config[1].channels = copy(cellarray(["TVnr_9387_gNB_FAPI_s0.h5","TVnr_ULMIX_21624_gNB_FAPI_s4.h5"]))
    LP.SCHED[66].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_ULMIX_21625_gNB_FAPI_s5.h5"]))
    LP.SCHED[67].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20776_gNB_FAPI_s6.h5"]))
    LP.SCHED[68].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20777_gNB_FAPI_s7.h5"]))
    LP.SCHED[69].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20778_gNB_FAPI_s8.h5"]))
    LP.SCHED[70].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20779_gNB_FAPI_s9.h5"]))
    LP.SCHED[71].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20780_gNB_FAPI_s10.h5"]))
    LP.SCHED[72].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20781_gNB_FAPI_s11.h5"]))
    LP.SCHED[73].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20782_gNB_FAPI_s12.h5"]))
    LP.SCHED[74].config[1].channels = copy(cellarray(["TVnr_9385_gNB_FAPI_s0.h5","TVnr_DLMIX_20783_gNB_FAPI_s13.h5","TVnr_ULMIX_21637_gNB_FAPI_s13.h5"]))
    LP.SCHED[75].config[1].channels = copy(cellarray(["TVnr_9387_gNB_FAPI_s0.h5","TVnr_ULMIX_21634_gNB_FAPI_s14.h5"]))
    LP.SCHED[76].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_ULMIX_21635_gNB_FAPI_s15.h5"]))
    LP.SCHED[77].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20786_gNB_FAPI_s16.h5"]))
    LP.SCHED[78].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20787_gNB_FAPI_s17.h5"]))
    LP.SCHED[79].config[1].channels = copy(cellarray(["TVnr_9388_gNB_FAPI_s0.h5","TVnr_DLMIX_20788_gNB_FAPI_s18.h5"]))
    LP.SCHED[80].config[1].channels = copy(cellarray(["TVnr_9386_gNB_FAPI_s0.h5","TVnr_DLMIX_20789_gNB_FAPI_s19.h5"]))
    return LP


@function
def case_639(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 3926-3973
    nCell = 1
    LP = struct()
    nSlot = 40
    LP.Cell_Configs = copy(cellarray(["TVnr_DLMIX_20560_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_ULMIX_21525_gNB_FAPI_s5.h5"]))
    LP.config_static_harq_proc_id = copy(1)

    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_9364_gNB_FAPI_s0.h5","TVnr_DLMIX_20560_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_9364_gNB_FAPI_s0.h5","TVnr_DLMIX_20561_gNB_FAPI_s1.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20562_gNB_FAPI_s2.h5"]))
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_9357_gNB_FAPI_s0.h5","TVnr_DLMIX_20563_gNB_FAPI_s3.h5","TVnr_ULMIX_21523_gNB_FAPI_s3.h5"]))
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_9355_gNB_FAPI_s0.h5","TVnr_ULMIX_21524_gNB_FAPI_s4.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_ULMIX_21525_gNB_FAPI_s5.h5"]))
    LP.SCHED[7].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20584_gNB_FAPI_s6.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20585_gNB_FAPI_s7.h5"]))
    LP.SCHED[9].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20594_gNB_FAPI_s8.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20595_gNB_FAPI_s9.h5"]))
    LP.SCHED[11].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20570_gNB_FAPI_s10.h5"]))
    LP.SCHED[12].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20571_gNB_FAPI_s11.h5"]))
    LP.SCHED[13].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20572_gNB_FAPI_s12.h5"]))
    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_9357_gNB_FAPI_s0.h5","TVnr_DLMIX_20573_gNB_FAPI_s13.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_9355_gNB_FAPI_s0.h5","TVnr_ULMIX_21534_gNB_FAPI_s14.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_ULMIX_21535_gNB_FAPI_s15.h5"]))
    LP.SCHED[17].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20576_gNB_FAPI_s16.h5"]))
    LP.SCHED[18].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20577_gNB_FAPI_s17.h5"]))
    LP.SCHED[19].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20578_gNB_FAPI_s18.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20579_gNB_FAPI_s19.h5"]))
    LP.SCHED[21].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20580_gNB_FAPI_s0.h5"]))
    LP.SCHED[22].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20581_gNB_FAPI_s1.h5"]))
    LP.SCHED[23].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20582_gNB_FAPI_s2.h5"]))
    LP.SCHED[24].config[1].channels = copy(cellarray(["TVnr_9357_gNB_FAPI_s0.h5","TVnr_DLMIX_20583_gNB_FAPI_s3.h5","TVnr_ULMIX_21533_gNB_FAPI_s3.h5"]))
    LP.SCHED[25].config[1].channels = copy(cellarray(["TVnr_9355_gNB_FAPI_s0.h5","TVnr_ULMIX_21524_gNB_FAPI_s4.h5"]))
    LP.SCHED[26].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_ULMIX_21525_gNB_FAPI_s5.h5"]))
    LP.SCHED[27].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20586_gNB_FAPI_s6.h5"]))
    LP.SCHED[28].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20587_gNB_FAPI_s7.h5"]))
    LP.SCHED[29].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20588_gNB_FAPI_s8.h5"]))
    LP.SCHED[30].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20589_gNB_FAPI_s9.h5"]))
    LP.SCHED[31].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20590_gNB_FAPI_s10.h5"]))
    LP.SCHED[32].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20591_gNB_FAPI_s11.h5"]))
    LP.SCHED[33].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20592_gNB_FAPI_s12.h5"]))
    LP.SCHED[34].config[1].channels = copy(cellarray(["TVnr_9357_gNB_FAPI_s0.h5","TVnr_DLMIX_20593_gNB_FAPI_s13.h5"]))
    LP.SCHED[35].config[1].channels = copy(cellarray(["TVnr_9355_gNB_FAPI_s0.h5","TVnr_ULMIX_21534_gNB_FAPI_s14.h5"]))
    LP.SCHED[36].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_ULMIX_21535_gNB_FAPI_s15.h5"]))
    LP.SCHED[37].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20596_gNB_FAPI_s16.h5"]))
    LP.SCHED[38].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20597_gNB_FAPI_s17.h5"]))
    LP.SCHED[39].config[1].channels = copy(cellarray(["TVnr_9356_gNB_FAPI_s0.h5","TVnr_DLMIX_20598_gNB_FAPI_s18.h5"]))
    LP.SCHED[40].config[1].channels = copy(cellarray(["TVnr_9364_gNB_FAPI_s0.h5","TVnr_DLMIX_20599_gNB_FAPI_s19.h5"]))
    return LP


@function
def case_640_641(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 3975-4067
    nCell = 1
    LP = struct()
    nSlot = 80
    LP.Cell_Configs = copy(cellarray(["TVnr_DLMIX_20790_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_ULMIX_21645_gNB_FAPI_s5.h5"]))
    LP.config_static_harq_proc_id = copy(1)

    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20790_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20791_gNB_FAPI_s1.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20792_gNB_FAPI_s2.h5"]))
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_9391_gNB_FAPI_s0.h5","TVnr_DLMIX_20793_gNB_FAPI_s3.h5","TVnr_ULMIX_21643_gNB_FAPI_s3.h5"]))
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_9393_gNB_FAPI_s0.h5","TVnr_ULMIX_21644_gNB_FAPI_s4.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_ULMIX_21645_gNB_FAPI_s5.h5"]))
    LP.SCHED[7].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20796_gNB_FAPI_s6.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20797_gNB_FAPI_s7.h5"]))
    LP.SCHED[9].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20798_gNB_FAPI_s8.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_9396_gNB_FAPI_s0.h5","TVnr_DLMIX_20799_gNB_FAPI_s9.h5"]))
    LP.SCHED[11].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20800_gNB_FAPI_s10.h5"]))
    LP.SCHED[12].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20801_gNB_FAPI_s11.h5"]))
    LP.SCHED[13].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20802_gNB_FAPI_s12.h5"]))
    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_9391_gNB_FAPI_s0.h5","TVnr_DLMIX_20803_gNB_FAPI_s13.h5","TVnr_ULMIX_21653_gNB_FAPI_s13.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_9395_gNB_FAPI_s0.h5","TVnr_ULMIX_21654_gNB_FAPI_s14.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_ULMIX_21655_gNB_FAPI_s15.h5"]))
    LP.SCHED[17].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20806_gNB_FAPI_s16.h5"]))
    LP.SCHED[18].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20807_gNB_FAPI_s17.h5"]))
    LP.SCHED[19].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20808_gNB_FAPI_s18.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20809_gNB_FAPI_s19.h5"]))
    LP.SCHED[21].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20810_gNB_FAPI_s0.h5"]))
    LP.SCHED[22].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20811_gNB_FAPI_s1.h5"]))
    LP.SCHED[23].config[1].channels = copy(cellarray(["TVnr_DLMIX_20812_gNB_FAPI_s2.h5"]))

    if caseNum == 640:
        LP.SCHED[24].config[1].channels = copy(cellarray(["TVnr_9391_gNB_FAPI_s0.h5","TVnr_DLMIX_20813_gNB_FAPI_s3.h5","TVnr_ULMIX_21656_gNB_FAPI_s3.h5"]))
    else:
        LP.SCHED[24].config[1].channels = copy(cellarray(["TVnr_9391_gNB_FAPI_s0.h5","TVnr_DLMIX_20805_gNB_FAPI_s3.h5","TVnr_ULMIX_21656_gNB_FAPI_s3.h5"]))

    LP.SCHED[25].config[1].channels = copy(cellarray(["TVnr_9393_gNB_FAPI_s0.h5","TVnr_ULMIX_21644_gNB_FAPI_s4.h5"]))
    LP.SCHED[26].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_ULMIX_21645_gNB_FAPI_s5.h5"]))
    LP.SCHED[27].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20816_gNB_FAPI_s6.h5"]))
    LP.SCHED[28].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20817_gNB_FAPI_s7.h5"]))
    LP.SCHED[29].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20818_gNB_FAPI_s8.h5"]))
    LP.SCHED[30].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20819_gNB_FAPI_s9.h5"]))
    LP.SCHED[31].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20820_gNB_FAPI_s10.h5"]))
    LP.SCHED[32].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20821_gNB_FAPI_s11.h5"]))
    LP.SCHED[33].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20822_gNB_FAPI_s12.h5"]))
    LP.SCHED[34].config[1].channels = copy(cellarray(["TVnr_9391_gNB_FAPI_s0.h5","TVnr_DLMIX_20823_gNB_FAPI_s13.h5","TVnr_ULMIX_21657_gNB_FAPI_s13.h5"]))
    LP.SCHED[35].config[1].channels = copy(cellarray(["TVnr_9395_gNB_FAPI_s0.h5","TVnr_ULMIX_21654_gNB_FAPI_s14.h5"]))
    LP.SCHED[36].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_ULMIX_21655_gNB_FAPI_s15.h5"]))
    LP.SCHED[37].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20826_gNB_FAPI_s16.h5"]))
    LP.SCHED[38].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20827_gNB_FAPI_s17.h5"]))
    LP.SCHED[39].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20828_gNB_FAPI_s18.h5"]))
    LP.SCHED[40].config[1].channels = copy(cellarray(["TVnr_9392_gNB_FAPI_s0.h5","TVnr_DLMIX_20829_gNB_FAPI_s19.h5"]))
    LP.SCHED[41].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20790_gNB_FAPI_s0.h5"]))
    LP.SCHED[42].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20791_gNB_FAPI_s1.h5"]))
    LP.SCHED[43].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20792_gNB_FAPI_s2.h5"]))
    LP.SCHED[44].config[1].channels = copy(cellarray(["TVnr_9391_gNB_FAPI_s0.h5","TVnr_DLMIX_20793_gNB_FAPI_s3.h5","TVnr_ULMIX_21643_gNB_FAPI_s3.h5"]))
    LP.SCHED[45].config[1].channels = copy(cellarray(["TVnr_9393_gNB_FAPI_s0.h5","TVnr_ULMIX_21644_gNB_FAPI_s4.h5"]))
    LP.SCHED[46].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_ULMIX_21645_gNB_FAPI_s5.h5"]))
    LP.SCHED[47].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20796_gNB_FAPI_s6.h5"]))
    LP.SCHED[48].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20797_gNB_FAPI_s7.h5"]))
    LP.SCHED[49].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20798_gNB_FAPI_s8.h5"]))
    LP.SCHED[50].config[1].channels = copy(cellarray(["TVnr_9396_gNB_FAPI_s0.h5","TVnr_DLMIX_20799_gNB_FAPI_s9.h5"]))
    LP.SCHED[51].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20800_gNB_FAPI_s10.h5"]))
    LP.SCHED[52].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20801_gNB_FAPI_s11.h5"]))
    LP.SCHED[53].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20802_gNB_FAPI_s12.h5"]))
    LP.SCHED[54].config[1].channels = copy(cellarray(["TVnr_9391_gNB_FAPI_s0.h5","TVnr_DLMIX_20803_gNB_FAPI_s13.h5","TVnr_ULMIX_21653_gNB_FAPI_s13.h5"]))
    LP.SCHED[55].config[1].channels = copy(cellarray(["TVnr_9395_gNB_FAPI_s0.h5","TVnr_ULMIX_21654_gNB_FAPI_s14.h5"]))
    LP.SCHED[56].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_ULMIX_21655_gNB_FAPI_s15.h5"]))
    LP.SCHED[57].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20806_gNB_FAPI_s16.h5"]))
    LP.SCHED[58].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20807_gNB_FAPI_s17.h5"]))
    LP.SCHED[59].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20808_gNB_FAPI_s18.h5"]))
    LP.SCHED[60].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20809_gNB_FAPI_s19.h5"]))
    LP.SCHED[61].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20794_gNB_FAPI_s0.h5"]))

    LP.SCHED[62].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20795_gNB_FAPI_s1.h5"]))

    LP.SCHED[63].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20812_gNB_FAPI_s2.h5"]))
    LP.SCHED[64].config[1].channels = copy(cellarray(["TVnr_9391_gNB_FAPI_s0.h5","TVnr_DLMIX_20804_gNB_FAPI_s3.h5","TVnr_ULMIX_21656_gNB_FAPI_s3.h5"]))

    LP.SCHED[65].config[1].channels = copy(cellarray(["TVnr_9393_gNB_FAPI_s0.h5","TVnr_ULMIX_21644_gNB_FAPI_s4.h5"]))
    LP.SCHED[66].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_ULMIX_21645_gNB_FAPI_s5.h5"]))
    LP.SCHED[67].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20816_gNB_FAPI_s6.h5"]))
    LP.SCHED[68].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20817_gNB_FAPI_s7.h5"]))
    LP.SCHED[69].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20818_gNB_FAPI_s8.h5"]))
    LP.SCHED[70].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20819_gNB_FAPI_s9.h5"]))
    LP.SCHED[71].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20820_gNB_FAPI_s10.h5"]))
    LP.SCHED[72].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20821_gNB_FAPI_s11.h5"]))
    LP.SCHED[73].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20822_gNB_FAPI_s12.h5"]))
    LP.SCHED[74].config[1].channels = copy(cellarray(["TVnr_9391_gNB_FAPI_s0.h5","TVnr_DLMIX_20823_gNB_FAPI_s13.h5","TVnr_ULMIX_21657_gNB_FAPI_s13.h5"]))
    LP.SCHED[75].config[1].channels = copy(cellarray(["TVnr_9395_gNB_FAPI_s0.h5","TVnr_ULMIX_21654_gNB_FAPI_s14.h5"]))
    LP.SCHED[76].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_ULMIX_21655_gNB_FAPI_s15.h5"]))
    LP.SCHED[77].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20826_gNB_FAPI_s16.h5"]))
    LP.SCHED[78].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20827_gNB_FAPI_s17.h5"]))
    LP.SCHED[79].config[1].channels = copy(cellarray(["TVnr_9394_gNB_FAPI_s0.h5","TVnr_DLMIX_20828_gNB_FAPI_s18.h5"]))
    LP.SCHED[80].config[1].channels = copy(cellarray(["TVnr_9392_gNB_FAPI_s0.h5","TVnr_DLMIX_20829_gNB_FAPI_s19.h5"]))
    return LP


@function
def case_642(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 4069-4078
    nCell = 1
    LP = struct()
    nSlot = 20
    LP.Cell_Configs = copy(cellarray(["TVnr_DLMIX_20840_gNB_FAPI_s0.h5"]))

    LP.config_static_harq_proc_id = copy(1)

    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_DLMIX_20840_gNB_FAPI_s0.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_9400_gNB_FAPI_s0.h5"]))
    return LP


@function
def case_643(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 4080-4090
    nCell = 1
    LP = struct()
    nSlot = 20
    LP.Cell_Configs = copy(cellarray(["TVnr_DLMIX_20860_gNB_FAPI_s0.h5"]))

    LP.config_static_harq_proc_id = copy(1)

    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_DLMIX_20860_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_DLMIX_20861_gNB_FAPI_s1.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_9398_gNB_FAPI_s0.h5"]))
    return LP


def _populate_four_symbol_srs_subframes_644_647(
    pattern: _LaunchPattern, case_number: int, beamforming_tv_names: _MatlabCellArray
) -> None:
    """Populate the four-symbol SRS subframe layout for launch cases 644--647."""
    for subframe_index in arange(0, 3).reshape(-1):
        downlink_slot3_tv = sprintf(
            "TVnr_DLMIX_%d_gNB_FAPI_s3.h5", 20873 + dot(mod(subframe_index, 2), 20)
        )
        if subframe_index == 1:
            if case_number == 644:
                downlink_slot3_tv = "TVnr_DLMIX_20893_gNB_FAPI_s3.h5"
            else:
                downlink_slot3_tv = "TVnr_DLMIX_20894_gNB_FAPI_s3.h5"
        pattern.SCHED[dot(subframe_index, 20) + 4].config[1].channels = copy(
            cellarray(
                [
                    beamforming_tv_names[1],
                    downlink_slot3_tv,
                    "TVnr_ULMIX_21673_gNB_FAPI_s3.h5",
                ]
            )
        )
        pattern.SCHED[dot(subframe_index, 20) + 5].config[1].channels = copy(
            cellarray([beamforming_tv_names[3], "TVnr_ULMIX_21674_gNB_FAPI_s4.h5"])
        )
        pattern.SCHED[dot(subframe_index, 20) + 6].config[1].channels = copy(
            cellarray([beamforming_tv_names[4], "TVnr_ULMIX_21675_gNB_FAPI_s5.h5"])
        )
        downlink_slot13_tv = sprintf(
            "TVnr_DLMIX_%d_gNB_FAPI_s13.h5", 20883 + dot(mod(subframe_index, 2), 20)
        )
        pattern.SCHED[dot(subframe_index, 20) + 14].config[1].channels = copy(
            cellarray(
                [
                    beamforming_tv_names[1],
                    downlink_slot13_tv,
                    "TVnr_ULMIX_21683_gNB_FAPI_s13.h5",
                ]
            )
        )
        pattern.SCHED[dot(subframe_index, 20) + 15].config[1].channels = copy(
            cellarray([beamforming_tv_names[5], "TVnr_ULMIX_21684_gNB_FAPI_s14.h5"])
        )
        pattern.SCHED[dot(subframe_index, 20) + 16].config[1].channels = copy(
            cellarray([beamforming_tv_names[4], "TVnr_ULMIX_21685_gNB_FAPI_s15.h5"])
        )


def _populate_two_symbol_srs_subframes_644_647(
    pattern: _LaunchPattern, case_number: int, beamforming_tv_names: _MatlabCellArray
) -> None:
    """Populate the two-symbol SRS subframe layout for launch cases 644--647."""
    for subframe_index in arange(0, 3).reshape(-1):
        downlink_slot3_tv = sprintf(
            "TVnr_DLMIX_%d_gNB_FAPI_s3.h5", 20873 + dot(mod(subframe_index, 2), 20)
        )
        if subframe_index == 1:
            if case_number == 645:
                downlink_slot3_tv = "TVnr_DLMIX_20893_gNB_FAPI_s3.h5"
            else:
                downlink_slot3_tv = "TVnr_DLMIX_20894_gNB_FAPI_s3.h5"
        pattern.SCHED[dot(subframe_index, 20) + 4].config[1].channels = copy(
            cellarray(
                [
                    beamforming_tv_names[1],
                    downlink_slot3_tv,
                    "TVnr_ULMIX_21693_gNB_FAPI_s3.h5",
                ]
            )
        )
        pattern.SCHED[dot(subframe_index, 20) + 5].config[1].channels = copy(
            cellarray([beamforming_tv_names[3], "TVnr_ULMIX_21694_gNB_FAPI_s4.h5"])
        )
        pattern.SCHED[dot(subframe_index, 20) + 6].config[1].channels = copy(
            cellarray([beamforming_tv_names[4], "TVnr_ULMIX_21695_gNB_FAPI_s5.h5"])
        )
        downlink_slot13_tv = sprintf(
            "TVnr_DLMIX_%d_gNB_FAPI_s13.h5", 20883 + dot(mod(subframe_index, 2), 20)
        )
        pattern.SCHED[dot(subframe_index, 20) + 14].config[1].channels = copy(
            cellarray(
                [
                    beamforming_tv_names[1],
                    downlink_slot13_tv,
                    "TVnr_ULMIX_21703_gNB_FAPI_s13.h5",
                ]
            )
        )
        pattern.SCHED[dot(subframe_index, 20) + 15].config[1].channels = copy(
            cellarray([beamforming_tv_names[5], "TVnr_ULMIX_21704_gNB_FAPI_s14.h5"])
        )
        pattern.SCHED[dot(subframe_index, 20) + 16].config[1].channels = copy(
            cellarray([beamforming_tv_names[4], "TVnr_ULMIX_21705_gNB_FAPI_s15.h5"])
        )


def _populate_four_symbol_srs_subframes_649_652(
    pattern: _LaunchPattern, case_number: int, beamforming_tv_names: _MatlabCellArray
) -> None:
    """Populate the four-symbol SRS subframe layout for launch cases 649--652."""
    for subframe_index in arange(0, 3).reshape(-1):
        downlink_slot3_tv = sprintf(
            "TVnr_DLMIX_%d_gNB_FAPI_s3.h5", 20913 + dot(mod(subframe_index, 2), 20)
        )
        if subframe_index == 1:
            if case_number == 649:
                downlink_slot3_tv = "TVnr_DLMIX_20933_gNB_FAPI_s3.h5"
            else:
                downlink_slot3_tv = "TVnr_DLMIX_20934_gNB_FAPI_s3.h5"
        pattern.SCHED[dot(subframe_index, 20) + 4].config[1].channels = copy(
            cellarray(
                [
                    beamforming_tv_names[1],
                    downlink_slot3_tv,
                    "TVnr_ULMIX_21713_gNB_FAPI_s3.h5",
                ]
            )
        )
        pattern.SCHED[dot(subframe_index, 20) + 5].config[1].channels = copy(
            cellarray([beamforming_tv_names[3], "TVnr_ULMIX_21714_gNB_FAPI_s4.h5"])
        )
        pattern.SCHED[dot(subframe_index, 20) + 6].config[1].channels = copy(
            cellarray([beamforming_tv_names[4], "TVnr_ULMIX_21715_gNB_FAPI_s5.h5"])
        )
        downlink_slot13_tv = sprintf(
            "TVnr_DLMIX_%d_gNB_FAPI_s13.h5", 20923 + dot(mod(subframe_index, 2), 20)
        )
        pattern.SCHED[dot(subframe_index, 20) + 14].config[1].channels = copy(
            cellarray(
                [
                    beamforming_tv_names[5],
                    downlink_slot13_tv,
                    "TVnr_ULMIX_21723_gNB_FAPI_s13.h5",
                ]
            )
        )
        pattern.SCHED[dot(subframe_index, 20) + 15].config[1].channels = copy(
            cellarray([beamforming_tv_names[7], "TVnr_ULMIX_21724_gNB_FAPI_s14.h5"])
        )
        pattern.SCHED[dot(subframe_index, 20) + 16].config[1].channels = copy(
            cellarray([beamforming_tv_names[4], "TVnr_ULMIX_21725_gNB_FAPI_s15.h5"])
        )


def _populate_two_symbol_srs_subframes_649_652(
    pattern: _LaunchPattern, case_number: int, beamforming_tv_names: _MatlabCellArray
) -> None:
    """Populate the two-symbol SRS subframe layout for launch cases 649--652."""
    for subframe_index in arange(0, 3).reshape(-1):
        downlink_slot3_tv = sprintf(
            "TVnr_DLMIX_%d_gNB_FAPI_s3.h5", 20913 + dot(mod(subframe_index, 2), 20)
        )
        if subframe_index == 1:
            if case_number == 650:
                downlink_slot3_tv = "TVnr_DLMIX_20933_gNB_FAPI_s3.h5"
            else:
                downlink_slot3_tv = "TVnr_DLMIX_20934_gNB_FAPI_s3.h5"
        pattern.SCHED[dot(subframe_index, 20) + 4].config[1].channels = copy(
            cellarray(
                [
                    beamforming_tv_names[1],
                    downlink_slot3_tv,
                    "TVnr_ULMIX_21733_gNB_FAPI_s3.h5",
                ]
            )
        )
        pattern.SCHED[dot(subframe_index, 20) + 5].config[1].channels = copy(
            cellarray([beamforming_tv_names[3], "TVnr_ULMIX_21734_gNB_FAPI_s4.h5"])
        )
        pattern.SCHED[dot(subframe_index, 20) + 6].config[1].channels = copy(
            cellarray([beamforming_tv_names[4], "TVnr_ULMIX_21735_gNB_FAPI_s5.h5"])
        )
        downlink_slot13_tv = sprintf(
            "TVnr_DLMIX_%d_gNB_FAPI_s13.h5", 20923 + dot(mod(subframe_index, 2), 20)
        )
        pattern.SCHED[dot(subframe_index, 20) + 14].config[1].channels = copy(
            cellarray(
                [
                    beamforming_tv_names[5],
                    downlink_slot13_tv,
                    "TVnr_ULMIX_21743_gNB_FAPI_s13.h5",
                ]
            )
        )
        pattern.SCHED[dot(subframe_index, 20) + 15].config[1].channels = copy(
            cellarray([beamforming_tv_names[7], "TVnr_ULMIX_21744_gNB_FAPI_s14.h5"])
        )
        pattern.SCHED[dot(subframe_index, 20) + 16].config[1].channels = copy(
            cellarray([beamforming_tv_names[4], "TVnr_ULMIX_21745_gNB_FAPI_s15.h5"])
        )


@function
def case_644_645_646_647(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 4092-4209
    # 644: 4 SRS symbols in S slot, 8-port CSI_RS + SRS
    # 645: 2 SRS symbols in S slot, 1 SRS symbol in each U slot, 8-port CSI_RS + SRS
    # 646: 4 SRS symbols in S slot, 8-port + 32-port CSI_RS + SRS
    # 647: 2 SRS symbols in S slot, 1 SRS symbol in each U slot, 8-port + 32-port CSI_RS + SRS
    nCell = 1
    LP = struct()
    nSlot = 80
    LP.Cell_Configs = copy(cellarray(["TVnr_DLMIX_20870_gNB_FAPI_s0.h5"]))
    if caseNum == 644 or caseNum == 646:
        LP.UL_Cell_Configs = copy(cellarray(["TVnr_ULMIX_21675_gNB_FAPI_s5.h5"]))
        bfwTvNames=cellarray(["TVnr_9401_gNB_FAPI_s0.h5","TVnr_9402_gNB_FAPI_s0.h5","TVnr_9403_gNB_FAPI_s0.h5","TVnr_9404_gNB_FAPI_s0.h5","TVnr_9405_gNB_FAPI_s0.h5","TVnr_9406_gNB_FAPI_s0.h5"])
    else:
        LP.UL_Cell_Configs = copy(cellarray(["TVnr_ULMIX_21695_gNB_FAPI_s5.h5"]))
        bfwTvNames=cellarray(["TVnr_9407_gNB_FAPI_s0.h5","TVnr_9408_gNB_FAPI_s0.h5","TVnr_9409_gNB_FAPI_s0.h5","TVnr_9410_gNB_FAPI_s0.h5","TVnr_9411_gNB_FAPI_s0.h5","TVnr_9412_gNB_FAPI_s0.h5"])

    LP.config_static_harq_proc_id = copy(1)

    LP = init_launchPattern(LP, nSlot, nCell)
    for twoSubFrameIdx in arange(0, 1).reshape(-1):
        LP.SCHED[dot(twoSubFrameIdx,40) + 1].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20870_gNB_FAPI_s0.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 2].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20871_gNB_FAPI_s1.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 3].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20872_gNB_FAPI_s2.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 7].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20876_gNB_FAPI_s6.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 8].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20877_gNB_FAPI_s7.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 9].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20878_gNB_FAPI_s8.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 10].config[1].channels = copy(cellarray([bfwTvNames[6],"TVnr_DLMIX_20879_gNB_FAPI_s9.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 11].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20880_gNB_FAPI_s10.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 12].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20881_gNB_FAPI_s11.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 13].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20882_gNB_FAPI_s12.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 17].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20886_gNB_FAPI_s16.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 18].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20887_gNB_FAPI_s17.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 19].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20888_gNB_FAPI_s18.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 20].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20889_gNB_FAPI_s19.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 21].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20890_gNB_FAPI_s0.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 22].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20891_gNB_FAPI_s1.h5"]))
        if twoSubFrameIdx == 0:
            LP.SCHED[dot(twoSubFrameIdx,40) + 23].config[1].channels = copy(cellarray(["TVnr_DLMIX_20892_gNB_FAPI_s2.h5"]))
        else:
            LP.SCHED[dot(twoSubFrameIdx,40) + 23].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20892_gNB_FAPI_s2.h5"]))
        # S/U/U configured below
        LP.SCHED[dot(twoSubFrameIdx,40) + 27].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20896_gNB_FAPI_s6.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 28].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20897_gNB_FAPI_s7.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 29].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20898_gNB_FAPI_s8.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 30].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20899_gNB_FAPI_s9.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 31].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20900_gNB_FAPI_s10.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 32].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20901_gNB_FAPI_s11.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 33].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20902_gNB_FAPI_s12.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 37].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20906_gNB_FAPI_s16.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 38].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20907_gNB_FAPI_s17.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 39].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20908_gNB_FAPI_s18.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 40].config[1].channels = copy(cellarray([bfwTvNames[2],"TVnr_DLMIX_20909_gNB_FAPI_s19.h5"]))

    # S/U/U config
    if caseNum == 644 or caseNum == 646:
        _populate_four_symbol_srs_subframes_644_647(LP, caseNum, bfwTvNames)
    else:
        _populate_two_symbol_srs_subframes_644_647(LP, caseNum, bfwTvNames)

    # irregular slots 60,61,63
    LP.SCHED[61].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20874_gNB_FAPI_s0.h5"]))

    LP.SCHED[62].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20875_gNB_FAPI_s1.h5"]))

    if caseNum == 644 or caseNum == 646:
        LP.SCHED[64].config[1].channels = copy(cellarray([bfwTvNames[1],"TVnr_DLMIX_20884_gNB_FAPI_s3.h5","TVnr_ULMIX_21673_gNB_FAPI_s3.h5"]))
    else:
        LP.SCHED[64].config[1].channels = copy(cellarray([bfwTvNames[1],"TVnr_DLMIX_20884_gNB_FAPI_s3.h5","TVnr_ULMIX_21693_gNB_FAPI_s3.h5"]))

    return LP


@function
def case_648(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 4211-4283
    # 648: 4 SRS symbols in S slot
    nCell = 1
    LP = struct()
    nSlot = 80
    LP.Cell_Configs = copy(cellarray(["TVnr_DLMIX_20950_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_ULMIX_21755_gNB_FAPI_s5.h5"]))
    bfwTvNames=cellarray(["TVnr_9429_gNB_FAPI_s0.h5","TVnr_9430_gNB_FAPI_s0.h5","TVnr_9431_gNB_FAPI_s0.h5","TVnr_9432_gNB_FAPI_s0.h5","TVnr_9433_gNB_FAPI_s0.h5","TVnr_9434_gNB_FAPI_s0.h5","TVnr_9435_gNB_FAPI_s0.h5"])
    LP.config_static_harq_proc_id = copy(1)

    LP = init_launchPattern(LP, nSlot, nCell)
    for twoSubFrameIdx in arange(0, 1).reshape(-1):
        LP.SCHED[dot(twoSubFrameIdx,40) + 1].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20950_gNB_FAPI_s0.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 2].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20951_gNB_FAPI_s1.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 3].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20952_gNB_FAPI_s2.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 7].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20956_gNB_FAPI_s6.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 8].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20957_gNB_FAPI_s7.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 9].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20958_gNB_FAPI_s8.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 10].config[1].channels = copy(cellarray([bfwTvNames[6],"TVnr_DLMIX_20959_gNB_FAPI_s9.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 11].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20960_gNB_FAPI_s10.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 12].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20961_gNB_FAPI_s11.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 13].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20962_gNB_FAPI_s12.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 17].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20966_gNB_FAPI_s16.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 18].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20967_gNB_FAPI_s17.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 19].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20968_gNB_FAPI_s18.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 20].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20969_gNB_FAPI_s19.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 21].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20970_gNB_FAPI_s0.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 22].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20971_gNB_FAPI_s1.h5"]))
        if twoSubFrameIdx == 0:
            LP.SCHED[dot(twoSubFrameIdx,40) + 23].config[1].channels = copy(cellarray(["TVnr_DLMIX_20972_gNB_FAPI_s2.h5"]))
        else:
            LP.SCHED[dot(twoSubFrameIdx,40) + 23].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20972_gNB_FAPI_s2.h5"]))
        # S/U/U configured below
        LP.SCHED[dot(twoSubFrameIdx,40) + 27].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20976_gNB_FAPI_s6.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 28].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20977_gNB_FAPI_s7.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 29].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20978_gNB_FAPI_s8.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 30].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20979_gNB_FAPI_s9.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 31].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20980_gNB_FAPI_s10.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 32].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20981_gNB_FAPI_s11.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 33].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20982_gNB_FAPI_s12.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 37].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20986_gNB_FAPI_s16.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 38].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20987_gNB_FAPI_s17.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 39].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20988_gNB_FAPI_s18.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 40].config[1].channels = copy(cellarray([bfwTvNames[2],"TVnr_DLMIX_20989_gNB_FAPI_s19.h5"]))

    # S/U/U config
    for subframeIdx in arange(0, 3).reshape(-1):
        dlmixTvSlot3=sprintf("TVnr_DLMIX_%d_gNB_FAPI_s3.h5",20953 + dot(mod(subframeIdx,2),20))
        LP.SCHED[dot(subframeIdx,20) + 4].config[1].channels = copy(cellarray([bfwTvNames[1],dlmixTvSlot3,"TVnr_ULMIX_21673_gNB_FAPI_s3.h5"]))
        LP.SCHED[dot(subframeIdx,20) + 5].config[1].channels = copy(cellarray([bfwTvNames[3],"TVnr_ULMIX_21754_gNB_FAPI_s4.h5"]))
        LP.SCHED[dot(subframeIdx,20) + 6].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_ULMIX_21755_gNB_FAPI_s5.h5"]))
        dlmixTvSlot13=sprintf("TVnr_DLMIX_%d_gNB_FAPI_s13.h5",20963 + dot(mod(subframeIdx,2),20))
        LP.SCHED[dot(subframeIdx,20) + 14].config[1].channels = copy(cellarray([bfwTvNames[5],dlmixTvSlot13,"TVnr_ULMIX_21683_gNB_FAPI_s13.h5"]))
        LP.SCHED[dot(subframeIdx,20) + 15].config[1].channels = copy(cellarray([bfwTvNames[7],"TVnr_ULMIX_21764_gNB_FAPI_s14.h5"]))
        LP.SCHED[dot(subframeIdx,20) + 16].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_ULMIX_21765_gNB_FAPI_s15.h5"]))

    # irregular slots 60,61,63
    LP.SCHED[61].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20954_gNB_FAPI_s0.h5"]))

    LP.SCHED[62].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20955_gNB_FAPI_s1.h5"]))

    LP.SCHED[64].config[1].channels = copy(cellarray([bfwTvNames[1],"TVnr_DLMIX_20964_gNB_FAPI_s3.h5","TVnr_ULMIX_21673_gNB_FAPI_s3.h5"]))

    return LP


@function
def case_649_650_651_652(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 4285-4404
    # 649: 4 SRS symbols in S slot
    # 650: 2 SRS symbols in S slot, 1 SRS symbol in each U slot
    # 651: 4 SRS symbols in S slot, 8-port + 32-port CSI_RS + SRS
    # 652: 2 SRS symbols in S slot, 1 SRS symbol in each U slot, 8-port + 32-port CSI_RS + SRS
    nCell = 1
    LP = struct()
    nSlot = 80
    LP.Cell_Configs = copy(cellarray(["TVnr_DLMIX_20910_gNB_FAPI_s0.h5"]))
    if caseNum == 649 or caseNum == 651:
        LP.UL_Cell_Configs = copy(cellarray(["TVnr_ULMIX_21715_gNB_FAPI_s5.h5"]))
        bfwTvNames=cellarray(["TVnr_9413_gNB_FAPI_s0.h5","TVnr_9414_gNB_FAPI_s0.h5","TVnr_9415_gNB_FAPI_s0.h5","TVnr_9416_gNB_FAPI_s0.h5","TVnr_9417_gNB_FAPI_s0.h5","TVnr_9418_gNB_FAPI_s0.h5","TVnr_9419_gNB_FAPI_s0.h5"])
    else:
        LP.UL_Cell_Configs = copy(cellarray(["TVnr_ULMIX_21735_gNB_FAPI_s5.h5"]))
        bfwTvNames=cellarray(["TVnr_9421_gNB_FAPI_s0.h5","TVnr_9422_gNB_FAPI_s0.h5","TVnr_9423_gNB_FAPI_s0.h5","TVnr_9424_gNB_FAPI_s0.h5","TVnr_9425_gNB_FAPI_s0.h5","TVnr_9426_gNB_FAPI_s0.h5","TVnr_9427_gNB_FAPI_s0.h5"])

    LP.config_static_harq_proc_id = copy(1)

    LP = init_launchPattern(LP, nSlot, nCell)
    for twoSubFrameIdx in arange(0, 1).reshape(-1):
        LP.SCHED[dot(twoSubFrameIdx,40) + 1].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20910_gNB_FAPI_s0.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 2].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20911_gNB_FAPI_s1.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 3].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20912_gNB_FAPI_s2.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 7].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20916_gNB_FAPI_s6.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 8].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20917_gNB_FAPI_s7.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 9].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20918_gNB_FAPI_s8.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 10].config[1].channels = copy(cellarray([bfwTvNames[6],"TVnr_DLMIX_20919_gNB_FAPI_s9.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 11].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20920_gNB_FAPI_s10.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 12].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20921_gNB_FAPI_s11.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 13].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20922_gNB_FAPI_s12.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 17].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20926_gNB_FAPI_s16.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 18].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20927_gNB_FAPI_s17.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 19].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20928_gNB_FAPI_s18.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 20].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20929_gNB_FAPI_s19.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 21].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20930_gNB_FAPI_s0.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 22].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20931_gNB_FAPI_s1.h5"]))
        if twoSubFrameIdx == 0:
            LP.SCHED[dot(twoSubFrameIdx,40) + 23].config[1].channels = copy(cellarray(["TVnr_DLMIX_20932_gNB_FAPI_s2.h5"]))
        else:
            LP.SCHED[dot(twoSubFrameIdx,40) + 23].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20932_gNB_FAPI_s2.h5"]))
        # S/U/U configured below
        LP.SCHED[dot(twoSubFrameIdx,40) + 27].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20936_gNB_FAPI_s6.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 28].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20937_gNB_FAPI_s7.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 29].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20938_gNB_FAPI_s8.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 30].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20939_gNB_FAPI_s9.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 31].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20940_gNB_FAPI_s10.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 32].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20941_gNB_FAPI_s11.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 33].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20942_gNB_FAPI_s12.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 37].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20946_gNB_FAPI_s16.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 38].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20947_gNB_FAPI_s17.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 39].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20948_gNB_FAPI_s18.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 40].config[1].channels = copy(cellarray([bfwTvNames[2],"TVnr_DLMIX_20949_gNB_FAPI_s19.h5"]))

    # S/U/U config
    if caseNum == 649 or caseNum == 651:
        _populate_four_symbol_srs_subframes_649_652(LP, caseNum, bfwTvNames)
    else:
        _populate_two_symbol_srs_subframes_649_652(LP, caseNum, bfwTvNames)

    # irregular slots 60,61,63
    LP.SCHED[61].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20914_gNB_FAPI_s0.h5"]))

    LP.SCHED[62].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20915_gNB_FAPI_s1.h5"]))

    if caseNum == 649 or caseNum == 651:
        LP.SCHED[64].config[1].channels = copy(cellarray([bfwTvNames[1],"TVnr_DLMIX_20924_gNB_FAPI_s3.h5","TVnr_ULMIX_21713_gNB_FAPI_s3.h5"]))
    else:
        LP.SCHED[64].config[1].channels = copy(cellarray([bfwTvNames[1],"TVnr_DLMIX_20924_gNB_FAPI_s3.h5","TVnr_ULMIX_21733_gNB_FAPI_s3.h5"]))

    return LP


@function
def case_653(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 4406-4495
    nCell = 1
    LP = struct()
    nSlot = 80
    LP.Cell_Configs = copy(cellarray(["TVnr_DLMIX_20990_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_ULMIX_21775_gNB_FAPI_s5.h5"]))
    LP.config_static_harq_proc_id = copy(1)

    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_20990_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_20991_gNB_FAPI_s1.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_20992_gNB_FAPI_s2.h5"]))
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_9437_gNB_FAPI_s0.h5","TVnr_DLMIX_20993_gNB_FAPI_s3.h5","TVnr_ULMIX_21773_gNB_FAPI_s3.h5"]))
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_9439_gNB_FAPI_s0.h5","TVnr_ULMIX_21774_gNB_FAPI_s4.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_ULMIX_21775_gNB_FAPI_s5.h5"]))
    LP.SCHED[7].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_20996_gNB_FAPI_s6.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_20997_gNB_FAPI_s7.h5"]))
    LP.SCHED[9].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_20998_gNB_FAPI_s8.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_9442_gNB_FAPI_s0.h5","TVnr_DLMIX_20999_gNB_FAPI_s9.h5"]))
    LP.SCHED[11].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_21000_gNB_FAPI_s10.h5"]))
    LP.SCHED[12].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_21001_gNB_FAPI_s11.h5"]))
    LP.SCHED[13].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_21002_gNB_FAPI_s12.h5"]))
    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_9437_gNB_FAPI_s0.h5","TVnr_DLMIX_21003_gNB_FAPI_s13.h5","TVnr_ULMIX_21783_gNB_FAPI_s13.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_9441_gNB_FAPI_s0.h5","TVnr_ULMIX_21784_gNB_FAPI_s14.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_ULMIX_21785_gNB_FAPI_s15.h5"]))
    LP.SCHED[17].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_21006_gNB_FAPI_s16.h5"]))
    LP.SCHED[18].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_21007_gNB_FAPI_s17.h5"]))
    LP.SCHED[19].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_21008_gNB_FAPI_s18.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_21009_gNB_FAPI_s19.h5"]))
    LP.SCHED[21].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_21010_gNB_FAPI_s0.h5"]))
    LP.SCHED[22].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_21011_gNB_FAPI_s1.h5"]))
    LP.SCHED[23].config[1].channels = copy(cellarray(["TVnr_DLMIX_21012_gNB_FAPI_s2.h5"]))

    LP.SCHED[24].config[1].channels = copy(cellarray(["TVnr_9437_gNB_FAPI_s0.h5","TVnr_DLMIX_21013_gNB_FAPI_s3.h5","TVnr_ULMIX_21786_gNB_FAPI_s3.h5"]))
    LP.SCHED[25].config[1].channels = copy(cellarray(["TVnr_9439_gNB_FAPI_s0.h5","TVnr_ULMIX_21774_gNB_FAPI_s4.h5"]))
    LP.SCHED[26].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_ULMIX_21775_gNB_FAPI_s5.h5"]))
    LP.SCHED[27].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_21016_gNB_FAPI_s6.h5"]))
    LP.SCHED[28].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_21017_gNB_FAPI_s7.h5"]))
    LP.SCHED[29].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_21018_gNB_FAPI_s8.h5"]))
    LP.SCHED[30].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_21019_gNB_FAPI_s9.h5"]))
    LP.SCHED[31].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_21020_gNB_FAPI_s10.h5"]))
    LP.SCHED[32].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_21021_gNB_FAPI_s11.h5"]))
    LP.SCHED[33].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_21022_gNB_FAPI_s12.h5"]))
    LP.SCHED[34].config[1].channels = copy(cellarray(["TVnr_9437_gNB_FAPI_s0.h5","TVnr_DLMIX_21023_gNB_FAPI_s13.h5","TVnr_ULMIX_21787_gNB_FAPI_s13.h5"]))
    LP.SCHED[35].config[1].channels = copy(cellarray(["TVnr_9441_gNB_FAPI_s0.h5","TVnr_ULMIX_21784_gNB_FAPI_s14.h5"]))
    LP.SCHED[36].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_ULMIX_21785_gNB_FAPI_s15.h5"]))
    LP.SCHED[37].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_21026_gNB_FAPI_s16.h5"]))
    LP.SCHED[38].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_21027_gNB_FAPI_s17.h5"]))
    LP.SCHED[39].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_21028_gNB_FAPI_s18.h5"]))
    LP.SCHED[40].config[1].channels = copy(cellarray(["TVnr_9438_gNB_FAPI_s0.h5","TVnr_DLMIX_21029_gNB_FAPI_s19.h5"]))
    LP.SCHED[41].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_20990_gNB_FAPI_s0.h5"]))
    LP.SCHED[42].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_20991_gNB_FAPI_s1.h5"]))
    LP.SCHED[43].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_20992_gNB_FAPI_s2.h5"]))
    LP.SCHED[44].config[1].channels = copy(cellarray(["TVnr_9437_gNB_FAPI_s0.h5","TVnr_DLMIX_20993_gNB_FAPI_s3.h5","TVnr_ULMIX_21773_gNB_FAPI_s3.h5"]))
    LP.SCHED[45].config[1].channels = copy(cellarray(["TVnr_9439_gNB_FAPI_s0.h5","TVnr_ULMIX_21774_gNB_FAPI_s4.h5"]))
    LP.SCHED[46].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_ULMIX_21775_gNB_FAPI_s5.h5"]))
    LP.SCHED[47].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_20996_gNB_FAPI_s6.h5"]))
    LP.SCHED[48].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_20997_gNB_FAPI_s7.h5"]))
    LP.SCHED[49].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_20998_gNB_FAPI_s8.h5"]))
    LP.SCHED[50].config[1].channels = copy(cellarray(["TVnr_9442_gNB_FAPI_s0.h5","TVnr_DLMIX_20999_gNB_FAPI_s9.h5"]))
    LP.SCHED[51].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_21000_gNB_FAPI_s10.h5"]))
    LP.SCHED[52].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_21001_gNB_FAPI_s11.h5"]))
    LP.SCHED[53].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_21002_gNB_FAPI_s12.h5"]))
    LP.SCHED[54].config[1].channels = copy(cellarray(["TVnr_9437_gNB_FAPI_s0.h5","TVnr_DLMIX_21003_gNB_FAPI_s13.h5","TVnr_ULMIX_21783_gNB_FAPI_s13.h5"]))
    LP.SCHED[55].config[1].channels = copy(cellarray(["TVnr_9441_gNB_FAPI_s0.h5","TVnr_ULMIX_21784_gNB_FAPI_s14.h5"]))
    LP.SCHED[56].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_ULMIX_21785_gNB_FAPI_s15.h5"]))
    LP.SCHED[57].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_21006_gNB_FAPI_s16.h5"]))
    LP.SCHED[58].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_21007_gNB_FAPI_s17.h5"]))
    LP.SCHED[59].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_21008_gNB_FAPI_s18.h5"]))
    LP.SCHED[60].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_21009_gNB_FAPI_s19.h5"]))
    LP.SCHED[61].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_20994_gNB_FAPI_s0.h5"]))

    LP.SCHED[62].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_20995_gNB_FAPI_s1.h5"]))

    LP.SCHED[63].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_21012_gNB_FAPI_s2.h5"]))
    LP.SCHED[64].config[1].channels = copy(cellarray(["TVnr_9437_gNB_FAPI_s0.h5","TVnr_DLMIX_21004_gNB_FAPI_s3.h5","TVnr_ULMIX_21786_gNB_FAPI_s3.h5"]))

    LP.SCHED[65].config[1].channels = copy(cellarray(["TVnr_9439_gNB_FAPI_s0.h5","TVnr_ULMIX_21774_gNB_FAPI_s4.h5"]))
    LP.SCHED[66].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_ULMIX_21775_gNB_FAPI_s5.h5"]))
    LP.SCHED[67].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_21016_gNB_FAPI_s6.h5"]))
    LP.SCHED[68].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_21017_gNB_FAPI_s7.h5"]))
    LP.SCHED[69].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_21018_gNB_FAPI_s8.h5"]))
    LP.SCHED[70].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_21019_gNB_FAPI_s9.h5"]))
    LP.SCHED[71].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_21020_gNB_FAPI_s10.h5"]))
    LP.SCHED[72].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_21021_gNB_FAPI_s11.h5"]))
    LP.SCHED[73].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_21022_gNB_FAPI_s12.h5"]))
    LP.SCHED[74].config[1].channels = copy(cellarray(["TVnr_9437_gNB_FAPI_s0.h5","TVnr_DLMIX_21023_gNB_FAPI_s13.h5","TVnr_ULMIX_21787_gNB_FAPI_s13.h5"]))
    LP.SCHED[75].config[1].channels = copy(cellarray(["TVnr_9441_gNB_FAPI_s0.h5","TVnr_ULMIX_21784_gNB_FAPI_s14.h5"]))
    LP.SCHED[76].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_ULMIX_21785_gNB_FAPI_s15.h5"]))
    LP.SCHED[77].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_21026_gNB_FAPI_s16.h5"]))
    LP.SCHED[78].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_21027_gNB_FAPI_s17.h5"]))
    LP.SCHED[79].config[1].channels = copy(cellarray(["TVnr_9440_gNB_FAPI_s0.h5","TVnr_DLMIX_21028_gNB_FAPI_s18.h5"]))
    LP.SCHED[80].config[1].channels = copy(cellarray(["TVnr_9438_gNB_FAPI_s0.h5","TVnr_DLMIX_21029_gNB_FAPI_s19.h5"]))
    return LP


@function
def case_654(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 4497-4585
    nCell = 1
    LP = struct()
    nSlot = 80
    LP.Cell_Configs = copy(cellarray(["TVnr_DLMIX_20990_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_ULMIX_21775_gNB_FAPI_s5.h5"]))
    LP.config_static_harq_proc_id = copy(1)

    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[1].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_20990_gNB_FAPI_s0.h5"]))
    LP.SCHED[2].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_20991_gNB_FAPI_s1.h5"]))
    LP.SCHED[3].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_20992_gNB_FAPI_s2.h5"]))
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_9443_gNB_FAPI_s0.h5","TVnr_DLMIX_20993_gNB_FAPI_s3.h5","TVnr_ULMIX_21772_gNB_FAPI_s3.h5"]))
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_9445_gNB_FAPI_s0.h5","TVnr_ULMIX_21774_gNB_FAPI_s4.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_ULMIX_21775_gNB_FAPI_s5.h5"]))
    LP.SCHED[7].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_20996_gNB_FAPI_s6.h5"]))
    LP.SCHED[8].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_20997_gNB_FAPI_s7.h5"]))
    LP.SCHED[9].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_20998_gNB_FAPI_s8.h5"]))
    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_9448_gNB_FAPI_s0.h5","TVnr_DLMIX_20999_gNB_FAPI_s9.h5"]))
    LP.SCHED[11].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_21000_gNB_FAPI_s10.h5"]))
    LP.SCHED[12].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_21001_gNB_FAPI_s11.h5"]))
    LP.SCHED[13].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_21002_gNB_FAPI_s12.h5"]))
    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_9443_gNB_FAPI_s0.h5","TVnr_DLMIX_21003_gNB_FAPI_s13.h5","TVnr_ULMIX_21782_gNB_FAPI_s13.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_9447_gNB_FAPI_s0.h5","TVnr_ULMIX_21784_gNB_FAPI_s14.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_ULMIX_21785_gNB_FAPI_s15.h5"]))
    LP.SCHED[17].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_21006_gNB_FAPI_s16.h5"]))
    LP.SCHED[18].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_21007_gNB_FAPI_s17.h5"]))
    LP.SCHED[19].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_21008_gNB_FAPI_s18.h5"]))
    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_21009_gNB_FAPI_s19.h5"]))
    LP.SCHED[21].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_21010_gNB_FAPI_s0.h5"]))
    LP.SCHED[22].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_21011_gNB_FAPI_s1.h5"]))
    LP.SCHED[23].config[1].channels = copy(cellarray(["TVnr_DLMIX_21012_gNB_FAPI_s2.h5"]))

    LP.SCHED[24].config[1].channels = copy(cellarray(["TVnr_9443_gNB_FAPI_s0.h5","TVnr_DLMIX_21013_gNB_FAPI_s3.h5","TVnr_ULMIX_21788_gNB_FAPI_s3.h5"]))
    LP.SCHED[25].config[1].channels = copy(cellarray(["TVnr_9445_gNB_FAPI_s0.h5","TVnr_ULMIX_21774_gNB_FAPI_s4.h5"]))
    LP.SCHED[26].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_ULMIX_21775_gNB_FAPI_s5.h5"]))
    LP.SCHED[27].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_21016_gNB_FAPI_s6.h5"]))
    LP.SCHED[28].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_21017_gNB_FAPI_s7.h5"]))
    LP.SCHED[29].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_21018_gNB_FAPI_s8.h5"]))
    LP.SCHED[30].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_21019_gNB_FAPI_s9.h5"]))
    LP.SCHED[31].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_21020_gNB_FAPI_s10.h5"]))
    LP.SCHED[32].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_21021_gNB_FAPI_s11.h5"]))
    LP.SCHED[33].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_21022_gNB_FAPI_s12.h5"]))
    LP.SCHED[34].config[1].channels = copy(cellarray(["TVnr_9443_gNB_FAPI_s0.h5","TVnr_DLMIX_21023_gNB_FAPI_s13.h5","TVnr_ULMIX_21789_gNB_FAPI_s13.h5"]))
    LP.SCHED[35].config[1].channels = copy(cellarray(["TVnr_9447_gNB_FAPI_s0.h5","TVnr_ULMIX_21784_gNB_FAPI_s14.h5"]))
    LP.SCHED[36].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_ULMIX_21785_gNB_FAPI_s15.h5"]))
    LP.SCHED[37].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_21026_gNB_FAPI_s16.h5"]))
    LP.SCHED[38].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_21027_gNB_FAPI_s17.h5"]))
    LP.SCHED[39].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_21028_gNB_FAPI_s18.h5"]))
    LP.SCHED[40].config[1].channels = copy(cellarray(["TVnr_9444_gNB_FAPI_s0.h5","TVnr_DLMIX_21029_gNB_FAPI_s19.h5"]))
    LP.SCHED[41].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_20990_gNB_FAPI_s0.h5"]))
    LP.SCHED[42].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_20991_gNB_FAPI_s1.h5"]))
    LP.SCHED[43].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_20992_gNB_FAPI_s2.h5"]))
    LP.SCHED[44].config[1].channels = copy(cellarray(["TVnr_9443_gNB_FAPI_s0.h5","TVnr_DLMIX_20993_gNB_FAPI_s3.h5","TVnr_ULMIX_21772_gNB_FAPI_s3.h5"]))
    LP.SCHED[45].config[1].channels = copy(cellarray(["TVnr_9445_gNB_FAPI_s0.h5","TVnr_ULMIX_21774_gNB_FAPI_s4.h5"]))
    LP.SCHED[46].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_ULMIX_21775_gNB_FAPI_s5.h5"]))
    LP.SCHED[47].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_20996_gNB_FAPI_s6.h5"]))
    LP.SCHED[48].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_20997_gNB_FAPI_s7.h5"]))
    LP.SCHED[49].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_20998_gNB_FAPI_s8.h5"]))
    LP.SCHED[50].config[1].channels = copy(cellarray(["TVnr_9448_gNB_FAPI_s0.h5","TVnr_DLMIX_20999_gNB_FAPI_s9.h5"]))
    LP.SCHED[51].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_21000_gNB_FAPI_s10.h5"]))
    LP.SCHED[52].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_21001_gNB_FAPI_s11.h5"]))
    LP.SCHED[53].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_21002_gNB_FAPI_s12.h5"]))
    LP.SCHED[54].config[1].channels = copy(cellarray(["TVnr_9443_gNB_FAPI_s0.h5","TVnr_DLMIX_21003_gNB_FAPI_s13.h5","TVnr_ULMIX_21782_gNB_FAPI_s13.h5"]))
    LP.SCHED[55].config[1].channels = copy(cellarray(["TVnr_9447_gNB_FAPI_s0.h5","TVnr_ULMIX_21784_gNB_FAPI_s14.h5"]))
    LP.SCHED[56].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_ULMIX_21785_gNB_FAPI_s15.h5"]))
    LP.SCHED[57].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_21006_gNB_FAPI_s16.h5"]))
    LP.SCHED[58].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_21007_gNB_FAPI_s17.h5"]))
    LP.SCHED[59].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_21008_gNB_FAPI_s18.h5"]))
    LP.SCHED[60].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_21009_gNB_FAPI_s19.h5"]))
    LP.SCHED[61].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_20994_gNB_FAPI_s0.h5"]))

    LP.SCHED[62].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_20995_gNB_FAPI_s1.h5"]))

    LP.SCHED[63].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_21012_gNB_FAPI_s2.h5"]))
    LP.SCHED[64].config[1].channels = copy(cellarray(["TVnr_9443_gNB_FAPI_s0.h5","TVnr_DLMIX_21004_gNB_FAPI_s3.h5","TVnr_ULMIX_21788_gNB_FAPI_s3.h5"]))

    LP.SCHED[65].config[1].channels = copy(cellarray(["TVnr_9445_gNB_FAPI_s0.h5","TVnr_ULMIX_21774_gNB_FAPI_s4.h5"]))
    LP.SCHED[66].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_ULMIX_21775_gNB_FAPI_s5.h5"]))
    LP.SCHED[67].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_21016_gNB_FAPI_s6.h5"]))
    LP.SCHED[68].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_21017_gNB_FAPI_s7.h5"]))
    LP.SCHED[69].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_21018_gNB_FAPI_s8.h5"]))
    LP.SCHED[70].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_21019_gNB_FAPI_s9.h5"]))
    LP.SCHED[71].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_21020_gNB_FAPI_s10.h5"]))
    LP.SCHED[72].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_21021_gNB_FAPI_s11.h5"]))
    LP.SCHED[73].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_21022_gNB_FAPI_s12.h5"]))
    LP.SCHED[74].config[1].channels = copy(cellarray(["TVnr_9443_gNB_FAPI_s0.h5","TVnr_DLMIX_21023_gNB_FAPI_s13.h5","TVnr_ULMIX_21789_gNB_FAPI_s13.h5"]))
    LP.SCHED[75].config[1].channels = copy(cellarray(["TVnr_9447_gNB_FAPI_s0.h5","TVnr_ULMIX_21784_gNB_FAPI_s14.h5"]))
    LP.SCHED[76].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_ULMIX_21785_gNB_FAPI_s15.h5"]))
    LP.SCHED[77].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_21026_gNB_FAPI_s16.h5"]))
    LP.SCHED[78].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_21027_gNB_FAPI_s17.h5"]))
    LP.SCHED[79].config[1].channels = copy(cellarray(["TVnr_9446_gNB_FAPI_s0.h5","TVnr_DLMIX_21028_gNB_FAPI_s18.h5"]))
    LP.SCHED[80].config[1].channels = copy(cellarray(["TVnr_9444_gNB_FAPI_s0.h5","TVnr_DLMIX_21029_gNB_FAPI_s19.h5"]))
    return LP


@function
def case_655(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 4587-4663
    nCell = 1
    LP = struct()
    nSlot = 80
    LP.Cell_Configs = copy(cellarray(["TVnr_DLMIX_21030_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_ULMIX_21795_gNB_FAPI_s5.h5"]))
    bfwTvNames=cellarray(["TVnr_9449_gNB_FAPI_s0.h5","TVnr_9450_gNB_FAPI_s0.h5","TVnr_9451_gNB_FAPI_s0.h5","TVnr_9452_gNB_FAPI_s0.h5","TVnr_9453_gNB_FAPI_s0.h5","TVnr_9454_gNB_FAPI_s0.h5"])
    LP.config_static_harq_proc_id = copy(1)

    LP = init_launchPattern(LP, nSlot, nCell)
    for twoSubFrameIdx in arange(0, 1).reshape(-1):
        # First 20 slots (frame 0)
        LP.SCHED[dot(twoSubFrameIdx,40) + 1].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21030_gNB_FAPI_s0.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 2].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21031_gNB_FAPI_s1.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 3].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21032_gNB_FAPI_s2.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 7].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21036_gNB_FAPI_s6.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 8].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21037_gNB_FAPI_s7.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 9].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21038_gNB_FAPI_s8.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 10].config[1].channels = copy(cellarray([bfwTvNames[6],"TVnr_DLMIX_21039_gNB_FAPI_s9.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 11].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21040_gNB_FAPI_s10.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 12].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21041_gNB_FAPI_s11.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 13].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21042_gNB_FAPI_s12.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 17].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21046_gNB_FAPI_s16.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 18].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21047_gNB_FAPI_s17.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 19].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21048_gNB_FAPI_s18.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 20].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21049_gNB_FAPI_s19.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 21].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21050_gNB_FAPI_s0.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 22].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21051_gNB_FAPI_s1.h5"]))
        if twoSubFrameIdx == 0:
            LP.SCHED[dot(twoSubFrameIdx,40) + 23].config[1].channels = copy(cellarray(["TVnr_DLMIX_21052_gNB_FAPI_s2.h5"]))
        else:
            LP.SCHED[dot(twoSubFrameIdx,40) + 23].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21052_gNB_FAPI_s2.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 27].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21056_gNB_FAPI_s6.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 28].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21057_gNB_FAPI_s7.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 29].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21058_gNB_FAPI_s8.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 30].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21059_gNB_FAPI_s9.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 31].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21060_gNB_FAPI_s10.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 32].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21061_gNB_FAPI_s11.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 33].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21062_gNB_FAPI_s12.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 37].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21066_gNB_FAPI_s16.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 38].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21067_gNB_FAPI_s17.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 39].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21068_gNB_FAPI_s18.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 40].config[1].channels = copy(cellarray([bfwTvNames[2],"TVnr_DLMIX_21069_gNB_FAPI_s19.h5"]))

    # S/U/U config
    for subframeIdx in arange(0, 3).reshape(-1):
        dlmixTvSlot3=sprintf("TVnr_DLMIX_%d_gNB_FAPI_s3.h5",21033 + dot(mod(subframeIdx,2),20))
        if subframeIdx == 0 or subframeIdx == 2:
            LP.SCHED[dot(subframeIdx,20) + 4].config[1].channels = copy(cellarray([bfwTvNames[1],dlmixTvSlot3,"TVnr_ULMIX_21793_gNB_FAPI_s3.h5"]))
        else:
            LP.SCHED[dot(subframeIdx,20) + 4].config[1].channels = copy(cellarray([bfwTvNames[1],dlmixTvSlot3,"TVnr_ULMIX_21806_gNB_FAPI_s3.h5"]))
        LP.SCHED[dot(subframeIdx,20) + 5].config[1].channels = copy(cellarray([bfwTvNames[3],"TVnr_ULMIX_21794_gNB_FAPI_s4.h5"]))
        LP.SCHED[dot(subframeIdx,20) + 6].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_ULMIX_21795_gNB_FAPI_s5.h5"]))
        dlmixTvSlot13=sprintf("TVnr_DLMIX_%d_gNB_FAPI_s13.h5",21043 + dot(mod(subframeIdx,2),20))
        if subframeIdx == 0 or subframeIdx == 2:
            LP.SCHED[dot(subframeIdx,20) + 14].config[1].channels = copy(cellarray([bfwTvNames[1],dlmixTvSlot13,"TVnr_ULMIX_21803_gNB_FAPI_s13.h5"]))
        else:
            LP.SCHED[dot(subframeIdx,20) + 14].config[1].channels = copy(cellarray([bfwTvNames[1],dlmixTvSlot13,"TVnr_ULMIX_21807_gNB_FAPI_s13.h5"]))
        LP.SCHED[dot(subframeIdx,20) + 15].config[1].channels = copy(cellarray([bfwTvNames[5],"TVnr_ULMIX_21804_gNB_FAPI_s14.h5"]))
        LP.SCHED[dot(subframeIdx,20) + 16].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_ULMIX_21805_gNB_FAPI_s15.h5"]))

    # irregular slots 60,61,63
    LP.SCHED[61].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21034_gNB_FAPI_s0.h5"]))

    LP.SCHED[62].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21035_gNB_FAPI_s1.h5"]))

    LP.SCHED[64].config[1].channels = copy(cellarray([bfwTvNames[1],"TVnr_DLMIX_21044_gNB_FAPI_s3.h5","TVnr_ULMIX_21793_gNB_FAPI_s3.h5"]))

    return LP


@function
def case_656(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 4665-4741
    nCell = 1
    LP = struct()
    nSlot = 80
    LP.Cell_Configs = copy(cellarray(["TVnr_DLMIX_21070_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_ULMIX_21815_gNB_FAPI_s5.h5"]))
    bfwTvNames=cellarray(["TVnr_9455_gNB_FAPI_s0.h5","TVnr_9456_gNB_FAPI_s0.h5","TVnr_9457_gNB_FAPI_s0.h5","TVnr_9458_gNB_FAPI_s0.h5","TVnr_9459_gNB_FAPI_s0.h5","TVnr_9460_gNB_FAPI_s0.h5"])
    LP.config_static_harq_proc_id = copy(1)

    LP = init_launchPattern(LP, nSlot, nCell)
    for twoSubFrameIdx in arange(0, 1).reshape(-1):
        # First 20 slots (frame 0)
        LP.SCHED[dot(twoSubFrameIdx,40) + 1].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21070_gNB_FAPI_s0.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 2].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21071_gNB_FAPI_s1.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 3].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21072_gNB_FAPI_s2.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 7].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21076_gNB_FAPI_s6.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 8].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21077_gNB_FAPI_s7.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 9].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21078_gNB_FAPI_s8.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 10].config[1].channels = copy(cellarray([bfwTvNames[6],"TVnr_DLMIX_21079_gNB_FAPI_s9.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 11].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21080_gNB_FAPI_s10.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 12].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21081_gNB_FAPI_s11.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 13].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21082_gNB_FAPI_s12.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 17].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21086_gNB_FAPI_s16.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 18].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21087_gNB_FAPI_s17.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 19].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21088_gNB_FAPI_s18.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 20].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21089_gNB_FAPI_s19.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 21].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21090_gNB_FAPI_s0.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 22].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21091_gNB_FAPI_s1.h5"]))
        if twoSubFrameIdx == 0:
            LP.SCHED[dot(twoSubFrameIdx,40) + 23].config[1].channels = copy(cellarray(["TVnr_DLMIX_21092_gNB_FAPI_s2.h5"]))
        else:
            LP.SCHED[dot(twoSubFrameIdx,40) + 23].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21092_gNB_FAPI_s2.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 27].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21096_gNB_FAPI_s6.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 28].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21097_gNB_FAPI_s7.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 29].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21098_gNB_FAPI_s8.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 30].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21099_gNB_FAPI_s9.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 31].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21100_gNB_FAPI_s10.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 32].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21101_gNB_FAPI_s11.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 33].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21102_gNB_FAPI_s12.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 37].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21106_gNB_FAPI_s16.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 38].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21107_gNB_FAPI_s17.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 39].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21108_gNB_FAPI_s18.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 40].config[1].channels = copy(cellarray([bfwTvNames[2],"TVnr_DLMIX_21109_gNB_FAPI_s19.h5"]))

    # S/U/U config
    for subframeIdx in arange(0, 3).reshape(-1):
        dlmixTvSlot3=sprintf("TVnr_DLMIX_%d_gNB_FAPI_s3.h5",21073 + dot(mod(subframeIdx,2),20))
        if subframeIdx == 0 or subframeIdx == 2:
            LP.SCHED[dot(subframeIdx,20) + 4].config[1].channels = copy(cellarray([bfwTvNames[1],dlmixTvSlot3,"TVnr_ULMIX_21813_gNB_FAPI_s3.h5"]))
        else:
            LP.SCHED[dot(subframeIdx,20) + 4].config[1].channels = copy(cellarray([bfwTvNames[1],dlmixTvSlot3,"TVnr_ULMIX_21826_gNB_FAPI_s3.h5"]))
        LP.SCHED[dot(subframeIdx,20) + 5].config[1].channels = copy(cellarray([bfwTvNames[3],"TVnr_ULMIX_21814_gNB_FAPI_s4.h5"]))
        LP.SCHED[dot(subframeIdx,20) + 6].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_ULMIX_21815_gNB_FAPI_s5.h5"]))
        dlmixTvSlot13=sprintf("TVnr_DLMIX_%d_gNB_FAPI_s13.h5",21083 + dot(mod(subframeIdx,2),20))
        if subframeIdx == 0 or subframeIdx == 2:
            LP.SCHED[dot(subframeIdx,20) + 14].config[1].channels = copy(cellarray([bfwTvNames[1],dlmixTvSlot13,"TVnr_ULMIX_21823_gNB_FAPI_s13.h5"]))
        else:
            LP.SCHED[dot(subframeIdx,20) + 14].config[1].channels = copy(cellarray([bfwTvNames[1],dlmixTvSlot13,"TVnr_ULMIX_21827_gNB_FAPI_s13.h5"]))
        LP.SCHED[dot(subframeIdx,20) + 15].config[1].channels = copy(cellarray([bfwTvNames[5],"TVnr_ULMIX_21824_gNB_FAPI_s14.h5"]))
        LP.SCHED[dot(subframeIdx,20) + 16].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_ULMIX_21825_gNB_FAPI_s15.h5"]))

    # irregular slots 60,61,63
    LP.SCHED[61].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21074_gNB_FAPI_s0.h5"]))

    LP.SCHED[62].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21075_gNB_FAPI_s1.h5"]))

    LP.SCHED[64].config[1].channels = copy(cellarray([bfwTvNames[1],"TVnr_DLMIX_21084_gNB_FAPI_s3.h5","TVnr_ULMIX_21813_gNB_FAPI_s3.h5"]))

    return LP


@function
def case_657(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 4743-4815
    # 657: 2 SRS symbols in S slot
    nCell = 1
    LP = struct()
    nSlot = 80
    LP.Cell_Configs = copy(cellarray(["TVnr_DLMIX_20950_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_ULMIX_21755_gNB_FAPI_s5.h5"]))
    bfwTvNames=cellarray(["TVnr_9461_gNB_FAPI_s0.h5","TVnr_9462_gNB_FAPI_s0.h5","TVnr_9463_gNB_FAPI_s0.h5","TVnr_9464_gNB_FAPI_s0.h5","TVnr_9465_gNB_FAPI_s0.h5","TVnr_9466_gNB_FAPI_s0.h5","TVnr_9467_gNB_FAPI_s0.h5"])
    LP.config_static_harq_proc_id = copy(1)

    LP = init_launchPattern(LP, nSlot, nCell)
    for twoSubFrameIdx in arange(0, 1).reshape(-1):
        LP.SCHED[dot(twoSubFrameIdx,40) + 1].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20950_gNB_FAPI_s0.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 2].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20951_gNB_FAPI_s1.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 3].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20952_gNB_FAPI_s2.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 7].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20956_gNB_FAPI_s6.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 8].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20957_gNB_FAPI_s7.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 9].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20958_gNB_FAPI_s8.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 10].config[1].channels = copy(cellarray([bfwTvNames[6],"TVnr_DLMIX_20959_gNB_FAPI_s9.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 11].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20960_gNB_FAPI_s10.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 12].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20961_gNB_FAPI_s11.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 13].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20962_gNB_FAPI_s12.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 17].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20966_gNB_FAPI_s16.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 18].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20967_gNB_FAPI_s17.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 19].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20968_gNB_FAPI_s18.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 20].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20969_gNB_FAPI_s19.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 21].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20970_gNB_FAPI_s0.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 22].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20971_gNB_FAPI_s1.h5"]))
        if twoSubFrameIdx == 0:
            LP.SCHED[dot(twoSubFrameIdx,40) + 23].config[1].channels = copy(cellarray(["TVnr_DLMIX_20972_gNB_FAPI_s2.h5"]))
        else:
            LP.SCHED[dot(twoSubFrameIdx,40) + 23].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20972_gNB_FAPI_s2.h5"]))
        # S/U/U configured below
        LP.SCHED[dot(twoSubFrameIdx,40) + 27].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20976_gNB_FAPI_s6.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 28].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20977_gNB_FAPI_s7.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 29].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20978_gNB_FAPI_s8.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 30].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20979_gNB_FAPI_s9.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 31].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20980_gNB_FAPI_s10.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 32].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20981_gNB_FAPI_s11.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 33].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20982_gNB_FAPI_s12.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 37].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20986_gNB_FAPI_s16.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 38].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20987_gNB_FAPI_s17.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 39].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20988_gNB_FAPI_s18.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 40].config[1].channels = copy(cellarray([bfwTvNames[2],"TVnr_DLMIX_20989_gNB_FAPI_s19.h5"]))

    # S/U/U config
    for subframeIdx in arange(0, 3).reshape(-1):
        dlmixTvSlot3=sprintf("TVnr_DLMIX_%d_gNB_FAPI_s3.h5",20953 + dot(mod(subframeIdx,2),20))
        LP.SCHED[dot(subframeIdx,20) + 4].config[1].channels = copy(cellarray([bfwTvNames[1],dlmixTvSlot3,"TVnr_ULMIX_21753_gNB_FAPI_s3.h5"]))
        LP.SCHED[dot(subframeIdx,20) + 5].config[1].channels = copy(cellarray([bfwTvNames[3],"TVnr_ULMIX_21754_gNB_FAPI_s4.h5"]))
        LP.SCHED[dot(subframeIdx,20) + 6].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_ULMIX_21755_gNB_FAPI_s5.h5"]))
        dlmixTvSlot13=sprintf("TVnr_DLMIX_%d_gNB_FAPI_s13.h5",20963 + dot(mod(subframeIdx,2),20))
        LP.SCHED[dot(subframeIdx,20) + 14].config[1].channels = copy(cellarray([bfwTvNames[5],dlmixTvSlot13,"TVnr_ULMIX_21763_gNB_FAPI_s13.h5"]))
        LP.SCHED[dot(subframeIdx,20) + 15].config[1].channels = copy(cellarray([bfwTvNames[7],"TVnr_ULMIX_21764_gNB_FAPI_s14.h5"]))
        LP.SCHED[dot(subframeIdx,20) + 16].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_ULMIX_21765_gNB_FAPI_s15.h5"]))

    # irregular slots 60,61,63
    LP.SCHED[61].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20954_gNB_FAPI_s0.h5"]))

    LP.SCHED[62].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_20955_gNB_FAPI_s1.h5"]))

    LP.SCHED[64].config[1].channels = copy(cellarray([bfwTvNames[1],"TVnr_DLMIX_20964_gNB_FAPI_s3.h5","TVnr_ULMIX_21753_gNB_FAPI_s3.h5"]))

    return LP


@function
def case_658(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 4817-4893
    nCell = 1
    LP = struct()
    nSlot = 80
    LP.Cell_Configs = copy(cellarray(["TVnr_DLMIX_21110_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_ULMIX_21835_gNB_FAPI_s5.h5"]))
    bfwTvNames=cellarray(["TVnr_9469_gNB_FAPI_s0.h5","TVnr_9470_gNB_FAPI_s0.h5","TVnr_9471_gNB_FAPI_s0.h5","TVnr_9472_gNB_FAPI_s0.h5","TVnr_9473_gNB_FAPI_s0.h5","TVnr_9474_gNB_FAPI_s0.h5"])
    LP.config_static_harq_proc_id = copy(1)

    LP = init_launchPattern(LP, nSlot, nCell)
    for twoSubFrameIdx in arange(0, 1).reshape(-1):
        # First 20 slots (frame 0)
        LP.SCHED[dot(twoSubFrameIdx,40) + 1].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21110_gNB_FAPI_s0.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 2].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21111_gNB_FAPI_s1.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 3].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21112_gNB_FAPI_s2.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 7].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21116_gNB_FAPI_s6.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 8].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21117_gNB_FAPI_s7.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 9].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21118_gNB_FAPI_s8.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 10].config[1].channels = copy(cellarray([bfwTvNames[6],"TVnr_DLMIX_21119_gNB_FAPI_s9.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 11].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21120_gNB_FAPI_s10.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 12].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21121_gNB_FAPI_s11.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 13].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21122_gNB_FAPI_s12.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 17].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21126_gNB_FAPI_s16.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 18].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21127_gNB_FAPI_s17.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 19].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21128_gNB_FAPI_s18.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 20].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21129_gNB_FAPI_s19.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 21].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21130_gNB_FAPI_s0.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 22].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21131_gNB_FAPI_s1.h5"]))
        if twoSubFrameIdx == 0:
            LP.SCHED[dot(twoSubFrameIdx,40) + 23].config[1].channels = copy(cellarray(["TVnr_DLMIX_21132_gNB_FAPI_s2.h5"]))
        else:
            LP.SCHED[dot(twoSubFrameIdx,40) + 23].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21132_gNB_FAPI_s2.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 27].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21136_gNB_FAPI_s6.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 28].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21137_gNB_FAPI_s7.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 29].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21138_gNB_FAPI_s8.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 30].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21139_gNB_FAPI_s9.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 31].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21140_gNB_FAPI_s10.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 32].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21141_gNB_FAPI_s11.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 33].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21142_gNB_FAPI_s12.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 37].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21146_gNB_FAPI_s16.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 38].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21147_gNB_FAPI_s17.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 39].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21148_gNB_FAPI_s18.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 40].config[1].channels = copy(cellarray([bfwTvNames[2],"TVnr_DLMIX_21149_gNB_FAPI_s19.h5"]))

    # S/U/U config
    for subframeIdx in arange(0, 3).reshape(-1):
        dlmixTvSlot3=sprintf("TVnr_DLMIX_%d_gNB_FAPI_s3.h5",21113 + dot(mod(subframeIdx,2),20))
        if subframeIdx == 0 or subframeIdx == 2:
            LP.SCHED[dot(subframeIdx,20) + 4].config[1].channels = copy(cellarray([bfwTvNames[1],dlmixTvSlot3,"TVnr_ULMIX_21833_gNB_FAPI_s3.h5"]))
        else:
            LP.SCHED[dot(subframeIdx,20) + 4].config[1].channels = copy(cellarray([bfwTvNames[1],dlmixTvSlot3,"TVnr_ULMIX_21846_gNB_FAPI_s3.h5"]))
        LP.SCHED[dot(subframeIdx,20) + 5].config[1].channels = copy(cellarray([bfwTvNames[3],"TVnr_ULMIX_21834_gNB_FAPI_s4.h5"]))
        LP.SCHED[dot(subframeIdx,20) + 6].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_ULMIX_21835_gNB_FAPI_s5.h5"]))
        dlmixTvSlot13=sprintf("TVnr_DLMIX_%d_gNB_FAPI_s13.h5",21123 + dot(mod(subframeIdx,2),20))
        if subframeIdx == 0 or subframeIdx == 2:
            LP.SCHED[dot(subframeIdx,20) + 14].config[1].channels = copy(cellarray([bfwTvNames[1],dlmixTvSlot13,"TVnr_ULMIX_21843_gNB_FAPI_s13.h5"]))
        else:
            LP.SCHED[dot(subframeIdx,20) + 14].config[1].channels = copy(cellarray([bfwTvNames[1],dlmixTvSlot13,"TVnr_ULMIX_21847_gNB_FAPI_s13.h5"]))
        LP.SCHED[dot(subframeIdx,20) + 15].config[1].channels = copy(cellarray([bfwTvNames[5],"TVnr_ULMIX_21844_gNB_FAPI_s14.h5"]))
        LP.SCHED[dot(subframeIdx,20) + 16].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_ULMIX_21845_gNB_FAPI_s15.h5"]))

    # irregular slots 60,61,63
    LP.SCHED[61].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21114_gNB_FAPI_s0.h5"]))

    LP.SCHED[62].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21115_gNB_FAPI_s1.h5"]))

    LP.SCHED[64].config[1].channels = copy(cellarray([bfwTvNames[1],"TVnr_DLMIX_21124_gNB_FAPI_s3.h5","TVnr_ULMIX_21833_gNB_FAPI_s3.h5"]))

    return LP


@function
def case_659(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 4895-4971
    nCell = 1
    LP = struct()
    nSlot = 80
    LP.Cell_Configs = copy(cellarray(["TVnr_DLMIX_21150_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_ULMIX_21855_gNB_FAPI_s5.h5"]))
    bfwTvNames=cellarray(["TVnr_9475_gNB_FAPI_s0.h5","TVnr_9476_gNB_FAPI_s0.h5","TVnr_9477_gNB_FAPI_s0.h5","TVnr_9478_gNB_FAPI_s0.h5","TVnr_9479_gNB_FAPI_s0.h5","TVnr_9480_gNB_FAPI_s0.h5"])
    LP.config_static_harq_proc_id = copy(1)

    LP = init_launchPattern(LP, nSlot, nCell)
    for twoSubFrameIdx in arange(0, 1).reshape(-1):
        # First 20 slots (frame 0)
        LP.SCHED[dot(twoSubFrameIdx,40) + 1].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21150_gNB_FAPI_s0.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 2].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21151_gNB_FAPI_s1.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 3].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21152_gNB_FAPI_s2.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 7].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21156_gNB_FAPI_s6.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 8].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21157_gNB_FAPI_s7.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 9].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21158_gNB_FAPI_s8.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 10].config[1].channels = copy(cellarray([bfwTvNames[6],"TVnr_DLMIX_21159_gNB_FAPI_s9.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 11].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21160_gNB_FAPI_s10.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 12].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21161_gNB_FAPI_s11.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 13].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21162_gNB_FAPI_s12.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 17].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21166_gNB_FAPI_s16.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 18].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21167_gNB_FAPI_s17.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 19].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21168_gNB_FAPI_s18.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 20].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21169_gNB_FAPI_s19.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 21].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21170_gNB_FAPI_s0.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 22].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21171_gNB_FAPI_s1.h5"]))
        if twoSubFrameIdx == 0:
            LP.SCHED[dot(twoSubFrameIdx,40) + 23].config[1].channels = copy(cellarray(["TVnr_DLMIX_21172_gNB_FAPI_s2.h5"]))
        else:
            LP.SCHED[dot(twoSubFrameIdx,40) + 23].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21172_gNB_FAPI_s2.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 27].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21176_gNB_FAPI_s6.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 28].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21177_gNB_FAPI_s7.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 29].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21178_gNB_FAPI_s8.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 30].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21179_gNB_FAPI_s9.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 31].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21180_gNB_FAPI_s10.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 32].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21181_gNB_FAPI_s11.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 33].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21182_gNB_FAPI_s12.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 37].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21186_gNB_FAPI_s16.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 38].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21187_gNB_FAPI_s17.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 39].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21188_gNB_FAPI_s18.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 40].config[1].channels = copy(cellarray([bfwTvNames[2],"TVnr_DLMIX_21189_gNB_FAPI_s19.h5"]))

    # S/U/U config
    for subframeIdx in arange(0, 3).reshape(-1):
        dlmixTvSlot3=sprintf("TVnr_DLMIX_%d_gNB_FAPI_s3.h5",21153 + dot(mod(subframeIdx,2),20))
        if subframeIdx == 0 or subframeIdx == 2:
            LP.SCHED[dot(subframeIdx,20) + 4].config[1].channels = copy(cellarray([bfwTvNames[1],dlmixTvSlot3,"TVnr_ULMIX_21853_gNB_FAPI_s3.h5"]))
        else:
            LP.SCHED[dot(subframeIdx,20) + 4].config[1].channels = copy(cellarray([bfwTvNames[1],dlmixTvSlot3,"TVnr_ULMIX_21866_gNB_FAPI_s3.h5"]))
        LP.SCHED[dot(subframeIdx,20) + 5].config[1].channels = copy(cellarray([bfwTvNames[3],"TVnr_ULMIX_21854_gNB_FAPI_s4.h5"]))
        LP.SCHED[dot(subframeIdx,20) + 6].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_ULMIX_21855_gNB_FAPI_s5.h5"]))
        dlmixTvSlot13=sprintf("TVnr_DLMIX_%d_gNB_FAPI_s13.h5",21163 + dot(mod(subframeIdx,2),20))
        if subframeIdx == 0 or subframeIdx == 2:
            LP.SCHED[dot(subframeIdx,20) + 14].config[1].channels = copy(cellarray([bfwTvNames[1],dlmixTvSlot13,"TVnr_ULMIX_21863_gNB_FAPI_s13.h5"]))
        else:
            LP.SCHED[dot(subframeIdx,20) + 14].config[1].channels = copy(cellarray([bfwTvNames[1],dlmixTvSlot13,"TVnr_ULMIX_21867_gNB_FAPI_s13.h5"]))
        LP.SCHED[dot(subframeIdx,20) + 15].config[1].channels = copy(cellarray([bfwTvNames[5],"TVnr_ULMIX_21864_gNB_FAPI_s14.h5"]))
        LP.SCHED[dot(subframeIdx,20) + 16].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_ULMIX_21865_gNB_FAPI_s15.h5"]))

    # irregular slots 60,61,63
    LP.SCHED[61].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21154_gNB_FAPI_s0.h5"]))

    LP.SCHED[62].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21155_gNB_FAPI_s1.h5"]))

    LP.SCHED[64].config[1].channels = copy(cellarray([bfwTvNames[1],"TVnr_DLMIX_21164_gNB_FAPI_s3.h5","TVnr_ULMIX_21853_gNB_FAPI_s3.h5"]))

    return LP


@function
def case_660(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 4973-5049
    nCell = 1
    LP = struct()
    nSlot = 80
    LP.Cell_Configs = copy(cellarray(["TVnr_DLMIX_21190_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_ULMIX_21875_gNB_FAPI_s5.h5"]))
    bfwTvNames=cellarray(["TVnr_9481_gNB_FAPI_s0.h5","TVnr_9482_gNB_FAPI_s0.h5","TVnr_9483_gNB_FAPI_s0.h5","TVnr_9484_gNB_FAPI_s0.h5","TVnr_9485_gNB_FAPI_s0.h5","TVnr_9486_gNB_FAPI_s0.h5"])
    LP.config_static_harq_proc_id = copy(1)

    LP = init_launchPattern(LP, nSlot, nCell)
    for twoSubFrameIdx in arange(0, 1).reshape(-1):
        # First 20 slots (frame 0)
        LP.SCHED[dot(twoSubFrameIdx,40) + 1].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21190_gNB_FAPI_s0.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 2].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21191_gNB_FAPI_s1.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 3].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21192_gNB_FAPI_s2.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 7].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21196_gNB_FAPI_s6.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 8].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21197_gNB_FAPI_s7.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 9].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21198_gNB_FAPI_s8.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 10].config[1].channels = copy(cellarray([bfwTvNames[6],"TVnr_DLMIX_21199_gNB_FAPI_s9.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 11].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21200_gNB_FAPI_s10.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 12].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21201_gNB_FAPI_s11.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 13].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21202_gNB_FAPI_s12.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 17].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21206_gNB_FAPI_s16.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 18].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21207_gNB_FAPI_s17.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 19].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21208_gNB_FAPI_s18.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 20].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21209_gNB_FAPI_s19.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 21].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21210_gNB_FAPI_s0.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 22].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21211_gNB_FAPI_s1.h5"]))
        if twoSubFrameIdx == 0:
            LP.SCHED[dot(twoSubFrameIdx,40) + 23].config[1].channels = copy(cellarray(["TVnr_DLMIX_21212_gNB_FAPI_s2.h5"]))
        else:
            LP.SCHED[dot(twoSubFrameIdx,40) + 23].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21212_gNB_FAPI_s2.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 27].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21216_gNB_FAPI_s6.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 28].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21217_gNB_FAPI_s7.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 29].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21218_gNB_FAPI_s8.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 30].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21219_gNB_FAPI_s9.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 31].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21220_gNB_FAPI_s10.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 32].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21221_gNB_FAPI_s11.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 33].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21222_gNB_FAPI_s12.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 37].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21226_gNB_FAPI_s16.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 38].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21227_gNB_FAPI_s17.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 39].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21228_gNB_FAPI_s18.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 40].config[1].channels = copy(cellarray([bfwTvNames[2],"TVnr_DLMIX_21229_gNB_FAPI_s19.h5"]))

    # S/U/U config
    for subframeIdx in arange(0, 3).reshape(-1):
        dlmixTvSlot3=sprintf("TVnr_DLMIX_%d_gNB_FAPI_s3.h5",21193 + dot(mod(subframeIdx,2),20))
        if subframeIdx == 0 or subframeIdx == 2:
            LP.SCHED[dot(subframeIdx,20) + 4].config[1].channels = copy(cellarray([bfwTvNames[1],dlmixTvSlot3,"TVnr_ULMIX_21873_gNB_FAPI_s3.h5"]))
        else:
            LP.SCHED[dot(subframeIdx,20) + 4].config[1].channels = copy(cellarray([bfwTvNames[1],dlmixTvSlot3,"TVnr_ULMIX_21886_gNB_FAPI_s3.h5"]))
        LP.SCHED[dot(subframeIdx,20) + 5].config[1].channels = copy(cellarray([bfwTvNames[3],"TVnr_ULMIX_21874_gNB_FAPI_s4.h5"]))
        LP.SCHED[dot(subframeIdx,20) + 6].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_ULMIX_21875_gNB_FAPI_s5.h5"]))
        dlmixTvSlot13=sprintf("TVnr_DLMIX_%d_gNB_FAPI_s13.h5",21203 + dot(mod(subframeIdx,2),20))
        if subframeIdx == 0 or subframeIdx == 2:
            LP.SCHED[dot(subframeIdx,20) + 14].config[1].channels = copy(cellarray([bfwTvNames[1],dlmixTvSlot13,"TVnr_ULMIX_21883_gNB_FAPI_s13.h5"]))
        else:
            LP.SCHED[dot(subframeIdx,20) + 14].config[1].channels = copy(cellarray([bfwTvNames[1],dlmixTvSlot13,"TVnr_ULMIX_21887_gNB_FAPI_s13.h5"]))
        LP.SCHED[dot(subframeIdx,20) + 15].config[1].channels = copy(cellarray([bfwTvNames[5],"TVnr_ULMIX_21884_gNB_FAPI_s14.h5"]))
        LP.SCHED[dot(subframeIdx,20) + 16].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_ULMIX_21885_gNB_FAPI_s15.h5"]))

    # irregular slots 60,61,63
    LP.SCHED[61].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21194_gNB_FAPI_s0.h5"]))

    LP.SCHED[62].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21195_gNB_FAPI_s1.h5"]))

    LP.SCHED[64].config[1].channels = copy(cellarray([bfwTvNames[1],"TVnr_DLMIX_21204_gNB_FAPI_s3.h5","TVnr_ULMIX_21873_gNB_FAPI_s3.h5"]))

    return LP


@function
def case_661(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 5051-5127
    nCell = 1
    LP = struct()
    nSlot = 80
    LP.Cell_Configs = copy(cellarray(["TVnr_DLMIX_21230_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_ULMIX_21895_gNB_FAPI_s5.h5"]))
    bfwTvNames=cellarray(["TVnr_9487_gNB_FAPI_s0.h5","TVnr_9488_gNB_FAPI_s0.h5","TVnr_9489_gNB_FAPI_s0.h5","TVnr_9490_gNB_FAPI_s0.h5","TVnr_9491_gNB_FAPI_s0.h5","TVnr_9492_gNB_FAPI_s0.h5"])
    LP.config_static_harq_proc_id = copy(1)

    LP = init_launchPattern(LP, nSlot, nCell)
    for twoSubFrameIdx in arange(0, 1).reshape(-1):
        # First 20 slots (frame 0)
        LP.SCHED[dot(twoSubFrameIdx,40) + 1].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21230_gNB_FAPI_s0.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 2].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21231_gNB_FAPI_s1.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 3].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21232_gNB_FAPI_s2.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 7].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21236_gNB_FAPI_s6.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 8].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21237_gNB_FAPI_s7.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 9].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21238_gNB_FAPI_s8.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 10].config[1].channels = copy(cellarray([bfwTvNames[6],"TVnr_DLMIX_21239_gNB_FAPI_s9.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 11].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21240_gNB_FAPI_s10.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 12].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21241_gNB_FAPI_s11.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 13].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21242_gNB_FAPI_s12.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 17].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21246_gNB_FAPI_s16.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 18].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21247_gNB_FAPI_s17.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 19].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21248_gNB_FAPI_s18.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 20].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21249_gNB_FAPI_s19.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 21].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21250_gNB_FAPI_s0.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 22].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21251_gNB_FAPI_s1.h5"]))
        if twoSubFrameIdx == 0:
            LP.SCHED[dot(twoSubFrameIdx,40) + 23].config[1].channels = copy(cellarray(["TVnr_DLMIX_21252_gNB_FAPI_s2.h5"]))
        else:
            LP.SCHED[dot(twoSubFrameIdx,40) + 23].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21252_gNB_FAPI_s2.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 27].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21256_gNB_FAPI_s6.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 28].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21257_gNB_FAPI_s7.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 29].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21258_gNB_FAPI_s8.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 30].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21259_gNB_FAPI_s9.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 31].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21260_gNB_FAPI_s10.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 32].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21261_gNB_FAPI_s11.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 33].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21262_gNB_FAPI_s12.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 37].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21266_gNB_FAPI_s16.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 38].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21267_gNB_FAPI_s17.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 39].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21268_gNB_FAPI_s18.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 40].config[1].channels = copy(cellarray([bfwTvNames[2],"TVnr_DLMIX_21269_gNB_FAPI_s19.h5"]))

    # S/U/U config
    for subframeIdx in arange(0, 3).reshape(-1):
        dlmixTvSlot3=sprintf("TVnr_DLMIX_%d_gNB_FAPI_s3.h5",21233 + dot(mod(subframeIdx,2),20))
        if subframeIdx == 0 or subframeIdx == 2:
            LP.SCHED[dot(subframeIdx,20) + 4].config[1].channels = copy(cellarray([bfwTvNames[1],dlmixTvSlot3,"TVnr_ULMIX_21893_gNB_FAPI_s3.h5"]))
        else:
            LP.SCHED[dot(subframeIdx,20) + 4].config[1].channels = copy(cellarray([bfwTvNames[1],dlmixTvSlot3,"TVnr_ULMIX_21906_gNB_FAPI_s3.h5"]))
        LP.SCHED[dot(subframeIdx,20) + 5].config[1].channels = copy(cellarray([bfwTvNames[3],"TVnr_ULMIX_21894_gNB_FAPI_s4.h5"]))
        LP.SCHED[dot(subframeIdx,20) + 6].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_ULMIX_21895_gNB_FAPI_s5.h5"]))
        dlmixTvSlot13=sprintf("TVnr_DLMIX_%d_gNB_FAPI_s13.h5",21243 + dot(mod(subframeIdx,2),20))
        if subframeIdx == 0 or subframeIdx == 2:
            LP.SCHED[dot(subframeIdx,20) + 14].config[1].channels = copy(cellarray([bfwTvNames[1],dlmixTvSlot13,"TVnr_ULMIX_21903_gNB_FAPI_s13.h5"]))
        else:
            LP.SCHED[dot(subframeIdx,20) + 14].config[1].channels = copy(cellarray([bfwTvNames[1],dlmixTvSlot13,"TVnr_ULMIX_21907_gNB_FAPI_s13.h5"]))
        LP.SCHED[dot(subframeIdx,20) + 15].config[1].channels = copy(cellarray([bfwTvNames[5],"TVnr_ULMIX_21904_gNB_FAPI_s14.h5"]))
        LP.SCHED[dot(subframeIdx,20) + 16].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_ULMIX_21905_gNB_FAPI_s15.h5"]))

    # irregular slots 60,61,63
    LP.SCHED[61].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21234_gNB_FAPI_s0.h5"]))

    LP.SCHED[62].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21235_gNB_FAPI_s1.h5"]))

    LP.SCHED[64].config[1].channels = copy(cellarray([bfwTvNames[1],"TVnr_DLMIX_21244_gNB_FAPI_s3.h5","TVnr_ULMIX_21893_gNB_FAPI_s3.h5"]))

    return LP


@function
def case_662(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 5129-5201
    # 662: 2 SRS symbols in S slot
    nCell = 1
    LP = struct()
    nSlot = 80
    LP.Cell_Configs = copy(cellarray(["TVnr_DLMIX_21270_gNB_FAPI_s0.h5"]))
    LP.UL_Cell_Configs = copy(cellarray(["TVnr_ULMIX_21915_gNB_FAPI_s5.h5"]))
    bfwTvNames=cellarray(["TVnr_9493_gNB_FAPI_s0.h5","TVnr_9494_gNB_FAPI_s0.h5","TVnr_9495_gNB_FAPI_s0.h5","TVnr_9496_gNB_FAPI_s0.h5","TVnr_9497_gNB_FAPI_s0.h5","TVnr_9498_gNB_FAPI_s0.h5","TVnr_9499_gNB_FAPI_s0.h5"])
    LP.config_static_harq_proc_id = copy(1)

    LP = init_launchPattern(LP, nSlot, nCell)
    for twoSubFrameIdx in arange(0, 1).reshape(-1):
        LP.SCHED[dot(twoSubFrameIdx,40) + 1].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21270_gNB_FAPI_s0.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 2].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21271_gNB_FAPI_s1.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 3].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21272_gNB_FAPI_s2.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 7].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21276_gNB_FAPI_s6.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 8].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21277_gNB_FAPI_s7.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 9].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21278_gNB_FAPI_s8.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 10].config[1].channels = copy(cellarray([bfwTvNames[6],"TVnr_DLMIX_21279_gNB_FAPI_s9.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 11].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21280_gNB_FAPI_s10.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 12].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21281_gNB_FAPI_s11.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 13].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21282_gNB_FAPI_s12.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 17].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21286_gNB_FAPI_s16.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 18].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21287_gNB_FAPI_s17.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 19].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21288_gNB_FAPI_s18.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 20].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21289_gNB_FAPI_s19.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 21].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21290_gNB_FAPI_s0.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 22].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21291_gNB_FAPI_s1.h5"]))
        if twoSubFrameIdx == 0:
            LP.SCHED[dot(twoSubFrameIdx,40) + 23].config[1].channels = copy(cellarray(["TVnr_DLMIX_21292_gNB_FAPI_s2.h5"]))
        else:
            LP.SCHED[dot(twoSubFrameIdx,40) + 23].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21292_gNB_FAPI_s2.h5"]))
        # S/U/U configured below
        LP.SCHED[dot(twoSubFrameIdx,40) + 27].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21296_gNB_FAPI_s6.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 28].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21297_gNB_FAPI_s7.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 29].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21298_gNB_FAPI_s8.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 30].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21299_gNB_FAPI_s9.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 31].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21300_gNB_FAPI_s10.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 32].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21301_gNB_FAPI_s11.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 33].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21302_gNB_FAPI_s12.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 37].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21306_gNB_FAPI_s16.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 38].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21307_gNB_FAPI_s17.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 39].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21308_gNB_FAPI_s18.h5"]))
        LP.SCHED[dot(twoSubFrameIdx,40) + 40].config[1].channels = copy(cellarray([bfwTvNames[2],"TVnr_DLMIX_21309_gNB_FAPI_s19.h5"]))

    # S/U/U config
    for subframeIdx in arange(0, 3).reshape(-1):
        dlmixTvSlot3=sprintf("TVnr_DLMIX_%d_gNB_FAPI_s3.h5",21273 + dot(mod(subframeIdx,2),20))
        LP.SCHED[dot(subframeIdx,20) + 4].config[1].channels = copy(cellarray([bfwTvNames[1],dlmixTvSlot3,"TVnr_ULMIX_21753_gNB_FAPI_s3.h5"]))
        LP.SCHED[dot(subframeIdx,20) + 5].config[1].channels = copy(cellarray([bfwTvNames[3],"TVnr_ULMIX_21914_gNB_FAPI_s4.h5"]))
        LP.SCHED[dot(subframeIdx,20) + 6].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_ULMIX_21915_gNB_FAPI_s5.h5"]))
        dlmixTvSlot13=sprintf("TVnr_DLMIX_%d_gNB_FAPI_s13.h5",21283 + dot(mod(subframeIdx,2),20))
        LP.SCHED[dot(subframeIdx,20) + 14].config[1].channels = copy(cellarray([bfwTvNames[5],dlmixTvSlot13,"TVnr_ULMIX_21763_gNB_FAPI_s13.h5"]))
        LP.SCHED[dot(subframeIdx,20) + 15].config[1].channels = copy(cellarray([bfwTvNames[7],"TVnr_ULMIX_21924_gNB_FAPI_s14.h5"]))
        LP.SCHED[dot(subframeIdx,20) + 16].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_ULMIX_21925_gNB_FAPI_s15.h5"]))

    # irregular slots 60,61,63
    LP.SCHED[61].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21274_gNB_FAPI_s0.h5"]))

    LP.SCHED[62].config[1].channels = copy(cellarray([bfwTvNames[4],"TVnr_DLMIX_21275_gNB_FAPI_s1.h5"]))

    LP.SCHED[64].config[1].channels = copy(cellarray([bfwTvNames[1],"TVnr_DLMIX_21284_gNB_FAPI_s3.h5","TVnr_ULMIX_21753_gNB_FAPI_s3.h5"]))

    return LP


@function
def case_700(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 5203-5225
    # S slot: 3, 13, 23, 33
    # U slot: 4, 5, 14, 15, 24, 25, 34, 35
    nCell = 2
    nSlot = 40
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_ULMIX_4300_gNB_FAPI_s3.h5","TVnr_ULMIX_4300_gNB_FAPI_s3.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_ULMIX_4300_gNB_FAPI_s3.h5"]))
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_ULMIX_4301_gNB_FAPI_s4.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_ULMIX_4302_gNB_FAPI_s5.h5"]))
    LP.SCHED[14].config[2].channels = copy(cellarray(["TVnr_ULMIX_4303_gNB_FAPI_s13.h5"]))
    LP.SCHED[15].config[2].channels = copy(cellarray(["TVnr_ULMIX_4304_gNB_FAPI_s14.h5"]))
    LP.SCHED[16].config[2].channels = copy(cellarray(["TVnr_ULMIX_4305_gNB_FAPI_s15.h5"]))
    LP.SCHED[24].config[1].channels = copy(cellarray(["TVnr_ULMIX_4306_gNB_FAPI_s23.h5"]))
    LP.SCHED[25].config[2].channels = copy(cellarray(["TVnr_ULMIX_4307_gNB_FAPI_s24.h5"]))
    LP.SCHED[26].config[1].channels = copy(cellarray(["TVnr_ULMIX_4308_gNB_FAPI_s25.h5"]))
    LP.SCHED[34].config[1].channels = copy(cellarray(["TVnr_ULMIX_4309_gNB_FAPI_s33.h5"]))
    LP.SCHED[34].config[2].channels = copy(cellarray(["TVnr_ULMIX_4309_gNB_FAPI_s33.h5"]))
    LP.SCHED[35].config[1].channels = copy(cellarray(["TVnr_ULMIX_4310_gNB_FAPI_s34.h5"]))
    LP.SCHED[35].config[2].channels = copy(cellarray(["TVnr_ULMIX_4310_gNB_FAPI_s34.h5"]))
    LP.SCHED[36].config[1].channels = copy(cellarray(["TVnr_ULMIX_4311_gNB_FAPI_s35.h5"]))
    LP.SCHED[36].config[2].channels = copy(cellarray(["TVnr_ULMIX_4311_gNB_FAPI_s35.h5"]))
    return LP


@function
def case_701(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 5227-5249
    # S slot: 3, 13, 23, 33
    # U slot: 4, 5, 14, 15, 24, 25, 34, 35
    nCell = 2
    nSlot = 40
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_ULMIX_3928_gNB_FAPI_s3.h5","TVnr_ULMIX_3928_gNB_FAPI_s3.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_ULMIX_3928_gNB_FAPI_s3.h5"]))
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_ULMIX_3929_gNB_FAPI_s4.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_ULMIX_3930_gNB_FAPI_s5.h5"]))
    LP.SCHED[14].config[2].channels = copy(cellarray(["TVnr_ULMIX_3931_gNB_FAPI_s13.h5"]))
    LP.SCHED[15].config[2].channels = copy(cellarray(["TVnr_ULMIX_3932_gNB_FAPI_s14.h5"]))
    LP.SCHED[16].config[2].channels = copy(cellarray(["TVnr_ULMIX_3933_gNB_FAPI_s15.h5"]))
    LP.SCHED[24].config[1].channels = copy(cellarray(["TVnr_ULMIX_3934_gNB_FAPI_s23.h5"]))
    LP.SCHED[25].config[2].channels = copy(cellarray(["TVnr_ULMIX_3935_gNB_FAPI_s24.h5"]))
    LP.SCHED[26].config[1].channels = copy(cellarray(["TVnr_ULMIX_3936_gNB_FAPI_s25.h5"]))
    LP.SCHED[34].config[1].channels = copy(cellarray(["TVnr_ULMIX_3937_gNB_FAPI_s33.h5"]))
    LP.SCHED[34].config[2].channels = copy(cellarray(["TVnr_ULMIX_3937_gNB_FAPI_s33.h5"]))
    LP.SCHED[35].config[1].channels = copy(cellarray(["TVnr_ULMIX_3938_gNB_FAPI_s34.h5"]))
    LP.SCHED[35].config[2].channels = copy(cellarray(["TVnr_ULMIX_3938_gNB_FAPI_s34.h5"]))
    LP.SCHED[36].config[1].channels = copy(cellarray(["TVnr_ULMIX_3939_gNB_FAPI_s35.h5"]))
    LP.SCHED[36].config[2].channels = copy(cellarray(["TVnr_ULMIX_3939_gNB_FAPI_s35.h5"]))
    return LP


@function
def case_702(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 5251-5273
    # S slot: 3, 13, 23, 33
    # U slot: 4, 5, 14, 15, 24, 25, 34, 35
    nCell = 2
    nSlot = 40
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_ULMIX_4312_gNB_FAPI_s3.h5","TVnr_ULMIX_4312_gNB_FAPI_s3.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_ULMIX_4312_gNB_FAPI_s3.h5"]))
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_ULMIX_4313_gNB_FAPI_s4.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_ULMIX_4314_gNB_FAPI_s5.h5"]))
    LP.SCHED[14].config[2].channels = copy(cellarray(["TVnr_ULMIX_4315_gNB_FAPI_s13.h5"]))
    LP.SCHED[15].config[2].channels = copy(cellarray(["TVnr_ULMIX_4316_gNB_FAPI_s14.h5"]))
    LP.SCHED[16].config[2].channels = copy(cellarray(["TVnr_ULMIX_4317_gNB_FAPI_s15.h5"]))
    LP.SCHED[24].config[1].channels = copy(cellarray(["TVnr_ULMIX_4318_gNB_FAPI_s23.h5"]))
    LP.SCHED[25].config[2].channels = copy(cellarray(["TVnr_ULMIX_4319_gNB_FAPI_s24.h5"]))
    LP.SCHED[26].config[1].channels = copy(cellarray(["TVnr_ULMIX_4320_gNB_FAPI_s25.h5"]))
    LP.SCHED[34].config[1].channels = copy(cellarray(["TVnr_ULMIX_4321_gNB_FAPI_s33.h5"]))
    LP.SCHED[34].config[2].channels = copy(cellarray(["TVnr_ULMIX_4321_gNB_FAPI_s33.h5"]))
    LP.SCHED[35].config[1].channels = copy(cellarray(["TVnr_ULMIX_4322_gNB_FAPI_s34.h5"]))
    LP.SCHED[35].config[2].channels = copy(cellarray(["TVnr_ULMIX_4322_gNB_FAPI_s34.h5"]))
    LP.SCHED[36].config[1].channels = copy(cellarray(["TVnr_ULMIX_4323_gNB_FAPI_s35.h5"]))
    LP.SCHED[36].config[2].channels = copy(cellarray(["TVnr_ULMIX_4323_gNB_FAPI_s35.h5"]))
    return LP


@function
def case_703(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 5275-5297
    # S slot: 3, 13, 23, 33
    # U slot: 4, 5, 14, 15, 24, 25, 34, 35
    nCell = 2
    nSlot = 40
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_ULMIX_4324_gNB_FAPI_s3.h5","TVnr_ULMIX_4327_gNB_FAPI_s13.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_ULMIX_4324_gNB_FAPI_s3.h5"]))
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_ULMIX_4325_gNB_FAPI_s4.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_ULMIX_4326_gNB_FAPI_s5.h5"]))
    LP.SCHED[14].config[2].channels = copy(cellarray(["TVnr_ULMIX_4327_gNB_FAPI_s13.h5"]))
    LP.SCHED[15].config[2].channels = copy(cellarray(["TVnr_ULMIX_4328_gNB_FAPI_s14.h5"]))
    LP.SCHED[16].config[2].channels = copy(cellarray(["TVnr_ULMIX_4329_gNB_FAPI_s15.h5"]))
    LP.SCHED[24].config[1].channels = copy(cellarray(["TVnr_ULMIX_4330_gNB_FAPI_s23.h5"]))
    LP.SCHED[25].config[2].channels = copy(cellarray(["TVnr_ULMIX_4331_gNB_FAPI_s24.h5"]))
    LP.SCHED[26].config[1].channels = copy(cellarray(["TVnr_ULMIX_4332_gNB_FAPI_s25.h5"]))
    LP.SCHED[34].config[1].channels = copy(cellarray(["TVnr_ULMIX_4333_gNB_FAPI_s33.h5"]))
    LP.SCHED[34].config[2].channels = copy(cellarray(["TVnr_ULMIX_4327_gNB_FAPI_s13.h5"]))
    LP.SCHED[35].config[1].channels = copy(cellarray(["TVnr_ULMIX_4334_gNB_FAPI_s34.h5"]))
    LP.SCHED[35].config[2].channels = copy(cellarray(["TVnr_ULMIX_4328_gNB_FAPI_s14.h5"]))
    LP.SCHED[36].config[1].channels = copy(cellarray(["TVnr_ULMIX_4335_gNB_FAPI_s35.h5"]))
    LP.SCHED[36].config[2].channels = copy(cellarray(["TVnr_ULMIX_4329_gNB_FAPI_s15.h5"]))
    return LP


@function
def case_704(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 5299-5338
    # S slot: 3, 13, 23, 33
    # U slot: 4, 5, 14, 15, 24, 25, 34, 35
    nCell = 2
    nSlot = 40
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_ULMIX_3920_gNB_FAPI_s3.h5","TVnr_ULMIX_3921_gNB_FAPI_s3.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)

    # below TVs are for slot {3,4,5} but can be used for slot 10*n+{3,4,5}
    # SRS only:    4300:4311
    # SRS + PRACH: 4324:4335
    # 3~5: mix
    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_ULMIX_3920_gNB_FAPI_s3.h5"]))
    LP.SCHED[4].config[2].channels = copy(cellarray(["TVnr_ULMIX_3921_gNB_FAPI_s3.h5"]))
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_ULMIX_3926_gNB_FAPI_s4.h5"]))
    LP.SCHED[5].config[2].channels = copy(cellarray(["TVnr_ULMIX_3940_gNB_FAPI_s4.h5"]))
    LP.SCHED[6].config[1].channels = copy(cellarray(["TVnr_ULMIX_3927_gNB_FAPI_s5.h5"]))
    LP.SCHED[6].config[2].channels = copy(cellarray(["TVnr_ULMIX_3941_gNB_FAPI_s5.h5"]))

    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_ULMIX_4315_gNB_FAPI_s13.h5"]))
    LP.SCHED[14].config[2].channels = copy(cellarray(["TVnr_ULMIX_4303_gNB_FAPI_s13.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_ULMIX_4316_gNB_FAPI_s14.h5"]))
    LP.SCHED[15].config[2].channels = copy(cellarray(["TVnr_ULMIX_3932_gNB_FAPI_s14.h5"]))
    LP.SCHED[16].config[1].channels = copy(cellarray(["TVnr_ULMIX_4326_gNB_FAPI_s5.h5"]))
    LP.SCHED[16].config[2].channels = copy(cellarray(["TVnr_ULMIX_4329_gNB_FAPI_s15.h5"]))

    LP.SCHED[24].config[1].channels = copy(cellarray(["TVnr_ULMIX_3934_gNB_FAPI_s23.h5"]))
    LP.SCHED[24].config[2].channels = copy(cellarray(["TVnr_ULMIX_4318_gNB_FAPI_s23.h5"]))
    LP.SCHED[25].config[1].channels = copy(cellarray(["TVnr_ULMIX_4325_gNB_FAPI_s4.h5"]))
    LP.SCHED[25].config[2].channels = copy(cellarray(["TVnr_ULMIX_4328_gNB_FAPI_s14.h5"]))
    LP.SCHED[26].config[1].channels = copy(cellarray(["TVnr_ULMIX_4308_gNB_FAPI_s25.h5"]))
    LP.SCHED[26].config[2].channels = copy(cellarray(["TVnr_ULMIX_4320_gNB_FAPI_s25.h5"]))

    LP.SCHED[34].config[1].channels = copy(cellarray(["TVnr_ULMIX_4333_gNB_FAPI_s33.h5"]))
    LP.SCHED[34].config[2].channels = copy(cellarray(["TVnr_ULMIX_4336_gNB_FAPI_s33.h5"]))
    LP.SCHED[35].config[1].channels = copy(cellarray(["TVnr_ULMIX_4322_gNB_FAPI_s34.h5"]))
    LP.SCHED[35].config[2].channels = copy(cellarray(["TVnr_ULMIX_4310_gNB_FAPI_s34.h5"]))
    LP.SCHED[36].config[1].channels = copy(cellarray(["TVnr_ULMIX_4323_gNB_FAPI_s35.h5"]))
    LP.SCHED[36].config[2].channels = copy(cellarray(["TVnr_ULMIX_3939_gNB_FAPI_s35.h5"]))
    return LP


@function
def case_705(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 5340-5359
    # S slot: 3, 13, 23, 33
    # U slot: 4, 5, 14, 15, 24, 25, 34, 35
    nCell = 1
    nSlot = 40
    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_ULMIX_4300_gNB_FAPI_s3.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)

    LP.SCHED[4].config[1].channels = copy(cellarray(["TVnr_ULMIX_4300_gNB_FAPI_s3.h5"]))

    LP.SCHED[14].config[1].channels = copy(cellarray(["TVnr_ULMIX_4303_gNB_FAPI_s13.h5"]))
    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_ULMIX_4304_gNB_FAPI_s14.h5"]))
    LP.SCHED[25].config[1].channels = copy(cellarray(["TVnr_ULMIX_4307_gNB_FAPI_s24.h5"]))
    LP.SCHED[26].config[1].channels = copy(cellarray(["TVnr_ULMIX_4308_gNB_FAPI_s25.h5"]))

    LP.SCHED[34].config[1].channels = copy(cellarray(["TVnr_ULMIX_4309_gNB_FAPI_s33.h5"]))
    LP.SCHED[35].config[1].channels = copy(cellarray(["TVnr_ULMIX_4310_gNB_FAPI_s34.h5"]))
    LP.SCHED[36].config[1].channels = copy(cellarray(["TVnr_ULMIX_4311_gNB_FAPI_s35.h5"]))
    return LP


@function
def case_2000(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 5361-5380
    nCell = 1

    nSlot = 20

    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_7816_gNB_FAPI_s4.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.config_static_harq_proc_id = copy(1)

    # Configure specific slots with test vectors
    # Slot 4: First test vector
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_7816_gNB_FAPI_s4.h5"]))

    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_7817_gNB_FAPI_s9.h5"]))

    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_7818_gNB_FAPI_s14.h5"]))

    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_7819_gNB_FAPI_s19.h5"]))
    return LP


@function
def case_2001(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 5382-5405
    nCell = 2

    nSlot = 20

    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_7800_gNB_FAPI_s4.h5","TVnr_7804_gNB_FAPI_s4.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.config_static_harq_proc_id = copy(1)

    # Configure specific slots with test vectors for both cells
    # Slot 4: First test vector pair
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_7816_gNB_FAPI_s4.h5"]))
    LP.SCHED[5].config[2].channels = copy(cellarray(["TVnr_7804_gNB_FAPI_s4.h5"]))

    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_7817_gNB_FAPI_s9.h5"]))
    LP.SCHED[10].config[2].channels = copy(cellarray(["TVnr_7805_gNB_FAPI_s9.h5"]))

    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_7818_gNB_FAPI_s14.h5"]))
    LP.SCHED[15].config[2].channels = copy(cellarray(["TVnr_7806_gNB_FAPI_s14.h5"]))

    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_7819_gNB_FAPI_s19.h5"]))
    LP.SCHED[20].config[2].channels = copy(cellarray(["TVnr_7807_gNB_FAPI_s19.h5"]))
    return LP


def _build_case_2002_2007_pattern(nSlot: object) -> struct:

    LP = struct()
    nCell = 4

    nSlot = 20

    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_7800_gNB_FAPI_s4.h5","TVnr_7804_gNB_FAPI_s4.h5","TVnr_7808_gNB_FAPI_s4.h5","TVnr_7812_gNB_FAPI_s4.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.config_static_harq_proc_id = copy(1)

    # Configure specific slots with test vectors for all four cells
    # Slot 4: First test vector set
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_7816_gNB_FAPI_s4.h5"]))
    LP.SCHED[5].config[2].channels = copy(cellarray(["TVnr_7804_gNB_FAPI_s4.h5"]))
    LP.SCHED[5].config[3].channels = copy(cellarray(["TVnr_7808_gNB_FAPI_s4.h5"]))
    LP.SCHED[5].config[4].channels = copy(cellarray(["TVnr_7812_gNB_FAPI_s4.h5"]))

    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_7817_gNB_FAPI_s9.h5"]))
    LP.SCHED[10].config[2].channels = copy(cellarray(["TVnr_7805_gNB_FAPI_s9.h5"]))
    LP.SCHED[10].config[3].channels = copy(cellarray(["TVnr_7809_gNB_FAPI_s9.h5"]))
    LP.SCHED[10].config[4].channels = copy(cellarray(["TVnr_7813_gNB_FAPI_s9.h5"]))

    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_7818_gNB_FAPI_s14.h5"]))
    LP.SCHED[15].config[2].channels = copy(cellarray(["TVnr_7806_gNB_FAPI_s14.h5"]))
    LP.SCHED[15].config[3].channels = copy(cellarray(["TVnr_7810_gNB_FAPI_s14.h5"]))
    LP.SCHED[15].config[4].channels = copy(cellarray(["TVnr_7814_gNB_FAPI_s14.h5"]))

    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_7819_gNB_FAPI_s19.h5"]))
    LP.SCHED[20].config[2].channels = copy(cellarray(["TVnr_7807_gNB_FAPI_s19.h5"]))
    LP.SCHED[20].config[3].channels = copy(cellarray(["TVnr_7811_gNB_FAPI_s19.h5"]))
    LP.SCHED[20].config[4].channels = copy(cellarray(["TVnr_7815_gNB_FAPI_s19.h5"]))
    return LP


@function
def case_2002(caseNum=None, nSlot=None, *args, **kwargs):
    # Original source lines 5407-5439
    return _build_case_2002_2007_pattern(nSlot)


@function
def case_2003(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 5441-5464
    nCell = 2

    nSlot = 20

    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_7800_gNB_FAPI_s4.h5","TVnr_7804_gNB_FAPI_s4.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.config_static_harq_proc_id = copy(1)

    # Configure specific slots with test vectors for both cells
    # Slot 4: First test vector pair
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_7824_gNB_FAPI_s4.h5"]))
    LP.SCHED[5].config[2].channels = copy(cellarray(["TVnr_7828_gNB_FAPI_s4.h5"]))

    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_7825_gNB_FAPI_s9.h5"]))
    LP.SCHED[10].config[2].channels = copy(cellarray(["TVnr_7829_gNB_FAPI_s9.h5"]))

    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_7826_gNB_FAPI_s14.h5"]))
    LP.SCHED[15].config[2].channels = copy(cellarray(["TVnr_7830_gNB_FAPI_s14.h5"]))

    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_7827_gNB_FAPI_s19.h5"]))
    LP.SCHED[20].config[2].channels = copy(cellarray(["TVnr_7831_gNB_FAPI_s19.h5"]))
    return LP


@function
def case_2004(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 5466-5489
    nCell = 2

    nSlot = 20

    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_7800_gNB_FAPI_s4.h5","TVnr_7804_gNB_FAPI_s4.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.config_static_harq_proc_id = copy(1)

    # Configure specific slots with test vectors for all four UL configurations
    # Slot 4: First test vector set
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_7816_gNB_FAPI_s4.h5"]))
    LP.SCHED[5].config[2].channels = copy(cellarray(["TVnr_7820_gNB_FAPI_s4.h5"]))

    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_7817_gNB_FAPI_s9.h5"]))
    LP.SCHED[10].config[2].channels = copy(cellarray(["TVnr_7821_gNB_FAPI_s9.h5"]))

    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_7818_gNB_FAPI_s14.h5"]))
    LP.SCHED[15].config[2].channels = copy(cellarray(["TVnr_7822_gNB_FAPI_s14.h5"]))

    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_7819_gNB_FAPI_s19.h5"]))
    LP.SCHED[20].config[2].channels = copy(cellarray(["TVnr_7823_gNB_FAPI_s19.h5"]))
    return LP


@function
def case_2005(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 5491-5523
    nCell = 4

    nSlot = 20

    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_7800_gNB_FAPI_s4.h5","TVnr_7804_gNB_FAPI_s4.h5","TVnr_7808_gNB_FAPI_s4.h5","TVnr_7812_gNB_FAPI_s4.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.config_static_harq_proc_id = copy(1)

    # Configure specific slots with test vectors for all four cells
    # Slot 4: First test vector set
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_7824_gNB_FAPI_s4.h5"]))
    LP.SCHED[5].config[2].channels = copy(cellarray(["TVnr_7828_gNB_FAPI_s4.h5"]))
    LP.SCHED[5].config[3].channels = copy(cellarray(["TVnr_7824_gNB_FAPI_s4.h5"]))
    LP.SCHED[5].config[4].channels = copy(cellarray(["TVnr_7828_gNB_FAPI_s4.h5"]))

    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_7825_gNB_FAPI_s9.h5"]))
    LP.SCHED[10].config[2].channels = copy(cellarray(["TVnr_7829_gNB_FAPI_s9.h5"]))
    LP.SCHED[10].config[3].channels = copy(cellarray(["TVnr_7825_gNB_FAPI_s9.h5"]))
    LP.SCHED[10].config[4].channels = copy(cellarray(["TVnr_7829_gNB_FAPI_s9.h5"]))

    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_7826_gNB_FAPI_s14.h5"]))
    LP.SCHED[15].config[2].channels = copy(cellarray(["TVnr_7830_gNB_FAPI_s14.h5"]))
    LP.SCHED[15].config[3].channels = copy(cellarray(["TVnr_7826_gNB_FAPI_s14.h5"]))
    LP.SCHED[15].config[4].channels = copy(cellarray(["TVnr_7830_gNB_FAPI_s14.h5"]))

    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_7827_gNB_FAPI_s19.h5"]))
    LP.SCHED[20].config[2].channels = copy(cellarray(["TVnr_7831_gNB_FAPI_s19.h5"]))
    LP.SCHED[20].config[3].channels = copy(cellarray(["TVnr_7827_gNB_FAPI_s19.h5"]))
    LP.SCHED[20].config[4].channels = copy(cellarray(["TVnr_7831_gNB_FAPI_s19.h5"]))
    return LP


@function
def case_2006(caseNum=None, nSlot=None, *args, **kwargs):

    LP = struct()
    # Original source lines 5525-5557
    nCell = 4

    nSlot = 20

    LP = struct()
    LP.Cell_Configs = copy(cellarray(["TVnr_7800_gNB_FAPI_s4.h5","TVnr_7804_gNB_FAPI_s4.h5","TVnr_7808_gNB_FAPI_s4.h5","TVnr_7812_gNB_FAPI_s4.h5"]))
    LP = init_launchPattern(LP, nSlot, nCell)
    LP.config_static_harq_proc_id = copy(1)

    # Configure specific slots with test vectors for all four cells
    # Slot 4: First test vector set
    LP.SCHED[5].config[1].channels = copy(cellarray(["TVnr_7816_gNB_FAPI_s4.h5"]))
    LP.SCHED[5].config[2].channels = copy(cellarray(["TVnr_7820_gNB_FAPI_s4.h5"]))
    LP.SCHED[5].config[3].channels = copy(cellarray(["TVnr_7816_gNB_FAPI_s4.h5"]))
    LP.SCHED[5].config[4].channels = copy(cellarray(["TVnr_7820_gNB_FAPI_s4.h5"]))

    LP.SCHED[10].config[1].channels = copy(cellarray(["TVnr_7817_gNB_FAPI_s9.h5"]))
    LP.SCHED[10].config[2].channels = copy(cellarray(["TVnr_7821_gNB_FAPI_s9.h5"]))
    LP.SCHED[10].config[3].channels = copy(cellarray(["TVnr_7817_gNB_FAPI_s9.h5"]))
    LP.SCHED[10].config[4].channels = copy(cellarray(["TVnr_7821_gNB_FAPI_s9.h5"]))

    LP.SCHED[15].config[1].channels = copy(cellarray(["TVnr_7818_gNB_FAPI_s14.h5"]))
    LP.SCHED[15].config[2].channels = copy(cellarray(["TVnr_7822_gNB_FAPI_s14.h5"]))
    LP.SCHED[15].config[3].channels = copy(cellarray(["TVnr_7818_gNB_FAPI_s14.h5"]))
    LP.SCHED[15].config[4].channels = copy(cellarray(["TVnr_7822_gNB_FAPI_s14.h5"]))

    LP.SCHED[20].config[1].channels = copy(cellarray(["TVnr_7819_gNB_FAPI_s19.h5"]))
    LP.SCHED[20].config[2].channels = copy(cellarray(["TVnr_7823_gNB_FAPI_s19.h5"]))
    LP.SCHED[20].config[3].channels = copy(cellarray(["TVnr_7819_gNB_FAPI_s19.h5"]))
    LP.SCHED[20].config[4].channels = copy(cellarray(["TVnr_7823_gNB_FAPI_s19.h5"]))
    return LP


@function
def case_2007(caseNum=None, nSlot=None, *args, **kwargs):
    # Original source lines 5559-5591
    return _build_case_2002_2007_pattern(nSlot)


_CASE_BUILDERS = {
    1: case_1,
    2: case_2,
    3: case_3,
    4: case_4,
    5: case_5,
    6: case_6,
    7: case_7,
    11: case_11,
    12: case_12,
    13: case_13,
    14: case_14,
    15: case_15,
    16: case_16,
    17: case_17,
    18: case_18,
    19: case_19,
    20: case_20,
    21: case_21,
    22: case_22,
    23: case_23,
    24: case_24,
    25: case_25,
    26: case_26,
    27: case_27,
    28: case_28,
    29: case_29,
    30: case_30,
    32: case_32,
    33: case_33,
    34: case_34,
    36: case_36,
    37: case_37,
    41: case_41,
    42: case_42,
    43: case_43,
    44: case_44,
    45: case_45,
    46: case_46,
    51: case_51,
    52: case_52,
    53: case_53,
    54: case_54,
    55: case_55,
    56: case_56,
    57: case_57,
    58: case_58,
    59: case_59,
    60: case_60,
    61: case_61,
    62: case_62,
    63: case_63,
    64: case_64,
    65: case_65,
    66: case_66,
    67: case_67,
    68: case_68,
    69: case_69,
    70: case_70,
    73: case_73,
    74: case_74,
    75: case_75,
    76: case_76,
    77: case_77,
    78: case_78,
    79: case_79,
    80: case_80,
    81: case_81,
    82: case_82,
    83: case_83,
    84: case_84,
    85: case_85,
    86: case_86,
    90: case_90,
    91: case_91,
    92: case_92,
    93: case_93,
    94: case_94,
    95: case_95,
    96: case_96,
    97: case_97,
    98: case_98,
    99: case_99,
    100: case_100,
    101: case_101,
    102: case_102,
    103: case_103,
    104: case_104,
    105: case_105,
    106: case_106,
    107: case_107,
    108: case_108,
    109: case_109,
    110: case_110,
    111: case_111,
    112: case_112,
    113: case_113,
    114: case_114,
    115: case_115,
    116: case_116,
    117: case_117,
    118: case_118,
    119: case_119,
    120: case_120,
    121: case_121,
    122: case_122,
    123: case_123,
    124: case_124,
    125: case_125,
    126: case_126,
    127: case_127,
    128: case_128,
    129: case_129,
    130: case_130,
    131: case_131,
    132: case_132,
    133: case_133,
    134: case_134,
    135: case_135,
    136: case_136,
    137: case_137,
    138: case_138,
    139: case_139,
    140: case_140,
    141: case_141,
    142: case_142,
    143: case_143,
    144: case_144,
    145: case_145,
    146: case_146,
    147: case_147,
    148: case_148,
    149: case_149,
    150: case_150,
    151: case_151,
    152: case_152,
    153: case_153,
    154: case_154,
    155: case_155,
    156: case_156,
    157: case_157,
    158: case_158,
    159: case_159,
    160: case_160,
    165: case_165,
    166: case_166,
    167: case_167,
    168: case_168,
    169: case_169,
    170: case_170,
    171: case_171,
    190: case_190,
    200: case_200,
    201: case_201,
    202: case_202,
    300: case_300,
    301: case_301,
    302: case_302,
    501: case_501,
    502: case_502,
    503: case_503,
    504: case_504,
    505: case_505,
    506: case_506,
    507: case_507,
    508: case_508,
    601: case_601,
    602: case_602,
    603: case_603,
    606: case_606,
    607: case_607,
    608: case_608,
    609: case_609,
    610: case_610,
    611: case_611,
    612: case_612,
    613: case_613,
    614: case_614,
    615: case_615,
    616: case_616,
    617: case_617,
    618: case_618,
    619: case_619,
    620: case_620,
    621: case_621,
    622: case_622,
    623: case_623,
    624: case_624,
    625: case_625,
    626: case_626,
    627: case_627,
    628: case_628,
    629: case_629,
    630: case_630,
    631: case_631,
    632: case_632,
    633: case_633,
    634: case_634,
    635: case_635,
    636: case_636,
    637: case_637,
    638: case_638,
    639: case_639,
    640: case_640_641,
    641: case_640_641,
    642: case_642,
    643: case_643,
    644: case_644_645_646_647,
    645: case_644_645_646_647,
    646: case_644_645_646_647,
    647: case_644_645_646_647,
    648: case_648,
    649: case_649_650_651_652,
    650: case_649_650_651_652,
    651: case_649_650_651_652,
    652: case_649_650_651_652,
    653: case_653,
    654: case_654,
    655: case_655,
    656: case_656,
    657: case_657,
    658: case_658,
    659: case_659,
    660: case_660,
    661: case_661,
    662: case_662,
    700: case_700,
    701: case_701,
    702: case_702,
    703: case_703,
    704: case_704,
    705: case_705,
    2000: case_2000,
    2001: case_2001,
    2002: case_2002,
    2003: case_2003,
    2004: case_2004,
    2005: case_2005,
    2006: case_2006,
    2007: case_2007,
}


@function
def init_launchPattern(LP=None, nSlot=None, nCell=None, *args, **kwargs):

    for idxSlot in arange(1, nSlot).reshape(-1):
        for idxCell in arange(1, nCell).reshape(-1):
            LP.SCHED[idxSlot].config[idxCell].cell_index = copy(idxCell - 1)
            # nr_matlab/test/genLaunchPatternFile.m:5609
            LP.SCHED[idxSlot].config[idxCell].channels = copy(cellarray([]))
            # nr_matlab/test/genLaunchPatternFile.m:5610
            LP.SCHED[idxSlot].slot = copy(idxSlot - 1)
    # nr_matlab/test/genLaunchPatternFile.m:5611

    return LP


@function
def populateLPhelper2Slot(params=None, *args, **kwargs):

    nCell = 1
    # nr_matlab/test/genLaunchPatternFile.m:5618
    nSlot = 20
    # nr_matlab/test/genLaunchPatternFile.m:5619
    LP = struct()
    # nr_matlab/test/genLaunchPatternFile.m:5620
    LP.Cell_Configs = copy(cellarray([params.data_TV]))
    # nr_matlab/test/genLaunchPatternFile.m:5621
    LP = init_launchPattern(LP, nSlot, nCell)
    # nr_matlab/test/genLaunchPatternFile.m:5622
    slot_adj = 0
    # nr_matlab/test/genLaunchPatternFile.m:5623
    if params.data_TV[5] == "7":
        slot_adj = 4
    # nr_matlab/test/genLaunchPatternFile.m:5625

    LP.SCHED[1 + slot_adj].config[1].channels = copy(cellarray([params.bfw_TV]))
    # nr_matlab/test/genLaunchPatternFile.m:5627
    LP.SCHED[2 + slot_adj].config[1].channels = copy(cellarray([params.data_TV]))
    # nr_matlab/test/genLaunchPatternFile.m:5628
    return LP


@function
def populateLPhelper40Slot(params=None, *args, **kwargs):

    ##40 slot pattern: SRS + BFW + PDSCH/PUSCH on all slots (DDDSUUDDDD)
    nCell = 1
    # nr_matlab/test/genLaunchPatternFile.m:5633
    LP = struct()
    # nr_matlab/test/genLaunchPatternFile.m:5634
    nSlot = 40
    # nr_matlab/test/genLaunchPatternFile.m:5635
    LP.Cell_Configs = copy(cellarray([params.BFW_DL_TV]))
    # nr_matlab/test/genLaunchPatternFile.m:5636
    LP = init_launchPattern(LP, nSlot, nCell)
    # nr_matlab/test/genLaunchPatternFile.m:5637

    LP.SCHED[4].config[1].channels = copy(cellarray([params.SRS_DL_TV]))
    # nr_matlab/test/genLaunchPatternFile.m:5639

    if isfield(params, "SRS_UL_TV"):
        LP.SCHED[14].config[1].channels = copy(cellarray([params.SRS_UL_TV]))
    # nr_matlab/test/genLaunchPatternFile.m:5642

    # Subframe 2
    LP.SCHED[21].config[1].channels = copy(cellarray([params.BFW_DL_TV,params.PDSCH_TV]))
    # nr_matlab/test/genLaunchPatternFile.m:5645
    LP.SCHED[22].config[1].channels = copy(cellarray([params.BFW_DL_TV,params.PDSCH_TV]))
    # nr_matlab/test/genLaunchPatternFile.m:5646
    LP.SCHED[23].config[1].channels = copy(cellarray([params.PDSCH_TV]))
    # nr_matlab/test/genLaunchPatternFile.m:5647
    LP.SCHED[24].config[1].channels = copy(cellarray([params.BFW_UL_TV]))
    # nr_matlab/test/genLaunchPatternFile.m:5648
    LP.SCHED[25].config[1].channels = copy(cellarray([params.BFW_UL_TV,params.PUSCH_TV]))
    # nr_matlab/test/genLaunchPatternFile.m:5649
    LP.SCHED[26].config[1].channels = copy(cellarray([params.BFW_DL_TV,params.PUSCH_TV]))
    # nr_matlab/test/genLaunchPatternFile.m:5650
    LP.SCHED[27].config[1].channels = copy(cellarray([params.BFW_DL_TV,params.PDSCH_TV]))
    # nr_matlab/test/genLaunchPatternFile.m:5651
    LP.SCHED[28].config[1].channels = copy(cellarray([params.BFW_DL_TV,params.PDSCH_TV]))
    # nr_matlab/test/genLaunchPatternFile.m:5652
    LP.SCHED[29].config[1].channels = copy(cellarray([params.BFW_DL_TV,params.PDSCH_TV]))
    # nr_matlab/test/genLaunchPatternFile.m:5653
    LP.SCHED[30].config[1].channels = copy(cellarray([params.BFW_DL_TV,params.PDSCH_TV]))
    # nr_matlab/test/genLaunchPatternFile.m:5654

    LP.SCHED[31].config[1].channels = copy(cellarray([params.BFW_DL_TV,params.PDSCH_TV]))
    # nr_matlab/test/genLaunchPatternFile.m:5656
    LP.SCHED[32].config[1].channels = copy(cellarray([params.BFW_DL_TV,params.PDSCH_TV]))
    # nr_matlab/test/genLaunchPatternFile.m:5657
    LP.SCHED[33].config[1].channels = copy(cellarray([params.PDSCH_TV]))
    # nr_matlab/test/genLaunchPatternFile.m:5658
    LP.SCHED[34].config[1].channels = copy(cellarray([params.BFW_UL_TV]))
    # nr_matlab/test/genLaunchPatternFile.m:5659
    LP.SCHED[35].config[1].channels = copy(cellarray([params.BFW_UL_TV,params.PUSCH_TV]))
    # nr_matlab/test/genLaunchPatternFile.m:5660
    LP.SCHED[36].config[1].channels = copy(cellarray([params.BFW_DL_TV,params.PUSCH_TV]))
    # nr_matlab/test/genLaunchPatternFile.m:5661
    LP.SCHED[37].config[1].channels = copy(cellarray([params.BFW_DL_TV,params.PDSCH_TV]))
    # nr_matlab/test/genLaunchPatternFile.m:5662
    LP.SCHED[38].config[1].channels = copy(cellarray([params.BFW_DL_TV,params.PDSCH_TV]))
    # nr_matlab/test/genLaunchPatternFile.m:5663
    LP.SCHED[39].config[1].channels = copy(cellarray([params.BFW_DL_TV,params.PDSCH_TV]))
    # nr_matlab/test/genLaunchPatternFile.m:5664
    LP.SCHED[40].config[1].channels = copy(cellarray([params.PDSCH_TV]))
    # nr_matlab/test/genLaunchPatternFile.m:5665
    return LP


@function
def buildMixedCellPattern(params=None, *args, **kwargs):

    LP = struct()
    # nr_matlab/test/genLaunchPatternFile.m:5669
    DL_prefix = "TVnr_DLMIX_"
    # nr_matlab/test/genLaunchPatternFile.m:5670
    UL_prefix = "TVnr_ULMIX_"
    # nr_matlab/test/genLaunchPatternFile.m:5671
    postfix = "_gNB_FAPI_s0.h5"
    # nr_matlab/test/genLaunchPatternFile.m:5672
    dl_tcs=concat([[9472,9512,9552,9592,9632,9632,9792,9672,9832,9712,9912,10232,9872,9752,9912,9912,9912,9912,9912,10232,9952,10072,9992,10112,10032,10152,9912,10232,9912,9912,9912,9912,9472,9512,9552,9592,10192,9632,9672,9672,9712,9712,9912,10232,9752,9752,9912,9912,9912,9912,9912,10232,10072,10072,10112,10112,10152,10152,9912,10232,9912,9912,9912,9912],[7872,7892,7912,7932,7952,7952,8032,7972,8052,7992,8092,8252,8072,8012,8092,8092,8092,8092,8092,8252,8112,8172,8132,8192,8152,8212,8092,8252,8092,8092,8092,8092,7872,7892,7912,7932,8232,7952,7972,7972,7992,7992,8092,8252,8012,8012,8092,8092,8092,8092,8092,8252,8172,8172,8192,8192,8212,8212,8092,8252,8092,8092,8092,8092],[10452,10492,10532,10572,10612,10612,10772,10652,10812,10692,10892,11212,10852,10732,10892,10892,10892,10892,10892,11212,10932,11052,10972,11092,11012,11132,10892,11212,10892,10892,10892,10892,10452,10492,10532,10572,11172,10612,10652,10652,10692,10692,10892,11212,10732,10732,10892,10892,10892,10892,10892,11212,11052,11052,11092,11092,11132,11132,10892,11212,10892,10892,10892,10892]])
    # nr_matlab/test/genLaunchPatternFile.m:5673
    ul_slots = concat([4, 5])
    # nr_matlab/test/genLaunchPatternFile.m:5697
    spacing = concat([40, 20, 40])
    # nr_matlab/test/genLaunchPatternFile.m:5698
    starting_ul = concat([4471, 3360, 3600])
    # nr_matlab/test/genLaunchPatternFile.m:5699
    ul_config = concat([4511, 3380, 3640])
    # nr_matlab/test/genLaunchPatternFile.m:5700
    negative_TV = "TVnr_7532_gNB_FAPI_s0.h5"
    # nr_matlab/test/genLaunchPatternFile.m:5701
    _unused_neg_slot = concat([14])
    # nr_matlab/test/genLaunchPatternFile.m:5702
    _unused_neg_cell = concat([1])
    # nr_matlab/test/genLaunchPatternFile.m:5703
    nSlot = dot((length(dl_tcs) / (10 - length(ul_slots))), 10)
    # nr_matlab/test/genLaunchPatternFile.m:5704

    nPatterns = size(dl_tcs, 1)
    # nr_matlab/test/genLaunchPatternFile.m:5705
    nCell = params.nCell
    # nr_matlab/test/genLaunchPatternFile.m:5706

    LP.Cell_Configs = copy(cellarray([]))
    # nr_matlab/test/genLaunchPatternFile.m:5707
    LP.UL_Cell_Configs = copy(cellarray([]))
    # nr_matlab/test/genLaunchPatternFile.m:5708
    for cell_index in arange(1, nCell).reshape(-1):
        tc_num = dl_tcs(mod(cell_index - 1, nPatterns) + 1, 1) + cell_index - 1
        # nr_matlab/test/genLaunchPatternFile.m:5710
        LP.Cell_Configs[cell_index] = char(DL_prefix + string(tc_num) + postfix)
        # nr_matlab/test/genLaunchPatternFile.m:5711
        tc_num = ul_config(mod(cell_index - 1, nPatterns) + 1) + cell_index - 1
        # nr_matlab/test/genLaunchPatternFile.m:5712
        LP.UL_Cell_Configs[cell_index] = char(UL_prefix + string(tc_num) + postfix)
    # nr_matlab/test/genLaunchPatternFile.m:5713

    LP = init_launchPattern(LP, nSlot, nCell)
    # nr_matlab/test/genLaunchPatternFile.m:5715
    for cell_index in arange(1, nCell).reshape(-1):
        dl_idx = 1
        # nr_matlab/test/genLaunchPatternFile.m:5717
        ul_tc = starting_ul(mod(cell_index - 1, nPatterns) + 1) + cell_index - 1
        # nr_matlab/test/genLaunchPatternFile.m:5718
        for slot in arange(1, nSlot).reshape(-1):
            if (sum(slot == params.neg_slot) > 0) and (
                sum(cell_index == params.neg_cell) > 0
            ):
                file = copy(negative_TV)
            # nr_matlab/test/genLaunchPatternFile.m:5721
            else:
                if sum(mod(slot - 1, 10) == ul_slots) > 0:
                    if mod(slot - 1, 20) == ul_slots(1):
                        ul_tc = (
                            starting_ul(mod(cell_index - 1, nPatterns) + 1)
                            + cell_index
                            - 1
                        )
                    # nr_matlab/test/genLaunchPatternFile.m:5724
                    file = UL_prefix + string(ul_tc) + postfix
                    # nr_matlab/test/genLaunchPatternFile.m:5726
                    ul_tc = ul_tc + spacing(
                        mod(cell_index - 1, length(starting_ul)) + 1
                    )
                # nr_matlab/test/genLaunchPatternFile.m:5727
                else:
                    file = (
                        DL_prefix
                        + string(
                            dl_tcs(mod(cell_index - 1, nPatterns) + 1, dl_idx)
                            + cell_index
                            - 1
                        )
                        + postfix
                    )
                    # nr_matlab/test/genLaunchPatternFile.m:5729
                    dl_idx = dl_idx + 1
            # nr_matlab/test/genLaunchPatternFile.m:5730
            LP.SCHED[slot].config[cell_index].channels = copy(cellarray([char(file)]))
    # nr_matlab/test/genLaunchPatternFile.m:5732

    return LP


def gen_launch_pattern(caseNum, tv_dir="GPU_test_input"):
    """Translate MATLAB ``gen_launch_pattern`` and emit one YAML file."""
    caseNum = int(caseNum)
    target_dir = Path(tv_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    if caseNum == 604:
        source = target_dir / "launch_pattern_F08_8C_57.yaml"
        target = target_dir / "launch_pattern_nrSim_90604.yaml"
        if source.exists():
            shutil.copyfile(source, target)
            return target
        warning("TC-90604: GPU_test_input/launch_pattern_F08_8C_57.yaml does not exist !!!")
        return None
    builder = _CASE_BUILDERS.get(caseNum)
    if builder is None:
        return None
    LP = builder(caseNum, 20)
    target = target_dir / f"launch_pattern_nrSim_9{caseNum:04d}.yaml"
    WriteYaml(target, LP)
    return target


def genLaunchPatternFile(caseSet=None, tv_dir="GPU_test_input", *, workers=1):
    """Translate the MATLAB entry point, including its numeric selector rule."""
    validate_workers(workers)
    if caseSet is None or isinstance(caseSet, str):
        caseList = range(1, 2008)
    elif np.asarray(caseSet).ndim == 0:
        caseList = [int(caseSet)]
    else:
        caseList = np.asarray(caseSet).reshape(-1, order="F").tolist()
    if workers == 1:
        for caseNum in caseList:
            gen_launch_pattern(caseNum, tv_dir=tv_dir)
        return 0
    calls = [
        (
            "aerial_lls.regression.launch_patterns.genLaunchPatternFile",
            "gen_launch_pattern",
            (int(caseNum),),
            {"tv_dir": str(tv_dir)},
        )
        for caseNum in caseList
    ]
    chunksize = adaptive_chunksize(len(calls), workers, target_chunks_per_worker=16)
    for _, output in run_case_calls(calls, workers, chunksize=chunksize):
        replay_output(output)
    return 0


__all__=[
    "genLaunchPatternFile","gen_launch_pattern","init_launchPattern",
    "populateLPhelper2Slot","populateLPhelper40Slot","buildMixedCellPattern",
]

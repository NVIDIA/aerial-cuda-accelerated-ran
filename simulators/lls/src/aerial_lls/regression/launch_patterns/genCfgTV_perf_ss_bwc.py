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

"""Complete translation of ``genCfgTV_perf_ss_bwc.m``."""

from __future__ import annotations

import math
import shutil
from pathlib import Path

import numpy as np

from aerial_lls.artifacts.simulation import emit_artifact_sequence
from aerial_lls.interop.matlab.payload import matlab_global_rng
from aerial_lls.interop.matlab.structure import struct
from aerial_lls.interop.matlab.twister import MatlabTwister
from aerial_lls.regression.parallel_cases import (
    replay_output,
    run_case_calls,
    validate_workers,
)
from aerial_lls.runtime import DownlinkOwnerComponents, capture_artifact_requests
from aerial_lls.sim.configuration.cfgBfw import cfgBfw
from aerial_lls.sim.configuration.initSysPar import initSysPar
from aerial_lls.sim.slots.native_downlink import (
    execute_native_downlink,
    prepare_native_downlink,
)

# The retained Level-1 LLS campaign reaches the F09 BWC serial stream after
# 212,648 Threefry values.  The common scheduler makes that formerly implicit
# cross-stage state explicit at the GeneratorRequest boundary.
LLS_F09_BWC_INITIAL_RNG_OFFSET = 212648


def genCfgTV_perf_ss_bwc(spreadsheet, *, case_names=None, workers=1):
    """Generate BWC fixtures, parallelizing RNG-independent F14 cases."""

    validate_workers(workers)
    path = Path(spreadsheet)
    if not path.is_file():
        raise FileNotFoundError(spreadsheet)
    try:
        import pandas as pd
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "pandas and openpyxl are required for XLSM BWC generation"
        ) from exc
    requested_cases = None if case_names is None else {str(name) for name in case_names}
    nCompErrs = nTvGen = 0
    for pipeline in pd.ExcelFile(path).sheet_names:
        if pipeline not in ("F14 - PDSCH", "F09 - PDSCH"):
            continue
        raw = pd.read_excel(path, sheet_name=pipeline, header=None)
        while raw.shape[1] and raw.iloc[:, 0].isna().all():
            raw = raw.iloc[:, 1:]
        headers = raw.iloc[1, 2:]
        data = raw.iloc[2:16, 2:]
        cases = []
        for column, name in enumerate(headers):
            if pd.isna(name) or (
                requested_cases is not None and str(name) not in requested_cases
            ):
                continue
            cases.append((pipeline, str(name), data.iloc[:, column].tolist()))
        nCompChecks = nTvGen = len(cases)
        nCompErrs = _execute_bwc_cases(
            cases,
            workers,
            parallel=pipeline.startswith("F14"),
        )
        print("-----------")
        print(
            f"Total Compliance TC = {nCompChecks}, PASS = {nCompChecks - nCompErrs}, FAIL = {nCompErrs}, Total TV generated = {nTvGen}\n"
        )
    return nCompErrs, nTvGen


def _execute_bwc_cases(cases, workers, *, parallel):
    if workers <= 1 or not parallel:
        # F09 consumes one process-global MATLAB stream across cases.  It
        # remains serial until its random inputs can be materialized and
        # transferred without changing that ordering contract.
        return sum(_execute_bwc_case(*case) for case in cases)
    calls = [
        (
            "aerial_lls.regression.launch_patterns.genCfgTV_perf_ss_bwc",
            "_execute_bwc_case",
            case,
            {},
        )
        for case in cases
    ]
    errors = 0
    for result, output in run_case_calls(calls, workers, chunksize=1):
        replay_output(output)
        errors += int(result)
    return errors


def _execute_bwc_case(pipeline, name, values):
    rf = int(values[2])
    layers = int(values[3])
    prb = int(values[4])
    users = int(values[12])
    layers_per_user = int(values[13])
    n_ueg = 1
    base = str(name).replace("-DS-", "-BW-")
    legacy_stem = f"TV_cuphy_{base}_slot0_MIMO{users * layers_per_user}x{rf}_PRB{prb}"
    n_prb_grp = math.floor(prb / 2 + 0.5)
    # Every F14 case resets its local Twister stream and is independent. F09
    # continues the caller's process-global stream and is kept serial above.
    rng_stream = matlab_global_rng()
    if pipeline[:3] == "F14":
        try:
            from aerial_lls.regression.reference_tv.bfw.get_BFC_TV import get_BFC_TV
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "F14 BWC generation requires the later standalone get_BFC_TV translation"
            ) from exc
        rng_stream = MatlabTwister(0)
        get_BFC_TV(
            nLayers=layers,
            L_gNB=64,
            nWeights=n_prb_grp,
            tvName=f"{legacy_stem}.h5",
            stream=rng_stream,
        )
    tv = f"bfw2_TV_cuphy_{base}_slot0_MIMO{users * layers_per_user}x{rf}_PRB{prb}"
    system = initSysPar(
        struct(
            dl=1,
            ul=0,
            ssb=0,
            pdcch=0,
            pdsch=0,
            csirs=0,
            prach=0,
            pucch=0,
            pusch=0,
            srs=0,
            bfw=n_ueg,
        ),
        rng_stream=rng_stream,
    )
    system.SimCtrl.genTV.slotIdx = 0
    system.SimCtrl.N_slot_run = 1
    system.SimCtrl.genTV.enable = 1
    system.SimCtrl.genTV.TVname = tv
    system.Chan[0].SNR = 30
    system.SimCtrl.bf.N_SRS_CHEST_BUFF = users
    system.SimCtrl.N_UE = users
    system.srsChEstBuff = []
    n_gnb_ant = 64 if pipeline[:3] == "F14" else 32
    for ue in range(users):
        system.srsChEstBuff.append(
            struct(
                ueIdx=ue,
                startPrbGrp=0,
                nPrbGrp=n_prb_grp,
                nUeAnt=4,
                prbGrpSize=2,
                gainDB=0,
                startValidPrg=0,
                nValidPrg=273,
                nGnbAnt=n_gnb_ant,
            )
        )
    system.SimCtrl.bf.N_UE_GRP = n_ueg
    system.bfw = []
    for idx in range(n_ueg):
        bfw = cfgBfw()
        bfw.update(
            struct(
                startPrbGrp=0,
                startPrb=0,
                nPrbGrp=n_prb_grp,
                nRxAnt=n_gnb_ant,
                nBfLayers=layers,
                ueIdxs=np.repeat(np.arange(users), layers_per_user),
                ueLayersIdxs=np.tile(np.arange(layers_per_user), users),
                coefBufIdx=idx,
                prbGrpSize=2,
                nPrb=n_prb_grp * 2,
            )
        )
        bfw["lambda"] = 0
        system.bfw.append(bfw)
    with capture_artifact_requests() as artifacts:
        result = execute_native_downlink(
            prepare_native_downlink(system, copy_configuration=False),
            DownlinkOwnerComponents.create(int(system.SimCtrl.N_UE)),
        )
    emit_artifact_sequence(artifacts)
    system = result.SysPar
    n_errors = 0
    testPass = True
    for bfw in system.SimCtrl.results.bfw:
        if bfw.minBfSinr < 26:
            n_errors += 1
            testPass = False
    if not testPass:
        print(f"{tv}.h5  NOT PASS Compliance check!")
    generated = Path("GPU_test_input") / f"{tv}_BFW_gNB_CUPHY_s0.h5"
    if generated.exists():
        shutil.move(generated, Path("GPU_test_input") / f"{tv}.h5")
    return n_errors


__all__ = ["LLS_F09_BWC_INITIAL_RNG_OFFSET", "genCfgTV_perf_ss_bwc"]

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

"""Complete translation of ``config/updateAlloc.m``."""

from __future__ import annotations

from aerial_lls.interop.matlab.structure import struct


def updateAlloc(SysPar):
    testAlloc = SysPar.testAlloc
    n_ue = int(SysPar.SimCtrl.N_UE)
    sim = SysPar.SimCtrl
    sim.gNB = struct(
        Nant=SysPar.carrier.Nant_gNB, tx=struct(alloc=[]), rx=struct(alloc=[])
    )
    sim.results = struct()

    for channel in ("ssb", "pdcch", "csirs", "pdsch", "bfw"):
        for index in range(_count(testAlloc, channel)):
            sim.gNB.tx.alloc.append(struct(type=channel, idx=index))

    result_defaults = {
        "prach": struct(totalCnt=0, falseCnt=0, missCnt=0, prmbCnt=0),
        "pucch": struct(
            totalCnt=0,
            totalUciCnt=0,
            misssr=0,
            falsesr=0,
            missack=0,
            nack2ack=0,
            falseCnt=0,
            errorCnt=0,
            snrdB=[],
            taEstMicroSec=[],
        ),
        "srs": struct(totalCnt=0, snrErr=0, toErr=0, hestErr=0),
        "pusch": struct(
            cbCnt=0,
            cbErrorCnt=0,
            tbCnt=0,
            tbErrorCnt=0,
            harqErrCnt=0,
            csi1ErrCnt=0,
            csi2ErrCnt=0,
            cfoEstHz=[],
            toEstMicroSec=[],
            sinrdB=[],
            postEqSinrdB=[],
            LDPC_numItr=[],
            LDPC_badItrCnt=[],
            chEstErrorPower=[],
            chEstReferencePower=[],
            chEstNmseDb=[],
            NMSE_ChestError_dB=[],
            cbErr=[],
            derateCbs=[],
            derateCbs_percentiles=[],
            derateCbs_centralMoments=[],
            Hest=[],
            Hgenie=[],
            interf_Hgenie=[],
            genie_nCov=[],
            genie_CQI=[],
            genie_sinrdB=[],
            genie_postEqSinrdB=[],
        ),
    }
    for channel in ("prach", "pucch", "srs", "pusch"):
        count = _count(testAlloc, channel)
        if count:
            sim.results[channel] = []
        for index in range(count):
            sim.gNB.rx.alloc.append(struct(type=channel, idx=index))
            sim.results[channel].append(_copy_struct(result_defaults[channel]))

    # Declarative cached configurations may omit MATLAB's preallocated UE
    # cell.  MATLAB recreates/extends it by indexed assignment below.
    if "UE" not in sim:
        sim.UE = []
    while len(sim.UE) < n_ue:
        sim.UE.append(struct(tx=struct(alloc=[]), rx=struct(alloc=[])))
    for user in sim.UE[:n_ue]:
        user.Nant = SysPar.carrier.Nant_UE
        user.rx.alloc = []
        user.tx.alloc = []

    _allocate_downlink(SysPar, "ssb", always_all_users=True)
    _allocate_downlink(SysPar, "pdcch")
    _allocate_downlink(SysPar, "csirs", always_all_users=True)
    _allocate_downlink(SysPar, "pdsch")
    for channel in ("prach", "pucch", "srs", "pusch"):
        _allocate_uplink(SysPar, channel)
    return SysPar


def _allocate_downlink(SysPar, channel: str, *, always_all_users: bool = False) -> None:
    count = _count(SysPar.testAlloc, channel)
    if not count:
        return
    n_ue = int(SysPar.SimCtrl.N_UE)
    configs = getattr(SysPar, channel)
    if channel not in SysPar.SimCtrl.results:
        SysPar.SimCtrl.results[channel] = [struct() for _ in range(n_ue)]
    for config_index in range(count):
        config = configs if channel == "ssb" else configs[config_index]
        for user_index in range(n_ue):
            if always_all_users or _contains_user(config.idxUE, user_index):
                SysPar.SimCtrl.UE[user_index].rx.alloc.append(
                    struct(type=channel, idx=config_index)
                )
                result = SysPar.SimCtrl.results[channel][user_index]
                if channel in ("ssb", "pdcch", "csirs"):
                    result.totalCnt = 0
                    result.errCnt = 0
                elif channel == "pdsch":
                    result.cbCnt = 0
                    result.cbErrorCnt = 0
                    result.tbCnt = 0
                    result.tbErrorCnt = 0
                    result.evm = []
                    result.equationPostEqSinrDb = []
                    result.dmrsEvmSignalEnergy = 0.0
                    result.dmrsEvmErrorEnergy = 0.0
                    result.dataEvmSignalEnergy = 0.0
                    result.dataEvmErrorEnergy = 0.0


def _allocate_uplink(SysPar, channel: str) -> None:
    count = _count(SysPar.testAlloc, channel)
    configs = getattr(SysPar, channel)
    for config_index in range(count):
        for user_index in range(int(SysPar.SimCtrl.N_UE)):
            if _contains_user(configs[config_index].idxUE, user_index):
                SysPar.SimCtrl.UE[user_index].tx.alloc.append(
                    struct(type=channel, idx=config_index)
                )


def _contains_user(value, user_index: int) -> bool:
    if isinstance(value, (list, tuple, set)):
        return user_index in value
    return value == user_index


def _count(allocation, channel: str) -> int:
    return int(getattr(allocation, channel, 0) or 0)


def _copy_struct(value):
    copied = struct()
    for key, item in value.items():
        copied[key] = list(item) if isinstance(item, list) else item
    return copied

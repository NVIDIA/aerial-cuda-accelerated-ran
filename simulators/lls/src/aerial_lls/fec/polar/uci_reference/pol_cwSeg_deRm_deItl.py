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

"""Line-by-line translation seed for ``pol_cwSeg_deRm_deItl.m``."""

from __future__ import annotations

from typing import Any

from aerial_lls.fec.polar.constants import P


def pol_cwSeg_deRm_deItl(polarUciSegPrms: Any, deRmDeItlDynDesc: Any, uciSegLLRs: Any):
    np = _import_numpy()

    E_cw = int(polarUciSegPrms.E_cw)
    N_cw = int(polarUciSegPrms.N_cw)
    nCbs = int(polarUciSegPrms.nCbs)
    subBlockSize = int(deRmDeItlDynDesc.subBlockSize)
    rmMethod = int(deRmDeItlDynDesc.rmMethod)
    T = int(deRmDeItlDynDesc.T)
    nRowsRegion1 = int(deRmDeItlDynDesc.nRowsRegion1)
    nColsRegion1 = int(deRmDeItlDynDesc.nColsRegion1)
    nBitsRegion1 = int(deRmDeItlDynDesc.nBitsRegion1)
    nRowsRegion2 = int(deRmDeItlDynDesc.nRowsRegion2)
    nBitsRegion1And2 = int(deRmDeItlDynDesc.nBitsRegion1And2)

    if rmMethod == 2:
        cwLLRs = 20 * np.ones((N_cw, nCbs), dtype=np.float64)
    else:
        cwLLRs = np.zeros((N_cw, nCbs), dtype=np.float64)

    uciSegLLRs = np.asarray(uciSegLLRs, dtype=np.float64).reshape(-1)
    for cbIdx in range(nCbs):
        for chanItlIdx in range(E_cw):
            if chanItlIdx < nBitsRegion1:
                colIdx = chanItlIdx // nRowsRegion1
                rowIdx = chanItlIdx % nRowsRegion1
            elif chanItlIdx < nBitsRegion1And2:
                colIdx = (chanItlIdx - nBitsRegion1) // nRowsRegion2 + nColsRegion1
                rowIdx = (chanItlIdx - nBitsRegion1) % nRowsRegion2
            else:
                flippedIdx = E_cw - 1 - chanItlIdx
                flippedColIdx = int(np.floor((-1 + np.sqrt(1 + 8 * flippedIdx)) / 2))
                flippedRowIdx = int(
                    flippedIdx - flippedColIdx * (flippedColIdx + 1) / 2
                )
                colIdx = T - 1 - flippedColIdx
                rowIdx = flippedColIdx - flippedRowIdx

            rmIdx = int(colIdx + T * rowIdx - rowIdx * (rowIdx - 1) / 2)
            rmLLR = uciSegLLRs[cbIdx * E_cw + chanItlIdx]

            if rmMethod == 0:
                subBlockItlCwIdx = rmIdx % N_cw
            elif rmMethod == 1:
                subBlockItlCwIdx = N_cw - E_cw + rmIdx
            else:
                subBlockItlCwIdx = rmIdx
            subBlockIdx = int(subBlockItlCwIdx // subBlockSize)
            cwIdx = int(
                P[subBlockIdx] * subBlockSize + (subBlockItlCwIdx % subBlockSize)
            )
            if rmMethod == 0:
                cwLLRs[cwIdx, cbIdx] = cwLLRs[cwIdx, cbIdx] + rmLLR
            else:
                cwLLRs[cwIdx, cbIdx] = rmLLR

    cwLLRs[cwLLRs > 100] = 100
    cwLLRs[cwLLRs < -100] = -100
    return cwLLRs


def _import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install numpy to run Polar de-rate/de-interleave") from exc
    return np

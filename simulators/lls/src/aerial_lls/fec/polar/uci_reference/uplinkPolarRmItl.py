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

"""Line-by-line translation seed for ``nr_matlab/standalone/standalone_uci_polar/uplinkPolarRmItl.m``."""

from __future__ import annotations

import math

from aerial_lls.fec.polar.constants import P


def uplinkPolarRmItl(polarCbPrms, polCw):
    np = _import_numpy()
    K_cw = int(polarCbPrms.K_cw)
    N_cw = int(polarCbPrms.N_cw)
    E_cw = int(polarCbPrms.E_cw)
    polCw = np.asarray(polCw, dtype=np.uint8).reshape(-1)

    subBlockItlCw = np.zeros(N_cw, dtype=np.uint8)
    subBlockSize = N_cw // 32
    for subBlockItlCwIdx in range(N_cw):
        subBlockIdx = subBlockItlCwIdx // subBlockSize
        cwIdx = P[subBlockIdx] * subBlockSize + (subBlockItlCwIdx % subBlockSize)
        subBlockItlCw[subBlockItlCwIdx] = polCw[cwIdx]

    polCwRm = np.zeros(E_cw, dtype=np.uint8)
    if E_cw >= N_cw:
        for k in range(E_cw):
            polCwRm[k] = subBlockItlCw[k % N_cw]
    elif K_cw / E_cw <= 7 / 16:
        for k in range(E_cw):
            polCwRm[k] = subBlockItlCw[k + N_cw - E_cw]
    else:
        for k in range(E_cw):
            polCwRm[k] = subBlockItlCw[k]

    polCwChanItl = np.zeros(E_cw, dtype=np.uint8)
    T = math.ceil((-1 + math.sqrt(1 + 8 * E_cw)) / 2)
    b = -(1 + 2 * T)
    lastRmIdx = E_cw - 1
    lastRowIdxRegion1 = math.floor((-b - math.sqrt(b**2 - 8 * lastRmIdx)) / 2)
    lastColIdxRegion1 = int(
        lastRmIdx
        - lastRowIdxRegion1 * T
        + (lastRowIdxRegion1 - 1) * lastRowIdxRegion1 / 2
    )
    nBitsRegion1 = (lastRowIdxRegion1 + 1) * (lastColIdxRegion1 + 1)
    nRowsRegion1 = lastRowIdxRegion1 + 1
    nColsRegion1 = lastColIdxRegion1 + 1
    nRowsRegion2 = nRowsRegion1 - 1
    nColsRegion2 = (T - nRowsRegion2 + 1) - nColsRegion1
    nBitsRegion1And2 = nBitsRegion1 + nColsRegion2 * nRowsRegion2

    for chanItlIdx in range(E_cw):
        if chanItlIdx < nBitsRegion1:
            colIdx = chanItlIdx // nRowsRegion1
            rowIdx = chanItlIdx % nRowsRegion1
        elif chanItlIdx < nBitsRegion1And2:
            colIdx = (chanItlIdx - nBitsRegion1) // nRowsRegion2 + nColsRegion1
            rowIdx = (chanItlIdx - nBitsRegion1) % nRowsRegion2
        else:
            flippedIdx = E_cw - 1 - chanItlIdx
            flippedColIdx = math.floor((-1 + math.sqrt(1 + 8 * flippedIdx)) / 2)
            flippedRowIdx = int(flippedIdx - flippedColIdx * (flippedColIdx + 1) / 2)
            colIdx = T - 1 - flippedColIdx
            rowIdx = flippedColIdx - flippedRowIdx
        rmIdx = int(colIdx + T * rowIdx - rowIdx * (rowIdx - 1) / 2)
        polCwChanItl[chanItlIdx] = polCwRm[rmIdx]
    return polCwChanItl.reshape(-1, 1)


def _import_numpy():
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install numpy to run native polar rate matching") from exc
    return np

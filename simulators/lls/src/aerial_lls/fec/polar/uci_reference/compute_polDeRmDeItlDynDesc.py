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

"""Line-by-line translation seed for ``compute_polDeRmDeItlDynDesc.m``."""

from __future__ import annotations

import math

from aerial_lls.interop.matlab.structure import struct


def compute_polDeRmDeItlDynDesc(polarUciSegPrms):
    K_cw = int(polarUciSegPrms.K_cw)
    N_cw = int(polarUciSegPrms.N_cw)
    E_cw = int(polarUciSegPrms.E_cw)

    if E_cw >= N_cw:
        rmMethod = 0
    elif K_cw / E_cw <= 7 / 16:
        rmMethod = 1
    else:
        rmMethod = 2

    T = math.ceil((-1 + math.sqrt(1 + 8 * E_cw)) / 2)
    b = -(1 + 2 * T)
    lastRmIdx = E_cw - 1
    lastRowIdxRegion1 = math.floor((-b - math.sqrt(b**2 - 8 * lastRmIdx)) / 2)
    lastColIdxRegion1 = (
        lastRmIdx
        - lastRowIdxRegion1 * T
        + (lastRowIdxRegion1 - 1) * lastRowIdxRegion1 / 2
    )
    nBitsRegion1 = int((lastRowIdxRegion1 + 1) * (lastColIdxRegion1 + 1))
    nRowsRegion1 = int(lastRowIdxRegion1 + 1)
    nColsRegion1 = int(lastColIdxRegion1 + 1)
    nRowsRegion2 = int(nRowsRegion1 - 1)
    nColsRegion2 = int((T - nRowsRegion2 + 1) - nColsRegion1)
    nBitsRegion1And2 = int(nBitsRegion1 + nColsRegion2 * nRowsRegion2)

    return struct(
        subBlockSize=N_cw // 32,
        rmMethod=rmMethod,
        T=T,
        nRowsRegion1=nRowsRegion1,
        nColsRegion1=nColsRegion1,
        nBitsRegion1=nBitsRegion1,
        nRowsRegion2=nRowsRegion2,
        nBitsRegion1And2=nBitsRegion1And2,
    )

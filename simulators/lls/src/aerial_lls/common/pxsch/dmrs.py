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

"""Line-by-line translation seed for ``nr_matlab/pxsch/derive_dmrs_main.m``."""

from __future__ import annotations

from aerial_lls.interop.matlab.structure import struct


def derive_dmrs_main(pdu, pxschTable):
    dmrs = struct()
    dmrs.n_scid = pdu.SCID
    idx = [i + 1 for i, value in enumerate(pdu.DmrsSymbPos) if value]
    if (len(idx) > 1) and (idx[1] - idx[0] == 1):
        maxLength = 2
        dmrs.AdditionalPosition = sum(pdu.DmrsSymbPos) / 2 - 1
    else:
        maxLength = 1
        dmrs.AdditionalPosition = sum(pdu.DmrsSymbPos) - 1
    dmrs.maxLength = maxLength
    dmrs.type = pdu.dmrsConfigType

    if pdu.numDmrsCdmGrpsNoData == 2:
        dmrs.energy = 2
    elif pdu.numDmrsCdmGrpsNoData == 1:
        dmrs.energy = 1
    else:
        raise ValueError("numDmrsCdmGrpsNoData is not supported")

    nl = pdu.nrOfLayers
    portIdx = [i + 1 for i, value in enumerate(reversed(pdu.dmrsPorts)) if value]

    fOCC_table = pxschTable.fOCC_table
    grid_table = pxschTable.grid_table
    tOCC_table = pxschTable.tOCC_table

    fOCC_cfg = [0] * nl
    tOCC_cfg = [0] * nl
    grid_cfg = [0] * nl
    for layer in range(nl):
        fOCC_cfg[layer] = fOCC_table[portIdx[layer] - 1]
        tOCC_cfg[layer] = tOCC_table[portIdx[layer] - 1]
        grid_cfg[layer] = grid_table[portIdx[layer] - 1]

    dmrs.fOCC_cfg = fOCC_cfg
    dmrs.tOCC_cfg = tOCC_cfg
    dmrs.grid_cfg = grid_cfg

    grid_cfg = [0, 0, 1, 1]
    dmrs.gridIdx = sorted(set(grid_cfg))
    dmrs.nGrids = len(dmrs.gridIdx)

    dmrs_type = pdu.dmrsConfigType + 1
    if dmrs_type == 1:
        Nf_dmrs = 4
    elif dmrs_type == 2:
        Nf_dmrs = 6
    else:
        raise ValueError("dmrs type is not supported")

    Nt_dmrs = sum(pdu.DmrsSymbPos)
    N_dmrs = Nf_dmrs * Nt_dmrs
    dmrs.Nf_dmrs = Nf_dmrs
    dmrs.Nt_dmrs = Nt_dmrs
    dmrs.N_dmrs = N_dmrs

    dmrs.symIdx_dmrs = idx
    dmrs.DmrsScramblingId = pdu.DmrsScramblingId
    return dmrs

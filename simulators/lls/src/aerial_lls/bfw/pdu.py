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

"""Channel-owned BFW MAC-to-PHY PDU construction."""

from __future__ import annotations

import numpy as np

from aerial_lls.interop.matlab.structure import struct


def build_bfw_pdu(mac, alloc_index: int, *, generate_payload: bool = True):
    del generate_payload
    control = mac.Config.SimCtrl
    bfw = mac.Config.bfw[alloc_index - 1]
    unique = []
    inverse = []
    for ue in bfw.ueIdxs:
        if ue not in unique:
            unique.append(ue)
        inverse.append(unique.index(ue))
    n_ues = len(unique)
    ue_ant = np.zeros((4, n_ues), dtype=int)
    counts = np.zeros(n_ues, dtype=int)
    for layer in range(bfw.nBfLayers):
        ue = inverse[layer]
        ue_ant[counts[ue], ue] = bfw.ueLayersIdxs[layer]
        counts[ue] += 1
    rntis = (
        np.asarray(bfw.rntiByUeIdx)[np.asarray(unique, dtype=int)]
        if "rntiByUeIdx" in bfw
        else np.asarray(unique) + 1
    )
    pdu = struct(
        type="bfw",
        bfwUL=bfw.bfwUL,
        RNTI=rntis,
        srsChestBufferIndex=np.asarray(unique),
        nUes=n_ues,
        pduIndex=np.arange(n_ues),
        gnbAntIdxStart=np.zeros(n_ues),
        gnbAntIdxEnd=np.full(n_ues, bfw.nRxAnt - 1),
        numOfUeAnt=counts,
        ueAntIdx0=ue_ant[0],
        ueAntIdx1=ue_ant[1],
        ueAntIdx2=ue_ant[2],
        ueAntIdx3=ue_ant[3],
        prgSize=getattr(bfw, "prgSize", 2),
        bfwPrbGrpSize=bfw.prbGrpSize,
        rbStart=bfw.startPrb,
        rbSize=bfw.nPrb,
        numPRGs=bfw.nPrbGrp,
        startPrb=bfw.startPrb,
        compressBitWidth=control.bfw.compressBitWidth,
        beta=control.bfw.beta,
    )

    if not bfw.bfwUL and "snrDb" in bfw:
        targets = np.asarray(bfw.snrDb, dtype=np.float32).reshape(-1)
        if targets.size == 1:
            targets = np.repeat(targets, n_ues)
        if targets.size != n_ues or not np.all(np.isfinite(targets)):
            raise ValueError("BFW target SNR must contain one finite value per UE")
        pdu.snrDb = targets
    return pdu


__all__ = ["build_bfw_pdu"]

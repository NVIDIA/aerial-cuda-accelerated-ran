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

"""Channel-owned CSI-RS MAC-to-PHY PDU construction."""

from __future__ import annotations

from aerial_lls.common.precoding import loadPrecodingMatrix
from aerial_lls.interop.matlab.structure import struct


def build_csirs_pdu(mac, alloc_index: int, *, generate_payload: bool = True):
    del generate_payload
    carrier = mac.Config.carrier
    control = mac.Config.SimCtrl
    table = mac.Config.table
    csirs = mac.Config.csirs[alloc_index - 1]
    pdu = struct(
        type="csirs",
        BWPSize=csirs.BWPSize,
        BWPStart=csirs.BWPStart,
        SubcarrierSpacing=carrier.mu,
        CyclicPrefix=carrier.CpType,
        StartRB=csirs.StartRB,
        NrOfRBs=csirs.NrOfRBs,
        CSIType=csirs.CSIType,
        Row=csirs.Row,
        FreqDomain=int("".join(str(int(x)) for x in csirs.FreqDomain), 2),
        SymbL0=csirs.SymbL0,
        SymbL1=csirs.SymbL1,
        CDMType=csirs.CDMType,
        FreqDensity=csirs.FreqDensity,
        ScrambId=csirs.ScrambId,
        idxUE=csirs.idxUE,
        numPRGs=getattr(csirs, "numPRGs", 1),
        prgSize=getattr(csirs, "prgSize", csirs.NrOfRBs),
        digBFInterfaces=csirs.digBFInterfaces,
        PMidx=csirs.prcdBf,
        beamIdx=csirs.beamIdx,
        powerControlOffset=csirs.powerControlOffset,
        powerControlOffsetSS=csirs.powerControlOffsetSS,
    )
    if control.enable_static_dynamic_beamforming and csirs.digBFInterfaces:
        pdu.numPRGs, pdu.prgSize = 1, csirs.NrOfRBs
    pdu.enablePrcdBf, pdu.PM_W = loadPrecodingMatrix(csirs.prcdBf, table)
    return pdu


__all__ = ["build_csirs_pdu"]

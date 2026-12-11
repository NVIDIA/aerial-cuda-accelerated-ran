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

"""Channel-owned SSB MAC-to-PHY PDU construction."""

from __future__ import annotations

import numpy as np

from aerial_lls.common.precoding import loadPrecodingMatrix
from aerial_lls.interop.matlab.payload import matlab_threefry_payload_bits
from aerial_lls.interop.matlab.structure import struct


def build_ssb_pdu(mac, alloc_index: int, *, generate_payload: bool = True):
    carrier = mac.Config.carrier
    control = mac.Config.SimCtrl
    ssb = mac.Config.ssb
    if generate_payload and (ssb.seed > 0 or not ssb.mib):
        ssb.mib = matlab_threefry_payload_bits(ssb.seed, 24, control=control)
    bits = "".join(str(int(value)) for value in np.asarray(ssb.mib).reshape(-1))
    pdu = struct(
        type="ssb",
        physCellId=carrier.N_ID_CELL,
        betaPss=ssb.betaPss,
        ssbBlockIndex=ssb.block_idx,
        ssbSubcarrierOffset=ssb.ssbSubcarrierOffset,
        SsbOffsetPointA=ssb.SsbOffsetPointA,
        bchPayloadFlag=1,
        bchPayload=int(bits, 2),
        numPRGs=1,
        prgSize=20,
        PMidx=np.asarray(ssb.prcdBf_vec).reshape(-1)[alloc_index - 1].item(),
        nSSBStartSymbol=ssb.firstSymIdx,
    )
    pdu.enablePrcdBf, pdu.PM_W = loadPrecodingMatrix(pdu.PMidx, mac.Config.table)
    if not 1 <= alloc_index <= 4:
        raise ValueError("allocIdx is not supported")
    pdu.digBFInterfaces = getattr(ssb, f"digBFInterfaces_{alloc_index - 1}")
    pdu.beamIdx = getattr(ssb, f"beamIdx_{alloc_index - 1}")
    ssb.block_idx = (ssb.block_idx + 1) % ssb.L_max
    return pdu


__all__ = ["build_ssb_pdu"]

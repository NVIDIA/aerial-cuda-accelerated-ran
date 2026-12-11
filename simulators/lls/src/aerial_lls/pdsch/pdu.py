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

"""Channel-owned PDSCH MAC-to-PHY PDU construction."""

from __future__ import annotations

import math
from typing import Any as _Any

import numpy as np

from aerial_lls.common.precoding import loadPrecodingMatrix
from aerial_lls.interop.matlab.payload import matlab_threefry_payload_bits
from aerial_lls.interop.matlab.structure import MatlabStruct as _MatlabStruct
from aerial_lls.interop.matlab.structure import struct

from .tbs import derive_pdsch_tbs, gnb_pdsch_rb_count, ue_pdsch_rb_count


def _build_pdsch_dmrs_port_mask(
    pdsch_configuration: _Any, pdsch_pdu: _MatlabStruct
) -> list[int]:
    """Build the fixed-width DMRS port mask before the PDU bit-order reversal."""
    port_mask = [0] * 16
    port_indices = (
        np.asarray(pdsch_configuration.portIdx).reshape(-1).astype(int).tolist()
    )
    layer_count = int(pdsch_pdu.nrOfLayers)
    if len(port_indices) > layer_count:
        port_indices = port_indices[:layer_count]
    elif len(port_indices) < layer_count:
        last = port_indices[-1]
        port_indices += list(
            range(last + 1, last + 1 + layer_count - len(port_indices))
        )
    for port in port_indices:
        port_mask[port] = 1
    return port_mask


def build_pdsch_pdu(
    mac,
    alloc_index: int,
    *,
    generate_payload: bool = True,
    rb_count_policy: str = "gnb",
):
    carrier = mac.Config.carrier
    control = mac.Config.SimCtrl
    table = mac.Config.table
    pdsch = mac.Config.pdsch[alloc_index - 1]
    if rb_count_policy == "gnb":
        # Table 3 is the native PDSCH 1024QAM table in the current MATLAB
        # model. Higher values remain invalid PDSCH FAPI inputs.
        if int(pdsch.mcsTable) not in (0, 1, 2, 3):
            raise ValueError("mcsTable is not supported")
        rb_count = gnb_pdsch_rb_count(pdsch)
    elif rb_count_policy == "ue":
        rb_count = ue_pdsch_rb_count(pdsch)
    else:
        raise ValueError(f"unknown PDSCH RB-count policy {rb_count_policy!r}")
    derived = derive_pdsch_tbs(pdsch, table, rb_count=rb_count)

    pdu = struct()
    pdu.type = "pdsch"
    pdu.pduBitmap = pdsch.pduBitmap
    pdu.RNTI = pdsch.RNTI
    pdu.pduIndex = 0
    pdu.BWPSize = pdsch.BWPSize
    pdu.BWPStart = pdsch.BWPStart
    pdu.SubcarrierSpacing = carrier.mu
    pdu.CyclicPrefix = carrier.CpType
    pdu.NrOfCodewords = pdsch.NrOfCodewords
    pdu.targetCodeRate = derived.code_rate * 1024 * 10
    pdu.qamModOrder = derived.qam_mod_order
    pdu.mcsIndex = int(pdsch.mcsIndex)
    pdu.mcsTable = int(pdsch.mcsTable)
    pdu.rvIndex = pdsch.rvIndex
    pdu.TBSize = derived.tb_size_bytes
    pdu.dataScramblingId = pdsch.dataScramblingId
    pdu.nrOfLayers = pdsch.nrOfLayers
    pdu.nlAbove16 = pdsch.nlAbove16 if "nlAbove16" in pdsch else 0
    pdu.transmissionScheme = pdsch.transmissionScheme
    pdu.refPoint = pdsch.refPoint
    pdu.DmrsSymbPos = pdsch.DmrsSymbPos
    pdu.DmrsMappingType = pdsch.DmrsMappingType
    pdu.dmrsConfigType = pdsch.dmrsConfigType
    pdu.DmrsScramblingId = pdsch.DmrsScramblingId
    pdu.SCID = pdsch.SCID
    pdu.numDmrsCdmGrpsNoData = pdsch.numDmrsCdmGrpsNoData

    dmrs_ports = _build_pdsch_dmrs_port_mask(pdsch, pdu)
    pdu.dmrsPorts = list(reversed(dmrs_ports))

    pdu.resourceAlloc = pdsch.resourceAlloc
    pdu.rbBitmap = pdsch.rbBitmap
    pdu.rbStart = pdsch.rbStart
    pdu.rbSize = pdsch.rbSize
    pdu.VRBtoPRBMapping = pdsch.VRBtoPRBMapping
    pdu.StartSymbolIndex = pdsch.StartSymbolIndex
    pdu.NrOfSymbols = pdsch.NrOfSymbols
    pdu.enablePrcdBf, pdu.PM_W = loadPrecodingMatrix(pdsch.prcdBf, table)
    pdu.numPRGs = getattr(pdsch, "numPRGs", 1)
    pdu.prgSize = getattr(pdsch, "prgSize", pdsch.rbSize)
    if control.enable_static_dynamic_beamforming and pdsch.digBFInterfaces:
        pdu.numPRGs = 1
        pdu.prgSize = pdsch.rbSize
    pdu.digBFInterfaces = pdsch.digBFInterfaces
    pdu.PMidx = pdsch.prcdBf
    pdu.beamIdx = pdsch.beamIdx
    pdu.powerControlOffset = pdsch.powerControlOffset
    pdu.powerControlOffsetSS = pdsch.powerControlOffsetSS
    pdu.IsLastCbPresent = pdsch.IsLastCbPresent
    pdu.isInlineTbCrc = pdsch.isInlineTbCrc
    pdu.dlTbCrc = pdsch.dlTbCrc
    pdu.I_LBRM = pdsch.I_LBRM
    pdu.maxLayers = pdsch.maxLayers
    pdu.maxQm = 10 if int(pdsch.mcsTable) == 3 else 8 if int(pdsch.mcsTable) == 1 else 6
    pdu.n_PRB_LBRM = pdsch.n_PRB_LBRM
    pdu.testModel = pdsch.testModel

    if generate_payload:
        if pdsch.testModel:
            bit_count = int(derived.n_info / derived.code_rate)
            pdu.payload = matlab_threefry_payload_bits(
                pdsch.seed, bit_count, control=control
            )
            pdu.TBSize = math.ceil(bit_count / 8)
        elif pdsch.seed > 0 or not pdsch.payload:
            pdu.payload = matlab_threefry_payload_bits(
                pdsch.seed, pdu.TBSize * 8, control=control
            )
        elif len(pdsch.payload) == pdu.TBSize * 8:
            pdu.payload = pdsch.payload
        else:
            raise ValueError("pdsch payload size mismatch ...")
    pdu.idxUE = pdsch.idxUE
    pdu.idxUeg = pdsch.idxUeg
    return pdu


__all__ = ["build_pdsch_pdu"]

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

"""Line-by-line translation seed for ``nr_matlab/fhComp/txFhMsg.m``."""

from __future__ import annotations

import math
from typing import Any

from aerial_lls.fronthaul.initFhMsgParams import initFhMsgParams
from aerial_lls.fronthaul.modComp import modComp
from aerial_lls.interop.matlab.structure import struct


def _append_modulation_compression_message(
    numpy: Any,
    descriptor: Any,
    authored_headers: list[Any],
    grid: Any,
    bandwidth_scale: float,
    messages: list[Any],
) -> None:
    """Build and append one modulation compression fronthaul message."""
    extension_type = 4 if int(descriptor.nMask) == 1 else 5
    header = initFhMsgParams(1, extension_type)
    header.udCompMeth = 4
    header.startSymbolid = int(descriptor.idxSym) - 1
    header.startPrbc = int(descriptor.idxPrb) - 1
    header.numPrbc = int(descriptor.nPrb)
    header.portIdx = int(descriptor.idxPort) - 1
    header.udIqWidth = int(descriptor.udIqWidth)
    header.reMask = numpy.sum(
        numpy.asarray(descriptor.reMask)[: int(descriptor.nMask), :], axis=0
    )
    if extension_type == 4:
        header.modCompScaler = float(descriptor.scaler[0])
        header.csf = int(descriptor.csf[0])
        header.chanType = int(descriptor.chanType[0])
    else:
        header.nMask = int(descriptor.nMask)
        header.mcScaleReMask = numpy.asarray(descriptor.reMask)[
            : int(descriptor.nMask), :
        ]
        header.csf = numpy.asarray(descriptor.csf)[: int(descriptor.nMask)]
        header.mcScaleOffset = numpy.asarray(descriptor.scaler)[: int(descriptor.nMask)]
        header.chanType = numpy.asarray(descriptor.chanType)[: int(descriptor.nMask)]
    csirs_compression = 0
    if numpy.any(numpy.asarray(header.chanType) == 4):
        for authored_header in authored_headers:
            if (
                int(authored_header.startSymbolid) == header.startSymbolid
                and int(authored_header.portIdx) == header.portIdx
                and (int(getattr(authored_header, "csiRsCompression", 0)) != 0)
            ):
                csirs_compression = int(authored_header.csiRsCompression)
                break
    port_index = header.portIdx
    if csirs_compression:
        port_index %= grid.shape[2]
    header.csiRsCompression = csirs_compression
    iq_samples = grid[
        12 * header.startPrbc : 12 * (header.startPrbc + header.numPrbc),
        header.startSymbolid,
        port_index,
    ]
    compressed_samples = modComp(
        iqSamp=iq_samples,
        udIqWidth=descriptor.udIqWidth,
        reMask=descriptor.reMask[: int(descriptor.nMask), :],
        scaler=descriptor.scaler[: int(descriptor.nMask)] * bandwidth_scale,
        csf=descriptor.csf[: int(descriptor.nMask)],
    )
    messages.append(
        struct(
            header=header,
            payload=_pack_payload(compressed_samples, descriptor.udIqWidth),
        )
    )


def txFhMsg(fhMsgParams: list[Any], Xtf: Any, modCompList: list[Any]):
    np = _import_numpy()
    Xtf = np.asarray(Xtf, dtype=np.complex128)
    if Xtf.ndim == 2:
        Xtf = Xtf[:, :, None]

    modCompMsg = []
    bw_scale = math.sqrt(Xtf.shape[0])
    for thisModComp in modCompList:
        _append_modulation_compression_message(
            numpy=np,
            descriptor=thisModComp,
            authored_headers=fhMsgParams,
            grid=Xtf,
            bandwidth_scale=bw_scale,
            messages=modCompMsg,
        )

    startSymbolid = [msg.startSymbolid for msg in fhMsgParams]
    idxSort = sorted(range(len(startSymbolid)), key=lambda idx: startSymbolid[idx])
    fhMsg = []
    for idx in idxSort:
        msgParams = fhMsgParams[idx]
        portIdx = int(msgParams.portIdx)
        if int(getattr(msgParams, "csiRsCompression", 0)) != 0:
            portIdx %= Xtf.shape[2]
        startPrbc = int(msgParams.startPrbc)
        numPrbc = int(msgParams.numPrbc)
        startSymbolid = int(msgParams.startSymbolid)
        extType = int(msgParams.extType)
        message = struct(header=msgParams)
        if extType == 0:
            message.payload = Xtf[
                12 * startPrbc : 12 * (startPrbc + numPrbc),
                startSymbolid,
                portIdx,
            ].copy()
        elif extType == 4:
            if int(msgParams.rb) == 0:
                iqSamp = Xtf[
                    12 * startPrbc : 12 * (startPrbc + numPrbc),
                    startSymbolid,
                    portIdx,
                ]
            else:
                iqSamp = np.concatenate(
                    [
                        Xtf[
                            12 * (startPrbc + 2 * idxPrbc) : 12
                            * (startPrbc + 2 * idxPrbc + 1),
                            startSymbolid,
                            portIdx,
                        ]
                        for idxPrbc in range(numPrbc)
                    ]
                )
            scaler = np.asarray(
                [float(msgParams.modCompScaler) * bw_scale], dtype=np.float64
            )
            csf = np.asarray([int(getattr(msgParams, "csf", 1))], dtype=np.uint8)
            modCompSamp = modComp(
                iqSamp=iqSamp,
                udIqWidth=int(msgParams.udIqWidth),
                reMask=np.asarray(msgParams.reMask).reshape(1, 12),
                scaler=scaler,
                csf=csf,
            )
            message.payload = _pack_payload(modCompSamp, int(msgParams.udIqWidth))
        fhMsg.append(message)
    return fhMsg, modCompMsg


def _pack_payload(values: Any, udIqWidth: int):
    np = _import_numpy()
    values = np.asarray(values, dtype=np.uint64).reshape(-1, order="F")
    width = int(udIqWidth) * 2
    shifts = np.arange(width - 1, -1, -1, dtype=np.uint64)
    bits = ((values[:, None] >> shifts) & 1).astype(np.uint8).reshape(-1)
    pad = (8 - (bits.size % 8)) % 8
    if pad:
        bits = np.concatenate([bits, np.zeros(pad, dtype=np.uint8)])
    return np.packbits(bits, bitorder="big").reshape(1, -1)


def _import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install numpy to generate FH messages") from exc
    return np

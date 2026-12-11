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

"""Line-by-line translation seed for ``uciSegPolarDecode.m``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from aerial_lls.fec.polar.constants import P
from aerial_lls.fec.polar.decoder import (
    PreparedPolarDecoderState,
    polar_decoder,
    polar_decoder_torch,
    prepare_polar_decoder_state,
)
from aerial_lls.fec.polar.uci_reference.combine_uciCbEsts import combine_uciCbEsts
from aerial_lls.fec.polar.uci_reference.compBitTypesKernel import compBitTypesKernel
from aerial_lls.fec.polar.uci_reference.compute_polDeRmDeItlDynDesc import (
    compute_polDeRmDeItlDynDesc,
)
from aerial_lls.fec.polar.uci_reference.derive_polarUciSegPrms import (
    derive_polarUciSegPrms,
)
from aerial_lls.fec.polar.uci_reference.pol_cwSeg_deRm_deItl import pol_cwSeg_deRm_deItl
from aerial_lls.interop.matlab.structure import struct
from aerial_lls.runtime.numerical_policy import resolve_device


@dataclass(frozen=True)
class PreparedUciPolarState:
    parameters: Any
    source: torch.Tensor
    destination: torch.Tensor
    decoder: PreparedPolarDecoderState
    rm_method: int

    def to(self, device):
        target = torch.device(device)
        return PreparedUciPolarState(
            parameters=self.parameters,
            source=self.source.to(target),
            destination=self.destination.to(target),
            decoder=self.decoder.to(target),
            rm_method=self.rm_method,
        )


def prepare_uci_polar_state(A_seg, E_seg, *, device=None):
    import math

    parameters = derive_polarUciSegPrms(A_seg, E_seg)
    dynamic = compute_polDeRmDeItlDynDesc(parameters)
    source, destination = [], []
    for block in range(int(parameters.nCbs)):
        for channel_index in range(int(parameters.E_cw)):
            if channel_index < int(dynamic.nBitsRegion1):
                column = channel_index // int(dynamic.nRowsRegion1)
                row = channel_index % int(dynamic.nRowsRegion1)
            elif channel_index < int(dynamic.nBitsRegion1And2):
                column = (channel_index - int(dynamic.nBitsRegion1)) // int(
                    dynamic.nRowsRegion2
                ) + int(dynamic.nColsRegion1)
                row = (channel_index - int(dynamic.nBitsRegion1)) % int(
                    dynamic.nRowsRegion2
                )
            else:
                flipped = int(parameters.E_cw) - 1 - channel_index
                flipped_column = int(math.floor((-1 + math.sqrt(1 + 8 * flipped)) / 2))
                flipped_row = int(flipped - flipped_column * (flipped_column + 1) / 2)
                column = int(dynamic.T) - 1 - flipped_column
                row = flipped_column - flipped_row
            rm_index = int(column + int(dynamic.T) * row - row * (row - 1) / 2)
            if int(dynamic.rmMethod) == 0:
                interleaved = rm_index % int(parameters.N_cw)
            elif int(dynamic.rmMethod) == 1:
                interleaved = int(parameters.N_cw) - int(parameters.E_cw) + rm_index
            else:
                interleaved = rm_index
            subblock = interleaved // int(dynamic.subBlockSize)
            cw_index = int(
                P[subblock] * int(dynamic.subBlockSize)
                + interleaved % int(dynamic.subBlockSize)
            )
            source.append(block * int(parameters.E_cw) + channel_index)
            destination.append(block * int(parameters.N_cw) + cw_index)
    _bit_types, tree_types = compBitTypesKernel(parameters, return_tree=True)
    target = resolve_device(device)
    return PreparedUciPolarState(
        parameters=parameters,
        source=torch.tensor(source, dtype=torch.int64, device=target),
        destination=torch.tensor(destination, dtype=torch.int64, device=target),
        decoder=prepare_polar_decoder_state(
            tree_types, int(parameters.N_cw), device=target
        ),
        rm_method=int(dynamic.rmMethod),
    )


def uciSegPolarDecode(A_seg: int, E_seg: int, listLength: int, uciSegLLRs: Any):
    np = _import_numpy()
    polarUciSegPrms = derive_polarUciSegPrms(A_seg, E_seg)
    deRmDeItlDynDesc = compute_polDeRmDeItlDynDesc(polarUciSegPrms)
    cwLLRs = pol_cwSeg_deRm_deItl(polarUciSegPrms, deRmDeItlDynDesc, uciSegLLRs)
    _cwBitTypes, cwTreeTypes = compBitTypesKernel(
        polarUciSegPrms,
        return_tree=True,
    )

    nBitsPerCb = int(polarUciSegPrms.K_cw) - int(polarUciSegPrms.nCrcBits)
    cbEsts = np.zeros((nBitsPerCb, int(polarUciSegPrms.nCbs)), dtype=np.uint8)
    cbCrcErrorFlags = np.zeros((2, 1), dtype=np.uint8)
    crcErrorFlag = 0
    for cbIdx in range(int(polarUciSegPrms.nCbs)):
        cbEst, cbCrcErrorFlag = polar_decoder(
            L=listLength,
            K=polarUciSegPrms.K_cw,
            N=polarUciSegPrms.N_cw,
            nCrcBits=polarUciSegPrms.nCrcBits,
            LLR_cw=cwLLRs[:, cbIdx],
            cwTreeTypes=cwTreeTypes,
        )
        cbEsts[:, cbIdx] = np.asarray(cbEst, dtype=np.uint8).reshape(-1)
        cbCrcErrorFlags[cbIdx, 0] = cbCrcErrorFlag
        if cbCrcErrorFlag:
            crcErrorFlag = 1

    if int(polarUciSegPrms.nCbs) == 1:
        uciSegEst = cbEsts[:, [0]]
    else:
        uciSegEst = combine_uciCbEsts(cbEsts[:, 0], cbEsts[:, 1], polarUciSegPrms)

    interBuffers = struct(
        polarUciSegPrms=polarUciSegPrms,
        uciSegLLRs=uciSegLLRs,
        cwTreeTypes=cwTreeTypes,
        cbEsts=cbEsts,
        cwLLRs=cwLLRs,
        cbCrcErrorFlags=cbCrcErrorFlags,
    )
    return uciSegEst, int(crcErrorFlag), interBuffers


def uciSegPolarDecode_torch(
    A_seg: int,
    E_seg: int,
    listLength: int,
    uciSegLLRs: Any,
    *,
    prepared: PreparedUciPolarState | None = None,
    device=None,
):
    target = (
        uciSegLLRs.device
        if isinstance(uciSegLLRs, torch.Tensor) and device is None
        else resolve_device(device)
    )
    if prepared is None:
        prepared = prepare_uci_polar_state(A_seg, E_seg, device=target)
    elif prepared.source.device != target:
        prepared = prepared.to(target)
    parameters = prepared.parameters
    llrs = torch.as_tensor(uciSegLLRs, dtype=torch.float64, device=target).reshape(-1)
    output = torch.full(
        (int(parameters.N_cw) * int(parameters.nCbs),),
        20.0 if prepared.rm_method == 2 else 0.0,
        dtype=llrs.dtype,
        device=target,
    )
    gathered = llrs.index_select(0, prepared.source)
    if prepared.rm_method == 0:
        output.index_add_(0, prepared.destination, gathered)
    else:
        output.index_copy_(0, prepared.destination, gathered)
    cw_llrs = output.reshape(int(parameters.nCbs), int(parameters.N_cw)).transpose(0, 1)
    cw_llrs.clamp_(-100, 100)
    payloads, errors = [], []
    for block in range(int(parameters.nCbs)):
        payload, error = polar_decoder_torch(
            L=listLength,
            K=parameters.K_cw,
            N=parameters.N_cw,
            nCrcBits=parameters.nCrcBits,
            LLR_cw=cw_llrs[:, block],
            prepared=prepared.decoder,
        )
        payloads.append(payload.reshape(-1))
        errors.append(error)
    if int(parameters.nCbs) == 1:
        estimate = payloads[0].reshape(-1, 1)
    else:
        half = int(parameters.A_seg) // 2
        estimate = torch.cat(
            (
                payloads[0][
                    int(parameters.zeroInsertFlag) : int(parameters.zeroInsertFlag)
                    + half
                ],
                payloads[1][: int(parameters.A_seg) - half],
            )
        ).reshape(-1, 1)
    error_flag = torch.stack(errors).to(torch.bool).any().to(torch.uint8)
    buffers = struct(
        polarUciSegPrms=parameters,
        uciSegLLRs=llrs,
        cwTreeTypes=torch.tensor(
            prepared.decoder.tree_types, dtype=torch.uint8, device=target
        ),
        cbEsts=torch.stack(payloads, dim=1),
        cwLLRs=cw_llrs,
        cbCrcErrorFlags=torch.stack(errors).reshape(-1, 1),
    )
    return estimate, error_flag, buffers


def _import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install numpy to run UCI Polar segment decode") from exc
    return np

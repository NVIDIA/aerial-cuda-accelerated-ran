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

"""Structural translation of ``bfw/genBfw.m``."""

from __future__ import annotations

import numpy as np
import torch

from aerial_lls.fronthaul.bfwBfpCompress import bfwBfpCompress
from aerial_lls.fronthaul.fp16 import fp16nv
from aerial_lls.interop.matlab.structure import struct
from aerial_lls.runtime.artifact_request import request_artifact
from aerial_lls.runtime.numerical_policy import active_dtype_policy, resolve_device


def genBfw(bfwPduList, carrier, srsChEstDatabase, bfwPowerNormAlg_selector):
    control = _sim_ctrl()
    for index, value in enumerate(srsChEstDatabase.srsChEstBuff):
        if not isinstance(value, torch.Tensor) and resolve_device().type == "cuda":
            value = torch.as_tensor(
                value, dtype=active_dtype_policy().complex, device=resolve_device()
            )
        if isinstance(value, torch.Tensor):
            srsChEstDatabase.srsChEstBuff[index] = (
                fp16nv(value.real, control.fp16AlgoSel)
                + 1j * fp16nv(value.imag, control.fp16AlgoSel)
            ).reshape(value.shape)
        else:
            value = np.asarray(value)
            srsChEstDatabase.srsChEstBuff[index] = (
                fp16nv(value.real, control.fp16AlgoSel)
                + 1j * fp16nv(value.imag, control.fp16AlgoSel)
            ).reshape(value.shape)
    weights, compressed, params = genBfw_cuphy(
        bfwPduList, srsChEstDatabase, bfwPowerNormAlg_selector
    )
    slot = carrier.idxSlotInFrame
    if (
        control.genTV.enable
        and control.genTV.cuPHY
        and slot in np.atleast_1d(control.genTV.slotIdx)
    ):
        if not request_artifact(
            "bfw.gnb",
            control.genTV.tvDirName,
            f"{control.genTV.TVname}_BFW_gNB_CUPHY_s{slot}",
            params,
            srsChEstDatabase,
            weights,
            compressed,
            control,
        ):
            raise RuntimeError("BFW GenTV requires a post-commit artifact collector")
        control.genTV.idx += 1
    return weights, compressed


def _append_bfw_channel_parameters(pdu, group, params) -> None:
    """Resolve layer-to-SRS indices and append the cuPHY-compatible BFW parameters."""
    counts = np.asarray(pdu.numOfUeAnt, dtype=int)
    n_layers = int(counts.sum())
    ue_indices = []
    layer_indices = []
    antenna = np.vstack((pdu.ueAntIdx0, pdu.ueAntIdx1, pdu.ueAntIdx2, pdu.ueAntIdx3))
    for ue in range(int(pdu.nUes)):
        for layer in range(counts[ue]):
            ue_indices.append(int(pdu.srsChestBufferIndex[ue]))
            layer_indices.append(int(antenna[layer, ue]))
    prm = struct(
        startPrb=pdu.rbStart,
        nPrb=pdu.rbSize,
        nRxAnt=pdu.gnbAntIdxEnd[0] - pdu.gnbAntIdxStart[0] + 1,
        nBfLayers=n_layers,
        lambda_=0,
        coefBufIdx=group,
        compressBitWidth=pdu.compressBitWidth,
        beta=pdu.beta,
        bfwPrbGrpSize=pdu.bfwPrbGrpSize,
        nPrbGrp=int(np.ceil(pdu.rbSize / pdu.bfwPrbGrpSize)),
        ueIdxs=np.asarray(ue_indices),
        ueLayersIdxs=np.asarray(layer_indices),
    )
    prm["lambda"] = prm.pop("lambda_")
    if "snrDb" in pdu:
        prm.snrDb = np.asarray(pdu.snrDb, dtype=np.float32).reshape(-1)
    params.append(prm)


def _bfw_channel_for_prg(
    srsChEstDatabase, tensor_path, prm, source, start, ratio, prg, offset
):
    """Gather the valid SRS channel estimate for each beamforming layer."""
    channel = (
        torch.zeros(
            (int(prm.nBfLayers), int(prm.nRxAnt)),
            dtype=source.dtype,
            device=source.device,
        )
        if tensor_path
        else np.zeros((int(prm.nBfLayers), int(prm.nRxAnt)), dtype=complex)
    )
    for layer in range(int(prm.nBfLayers)):
        buffer = int(prm.ueIdxs[layer])
        candidate = start + ratio * prg + offset
        first = srsChEstDatabase.startValidPrg[buffer]
        count = srsChEstDatabase.nValidPrg[buffer]
        valid = min(first + count - 1, max(candidate, first))
        local = int(valid - srsChEstDatabase.startPrbGrps[buffer])
        value = srsChEstDatabase.srsChEstBuff[buffer]
        if tensor_path:
            value = (
                value
                if isinstance(value, torch.Tensor)
                else torch.as_tensor(value, dtype=source.dtype, device=source.device)
            )
        else:
            value = np.asarray(value)
        channel[layer, :] = value[
            local, : int(prm.nRxAnt), int(prm.ueLayersIdxs[layer])
        ]
    return channel


def _normalize_bfw_weights(bfwPowerNormAlg_selector, tensor_path, bfw):
    """Apply the selected original beamforming power normalization."""
    if bfwPowerNormAlg_selector == 0:
        bfw /= (
            torch.linalg.matrix_norm(bfw, "fro")
            if tensor_path
            else np.linalg.norm(bfw, "fro")
        )
    elif bfwPowerNormAlg_selector == 1:
        energy = (
            torch.sum(torch.abs(bfw) ** 2, dim=0)
            if tensor_path
            else np.sum(abs(bfw) ** 2, axis=0)
        )
        bfw *= 1 / (torch.sqrt(energy) if tensor_path else np.sqrt(energy))[None, :]
        row_energy = (
            torch.sum(torch.abs(bfw) ** 2, dim=1)
            if tensor_path
            else np.sum(abs(bfw) ** 2, axis=1)
        )
        bfw *= 1 / (
            torch.sqrt(torch.max(row_energy))
            if tensor_path
            else np.sqrt(np.max(row_energy))
        )
    else:
        raise ValueError("bfwPowerNormAlg_selector is not supported")
    return bfw


def genBfw_cuphy(bfwPduList, srsChEstDatabase, bfwPowerNormAlg_selector):
    control = _sim_ctrl()
    params = []
    srs_size = srsChEstDatabase.prbGrpSize
    for group, pdu in enumerate(bfwPduList):
        _append_bfw_channel_parameters(pdu, group, params)
    weights = []
    compressed = []
    for prm in params:
        source = next(
            (
                srsChEstDatabase.srsChEstBuff[int(index)]
                for index in prm.ueIdxs
                if isinstance(srsChEstDatabase.srsChEstBuff[int(index)], torch.Tensor)
            ),
            None,
        )
        tensor_path = source is not None
        current = (
            torch.zeros(
                (int(prm.nRxAnt), int(prm.nBfLayers), int(prm.nPrbGrp)),
                dtype=source.dtype,
                device=source.device,
            )
            if tensor_path
            else np.zeros(
                (int(prm.nRxAnt), int(prm.nBfLayers), int(prm.nPrbGrp)), dtype=complex
            )
        )
        ratio = prm.bfwPrbGrpSize / srs_size
        offset = np.floor(ratio / 2)
        start = np.floor(prm.startPrb / srs_size)
        for prg in range(int(prm.nPrbGrp)):
            channel = _bfw_channel_for_prg(
                srsChEstDatabase=srsChEstDatabase,
                tensor_path=tensor_path,
                prm=prm,
                source=source,
                start=start,
                ratio=ratio,
                prg=prg,
                offset=offset,
            )
            channel = fp16nv(channel.real, control.fp16AlgoSel) + 1j * fp16nv(
                channel.imag, control.fp16AlgoSel
            )
            eye = (
                torch.eye(
                    int(prm.nBfLayers), dtype=channel.dtype, device=channel.device
                )
                if tensor_path
                else np.eye(int(prm.nBfLayers))
            )
            gram = channel @ channel.conj().T + prm["lambda"] * eye
            bfw = channel.conj().T @ (
                torch.linalg.inv(gram) if tensor_path else np.linalg.inv(gram)
            )
            bfw = _normalize_bfw_weights(bfwPowerNormAlg_selector, tensor_path, bfw)
            current[:, :, prg] = fp16nv(bfw.real, control.fp16AlgoSel) + 1j * fp16nv(
                bfw.imag, control.fp16AlgoSel
            )
        weights.append(current)
        pack_source = current.detach().cpu().numpy() if tensor_path else current
        compressed.append(
            bfwBfpCompress(
                bfw=pack_source,
                compressBitWidth=int(prm.compressBitWidth),
                beta=prm.beta,
                nRxAnt=int(prm.nRxAnt),
                nLayers=int(prm.nBfLayers),
                nPrbGrpBfw=int(prm.nPrbGrp),
            )
            if prm.compressBitWidth > 0
            else np.asarray([], dtype=np.uint8)
        )
    return weights, compressed, params


def _sim_ctrl():
    from aerial_lls.runtime.configuration_context import SimCtrl

    if SimCtrl is None:
        raise RuntimeError("Global SimCtrl has not been initialized")
    return SimCtrl

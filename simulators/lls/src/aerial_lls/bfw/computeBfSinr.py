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

"""Translation of ``bfw/computeBfSinr.m``."""

import numpy as np
import torch


def _bfw_channel_buffer_for_weights(channel_buffer, weights, tensor_path):
    """Select the existing NumPy or tensor buffer representation for the weight backend."""
    if tensor_path:
        return (
            channel_buffer
            if isinstance(channel_buffer, torch.Tensor)
            else torch.as_tensor(
                channel_buffer, dtype=weights.dtype, device=weights.device
            )
        )
    else:
        return np.asarray(channel_buffer)


def computeBfSinr(bfwPdu, bfwBuf, chanBuf, noiseEnergy_dB, pduIdx, srsChEstBuff):
    noise = 10 ** (noiseEnergy_dB / 10)
    n_rx = int(bfwPdu.gnbAntIdxEnd[0] - bfwPdu.gnbAntIdxStart[0] + 1)
    counts = np.asarray(bfwPdu.numOfUeAnt, dtype=int)
    layers = int(np.sum(counts))
    antennas = np.vstack(
        (bfwPdu.ueAntIdx0, bfwPdu.ueAntIdx1, bfwPdu.ueAntIdx2, bfwPdu.ueAntIdx3)
    )
    minimum = np.inf
    for prg in range(int(bfwPdu.numPRGs)):
        weights = bfwBuf[pduIdx - 1]
        tensor_path = isinstance(weights, torch.Tensor)
        weights = weights[:, :, prg] if tensor_path else np.asarray(weights)[:, :, prg]
        channel = (
            torch.zeros((layers, n_rx), dtype=weights.dtype, device=weights.device)
            if tensor_path
            else np.zeros((layers, n_rx), dtype=complex)
        )
        layer = 0
        for ue in range(int(bfwPdu.nUes)):
            for index in range(counts[ue]):
                buffer = int(bfwPdu.srsChestBufferIndex[ue])
                cfg = srsChEstBuff[buffer]
                ratio = bfwPdu.bfwPrbGrpSize / cfg.prbGrpSize
                candidate = int(
                    np.floor(bfwPdu.rbStart / cfg.prbGrpSize)
                    + ratio * prg
                    + np.floor(ratio / 2)
                )
                srs_index = min(
                    cfg.startValidPrg + cfg.nValidPrg - 1,
                    max(candidate, cfg.startValidPrg),
                )
                value = chanBuf[buffer]
                value = _bfw_channel_buffer_for_weights(value, weights, tensor_path)
                channel[layer, :] = value[srs_index, :n_rx, int(antennas[index, ue])]
                layer += 1
        effective = channel @ weights
        if tensor_path:
            signal = torch.abs(torch.diagonal(effective)) ** 2
            interference = torch.sum(torch.abs(effective) ** 2, dim=1) - signal
            current = torch.min(
                10 * torch.log10(signal / (interference + noise))
            ).item()
        else:
            signal = abs(np.diag(effective)) ** 2
            interference = np.sum(abs(effective) ** 2, axis=1) - signal
            current = np.min(10 * np.log10(signal / (interference + noise)))
        minimum = min(minimum, float(current))
    return minimum

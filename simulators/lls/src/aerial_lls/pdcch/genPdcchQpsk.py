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

"""Line-to-line translation of ``nr_matlab/pdcch/genPdcchQpsk.m``."""

from __future__ import annotations

import numpy as np
import torch

from aerial_lls.common.qpsk import qpsk_modulate
from aerial_lls.fec.crc import add_CRC_LUT
from aerial_lls.fec.polar.encode import polar_encode
from aerial_lls.fec.polar.rate_match import polar_rate_match
from aerial_lls.pdcch.pdcch_scrambling import pdcch_scrambling


def genPdcchQpsk(payload, Npayload, rntiBits, rntiCrc, dmrsId, aggrL, testModel):
    A = int(Npayload)
    tensor_path = isinstance(payload, torch.Tensor)
    source = (
        payload.to(torch.uint8).reshape(-1)[:A]
        if tensor_path
        else np.asarray(payload, dtype=np.uint8).reshape(-1)[:A]
    )
    if int(testModel):
        rate_matched = source
        E = 2 * 9 * 6
    else:
        K = A + 24
        E = 2 * 9 * 6 * int(aggrL)
        with_crc = add_pdcch_crc(source, int(rntiCrc))
        encoded, N = polar_encode(with_crc, K, E)
        rate_matched = polar_rate_match(d=encoded, N=N, K=K, E=E).reshape(-1)

    x_rm_bytes = _pack_bits(rate_matched, 8, msb_first=False)
    scrambled, c_scram = pdcch_scrambling(
        e=rate_matched, E=E, rnti=int(rntiBits), N_id=int(dmrsId)
    )
    c_scram_int = _pack_bits(c_scram, 32, msb_first=True)
    if not tensor_path:
        c_scram_int = c_scram_int.astype(np.uint32)
    x_qpsk = qpsk_modulate(scrambled, E)
    return x_qpsk, x_rm_bytes, c_scram_int


def add_pdcch_crc(payload, rnti: int):
    tensor_path = isinstance(payload, torch.Tensor)
    source = (
        payload.to(torch.uint8).reshape(-1)
        if tensor_path
        else np.asarray(payload, dtype=np.uint8).reshape(-1)
    )
    if tensor_path:
        ones = torch.ones(24, dtype=torch.uint8, device=source.device)
        _appended, crc_bits = add_CRC_LUT(torch.cat((ones, source)), "24C")
        crc = crc_bits.to(torch.uint8)
        rnti_bits_msb_first = torch.tensor(
            [(int(rnti) >> bit) & 1 for bit in range(15, -1, -1)],
            dtype=torch.uint8,
            device=source.device,
        )
        crc[-16:] = torch.bitwise_xor(crc[-16:], rnti_bits_msb_first)
        return torch.cat((source, crc)).reshape(-1, 1)
    _appended, crc_bits = add_CRC_LUT(
        np.concatenate((np.ones(24, dtype=np.uint8), source)), "24C"
    )
    crc = np.asarray(crc_bits, dtype=np.uint8)
    # int2bin() returns LSB-first and MATLAB immediately flips it.
    rnti_bits_msb_first = np.asarray(
        [(int(rnti) >> bit) & 1 for bit in range(15, -1, -1)], dtype=np.uint8
    )
    crc[-16:] ^= rnti_bits_msb_first
    return np.concatenate((source, crc)).reshape(-1, 1)


def _pack_bits(bits, width: int, *, msb_first: bool):
    if isinstance(bits, torch.Tensor):
        source = bits.to(torch.uint8).reshape(-1)
        padding = (-source.numel()) % width
        if padding:
            source = torch.cat(
                (source, torch.zeros(padding, dtype=torch.uint8, device=source.device))
            )
        groups = source.reshape(-1, width).to(torch.int64)
        powers = (
            torch.arange(width - 1, -1, -1, device=source.device)
            if msb_first
            else torch.arange(width, device=source.device)
        )
        return torch.sum(
            groups * torch.bitwise_left_shift(torch.ones_like(powers), powers), dim=1
        )
    source = np.asarray(bits, dtype=np.uint8).reshape(-1)
    source = np.pad(source, (0, (-source.size) % width))
    groups = source.reshape(-1, width)
    powers = np.arange(width - 1, -1, -1) if msb_first else np.arange(width)
    values = groups.astype(object) @ (2**powers).astype(object)
    dtype = np.uint8 if width <= 8 else np.uint32
    return np.asarray(values, dtype=dtype)

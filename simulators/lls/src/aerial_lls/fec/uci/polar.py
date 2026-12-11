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

"""Shared GPU-resident 3GPP UCI Polar encoding derived from LLS."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from aerial_lls.fec.crc import add_crc
from aerial_lls.runtime.device_constants import device_tuple

from .polar_bit_types import compBitTypesKernel
from .polar_constants import P


@dataclass(frozen=True, slots=True)
class PolarUciParameters:
    A_seg: int
    E_seg: int
    nCrcBits: int
    nCbs: int
    K_cw: int
    E_cw: int
    zeroInsertFlag: int
    n_cw: int
    N_cw: int


def derive_polar_uci_parameters(
    payload_bits: int, encoded_bits: int
) -> PolarUciParameters:
    """Derive TS 38.212 UCI segmentation and polar-code dimensions."""

    a_seg = int(payload_bits)
    e_seg = int(encoded_bits)
    crc_bits = 6 if a_seg <= 19 else 11
    if ((a_seg >= 360) and (e_seg >= 1088)) or a_seg >= 1013:
        code_blocks = 2
        k_cw = math.ceil(a_seg / 2) + crc_bits
        e_cw = math.floor(e_seg / 2)
        zero_insert = a_seg % 2
    else:
        code_blocks = 1
        k_cw = a_seg + crc_bits
        e_cw = e_seg
        zero_insert = 0
    n_temp = math.ceil(math.log2(e_cw)) - 1
    if e_cw <= 9 / 8 * 2**n_temp and k_cw / e_cw <= 9 / 16:
        n_1 = n_temp
    else:
        n_1 = n_temp + 1
    n_2 = math.ceil(math.log2(k_cw * 8))
    n_cw = max(min(n_1, n_2, 10), 5)
    return PolarUciParameters(
        A_seg=a_seg,
        E_seg=e_seg,
        nCrcBits=crc_bits,
        nCbs=code_blocks,
        K_cw=k_cw,
        E_cw=e_cw,
        zeroInsertFlag=zero_insert,
        n_cw=n_cw,
        N_cw=2**n_cw,
    )


def _channel_interleaver_indices(length: int) -> list[int]:
    triangle = math.ceil((-1 + math.sqrt(1 + 8 * length)) / 2)
    rows: list[list[int]] = [[] for _ in range(triangle)]
    source = 0
    for row in range(triangle):
        for _column in range(triangle - row):
            if source < length:
                rows[row].append(source)
                source += 1
    return [
        rows[row][column]
        for column in range(triangle)
        for row in range(triangle - column)
        if column < len(rows[row])
    ]


def _device_permutation(device: str) -> torch.Tensor:
    return device_tuple(tuple(int(value) for value in P), torch.int64, device)


def _device_channel_interleaver(length: int, device: str) -> torch.Tensor:
    return device_tuple(
        tuple(_channel_interleaver_indices(length)), torch.int64, device
    )


def _encode_code_block(
    parameters: PolarUciParameters,
    bit_types: tuple[int, ...],
    block: torch.Tensor,
) -> torch.Tensor:
    crc_block, _ = add_crc(block, str(parameters.nCrcBits))
    codeword = torch.zeros(parameters.N_cw, dtype=torch.uint8, device=block.device)
    input_index = 0
    parity_state = [
        torch.zeros((), dtype=torch.uint8, device=block.device) for _ in range(5)
    ]
    # The bit-type list is immutable configuration control. Payload placement,
    # parity state, butterflies, and rate matching remain GPU-resident.
    for codeword_index, bit_type in enumerate(bit_types):
        parity_state = parity_state[1:] + parity_state[:1]
        if bit_type == 1:
            value = crc_block[input_index]
            codeword[codeword_index] = value
            parity_state[0] = torch.bitwise_xor(parity_state[0], value)
            input_index += 1
        elif bit_type == 2:
            codeword[codeword_index] = parity_state[0]
    for stage in range(parameters.n_cw):
        stride = 1 << stage
        groups = codeword.reshape(-1, 2 * stride)
        groups[:, :stride] = torch.bitwise_xor(groups[:, :stride], groups[:, stride:])
    block_size = parameters.N_cw // 32
    permutation = _device_permutation(str(block.device))
    offsets = torch.arange(block_size, device=block.device)
    subblock_indices = (permutation[:, None] * block_size + offsets).reshape(-1)
    subblock = codeword[subblock_indices]
    if parameters.E_cw >= parameters.N_cw:
        rate_indices = (
            torch.arange(parameters.E_cw, device=block.device) % parameters.N_cw
        )
    elif parameters.K_cw / parameters.E_cw <= 7 / 16:
        rate_indices = torch.arange(
            parameters.N_cw - parameters.E_cw,
            parameters.N_cw,
            device=block.device,
        )
    else:
        rate_indices = torch.arange(parameters.E_cw, device=block.device)
    rate_matched = subblock[rate_indices]
    channel_indices = _device_channel_interleaver(parameters.E_cw, str(block.device))
    return rate_matched[channel_indices]


def encode_uci_polar(payload: torch.Tensor, output_length: int) -> torch.Tensor:
    """Segment, CRC-attach, polar encode, and rate match a UCI payload."""

    bits = torch.as_tensor(payload, dtype=torch.uint8).reshape(-1)
    parameters = derive_polar_uci_parameters(bits.numel(), int(output_length))
    information_bits = parameters.K_cw - parameters.nCrcBits
    blocks = torch.zeros(
        (information_bits, parameters.nCbs),
        dtype=torch.uint8,
        device=bits.device,
    )
    if parameters.nCbs == 1:
        blocks[:, 0] = bits
    else:
        split = information_bits - parameters.zeroInsertFlag
        blocks[parameters.zeroInsertFlag :, 0] = bits[:split]
        blocks[:, 1] = bits[split:]
    bit_types = tuple(
        int(value) for value in compBitTypesKernel(parameters).reshape(-1)
    )
    return (
        torch.cat(
            tuple(
                _encode_code_block(parameters, bit_types, blocks[:, block])
                for block in range(parameters.nCbs)
            )
        )
        .to(torch.int16)
        .reshape(-1, 1)
    )


__all__ = [
    "PolarUciParameters",
    "derive_polar_uci_parameters",
    "encode_uci_polar",
]

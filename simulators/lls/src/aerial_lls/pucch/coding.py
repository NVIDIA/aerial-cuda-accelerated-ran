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

"""GPU-resident PUCCH Reed-Muller and format-3 multiplexing helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from aerial_lls.runtime.device_constants import device_tuple

RM_GENERATOR = (
    (1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1),
    (1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1),
    (1, 0, 0, 1, 0, 0, 1, 0, 1, 1, 1),
    (1, 0, 1, 1, 0, 0, 0, 0, 1, 0, 1),
    (1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1),
    (1, 1, 0, 0, 1, 0, 1, 1, 1, 0, 1),
    (1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1),
    (1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 1),
    (1, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1),
    (1, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1),
    (1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 1),
    (1, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1),
    (1, 0, 0, 1, 0, 1, 0, 1, 1, 1, 1),
    (1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1),
    (1, 0, 0, 0, 1, 1, 0, 1, 0, 0, 1),
    (1, 1, 0, 0, 1, 1, 1, 1, 0, 1, 1),
    (1, 1, 1, 0, 1, 1, 1, 0, 0, 1, 0),
    (1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 0),
    (1, 1, 0, 1, 1, 1, 1, 1, 0, 0, 0),
    (1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0),
    (1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1),
    (1, 1, 0, 1, 0, 0, 0, 0, 0, 1, 1),
    (1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 1),
    (1, 1, 1, 0, 1, 0, 0, 0, 1, 1, 1),
    (1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0),
    (1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 1),
    (1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0),
    (1, 1, 1, 1, 0, 1, 0, 1, 1, 1, 0),
    (1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 0),
    (1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0),
    (1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
    (1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
)


def _rm_generator(device: str) -> torch.Tensor:
    values = tuple(value for row in RM_GENERATOR for value in row)
    return device_tuple(values, torch.int64, device).reshape(32, 11)


def encode_reed_muller(payload: torch.Tensor, output_length: int) -> torch.Tensor:
    source = torch.as_tensor(payload, dtype=torch.int64).reshape(-1)
    if not 0 <= source.numel() <= 11:
        raise ValueError("PUCCH Reed-Muller payload must contain at most 11 bits")
    generator = _rm_generator(str(source.device))[:, : source.numel()]
    base = torch.remainder(torch.sum(generator * source[None, :], dim=1), 2).to(
        torch.uint8
    )
    indices = torch.arange(int(output_length), device=source.device) % 32
    return base[indices]


@dataclass(frozen=True, slots=True)
class Format3Sizes:
    payload_lengths: tuple[int, int]
    encoded_lengths: tuple[int, int]
    bits_per_re: int
    subcarriers: int
    data_symbols: tuple[int, ...]
    dmrs_symbols: tuple[int, ...]


_TIME = {
    5: ((1, 2, 4), (0, 3)),
    6: ((0, 2, 3, 5), (1, 4)),
    7: ((0, 2, 3, 5, 6), (1, 4)),
    8: ((0, 2, 3, 4, 6, 7), (1, 5)),
    9: ((0, 2, 3, 4, 5, 7, 8), (1, 6)),
}
_NORMAL = {
    10: ((0, 1, 3, 4, 5, 6, 8, 9), (2, 7)),
    11: ((0, 1, 3, 4, 5, 6, 8, 9, 10), (2, 7)),
    12: ((0, 1, 3, 4, 5, 6, 7, 9, 10, 11), (2, 8)),
    13: ((0, 1, 3, 4, 5, 6, 7, 8, 10, 11, 12), (2, 9)),
    14: ((0, 1, 2, 4, 5, 6, 7, 8, 9, 11, 12, 13), (3, 10)),
}
_ADDITIONAL = {
    10: ((0, 2, 4, 5, 7, 9), (1, 3, 6, 8)),
    11: ((0, 2, 4, 5, 7, 8, 10), (1, 3, 6, 9)),
    12: ((0, 2, 3, 5, 6, 8, 9, 11), (1, 4, 7, 10)),
    13: ((0, 2, 3, 5, 6, 8, 9, 10, 12), (1, 4, 7, 11)),
    14: ((0, 2, 3, 4, 6, 7, 9, 10, 11, 13), (1, 5, 8, 12)),
}


def derive_format3_sizes(
    *,
    sr_bits: int,
    harq_bits: int,
    csi1_bits: int,
    csi2_bits: int,
    frequency_hopping: int,
    additional_dmrs: int,
    max_code_rate: int,
    pi2_bpsk: int,
    symbol_count: int,
    prb_size: int,
) -> Format3Sizes:
    count = int(symbol_count)
    if count == 4:
        data, dmrs = ((1, 3), (0, 2)) if frequency_hopping else ((0, 2, 3), (1,))
    elif count in _TIME:
        data, dmrs = _TIME[count]
    elif count in _NORMAL:
        data, dmrs = (_ADDITIONAL if additional_dmrs else _NORMAL)[count]
    else:
        raise ValueError(f"PUCCH format-3 symbol count {count} is unsupported")
    payload = (int(harq_bits) + int(sr_bits) + int(csi1_bits), int(csi2_bits))
    crc = 0 if payload[0] <= 11 else 6 if payload[0] <= 19 else 11
    q_m = 1 if pi2_bpsk else 2
    total = q_m * 12 * len(data) * int(prb_size)
    rate = (0.08, 0.15, 0.25, 0.35, 0.45, 0.60, 0.80)[int(max_code_rate)]
    if payload[1] <= 0:
        encoded = (total, 0)
    else:
        first = min(total, math.ceil((payload[0] + crc) / rate / q_m) * q_m)
        encoded = (first, total - first)
    return Format3Sizes(
        payload_lengths=payload,
        encoded_lengths=encoded,
        bits_per_re=q_m,
        subcarriers=12 * int(prb_size),
        data_symbols=data,
        dmrs_symbols=dmrs,
    )


_LAYOUTS = {
    (4, 1): ((0, 2, 3), ((0, 2), (3,))),
    (4, 2): ((1, 3), ((1, 3),)),
    (5, 2): ((1, 2, 4), ((1, 2, 4),)),
    (6, 2): ((0, 2, 3, 5), ((0, 2, 3, 5),)),
    (7, 2): ((0, 2, 3, 5, 6), ((0, 2, 3, 5), (6,))),
    (8, 2): ((0, 2, 3, 4, 6, 7), ((0, 2, 4, 6), (3, 7))),
    (9, 2): ((0, 2, 3, 4, 5, 7, 8), ((0, 2, 5, 7), (3, 4, 8))),
    (10, 2): ((0, 1, 3, 4, 5, 6, 8, 9), ((1, 3, 6, 8), (0, 4, 5, 9))),
    (10, 4): ((0, 2, 4, 5, 7, 9), ((0, 2, 4, 5, 7, 9),)),
    (11, 2): ((0, 1, 3, 4, 5, 6, 8, 9, 10), ((1, 3, 6, 8), (0, 4, 5, 9), (10,))),
    (11, 4): ((0, 2, 4, 5, 7, 8, 10), ((0, 2, 4, 5, 7, 8, 10),)),
    (12, 2): ((0, 1, 3, 4, 5, 6, 7, 9, 10, 11), ((1, 3, 7, 9), (0, 4, 6, 10), (5, 11))),
    (12, 4): ((0, 2, 3, 5, 6, 8, 9, 11), ((0, 2, 3, 5, 6, 8, 9, 11),)),
    (13, 2): (
        (0, 1, 3, 4, 5, 6, 7, 8, 10, 11, 12),
        ((1, 3, 8, 10), (0, 4, 7, 11), (5, 6, 12)),
    ),
    (13, 4): ((0, 2, 3, 5, 6, 8, 9, 10, 12), ((0, 2, 3, 5, 6, 8, 10, 12), (9,))),
    (14, 2): (
        (0, 1, 2, 4, 5, 6, 7, 8, 9, 11, 12, 13),
        ((2, 4, 9, 11), (1, 5, 8, 12), (0, 6, 7, 13)),
    ),
    (14, 4): ((0, 2, 3, 4, 6, 7, 9, 10, 11, 13), ((0, 2, 4, 6, 7, 9, 11, 13), (3, 10))),
}


def multiplex_format34(
    one: torch.Tensor,
    two: torch.Tensor,
    *,
    symbol_count: int,
    dmrs_count: int,
    pi2_bpsk: int,
    subcarriers: int,
    first_length: int,
    second_length: int,
) -> torch.Tensor:
    symbols, groups = _LAYOUTS[(int(symbol_count), int(dmrs_count))]
    q_m = 1 if pi2_bpsk else 2
    cumulative = []
    total = 0
    for group in groups:
        total += len(group)
        cumulative.append(total)
    boundary = next(
        i
        for i, value in enumerate(cumulative)
        if value * int(subcarriers) * q_m >= int(first_length)
    )
    previous = 0 if boundary == 0 else cumulative[boundary - 1]
    _unused_n_bar = (int(first_length) - previous * int(subcarriers) * q_m) // (
        len(groups[boundary]) * q_m
    )
    _unused_remainder = (
        (int(first_length) - previous * int(subcarriers) * q_m) // q_m
    ) % len(groups[boundary])
    one_indices, two_indices = _multiplex_indices(
        symbol_count=int(symbol_count),
        dmrs_count=int(dmrs_count),
        pi2_bpsk=int(pi2_bpsk),
        subcarriers=int(subcarriers),
        first_length=int(first_length),
        device=str(one.device),
    )
    output = torch.empty(
        len(symbols) * int(subcarriers) * q_m, dtype=torch.uint8, device=one.device
    )
    output.index_copy_(0, one_indices, one.reshape(-1)[: int(first_length)])
    output.index_copy_(0, two_indices, two.reshape(-1)[: int(second_length)])
    return output


def _multiplex_indices(
    symbol_count: int,
    dmrs_count: int,
    pi2_bpsk: int,
    subcarriers: int,
    first_length: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    symbols, groups = _LAYOUTS[(symbol_count, dmrs_count)]
    q_m = 1 if pi2_bpsk else 2
    cumulative = []
    total = 0
    for group in groups:
        total += len(group)
        cumulative.append(total)
    boundary = next(
        i
        for i, value in enumerate(cumulative)
        if value * subcarriers * q_m >= first_length
    )
    previous = 0 if boundary == 0 else cumulative[boundary - 1]
    n_bar = (first_length - previous * subcarriers * q_m) // (
        len(groups[boundary]) * q_m
    )
    remainder = ((first_length - previous * subcarriers * q_m) // q_m) % len(
        groups[boundary]
    )
    selector = np.zeros((len(symbols), subcarriers, q_m), dtype=np.bool_)
    prior = {value for group in groups[:boundary] for value in group}
    edge = set(groups[boundary])
    for row, symbol in enumerate(symbols):
        if symbol in prior:
            selector[row] = True
        elif symbol in edge:
            extra = int(remainder > 0)
            remainder -= 1
            selector[row, : n_bar + extra] = True
    flat = selector.reshape(-1)
    return (
        device_tuple(
            tuple(int(value) for value in np.flatnonzero(flat)), torch.int64, device
        ),
        device_tuple(
            tuple(int(value) for value in np.flatnonzero(~flat)), torch.int64, device
        ),
    )


__all__ = [
    "Format3Sizes",
    "derive_format3_sizes",
    "encode_reed_muller",
    "multiplex_format34",
]

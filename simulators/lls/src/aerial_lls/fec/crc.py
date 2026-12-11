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

"""Torch-native CRC attachment for the 5GModel polynomial set."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import torch

from aerial_lls.runtime.device_constants import device_resource
from aerial_lls.runtime.numerical_policy import resolve_device

CRC_POLY = {
    "24A": [1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 0, 1, 1],
    "24B": [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1],
    "24C": [1, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 1],
    "16": [1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    "11": [1, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    "6": [1, 1, 0, 0, 0, 0, 1],
}


def add_CRC_LUT(x: Any, crc_str: str, crc_table: Any | None = None):
    """Attach a CRC while preserving list outputs for legacy host callers."""

    del crc_table  # Torch polynomial arithmetic is exact for LUT and fallback branches.
    input_is_tensor = isinstance(x, torch.Tensor)
    attached, crc = add_CRC_torch(x, crc_str)
    if input_is_tensor:
        return attached, crc
    return attached.detach().cpu().tolist(), crc.detach().cpu().tolist()


def add_CRC_torch(
    x: Any,
    crc_str: str,
    *,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    polynomial = CRC_POLY[crc_str]
    target = (
        x.device
        if isinstance(x, torch.Tensor) and device is None
        else resolve_device(device)
    )
    bits = torch.as_tensor(x, dtype=torch.uint8, device=target).reshape(-1)
    bits = torch.bitwise_and(bits, 1)
    width = len(polynomial) - 1
    effects = _device_crc_effect_masks(crc_str, bits.numel(), str(target))
    shifts = torch.arange(width - 1, -1, -1, dtype=torch.int64, device=target)
    contribution_bits = torch.bitwise_and(
        torch.bitwise_right_shift(effects[:, None], shifts[None, :]), 1
    )
    # CUDA does not implement integer GEMM.  Elementwise contribution and an
    # integer reduction preserve exact GF(2) arithmetic on both CPU and CUDA.
    crc = (
        torch.remainder(
            torch.sum(
                contribution_bits * bits.to(torch.int64).reshape(-1, 1),
                dim=0,
                dtype=torch.int64,
            ),
            2,
        )
        .to(torch.uint8)
        .reshape(-1)
    )
    return torch.cat((bits, crc)), crc


def add_CRC_batch_torch(
    x: Any,
    crc_str: str,
    *,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Attach the same CRC to a matrix of column-oriented payloads."""

    target = (
        x.device
        if isinstance(x, torch.Tensor) and device is None
        else resolve_device(device)
    )
    bits = torch.as_tensor(x, dtype=torch.uint8, device=target)
    if bits.ndim == 1:
        attached, crc = add_CRC_torch(bits, crc_str, device=target)
        return attached[:, None], crc[:, None]
    if bits.ndim != 2:
        raise ValueError("batched CRC input must be a vector or matrix")
    bits = torch.bitwise_and(bits, 1)
    width = len(CRC_POLY[crc_str]) - 1
    effects = _device_crc_effect_masks(crc_str, bits.shape[0], str(target))
    shifts = torch.arange(width - 1, -1, -1, dtype=torch.int64, device=target)
    contribution_bits = torch.bitwise_and(
        torch.bitwise_right_shift(effects[:, None], shifts[None, :]), 1
    )
    crc = torch.remainder(
        torch.sum(
            contribution_bits[:, :, None] * bits.to(torch.int64)[:, None, :],
            dim=0,
            dtype=torch.int64,
        ),
        2,
    ).to(torch.uint8)
    return torch.cat((bits, crc), dim=0), crc


def add_crc(bits: Any, polynomial_name: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Attach a CRC using the typed lowercase API."""

    return add_CRC_torch(bits, polynomial_name)


def add_crc_batch(bits: torch.Tensor, polynomial_name: str) -> torch.Tensor:
    """Attach a CRC to column-oriented payloads and return the blocks."""

    attached, _crc = add_CRC_batch_torch(bits, polynomial_name)
    return attached


def CRC_decode(Y: Any, crcstr: str, table: Any | None = None):
    """Check and strip a CRC while preserving the legacy host contract."""

    del table
    input_is_tensor = isinstance(Y, torch.Tensor)
    payload, error = CRC_decode_torch(Y, crcstr)
    if input_is_tensor:
        return payload, error
    return payload.detach().cpu().numpy().astype("int16", copy=False), error


def CRC_decode_torch(
    values: Any,
    crcstr: str,
    *,
    device: torch.device | str | None = None,
    error_as_tensor: bool = False,
) -> tuple[torch.Tensor, int | torch.Tensor]:
    """Check and strip a CRC on the selected device."""

    if crcstr not in CRC_POLY:
        raise ValueError("crcstr is not supported")
    target = (
        values.device
        if isinstance(values, torch.Tensor) and device is None
        else resolve_device(device)
    )
    encoded = torch.as_tensor(values, dtype=torch.int16, device=target).reshape(-1)
    width = len(CRC_POLY[crcstr]) - 1
    received_crc = encoded[-width:]
    payload = encoded[:-width]
    _attached, expected_crc = add_CRC_torch(payload, crcstr, device=target)
    if received_crc.numel() != expected_crc.numel():
        raise ValueError("encoded block is shorter than its CRC")
    error_tensor = torch.any(received_crc != expected_crc.to(received_crc.dtype)).to(
        torch.uint8
    )
    error = error_tensor if error_as_tensor else int(error_tensor.item())
    return payload.reshape(-1, 1), error


@lru_cache(maxsize=128)
def _crc_effect_masks(crc_str: str, length: int) -> torch.Tensor:
    polynomial = CRC_POLY[crc_str]
    width = len(polynomial) - 1
    tail = 0
    for coefficient in polynomial[1:]:
        tail = (tail << 1) | int(coefficient)
    mask = (1 << width) - 1
    effect = tail
    effects = [0] * int(length)
    for index in range(int(length) - 1, -1, -1):
        effects[index] = effect
        carry = (effect >> (width - 1)) & 1
        effect = (effect << 1) & mask
        if carry:
            effect ^= tail
    return torch.tensor(effects, dtype=torch.int64)


def _device_crc_effect_masks(
    crc_str: str, length: int, device_key: str
) -> torch.Tensor:
    key = (crc_str, int(length), str(device_key))
    return device_resource(
        "fec:crc-effect-masks",
        key,
        lambda: _crc_effect_masks(crc_str, length).to(torch.device(device_key)),
        family="fec-crc",
        kind="device-table",
        estimated_peak_bytes=int(length) * 8,
    )


__all__ = [
    "CRC_POLY",
    "CRC_decode",
    "CRC_decode_torch",
    "add_CRC_LUT",
    "add_CRC_batch_torch",
    "add_CRC_torch",
    "add_crc",
    "add_crc_batch",
]

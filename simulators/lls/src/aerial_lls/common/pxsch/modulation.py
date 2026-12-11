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

"""Shared exact PxSCH constellation mapping."""

from __future__ import annotations

import math
from typing import Any

import torch

from aerial_lls.runtime.device_constants import device_resource, device_tuple
from aerial_lls.runtime.numerical_policy import active_dtype_policy, resolve_device


def modulate_bits(in_bits: Any, modulation: str, pdschTable: Any | None = None):
    input_is_tensor = isinstance(in_bits, torch.Tensor)
    result = modulate_bits_torch(in_bits, modulation, pdschTable)
    if input_is_tensor:
        return result
    return result.detach().cpu().numpy().copy()


def modulate_bits_torch(
    in_bits: Any,
    modulation: str,
    pdschTable: Any | None = None,
    *,
    device: torch.device | str | None = None,
    complex_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    target = (
        in_bits.device
        if isinstance(in_bits, torch.Tensor) and device is None
        else resolve_device(device)
    )
    if complex_dtype is None:
        complex_dtype = active_dtype_policy().complex
    bits = torch.as_tensor(in_bits, dtype=torch.uint8, device=target).reshape(-1)
    bits_per_qam = _bits_per_qam(modulation)
    if bits.numel() % bits_per_qam:
        raise ValueError("input bit count must be divisible by bits per QAM symbol")
    groups = bits.reshape(-1, bits_per_qam)
    mapping_name = _mapping_name(modulation)
    if pdschTable is not None and hasattr(pdschTable, mapping_name):
        weights = _device_bit_weights(bits_per_qam, str(target))
        indices = torch.sum(groups.to(torch.int64) * weights, dim=1)
        mapping = _device_mapping(
            tuple(complex(value) for value in getattr(pdschTable, mapping_name)),
            complex_dtype,
            str(target),
        )
        output = mapping[indices]
        if modulation == "pi/2-BPSK":
            output = output * _pi_over_two_rotation(
                output.numel(), target, complex_dtype
            )
        return output.reshape(-1, 1)

    real_dtype = torch.float64 if complex_dtype == torch.complex128 else torch.float32
    values = groups.to(real_dtype)
    if modulation == "pi/2-BPSK":
        output = (1 - 2 * values[:, 0]).to(complex_dtype)
        output = output * _pi_over_two_rotation(output.numel(), target, complex_dtype)
    elif modulation == "QPSK":
        real = 1 - 2 * values[:, 0]
        imag = 1 - 2 * values[:, 1]
        output = torch.complex(real, imag).to(complex_dtype) * math.sqrt(0.5)
    elif modulation == "16QAM":
        real = (1 - 2 * values[:, 0]) * (2 - (1 - 2 * values[:, 2]))
        imag = (1 - 2 * values[:, 1]) * (2 - (1 - 2 * values[:, 3]))
        output = torch.complex(real, imag).to(complex_dtype) * math.sqrt(0.1)
    elif modulation == "64QAM":
        real = (1 - 2 * values[:, 0]) * (
            4 - (1 - 2 * values[:, 2]) * (2 - (1 - 2 * values[:, 4]))
        )
        imag = (1 - 2 * values[:, 1]) * (
            4 - (1 - 2 * values[:, 3]) * (2 - (1 - 2 * values[:, 5]))
        )
        output = torch.complex(real, imag).to(complex_dtype) * math.sqrt(1 / 42)
    elif modulation == "256QAM":
        real = (1 - 2 * values[:, 0]) * (
            8
            - (1 - 2 * values[:, 2])
            * (4 - (1 - 2 * values[:, 4]) * (2 - (1 - 2 * values[:, 6])))
        )
        imag = (1 - 2 * values[:, 1]) * (
            8
            - (1 - 2 * values[:, 3])
            * (4 - (1 - 2 * values[:, 5]) * (2 - (1 - 2 * values[:, 7])))
        )
        output = torch.complex(real, imag).to(complex_dtype) * math.sqrt(1 / 170)
    elif modulation == "1024QAM":
        real = (1 - 2 * values[:, 0]) * (
            16
            - (1 - 2 * values[:, 2])
            * (
                8
                - (1 - 2 * values[:, 4])
                * (4 - (1 - 2 * values[:, 6]) * (2 - (1 - 2 * values[:, 8])))
            )
        )
        imag = (1 - 2 * values[:, 1]) * (
            16
            - (1 - 2 * values[:, 3])
            * (
                8
                - (1 - 2 * values[:, 5])
                * (4 - (1 - 2 * values[:, 7]) * (2 - (1 - 2 * values[:, 9])))
            )
        )
        output = torch.complex(real, imag).to(complex_dtype) * math.sqrt(1 / 682)
    else:  # Kept explicit even though the mapping helpers validate first.
        raise ValueError("modulation is not supported")
    return output.reshape(-1, 1)


def _device_bit_weights(bits_per_qam: int, device_key: str) -> torch.Tensor:
    values = tuple(1 << index for index in range(int(bits_per_qam)))
    return device_tuple(values, torch.int64, str(device_key))


def _device_mapping(
    values: tuple[complex, ...],
    dtype: torch.dtype,
    device_key: str,
) -> torch.Tensor:
    key = (values, dtype, str(device_key))
    return device_resource(
        "pxsch:mapping",
        key,
        lambda: torch.tensor(values, dtype=dtype, device=torch.device(device_key)),
        family="pxsch",
        kind="device-table",
        estimated_peak_bytes=len(values) * torch.empty((), dtype=dtype).element_size(),
    )


def _pi_over_two_rotation(
    length: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    indices = torch.arange(length, dtype=torch.int64, device=device)
    real_dtype = torch.float64 if dtype == torch.complex128 else torch.float32
    real = torch.remainder(indices + 1, 2).to(real_dtype)
    imag = torch.remainder(indices, 2).to(real_dtype)
    return torch.complex(real, imag).to(dtype)


def _mapping_name(modulation: str) -> str:
    try:
        return {
            "pi/2-BPSK": "BPSK_mapping",
            "QPSK": "QPSK_mapping",
            "16QAM": "QAM16_mapping",
            "64QAM": "QAM64_mapping",
            "256QAM": "QAM256_mapping",
            "1024QAM": "QAM1024_mapping",
        }[modulation]
    except KeyError as exc:
        raise ValueError("modulation is not supported") from exc


def _bits_per_qam(modulation: str) -> int:
    try:
        return {
            "pi/2-BPSK": 1,
            "QPSK": 2,
            "16QAM": 4,
            "64QAM": 6,
            "256QAM": 8,
            "1024QAM": 10,
        }[modulation]
    except KeyError as exc:
        raise ValueError("modulation is not supported") from exc


__all__ = ["modulate_bits", "modulate_bits_torch"]

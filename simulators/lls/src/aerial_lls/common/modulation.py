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

"""Shared modulation and layer-mapping primitives."""

from __future__ import annotations

import math
from typing import Any

import torch

from aerial_lls.runtime.layout import flatten_fortran as _flatten_fortran
from aerial_lls.runtime.layout import reshape_fortran as _reshape_fortran

from .qpsk import qpsk_modulate


def layer_map(values: Any, layers: int, modulation_order: int) -> torch.Tensor:
    tensor = torch.as_tensor(values)
    flattened = _flatten_fortran(tensor)
    divisor = int(layers) * int(modulation_order)
    if divisor <= 0 or flattened.numel() % divisor:
        raise ValueError(
            "layer mapping input is not divisible by modulation order and layers"
        )
    mapped = _reshape_fortran(
        flattened,
        (int(modulation_order), int(layers), flattened.numel() // divisor),
    ).permute(0, 2, 1)
    return _flatten_fortran(mapped).reshape(-1, 1)


def modulate(
    bits: Any, modulation: str, *, complex_dtype: torch.dtype = torch.complex128
) -> torch.Tensor:
    values = torch.as_tensor(bits, dtype=torch.uint8).reshape(-1)
    bits_per_symbol = {
        "pi/2-BPSK": 1,
        "QPSK": 2,
        "16QAM": 4,
        "64QAM": 6,
        "256QAM": 8,
    }[modulation]
    if values.numel() % bits_per_symbol:
        raise ValueError("input bit count must be divisible by bits per symbol")
    groups = values.reshape(-1, bits_per_symbol)
    real_dtype = torch.float64 if complex_dtype == torch.complex128 else torch.float32
    groups_real = groups.to(real_dtype)
    if modulation == "pi/2-BPSK":
        base = torch.complex(
            (1 - 2 * groups_real[:, 0]) * math.sqrt(0.5),
            (1 - 2 * groups_real[:, 0]) * math.sqrt(0.5),
        ).to(complex_dtype)
        positions = torch.arange(base.numel(), device=base.device)
        rotation = torch.complex(
            torch.remainder(positions + 1, 2).to(real_dtype),
            torch.remainder(positions, 2).to(real_dtype),
        ).to(complex_dtype)
        output = base * rotation
    elif modulation == "QPSK":
        real = 1 - 2 * groups_real[:, 0]
        imag = 1 - 2 * groups_real[:, 1]
        output = torch.complex(real, imag).to(complex_dtype) * math.sqrt(0.5)
    elif modulation == "16QAM":
        real = (1 - 2 * groups_real[:, 0]) * (2 - (1 - 2 * groups_real[:, 2]))
        imag = (1 - 2 * groups_real[:, 1]) * (2 - (1 - 2 * groups_real[:, 3]))
        output = torch.complex(real, imag).to(complex_dtype) * math.sqrt(0.1)
    elif modulation == "64QAM":
        real = (1 - 2 * groups_real[:, 0]) * (
            4 - (1 - 2 * groups_real[:, 2]) * (2 - (1 - 2 * groups_real[:, 4]))
        )
        imag = (1 - 2 * groups_real[:, 1]) * (
            4 - (1 - 2 * groups_real[:, 3]) * (2 - (1 - 2 * groups_real[:, 5]))
        )
        output = torch.complex(real, imag).to(complex_dtype) * math.sqrt(1 / 42)
    else:
        real = (1 - 2 * groups_real[:, 0]) * (
            8
            - (1 - 2 * groups_real[:, 2])
            * (4 - (1 - 2 * groups_real[:, 4]) * (2 - (1 - 2 * groups_real[:, 6])))
        )
        imag = (1 - 2 * groups_real[:, 1]) * (
            8
            - (1 - 2 * groups_real[:, 3])
            * (4 - (1 - 2 * groups_real[:, 5]) * (2 - (1 - 2 * groups_real[:, 7])))
        )
        output = torch.complex(real, imag).to(complex_dtype) * math.sqrt(1 / 170)
    return output.reshape(-1, 1)


__all__ = ["layer_map", "modulate", "qpsk_modulate"]

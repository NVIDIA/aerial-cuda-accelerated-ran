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

"""Torch-native 3GPP Gold sequence generation.

The public wrapper preserves LLS's NumPy return contract.  Tensor consumers
use :func:`build_Gold_sequence_torch` and keep the sequence on their selected
device.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal, overload

import numpy as np
import torch
from numpy.typing import NDArray

from aerial_lls.runtime.device_constants import device_resource
from aerial_lls.runtime.numerical_policy import resolve_device

_NC = 1600
_STATE_BITS = 31
_STATE_MASK = (1 << _STATE_BITS) - 1


@overload
def build_Gold_sequence(
    c_init: int,
    N: int,
    *,
    device: torch.device | str | None = None,
    as_tensor: Literal[False] = False,
) -> NDArray[np.uint8]: ...


@overload
def build_Gold_sequence(
    c_init: int,
    N: int,
    *,
    device: torch.device | str | None = None,
    as_tensor: Literal[True],
) -> torch.Tensor: ...


@overload
def build_Gold_sequence(
    c_init: int, N: int, *, device: torch.device | str | None = None, as_tensor: bool
) -> NDArray[np.uint8] | torch.Tensor: ...


def build_Gold_sequence(
    c_init: int,
    N: int,
    *,
    device: torch.device | str | None = None,
    as_tensor: bool = False,
) -> NDArray[np.uint8] | torch.Tensor:
    """Generate the Gold sequence while preserving the legacy default API."""

    result = build_Gold_sequence_torch(c_init, N, device=device)
    if as_tensor:
        return result
    return result.detach().cpu().numpy().copy()


def build_Gold_sequence_torch(
    c_init: int,
    N: int,
    *,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Return an ``N x 1`` uint8 Gold sequence on ``device``.

    LFSR coefficient masks are independent of ``c_init`` and are prepared once
    per sequence length on the host.  Runtime parity evaluation is vectorized
    with Torch integer operations and therefore does not use NumPy or SciPy.
    """

    length = int(N)
    if length < 0:
        raise ValueError("N must be non-negative")
    target = resolve_device(device)
    x1_coefficients, x2_coefficients = _device_coefficient_masks(length, str(target))
    x1 = _parity(x1_coefficients & 1)
    x2_state = int(c_init) & _STATE_MASK
    x2 = _parity(x2_coefficients & x2_state)
    return torch.bitwise_xor(x1, x2).to(torch.uint8).reshape(-1, 1)


@lru_cache(maxsize=64)
def _coefficient_masks(length: int) -> tuple[torch.Tensor, torch.Tensor]:
    total = _NC + int(length)
    x1 = [1 << index for index in range(_STATE_BITS)]
    x2 = x1.copy()
    for index in range(max(0, total - _STATE_BITS)):
        x1.append(x1[index] ^ x1[index + 3])
        x2.append(x2[index] ^ x2[index + 1] ^ x2[index + 2] ^ x2[index + 3])
    return (
        torch.tensor(x1[_NC:total], dtype=torch.int64),
        torch.tensor(x2[_NC:total], dtype=torch.int64),
    )


def _device_coefficient_masks(
    length: int, device_key: str
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (int(length), str(device_key))
    return device_resource(
        "gold:coefficient-masks",
        key,
        lambda: _build_device_coefficient_masks(*key),
        family="gold",
        kind="device-table",
        estimated_peak_bytes=2 * int(length) * 8,
    )


def _build_device_coefficient_masks(
    length: int, device_key: str
) -> tuple[torch.Tensor, torch.Tensor]:
    target = torch.device(device_key)
    x1, x2 = _coefficient_masks(length)
    return x1.to(target), x2.to(target)


def _parity(values: torch.Tensor) -> torch.Tensor:
    folded = values
    for shift in (32, 16, 8, 4, 2, 1):
        folded = torch.bitwise_xor(folded, torch.bitwise_right_shift(folded, shift))
    return torch.bitwise_and(folded, 1)


__all__ = ["build_Gold_sequence", "build_Gold_sequence_torch"]

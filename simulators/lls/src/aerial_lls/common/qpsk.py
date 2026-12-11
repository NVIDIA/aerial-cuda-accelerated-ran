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

"""Line-to-line translation of ``nr_matlab/shared/qpsk_modulate.m``."""

from __future__ import annotations

from typing import overload

import numpy as np
import torch
from numpy.typing import ArrayLike, NDArray


@overload
def qpsk_modulate(b: torch.Tensor, E: int) -> torch.Tensor: ...


@overload
def qpsk_modulate(b: ArrayLike, E: int) -> NDArray[np.complex128]: ...


def qpsk_modulate(
    b: torch.Tensor | ArrayLike, E: int
) -> torch.Tensor | NDArray[np.complex128]:
    E = int(E)
    tensor_path = isinstance(b, torch.Tensor)
    bits = (
        torch.as_tensor(b, dtype=torch.uint8, device=b.device).reshape(-1)[:E]
        if tensor_path
        else np.asarray(b, dtype=np.uint8).reshape(-1)[:E]
    )
    size = bits.numel() if tensor_path else bits.size
    if size != E or E % 2:
        raise ValueError("qpsk_modulate requires an even E-bit input")
    if tensor_path:
        real = 1 - 2 * bits[0::2].to(torch.int8)
        imag = 1 - 2 * bits[1::2].to(torch.int8)
        return torch.complex(real.to(torch.float64), imag.to(torch.float64)) / np.sqrt(
            2
        )
    real = 1 - 2 * bits[0::2].astype(np.int8)
    imag = 1 - 2 * bits[1::2].astype(np.int8)
    return ((real + 1j * imag) / np.sqrt(2)).astype(np.complex128)

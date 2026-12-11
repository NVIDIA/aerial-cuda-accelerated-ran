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

"""Device-resident LLR quantization, descrambling, and saturation helpers."""

from __future__ import annotations

from typing import Any

import torch

from aerial_lls.common.pxsch.descrambling import descramble_bits_torch
from aerial_lls.common.pxsch.soft_demapper import _quantize_fp_torch
from aerial_lls.runtime.numerical_policy import active_dtype_policy, resolve_device


def quantize_llr_torch(
    values: Any,
    fp_flag: int,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    target = (
        values.device
        if isinstance(values, torch.Tensor) and device is None
        else resolve_device(device)
    )
    selected_dtype = dtype or (
        values.dtype
        if isinstance(values, torch.Tensor) and values.is_floating_point()
        else active_dtype_policy().real
    )
    tensor = torch.as_tensor(values, dtype=selected_dtype, device=target)
    return _quantize_fp_torch(tensor, int(fp_flag))


def saturate_llr_torch(
    values: Any,
    limit: float = 10000.0,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    target = (
        values.device
        if isinstance(values, torch.Tensor) and device is None
        else resolve_device(device)
    )
    selected_dtype = dtype or (
        values.dtype
        if isinstance(values, torch.Tensor) and values.is_floating_point()
        else active_dtype_policy().real
    )
    return torch.as_tensor(values, dtype=selected_dtype, device=target).clamp(
        -limit, limit
    )


def descramble_quantize_saturate_torch(
    values: Any,
    N_id: int,
    n_rnti: int,
    fp_flag: int = 0,
    limit: float = 10000.0,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep the common demapper-to-de-rate LLR chain on one device."""

    sequence, descrambled = descramble_bits_torch(
        values, N_id, n_rnti, device=device, dtype=dtype
    )
    quantized = quantize_llr_torch(descrambled, fp_flag)
    return sequence, saturate_llr_torch(quantized, limit)


__all__ = [
    "descramble_quantize_saturate_torch",
    "quantize_llr_torch",
    "saturate_llr_torch",
]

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

"""Shared PxSCH LLR descrambling."""

from __future__ import annotations

from typing import Any

import torch

from aerial_lls.common.gold import build_Gold_sequence_torch
from aerial_lls.runtime.numerical_policy import resolve_device


def descramble_bits(LLRseq: Any, N_id: int, n_rnti: int):
    input_is_tensor = isinstance(LLRseq, torch.Tensor)
    scrseq, descrambled = descramble_bits_torch(LLRseq, N_id, n_rnti)
    if input_is_tensor:
        return scrseq, descrambled
    return (
        scrseq.detach().cpu().numpy().copy(),
        descrambled.detach().cpu().numpy().copy(),
    )


def descramble_bits_torch(
    llrs: Any,
    N_id: int,
    n_rnti: int,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    target = (
        llrs.device
        if isinstance(llrs, torch.Tensor) and device is None
        else resolve_device(device)
    )
    selected_dtype = dtype
    if selected_dtype is None:
        selected_dtype = (
            llrs.dtype
            if isinstance(llrs, torch.Tensor) and llrs.is_floating_point()
            else torch.float64
        )
    llr_tensor = torch.as_tensor(llrs, dtype=selected_dtype, device=target).reshape(
        -1, 1
    )
    c_init = int(n_rnti) * 2**15 + int(N_id)
    scrseq = build_Gold_sequence_torch(c_init, llr_tensor.numel(), device=target)
    signs = 1 - 2 * scrseq.to(selected_dtype)
    return scrseq, signs * llr_tensor


__all__ = ["descramble_bits", "descramble_bits_torch"]

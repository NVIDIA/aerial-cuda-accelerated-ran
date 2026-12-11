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

"""Shared PxSCH scrambling with a compatible host adapter."""

from __future__ import annotations

from typing import Any

import torch

from aerial_lls.common.gold import build_Gold_sequence_torch
from aerial_lls.runtime.numerical_policy import resolve_device


def scramble_bits(TbRateMatCbs: Any, N_id: int, n_rnti: int):
    input_is_tensor = isinstance(TbRateMatCbs, torch.Tensor)
    scrseq, scrambled = scramble_bits_torch(TbRateMatCbs, N_id, n_rnti)
    if input_is_tensor:
        return scrseq, scrambled
    return (
        scrseq.detach().cpu().numpy().copy(),
        scrambled.detach().cpu().numpy().copy(),
    )


def scramble_bits_torch(
    bits: Any,
    N_id: int,
    n_rnti: int,
    *,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    target = (
        bits.device
        if isinstance(bits, torch.Tensor) and device is None
        else resolve_device(device)
    )
    bit_tensor = torch.as_tensor(bits, dtype=torch.uint8, device=target).reshape(-1, 1)
    c_init = int(n_rnti) * 2**15 + int(N_id)
    scrseq = build_Gold_sequence_torch(c_init, bit_tensor.numel(), device=target)
    return scrseq, torch.bitwise_xor(bit_tensor, scrseq)


__all__ = ["scramble_bits", "scramble_bits_torch"]

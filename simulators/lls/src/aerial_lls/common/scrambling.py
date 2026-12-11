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

"""Shared Gold-sequence and payload-scrambling primitives."""

from __future__ import annotations

from typing import Any

import torch

from .gold import build_Gold_sequence, build_Gold_sequence_torch


def build_gold_sequence(
    c_init: int, length: int, device: torch.device | str
) -> torch.Tensor:
    return build_Gold_sequence_torch(c_init, length, device=device)


def scramble(bits: Any, identity: int, rnti: int) -> tuple[torch.Tensor, torch.Tensor]:
    values = torch.as_tensor(bits, dtype=torch.uint8).reshape(-1, 1)
    sequence = build_gold_sequence(
        int(rnti) * 2**15 + int(identity), values.numel(), values.device
    )
    return sequence, torch.bitwise_xor(values, sequence)


__all__ = [
    "build_Gold_sequence",
    "build_Gold_sequence_torch",
    "build_gold_sequence",
    "scramble",
]

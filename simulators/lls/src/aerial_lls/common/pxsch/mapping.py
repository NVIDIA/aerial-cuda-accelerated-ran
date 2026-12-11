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

"""Shared PxSCH layer mapping with MATLAB column-major ordering."""

from __future__ import annotations

from typing import Any

import torch

from aerial_lls.runtime.layout import flatten_fortran, reshape_fortran
from aerial_lls.runtime.numerical_policy import resolve_device


def layer_mapping_nr(TbScramCbs: Any, nl: int, qam: int):
    input_is_tensor = isinstance(TbScramCbs, torch.Tensor)
    result = layer_mapping_nr_torch(TbScramCbs, nl, qam)
    if input_is_tensor:
        return result
    return result.detach().cpu().numpy().copy()


def layer_mapping_nr_torch(
    values: Any,
    nl: int,
    qam: int,
    *,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    target = (
        values.device
        if isinstance(values, torch.Tensor) and device is None
        else resolve_device(device)
    )
    tensor = torch.as_tensor(values, device=target)
    flattened = flatten_fortran(tensor)
    divisor = int(qam) * int(nl)
    if divisor <= 0 or flattened.numel() % divisor:
        raise ValueError("layer mapping input is not divisible by qam * nl")
    mapped = reshape_fortran(
        flattened,
        (int(qam), int(nl), flattened.numel() // divisor),
    ).permute(0, 2, 1)
    return flatten_fortran(mapped).reshape(-1, 1)


__all__ = ["layer_mapping_nr", "layer_mapping_nr_torch"]

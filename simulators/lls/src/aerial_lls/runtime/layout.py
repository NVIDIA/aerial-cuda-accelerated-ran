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

"""MATLAB/NumPy Fortran-order layout helpers implemented with Torch ops."""

from __future__ import annotations

import math
from collections.abc import Iterable

import torch


def _shape_tuple(shape: Iterable[int] | torch.Size) -> tuple[int, ...]:
    result = tuple(int(size) for size in shape)
    if any(size < -1 for size in result) or sum(size == -1 for size in result) > 1:
        raise ValueError(f"invalid reshape dimensions: {result}")
    return result


def flatten_fortran(value: torch.Tensor) -> torch.Tensor:
    """Flatten a tensor with MATLAB/NumPy ``order='F'`` element ordering."""

    if value.ndim <= 1:
        return value.reshape(-1)
    axes = tuple(reversed(range(value.ndim)))
    return value.permute(axes).contiguous().reshape(-1)


def reshape_fortran(
    value: torch.Tensor,
    shape: Iterable[int] | torch.Size,
) -> torch.Tensor:
    """Reshape using MATLAB column-major traversal without NumPy conversion."""

    target = _shape_tuple(shape)
    if not target:
        if value.numel() != 1:
            raise ValueError("only a one-element tensor can be reshaped to a scalar")
        return value.reshape(())
    flat = flatten_fortran(value)
    if -1 not in target and math.prod(target) != flat.numel():
        raise ValueError(
            f"cannot reshape {flat.numel()} elements to Fortran-order shape {target}"
        )
    reversed_shape = tuple(reversed(target))
    arranged = flat.reshape(reversed_shape)
    axes = tuple(reversed(range(len(target))))
    return arranged.permute(axes)

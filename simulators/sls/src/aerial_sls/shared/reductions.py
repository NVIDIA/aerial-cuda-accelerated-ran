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

"""First-occurrence index reductions (first-tie ``max`` / ``min`` semantics).

``[~, i] = max(x)`` / ``min(x)`` returns the index of the **first** occurrence
of the extreme value. ``torch.argmax`` / ``torch.argmin`` do not guarantee
first-occurrence tie-breaking, so these helpers are used wherever the selected
index (not just the value) must be deterministic — the greedy scheduler's
candidate selection, the codebook PMI search, and the receiver's MCS
re-derivation. Centralized here so the tie-break rule is defined (and tested)
once.
"""

from __future__ import annotations

import torch

__all__ = ["argmax_first", "argmax_first_dim", "argmin_first"]


def argmax_first(x: torch.Tensor) -> int:
    """Index of the first maximum of ``x`` — ``[~, i] = max(x)``.

    Args:
        x: 1-D tensor.

    Returns:
        0-based index of the first element equal to ``x.max()``.
    """
    return int((x == x.max()).nonzero(as_tuple=True)[0][0])


def argmax_first_dim(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Batched first-occurrence ``argmax`` along ``dim`` — ``[~, i] = max``.

    Bit-identical to applying :func:`argmax_first` to every 1-D slice along
    ``dim`` (first index where the slice equals its maximum), but vectorized so
    the per-allocation codebook PMI search can be evaluated in one shot. Works by
    one-hot-marking the first maximum per slice (``cumsum == 1`` on the
    equal-to-max mask) and reading its position back with ``argmax``.

    Args:
        x: tensor with at least one element along ``dim``.
        dim: reduction axis (default last).

    Returns:
        Long tensor of first-maximum indices with ``dim`` removed.
    """
    is_max = x == x.max(dim=dim, keepdim=True).values
    first = is_max & (is_max.cumsum(dim=dim) == 1)
    return first.to(torch.long).argmax(dim=dim)


def argmin_first(x: torch.Tensor) -> int:
    """Index of the first minimum of ``x`` — ``[~, i] = min(x)``.

    Args:
        x: 1-D tensor.

    Returns:
        0-based index of the first element equal to ``x.min()``.
    """
    return int((x == x.min()).nonzero(as_tuple=True)[0][0])

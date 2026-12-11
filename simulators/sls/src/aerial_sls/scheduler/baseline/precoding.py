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

"""Share a joint RZF precoder within configured physical-frequency blocks."""

from itertools import pairwise

import torch

from ..precoding import rzf_precoder
from .config import PRECODING_SIZES_RBS


def prb_precoders(
    channel: torch.Tensor,
    regularization: float,
    *,
    precoding_size_rbs: int = 1,
    prb_start: int = 0,
) -> torch.Tensor:
    """Compute each block's RZF matrix and repeat it over its occupied PRBs.

    Blocks align to physical PRB 0 and are clipped to the supplied range.
    The central PRB of each intersection supplies its channel, choosing the
    upper central PRB for even widths; complex channel vectors are not averaged.

    Args:
        channel: Complex ``(..., PRB, port, layer)`` noise-normalized channels
            for a nonempty contiguous range with unchanged UE/layer membership.
        regularization: Positive finite dimensionless RZF trace multiplier.
        precoding_size_rbs: Maximum physical PRBs per precoder, one of
            ``1``, ``2``, ``4``, ``8`` or ``16``.
        prb_start: Nonnegative absolute index of the range's first physical PRB.

    Returns:
        Complex tensor with the channel's shape, dtype and device. Each PRB
        receives its block's matrix. Each nonzero precoder column has power
        ``1 / layer_count``; zero representative-channel columns remain zero.

    Raises:
        ValueError: The precoding size or regularization is unsupported.
    """
    if type(precoding_size_rbs) is not int or precoding_size_rbs not in PRECODING_SIZES_RBS:
        raise ValueError(f"precoding_size_rbs must be an integer in {PRECODING_SIZES_RBS}")
    if precoding_size_rbs == 1:
        return rzf_precoder(channel, regularization)

    count = channel.shape[-3]
    first_boundary = precoding_size_rbs - prb_start % precoding_size_rbs
    bounds = [0, *range(first_boundary, count, precoding_size_rbs), count]
    centers = []
    block_indices = []
    for block, (first, stop) in enumerate(pairwise(bounds)):
        centers.append(first + (stop - first) // 2)
        block_indices.extend([block] * (stop - first))
    centers = torch.tensor(centers, dtype=torch.long, device=channel.device)
    block_indices = torch.tensor(block_indices, dtype=torch.long, device=channel.device)
    precoder = rzf_precoder(channel.index_select(-3, centers), regularization)
    return precoder.index_select(-3, block_indices)

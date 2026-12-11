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

"""Rank-layout metadata and Frobenius normalization for M3 inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch

# ── Batch configuration ────────────────────────────────────────────────────


@dataclass
class BatchConfig:
    """Describes UE rank layout for a batch (uniform or mixed-rank)."""

    n_ue: int
    ranks: List[int]
    offsets: List[int]
    K: int

    @staticmethod
    def from_ranks(n_ue: int, ranks: List[int]) -> "BatchConfig":
        """Build a layout with cumulative stream offsets.

        Args:
            n_ue: UE count, expected to match the number of ranks.
            ranks: Streams per UE; the returned layout retains this list.

        Returns:
            A layout with prefix offsets and total stream count ``K``.
        """
        offsets = [0]
        for r in ranks:
            offsets.append(offsets[-1] + r)
        return BatchConfig(n_ue=n_ue, ranks=ranks, offsets=offsets, K=offsets[-1])


# ── Normalisation ───────────────────────────────────────────────────────────


def frobenius_normalize_c(H_c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize a complex tensor by its Frobenius norm."""
    fro = torch.sqrt((torch.abs(H_c) ** 2).sum(dim=(-2, -1), keepdim=True) + 1e-10)
    return H_c / fro, fro

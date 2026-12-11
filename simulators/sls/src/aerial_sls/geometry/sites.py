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

"""BS site placement in GPU3GPP center-first, ring-major order."""

from __future__ import annotations

import math

import torch

from ..runtime import RuntimeContext

__all__ = ["place_base_station_sites"]


def place_base_station_sites(
    num_tiers: int, isd: float, *, runtime: RuntimeContext | None = None
) -> torch.Tensor:
    """Site positions as a real ``(numSites, 2)`` tensor of ``[x, y]`` in meters.

    Site 0 is the center. Successive hexagonal rings are ordered by increasing
    polar angle, matching GPU3GPP for its supported 1-, 7-, and 19-site layouts.
    ``numSites = 1 + numTiers*(numTiers+1)/2*6``.

    Args:
        num_tiers: Nonnegative number of surrounding hexagonal rings.
        isd: Inter-site distance in meters.
        runtime: Precision selector; defaults to CPU float32. Placement stays on CPU.

    Returns:
        CPU tensor of shape ``(numSites, 2)`` containing x/y positions in meters.
    """
    runtime = runtime or RuntimeContext(device="cpu")
    sqrt3_2 = math.sqrt(3) / 2
    sites: list[tuple[int, float, float, float]] = []
    for q in range(-num_tiers, num_tiers + 1):
        for r in range(-num_tiers, num_tiers + 1):
            ring = max(abs(q), abs(r), abs(q + r))
            if ring > num_tiers:
                continue
            x = q * sqrt3_2 * isd
            y = (r + q / 2) * isd
            angle = math.atan2(y, x) % math.tau if ring else 0.0
            sites.append((ring, angle, x, y))

    sites.sort(key=lambda site: (site[0], site[1]))
    return torch.tensor([(x, y) for _, _, x, y in sites], dtype=runtime.real_dtype, device="cpu")

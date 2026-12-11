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

"""Distance / angle geometry helpers.

Distance/angle, wrap-around distance/angle, and azimuth/elevation unwrapping.
Positions are complex tensors (``x + 1j*y``).
"""

from __future__ import annotations

import math

import torch

__all__ = [
    "calculate_distance_and_angle",
    "calculate_distance_and_angle_wraparound",
    "unwrap_azim_angle_rad",
    "unwrap_elev_angle_rad",
]


def unwrap_azim_angle_rad(ang: torch.Tensor) -> torch.Tensor:
    """Wrap azimuth into (-pi, pi]: ``mod(ang+pi, 2pi) - pi``."""
    two_pi = 2 * math.pi
    return torch.remainder(ang + math.pi, two_pi) - math.pi


def unwrap_elev_angle_rad(ang: torch.Tensor) -> torch.Tensor:
    """Fold elevation into (-pi/2, pi/2) — reflects values past +/- pi/2."""
    half_pi = math.pi / 2
    out = torch.where(ang > half_pi, math.pi - ang, ang)
    return torch.where(ang < -half_pi, -math.pi - ang, out)


def calculate_distance_and_angle(
    pos_ue: torch.Tensor, pos_bs: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Distance and azimuth (the angle the BS "sees" the UE).

    ``dist = |posUe - posBs|``, ``angl = atan2(Im, Re)``. Broadcasts.
    """
    tmp = pos_ue - pos_bs
    return tmp.abs(), tmp.angle()


def calculate_distance_and_angle_wraparound(
    num_tiers: int,
    isd: float,
    cell_pos: torch.Tensor,
    ue_pos: torch.Tensor,
    wrap_around: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Wrap-around distance/angle from each site to each UE.

    For every (site, UE) pair, evaluate the seven hex wrap-around copies of the
    site and keep the closest. Returns ``dist`` / ``angl`` of shape
    ``(numSites, numUEs)`` (``dist(jj,ii)``). Fully vectorized.

    With ``wrap_around=False`` only the un-shifted copy is considered, i.e. plain
    Euclidean geometry on a finite layout. Backends that have no per-link
    wrap-around (gpu3gpp) can only be compared fairly against that.
    """
    delta_x = isd * math.sqrt(3) / 2
    delta_y = isd / 2
    if wrap_around:
        dx = torch.tensor(
            [
                0.0,
                num_tiers * delta_x,
                -num_tiers * delta_x,
                (num_tiers + 1) * delta_x,
                -(num_tiers + 1) * delta_x,
                (2 * num_tiers + 1) * delta_x,
                -(2 * num_tiers + 1) * delta_x,
            ],
            dtype=cell_pos.real.dtype,
            device=cell_pos.device,
        )
        dy = torch.tensor(
            [
                0.0,
                (3 * num_tiers + 2) * delta_y,
                -(3 * num_tiers + 2) * delta_y,
                -(3 * num_tiers + 1) * delta_y,
                (3 * num_tiers + 1) * delta_y,
                delta_y,
                -delta_y,
            ],
            dtype=cell_pos.real.dtype,
            device=cell_pos.device,
        )
    else:
        dx = dy = torch.zeros(1, dtype=cell_pos.real.dtype, device=cell_pos.device)
    offsets = torch.complex(dx, dy)  # (7,) wrapped, (1,) otherwise
    candidates = cell_pos.reshape(-1, 1) + offsets.reshape(1, -1)  # (numSites, 7)
    # diff[j, i, k] = uePos[i] - candidate[j, k]
    diff = ue_pos.reshape(1, -1, 1) - candidates.unsqueeze(1)  # (numSites, numUEs, 7)
    dists = diff.abs()
    idx = dists.argmin(dim=2)  # first min
    chosen = torch.gather(diff, 2, idx.unsqueeze(-1)).squeeze(-1)  # (numSites, numUEs)
    return chosen.abs(), chosen.angle()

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

"""UE placement.

Two parts:
  * :func:`compute_ue_geometry` — the **deterministic** post-processing (given
    UE positions/heights): wrap-around distances, azimuth relative to each
    cell's boresight, elevation, and the angle-array reshape into
    ``(numCells, numUEs)`` with rows ordered ``site + numSites*cellInSite``.
    This is validated exactly.
  * :func:`place_user_equipment` — the **RNG** drop: rejection-samples exactly
    ``numUEsCell`` UEs per cell within the hex sector and beyond
    ``minDistanceBsUe``, assigns indoor/outdoor and floor heights, then calls
    :func:`compute_ue_geometry`. The exact RNG stream is not reproducible across
    implementations (documented gap); the structural invariants are validated.

Cell ordering is column-major over ``(numSites, numCellsSite)``:
``cell = site + numSites*cellInSite``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from .distance import (
    calculate_distance_and_angle_wraparound,
    unwrap_azim_angle_rad,
    unwrap_elev_angle_rad,
)

if TYPE_CHECKING:
    from ..sim_params import SimParams

__all__ = ["UePlacement", "compute_ue_geometry", "place_user_equipment"]


@dataclass
class UePlacement:
    """Outputs of ``placeUserEquipment`` (struct-of-arrays)."""

    dist_bs_ue: torch.Tensor  # (numSites, numUEs)
    azimuth: torch.Tensor  # (numCells, numUEs) — anglBsUe.Azim
    elevation: torch.Tensor  # (numCells, numUEs) — anglBsUe.Elev
    is_ue_outdoor: torch.Tensor  # (numSites, numUEs) bool
    ue_position: torch.Tensor  # (numUEsCell, numCells) complex
    ue_position_zaxis: torch.Tensor  # (numSites, numUEs)


def compute_ue_geometry(
    num_tiers: int,
    isd: float,
    bs_position: torch.Tensor,
    ue_position: torch.Tensor,
    ue_height: torch.Tensor,
    site_height: float,
    boresight_deg: Sequence[float],
    num_cells_site: int,
    wrap_around: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic geometry: returns ``(dist_bs_ue, azimuth, elevation)``.

    ``bs_position`` is ``(numSites,)`` complex — the internal complex
    representation passed from :func:`place_user_equipment`.
    ``ue_position`` is ``(numUEsCell, numCells)`` complex; ``ue_height`` is the
    per-UE z height ``(numUEs,)`` (``uePositionZaxis`` before ``repmat``).
    """
    num_sites = bs_position.numel()
    n_bores = len(boresight_deg)
    # uePosition(:) is column-major: u = ue_in_cell + numUEsCell*cell.
    ue_flat = ue_position.transpose(0, 1).reshape(-1)

    dist_bs_ue, azim_az = calculate_distance_and_angle_wraparound(
        num_tiers, isd, bs_position, ue_flat, wrap_around
    )  # (numSites, numUEs)
    elev = torch.atan((site_height - ue_height.reshape(1, -1)) / dist_bs_ue)

    boresight = unwrap_azim_angle_rad(
        torch.deg2rad(
            torch.tensor(boresight_deg, dtype=bs_position.real.dtype, device=bs_position.device)
        )
    )  # (n_bores,)
    azim3 = azim_az.unsqueeze(-1) - boresight.reshape(1, 1, -1)  # (numSites, numUEs, n_bores)
    azim3 = unwrap_azim_angle_rad(azim3)
    # reshape(permute(.,[1 3 2]),[],numUEs): site varies fastest within a column.
    azim = azim3.permute(2, 0, 1).reshape(num_sites * n_bores, -1)
    elev = unwrap_elev_angle_rad(elev).repeat(num_cells_site, 1)
    return dist_bs_ue, azim, elev


def place_user_equipment(
    p: SimParams, bs_position: torch.Tensor, *, generator: torch.Generator | None = None
) -> UePlacement:
    """Drop exactly ``numUEsCell`` UEs per cell and compute their geometry.

    Seeded placement stays host-side for CPU/CUDA reproducibility.

    Args:
        p: Derived simulation parameters.
        bs_position: `(numSites, 2)` real tensor of `[x, y]` site coordinates
            in meters, as returned by `place_base_station_sites()`.
        generator: Optional seeded random-number generator.

    Returns:
        The dropped UE positions and derived link geometry.
    """
    return _place_user_equipment_cpu(
        p, bs_position.to(device="cpu", dtype=p.runtime.real_dtype), generator=generator
    )


def _place_user_equipment_cpu(
    p: SimParams, bs_position: torch.Tensor, *, generator: torch.Generator | None = None
) -> UePlacement:
    """Place UEs under a host-device context."""
    # Convert (N, 2) real → complex for internal 2-D arithmetic
    bs_cplx = torch.complex(bs_position[:, 0], bs_position[:, 1])
    inp = p
    num_tiers = inp.num_tiers
    wrap_around = bool(getattr(inp, "wrap_around", True))
    isd = p.isd
    num_sites = p.num_sites
    num_cells = p.num_cells
    num_cells_site = p.num_cells_site
    num_ues_cell = inp.num_ues_cell
    boresight_deg = p.antenna_bs.boresight_deg

    radius = isd / 3
    bores = torch.deg2rad(torch.tensor(boresight_deg, dtype=p.runtime.real_dtype, device="cpu"))
    pos_cell = bs_cplx.reshape(num_sites, 1) + radius * torch.polar(torch.ones_like(bores), bores)
    pos_cell_flat = pos_cell.transpose(0, 1).reshape(-1)  # column-major (numCells,)

    sqrt3 = math.sqrt(3)
    ue_position = torch.zeros(num_ues_cell, num_cells, dtype=pos_cell.dtype, device="cpu")
    for icell in range(num_cells):
        num_ue = 0
        while num_ue < num_ues_cell:
            re = (
                2
                * torch.rand(
                    num_ues_cell, generator=generator, dtype=p.runtime.real_dtype, device="cpu"
                )
                - 1
            )
            im = (
                2
                * torch.rand(
                    num_ues_cell, generator=generator, dtype=p.runtime.real_dtype, device="cpu"
                )
                - 1
            )
            ue_pos = radius * torch.complex(re, im)
            x_abs = ue_pos.real.abs()
            y_abs = ue_pos.imag.abs()
            in_hex = (x_abs < radius * sqrt3 / 2) & (y_abs < (-x_abs / sqrt3 + radius))
            ue_pos = ue_pos + pos_cell_flat[icell]
            ue_pos = ue_pos[in_hex]
            distc, _ = calculate_distance_and_angle_wraparound(
                num_tiers, isd, bs_cplx, ue_pos, wrap_around
            )
            far_enough = distc.amin(dim=0) > p.min_distance_bs_ue
            ue_pos = ue_pos[far_enough]
            n_new = int((ue_pos != 0).sum())
            pos_end = min(num_ue + n_new, num_ues_cell)
            n_take = pos_end - num_ue
            ue_position[num_ue:pos_end, icell] = ue_pos[:n_take]
            num_ue += n_new

    num_ues = num_ues_cell * num_cells
    is_ue_outdoor = (
        torch.rand(num_ues, generator=generator, dtype=p.runtime.real_dtype, device="cpu")
        < p.outdoor_ue_percentage / 100
    )
    ue_height = torch.full((num_ues,), p.ue_height_min, dtype=p.runtime.real_dtype, device="cpu")
    indoor = ~is_ue_outdoor
    n_indoor = int(indoor.sum())
    if n_indoor:
        # randi([4 8]) then randi(Nfl): floors in 1..Nfl, +3 m per floor above the first.
        n_floors_max = torch.randint(4, 9, (n_indoor,), generator=generator, device="cpu")
        floor = (
            torch.rand(n_indoor, generator=generator, dtype=p.runtime.real_dtype, device="cpu")
            * n_floors_max
        ).floor() + 1
        ue_height[indoor] = ue_height[indoor] + 3 * (floor - 1)

    dist_bs_ue, azimuth, elevation = compute_ue_geometry(
        num_tiers,
        isd,
        bs_cplx,
        ue_position,
        ue_height,
        p.site_height,
        boresight_deg,
        num_cells_site,
        wrap_around,
    )
    return UePlacement(
        dist_bs_ue=dist_bs_ue,
        azimuth=azimuth,
        elevation=elevation,
        is_ue_outdoor=is_ue_outdoor.reshape(1, -1).repeat(num_sites, 1),
        ue_position=ue_position,
        ue_position_zaxis=ue_height.reshape(1, -1).repeat(num_sites, 1),
    )

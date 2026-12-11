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

"""Offline structural tests for geometry.

BS site count, unwrap helpers, UE-drop structural invariants (exactly
numUEsCell per cell, inside the hex sector, beyond minDistance).
"""

from __future__ import annotations

import math

import torch

from _sim_params import sim_params
from aerial_sls.geometry import (
    calculate_distance_and_angle,
    place_base_station_sites,
    place_user_equipment,
    unwrap_azim_angle_rad,
    unwrap_elev_angle_rad,
)
from aerial_sls.geometry.distance import calculate_distance_and_angle_wraparound
from aerial_sls.shared.math import make_generator

P = sim_params(build_codebook=False, build_phy=False)
BS = place_base_station_sites(P.num_tiers, P.isd)


def test_bs_sites_use_gpu3gpp_center_first_ring_order() -> None:
    sqrt3_2 = math.sqrt(3) / 2
    expected = torch.tensor(
        [
            [0.0, 0.0],
            [sqrt3_2, 0.5],
            [0.0, 1.0],
            [-sqrt3_2, 0.5],
            [-sqrt3_2, -0.5],
            [0.0, -1.0],
            [sqrt3_2, -0.5],
            [math.sqrt(3), 0.0],
            [math.sqrt(3), 1.0],
            [sqrt3_2, 1.5],
            [0.0, 2.0],
            [-sqrt3_2, 1.5],
            [-math.sqrt(3), 1.0],
            [-math.sqrt(3), 0.0],
            [-math.sqrt(3), -1.0],
            [-sqrt3_2, -1.5],
            [0.0, -2.0],
            [sqrt3_2, -1.5],
            [math.sqrt(3), -1.0],
        ],
        dtype=torch.float32,
    )

    assert torch.allclose(place_base_station_sites(2, 1.0), expected, atol=1e-12)


def test_bs_site_order_is_stable_when_adding_tiers() -> None:
    tier0 = place_base_station_sites(0, _ISD)
    tier1 = place_base_station_sites(1, _ISD)
    tier2 = place_base_station_sites(2, _ISD)

    assert torch.equal(tier0, tier1[:1])
    assert torch.equal(tier1, tier2[:7])


def test_unwrap_azim_range() -> None:
    ang = torch.linspace(-10, 10, 401, dtype=torch.float32)
    out = unwrap_azim_angle_rad(ang)
    assert torch.all(out > -math.pi - 1e-12) and torch.all(out <= math.pi + 1e-12)
    # equivalence to a 2pi shift. atol reflects float32: the input spans |ang|~10,
    # so adding 2pi before the mod injects ~1e-6 (10*eps_f32) of round-off the
    # remainder cannot fully cancel (the f64 path agrees to ~1e-15).
    assert torch.allclose(unwrap_azim_angle_rad(ang + 2 * math.pi), out, atol=5e-6)


def test_unwrap_elev_reflection() -> None:
    ang = torch.tensor([0.0, 1.0, math.pi / 2 + 0.3, -math.pi / 2 - 0.4], dtype=torch.float32)
    out = unwrap_elev_angle_rad(ang)
    expected = torch.tensor(
        [0.0, 1.0, math.pi - (math.pi / 2 + 0.3), -math.pi - (-math.pi / 2 - 0.4)],
        dtype=torch.float32,
    )
    assert torch.allclose(out, expected, atol=1e-12)


def test_ue_drop_invariants() -> None:
    drop = place_user_equipment(P, BS, generator=make_generator(1000))
    assert tuple(drop.ue_position.shape) == (10, 21)
    assert bool((drop.ue_position != 0).all())  # every slot filled
    assert bool((drop.dist_bs_ue.amin(dim=0) > P.min_distance_bs_ue).all())
    assert tuple(drop.dist_bs_ue.shape) == (7, 210)
    assert tuple(drop.azimuth.shape) == (21, 210)
    assert tuple(drop.elevation.shape) == (21, 210)
    assert float(drop.ue_position_zaxis.min()) >= 1.5
    assert float(drop.ue_position_zaxis.max()) <= 22.5


def test_distance_and_angle_basic() -> None:
    pos_ue = torch.tensor([3 + 4j], dtype=torch.complex64)  # match the package dtype
    pos_bs = torch.tensor([0 + 0j], dtype=torch.complex64)
    dist, angl = calculate_distance_and_angle(pos_ue, pos_bs)
    assert torch.allclose(dist, torch.tensor([5.0], dtype=torch.float32))
    assert torch.allclose(angl, torch.tensor([math.atan2(4, 3)], dtype=torch.float32))


def test_distance_and_angle_broadcasts_and_is_symmetric_in_magnitude() -> None:
    """``|posUe - posBs|`` is symmetric; angle flips by pi when args swap."""
    ue = torch.tensor([1 + 1j, -2 + 0j, 0 - 3j], dtype=torch.complex128)
    bs = torch.tensor([0 + 0j], dtype=torch.complex128)
    d_ub, a_ub = calculate_distance_and_angle(ue, bs)
    d_bu, a_bu = calculate_distance_and_angle(bs, ue)
    assert torch.allclose(d_ub, d_bu)
    # swapping endpoints negates the vector -> angle differs by +/- pi.
    assert torch.allclose(
        unwrap_azim_angle_rad(a_ub - a_bu).abs(), torch.full_like(d_ub, math.pi), atol=1e-12
    )


# --------------------------------------------------------------------------- #
# wrap-around distance / angle identities
# --------------------------------------------------------------------------- #
_ISD = 200.0


def test_unwrap_azim_idempotent_and_in_range() -> None:
    ang = torch.linspace(-30, 30, 601, dtype=torch.float32)
    once = unwrap_azim_angle_rad(ang)
    twice = unwrap_azim_angle_rad(once)
    assert torch.allclose(once, twice, atol=1e-12)  # already wrapped
    assert torch.all(once > -math.pi - 1e-12) and torch.all(once <= math.pi + 1e-12)


def test_unwrap_elev_in_range_and_identity_inside() -> None:
    inside = torch.linspace(-math.pi / 2 + 1e-3, math.pi / 2 - 1e-3, 200, dtype=torch.float32)
    assert torch.allclose(unwrap_elev_angle_rad(inside), inside, atol=1e-12)


def test_wraparound_never_exceeds_direct_distance() -> None:
    """The 7 wrap-around copies include the direct copy (offset 0), so the
    chosen (minimum) distance is always <= the un-wrapped distance."""
    g = torch.Generator().manual_seed(5)
    sites = place_base_station_sites(1, _ISD)
    sites_cplx = torch.complex(sites[:, 0], sites[:, 1])
    ue = torch.complex(
        400.0 * (torch.rand(50, generator=g, dtype=torch.float32) - 0.5),
        400.0 * (torch.rand(50, generator=g, dtype=torch.float32) - 0.5),
    )
    d_wrap, a_wrap = calculate_distance_and_angle_wraparound(1, _ISD, sites_cplx, ue)
    d_direct = (ue.reshape(1, -1) - sites_cplx.reshape(-1, 1)).abs()
    assert tuple(d_wrap.shape) == (sites_cplx.numel(), ue.numel())
    assert bool((d_wrap <= d_direct + 1e-9).all())
    assert bool((d_wrap >= 0).all()) and bool(torch.isfinite(d_wrap).all())
    assert float(a_wrap.max()) <= math.pi + 1e-9 and float(a_wrap.min()) >= -math.pi - 1e-9


def test_wraparound_zero_distance_on_site_and_on_wrap_images() -> None:
    """A UE on a site (or on any of that site's 7 wrap-around images) is at
    distance 0; the offsets reproduce the macro-cell wrap lattice."""
    num_tiers = 1
    site = torch.tensor([0 + 0j], dtype=torch.complex64)  # match the package dtype
    delta_x = _ISD * math.sqrt(3) / 2
    delta_y = _ISD / 2
    images = [
        0 + 0j,
        complex(num_tiers * delta_x, (3 * num_tiers + 2) * delta_y),
        complex(-num_tiers * delta_x, -(3 * num_tiers + 2) * delta_y),
        complex((num_tiers + 1) * delta_x, -(3 * num_tiers + 1) * delta_y),
        complex(-(num_tiers + 1) * delta_x, (3 * num_tiers + 1) * delta_y),
        complex((2 * num_tiers + 1) * delta_x, delta_y),
        complex(-(2 * num_tiers + 1) * delta_x, -delta_y),
    ]
    ue = torch.tensor(images, dtype=torch.complex64)
    d_wrap, _ = calculate_distance_and_angle_wraparound(num_tiers, _ISD, site, ue)
    assert torch.allclose(
        d_wrap.reshape(-1), torch.zeros(len(images), dtype=torch.float32), atol=1e-9
    )


def test_wraparound_matches_direct_when_isd_is_huge() -> None:
    """With an enormous ISD the wrap copies are far away, so the closest copy is
    the direct one and wrap distance == direct distance."""
    huge = 1e9
    sites = torch.tensor([0 + 0j, 100 + 50j], dtype=torch.complex128)
    ue = torch.tensor([10 + 10j, -30 + 5j], dtype=torch.complex128)
    d_wrap, a_wrap = calculate_distance_and_angle_wraparound(1, huge, sites, ue)
    diff = ue.reshape(1, -1) - sites.reshape(-1, 1)
    assert torch.allclose(d_wrap, diff.abs(), atol=1e-6)
    assert torch.allclose(a_wrap, diff.angle(), atol=1e-9)


def test_wraparound_tier2_offsets_scale_up() -> None:
    """numTiers=2 pushes the wrap images further out than numTiers=1 (so a mid-
    range UE keeps its direct copy as the closest for the larger tiling)."""
    sites = torch.tensor([0 + 0j], dtype=torch.complex128)
    ue = torch.tensor([300 + 120j], dtype=torch.complex128)
    d1, _ = calculate_distance_and_angle_wraparound(1, _ISD, sites, ue)
    d2, _ = calculate_distance_and_angle_wraparound(2, _ISD, sites, ue)
    direct = (ue - sites).abs()
    # both are <= direct; the larger tiling cannot be closer than the smaller one
    # picks here (its images are strictly further from this UE).
    assert float(d1) <= float(direct) + 1e-9
    assert float(d2) <= float(direct) + 1e-9
    assert float(d2) >= float(d1) - 1e-9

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

"""Offline structural tests for UMa pathloss, LOS probability, and channel parameters.

Structural invariants (shapes, dtypes, pathloss formula sanity) and the O2I
state draws of TR 38.901 clause 7.4.3.1, as gpu3gppchan makes them.
"""

from __future__ import annotations

import math

import pytest
import torch

from aerial_sls.channel.native import pathloss
from aerial_sls.channel.native.pathloss import (
    PathlossShadowing,
    PropCondition,
    calculate_pathloss_shadowing_uma,
    pathloss_shadowing_core,
)
from aerial_sls.shared.rng import make_generator

REAL = torch.float32


def test_pathloss_shapes_and_ranges() -> None:
    g = torch.Generator().manual_seed(3)
    n_sites, n_ue = 7, 30
    dist2d = 50.0 + 400.0 * torch.rand(n_sites, n_ue, generator=g, dtype=REAL)
    outdoor = torch.rand(n_sites, n_ue, generator=g, dtype=REAL) < 0.2
    outdoor[1:] = outdoor[0]  # all sites share the same UE indoor/outdoor flag
    h = torch.full((n_sites, n_ue), 1.5, dtype=REAL)
    azim = torch.zeros(21, n_ue, dtype=REAL)
    elev = torch.zeros(21, n_ue, dtype=REAL)
    out = calculate_pathloss_shadowing_uma(
        dist2d, outdoor, h, azim, elev, 25.0, 3.5, 21, 20.0, 25.0, generator=g
    )
    assert out.path_loss.shape == (n_sites, n_ue)
    assert out.penetration_loss.shape == (n_sites, n_ue)
    assert bool((out.penetration_loss[outdoor] == 0).all())
    assert bool(torch.isfinite(out.path_loss).all())
    assert float(out.path_loss.min()) > 0
    assert out.prop_condition.seeds.shape == (21, n_ue)
    assert out.prop_condition.is_los.dtype == torch.bool
    # building depth is 0 for outdoor links, in [0,25] otherwise.
    assert bool((out.dist2d_in[outdoor] == 0).all())
    assert float(out.dist2d_in.max()) <= 25.0 + 1e-9


def _uniform_7x3_prop(seed: int, n_ue: int = 30) -> PropCondition:
    """Pathloss draws of a uniform 7-site, 21-cell layout under one drop seed."""
    n_sites, n_cells = 7, 21
    dist2d = torch.full((n_sites, n_ue), 200.0, dtype=REAL)
    outdoor = torch.ones(n_sites, n_ue, dtype=torch.bool)
    h = torch.full((n_sites, n_ue), 1.5, dtype=REAL)
    angles = torch.zeros(n_cells, n_ue, dtype=REAL)
    return calculate_pathloss_shadowing_uma(
        dist2d,
        outdoor,
        h,
        angles,
        angles,
        25.0,
        3.5,
        n_cells,
        20.0,
        25.0,
        generator=torch.Generator().manual_seed(seed),
    ).prop_condition


def test_link_seeds_are_fresh_for_every_drop() -> None:
    """Each drop draws new link seeds rather than reshuffling one fixed table."""

    first, second = (set(_uniform_7x3_prop(seed).seeds.reshape(-1).tolist()) for seed in (0, 1))
    assert len(first) == len(second) == 21 * 30
    assert first.isdisjoint(second)


def test_cpu_generators_see_only_the_low_32_bits_of_a_seed() -> None:
    """Why link seeds stay below 2**32: larger seeds alias smaller ones."""

    def draws(seed: int) -> torch.Tensor:
        return torch.rand(4, generator=make_generator(seed))

    assert torch.equal(draws(7), draws(7 + 2**32))
    assert not torch.equal(draws(7), draws(8))


def test_link_seeds_of_a_drop_are_distinct_cpu_streams() -> None:
    """Phase and SSP seeds are jointly distinct values below 2**32, so no two streams coincide."""

    prop = _uniform_7x3_prop(3)
    seeds = torch.cat([prop.seeds.reshape(-1), prop.ssp_seeds.reshape(-1)])
    assert seeds.dtype == torch.int64
    assert int(seeds.min()) >= 0 and int(seeds.max()) < 2**32
    assert seeds.unique().numel() == seeds.numel() == (21 + 7) * 30


def test_distinct_link_seeds_redraws_repeats(monkeypatch: pytest.MonkeyPatch) -> None:
    """With a seed space far too small, repeats are redrawn until every seed is unique."""

    monkeypatch.setattr(pathloss, "_LINK_SEED_SPACE", 64)
    first_draw = torch.randint(0, 64, (50,), generator=torch.Generator().manual_seed(4))
    assert first_draw.unique().numel() < 50, "the test needs repeats to redraw"

    seeds = pathloss._distinct_link_seeds(50, generator=torch.Generator().manual_seed(4))
    again = pathloss._distinct_link_seeds(50, generator=torch.Generator().manual_seed(4))
    assert torch.equal(seeds, again)
    assert seeds.unique().numel() == 50
    assert int(seeds.min()) >= 0 and int(seeds.max()) < 64
    first_index = {}
    for index, value in enumerate(first_draw.tolist()):
        first_index.setdefault(value, index)
    kept = torch.tensor(sorted(first_index.values()))
    assert torch.equal(seeds[kept], first_draw[kept]), "first occurrences keep their value"


def test_distinct_link_seeds_stay_on_cpu_under_an_ambient_default_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The seed draw stays on CPU even inside ``with torch.device(...)``, repeats included."""

    monkeypatch.setattr(pathloss, "_LINK_SEED_SPACE", 64)
    generator = torch.Generator().manual_seed(4)
    with torch.device("meta"):
        seeds = pathloss._distinct_link_seeds(50, generator=generator)
    assert seeds.device.type == "cpu"
    assert seeds.unique().numel() == 50


def test_each_ue_has_one_global_travel_direction() -> None:
    """TR 38.901 step 1f: one UT velocity, in global coordinates, for all of a UE's links."""

    n_sites, n_ue, n_cells = 7, 4000, 21
    dist2d = torch.full((n_sites, n_ue), 200.0, dtype=REAL)
    outdoor = torch.ones(n_sites, n_ue, dtype=torch.bool)
    h = torch.full((n_sites, n_ue), 1.5, dtype=REAL)
    angles = torch.zeros(n_cells, n_ue, dtype=REAL)
    prop = calculate_pathloss_shadowing_uma(
        dist2d, outdoor, h, angles, angles, 25.0, 3.5, n_cells, 20.0, 25.0,
        generator=torch.Generator().manual_seed(9),
    ).prop_condition  # fmt: skip
    assert torch.equal(prop.az_dot, prop.az_dot[:1].expand_as(prop.az_dot))
    # Isotropic in the horizontal plane: every quadrant of the circle is used.
    quadrant = torch.floor((prop.az_dot[0] + math.pi) / (math.pi / 2.0))
    assert torch.bincount(quadrant.long(), minlength=4).min() > 0.2 * n_ue


def test_core_adds_the_penetration_loss_to_the_los_and_nlos_pathloss() -> None:
    dist2d = torch.full((3, 4), 100.0, dtype=REAL)
    height = torch.full_like(dist2d, 1.5)
    los = torch.tensor(
        [[True, False, True, False], [False, True, False, True], [True, False, True, False]]
    )
    penetration = torch.tensor(
        [[0.0, 0.0, 21.0, 22.0], [0.0, 0.0, 23.0, 24.0], [0.0, 0.0, 25.0, 26.0]], dtype=REAL
    )
    path_loss = pathloss_shadowing_core(
        dist2d, height, 25.0, 3.5, los, torch.ones_like(dist2d), penetration
    )
    d3d = math.hypot(100.0, 25.0 - 1.5)
    los_loss = 28.0 + 22.0 * math.log10(d3d) + 20.0 * math.log10(3.5)
    nlos_loss = 13.54 + 39.08 * math.log10(d3d) + 20.0 * math.log10(3.5)
    expected = torch.where(los, los_loss, nlos_loss) + penetration
    torch.testing.assert_close(path_loss, expected, rtol=0, atol=2e-5)


def _all_indoor_run(
    fc_ghz: float, n_sites: int = 3, n_ue: int = 20000, seed: int = 7
) -> PathlossShadowing:
    """All-indoor run at a fixed geometry. Returns PathlossShadowing."""
    g = torch.Generator().manual_seed(seed)
    dist2d = torch.full((n_sites, n_ue), 100.0, dtype=torch.float64)
    outdoor = torch.zeros(n_sites, n_ue, dtype=torch.bool)
    h = torch.full((n_sites, n_ue), 1.5, dtype=torch.float64)
    angles = torch.zeros(n_sites, n_ue, dtype=torch.float64)
    return calculate_pathloss_shadowing_uma(
        dist2d, outdoor, h, angles, angles, 25.0, fc_ghz, n_sites, 20.0, 25.0, generator=g
    )


@pytest.mark.parametrize("fc_ghz", [3.5, 7.0])
def test_each_indoor_ue_has_one_indoor_distance(fc_ghz: float) -> None:
    """Clause 7.4.3.1: d_2D-in = 25 min(u1, u2) (mean 25/3 m), one per UE, as gpu3gpp draws it."""
    d_in = _all_indoor_run(fc_ghz).dist2d_in
    assert torch.equal(d_in, d_in[:1].expand_as(d_in))
    assert float(d_in.mean()) == pytest.approx(25.0 / 3.0, rel=0.02)
    assert float(d_in.min()) >= 0.0 and float(d_in.max()) <= 25.0


def test_sub6_penetration_is_table_7_4_3_3_with_a_link_specific_distance() -> None:
    """Below 6 GHz: 20 dB + 0.5 U(0, 25) m, drawn per link, with no sigma_P."""
    out = _all_indoor_run(3.5)
    loss = out.penetration_loss
    assert float(loss.min()) >= 20.0 and float(loss.max()) <= 32.5
    assert float(loss.mean()) == pytest.approx(26.25, abs=0.05)
    assert float(loss.std()) == pytest.approx(12.5 / math.sqrt(12.0), rel=0.02)
    # Link-specific: two sites see the same UE through different indoor distances.
    assert abs(float(torch.corrcoef(loss[:2])[0, 1])) < 0.03
    # Independent of the UE's own d_2D-in, which only sets d_2D-out.
    assert abs(float(torch.corrcoef(torch.stack([loss[0], out.dist2d_in[0]]))[0, 1])) < 0.03


def test_from_6_ghz_each_indoor_ue_is_in_one_low_or_high_loss_building() -> None:
    """From 6 GHz: per-UE building type, 0.5 d_2D-in and N(0, sigma_P^2) (Table 7.4.3-2)."""
    out = _all_indoor_run(7.0)
    loss = out.penetration_loss
    assert torch.equal(loss, loss[:1].expand_as(loss))
    wall = (loss[0] - 0.5 * out.dist2d_in[0]).double()
    # Equal mix of N(20, 4.4^2) and N(25, 6.5^2) for the 20 dB and 25 dB walls passed in.
    assert float(wall.mean()) == pytest.approx(22.5, abs=0.12)
    mix_std = math.sqrt(0.5 * (4.4**2 + 6.5**2) + 0.25 * 5.0**2)
    assert float(wall.std()) == pytest.approx(mix_std, rel=0.02)


@pytest.mark.parametrize("fc_ghz", [3.5, 5.999999, 6.0, 28.0])
def test_draw_stream(fc_ghz: float) -> None:
    """Replay the whole RNG stream by hand, so the draw count on each branch is pinned."""
    seed = 5
    n_sites, n_ue, n_cells = 2, 64, 6
    g = torch.Generator().manual_seed(seed)
    dist2d = torch.linspace(40.0, 900.0, n_sites * n_ue, dtype=REAL).reshape(n_sites, n_ue)
    # heights spanning the hE ladder (h >= 13 gives c_fun > 0 and n_vals >= 1)
    h = torch.linspace(1.5, 22.5, n_sites * n_ue, dtype=REAL).reshape(n_sites, n_ue)
    outdoor = torch.zeros(n_sites, n_ue, dtype=torch.bool)
    outdoor[:, ::3] = True
    azim = torch.zeros(n_cells, n_ue, dtype=REAL)
    out = calculate_pathloss_shadowing_uma(
        dist2d, outdoor, h, azim, azim, 25.0, fc_ghz, n_cells, 20.0, 25.0, generator=g
    )

    g2 = torch.Generator().manual_seed(seed)

    def rnd(*shape: int) -> torch.Tensor:
        return torch.rand(*shape, generator=g2, dtype=REAL)

    d_in = 25.0 * torch.minimum(rnd(1, n_ue), rnd(1, n_ue))
    assert torch.equal(out.dist2d_in, torch.where(outdoor, 0.0, d_in.expand(n_sites, n_ue)))
    if fc_ghz < 6.0:
        rnd(n_sites, n_ue)  # Table 7.4.3-3 link distances
    else:
        rnd(1, n_ue)  # building type
        torch.randn(1, n_ue, generator=g2, dtype=REAL)  # sigma_P
    rnd(n_sites, n_ue)  # is_los
    rnd(n_sites, n_ue)  # inds_1m
    rnd(n_sites, n_ue)  # hE ladder draw
    link_seeds = torch.randint(0, 2**32, ((n_cells + n_sites) * n_ue,), generator=g2)
    assert link_seeds.unique().numel() == link_seeds.numel(), "this seed needs no redraw"
    assert torch.equal(out.prop_condition.seeds, link_seeds[: n_cells * n_ue].view(n_cells, n_ue))
    assert torch.equal(
        out.prop_condition.ssp_seeds, link_seeds[n_cells * n_ue :].view(n_sites, n_ue)
    )
    az_dot = (math.pi * (2.0 * rnd(1, n_ue) - 1.0)).repeat(n_cells, 1)
    assert torch.equal(out.prop_condition.az_dot, az_dot)

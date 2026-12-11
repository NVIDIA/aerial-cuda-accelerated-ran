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

"""Determinism / reproducibility across the RNG-driven paths.

Seeded paths must be internally deterministic:
**same seed -> identical outputs, different seed -> different draws**. That is
what makes the rest of the offline suite stable. This pins it for the seeded
``torch.Generator`` paths the simulator threads through:

* ``core.make_generator`` itself,
* the per-link channel ``in_ph`` draw (``channel_generation_uma_accel``),
* the SSP delay/power/angle draws (``calculate_ssps_alternate_uma``) and the
  upstream correlated LSP draw (``calculate_lsps_uma_alternate``),
* the UE drop (``place_user_equipment``),
* the NFB Poisson arrivals (``ue_arrival``).
"""

from __future__ import annotations

import math
from typing import TypedDict

import torch

from _sim_params import sim_params
from aerial_sls.channel.native.generation import channel_generation_uma_accel
from aerial_sls.channel.native.lsp import LspAlternate, calculate_lsps_uma_alternate
from aerial_sls.channel.native.ssp import Ssp, calculate_ssps_alternate_uma
from aerial_sls.geometry import place_base_station_sites, place_user_equipment
from aerial_sls.shared.math import make_generator
from aerial_sls.traffic import ue_arrival

REAL = torch.float32

_UT_OR = torch.tensor([0.10, 0.20, 0.30], dtype=REAL)


class _Geometry(TypedDict):
    th_o: float
    nty: int
    ntz: int
    subarray_v: int
    spacingz: float
    downtilt_deg: float
    nry: int
    nrz: int


_GEOM: _Geometry = dict(
    th_o=0.0, nty=2, ntz=2, subarray_v=1, spacingz=0.5, downtilt_deg=6.0, nry=2, nrz=1
)


def _make_ssp(ncl: int, neff: int, nray: int, *, seed: int = 0) -> Ssp:
    g = torch.Generator().manual_seed(seed)
    tau = torch.sort(torch.rand(ncl, generator=g, dtype=REAL) * 300e-9).values.clone()
    tau[0] = 0.0
    tau = tau[[0, *range(ncl - neff + 1, ncl)]]  # the survivors of a pruned Ncl set
    aoa = (2 * torch.rand(neff, nray, generator=g, dtype=REAL) - 1) * math.pi
    aod = (2 * torch.rand(neff, nray, generator=g, dtype=REAL) - 1) * math.pi
    zoa = 0.3 + 2.5 * torch.rand(neff, nray, generator=g, dtype=REAL)
    zod = 0.3 + 2.5 * torch.rand(neff, nray, generator=g, dtype=REAL)
    pn = torch.rand(neff, generator=g, dtype=REAL) + 0.1
    pn = pn / pn.sum()
    xpr = 1.0 + 10.0 * torch.rand(neff, nray, generator=g, dtype=REAL)
    return Ssp(
        tau=tau,
        aod=aod,
        aoa=aoa,
        zod=zod,
        zoa=zoa,
        pn=pn,
        strongest=torch.topk(pn, 2).indices,
        xpr=xpr,
        c_angles=torch.zeros(neff, 4, dtype=REAL),
    )


def _gen_channel(seed: int) -> torch.Tensor:
    ssp = _make_ssp(5, 3, 20, seed=0)  # SSP fixed; only in_ph varies w/ seed
    h, _ = channel_generation_uma_accel(
        **_GEOM,
        ut_or=_UT_OR,
        k_factor=3.0,
        c_ds=4.0e-9,
        ssp=ssp,
        n_cl=3,
        m_r=20,
        pol=2,
        has_los=0,
        los_angles=torch.zeros(4, dtype=REAL),
        fc=3.5e9,
        fs=122.88e6,
        ue_speed_kmh=3.0,
        dot=0.4,
        islot=1,
        slot_duration=0.5e-3,
        num_of_samples_per_slot=1,
        switch_acceleration=False,
        generator=make_generator(seed),
    )
    return h


# --------------------------------------------------------------------------- #
# 1. the generator helper
# --------------------------------------------------------------------------- #
def test_make_generator_same_seed_identical_stream() -> None:
    a = torch.randn(1000, generator=make_generator(42), dtype=REAL)
    b = torch.randn(1000, generator=make_generator(42), dtype=REAL)
    assert torch.equal(a, b)


def test_make_generator_different_seed_differs() -> None:
    a = torch.randn(1000, generator=make_generator(42), dtype=REAL)
    c = torch.randn(1000, generator=make_generator(43), dtype=REAL)
    assert not torch.equal(a, c)


# --------------------------------------------------------------------------- #
# 2. channel generation (in_ph draw)
# --------------------------------------------------------------------------- #
def test_channel_generation_same_seed_identical() -> None:
    assert torch.equal(_gen_channel(7), _gen_channel(7))


def test_channel_generation_different_seed_differs() -> None:
    h0, h1 = _gen_channel(7), _gen_channel(8)
    assert h0.shape == h1.shape
    assert not torch.allclose(h0, h1)


# --------------------------------------------------------------------------- #
# 3. SSP + LSP draws (correlated normal + delay/power/angle)
# --------------------------------------------------------------------------- #
def _ssp_pipeline(seed: int) -> tuple[LspAlternate, Ssp]:
    g = make_generator(seed)
    ncl, nray, lsp = calculate_lsps_uma_alternate(
        3.5e9,
        150.0,
        25.0,
        1.5,
        indoor_flag=0,
        has_los=0,
        los_angles_rad=torch.zeros(4, dtype=REAL),
        generator=g,
    )
    ssp, neff = calculate_ssps_alternate_uma(ncl, nray, 0, 0, lsp, lsp.los_angles, generator=g)
    return lsp, ssp


def test_lsp_alternate_same_seed_identical() -> None:
    lsp_a, _ = _ssp_pipeline(11)
    lsp_b, _ = _ssp_pipeline(11)
    for field in ("sf", "ds", "asd", "asa", "zsd", "zsa"):
        assert math.isclose(getattr(lsp_a, field), getattr(lsp_b, field), rel_tol=0, abs_tol=0)
    assert torch.equal(lsp_a.ue_or, lsp_b.ue_or)


def test_lsp_alternate_different_seed_differs() -> None:
    lsp_a, _ = _ssp_pipeline(11)
    lsp_c, _ = _ssp_pipeline(12)
    # at least one large-scale parameter differs across seeds.
    assert any(
        not math.isclose(getattr(lsp_a, f), getattr(lsp_c, f), rel_tol=1e-12)
        for f in ("sf", "ds", "asd", "asa", "zsd", "zsa")
    )


def test_ssp_same_seed_identical() -> None:
    _, ssp_a = _ssp_pipeline(21)
    _, ssp_b = _ssp_pipeline(21)
    assert torch.equal(ssp_a.tau, ssp_b.tau)
    assert torch.equal(ssp_a.aod, ssp_b.aod)
    assert torch.equal(ssp_a.pn, ssp_b.pn)


def test_ssp_different_seed_differs() -> None:
    _, ssp_a = _ssp_pipeline(21)
    _, ssp_c = _ssp_pipeline(22)
    assert ssp_a.tau.shape != ssp_c.tau.shape or not torch.allclose(ssp_a.tau, ssp_c.tau)


# --------------------------------------------------------------------------- #
# 4. UE drop
# --------------------------------------------------------------------------- #
def test_ue_drop_same_seed_identical() -> None:
    p = sim_params(build_codebook=False, build_phy=False)
    bs = place_base_station_sites(p.num_tiers, p.isd)
    d1 = place_user_equipment(p, bs, generator=make_generator(1000))
    d2 = place_user_equipment(p, bs, generator=make_generator(1000))
    assert torch.equal(d1.ue_position, d2.ue_position)
    assert torch.equal(d1.dist_bs_ue, d2.dist_bs_ue)


def test_ue_drop_different_seed_differs() -> None:
    p = sim_params(build_codebook=False, build_phy=False)
    bs = place_base_station_sites(p.num_tiers, p.isd)
    d1 = place_user_equipment(p, bs, generator=make_generator(1000))
    d3 = place_user_equipment(p, bs, generator=make_generator(2025))
    assert not torch.equal(d1.ue_position, d3.ue_position)


# --------------------------------------------------------------------------- #
# 5. NFB arrivals
# --------------------------------------------------------------------------- #
def test_ue_arrival_same_seed_identical() -> None:
    p = sim_params(traffic_model=1, build_codebook=False, build_phy=False)
    q1 = ue_arrival(p, generator=make_generator(1000))
    q2 = ue_arrival(p, generator=make_generator(1000))
    assert q1 == q2


def test_ue_arrival_different_seed_differs() -> None:
    p = sim_params(traffic_model=1, build_codebook=False, build_phy=False)
    q1 = ue_arrival(p, generator=make_generator(1000))
    q3 = ue_arrival(p, generator=make_generator(777))
    assert q1 != q3

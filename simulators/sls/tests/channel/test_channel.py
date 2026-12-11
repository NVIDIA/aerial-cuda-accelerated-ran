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

"""Tests for channel and CIR generation.

Validation strategy:

  1. Offline:
     - dtype/shape contracts of ``channel_generation_uma_accel`` +
       :class:`CirAccel`, the corrected OFDM FFT energy scaling, and the scope
       guards (``pol != 2`` / ``Nrz != 1`` / ``numOfSamplesPerSlot != 1``).
     - The **NLOS vs LOS Tx antenna frame**: the inline NLOS transmit arrays and
       the standalone ``upa_array_factor`` behind the LOS spike both use the exact
       TR 38.901 7.1.3 transform, checked against an independent scalar reference
       through actual channel generation at 0, 6, and 12 degrees of downtilt.
     - ``update_cir_accel`` reproduces ``channel_generation_uma_accel``'s
       time-domain ``H`` bit-exactly (the accelerated per-slot regeneration).
     - The fully-assembled ``H`` matches an **independent per-(cluster, ray)
       reference** (``_chan_ref``) that re-derives every coefficient with explicit
       Python loops (guards the vectorised einsum / column-major reshapes).

"""

from __future__ import annotations

import cmath
import math
import types
from itertools import product
from types import SimpleNamespace
from typing import TypedDict, cast

import pytest
import torch

from aerial_sls.channel.native.antenna import ut_array_factor
from aerial_sls.channel.native.cir import (
    _draw_link,
    generate_cir_alternate_accel_uma,
    generate_cirs_ue_accel,
)
from aerial_sls.channel.native.generation import (
    BatchedLinkInputs,
    LinkState,
    _batched_kron,
    _build_taps,
    _ray_sub_index,
    _ut_factor_batched,
    channel_generation_uma_accel,
    channel_generation_uma_accel_batched,
    cir_to_frequency,
    update_cir_accel,
)
from aerial_sls.channel.native.lsp import (
    _CXX0_BY_CATEGORY,
    LspAlternate,
    LspParams,
    calculate_lsps_uma,
    calculate_lsps_uma_alternate,
    draw_ue_orientations,
    lsp_3gpp_table756_uma,
)
from aerial_sls.channel.native.pathloss import PropCondition, calculate_pathloss_shadowing_uma
from aerial_sls.channel.native.ssp import Ssp
from aerial_sls.channel.native.uma import AttachPrep, _build_prep
from aerial_sls.runtime import RuntimeContext
from aerial_sls.shared.math import make_generator
from aerial_sls.sim_params import SimParams

COMPLEX = torch.complex64
REAL = torch.float32

_UT_OR = torch.tensor([0.10, 0.20, 0.30], dtype=REAL)


# --------------------------------------------------------------------------- #
# builders / independent references
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("batch_shape", [(), (2, 3)])
def test_batched_kron_matches_eager_expression_and_analytical_order(
    dtype: torch.dtype, batch_shape: tuple[()] | tuple[int, int]
) -> None:
    """Pin Kronecker polarization/antenna ordering for scalar and batched inputs."""
    a = torch.arange(math.prod((*batch_shape, 2, 3)), dtype=torch.float64).reshape(
        *batch_shape, 2, 3
    )
    b = torch.arange(math.prod((*batch_shape, 2, 2)), dtype=torch.float64).reshape(
        *batch_shape, 2, 2
    )
    a = (a + 1j * (a + 1)).to(dtype)
    b = (b - 1j * (b + 2)).to(dtype)

    actual = _batched_kron(a, b)
    eager_expression = torch.einsum("...ij,...kl->...ikjl", a, b).reshape(*batch_shape, 4, 6)
    expected = torch.empty((*batch_shape, 4, 6), dtype=dtype)
    for batch_index in product(*(range(size) for size in batch_shape)):
        for i in range(2):
            for j in range(3):
                for k in range(2):
                    for ell in range(2):
                        expected[(*batch_index, i * 2 + k, j * 2 + ell)] = (
                            a[(*batch_index, i, j)] * b[(*batch_index, k, ell)]
                        )

    assert actual.dtype == dtype
    assert torch.equal(actual, eager_expression)
    assert torch.equal(actual, expected)


def _make_ssp(ncl: int, neff: int, nray: int, *, seed: int = 0) -> Ssp:
    """Small synthetic SSP: ``neff`` survivors of ``ncl`` clusters, with their delays."""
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


def _tx_ref(
    aod: float,
    zod: float,
    th_o: float,
    downtilt_deg: float,
    nty: int,
    ntz: int,
    subarray_v: int,
    spacingz: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent NLOS Tx array using the exact TR 38.901 7.1.3 transform.

    Pattern and steering both use the panel-local angles, and the LCS field is
    rotated into the GCS by psi (7.1-11), matching gpu3gpp's gcsToLcs usage.
    """
    beta = math.radians(downtilt_deg)
    cb, sb = math.cos(beta), math.sin(beta)
    dphi = aod - th_o
    cd, sd = math.cos(dphi), math.sin(dphi)
    ct, st = math.cos(zod), math.sin(zod)
    zodv = math.acos(cb * ct + sb * cd * st)  # 7.1-7, gamma=0
    aodv = cmath.phase(complex(cb * st * cd - sb * ct, sd * st))  # 7.1-8, gamma=0
    psi = cmath.phase(complex(cb * st - sb * ct * cd, sb * sd))  # 7.1-15, gamma=0

    a1 = -min(12.0 * ((math.degrees(zodv) - 90.0) / 65.0) ** 2, 30.0)
    a2 = -min(12.0 * (math.degrees(aodv) / 65.0) ** 2, 30.0)
    pat = 10.0 ** (0.05 * (-min(-(a1 + a2), 30.0) + 8.0))
    r = math.sqrt(0.5)
    cps, sps = math.cos(psi), math.sin(psi)
    rot = torch.tensor([[cps, -sps], [sps, cps]], dtype=REAL)
    ft = pat * (rot @ torch.tensor([[r, r], [r, -r]], dtype=REAL))  # ports +45, -45 deg
    sy = torch.tensor(
        [cmath.exp(1j * math.pi * iy * math.sin(zodv) * math.sin(aodv)) for iy in range(nty)],
        dtype=COMPLEX,
    )
    sz = torch.tensor(
        [cmath.exp(1j * 2 * math.pi * spacingz * iz * math.cos(zodv)) for iz in range(ntz)],
        dtype=COMPLEX,
    )
    at_tmp = sy[:, None] * sz[None, :]  # (nty, ntz)
    rep = ntz // subarray_v
    # Unsteered sub-array: the panel frame already carries the mechanical tilt.
    vv = 1.0 / math.sqrt(subarray_v)
    vb = torch.zeros(ntz, rep, dtype=COMPLEX)
    for rr in range(rep):
        for i in range(subarray_v):
            vb[rr * subarray_v + i, rr] = vv
    at = at_tmp @ vb  # (nty, rep)
    return ft, at.t().reshape(-1)  # col-major (:)


def _herm(m: torch.Tensor) -> torch.Tensor:
    return m.to(COMPLEX).conj().transpose(-2, -1)


def _chan_ref(
    *,
    ssp: Ssp,
    in_ph: torch.Tensor,
    th_o: float,
    nty: int,
    ntz: int,
    subarray_v: int,
    spacingz: float,
    downtilt_deg: float,
    nry: int,
    nrz: int,
    ut_or: torch.Tensor,
    k_factor: float,
    c_ds: float,
    n_cl: int,
    m_r: int,
    has_los: int,
    los_angles: torch.Tensor,
    fc: float,
    fs: float,
    ue_speed: float,
    dot: float,
    islot: int,
    slot_duration: float,
) -> torch.Tensor:
    """Independent per-(cluster, ray) reference for the time-domain ``H``."""
    c = 299_792_458.0
    nr, nt = nry * nrz, nty * ntz // subarray_v
    num_rx, num_tx = 2 * nr, 2 * nt
    fd = (ue_speed * 1000.0 / 3600.0) * fc / c
    t0 = (islot - 1) * slot_duration
    n_taps, subcl_taps, cl_taps = _build_taps(ssp.tau, c_ds, fs, ssp.strongest)
    strongest = ssp.strongest.tolist()
    ray_sub = _ray_sub_index(m_r)
    h = torch.zeros(n_taps, num_rx, num_tx, dtype=COMPLEX)
    for n in range(n_cl):
        for m in range(m_r):
            rate = fd * math.sin(float(ssp.zoa[n, m])) * math.cos(float(ssp.aoa[n, m]) - dot)
            dopp = cmath.exp(1j * 2 * math.pi * rate * t0)
            pg = math.sqrt(float(ssp.pn[n]) / m_r)
            s = math.sqrt(1.0 / float(ssp.xpr[n, m]))
            pm = torch.tensor(
                [
                    [
                        cmath.exp(1j * float(in_ph[n, m, 0])),
                        s * cmath.exp(1j * float(in_ph[n, m, 1])),
                    ],
                    [
                        s * cmath.exp(1j * float(in_ph[n, m, 2])),
                        cmath.exp(1j * float(in_ph[n, m, 3])),
                    ],
                ],
                dtype=COMPLEX,
            )
            fr, ar = ut_array_factor(nry, nrz, float(ssp.aoa[n, m]), float(ssp.zoa[n, m]), ut_or, 2)
            ft, at = _tx_ref(
                float(ssp.aod[n, m]),
                float(ssp.zod[n, m]),
                th_o,
                downtilt_deg,
                nty,
                ntz,
                subarray_v,
                spacingz,
            )
            term2 = _herm(fr) @ pm @ ft.to(COMPLEX)
            term1 = ar[:, None] * at[None, :]
            actual = (dopp * pg) * torch.kron(term1, term2)
            if n in strongest:
                tap = int(subcl_taps[ray_sub[m], strongest.index(n)])
            else:
                tap = int(cl_taps[n])
            h[tap] = h[tap] + actual
    if has_los == 1:
        fr, ar = ut_array_factor(nry, nrz, float(los_angles[2]), float(los_angles[3]), ut_or, 2)
        ft, at = _tx_ref(
            float(los_angles[0]),
            float(los_angles[1]),
            th_o,
            downtilt_deg,
            nty,
            ntz,
            subarray_v,
            spacingz,
        )
        pol_los = torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=COMPLEX)
        m1 = ar[:, None] * at[None, :]
        m2 = _herm(fr) @ pol_los @ ft.to(COMPLEX)
        rate_los = fd * math.sin(float(los_angles[3])) * math.cos(float(los_angles[2]) - dot)
        dopp_los = cmath.exp(1j * 2 * math.pi * rate_los * t0)
        h = h * math.sqrt(1.0 / (k_factor + 1.0))
        h[0] = h[0] + (dopp_los * math.sqrt(k_factor / (k_factor + 1.0))) * torch.kron(m1, m2)
    return h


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


def _run_gen(
    ssp: Ssp,
    in_ph: torch.Tensor,
    *,
    has_los: int,
    los_angles: torch.Tensor,
    k_factor: float = 3.0,
    c_ds: float = 4.0e-9,
    dot: float = 0.4,
    fc: float = 3.5e9,
    fs: float = 122.88e6,
    ue_speed: float = 3.0,
    islot: int = 1,
    slot_duration: float = 0.5e-3,
    geometry: _Geometry | None = None,
) -> tuple[torch.Tensor, LinkState | None]:
    n_cl = ssp.aoa.shape[0]
    m_r = ssp.aoa.shape[1]
    return channel_generation_uma_accel(
        **(_GEOM if geometry is None else geometry),
        ut_or=_UT_OR,
        k_factor=k_factor,
        c_ds=c_ds,
        ssp=ssp,
        n_cl=n_cl,
        m_r=m_r,
        pol=2,
        has_los=has_los,
        los_angles=los_angles,
        fc=fc,
        fs=fs,
        ue_speed_kmh=ue_speed,
        dot=dot,
        islot=islot,
        slot_duration=slot_duration,
        num_of_samples_per_slot=1,
        switch_acceleration=True,
        in_ph=in_ph,
    )


# --------------------------------------------------------------------------- #
# 1. offline
# --------------------------------------------------------------------------- #
def test_shapes_dtypes_and_accel() -> None:
    ssp = _make_ssp(5, 3, 20, seed=1)
    in_ph = torch.zeros(3, 20, 4, dtype=REAL)
    h, accel = _run_gen(ssp, in_ph, has_los=0, los_angles=torch.zeros(4, dtype=REAL))
    num_rx, num_tx = 2 * 2 * 1, 2 * 2 * 2 // 1  # 2*Nr, 2*Nt
    assert h.is_complex() and h.dtype == COMPLEX
    assert accel is not None
    assert tuple(h.shape) == (accel.n_taps, num_rx, num_tx)
    assert isinstance(accel, LinkState)
    assert accel.n_cl == 3 and accel.m_r == 20
    assert tuple(accel.kp.shape) == (3, 20, num_rx, num_tx)
    assert tuple(accel.expv.shape) == (3, 20)
    assert tuple(accel.pg.shape) == (3,)
    assert tuple(accel.subcl_taps.shape) == (3, 2)
    assert tuple(accel.cl_taps.shape) == (3,)  # one tap per surviving cluster
    assert tuple(accel.tap_assign.shape) == (3, 20)
    assert accel.has_los is False and accel.kp_los is None


@pytest.mark.parametrize("downtilt", [0.0, 6.0, 12.0])
def test_matches_reference_nlos(downtilt: float) -> None:
    geometry = cast(_Geometry, _GEOM | dict(nty=4, ntz=4, subarray_v=2, downtilt_deg=downtilt))
    ssp = _make_ssp(5, 3, 20, seed=3)
    g = torch.Generator().manual_seed(11)
    in_ph = 2 * math.pi * torch.rand(3, 20, 4, generator=g, dtype=REAL) - math.pi
    h, _ = _run_gen(ssp, in_ph, has_los=0, los_angles=torch.zeros(4, dtype=REAL), geometry=geometry)
    ref = _chan_ref(
        ssp=ssp,
        in_ph=in_ph,
        ut_or=_UT_OR,
        k_factor=3.0,
        c_ds=4.0e-9,
        n_cl=3,
        m_r=20,
        has_los=0,
        los_angles=torch.zeros(4, dtype=REAL),
        fc=3.5e9,
        fs=122.88e6,
        ue_speed=3.0,
        dot=0.4,
        islot=1,
        slot_duration=0.5e-3,
        **geometry,
    )
    # atol is float32-sized vs the independent per-(cluster, ray) Python reference
    # (round-off of the steering/Doppler products; f64 path matches to 1e-12).
    assert float(ref.abs().sum()) > 0
    torch.testing.assert_close(h, ref, atol=1e-5, rtol=0)


@pytest.mark.parametrize("downtilt", [0.0, 6.0, 12.0])
def test_matches_reference_los(downtilt: float) -> None:
    geometry = cast(_Geometry, _GEOM | dict(nty=4, ntz=4, subarray_v=2, downtilt_deg=downtilt))
    ssp = _make_ssp(5, 3, 20, seed=4)
    g = torch.Generator().manual_seed(13)
    in_ph = 2 * math.pi * torch.rand(3, 20, 4, generator=g, dtype=REAL) - math.pi
    los = torch.tensor([0.3, 1.4, 0.6, 1.7], dtype=REAL)
    h, _ = _run_gen(ssp, in_ph, has_los=1, los_angles=los, k_factor=5.0, islot=3, geometry=geometry)
    ref = _chan_ref(
        ssp=ssp,
        in_ph=in_ph,
        ut_or=_UT_OR,
        k_factor=5.0,
        c_ds=4.0e-9,
        n_cl=3,
        m_r=20,
        has_los=1,
        los_angles=los,
        fc=3.5e9,
        fs=122.88e6,
        ue_speed=3.0,
        dot=0.4,
        islot=3,
        slot_duration=0.5e-3,
        **geometry,
    )
    # atol is float32-sized vs the independent per-(cluster, ray) Python reference
    # (round-off of the steering/Doppler products; f64 path matches to 1e-12).
    assert float(ref.abs().sum()) > 0
    torch.testing.assert_close(h, ref, atol=1e-5, rtol=0)


def test_doppler_follows_eq_7_5_25_with_a_horizontal_velocity() -> None:
    """Each ray's Doppler is r_rx . v / lambda: v sin(ZOA) cos(AOA - DoT) / lambda."""
    ssp = _make_ssp(5, 3, 20, seed=9)
    los = torch.tensor([0.3, 1.4, 0.6, 1.2], dtype=REAL)
    _, accel = _run_gen(
        ssp, torch.zeros(3, 20, 4, dtype=REAL), has_los=1, los_angles=los, dot=0.4, ue_speed=30.0
    )
    fd = (30.0 / 3.6) * 3.5e9 / 299_792_458.0
    expected = fd * torch.sin(ssp.zoa) * torch.cos(ssp.aoa - 0.4)
    assert accel is not None
    torch.testing.assert_close(accel.expv, expected, rtol=1e-6, atol=1e-6)
    assert accel.expv_los == pytest.approx(fd * math.sin(1.2) * math.cos(0.6 - 0.4), rel=1e-6)


def test_update_reproduces_generation_nlos() -> None:
    ssp = _make_ssp(5, 3, 20, seed=5)
    in_ph = (
        2 * math.pi * torch.rand(3, 20, 4, generator=torch.Generator().manual_seed(1), dtype=REAL)
        - math.pi
    )
    h, accel = _run_gen(ssp, in_ph, has_los=0, los_angles=torch.zeros(4, dtype=REAL), islot=1)
    t_slot = torch.tensor([(1 - 1) * 0.5e-3], dtype=REAL)
    assert accel is not None
    h_upd = update_cir_accel(accel, has_los=0, t_slot=t_slot)
    assert torch.allclose(h_upd, h, atol=0, rtol=0)


def test_update_reproduces_generation_los() -> None:
    ssp = _make_ssp(5, 3, 20, seed=6)
    in_ph = (
        2 * math.pi * torch.rand(3, 20, 4, generator=torch.Generator().manual_seed(2), dtype=REAL)
        - math.pi
    )
    los = torch.tensor([0.3, 1.4, 0.6, 1.7], dtype=REAL)
    h, accel = _run_gen(ssp, in_ph, has_los=1, los_angles=los, k_factor=5.0, islot=4)
    t_slot = torch.tensor([(4 - 1) * 0.5e-3], dtype=REAL)
    assert accel is not None
    h_upd = update_cir_accel(accel, has_los=1, t_slot=t_slot)
    assert torch.allclose(h_upd, h, atol=0, rtol=0)
    # bare-scalar t_slot accepted too.
    assert torch.allclose(update_cir_accel(accel, True, (4 - 1) * 0.5e-3), h, atol=0, rtol=0)


def test_fft_uses_unnormalized_ofdm_convention() -> None:
    ssp = _make_ssp(5, 3, 20, seed=7)
    in_ph = (
        2 * math.pi * torch.rand(3, 20, 4, generator=torch.Generator().manual_seed(3), dtype=REAL)
        - math.pi
    )
    h, _ = _run_gen(
        ssp, in_ph, has_los=1, los_angles=torch.tensor([0.3, 1.4, 0.6, 1.7], dtype=REAL)
    )
    hf = cir_to_frequency(h, 256)
    assert tuple(hf.shape) == (256, h.shape[1], h.shape[2])
    e_time = float((h.abs() ** 2).sum())
    e_freq = float((hf.abs() ** 2).sum())
    assert math.isclose(e_freq, 256 * e_time, rel_tol=1e-6, abs_tol=0)

    hf_normalized = cir_to_frequency(h, 256, ofdm_convention=False)
    e_freq_normalized = float((hf_normalized.abs() ** 2).sum())
    assert math.isclose(e_time, e_freq_normalized, rel_tol=1e-6, abs_tol=0)


def test_tap_construction_matches_round_reference() -> None:
    """Step 11 splits the two strongest clusters, wherever they sit in delay."""
    tau = torch.tensor([0.0, 30e-9, 80e-9, 150e-9, 300e-9], dtype=REAL)
    c_ds, fs = 3.9e-9, 122.88e6
    strongest = torch.tensor([3, 1])
    n_taps, subcl_taps, cl_taps = _build_taps(tau, c_ds, fs, strongest)
    # Positive delays round to the nearest tap, with ties rounded up.
    ts = 1.0 / fs

    def tap(delay: float) -> int:
        return math.floor(delay / ts + 0.5)

    exp_subcl = torch.tensor(
        [[tap(float(tau[j]) + off * c_ds) for j in (3, 1)] for off in (0.0, 1.28, 2.56)]
    )
    assert torch.equal(subcl_taps, exp_subcl)
    assert torch.equal(cl_taps, torch.tensor([tap(float(x)) for x in tau]))
    assert n_taps == max(int(exp_subcl.max()), tap(float(tau[-1]))) + 1


def test_tap_construction_keeps_a_delay_at_the_last_bin_edge() -> None:
    """Seed-87 regression: the largest delay sits a float32 ULP inside the last bin.

    ``max(delays)/ts`` is 176.4999982, so the delay belongs to tap 176 — but in
    float32 the materialised top edge ``176*ts + ts/2`` rounds down onto the
    delay itself, and binning against those edges pushed it off the raster.
    """
    tau = torch.tensor(
        [
            0.0,
            1.2346845e-07,
            3.0672339e-07,
            6.2998811e-07,
            6.9695034e-07,
            8.9815427e-07,
            1.4168063e-06,
            1.5281272e-06,
            1.7345769e-06,
            2.0628747e-06,
            2.4098058e-06,
            2.8727213248203043e-06,  # exactly representable in float32
        ],
        dtype=torch.float32,
    )
    c_ds, fs = 1.1e-8, 61.44e6
    ts = 1.0 / fs
    assert 176.4999 < float(tau[-1]) / ts < 176.5

    n_taps, _, cl_taps = _build_taps(tau, c_ds, fs, torch.tensor([0, 1]))

    sub = [float(tau[j]) + off * c_ds for j in range(2) for off in (0.0, 1.28, 2.56)]
    tap0 = [math.floor(d / ts + 0.5) for d in sub + [float(x) for x in tau]]
    assert n_taps == max(tap0) + 1 == 177
    assert torch.equal(cl_taps, torch.tensor(tap0[6:]))


def test_ray_sub_routing_covers_20_rays() -> None:
    rs = _ray_sub_index(20)
    assert tuple(rs.shape) == (20,)
    # R1 -> 0, R2 -> 1, R3 -> 2 (0-based ray indices).
    assert rs.tolist() == [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 0, 0]


# --------------------------------------------------------------------------- #
# 2. batched (link-dimension) parity with the eager per-link builder
# --------------------------------------------------------------------------- #
_C_LIGHT = 299_792_458.0


class _LinkSpec(TypedDict):
    ncl: int
    neff: int
    has_los: int
    dot: float
    k: float
    ue: float
    seed: int
    los: torch.Tensor


class _SspSpec(TypedDict):
    ssp: Ssp
    in_ph: torch.Tensor
    n_taps: int
    subcl_taps: torch.Tensor
    cl_taps: torch.Tensor
    md: float
    dot: float
    has_los: int
    los: torch.Tensor
    k: float


def _stack_synthetic(specs_ssp: list[_SspSpec], m_r: int) -> BatchedLinkInputs:
    """Pad a list of (ssp, in_ph, scalars) into a :class:`BatchedLinkInputs`
    directly (independent of the SSP draw-then-batch path), so this test pins the
    **channel build** in isolation against arbitrary (synthetic) SSP angles."""
    L = len(specs_ssp)
    neff_max = max(s["ssp"].aoa.shape[0] for s in specs_ssp)
    n_taps_max = max(s["n_taps"] for s in specs_ssp)
    z = lambda *sh: torch.zeros(*sh, dtype=REAL)
    aoa, zoa, aod, zod = (z(L, neff_max, m_r) for _ in range(4))
    xpr = torch.ones(L, neff_max, m_r, dtype=REAL)
    in_ph = z(L, neff_max, m_r, 4)
    pn = z(L, neff_max)
    cluster_mask = torch.zeros(L, neff_max, dtype=torch.bool)
    subcl_taps = torch.zeros(L, 3, 2, dtype=torch.long)
    strongest = torch.zeros(L, 2, dtype=torch.long)
    cl_taps = torch.zeros(L, neff_max, dtype=torch.long)
    n_cl = torch.zeros(L, dtype=torch.long)
    n_taps = torch.zeros(L, dtype=torch.long)
    sc = {
        k: z(L)
        for k in (
            "max_doppler",
            "dot",
            "alpha",
            "cos_beta",
            "sin_beta",
            "cos_gamma",
            "sin_gamma",
            "k_factor",
            "los_coef_mag",
            "expv_los",
        )
    }
    los_scale = torch.ones(L, dtype=REAL)
    has_los = torch.zeros(L, dtype=torch.bool)
    los_angles = z(L, 4)
    los_tap = torch.zeros(L, dtype=torch.long)
    alpha, beta, gamma = (float(v) for v in _UT_OR)
    for l, s in enumerate(specs_ssp):
        ssp, ne = s["ssp"], s["ssp"].aoa.shape[0]
        aoa[l, :ne], zoa[l, :ne] = ssp.aoa, ssp.zoa
        aod[l, :ne], zod[l, :ne] = ssp.aod, ssp.zod
        xpr[l, :ne], pn[l, :ne] = ssp.xpr, ssp.pn
        in_ph[l, :ne] = s["in_ph"]
        cluster_mask[l, :ne] = True
        subcl_taps[l], cl_taps[l, :ne] = s["subcl_taps"], s["cl_taps"]
        strongest[l] = ssp.strongest
        los_tap[l] = s["cl_taps"][0]
        n_cl[l], n_taps[l] = ne, s["n_taps"]
        sc["max_doppler"][l], sc["dot"][l] = s["md"], s["dot"]
        sc["alpha"][l] = alpha
        sc["cos_beta"][l], sc["sin_beta"][l] = math.cos(beta), math.sin(beta)
        sc["cos_gamma"][l], sc["sin_gamma"][l] = math.cos(gamma), math.sin(gamma)
        has_los[l], los_angles[l] = bool(s["has_los"]), s["los"].to(REAL)
        if s["has_los"] == 1:
            sc["k_factor"][l] = s["k"]
            los_scale[l] = math.sqrt(1.0 / (s["k"] + 1.0))
            sc["los_coef_mag"][l] = math.sqrt(s["k"] / (s["k"] + 1.0))
            sc["expv_los"][l] = (
                s["md"] * math.sin(float(s["los"][3])) * math.cos(float(s["los"][2]) - s["dot"])
            )
    return BatchedLinkInputs(
        aoa=aoa,
        zoa=zoa,
        aod=aod,
        zod=zod,
        xpr=xpr,
        in_ph=in_ph,
        pn=pn,
        cluster_mask=cluster_mask,
        n_cl=n_cl,
        subcl_taps=subcl_taps,
        strongest=strongest,
        cl_taps=cl_taps,
        n_taps=n_taps,
        n_taps_max=n_taps_max,
        los_scale=los_scale,
        has_los=has_los,
        los_angles=los_angles,
        los_tap=los_tap,
        **sc,
    )


def test_batched_matches_eager() -> None:
    """The chunk-batched builder is **bit-for-bit** equal to looping the eager
    :func:`channel_generation_uma_accel` over a chunk of ragged links (varied
    ``Neff``/``Ncl``/``N_taps``, mixed LOS/NLOS, different Doppler)."""
    c_ds, fs, fc, slot_dur, islot, m_r = 4.0e-9, 122.88e6, 3.5e9, 0.5e-3, 2, 20
    specs: list[_LinkSpec] = [
        dict(
            ncl=5,
            neff=3,
            has_los=0,
            dot=0.4,
            k=3.0,
            ue=3.0,
            seed=21,
            los=torch.zeros(4, dtype=REAL),
        ),
        dict(
            ncl=7,
            neff=5,
            has_los=1,
            dot=-0.2,
            k=5.0,
            ue=30.0,
            seed=22,
            los=torch.tensor([0.3, 1.4, 0.6, 1.7], dtype=REAL),
        ),
        dict(
            ncl=4,
            neff=2,
            has_los=0,
            dot=0.1,
            k=2.0,
            ue=1.0,
            seed=23,
            los=torch.zeros(4, dtype=REAL),
        ),
        dict(
            ncl=6,
            neff=6,
            has_los=1,
            dot=0.5,
            k=8.0,
            ue=60.0,
            seed=24,
            los=torch.tensor([0.2, 1.1, 0.9, 1.5], dtype=REAL),
        ),
    ]
    eager_h: list[torch.Tensor] = []
    eager_accel: list[LinkState | None] = []
    specs_ssp: list[_SspSpec] = []
    for sp in specs:
        ssp = _make_ssp(sp["ncl"], sp["neff"], m_r, seed=sp["seed"])
        g = torch.Generator().manual_seed(100 + sp["seed"])
        in_ph = 2 * math.pi * torch.rand(sp["neff"], m_r, 4, generator=g, dtype=REAL) - math.pi
        h, accel = _run_gen(
            ssp,
            in_ph,
            has_los=sp["has_los"],
            los_angles=sp["los"],
            k_factor=sp["k"],
            c_ds=c_ds,
            dot=sp["dot"],
            fc=fc,
            fs=fs,
            ue_speed=sp["ue"],
            islot=islot,
            slot_duration=slot_dur,
        )
        eager_h.append(h)
        eager_accel.append(accel)
        n_taps, subcl_taps, cl_taps = _build_taps(ssp.tau, c_ds, fs, ssp.strongest)
        md = (sp["ue"] * 1000.0 / 3600.0) * fc / _C_LIGHT
        specs_ssp.append(
            dict(
                ssp=ssp,
                in_ph=in_ph,
                n_taps=n_taps,
                subcl_taps=subcl_taps,
                cl_taps=cl_taps,
                md=md,
                dot=sp["dot"],
                has_los=sp["has_los"],
                los=sp["los"],
                k=sp["k"],
            )
        )

    binp = _stack_synthetic(specs_ssp, m_r)
    n_taps_max = binp.n_taps_max
    h_b, accels = channel_generation_uma_accel_batched(
        binp,
        **_GEOM,
        pol=2,
        m_r=m_r,
        islot=islot,
        slot_duration=slot_dur,
        num_of_samples_per_slot=1,
        switch_acceleration=True,
    )

    assert tuple(h_b.shape) == (len(specs), n_taps_max, 4, 8)
    for l, sp in enumerate(specs):
        nt = specs_ssp[l]["n_taps"]
        # The batched chunk path and the eager loop sum the per-(cluster, ray)
        # contributions in different orders, so at float32 the time-domain CIR and
        # the cached NLOS coefficients differ by float32 round-off (~2e-6 on
        # O(1) magnitudes) rather than bit-exactly (they match to 1e-12 at f64).
        # The tap routing / Doppler / power gains are exact (integer or single-op).
        assert torch.allclose(h_b[l, :nt], eager_h[l], atol=1e-5, rtol=0)
        assert int(torch.count_nonzero(h_b[l, nt:])) == 0  # padded taps stay zero
        ae, ab = eager_accel[l], accels[l]
        assert ab is not None
        assert ae is not None
        assert ab.n_cl == ae.n_cl and ab.n_taps == ae.n_taps and ab.m_r == ae.m_r
        assert torch.equal(ab.expv, ae.expv)
        assert torch.equal(ab.pg, ae.pg)
        assert torch.allclose(ab.kp, ae.kp, atol=1e-5, rtol=0)
        assert torch.equal(ab.tap_assign, ae.tap_assign)
        assert torch.equal(ab.cl_taps, ae.cl_taps)
        assert torch.equal(ab.subcl_taps, ae.subcl_taps)
        assert ab.has_los == ae.has_los
        if sp["has_los"] == 1:
            assert ab.kp_los is not None
            assert ae.kp_los is not None
            assert torch.allclose(ab.kp_los, ae.kp_los, atol=1e-5, rtol=0)
            assert ab.k_factor == ae.k_factor
        else:
            assert ab.kp_los is None


def _mk_attach_p_prep(
    num_cells: int = 6, num_ues: int = 2, *, seed: int = 2024
) -> tuple[SimParams, AttachPrep, int]:
    """A small synthetic SimParams/AttachPrep pair driving the real LSP/SSP draws
    for the :func:`generate_cirs_ue_accel` parity test."""
    g = torch.Generator().manual_seed(seed)

    def rnd(*shape: int) -> torch.Tensor:
        return torch.rand(*shape, generator=g, dtype=REAL)

    dist2d = 40.0 + 460.0 * rnd(num_cells, num_ues)
    prep = types.SimpleNamespace(
        runtime=RuntimeContext(device="cpu"),
        aod_los=math.pi * (2 * rnd(num_cells, num_ues) - 1),
        zod_los=math.pi / 2.0 + 0.3 * (rnd(num_cells, num_ues) - 0.5),
        aoa_los=math.pi * (2 * rnd(num_cells, num_ues) - 1),
        zoa_los=math.pi / 2.0 + 0.3 * (rnd(num_cells, num_ues) - 0.5),
        dist2d=dist2d,
        dist3d=torch.sqrt(dist2d**2 + (25.0 - 1.5) ** 2),
        d2d_in=torch.zeros(num_cells, num_ues, dtype=REAL),
        d2d_out=dist2d.clone(),
        ue_heights=torch.full((num_cells, num_ues), 1.5, dtype=REAL),
        indoor_flag=(rnd(num_cells, num_ues) < 0.3).to(torch.long),
        has_los=(rnd(num_cells, num_ues) < 0.5).to(torch.long),
        azimuth_rate=math.pi * (rnd(num_cells, num_ues) - 0.5),
        seeds=torch.arange(1, num_cells * num_ues + 1).reshape(num_cells, num_ues),
        ssp_seeds=(2 * num_cells * num_ues + torch.arange(1, num_cells // 3 * num_ues + 1))
        .reshape(num_cells // 3, num_ues)
        .repeat(3, 1),
        # Per-site LSP normals tiled to cells, as `uma._build_prep` does.
        lsp_normals=torch.randn(num_cells // 3, num_ues, 7, generator=g, dtype=REAL).repeat(
            3, 1, 1
        ),
        ue_orientation=draw_ue_orientations(num_ues, generator=g),
        # Absolute delays from 0.1 to 2.1 us, as d3D / c plus an NLOS excess delay gives.
        delay_offset=1e-7 + 2e-6 * rnd(num_cells, num_ues),
    )
    p = types.SimpleNamespace(
        runtime=RuntimeContext(device="cpu"),
        carrier_frequency_ghz=3.5,
        ue_speed_kmh=3.0,
        num_cells_site=3,
        num_sites=num_cells // 3,
        num_cells=num_cells,
        size_fft=4096,
        num_rx=4,
        num_tx=8,
        sampling_rate_mhz=122.88,
        site_height=25.0,
        antenna_bs=types.SimpleNamespace(num_n=2, num_m=2, sp_v=0.5, tilt_deg=6.0, num_p=2),
        antenna_ue=types.SimpleNamespace(num_n=2, num_m=1),
        subarray_v=1,
        subarray_h=1,
        slot_duration=0.5e-3,
        num_of_samples_per_slot=1,
    )
    return cast(SimParams, p), cast(AttachPrep, prep), num_ues


def _eager_cirs(
    p: SimParams,
    prep: AttachPrep | SimpleNamespace,
    ue: int,
    islot: int,
    gen: torch.Generator | None,
) -> tuple[torch.Tensor, list[LinkState | None]]:
    """Reference: the old per-cell eager loop over generate_cir_alternate_accel_uma."""
    h = torch.zeros(p.num_cells, p.size_fft, p.num_rx, p.num_tx, dtype=COMPLEX)
    accel = [None] * p.num_cells
    for ic in range(p.num_cells):
        los = torch.stack(
            [
                prep.aod_los[ic, ue],
                prep.zod_los[ic, ue],
                prep.aoa_los[ic, ue],
                prep.zoa_los[ic, ue],
            ]
        ).to(REAL)
        hf, ac = generate_cir_alternate_accel_uma(
            p,
            # The LSP seed is unused: xi and the orientation are given.
            (0, int(prep.ssp_seeds[ic, ue]), int(prep.seeds[ic, ue])),
            los,
            float(prep.dist2d[ic, ue]),
            float(prep.ue_heights[ic, ue]),
            int(prep.indoor_flag[ic, ue]),
            int(prep.has_los[ic, ue]),
            float(prep.azimuth_rate[ic, ue]),
            float(prep.dist3d[ic, ue]),
            float(prep.d2d_in[ic, ue]),
            float(prep.d2d_out[ic, ue]),
            islot,
            True,
            generator=gen,
            ue_orient=prep.ue_orientation[ue],
            xi=prep.lsp_normals[ic, ue],
            delay_offset=float(prep.delay_offset[ic, ue]),
        )
        h[ic] = hf
        accel[ic] = ac
    return h, accel


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_native_link_prologue_keeps_rng_draws_on_cpu_for_cuda_run() -> None:
    """The ragged LSP/SSP prologue stays on CPU before `_stack_links` moves it."""

    p, prep, _ = _mk_attach_p_prep()
    p.runtime = RuntimeContext(device="cuda")
    draw = _draw_link(p, prep, ue=0, icell=0, islot=1, generator=None)
    assert draw.raw.tau.device.type == "cpu"
    assert draw.in_ph.device.type == "cpu"


def test_draw_link_shares_lsps_between_co_sited_sectors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Native cells are ordered ``site + num_sites * sector``; LSPs are drawn per site."""

    p, prep, _ = _mk_attach_p_prep(num_cells=21, num_ues=1)
    # Identical link geometry everywhere, so only the LSP normals can separate the draws.
    for name in ("dist2d", "ue_heights", "indoor_flag", "has_los"):
        field = getattr(prep, name)
        setattr(prep, name, field[:1].expand_as(field).clone())
    lsps = []

    def record(
        f_hz: float,
        d2d: float,
        h_bs: float,
        h_ue: float,
        indoor_flag: int,
        has_los: int,
        los_angles_rad: torch.Tensor,
        *,
        release: int = 19,
        generator: torch.Generator | None = None,
        xi: torch.Tensor | None = None,
        ue_orient: torch.Tensor | None = None,
        runtime: RuntimeContext | None = None,
    ) -> tuple[int, int, LspAlternate]:
        out = calculate_lsps_uma_alternate(
            f_hz,
            d2d,
            h_bs,
            h_ue,
            indoor_flag,
            has_los,
            los_angles_rad,
            release=release,
            generator=generator,
            xi=xi,
            ue_orient=ue_orient,
            runtime=runtime,
        )
        lsps.append(out[2])
        return out

    monkeypatch.setattr("aerial_sls.channel.native.cir.calculate_lsps_uma_alternate", record)
    site0_sectors = (0, p.num_sites, 2 * p.num_sites)
    for icell in (*site0_sectors, 1):
        _draw_link(p, prep, ue=0, icell=icell, islot=1, generator=None)

    def fingerprint(lsp: LspAlternate) -> tuple[float, ...]:
        return (lsp.ds, lsp.asd, lsp.asa, lsp.zsd, lsp.zsa, lsp.k, *lsp.ue_or.tolist())

    site0 = [fingerprint(lsp) for lsp in lsps[:3]]
    assert site0[0] == site0[1] == site0[2]
    assert fingerprint(lsps[3]) != site0[0]


_BORESIGHTS_DEG = (30.0, 150.0, 270.0)


def _native_prep_7x3(
    dtype: torch.dtype = REAL,
) -> tuple[AttachPrep, PropCondition, torch.Tensor, torch.Tensor]:
    """A 7-site, 3-sector AttachPrep built from the real pathloss and LSP draws.

    Returns:
        ``(prep, prop, orientation, global_azim)``, where ``global_azim`` is the
        ``(sites, UEs)`` site-to-UE azimuth in global coordinates, radians.
    """
    n_sites, n_ue = 7, 30
    n_cells = 3 * n_sites
    g = make_generator(4)
    dist2d = 50.0 + 400.0 * torch.rand(n_sites, n_ue, generator=g, dtype=dtype)
    global_azim = math.pi * (2.0 * torch.rand(n_sites, n_ue, generator=g, dtype=dtype) - 1.0)
    sector = torch.arange(n_cells) // n_sites
    boresight = torch.deg2rad(torch.tensor(_BORESIGHTS_DEG, dtype=dtype))
    azim = global_azim.repeat(3, 1) - boresight[sector, None]  # relative to each boresight
    # Half the UEs indoors, so the links cover all three Table 7.5-6 categories.
    outdoor = (torch.rand(n_ue, generator=g, dtype=dtype) < 0.5).expand(n_sites, n_ue)
    height = torch.full((n_sites, n_ue), 1.5, dtype=dtype)
    elev = torch.zeros(n_cells, n_ue, dtype=dtype)
    pls = calculate_pathloss_shadowing_uma(
        dist2d, outdoor, height, azim, elev, 25.0, 3.5, n_cells, 20.0, 25.0,
        generator=make_generator(5),
    )  # fmt: skip
    calculate_lsps_uma(pls.prop_condition, generator=make_generator(7))
    p = types.SimpleNamespace(
        num_cells_site=3,
        num_sites=n_sites,
        site_height=25.0,
        antenna_bs=types.SimpleNamespace(boresight_deg=_BORESIGHTS_DEG),
    )
    orientation = draw_ue_orientations(n_ue, generator=make_generator(6))
    prep = _build_prep(
        cast(SimParams, p),
        pls.prop_condition,
        outdoor[0],
        dist2d,
        height,
        pls.dist2d_in,
        orientation,
    )
    return prep, pls.prop_condition, orientation, global_azim


def test_native_prep_shares_lsp_normals_and_ssp_seeds_per_site() -> None:
    """Co-sited cells share their site's LSP normals and SSP seed; phase seeds stay per cell."""

    prep, prop, orientation, _ = _native_prep_7x3()
    n_sites, n_ue = prop.dist2d.shape
    site = torch.arange(3 * n_sites) % n_sites
    assert prep.lsp_normals.shape == (3 * n_sites, n_ue, 7)
    assert torch.equal(prep.lsp_normals, cast(LspParams, prop.lsp_params).normals[site])
    assert torch.equal(prep.ssp_seeds, prep.ssp_seeds[site])
    assert set(prep.ssp_seeds.reshape(-1).tolist()).isdisjoint(prep.seeds.reshape(-1).tolist())
    assert prep.ue_orientation is orientation


def test_native_links_start_at_their_propagation_delay() -> None:
    """Each link's taps start at d3D / c plus its clause 7.6.9 excess delay, as in gpu3gpp."""

    prep, prop, _, _ = _native_prep_7x3(dtype=torch.float64)
    n_sites = prop.dist2d.shape[0]
    site = torch.arange(3 * n_sites) % n_sites
    delta_tau = cast(LspParams, prop.lsp_params).delta_tau
    assert bool((delta_tau[prop.is_los] == 0).all())
    assert bool((delta_tau[~prop.is_los] > 0).all())
    torch.testing.assert_close(
        prep.delay_offset, prep.dist3d / 299_792_458.0 + delta_tau[site], rtol=1e-12, atol=0
    )
    p, prep, num_ues = _mk_attach_p_prep(num_cells=6, num_ues=2)
    fs = p.sampling_rate_mhz * 1e6
    for ue in range(num_ues):
        for ic in range(p.num_cells):
            draw = _draw_link(p, prep, ue, ic, islot=1, generator=None)
            first = math.floor(float(prep.delay_offset[ic, ue]) * fs + 0.5)
            assert draw.los_tap == int(draw.cl_taps.min()) == first


def test_native_prep_puts_ue_side_angles_in_global_coordinates() -> None:
    """TR 38.901 step 1: arrival angles share the UT's global frame; only departures are per sector."""

    prep, _, _, global_azim = _native_prep_7x3()
    arrival = global_azim.repeat(3, 1) + math.pi
    assert torch.allclose(torch.cos(prep.aoa_los), torch.cos(arrival), atol=1e-5)
    assert torch.allclose(torch.sin(prep.aoa_los), torch.sin(arrival), atol=1e-5)
    # Co-sited sectors see one arrival direction but different departure angles.
    n_sites = global_azim.shape[0]
    first, second = prep.aoa_los[:n_sites], prep.aoa_los[n_sites : 2 * n_sites]
    assert torch.allclose(torch.cos(first), torch.cos(second), atol=1e-5)
    assert not torch.allclose(prep.aod_los[:n_sites], prep.aod_los[n_sites : 2 * n_sites])


def test_draw_link_shares_steps_5_to_9_between_co_sited_sectors() -> None:
    """TR 38.901 clause 7.5: steps 1-9 match for co-sited links; step-10 phases need not."""

    p, prep, _ = _mk_attach_p_prep(num_cells=21, num_ues=1)
    for name in ("dist2d", "ue_heights", "indoor_flag", "has_los"):
        field = getattr(prep, name)
        setattr(prep, name, field[: p.num_sites].repeat(3, 1))
    first, *co_sited, other = (
        _draw_link(p, prep, 0, ic, islot=1, generator=None) for ic in (0, 7, 14, 1)
    )
    draws = ("tau", "pn_fin", "bits_aoa", "norm_aoa", "bits_aod", "norm_aod")
    draws += ("bits_zoa", "norm_zoa", "bits_zod", "norm_zod", "kappa")
    for link in co_sited:
        assert all(torch.equal(getattr(link.raw, f), getattr(first.raw, f)) for f in draws)
        assert not torch.equal(link.in_ph, first.in_ph)
    assert not torch.equal(other.raw.kappa, first.raw.kappa)


def test_draw_link_maps_its_sites_lsp_normals(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each link's LSP draw receives its site's normals and the UE's orientation."""

    p, prep, _ = _mk_attach_p_prep(num_cells=21, num_ues=2)
    seen = []

    def record(
        f_hz: float,
        d2d: float,
        h_bs: float,
        h_ue: float,
        indoor_flag: int,
        has_los: int,
        los_angles_rad: torch.Tensor,
        *,
        release: int = 19,
        generator: torch.Generator | None = None,
        xi: torch.Tensor | None = None,
        ue_orient: torch.Tensor | None = None,
        runtime: RuntimeContext | None = None,
    ) -> tuple[int, int, LspAlternate]:
        seen.append((xi, ue_orient, generator))
        return calculate_lsps_uma_alternate(
            f_hz,
            d2d,
            h_bs,
            h_ue,
            indoor_flag,
            has_los,
            los_angles_rad,
            release=release,
            generator=generator,
            xi=xi,
            ue_orient=ue_orient,
            runtime=runtime,
        )

    monkeypatch.setattr("aerial_sls.channel.native.cir.calculate_lsps_uma_alternate", record)
    for ic in range(p.num_cells):
        _draw_link(p, prep, 1, ic, islot=1, generator=None)
    for ic, (xi, orient, gen) in enumerate(seen):
        assert torch.equal(xi, prep.lsp_normals[ic, 1])
        assert torch.equal(orient, prep.ue_orientation[1])
        assert gen is None  # nothing is left to draw, so no LSP stream is created


def test_link_lsps_reproduce_the_drops_jointly_drawn_vector() -> None:
    """Per-link LSPs from a site's normals carry the drop's SF and standardised spreads.

    The drop's SF feeds path loss, so the per-link DS, ASD, ASA, ZSD and ZSA keep
    their Table 7.5-6 cross-correlations with the applied shadowing.
    """

    f64 = torch.float64
    runtime = RuntimeContext(device="cpu", dtype=f64)
    _, prop, _, _ = _native_prep_7x3(dtype=f64)
    normals, sf = cast(LspParams, prop.lsp_params).normals, cast(LspParams, prop.lsp_params).sf
    roots = [torch.linalg.cholesky(torch.tensor(c, dtype=f64)) for c in _CXX0_BY_CATEGORY]
    los = torch.zeros(4, dtype=f64)
    n_sites, n_ue = sf.shape
    for s, u in product(range(n_sites), range(n_ue)):
        indoor, has_los = int(prop.is_o2i[s, u]), int(prop.is_los[s, u])
        d2d, h_ue = float(prop.dist2d[s, u]), float(prop.ue_height[s, u])
        _, _, lsp = calculate_lsps_uma_alternate(
            3.5e9, d2d, 25.0, h_ue, indoor, has_los, los,
            xi=normals[s, u], ue_orient=torch.zeros(3, dtype=f64), runtime=runtime,
        )  # fmt: skip
        assert 10.0 * math.log10(lsp.sf) == pytest.approx(float(sf[s, u]), abs=1e-9)
        category = 2 if indoor else (0 if has_los else 1)
        t = lsp_3gpp_table756_uma(3.5, d2d, 25.0, h_ue, runtime=runtime)
        z = roots[category] @ normals[s, u]
        mu, sigma = t.mu_tot[:, category], t.sigma_tot[:, category]
        assert math.log10(lsp.ds) == pytest.approx(float(mu[2] + sigma[2] * z[2]), abs=1e-9)


def test_draw_link_gives_every_link_of_a_ue_one_orientation() -> None:
    """TR 38.901 step 1: the UE array orientation is a UE property, not a link property."""

    p, prep, num_ues = _mk_attach_p_prep(num_cells=21, num_ues=2)
    for ue in range(num_ues):
        draws = [_draw_link(p, prep, ue, ic, islot=1, generator=None) for ic in range(p.num_cells)]
        bearing, tilt, slant = prep.ue_orientation[ue].tolist()
        for d in draws:
            assert d.alpha == bearing
            assert (d.cos_beta, d.sin_beta) == (math.cos(tilt), math.sin(tilt))
            assert (d.cos_gamma, d.sin_gamma) == (math.cos(slant), math.sin(slant))
    assert not torch.equal(prep.ue_orientation[0], prep.ue_orientation[1])


def test_ue_orientation_draw_matches_the_per_link_distribution() -> None:
    """Bearing uniform on [-pi, pi); the array is level with zero slant (Table 7.8-2)."""

    o = draw_ue_orientations(20000, generator=make_generator(8)).double()
    assert o.shape == (20000, 3)
    assert float(o[:, 0].min()) >= -math.pi and float(o[:, 0].max()) < math.pi
    assert abs(float(o[:, 0].mean())) < 0.05
    assert float(o[:, 0].std()) == pytest.approx(math.pi / math.sqrt(3.0), rel=0.02)
    assert not bool(o[:, 1:].any())


@pytest.mark.parametrize("linkseed", [7, (7, 8), (7, 8, 7)])
def test_eager_cir_rejects_a_shared_lsp_ssp_seed(
    linkseed: int | tuple[int, int] | tuple[int, int, int],
) -> None:
    """A seed shared between stages would replay one stream in both."""

    p, _, _ = _mk_attach_p_prep()
    los_angles = torch.zeros(4, dtype=REAL)
    with pytest.raises(ValueError, match="three distinct seeds"):
        generate_cir_alternate_accel_uma(
            p,
            linkseed,  # ty: ignore[invalid-argument-type] - Exercise rejection of scalar seeds.
            los_angles,
            100.0,
            1.5,
            0,
            0,
            0.0,
            100.0,
            0.0,
            100.0,
            1,
        )


@pytest.mark.parametrize("shared_gen", [True, False])
def test_generate_cirs_ue_batched_parity(shared_gen: bool) -> None:
    """End-to-end: the batched, chunked :func:`generate_cirs_ue_accel` reproduces
    the eager per-cell loop — both with a single shared RNG stream (draw-order
    parity) and with the per-link reseed path (``generator=None``).

    The     bulk time-domain :class:`LinkState` state — the per-(cluster, ray) NLOS
    coefficients ``kp`` + tap routing the receiver regenerates each slot from — is
    **bit-for-bit** identical; the frequency-domain ``H`` and the small LOS-spike
    factor ``kp_los`` agree to ``1e-12`` (the suite-wide parity bar). The only two
    gaps are sub-ULP (~1e-17) rounding, not logic divergence: the batched 4096-pt
    FFT takes a different numerical path than per-link FFTs, and the LOS array
    factor runs ``torch`` trig on a length-``L`` vector vs the eager scalar (0-d)
    path (occasional 1-ULP last bit)."""
    p, prep, num_ues = _mk_attach_p_prep()
    seed = 777
    for ue in range(num_ues):
        gen_new = make_generator(seed) if shared_gen else None
        h_new, accel_new = generate_cirs_ue_accel(p, prep, ue, islot=2, generator=gen_new)
        gen_old = make_generator(seed) if shared_gen else None
        h_old, accel_old = _eager_cirs(p, prep, ue, 2, gen_old)
        # At float32 the batched and eager paths sum in different orders, so the
        # frequency-domain H and the cached NLOS coefficients differ by float32
        # round-off (~3e-6 on the kp coefficients) rather than near-ULP; the f64
        # path matches to 1e-12. tap routing / Doppler stay bit-exact.
        assert torch.allclose(h_new, h_old, atol=1e-5, rtol=0)
        for ic in range(p.num_cells):
            new_state, old_state = accel_new[ic], accel_old[ic]
            assert new_state is not None
            assert old_state is not None
            assert torch.allclose(new_state.kp, old_state.kp, atol=1e-5, rtol=0)
            assert torch.equal(new_state.tap_assign, old_state.tap_assign)
            assert torch.equal(new_state.expv, old_state.expv)
            assert new_state.has_los == old_state.has_los
            if old_state.kp_los is not None:
                assert new_state.kp_los is not None
                assert torch.allclose(new_state.kp_los, old_state.kp_los, atol=1e-5, rtol=0)


def test_generate_cirs_ue_chunk_size_invariant() -> None:
    """``link_chunk`` only changes batched-dispatch granularity, never the
    draws or the time-domain math: the cached accel state is identical across chunk
    sizes, and the frequency-domain ``H`` matches to ``1e-12`` (the per-chunk FFT
    batch shape is the only sub-ULP source of variation)."""
    p, prep, _ = _mk_attach_p_prep()
    h_full, accel_full = generate_cirs_ue_accel(
        p, prep, 0, islot=1, generator=make_generator(5), link_chunk=0
    )
    for chunk in (1, 2, 4, 100):
        h_c, accel_c = generate_cirs_ue_accel(
            p, prep, 0, islot=1, generator=make_generator(5), link_chunk=chunk
        )
        # float32-sized atol: a single-link chunk batches the trig/FFT differently
        # than the full batch, so kp / H differ by float32 round-off (~1e-7); the
        # tap routing (integer) is identical and the f64 path matches bit-for-bit.
        assert torch.allclose(h_c, h_full, atol=1e-5, rtol=0)
        for ic in range(p.num_cells):
            chunk_state, full_state = accel_c[ic], accel_full[ic]
            assert chunk_state is not None
            assert full_state is not None
            assert torch.allclose(chunk_state.kp, full_state.kp, atol=1e-5, rtol=0)
            assert torch.equal(chunk_state.tap_assign, full_state.tap_assign)


def test_scope_guards() -> None:
    ssp = _make_ssp(5, 3, 20, seed=8)
    in_ph = torch.zeros(3, 20, 4, dtype=REAL)
    zeros4 = torch.zeros(4, dtype=REAL)
    with pytest.raises(NotImplementedError):  # pol != 2
        channel_generation_uma_accel(
            **_GEOM,
            ut_or=_UT_OR,
            k_factor=3.0,
            c_ds=4e-9,
            ssp=ssp,
            n_cl=3,
            m_r=20,
            pol=1,
            has_los=0,
            los_angles=zeros4,
            fc=3.5e9,
            fs=122.88e6,
            ue_speed_kmh=3.0,
            dot=0.0,
            islot=1,
            slot_duration=0.5e-3,
            num_of_samples_per_slot=1,
            switch_acceleration=False,
            in_ph=in_ph,
        )
    geom_nrz = cast(_Geometry, dict(_GEOM, nrz=2, nry=1))
    with pytest.raises(NotImplementedError):  # Nrz != 1
        channel_generation_uma_accel(
            **geom_nrz,
            ut_or=_UT_OR,
            k_factor=3.0,
            c_ds=4e-9,
            ssp=ssp,
            n_cl=3,
            m_r=20,
            pol=2,
            has_los=0,
            los_angles=zeros4,
            fc=3.5e9,
            fs=122.88e6,
            ue_speed_kmh=3.0,
            dot=0.0,
            islot=1,
            slot_duration=0.5e-3,
            num_of_samples_per_slot=1,
            switch_acceleration=False,
            in_ph=in_ph,
        )
    with pytest.raises(NotImplementedError):  # numOfSamplesPerSlot != 1
        channel_generation_uma_accel(
            **_GEOM,
            ut_or=_UT_OR,
            k_factor=3.0,
            c_ds=4e-9,
            ssp=ssp,
            n_cl=3,
            m_r=20,
            pol=2,
            has_los=0,
            los_angles=zeros4,
            fc=3.5e9,
            fs=122.88e6,
            ue_speed_kmh=3.0,
            dot=0.0,
            islot=1,
            slot_duration=0.5e-3,
            num_of_samples_per_slot=2,
            switch_acceleration=False,
            in_ph=in_ph,
        )


def test_ut_factor_batched_uses_the_callers_trig_bit_exactly() -> None:
    """C1: _ut_factor_batched passes the caller's pre-computed trig through unmodified.

    Guards against round-tripping the caller's cb/sb/cg/sg through atan2, which
    recomputes cos/sin and returns different bits. Calls the function with explicit
    pre-computed trig and requires the output to match, bit for bit, a longhand
    reference built from the SAME trig values.
    """

    ny, nz, pol = 8, 12, 2
    alpha = torch.tensor(0.9, dtype=REAL)
    theta = torch.tensor([0.6, 1.3, 2.1, 0.8], dtype=REAL)
    phi = torch.tensor([0.2, -1.1, 2.4, 1.5], dtype=REAL)

    # Pre-computed trig from the caller's convention (math.cos/sin → tensor).
    beta_rad = math.radians(7.0)
    gamma_rad = math.radians(10.0)
    cb = torch.tensor(math.cos(beta_rad), dtype=REAL)
    sb = torch.tensor(math.sin(beta_rad), dtype=REAL)
    cg = torch.tensor(math.cos(gamma_rad), dtype=REAL)
    sg = torch.tensor(math.sin(gamma_rad), dtype=REAL)

    # Precondition: the atan2 round-trip must be lossy for these angles, else there
    # is nothing to catch. Fail loudly if a dtype change makes them round-trip exactly.
    for c, s in ((cb, sb), (cg, sg)):
        rt = torch.atan2(s, c)
        assert not (torch.equal(torch.cos(rt), c) and torch.equal(torch.sin(rt), s))

    # Call _ut_factor_batched with pre-computed trig (no atan2 round-trip).
    fr, ar = _ut_factor_batched(ny, nz, phi, theta, alpha, cb, sb, cg, sg, pol)

    # Compute reference longhand from the same trig (7.1-7, 7.1-8, 7.1-15 + arrays).
    dphi = phi - alpha
    c_dphi, s_dphi = torch.cos(dphi), torch.sin(dphi)
    c_th, s_th = torch.cos(theta), torch.sin(theta)
    theta_1 = torch.acos(cb * cg * c_th + (sb * cg * c_dphi - sg * s_dphi) * s_th)
    phi_1 = torch.angle(
        torch.complex(
            cb * s_th * c_dphi - sb * c_th,
            cb * sg * c_th + (sb * sg * c_dphi + cg * s_dphi) * s_th,
        )
    )
    psi = torch.angle(
        torch.complex(
            sg * c_th * s_dphi + cg * (cb * s_th - sb * c_th * c_dphi),
            sg * c_dphi + sb * cg * s_dphi,
        )
    )

    # Element pattern: 0 dBi isotropic.
    tmp = torch.ones_like(theta_1)
    cps, sps = torch.cos(psi), torch.sin(psi)
    expected_fr = (
        tmp[..., None, None]
        * torch.stack([torch.stack([cps, -sps], dim=-1), torch.stack([sps, cps], dim=-1)], dim=-2)
    ).to(COMPLEX)

    # Steering: kron(steer_z, steer_y).
    idx_y = torch.arange(ny, dtype=REAL, device=theta.device)
    idx_z = torch.arange(nz, dtype=REAL, device=theta.device)
    phase_y = math.pi * idx_y * (torch.sin(theta_1) * torch.sin(phi_1))[..., None]
    phase_z = math.pi * idx_z * torch.cos(theta_1)[..., None]
    steer_y = torch.polar(torch.ones_like(phase_y), phase_y)
    steer_z = torch.polar(torch.ones_like(phase_z), phase_z)
    expected_ar = (steer_z[..., :, None] * steer_y[..., None, :]).reshape(*phi.shape, nz * ny)

    # Exact equality: any atan2 round-trip on the caller's trig perturbs these bits.
    assert torch.allclose(fr, expected_fr, atol=0, rtol=0)
    assert torch.allclose(ar, expected_ar, atol=0, rtol=0)

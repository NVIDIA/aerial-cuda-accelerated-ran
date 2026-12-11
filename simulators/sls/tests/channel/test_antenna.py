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

"""Tests for antenna patterns and array factors.

Offline: dtype/shape contracts, unscaled steering vectors,
the exact TR 38.901 7.1.3 panel frame the UPA pattern and steering share,
batch-vs-scalar equivalence, the scalar-spread constants, and the ``pol`` /
``subarray_v`` guards. Numeric correctness is pinned against independent stdlib
(``math`` / ``cmath``) re-implementations — ``_upa_ref`` transcribes the exact
TR 38.901 Clause 7.1.3 formulas independently of the production implementation.
"""

from __future__ import annotations

import cmath
import math

import pytest
import torch

from aerial_sls.channel.native.antenna import (
    _gcs_to_lcs_trig,
    _subarray_block,
    gcs_to_lcs,
    upa_array_factor,
    ut_array_factor,
)
from aerial_sls.shared.math import c_phi, c_theta

REAL = torch.float32

# Shared deterministic test inputs (radians).
_UT_OR = (0.10, 0.20, 0.30)  # (alpha, beta, gamma)
_TH_O = math.radians(30.0)  # cell boresight
_PHIS = [0.50, 0.70, -0.30, 2.20]
_THETAS = [1.20, 1.30, 0.90, 2.10]


# --------------------------------------------------------------------------- #
# stdlib reference re-implementations (no torch, no numpy)
# --------------------------------------------------------------------------- #
def _ut_ref(
    ny: int, nz: int, phi: float, theta: float, ut_or: tuple[float, float, float], pol: int
) -> tuple[float | list[list[float]], list[complex]]:
    a, b, g = ut_or
    dphi = phi - a
    theta_1 = math.acos(
        math.cos(b) * math.cos(g) * math.cos(theta)
        + (math.sin(b) * math.cos(g) * math.cos(dphi) - math.sin(g) * math.sin(dphi))
        * math.sin(theta)
    )
    phi_1 = cmath.phase(
        complex(
            math.cos(b) * math.sin(theta) * math.cos(dphi) - math.sin(b) * math.cos(theta),
            math.cos(b) * math.sin(g) * math.cos(theta)
            + (math.sin(b) * math.sin(g) * math.cos(dphi) + math.cos(g) * math.sin(dphi))
            * math.sin(theta),
        )
    )
    psi = cmath.phase(
        complex(
            math.sin(g) * math.cos(theta) * math.sin(dphi)
            + math.cos(g)
            * (math.cos(b) * math.sin(theta) - math.sin(b) * math.cos(theta) * math.cos(dphi)),
            math.sin(g) * math.cos(dphi) + math.sin(b) * math.cos(g) * math.sin(dphi),
        )
    )
    u = [[math.cos(psi), -math.sin(psi)], [math.sin(psi), math.cos(psi)]]
    if pol == 1:
        fr = u[0][0]
    else:
        fr = [[0.0, 0.0], [0.0, 0.0]]
        for pp in range(2):
            zeta = pp * math.pi / 2
            fr1 = [math.cos(zeta), math.sin(zeta)]
            for row in range(2):
                fr[row][pp] = u[row][0] * fr1[0] + u[row][1] * fr1[1]
    steer_y = [
        cmath.exp(1j * math.pi * iy * math.sin(theta_1) * math.sin(phi_1)) for iy in range(ny)
    ]
    steer_z = [cmath.exp(1j * math.pi * iz * math.cos(theta_1)) for iz in range(nz)]
    f = [steer_z[iz] * steer_y[iy] for iz in range(nz) for iy in range(ny)]
    return fr, f


def _upa_ref(
    ny: int,
    nz: int,
    phi: float,
    theta: float,
    th_o: float,
    pol: int,
    downtilt_deg: float,
    subarray_v: int,
    spacingz: float,
) -> tuple[float | list[list[float]], list[complex]]:
    """Independent BS array using the exact TR 38.901 7.1.3 transform (gamma=0).

    Pattern and steering both ride the panel-local angles, and the LCS field is
    rotated into the GCS by psi (7.1-11) — the same frame the inline NLOS Tx uses.
    """
    beta = math.radians(downtilt_deg)
    cb, sb = math.cos(beta), math.sin(beta)
    dphi = phi - th_o
    cd, sd = math.cos(dphi), math.sin(dphi)
    ct, st = math.cos(theta), math.sin(theta)
    theta_1 = math.acos(cb * ct + sb * cd * st)  # 7.1-7
    phi_1 = cmath.phase(complex(cb * st * cd - sb * ct, sd * st))  # 7.1-8
    psi = cmath.phase(complex(cb * st - sb * ct * cd, sb * sd))  # 7.1-15
    a1 = -min(12.0 * ((math.degrees(theta_1) - 90.0) / 65.0) ** 2, 30.0)
    a2 = -min(12.0 * (math.degrees(phi_1) / 65.0) ** 2, 30.0)
    pattern_db = -min(-(a1 + a2), 30.0)
    amp = 10.0 ** (0.05 * (pattern_db + 8.0))
    if pol == 1:
        ft = amp
    else:
        slant = [[0.0, 0.0], [0.0, 0.0]]
        for pp in range(2):
            zeta = (1 - 2 * pp) * math.pi / 4  # +45 then -45 deg, as gpu3gppchan
            for row, fn in ((0, math.cos), (1, math.sin)):
                slant[row][pp] = amp * fn(zeta)
        rot = [[math.cos(psi), -math.sin(psi)], [math.sin(psi), math.cos(psi)]]
        ft = [
            [sum(rot[row][k] * slant[k][pp] for k in range(2)) for pp in range(2)]
            for row in range(2)
        ]
    steer_y = [
        cmath.exp(1j * math.pi * iy * math.sin(theta_1) * math.sin(phi_1)) for iy in range(ny)
    ]
    steer_z = [cmath.exp(1j * 2 * math.pi * spacingz * iz * math.cos(theta_1)) for iz in range(nz)]
    tmp_m = [[steer_y[iy] * steer_z[iz] for iz in range(nz)] for iy in range(ny)]
    rep_num = nz // subarray_v
    # Unsteered sub-array: the panel frame already carries the mechanical tilt.
    sub_vec = [complex(1.0 / math.sqrt(subarray_v)) for _ in range(subarray_v)]
    sub_blk_v = [[0j] * rep_num for _ in range(nz)]
    for j in range(rep_num):
        for r in range(subarray_v):
            sub_blk_v[j * subarray_v + r][j] = sub_vec[r]
    tmp_m_virt = [
        [sum(tmp_m[iy][k] * sub_blk_v[k][j] for k in range(nz)) for j in range(rep_num)]
        for iy in range(ny)
    ]
    f = [tmp_m_virt[iy][j] for j in range(rep_num) for iy in range(ny)]  # Column-major order.
    return ft, f


def _cplx_close(t: torch.Tensor, ref: list[complex], tol: float = 1e-5) -> bool:
    # tol is float32-sized: the array factors are matched against a high-precision
    # (math/cmath) stdlib reference, so the residual is float32 round-off of the
    # trig/steering products (~3e-6 for the UPA virtualisation matmul); the f64
    # default path agrees to ~1e-12.
    r = torch.tensor([z.real for z in ref], dtype=REAL)
    i = torch.tensor([z.imag for z in ref], dtype=REAL)
    return torch.allclose(t.real, r, atol=tol, rtol=0) and torch.allclose(
        t.imag, i, atol=tol, rtol=0
    )


# --------------------------------------------------------------------------- #
# 1. offline
# --------------------------------------------------------------------------- #
def test_shapes_and_dtypes() -> None:
    fr1, f1 = ut_array_factor(1, 2, 0.5, 1.2, _UT_OR, 1)
    assert fr1.shape == () and fr1.dtype == REAL
    assert tuple(f1.shape) == (2,) and f1.is_complex()
    fr2, f2 = ut_array_factor(1, 2, 0.5, 1.2, _UT_OR, 2)
    assert tuple(fr2.shape) == (2, 2) and fr2.dtype == REAL
    ft1, g1 = upa_array_factor(8, 12, 0.7, 1.3, _TH_O, 1, 6.0, 3, 0.5)
    assert ft1.shape == () and ft1.dtype == REAL
    assert tuple(g1.shape) == (8 * 4,)  # ny * (nz/subarray_v)
    ft2, _ = upa_array_factor(8, 12, 0.7, 1.3, _TH_O, 2, 6.0, 3, 0.5)
    assert tuple(ft2.shape) == (2, 2) and ft2.dtype == REAL


def test_ut_matches_stdlib_reference() -> None:
    for pol in (1, 2):
        for phi, theta in zip(_PHIS, _THETAS):
            fr, f = ut_array_factor(2, 3, phi, theta, _UT_OR, pol)
            fr_ref, f_ref = _ut_ref(2, 3, phi, theta, _UT_OR, pol)
            # float32-sized tol vs the high-precision stdlib reference (round-off).
            if pol == 1:
                assert isinstance(fr_ref, float)
                assert abs(float(fr) - fr_ref) <= 1e-5
            else:
                assert torch.allclose(fr, torch.tensor(fr_ref, dtype=REAL), atol=1e-5, rtol=0)
            assert _cplx_close(f, f_ref)


def test_upa_matches_stdlib_reference() -> None:
    for pol in (1, 2):
        for phi, theta in zip(_PHIS, _THETAS):
            ft, f = upa_array_factor(8, 12, phi, theta, _TH_O, pol, 6.0, 3, 0.5)
            ft_ref, f_ref = _upa_ref(8, 12, phi, theta, _TH_O, pol, 6.0, 3, 0.5)
            # float32-sized tol vs the high-precision stdlib reference (round-off).
            if pol == 1:
                assert isinstance(ft_ref, float)
                assert abs(float(ft) - ft_ref) <= 1e-5
            else:
                assert torch.allclose(ft, torch.tensor(ft_ref, dtype=REAL), atol=1e-5, rtol=0)
            assert _cplx_close(f, f_ref)


def test_unscaled_f_anomaly() -> None:
    """UT steering entries have unit modulus without ``1/sqrt(Ny*Nz)`` scaling."""
    _, f = ut_array_factor(4, 4, 0.7, 1.1, _UT_OR, 2)
    assert torch.allclose(f.abs(), torch.ones_like(f.real), atol=1e-12)
    assert not torch.allclose(f.abs(), torch.full_like(f.real, 1.0 / 4.0))


def test_upa_steering_follows_the_downtilted_panel_frame() -> None:
    """The UPA phase ramps ride the panel-local zenith, not the raw GCS one.

    ``subarray_v = 1`` makes the virtualisation block the identity, so the downtilt
    can only reach ``f`` through the steering. The superseded shortcut steered on
    the raw ``theta`` and left ``f`` downtilt-independent here; the exact 7.1-7
    angle does not.
    """
    ny, nz, subarray_v, spz = 8, 4, 1, 0.5
    phi, theta = _TH_O + math.radians(120.0), 1.3
    _, f0 = upa_array_factor(ny, nz, phi, theta, _TH_O, 1, 0.0, subarray_v, spz)
    _, f6 = upa_array_factor(ny, nz, phi, theta, _TH_O, 1, 6.0, subarray_v, spz)
    assert not torch.allclose(f0, f6, atol=1e-4, rtol=0)
    _, ref6 = _upa_ref(ny, nz, phi, theta, _TH_O, 1, 6.0, subarray_v, spz)
    assert _cplx_close(f6, ref6)


@pytest.mark.parametrize("downtilt", [0.0, 6.0, 12.0])
def test_virtualised_beam_points_at_the_mechanical_downtilt(downtilt: float) -> None:
    """The composite (element x array) beam must peak at ``90 + downtilt``.

    The panel-local frame already carries the mechanical tilt, so the TXRU
    sub-array must be unsteered. Steering it to ``90 + downtilt``
    points the sub-array back at the horizon and drags
    the composite peak to ~91.5 deg at a 6 deg tilt — a cancellation, not a
    doubling. Sweeping the departure zenith in the boresight plane pins all
    three peaks (pattern, array factor, composite) to the same angle.
    """
    ny, nz, subarray_v, spz, th_o = 8, 12, 3, 0.5, 0.0
    deg = torch.arange(60.0, 120.0 + 1e-9, 0.25, dtype=REAL)
    theta = torch.deg2rad(deg)
    phi = torch.full_like(theta, th_o)  # boresight plane: dphi = 0
    ft, f = upa_array_factor(ny, nz, phi, theta, th_o, 2, downtilt, subarray_v, spz)
    pattern = (ft**2).sum((-2, -1))
    array_factor = (f.abs() ** 2).sum(-1)
    expected = 90.0 + downtilt
    assert float(deg[pattern.argmax()]) == expected
    assert float(deg[array_factor.argmax()]) == expected
    assert float(deg[(pattern * array_factor).argmax()]) == expected


def test_upa_array_factor_uses_panel_local_angles_for_pattern_and_steering() -> None:
    """LOS Tx must use one frame throughout, like the NLOS path.

    With a non-zero downtilt and an off-boresight direction, the array factor
    must match the steering built from the exact 7.1.3 panel-local angles.
    """

    ny, nz, subarray_v, spz = 4, 4, 2, 0.5
    th_o, downtilt = math.radians(30.0), 6.0
    phi = torch.tensor([th_o + math.radians(120.0)], dtype=REAL)
    theta = torch.tensor([1.4], dtype=REAL)
    _, f = upa_array_factor(ny, nz, phi, theta, th_o, 2, downtilt, subarray_v, spz)

    zl, al, _ = gcs_to_lcs(theta, phi, th_o, math.radians(downtilt), 0.0)
    iy = torch.arange(ny, dtype=REAL)
    iz = torch.arange(nz, dtype=REAL)
    sy = torch.polar(
        torch.ones(ny, dtype=REAL), math.pi * iy * float(torch.sin(zl) * torch.sin(al))
    )
    sz = torch.polar(torch.ones(nz, dtype=REAL), 2 * math.pi * spz * iz * float(torch.cos(zl)))
    # f[0] is tmpM_virt[0, 0] = sum over the first (unsteered) virtualised group.
    vv = 1.0 / math.sqrt(subarray_v)
    expected_first = sum(complex(sy[0] * sz[i]) * vv for i in range(subarray_v))
    assert abs(complex(f.reshape(-1)[0]) - expected_first) < 1e-5


def test_batch_matches_scalar() -> None:
    # Not bit-exact: both array factors route their angles through acos/atan2, and
    # torch dispatches those to a vectorised kernel for the (4,) batch and a scalar
    # kernel for the 0-d call, which agree only to the last ulp -- and only on some
    # CPUs. The tolerance is ~8 float32 ulp, still orders of magnitude below the
    # O(0.1) error a genuine broadcasting or indexing bug would produce.
    tol = dict(rtol=1e-6, atol=1e-6)
    phi = torch.tensor(_PHIS, dtype=REAL)
    theta = torch.tensor(_THETAS, dtype=REAL)
    fr_b, f_b = ut_array_factor(2, 3, phi, theta, _UT_OR, 2)
    ft_b, g_b = upa_array_factor(8, 12, phi, theta, _TH_O, 2, 6.0, 3, 0.5)
    assert tuple(fr_b.shape) == (4, 2, 2)
    assert tuple(f_b.shape) == (4, 6)
    assert tuple(ft_b.shape) == (4, 2, 2)
    assert tuple(g_b.shape) == (4, 32)
    for i, (p, t) in enumerate(zip(_PHIS, _THETAS)):
        fr_s, f_s = ut_array_factor(2, 3, p, t, _UT_OR, 2)
        ft_s, g_s = upa_array_factor(8, 12, p, t, _TH_O, 2, 6.0, 3, 0.5)
        assert torch.allclose(fr_b[i], fr_s, rtol=tol["rtol"], atol=tol["atol"])
        assert torch.allclose(f_b[i], f_s, rtol=tol["rtol"], atol=tol["atol"])
        assert torch.allclose(ft_b[i], ft_s, rtol=tol["rtol"], atol=tol["atol"])
        assert torch.allclose(g_b[i], g_s, rtol=tol["rtol"], atol=tol["atol"])


def test_c_phi_c_theta_constants() -> None:
    # NLOS -> alpha == 1, returns the table constant exactly.
    assert c_phi(12, 5.0, 0) == 1.146
    assert c_theta(15, 5.0, 0) == 1.1088
    # Unknown cluster counts use a unit scaling factor.
    assert c_phi(7, 3.0, 0) == 1.0
    assert c_theta(99, 3.0, 0) == 1.0
    # LOS polynomial (K in dB).
    k = 5.0
    assert math.isclose(
        c_phi(12, k, 1),
        1.146 * (1.1035 - 0.028 * k - 0.002 * k**2 + 0.0001 * k**3),
        rel_tol=0,
        abs_tol=1e-15,
    )
    assert math.isclose(
        c_theta(12, k, 1),
        1.104 * (1.3086 + 0.0339 * k - 0.0077 * k**2 + 0.0002 * k**3),
        rel_tol=0,
        abs_tol=1e-15,
    )


def test_c_phi_c_theta_tensor_k() -> None:
    k = torch.tensor([0.0, 3.0, 7.0], dtype=REAL)
    out = c_phi(10, k, 1)
    assert isinstance(out, torch.Tensor) and tuple(out.shape) == (3,)
    expected = 1.090 * (1.1035 - 0.028 * k - 0.002 * k**2 + 0.0001 * k**3)
    assert torch.allclose(out, expected, atol=1e-15, rtol=0)


def test_pol_and_subarray_guards() -> None:
    with pytest.raises(NotImplementedError):
        ut_array_factor(1, 2, 0.5, 1.2, _UT_OR, 3)
    with pytest.raises(NotImplementedError):
        upa_array_factor(8, 12, 0.7, 1.3, _TH_O, 0, 6.0, 3, 0.5)
    with pytest.raises(ValueError):
        upa_array_factor(8, 10, 0.7, 1.3, _TH_O, 2, 6.0, 3, 0.5)  # 3 does not divide 10


def test_gcs_to_lcs_identity_orientation() -> None:
    """alpha=beta=gamma=0 leaves the direction unchanged and needs no rotation."""

    theta = torch.tensor([0.3, 1.2, 2.5], dtype=REAL)
    phi = torch.tensor([-1.0, 0.4, 2.9], dtype=REAL)
    th_l, ph_l, psi = gcs_to_lcs(theta, phi, 0.0, 0.0, 0.0)
    assert torch.allclose(th_l, theta, atol=1e-6)
    assert torch.allclose(ph_l, phi, atol=1e-6)
    assert torch.allclose(psi, torch.zeros_like(psi), atol=1e-6)


def test_gcs_to_lcs_bearing_only_is_an_azimuth_shift() -> None:
    """TR 38.901 7.1.3: with beta=gamma=0 the transform is phi' = phi - alpha, psi = 0."""

    alpha = math.radians(30.0)
    theta = torch.tensor([0.7, 1.5708, 2.2], dtype=REAL)
    phi = torch.tensor([0.0, 1.0, -2.0], dtype=REAL)
    th_l, ph_l, psi = gcs_to_lcs(theta, phi, alpha, 0.0, 0.0)
    assert torch.allclose(th_l, theta, atol=1e-6)
    expected = torch.angle(torch.polar(torch.ones_like(phi), phi - alpha))
    assert torch.allclose(ph_l, expected, atol=1e-6)
    assert torch.allclose(psi, torch.zeros_like(psi), atol=1e-6)


def test_gcs_to_lcs_matches_downtilt_shortcut_in_the_boresight_plane() -> None:
    """In the boresight plane (dphi=0) the exact 7.1-7 reduces to theta - beta.

    This is the only place native's old `zod - downtilt` shortcut was correct;
    away from it the two diverge, which is what this transform fixes.
    """

    beta = math.radians(6.0)
    alpha = math.radians(30.0)
    theta = torch.tensor([1.0, 1.4, 1.9], dtype=REAL)
    phi = torch.full_like(theta, alpha)  # dphi = 0
    th_l, _, _ = gcs_to_lcs(theta, phi, alpha, beta, 0.0)
    assert torch.allclose(th_l, theta - beta, atol=1e-6)


def test_gcs_to_lcs_diverges_from_the_shortcut_off_boresight() -> None:
    """At 120 deg off boresight -- where the co-sited interferers are -- the
    shortcut is wrong by a degree-scale amount, which is the whole point."""

    beta = math.radians(6.0)
    alpha = math.radians(30.0)
    theta = torch.tensor([1.4], dtype=REAL)
    phi = torch.tensor([alpha + math.radians(120.0)], dtype=REAL)
    th_l, _, _ = gcs_to_lcs(theta, phi, alpha, beta, 0.0)
    assert not torch.allclose(th_l, theta - beta, atol=1e-3)


def test_gcs_to_lcs_matches_the_ue_path_it_was_extracted_from() -> None:
    """Byte-for-byte agreement with the inline math in _ut_factor_batched."""

    alpha, beta, gamma = 0.9, math.radians(6.0), math.radians(3.0)
    theta = torch.tensor([0.6, 1.3, 2.1], dtype=REAL)
    phi = torch.tensor([0.2, -1.1, 2.4], dtype=REAL)
    cb, sb, cg, sg = math.cos(beta), math.sin(beta), math.cos(gamma), math.sin(gamma)
    dphi = phi - alpha
    c_dphi, s_dphi = torch.cos(dphi), torch.sin(dphi)
    c_th, s_th = torch.cos(theta), torch.sin(theta)
    ref_theta = torch.acos(cb * cg * c_th + (sb * cg * c_dphi - sg * s_dphi) * s_th)
    ref_phi = torch.angle(
        torch.complex(
            cb * s_th * c_dphi - sb * c_th,
            cb * sg * c_th + (sb * sg * c_dphi + cg * s_dphi) * s_th,
        )
    )
    ref_psi = torch.angle(
        torch.complex(
            sg * c_th * s_dphi + cg * (cb * s_th - sb * c_th * c_dphi),
            sg * c_dphi + sb * cg * s_dphi,
        )
    )
    th_l, ph_l, psi = gcs_to_lcs(theta, phi, alpha, beta, gamma)
    assert torch.allclose(th_l, ref_theta, atol=0, rtol=0)
    assert torch.allclose(ph_l, ref_phi, atol=0, rtol=0)
    assert torch.allclose(psi, ref_psi, atol=0, rtol=0)


def test_gcs_to_lcs_trig_is_bit_exact_for_precomputed_trig() -> None:
    """C1: _gcs_to_lcs_trig is bit-exact when called directly with pre-computed trig.

    Verifies that calling the core directly with pre-computed trig gives byte-for-byte
    identical results to the pre-refactor inline math (7.1-7, 7.1-8, 7.1-15).
    This catches algebraic changes to the transform and ensures the extraction is sound.
    """

    beta_rad = math.radians(6.0)
    gamma_rad = math.radians(3.0)
    alpha = torch.tensor(0.9, dtype=REAL)
    theta = torch.tensor([0.6, 1.3, 2.1], dtype=REAL)
    phi = torch.tensor([0.2, -1.1, 2.4], dtype=REAL)

    # Pre-computed trig as the batched caller builds it (math.cos/sin → tensor).
    cb = torch.tensor(math.cos(beta_rad), dtype=REAL)
    sb = torch.tensor(math.sin(beta_rad), dtype=REAL)
    cg = torch.tensor(math.cos(gamma_rad), dtype=REAL)
    sg = torch.tensor(math.sin(gamma_rad), dtype=REAL)

    # Call the core directly (this is the C1 fix: no atan2 round-trip).
    th_l, ph_l, psi = _gcs_to_lcs_trig(theta, phi, alpha, cb, sb, cg, sg)

    # Verify bit-exact against longhand pre-refactor inline math (7.1-7, 7.1-8, 7.1-15).
    dphi = phi - alpha
    c_dphi, s_dphi = torch.cos(dphi), torch.sin(dphi)
    c_th, s_th = torch.cos(theta), torch.sin(theta)
    expected_theta = torch.acos(cb * cg * c_th + (sb * cg * c_dphi - sg * s_dphi) * s_th)
    expected_phi = torch.angle(
        torch.complex(
            cb * s_th * c_dphi - sb * c_th,
            cb * sg * c_th + (sb * sg * c_dphi + cg * s_dphi) * s_th,
        )
    )
    expected_psi = torch.angle(
        torch.complex(
            sg * c_th * s_dphi + cg * (cb * s_th - sb * c_th * c_dphi),
            sg * c_dphi + sb * cg * s_dphi,
        )
    )

    assert torch.allclose(th_l, expected_theta, atol=0, rtol=0)
    assert torch.allclose(ph_l, expected_phi, atol=0, rtol=0)
    assert torch.allclose(psi, expected_psi, atol=0, rtol=0)


def test_gcs_to_lcs_keeps_float64_precision_for_scalar_orientation() -> None:
    """C2: gcs_to_lcs preserves float64 precision for scalar orientation angles.

    Guards against bare torch.as_tensor(math.cos(beta)) truncating to float32
    in parity mode. Tests by supplying float64 angle tensors, calling
    gcs_to_lcs with scalar float beta/gamma, and verifying atol=1e-15 against
    float64 reference. With _as_real (correct), error ~1e-16; with bare
    torch.as_tensor it would be ~1e-8.
    """

    alpha = 0.9
    beta = math.radians(6.0)
    gamma = math.radians(3.0)
    theta = torch.tensor([0.6, 1.3, 2.1], dtype=torch.float64)
    phi = torch.tensor([0.2, -1.1, 2.4], dtype=torch.float64)

    # Reference using float64 math
    cb = torch.tensor(math.cos(beta), dtype=torch.float64)
    sb = torch.tensor(math.sin(beta), dtype=torch.float64)
    cg = torch.tensor(math.cos(gamma), dtype=torch.float64)
    sg = torch.tensor(math.sin(gamma), dtype=torch.float64)
    alpha_t = torch.tensor(alpha, dtype=torch.float64)
    dphi = phi - alpha_t
    c_dphi, s_dphi = torch.cos(dphi), torch.sin(dphi)
    c_th, s_th = torch.cos(theta), torch.sin(theta)
    ref_theta = torch.acos(cb * cg * c_th + (sb * cg * c_dphi - sg * s_dphi) * s_th)
    ref_phi = torch.angle(
        torch.complex(
            cb * s_th * c_dphi - sb * c_th,
            cb * sg * c_th + (sb * sg * c_dphi + cg * s_dphi) * s_th,
        )
    )
    ref_psi = torch.angle(
        torch.complex(
            sg * c_th * s_dphi + cg * (cb * s_th - sb * c_th * c_dphi),
            sg * c_dphi + sb * cg * s_dphi,
        )
    )

    # Call gcs_to_lcs with scalar float angles in float64 mode.
    th_l, ph_l, psi = gcs_to_lcs(theta, phi, alpha, beta, gamma)

    # With _as_real, error is ~1e-16 (float64 ulp). With bare torch.as_tensor,
    # scalar is truncated to float32 and error is ~1e-8 in the trig products.
    assert torch.allclose(th_l, ref_theta, atol=1e-15, rtol=0)
    assert torch.allclose(ph_l, ref_phi, atol=1e-15, rtol=0)
    assert torch.allclose(psi, ref_psi, atol=1e-15, rtol=0)


# --------------------------------------------------------------------------- #
# horizontal sub-array virtualisation
# --------------------------------------------------------------------------- #
def test_subarray_block_identity_when_unset() -> None:
    """``subarray_h = 1`` must preserve the vertical-only path bit for bit."""
    blk = _subarray_block(8, 1)
    assert torch.equal(blk, torch.eye(8, dtype=blk.dtype, device=blk.device))


def test_upa_horizontal_subarray_averages_adjacent_columns() -> None:
    """A width-2 horizontal sub-array combines column pairs with uniform weights."""
    _, f_plain = upa_array_factor(
        ny=8,
        nz=12,
        phi=0.31,
        theta=1.02,
        th_o=0.5,
        pol=2,
        downtilt_deg=6.0,
        subarray_v=3,
        spacingz=0.8,
    )
    _, f_virt = upa_array_factor(
        ny=8,
        nz=12,
        subarray_h=2,
        phi=0.31,
        theta=1.02,
        th_o=0.5,
        pol=2,
        downtilt_deg=6.0,
        subarray_v=3,
        spacingz=0.8,
    )

    assert f_plain.shape[-1] == 8 * 4
    assert f_virt.shape[-1] == 4 * 4
    # f is column-major over (repY, repZ), so reshaping splits the sub-arrays out.
    pairs = f_plain.reshape(4, 8 // 2, 2)  # (repZ, repY, subarray_h)
    expected = pairs.sum(dim=-1) / math.sqrt(2.0)
    torch.testing.assert_close(f_virt.reshape(4, 4), expected)


def test_upa_rejects_indivisible_horizontal_subarray() -> None:
    with pytest.raises(ValueError, match="must divide ny"):
        upa_array_factor(
            ny=8,
            nz=12,
            phi=0.1,
            theta=1.0,
            th_o=0.0,
            pol=2,
            downtilt_deg=6.0,
            subarray_v=3,
            spacingz=0.8,
            subarray_h=3,
        )

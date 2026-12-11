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

"""Offline structural tests for small-scale channel parameters.

Structural invariants of ``calculate_ssps_alternate_uma`` (delays, powers and
angles of the Neff surviving clusters, ray dimension, angle wrapping, LOS power
spike) and the corrected ``C_phi`` / ``C_theta`` K-factor
units and ``Yn`` standard deviation. Also guards the O2I propagation condition:
TR 38.901 Table 7.5-6 marks the UMa O2I K-factor N/A, so an indoor link must
stay Rayleigh both in the cluster powers and in the CIR it feeds.
"""

from __future__ import annotations

import math
import types
from typing import cast

import pytest
import torch

from aerial_sls.channel.native.cir import generate_cir_alternate_accel_uma
from aerial_sls.channel.native.generation import _ray_sub_index
from aerial_sls.channel.native.lsp import calculate_lsps_uma_alternate
from aerial_sls.channel.native.ssp import (
    _ALPHA_M,
    SspRawDraw,
    _azimuth_cluster,
    _fold_zenith_rad,
    _ray_coupling,
    calculate_ssps_alternate_uma,
    calculate_ssps_raw_uma,
    ssp_angles_uma_batched,
)
from aerial_sls.runtime import RuntimeContext
from aerial_sls.shared.math import c_phi, c_theta, make_generator
from aerial_sls.sim_params import SimParams

REAL = torch.float32


def test_ssp_structure_nlos() -> None:
    g = torch.Generator().manual_seed(21)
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
    assert 1 <= neff <= ncl
    # Delays, powers and angles all describe the Neff surviving clusters.
    assert ssp.tau.shape == (neff,)
    assert ssp.pn.shape == (neff,)
    assert ssp.aod.shape == (neff, nray)
    assert ssp.aoa.shape == (neff, nray)
    assert ssp.zod.shape == (neff, nray)
    assert ssp.zoa.shape == (neff, nray)
    assert ssp.xpr.shape == (neff, nray)
    assert ssp.c_angles.shape == (neff, 4)
    # delays sorted, non-negative, start at 0 (NLOS: tau == tau2).
    assert bool((ssp.tau >= -1e-12).all())
    assert bool((torch.diff(ssp.tau) >= -1e-12).all())
    assert float(ssp.tau[0]) == pytest.approx(0.0, abs=1e-12)
    # surviving powers positive and (pre-spike) sum to <= 1.
    assert bool((ssp.pn > 0).all())
    assert float(ssp.pn.sum()) <= 1.0 + 1e-9
    # unwrapped azimuth in (-pi, pi].
    for a in (ssp.aod, ssp.aoa):
        assert float(a.max()) <= math.pi + 1e-9
        assert float(a.min()) >= -math.pi - 1e-9
    assert bool(torch.isfinite(ssp.xpr).all()) and float(ssp.xpr.min()) > 0


@pytest.mark.parametrize("k", [1.0, 8.0, 32.0])
def test_los_delays_and_specular_powers_match_independent_cluster_equations(k: float) -> None:
    ncl, nray, lsp = calculate_lsps_uma_alternate(
        3.5e9,
        80.0,
        25.0,
        1.5,
        indoor_flag=0,
        has_los=1,
        los_angles_rad=torch.zeros(4, dtype=REAL),
        generator=make_generator(5),
    )
    lsp.k = k
    draws = make_generator(19)
    uniform = torch.rand(ncl, generator=draws, dtype=REAL)
    shadow = torch.randn(ncl, generator=draws, dtype=REAL)
    unshifted = [-2.5 * lsp.ds * math.log(float(u)) for u in uniform]
    delays = sorted(t - min(unshifted) for t in unshifted)
    k_db = 10 * math.log10(k)
    delay_scale = 0.7705 - 0.0433 * k_db + 0.0002 * k_db**2 + 0.000017 * k_db**3
    powers = [
        math.exp(-t * 1.5 / (2.5 * lsp.ds)) * 10 ** (-0.3 * float(z))
        for t, z in zip(delays, shadow)
    ]
    total = sum(powers)
    kept = [p > max(powers) * 10 ** (-2.5) for p in powers]
    surviving = [p / total for p, keep in zip(powers, kept) if keep]
    expected_spiked = [p / (1 + k) for p in surviving]
    expected_spiked[0] += k / (1 + k)
    raw, neff = calculate_ssps_raw_uma(
        ncl, nray, 1, 0, lsp, lsp.los_angles, generator=make_generator(19)
    )
    eager, eager_neff = calculate_ssps_alternate_uma(
        ncl,
        nray,
        1,
        0,
        lsp,
        lsp.los_angles,
        generator=make_generator(23),
        u_tau=uniform,
        z_shadow=shadow,
    )
    assert neff == eager_neff == len(surviving)
    assert 1 <= neff <= ncl
    expected_tau = torch.tensor(
        [t / delay_scale for t, keep in zip(delays, kept) if keep], dtype=REAL
    )
    expected_stored = torch.tensor(surviving, dtype=REAL)
    expected_final = torch.tensor(expected_spiked, dtype=REAL)
    torch.testing.assert_close(raw.tau, expected_tau, rtol=2e-5, atol=1e-13)
    torch.testing.assert_close(eager.tau, expected_tau, rtol=2e-5, atol=1e-13)
    torch.testing.assert_close(raw.pn_stored, expected_stored, rtol=2e-5, atol=1e-8)
    torch.testing.assert_close(eager.pn, expected_stored, rtol=2e-5, atol=1e-8)
    torch.testing.assert_close(raw.pn_fin, expected_final, rtol=2e-5, atol=1e-8)
    assert float(raw.pn_fin[0]) > float(raw.pn_stored[0])
    assert eager.tau.shape == (neff,)
    assert eager.pn.shape == (neff,)
    assert all(a.shape == (neff, nray) for a in (eager.aoa, eager.aod, eager.zoa, eager.zod))


def test_pruned_clusters_take_their_delays_with_them() -> None:
    """Step 6 removes a weak cluster entirely; the survivors keep their own delays (as gpu3gpp)."""
    ncl, nray, lsp = calculate_lsps_uma_alternate(
        3.5e9,
        150.0,
        25.0,
        1.5,
        indoor_flag=0,
        has_los=0,
        los_angles_rad=torch.zeros(4, dtype=torch.float64),
        generator=make_generator(3),
        runtime=RuntimeContext(device="cpu", dtype=torch.float64),
    )
    u_tau = torch.linspace(0.95, 0.05, ncl, dtype=torch.float64)
    z_shadow = torch.zeros(ncl, dtype=torch.float64)
    z_shadow[1] = 10.0  # -30 dB: the second-earliest cluster falls below the -25 dB floor
    ssp, neff = calculate_ssps_alternate_uma(
        ncl,
        nray,
        0,
        0,
        lsp,
        lsp.los_angles,
        generator=make_generator(4),
        u_tau=u_tau,
        z_shadow=z_shadow,
        runtime=RuntimeContext(device="cpu", dtype=torch.float64),
    )
    delays = -2.3 * lsp.ds * torch.log(u_tau)
    delays = delays - delays.min()
    assert neff == ncl - 1
    torch.testing.assert_close(ssp.tau, delays[[0, *range(2, ncl)]], rtol=1e-12, atol=0)


def test_the_two_strongest_clusters_are_picked_by_power() -> None:
    """Step 11 splits the two strongest clusters, which need not be the two earliest."""
    runtime = RuntimeContext(device="cpu", dtype=torch.float64)
    ncl, nray, lsp = calculate_lsps_uma_alternate(
        3.5e9,
        150.0,
        25.0,
        1.5,
        indoor_flag=0,
        has_los=0,
        los_angles_rad=torch.zeros(4, dtype=torch.float64),
        generator=make_generator(3),
        runtime=runtime,
    )
    u_tau = torch.linspace(0.95, 0.05, ncl, dtype=torch.float64)
    z_shadow = torch.zeros(ncl, dtype=torch.float64)
    z_shadow[4], z_shadow[7] = -5.0, -4.0  # +15 dB and +12 dB over their decay
    ssp, _ = calculate_ssps_alternate_uma(
        ncl,
        nray,
        0,
        0,
        lsp,
        lsp.los_angles,
        generator=make_generator(4),
        u_tau=u_tau,
        z_shadow=z_shadow,
        runtime=runtime,
    )
    assert ssp.strongest.tolist() == [4, 7]
    assert ssp.strongest.tolist() == torch.topk(ssp.pn, 2).indices.tolist()


def test_ray_coupling_permutes_offsets_within_clusters_and_sub_clusters() -> None:
    """Step 8: random coupling per cluster and angle, within sub-clusters for the strongest two."""
    strongest = torch.tensor([3, 0])
    coupling = _ray_coupling(6, 20, strongest, generator=make_generator(5), real_dtype=REAL)
    assert coupling.shape == (6, 4, 20)
    ray_sub = _ray_sub_index(20)
    for n in range(6):
        for a in range(4):
            assert sorted(coupling[n, a].tolist()) == list(range(20))
        if n in (0, 3):
            assert torch.equal(ray_sub[coupling[n]], ray_sub.expand(4, 20))
    # The four angles are coupled independently, and differently in every cluster.
    assert len({tuple(row.tolist()) for row in coupling.reshape(-1, 20)}) == 24
    free = coupling[[1, 2, 4, 5]]
    assert not torch.equal(ray_sub[free], ray_sub.expand_as(free))


def test_ray_coupling_stays_on_cpu_under_an_ambient_default_device() -> None:
    """The SSP prologue draws on CPU even inside ``with torch.device(...)``."""
    with torch.device("meta"):
        coupling = _ray_coupling(
            3, 20, torch.tensor([0, 1], device="cpu"), generator=make_generator(2), real_dtype=REAL
        )
    assert coupling.device.type == "cpu"


def test_los_links_put_their_first_cluster_on_the_los_zod_and_zoa() -> None:
    """Step 7: in LOS, ZOD follows the ZOA procedure with eq. 7.5-17 (TR 38.901 V17)."""
    runtime = RuntimeContext(device="cpu", dtype=torch.float64)
    los_rad = torch.tensor([0.3, 1.75, -2.6, 1.39], dtype=torch.float64)
    ncl, nray, lsp = calculate_lsps_uma_alternate(
        3.5e9,
        120.0,
        25.0,
        1.5,
        indoor_flag=0,
        has_los=1,
        los_angles_rad=los_rad,
        generator=make_generator(8),
        runtime=runtime,
    )
    ssp, _ = calculate_ssps_alternate_uma(
        ncl, nray, 1, 0, lsp, lsp.los_angles, generator=make_generator(9), runtime=runtime
    )
    aoa, aod, zoa, zod = ssp.c_angles[0].tolist()
    los_deg = torch.rad2deg(los_rad).tolist()
    assert (aod, zod, aoa, zoa) == pytest.approx(los_deg, abs=1e-9)
    assert lsp.mu_offset_zod == 0.0


def test_ray_zenith_angles_fold_into_0_to_180_degrees() -> None:
    """Step 7: a zenith in [180, 360] degrees becomes 360 - theta, keeping its azimuth."""
    deg = torch.tensor([-10.0, 0.0, 95.0, 180.0, 190.0, 350.0, 370.0], dtype=torch.float64)
    folded = torch.rad2deg(_fold_zenith_rad(torch.deg2rad(deg)))
    expected = torch.tensor([10.0, 0.0, 95.0, 180.0, 170.0, 10.0, 10.0], dtype=torch.float64)
    torch.testing.assert_close(folded, expected, atol=1e-9, rtol=0)
    g = make_generator(41)
    ncl, nray, lsp = calculate_lsps_uma_alternate(
        3.5e9,
        60.0,
        25.0,
        1.5,
        indoor_flag=1,
        has_los=0,
        los_angles_rad=torch.zeros(4, dtype=REAL),
        generator=g,
    )
    lsp.zsa = 52.0  # the widest ZSA spreads weak clusters well past the horizon
    ssp, _ = calculate_ssps_alternate_uma(ncl, nray, 0, 1, lsp, lsp.los_angles, generator=g)
    for zen in (ssp.zoa, ssp.zod):
        assert float(zen.min()) >= 0.0 and float(zen.max()) <= math.pi


def test_cphi_ctheta_receive_k_in_db() -> None:
    g = make_generator(17)
    ncl, nray, lsp = calculate_lsps_uma_alternate(
        3.5e9,
        80.0,
        25.0,
        1.5,
        indoor_flag=0,
        has_los=1,
        los_angles_rad=torch.zeros(4, dtype=REAL),
        generator=g,
    )
    lsp.k = 8.0
    raw, _ = calculate_ssps_raw_uma(
        ncl, nray, 1, 0, lsp, lsp.los_angles, generator=make_generator(19)
    )
    k_db = 10.0 * math.log10(lsp.k)
    assert raw.coef_aoa_main == pytest.approx((1.0 / c_phi(ncl, k_db, 1)) * 2.0 * (lsp.asa / 1.4))
    assert raw.coef_zoa_main == pytest.approx(-(1.0 / c_theta(ncl, k_db, 1)) * lsp.zsa)


def test_yn_uses_sigma_over_seven_std() -> None:
    """Yn uses sigma/7 as the normal-draw standard deviation.

    With zero x-bits the per-cluster offset reduces to Yn + los_angle, so the
    sigma/7 scaling of the injected normal is directly observable.
    """
    pn = torch.tensor([1.0, 0.5, 0.25], dtype=REAL)
    y = torch.tensor([1.0, 1.0, 1.0], dtype=REAL)
    asx = 14.0
    an, _ = _azimuth_cluster(
        pn,
        asx,
        1.0,
        x_bits=torch.zeros(3, dtype=REAL),
        y_norm=y,
        c_as=0.0,
        los_angle=0.0,
        los=0,
        alpha=_ALPHA_M.expand(3, 20),
    )
    # xn = -1, an_1 contributes -an_1; Yn = (14/7) * 1 = 2 added to each.
    expected_yn = asx / 7.0
    an_1 = (1.0 / 1.0) * 2.0 * (asx / 1.4) * torch.sqrt(-torch.log(pn / pn.max()))
    assert torch.allclose(an, -an_1 + expected_yn, atol=1e-12, rtol=0)


def test_ray_offsets_keep_full_precision_under_float64() -> None:
    """The Table 7.5-3 ray offsets must carry float64 decimals, not widened float32.

    ``_ALPHA_M`` is a module-level constant, so it is built once at import and a
    later ``configure(real=float64)`` cannot rebuild it. Binding it at ``REAL``
    froze the decimals at float32; the surrounding float64 arithmetic then widened
    those bits back out, which reads as a successful cast while leaving ~5e-9 rad
    of float32 rounding in every ray angle. Compare against the exact decimals.
    """
    # Every Table 7.5-3 entry is a 4-decimal literal, so an untouched float64 one
    # re-reads exactly from its own 4-decimal text; a float32 round trip does not.
    for v in _ALPHA_M.tolist():
        assert v == float(f"{v:.4f}")

    pn = torch.tensor([1.0], dtype=torch.float64)
    c_as = 2.0  # UMa NLOS c_ASD, the smallest of the cluster spreads
    _, a = _azimuth_cluster(
        pn,
        asx=1.0,
        c_t=1.0,
        x_bits=torch.zeros(1, dtype=torch.float64),
        y_norm=torch.zeros(1, dtype=torch.float64),
        c_as=c_as,
        los_angle=0.0,
        los=0,
        alpha=_ALPHA_M.expand(1, 20),
    )
    # pn/pn.max() == 1 => an_1 == 0 and an == 0, so the row is exactly c_as*alpha.
    assert a.dtype is torch.float64
    assert torch.equal(a[0], c_as * _ALPHA_M.to(torch.float64))
    for v in a[0].tolist():
        assert v == c_as * float(f"{v / c_as:.4f}")


# --------------------------------------------------------------------------- #
# O2I is Rayleigh: TR 38.901 Table 7.5-6 gives the UMa O2I K-factor as N/A, so
# an indoor link has no specular component and no LOS-only step may fire for it.
# --------------------------------------------------------------------------- #
_O2I_LOS_ANGLES = torch.tensor([0.3, 1.4, 0.6, 1.7], dtype=REAL)


def _link_draw(
    *, indoor: int, has_los: int, d2d: float, seed: int
) -> tuple[float, torch.Tensor, torch.Tensor]:
    """``(K, tau, pn_fin)`` for one link: the powers *after* the LOS spike step."""
    g = make_generator(seed)
    ncl, nray, lsp = calculate_lsps_uma_alternate(
        3.5e9,
        d2d,
        25.0,
        1.5,
        indoor_flag=indoor,
        has_los=has_los,
        los_angles_rad=_O2I_LOS_ANGLES,
        generator=g,
    )
    raw, _ = calculate_ssps_raw_uma(
        ncl, nray, has_los, indoor, lsp, torch.rad2deg(_O2I_LOS_ANGLES), generator=g
    )
    return lsp.k, raw.tau, raw.pn_fin


def test_o2i_cluster_powers_carry_no_specular_spike() -> None:
    """An O2I link's cluster powers must not depend on ``has_los``.

    The K-factor is N/A for O2I, so the delays and the powers an indoor link
    generates with ``has_los=1`` must equal the ones it generates with
    ``has_los=0``, and the first-cluster power fraction must stay at the
    exponential-decay level instead of the K/(K+1) LOS concentration.
    """
    frac_o2i_los, frac_o2i_nlos, frac_outdoor_los = [], [], []
    for seed in range(40, 60):
        k_los, tau_los, pn_los = _link_draw(indoor=1, has_los=1, d2d=120.0, seed=seed)
        k_nlos, tau_nlos, pn_nlos = _link_draw(indoor=1, has_los=0, d2d=120.0, seed=seed)
        assert k_los == 0.0 and k_nlos == 0.0, seed
        assert torch.equal(pn_los, pn_nlos), seed
        assert torch.equal(tau_los, tau_nlos), seed
        frac_o2i_los.append(float(pn_los[0] / pn_los.sum()))
        frac_o2i_nlos.append(float(pn_nlos[0] / pn_nlos.sum()))
        _, _, pn_out = _link_draw(indoor=0, has_los=1, d2d=120.0, seed=seed)
        frac_outdoor_los.append(float(pn_out[0] / pn_out.sum()))

    med = lambda v: float(torch.tensor(v, dtype=REAL).median())
    assert med(frac_o2i_los) == med(frac_o2i_nlos)
    assert med(frac_o2i_los) < 0.25
    # outdoor LOS keeps its specular concentration (K ~ 9 dB -> K/(K+1) ~ 0.89).
    assert med(frac_outdoor_los) > 0.8


def _pdp_dominant_tap_fraction(*, indoor: int, has_los: int, seed: int) -> float:
    """Peak PDP tap / total power for one native CIR link."""
    p = types.SimpleNamespace(
        runtime=RuntimeContext(device="cpu"),
        carrier_frequency_ghz=3.5,
        ue_speed_kmh=3.0,
        num_cells_site=3,
        num_cells=1,
        size_fft=1024,
        num_rx=2,
        num_tx=4,
        sampling_rate_mhz=122.88,
        site_height=25.0,
        antenna_bs=types.SimpleNamespace(num_n=2, num_m=1, sp_v=0.5, tilt_deg=6.0, num_p=2),
        antenna_ue=types.SimpleNamespace(num_n=1, num_m=1),
        subarray_v=1,
        subarray_h=1,
        slot_duration=0.5e-3,
        num_of_samples_per_slot=1,
        channel_release=18,
    )
    h_fd, _ = generate_cir_alternate_accel_uma(
        cast(SimParams, p),
        (seed, seed + 1, seed + 2),
        _O2I_LOS_ANGLES,
        150.0,
        1.5,
        indoor,
        has_los,
        0.1,
        152.0,
        0.0,
        150.0,
        0,
        True,
    )
    pdp = (torch.fft.ifft(h_fd, dim=0).abs() ** 2).sum(dim=(1, 2))
    return float(pdp.max() / pdp.sum())


def test_o2i_cir_has_no_dominant_los_tap() -> None:
    """The spike must not come back downstream: the CIR of an indoor LOS link
    has the same power-delay concentration as an indoor NLOS one, well below the
    outdoor LOS signature."""
    seeds = range(1000, 1012)

    def med(indoor: int, has_los: int) -> float:
        v = [_pdp_dominant_tap_fraction(indoor=indoor, has_los=has_los, seed=s) for s in seeds]
        return float(torch.tensor(v, dtype=REAL).median())

    o2i_los, o2i_nlos, outdoor_los = med(1, 1), med(1, 0), med(0, 1)
    assert o2i_los == pytest.approx(o2i_nlos, abs=0.05)
    assert o2i_los < 0.5
    assert outdoor_los > 0.8


# --------------------------------------------------------------------------- #
# TR 38.901 (7.5-16): theta_bar_ZOA is 90 deg for an O2I link, zoaLOS otherwise.
# --------------------------------------------------------------------------- #
def _zoa_cluster_angles(
    *, indoor: int, zoa_los_deg: float, seeds: range
) -> tuple[torch.Tensor, float]:
    """Cluster ZOA angles (degrees) pooled over ``seeds`` for NLOS links."""
    la_deg = torch.tensor([30.0, 100.0, 40.0, zoa_los_deg], dtype=REAL)
    pooled, offsets = [], []
    for seed in seeds:
        g = make_generator(seed)
        ncl, nray, lsp = calculate_lsps_uma_alternate(
            3.5e9,
            150.0,
            25.0,
            1.5,
            indoor_flag=indoor,
            has_los=0,
            los_angles_rad=torch.deg2rad(la_deg),
            generator=g,
        )
        ssp, _ = calculate_ssps_alternate_uma(ncl, nray, 0, indoor, lsp, la_deg, generator=g)
        pooled.append(ssp.c_angles[:, 2])
        raw, _ = calculate_ssps_raw_uma(
            ncl, nray, 0, indoor, lsp, la_deg, generator=make_generator(seed)
        )
        offsets.append(raw.theta_off)
    # both SSP entry points must agree on the offset they applied
    assert len(set(offsets)) == 1
    return torch.cat(pooled), offsets[0]


def _circ_mean_deg(x: torch.Tensor) -> float:
    """Circular mean in degrees — ``c_angles`` is wrapped into (-180, 180]."""
    z = torch.exp(1j * torch.deg2rad(x.to(torch.float64))).mean()
    return float(torch.rad2deg(torch.angle(z)))


@pytest.mark.parametrize("zoa_los_deg", [60.0, 120.0])
def test_zoa_offset_is_ninety_for_o2i_and_los_zoa_otherwise(zoa_los_deg: float) -> None:
    """An O2I link's ZOA clusters centre on 90 deg, an outdoor one's on zoaLOS.

    ``zoaLOS`` is 30 degrees away from 90, so the expected indoor and outdoor
    cluster-angle centres are distinguishable.
    """
    seeds = range(700, 740)
    o2i, o2i_off = _zoa_cluster_angles(indoor=1, zoa_los_deg=zoa_los_deg, seeds=seeds)
    out, out_off = _zoa_cluster_angles(indoor=0, zoa_los_deg=zoa_los_deg, seeds=seeds)
    assert o2i_off == 90.0
    assert out_off == zoa_los_deg

    m_o2i, m_out = _circ_mean_deg(o2i), _circ_mean_deg(out)
    assert abs(m_o2i - 90.0) < 5.0, m_o2i
    assert abs(m_o2i - zoa_los_deg) > 20.0, m_o2i
    assert abs(m_out - zoa_los_deg) < 5.0, m_out
    assert abs(m_out - 90.0) > 20.0, m_out


# --------------------------------------------------------------------------- #
# Draw-then-batch SSP parity (calculate_ssps_raw_uma + ssp_angles_uma_batched)
# --------------------------------------------------------------------------- #
def _coef(raw: SspRawDraw, field: str, dtype: torch.dtype | None = None) -> torch.Tensor:
    return torch.tensor([[float(getattr(raw, field))]], dtype=dtype or REAL)


def _angles_one_link(
    raw: SspRawDraw, neff_max: int, dtype: torch.dtype | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run ssp_angles_uma_batched for a single link padded to ``neff_max``."""
    dt = dtype or REAL
    nray = raw.nray
    ne = raw.neff

    def pad1(v: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(1, neff_max, dtype=dt)
        out[0, :ne] = v
        return out

    kappa = torch.zeros(1, neff_max, nray, dtype=dt)
    kappa[0, :ne] = raw.kappa
    coupling = torch.zeros(1, neff_max, 4, nray, dtype=torch.long)
    coupling[0, :ne] = raw.coupling
    mask = torch.zeros(1, neff_max, dtype=torch.bool)
    mask[0, :ne] = True
    c = lambda f: _coef(raw, f, dtype=dt)
    return ssp_angles_uma_batched(
        pn_fin=pad1(raw.pn_fin),
        cluster_mask=mask,
        bits_aoa=pad1(raw.bits_aoa),
        norm_aoa=pad1(raw.norm_aoa),
        bits_aod=pad1(raw.bits_aod),
        norm_aod=pad1(raw.norm_aod),
        bits_zoa=pad1(raw.bits_zoa),
        norm_zoa=pad1(raw.norm_zoa),
        bits_zod=pad1(raw.bits_zod),
        norm_zod=pad1(raw.norm_zod),
        coupling=coupling,
        kappa=kappa,
        coef_aoa_main=c("coef_aoa_main"),
        coef_aoa_y=c("coef_aoa_y"),
        c_aoa=c("c_aoa"),
        aoa_los=c("aoa_los"),
        coef_aod_main=c("coef_aod_main"),
        coef_aod_y=c("coef_aod_y"),
        c_aod=c("c_aod"),
        aod_los=c("aod_los"),
        coef_zoa_main=c("coef_zoa_main"),
        coef_zoa_y=c("coef_zoa_y"),
        c_zoa=c("c_zoa"),
        zoa_los=c("zoa_los"),
        theta_off=c("theta_off"),
        coef_zod_main=c("coef_zod_main"),
        coef_zod_y=c("coef_zod_y"),
        c_zod=c("c_zod"),
        zod_offset=c("zod_offset"),
        los_mask=torch.tensor([[bool(raw.los)]]),
        mu_x=c("mu_x"),
        sigma_x=c("sigma_x"),
    )


@pytest.mark.parametrize(
    "indoor,los,d2d,seed",
    [(0, 0, 150.0, 31), (0, 1, 80.0, 32), (1, 0, 60.0, 33), (1, 1, 45.0, 34)],
)
def test_ssp_raw_batched_matches_eager(indoor: int, los: int, d2d: float, seed: int) -> None:
    """``calculate_ssps_raw_uma`` + ``ssp_angles_uma_batched`` reproduce the eager
    ``calculate_ssps_alternate_uma`` SSP outputs (same RNG draw stream): same
    survivors, angles, XPR, powers."""
    los_ang = torch.tensor([0.3, 1.4, 0.6, 1.7], dtype=REAL)
    ge = make_generator(seed)
    ncl, nray, lsp = calculate_lsps_uma_alternate(
        3.5e9,
        d2d,
        25.0,
        1.5,
        indoor_flag=indoor,
        has_los=los,
        los_angles_rad=los_ang,
        generator=ge,
    )
    ssp, neff = calculate_ssps_alternate_uma(
        ncl, nray, los, indoor, lsp, torch.rad2deg(los_ang), generator=ge
    )

    gr = make_generator(seed)
    ncl2, nray2, lsp2 = calculate_lsps_uma_alternate(
        3.5e9,
        d2d,
        25.0,
        1.5,
        indoor_flag=indoor,
        has_los=los,
        los_angles_rad=los_ang,
        generator=gr,
    )
    raw, neff2 = calculate_ssps_raw_uma(
        ncl2, nray2, los, indoor, lsp2, torch.rad2deg(los_ang), generator=gr
    )
    assert neff2 == neff
    # batch with padding (+2) to also exercise the masked max / padded clusters.
    aod, aoa, zod, zoa, xpr = _angles_one_link(raw, neff + 2)
    assert torch.equal(aod[0, :neff], ssp.aod)
    assert torch.equal(aoa[0, :neff], ssp.aoa)
    assert torch.equal(zod[0, :neff], ssp.zod)
    assert torch.equal(zoa[0, :neff], ssp.zoa)
    # XPR uses torch.pow (transcendental); tolerance matches float32 precision.
    assert torch.allclose(xpr[0, :neff], ssp.xpr, atol=0, rtol=1e-5)
    assert torch.equal(raw.pn_stored, ssp.pn)
    assert torch.equal(raw.strongest, ssp.strongest)
    assert torch.equal(raw.tau, ssp.tau)

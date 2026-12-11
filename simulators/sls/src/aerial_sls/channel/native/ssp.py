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

"""Per-UE small-scale parameters for a single BS->UE link.

Generates the per-cluster delays, powers and departure/arrival angles (AOD, AOA,
ZOD, ZOA) plus the cross-polarization ratios, per 3GPP TR 38.901 §7.5. Consumed
by the per-link CIR generator.

The 3GPP scaling factors ``C_phi`` (Table 7.5-2) and ``C_theta`` (Table 7.5-4)
are re-exported here from :mod:`aerial_sls.shared.angle_spread`, their single
source of truth.

The function is decomposed into pure helpers (delays, powers, azimuth/zenith
cluster angles) so the deterministic 3GPP formulas can be validated exactly; the
full draw is otherwise validated structurally (the exact RNG stream is not
reproducible across implementations).

``C_phi`` and ``C_theta`` receive the Ricean K factor in dB and the per-cluster angle
spreading uses ``σ/7`` as the normal-draw standard deviation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from ...geometry.distance import unwrap_azim_angle_rad
from ...runtime import RuntimeContext
from ...shared.math import c_phi, c_theta
from .generation import _ray_sub_index
from .lsp import LspAlternate

__all__ = [
    "Ssp",
    "SspRawDraw",
    "c_phi",
    "c_theta",
    "calculate_ssps_alternate_uma",
    "calculate_ssps_raw_uma",
    "ssp_angles_uma_batched",
]

_CLUSTER_POWER_CUTOFF_DB = -25.0

# Table 7.5-3: ray offset angles within a cluster (rms spread normalized to 1).
# Keep exact decimal offsets in float64; kernels cast them to their input device and dtype.
_ALPHA_M = torch.tensor(
    [
        0.0447,
        -0.0447,
        0.1413,
        -0.1413,
        0.2492,
        -0.2492,
        0.3715,
        -0.3715,
        0.5129,
        -0.5129,
        0.6797,
        -0.6797,
        0.8844,
        -0.8844,
        1.1481,
        -1.1481,
        1.5195,
        -1.5195,
        2.1551,
        -2.1551,
    ],
    dtype=torch.float64,
    device="cpu",
)


@dataclass
class Ssp:
    """``SSP`` struct (per-cluster / per-ray small-scale parameters)."""

    tau: torch.Tensor  # (Neff,) surviving cluster delays [s], ascending
    aod: torch.Tensor  # (Neff, Nray) [rad]
    aoa: torch.Tensor  # (Neff, Nray) [rad]
    zod: torch.Tensor  # (Neff, Nray) [rad]
    zoa: torch.Tensor  # (Neff, Nray) [rad]
    pn: torch.Tensor  # (Neff,) cluster powers (pre-LOS-spike, normalized)
    strongest: torch.Tensor  # (2,) long, the two strongest clusters, split in step 11
    xpr: torch.Tensor  # (Neff, Nray) cross-pol ratios (linear)
    c_angles: torch.Tensor  # (Neff, 4) cluster [AOA AOD ZOA ZOD] in degrees


def _select_common(indoor: int, los: int, release: int = 19) -> dict[str, float]:
    """The indoor/LOS-selected cluster constants (Table 7.5-6 Part-1 for UMa).

    ``c_ASD`` is the only value here that Rel-19 changed; the rest are shared.
    """

    def pick(o2i: float, los_v: float, nlos_v: float) -> float:
        return o2i if indoor == 1 else (los_v if los == 1 else nlos_v)

    return {
        "rt": pick(2.2, 2.5, 2.3),
        "shad": pick(4.0, 3.0, 3.0),
        "cASD": pick(1.8, 3.58, 1.8) if release == 19 else pick(5.0, 5.0, 2.0),
        "cASA": pick(8.0, 11.0, 15.0),
        "cZSD": pick(3.0, 7.0, 7.0),
        "cZSA": pick(3.0, 7.0, 7.0),
        "muX": pick(9.0, 8.0, 7.0),
        "sigmaX": pick(5.0, 4.0, 3.0),
    }


def _delays(
    rt: float, ds: float, los: int, k: float, u_tau: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cluster delays. Returns ``(tau, tau2)`` (``tau2`` drives the powers)."""
    real_dtype = u_tau.dtype
    tau1 = -rt * ds * torch.log(u_tau)
    tau2 = torch.sort(tau1 - tau1.min()).values
    if los == 1:
        k_db = 10.0 * torch.log10(torch.as_tensor(k, dtype=real_dtype, device="cpu"))
        c_tau = 0.7705 - 0.0433 * k_db + 0.0002 * k_db**2 + 0.000017 * k_db**3
        tau = tau2 / c_tau
    else:
        tau = tau2
    return tau, tau2


def _powers(
    rt: float,
    ds: float,
    tau2: torch.Tensor,
    z_shadow: torch.Tensor,
    shad: float,
    los: int,
    k: float,
) -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor]:
    """Cluster powers. Returns ``(pn_stored, pn_fin, neff, survivors)``.

    ``pn_stored`` is the surviving normalized power (no LOS spike, the ``SSP.Pn``
    field); ``pn_fin`` adds the LOS power spike and drives the angle generation.
    ``survivors`` is the ``(ncl,)`` bool mask of the kept clusters, which selects
    their delays.

    Surviving clusters are deliberately NOT renormalized: TR 38.901 Step 6 says
    "the scaling factors need not be changed after cluster elimination".
    """
    zn = shad * z_shadow
    pn1 = torch.exp(-tau2 * (rt - 1.0) / (rt * ds)) * 10.0 ** (-0.1 * zn)
    pn1_norm = pn1 / pn1.sum()
    pn1_db = 10.0 * torch.log10(pn1_norm)
    pn2_db = pn1_db - pn1_db.max()
    surv = pn2_db > _CLUSTER_POWER_CUTOFF_DB
    if los == 1 and not bool(surv[0]):
        # The LOS ray rides on cluster 0, so a too-weak first cluster keeps its slot with no
        # diffuse power, as in gpu3gppchan.
        surv[0] = True
        pn1_norm = pn1_norm.clone()
        pn1_norm[0] = 0.0
    pn_fin = pn1_norm[surv]
    neff = int(surv.sum())
    pn_stored = pn_fin.clone()
    if los == 1:
        pn_fin = pn_fin / (1.0 + k)
        pn_fin = pn_fin.clone()
        pn_fin[0] = pn_fin[0] + k / (k + 1.0)
    return pn_stored, pn_fin, neff, surv


def _fold_zenith_rad(theta: torch.Tensor) -> torch.Tensor:
    """Fold zenith angles into ``[0, pi]``; step 7 maps ``[180, 360]`` deg to ``360 - theta``."""
    theta = torch.remainder(theta, 2.0 * math.pi)
    return torch.where(theta > math.pi, 2.0 * math.pi - theta, theta)


def _strongest_two(pn_stored: torch.Tensor) -> torch.Tensor:
    """Indices of the two strongest surviving clusters by diffuse power (step 11).

    Returns a ``(2,)`` long tensor, strongest first; a lone cluster fills both
    entries. The powers are the pre-K ones, as in gpu3gppchan.
    """
    if pn_stored.numel() == 1:
        return torch.zeros(2, dtype=torch.long, device=pn_stored.device)
    return torch.topk(pn_stored, 2).indices


def _ray_coupling(
    neff: int,
    nray: int,
    strongest: torch.Tensor,
    *,
    generator: torch.Generator | None,
    real_dtype: torch.dtype,
) -> torch.Tensor:
    """Step 8 random coupling of the rays within each cluster.

    Returns a ``(neff, 4, nray)`` long tensor: row ``[n, a]`` permutes the Table
    7.5-3 offsets of angle ``a`` (AOA, AOD, ZOA, ZOD) over the rays of cluster
    ``n``. The two ``strongest`` clusters permute only within each Table 7.5-5
    sub-cluster ray set, so every sub-cluster keeps its own offsets.
    """
    keys = torch.rand(neff, 4, nray, generator=generator, dtype=real_dtype, device="cpu")
    group = torch.zeros(neff, nray, dtype=torch.float64, device="cpu")
    group[strongest] = _ray_sub_index(nray).to(torch.float64)
    # Sorting by (group, key) shuffles each group; sorting by (group, ray) lists its rays in order.
    order = torch.argsort(2.0 * group[:, None, :] + keys.to(torch.float64), dim=-1)
    ray = torch.arange(nray, dtype=torch.float64, device="cpu")
    rays = torch.argsort(2.0 * group + ray / nray, dim=-1)
    coupling = torch.empty_like(order)
    coupling.scatter_(-1, rays[:, None, :].expand_as(order), order)
    return coupling


def _azimuth_cluster(
    pn_fin: torch.Tensor,
    asx: float,
    c_t: float,
    x_bits: torch.Tensor,
    y_norm: torch.Tensor,
    c_as: float,
    los_angle: float,
    los: int,
    alpha: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """AOA/AOD per-cluster (``…n``) and per-ray angles, in degrees.

    ``alpha`` holds each ray's ``(neff, nray)`` Table 7.5-3 offset after coupling.
    """
    an_1 = (1.0 / c_t) * 2.0 * (asx / 1.4) * torch.sqrt(-torch.log(pn_fin / pn_fin.max()))
    xn = 2.0 * x_bits - 1.0
    yn = (asx / 7.0) * y_norm
    if los == 0:
        an = xn * an_1 + yn + los_angle
    else:
        an = (xn * an_1 + yn) - (xn[0] * an_1[0] + yn[0] - los_angle)
    a = an.unsqueeze(1) + c_as * alpha.to(an.device, an.dtype)
    return an, a


def _zenith_cluster(
    pn_fin: torch.Tensor,
    zsx: float,
    c_h: float,
    x_bits: torch.Tensor,
    y_norm: torch.Tensor,
    c_zs: float,
    los_angle: float,
    los: int,
    offset: float,
    alpha: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """ZOA/ZOD per-cluster (``…n``) and per-ray angles, in degrees.

    A LOS link puts its first cluster on ``los_angle`` (eq. 7.5-17, which step 7
    applies to ZOD too); otherwise ``offset`` is the per-cluster mean, the
    (7.5-16) ``theta_bar_ZOA`` or the (7.5-19) ``zodLOS + mu_offset_ZOD``.
    ``alpha`` holds each ray's ``(neff, nray)`` Table 7.5-3 offset after coupling.
    """
    zn_1 = -(1.0 / c_h) * zsx * torch.log(pn_fin / pn_fin.max())
    xn = 2.0 * x_bits - 1.0
    yn = (zsx / 7.0) * y_norm
    if los == 1:
        zn = (xn * zn_1 + yn) - (xn[0] * zn_1[0] + yn[0] - los_angle)
    else:
        zn = xn * zn_1 + yn + offset
    z = zn.unsqueeze(1) + c_zs * alpha.to(zn.device, zn.dtype)
    return zn, z


def calculate_ssps_alternate_uma(
    ncl: int,
    nray: int,
    has_los: int,
    indoor: int,
    lsp: LspAlternate,
    los_angles_deg: torch.Tensor,
    *,
    generator: torch.Generator | None = None,
    u_tau: torch.Tensor | None = None,
    z_shadow: torch.Tensor | None = None,
    release: int = 19,
    runtime: RuntimeContext | None = None,
) -> tuple[Ssp, int]:
    """Generate :class:`Ssp` for a single link; returns ``(SSP, Ncl_eff)``.

    ``los_angles_deg`` is ``[aodLOS, zodLOS, aoaLOS, zoaLOS]`` in degrees.
    ``u_tau`` / ``z_shadow`` (the delay/power draws) may be injected for exact
    validation; the angle draws always come from ``generator``.

    Args:
        ncl: Full cluster count.
        nray: Rays per cluster, normally 20.
        has_los: One for LOS propagation, otherwise zero.
        indoor: One for an indoor UE, otherwise zero.
        lsp: Scalar LSP values and UE orientation for this link.
        los_angles_deg: Real (4,) departure and arrival azimuth/zenith angles, degrees.
        generator: Optional CPU generator for delay, power, angle, and XPR draws.
        release: TR 38.901 revision, 18 or 19.
        runtime: Optional placement and precision context; defaults to CPU float32.
        u_tau: Optional injected real (ncl,) uniform delay draws.
        z_shadow: Optional injected real (ncl,) Gaussian shadowing draws.

    Returns:
        Tuple of SSP tensors on CPU in the selected precision and surviving cluster count; ray
        tensors have shape (surviving_clusters, nray).
    """
    runtime = runtime or RuntimeContext(device="cpu")
    real_dtype = runtime.real_dtype
    la = torch.as_tensor(los_angles_deg, dtype=real_dtype, device="cpu")
    aod_los, zod_los, aoa_los, zoa_los = (float(la[0]), float(la[1]), float(la[2]), float(la[3]))

    cp = _select_common(int(indoor), int(has_los), release)
    # TR 38.901 Table 7.5-6 marks the UMa O2I K-factor N/A: an O2I link has no
    # specular component, so no LOS-only step (C_tau delay scaling, K power
    # spike, C_phi/C_theta K correction, AOA/AOD/ZOA anchoring) may fire for it.
    los = int(has_los) * (1 - int(indoor))
    k = lsp.k

    if u_tau is None:
        u_tau = torch.rand(ncl, generator=generator, dtype=real_dtype, device="cpu")
    if z_shadow is None:
        z_shadow = torch.randn(ncl, generator=generator, dtype=real_dtype, device="cpu")

    tau, tau2 = _delays(cp["rt"], lsp.ds, los, k, u_tau)
    pn_stored, pn_fin, neff, survivors = _powers(
        cp["rt"], lsp.ds, tau2, z_shadow, cp["shad"], los, k
    )
    tau = tau[survivors]
    strongest = _strongest_two(pn_stored)
    coupling = _ray_coupling(neff, nray, strongest, generator=generator, real_dtype=real_dtype)
    alpha = _ALPHA_M[coupling]  # (neff, 4, nray) offsets of AOA, AOD, ZOA, ZOD

    def _bits() -> torch.Tensor:
        return torch.randint(0, 2, (neff,), generator=generator, device="cpu").to(real_dtype)

    def _norm() -> torch.Tensor:
        return torch.randn(neff, generator=generator, dtype=real_dtype, device="cpu")

    # Scaling helpers expect K in dB and ignore it when the LOS correction is disabled.
    k_for_c = 10.0 * math.log10(float(k)) if los == 1 else float("-inf")
    ct = c_phi(ncl, k_for_c, los)
    ch = c_theta(ncl, k_for_c, los)

    aoan, aoa = _azimuth_cluster(
        pn_fin, lsp.asa, ct, _bits(), _norm(), cp["cASA"], aoa_los, los, alpha[:, 0]
    )
    aodn, aod = _azimuth_cluster(
        pn_fin, lsp.asd, ct, _bits(), _norm(), cp["cASD"], aod_los, los, alpha[:, 1]
    )

    # (7.5-16): theta_bar_ZOA is 90 deg for an O2I link, zoaLOS otherwise.
    theta_off = 90.0 if indoor == 1 else zoa_los
    zoan, zoa = _zenith_cluster(
        pn_fin,
        lsp.zsa,
        ch,
        _bits(),
        _norm(),
        cp["cZSA"],
        zoa_los,
        los,
        theta_off,
        alpha=alpha[:, 2],
    )
    zod_offset = zod_los + lsp.mu_offset_zod
    zodn, zod = _zenith_cluster(
        pn_fin,
        lsp.zsd,
        ch,
        _bits(),
        _norm(),
        (3.0 / 8.0) * 10.0**lsp.mu_zsd_tot,
        zod_offset,
        los,
        zod_offset,
        alpha=alpha[:, 3],
    )

    aod, aoa = unwrap_azim_angle_rad(torch.deg2rad(torch.stack([aod, aoa])))
    zod, zoa = _fold_zenith_rad(torch.deg2rad(torch.stack([zod, zoa])))

    kappa_app = cp["muX"] + cp["sigmaX"] * torch.randn(
        neff, nray, generator=generator, dtype=real_dtype, device="cpu"
    )
    xpr = 10.0 ** (0.1 * kappa_app)

    cluster = torch.stack([aoan, aodn, zoan, zodn], dim=1)  # (Neff, 4) in degrees
    c_angles = torch.rad2deg(unwrap_azim_angle_rad(torch.deg2rad(cluster)))

    ssp = Ssp(
        tau=tau,
        aod=aod,
        aoa=aoa,
        zod=zod,
        zoa=zoa,
        pn=pn_stored,
        strongest=strongest,
        xpr=xpr,
        c_angles=c_angles,
    )
    return ssp, neff


# =========================================================================== #
# Draw-then-batch SSP (separate the order-sensitive RNG draws from the math)
# =========================================================================== #


@dataclass
class SspRawDraw:
    """One link's *raw* SSP draws + per-link scalar coefficients.

    Produced by :func:`calculate_ssps_raw_uma` in strict RNG-draw order so the
    global stream is bit-identical to :func:`calculate_ssps_alternate_uma`; the
    expensive per-cluster/per-ray *angle math* (the ``_azimuth_cluster`` /
    ``_zenith_cluster`` grids + ``xpr`` + delay/spread couplings) is deferred to
    :func:`ssp_angles_uma_batched`, which runs once over a padded link chunk.

    Every quantity that the eager path computes with **Python float** arithmetic
    on the scalar LSP/angle-spread values (the ``(σ/7)**2`` spreads, the
    ``(1/Cφ)·2·(AS/1.4)`` coefficients, …) is pre-computed here with the *same*
    Python ops and stored as a float, so the batched kernel only runs ``torch``
    on the per-cluster/ray tensors — bit-for-bit identical to the eager grids
    (notably avoiding the ~1-ULP Python-``pow`` vs torch-``pow`` divergence).
    ``pn_fin`` (post-LOS-spike, drives the spreads) and ``pn_stored`` (the
    surviving ``SSP.Pn`` field) are taken straight from the sequential
    :func:`_powers`, so the masked batched ``max`` reduction never perturbs them.
    """

    neff: int
    nray: int
    tau: torch.Tensor  # (Neff,) surviving cluster delays [s], ascending
    pn_stored: torch.Tensor  # (Neff,) surviving cluster powers (SSP.Pn)
    strongest: torch.Tensor  # (2,) long, the two strongest clusters, split in step 11
    coupling: torch.Tensor  # (Neff, 4, Nray) long, step-8 offset order of AOA, AOD, ZOA, ZOD
    pn_fin: torch.Tensor  # (Neff,) post-LOS-spike powers (angle spreads)
    # raw per-cluster angle draws (Neff,)
    bits_aoa: torch.Tensor
    norm_aoa: torch.Tensor
    bits_aod: torch.Tensor
    norm_aod: torch.Tensor
    bits_zoa: torch.Tensor
    norm_zoa: torch.Tensor
    bits_zod: torch.Tensor
    norm_zod: torch.Tensor
    kappa: torch.Tensor  # (Neff, Nray) XPR normal draw
    # per-link scalar coefficients (Python floats, mirror the eager expressions)
    coef_aoa_main: float
    coef_aoa_y: float
    c_aoa: float
    aoa_los: float
    coef_aod_main: float
    coef_aod_y: float
    c_aod: float
    aod_los: float
    coef_zoa_main: float
    coef_zoa_y: float
    c_zoa: float
    zoa_los: float
    theta_off: float
    coef_zod_main: float
    coef_zod_y: float
    c_zod: float
    zod_offset: float
    los: int
    mu_x: float
    sigma_x: float


def calculate_ssps_raw_uma(
    ncl: int,
    nray: int,
    has_los: int,
    indoor: int,
    lsp: LspAlternate,
    los_angles_deg: torch.Tensor,
    *,
    generator: torch.Generator | None = None,
    release: int = 19,
    runtime: RuntimeContext | None = None,
) -> tuple[SspRawDraw, int]:
    """Draw + size-determining prologue of :func:`calculate_ssps_alternate_uma`.

    Replays the **exact** RNG-draw sequence (``u_tau`` → ``z_shadow`` → the four
    ``[bits, norm]`` cluster-angle pairs → ``kappa``) and the cheap delay/power
    computation needed to fix ``Neff`` (the survivor count gates every later draw
    size), then returns the raw draws + scalar coefficients in a
    :class:`SspRawDraw`. The heavy angle math is left to
    :func:`ssp_angles_uma_batched`. Bit-identical draw order to the eager path.

    Args:
        ncl: Full cluster count.
        nray: Rays per cluster, normally 20.
        has_los: One for LOS propagation, otherwise zero.
        indoor: One for an indoor UE, otherwise zero.
        lsp: Scalar LSP values and UE orientation for this link.
        los_angles_deg: Real (4,) departure and arrival azimuth/zenith angles, degrees.
        generator: Optional CPU generator for delay, power, angle, and XPR draws.
        release: TR 38.901 revision, 18 or 19.
        runtime: Optional placement and precision context; defaults to CPU float32.

    Returns:
        Tuple of raw CPU SSP draws in the selected precision and surviving cluster count, for
        subsequent batched angle calculation.
    """
    runtime = runtime or RuntimeContext(device="cpu")
    real_dtype = runtime.real_dtype
    la = torch.as_tensor(los_angles_deg, dtype=real_dtype, device="cpu")
    aod_los, zod_los, aoa_los, zoa_los = (float(la[0]), float(la[1]), float(la[2]), float(la[3]))

    cp = _select_common(int(indoor), int(has_los), release)
    # O2I carries no specular component (see :func:`calculate_ssps_alternate_uma`).
    los = int(has_los) * (1 - int(indoor))
    k = lsp.k

    u_tau = torch.rand(ncl, generator=generator, dtype=real_dtype, device="cpu")
    z_shadow = torch.randn(ncl, generator=generator, dtype=real_dtype, device="cpu")

    tau, tau2 = _delays(cp["rt"], lsp.ds, los, k, u_tau)
    pn_stored, pn_fin, neff, survivors = _powers(
        cp["rt"], lsp.ds, tau2, z_shadow, cp["shad"], los, k
    )
    tau = tau[survivors]
    strongest = _strongest_two(pn_stored)
    coupling = _ray_coupling(neff, nray, strongest, generator=generator, real_dtype=real_dtype)

    def _bits() -> torch.Tensor:
        return torch.randint(0, 2, (neff,), generator=generator, device="cpu").to(real_dtype)

    def _norm() -> torch.Tensor:
        return torch.randn(neff, generator=generator, dtype=real_dtype, device="cpu")

    bits_aoa, norm_aoa = _bits(), _norm()
    bits_aod, norm_aod = _bits(), _norm()
    bits_zoa, norm_zoa = _bits(), _norm()
    bits_zod, norm_zod = _bits(), _norm()
    kappa = torch.randn(neff, nray, generator=generator, dtype=real_dtype, device="cpu")

    k_for_c = 10.0 * math.log10(float(k)) if los == 1 else float("-inf")
    ct = c_phi(ncl, k_for_c, los)
    ch = c_theta(ncl, k_for_c, los)
    # (7.5-16): theta_bar_ZOA is 90 deg for an O2I link, zoaLOS otherwise.
    theta_off = 90.0 if int(indoor) == 1 else zoa_los
    zod_offset = zod_los + lsp.mu_offset_zod

    raw = SspRawDraw(
        neff=neff,
        nray=nray,
        tau=tau,
        pn_stored=pn_stored,
        strongest=strongest,
        coupling=coupling,
        pn_fin=pn_fin,
        bits_aoa=bits_aoa,
        norm_aoa=norm_aoa,
        bits_aod=bits_aod,
        norm_aod=norm_aod,
        bits_zoa=bits_zoa,
        norm_zoa=norm_zoa,
        bits_zod=bits_zod,
        norm_zod=norm_zod,
        kappa=kappa,
        # azimuth coefficients (mirror `_azimuth_cluster`, Python float arithmetic)
        coef_aoa_main=(1.0 / ct) * 2.0 * (lsp.asa / 1.4),
        coef_aoa_y=lsp.asa / 7.0,
        c_aoa=cp["cASA"],
        aoa_los=aoa_los,
        coef_aod_main=(1.0 / ct) * 2.0 * (lsp.asd / 1.4),
        coef_aod_y=lsp.asd / 7.0,
        c_aod=cp["cASD"],
        aod_los=aod_los,
        # zenith coefficients (mirror `_zenith_cluster`)
        coef_zoa_main=-(1.0 / ch) * lsp.zsa,
        coef_zoa_y=lsp.zsa / 7.0,
        c_zoa=cp["cZSA"],
        zoa_los=zoa_los,
        theta_off=theta_off,
        coef_zod_main=-(1.0 / ch) * lsp.zsd,
        coef_zod_y=lsp.zsd / 7.0,
        c_zod=(3.0 / 8.0) * 10.0**lsp.mu_zsd_tot,
        zod_offset=zod_offset,
        los=los,
        mu_x=cp["muX"],
        sigma_x=cp["sigmaX"],
    )
    return raw, neff


def _azimuth_batched(
    pn_fin: torch.Tensor,
    pn_max: torch.Tensor,
    coef_main: torch.Tensor,
    coef_y: torch.Tensor,
    c_as: torch.Tensor,
    los_angle: torch.Tensor,
    x_bits: torch.Tensor,
    y_norm: torch.Tensor,
    los_mask: torch.Tensor,
    alpha: torch.Tensor,
) -> torch.Tensor:
    """Batched ``_azimuth_cluster`` ray-angle grid (degrees), leading ``link`` dim.

    All scalar coefficients arrive pre-computed as ``(L, 1)`` tensors; only the
    per-cluster/ray ``torch`` ops run here — identical to the eager grid. Returns
    ``a`` of shape ``(L, N, nray)``.
    """
    an_1 = coef_main * torch.sqrt(-torch.log(pn_fin / pn_max))  # (L, N)
    xn = 2.0 * x_bits - 1.0
    yn = coef_y * y_norm
    base = xn * an_1 + yn
    anchor = base[:, 0:1]
    an = torch.where(los_mask, base - (anchor - los_angle), base + los_angle)
    return an[:, :, None] + c_as[:, :, None] * alpha


def _zenith_batched(
    pn_fin: torch.Tensor,
    pn_max: torch.Tensor,
    coef_main: torch.Tensor,
    coef_y: torch.Tensor,
    c_zs: torch.Tensor,
    los_angle: torch.Tensor,
    offset: torch.Tensor,
    x_bits: torch.Tensor,
    y_norm: torch.Tensor,
    los_mask: torch.Tensor,
    alpha: torch.Tensor,
) -> torch.Tensor:
    """Batched ``_zenith_cluster`` ray-angle grid (degrees), leading ``link`` dim.

    LOS links put their first cluster on ``los_angle``; the rest take ``offset``
    as the per-cluster mean. Returns ``z`` of shape ``(L, N, nray)``.
    """
    zn_1 = coef_main * torch.log(pn_fin / pn_max)
    xn = 2.0 * x_bits - 1.0
    yn = coef_y * y_norm
    base = xn * zn_1 + yn
    anchor = base[:, 0:1]
    zn = torch.where(los_mask, base - (anchor - los_angle), base + offset)
    return zn[:, :, None] + c_zs[:, :, None] * alpha


def ssp_angles_uma_batched(
    *,
    pn_fin: torch.Tensor,
    cluster_mask: torch.Tensor,
    bits_aoa: torch.Tensor,
    norm_aoa: torch.Tensor,
    bits_aod: torch.Tensor,
    norm_aod: torch.Tensor,
    bits_zoa: torch.Tensor,
    norm_zoa: torch.Tensor,
    bits_zod: torch.Tensor,
    norm_zod: torch.Tensor,
    coupling: torch.Tensor,
    kappa: torch.Tensor,
    coef_aoa_main: torch.Tensor,
    coef_aoa_y: torch.Tensor,
    c_aoa: torch.Tensor,
    aoa_los: torch.Tensor,
    coef_aod_main: torch.Tensor,
    coef_aod_y: torch.Tensor,
    c_aod: torch.Tensor,
    aod_los: torch.Tensor,
    coef_zoa_main: torch.Tensor,
    coef_zoa_y: torch.Tensor,
    c_zoa: torch.Tensor,
    zoa_los: torch.Tensor,
    theta_off: torch.Tensor,
    coef_zod_main: torch.Tensor,
    coef_zod_y: torch.Tensor,
    c_zod: torch.Tensor,
    zod_offset: torch.Tensor,
    los_mask: torch.Tensor,
    mu_x: torch.Tensor,
    sigma_x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched SSP angle + XPR math over a padded link chunk (leading ``L`` dim).

    ``L`` is the link count, ``N`` the padded cluster count, and ``nray`` the
    rays per cluster (20). All inputs must share ``pn_fin``'s device. Real
    tensors must share its floating dtype; scalar coefficients are stacked
    from :class:`SspRawDraw` as ``(L, 1)`` tensors. Real clusters are
    bit-for-bit identical to the eager
    :func:`calculate_ssps_alternate_uma`; padded clusters (``~cluster_mask``)
    hold non-finite junk that the batched channel build masks out.

    Args:
        pn_fin: Real ``(L, N)`` linear cluster powers after adding the LOS spike.
        cluster_mask: Boolean ``(L, N)`` mask selecting surviving clusters.
        bits_aoa: Real ``(L, N)`` zero/one sign draws for arrival azimuths.
        norm_aoa: Real ``(L, N)`` standard-normal arrival-azimuth draws.
        bits_aod: Real ``(L, N)`` zero/one sign draws for departure azimuths.
        norm_aod: Real ``(L, N)`` standard-normal departure-azimuth draws.
        bits_zoa: Real ``(L, N)`` zero/one sign draws for arrival zeniths.
        norm_zoa: Real ``(L, N)`` standard-normal arrival-zenith draws.
        bits_zod: Real ``(L, N)`` zero/one sign draws for departure zeniths.
        norm_zod: Real ``(L, N)`` standard-normal departure-zenith draws.
        coupling: Int64 ``(L, N, 4, nray)`` step-8 ray-offset indices, ordered
            AOA, AOD, ZOA, ZOD on axis 2. Each entry indexes the 20 normalized
            offsets of Table 7.5-3; each angle's ray axis is a permutation of
            ``0..19`` for a surviving cluster.
        kappa: Real ``(L, N, nray)`` standard-normal XPR draws.
        coef_aoa_main: Real ``(L, 1)`` arrival-azimuth power-spread coefficient
            ``2*ASA/(1.4*C_phi)`` in degrees.
        coef_aoa_y: Real ``(L, 1)`` arrival-azimuth normal-draw scale ``ASA/7``
            in degrees.
        c_aoa: Real ``(L, 1)`` arrival-azimuth ray-offset scale in degrees.
        aoa_los: Real ``(L, 1)`` LOS arrival azimuths in degrees.
        coef_aod_main: Real ``(L, 1)`` departure-azimuth power-spread coefficient
            ``2*ASD/(1.4*C_phi)`` in degrees.
        coef_aod_y: Real ``(L, 1)`` departure-azimuth normal-draw scale ``ASD/7``
            in degrees.
        c_aod: Real ``(L, 1)`` departure-azimuth ray-offset scale in degrees.
        aod_los: Real ``(L, 1)`` LOS departure azimuths in degrees.
        coef_zoa_main: Real ``(L, 1)`` arrival-zenith power-spread coefficient
            ``-ZSA/C_theta`` in degrees.
        coef_zoa_y: Real ``(L, 1)`` arrival-zenith normal-draw scale ``ZSA/7``
            in degrees.
        c_zoa: Real ``(L, 1)`` arrival-zenith ray-offset scale in degrees.
        zoa_los: Real ``(L, 1)`` LOS arrival zeniths in degrees.
        theta_off: Real ``(L, 1)`` NLOS arrival-zenith means in degrees;
            90 for indoor links, otherwise the LOS arrival zenith.
        coef_zod_main: Real ``(L, 1)`` departure-zenith power-spread coefficient
            ``-ZSD/C_theta`` in degrees.
        coef_zod_y: Real ``(L, 1)`` departure-zenith normal-draw scale ``ZSD/7``
            in degrees.
        c_zod: Real ``(L, 1)`` departure-zenith ray-offset scale in degrees.
        zod_offset: Real ``(L, 1)`` LOS departure zenith plus the mean ZOD offset
            in degrees; used for both LOS anchoring and the NLOS mean.
        los_mask: Boolean ``(L, 1)`` mask selecting LOS links.
        mu_x: Real ``(L, 1)`` mean cross-polarization ratio in dB.
        sigma_x: Real ``(L, 1)`` cross-polarization-ratio standard deviation in dB.

    Returns:
        Tuple ``(aod, aoa, zod, zoa, xpr)`` of real ``(L, N, nray)`` tensors
        on the input device and dtype: departure azimuth and arrival azimuth
        in radians in ``(-pi, pi]``, departure zenith and arrival zenith in
        radians in ``[0, pi]``, and the dimensionless linear cross-polarization
        power ratio. Only entries selected by ``cluster_mask`` are valid.
    """
    dev = pn_fin.device
    alpha = _ALPHA_M.to(dev, pn_fin.dtype)[coupling]  # (L, N, 4, nray)
    # max over surviving clusters: pad with 0 (< every positive power) so the
    # masked ``max`` equals the eager per-link max bit-for-bit.
    pn_safe = torch.where(cluster_mask, pn_fin, torch.zeros((), dtype=pn_fin.dtype, device=dev))
    pn_max = pn_safe.max(dim=1, keepdim=True).values

    a_aoa = _azimuth_batched(
        pn_fin,
        pn_max,
        coef_aoa_main,
        coef_aoa_y,
        c_aoa,
        aoa_los,
        bits_aoa,
        norm_aoa,
        los_mask,
        alpha[:, :, 0],
    )
    a_aod = _azimuth_batched(
        pn_fin,
        pn_max,
        coef_aod_main,
        coef_aod_y,
        c_aod,
        aod_los,
        bits_aod,
        norm_aod,
        los_mask,
        alpha[:, :, 1],
    )
    z_zoa = _zenith_batched(
        pn_fin,
        pn_max,
        coef_zoa_main,
        coef_zoa_y,
        c_zoa,
        zoa_los,
        theta_off,
        bits_zoa,
        norm_zoa,
        los_mask,
        alpha[:, :, 2],
    )
    z_zod = _zenith_batched(
        pn_fin,
        pn_max,
        coef_zod_main,
        coef_zod_y,
        c_zod,
        zod_offset,
        zod_offset,
        bits_zod,
        norm_zod,
        los_mask,
        alpha[:, :, 3],
    )

    aoa = unwrap_azim_angle_rad(torch.deg2rad(a_aoa))
    aod = unwrap_azim_angle_rad(torch.deg2rad(a_aod))
    zoa = _fold_zenith_rad(torch.deg2rad(z_zoa))
    zod = _fold_zenith_rad(torch.deg2rad(z_zod))

    kappa_app = mu_x[:, :, None] + sigma_x[:, :, None] * kappa
    xpr = 10.0 ** (0.1 * kappa_app)
    return aod, aoa, zod, zoa, xpr

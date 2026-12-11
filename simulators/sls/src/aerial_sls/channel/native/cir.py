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

"""Per-link / per-UE CIR orchestration.

Thin wrappers that drive
:func:`~aerial_sls.channel.native.generation.channel_generation_uma_accel`:

- :func:`generate_cirs_ue_accel` (loop over cells for one UE, producing the
  serving + interfering CIRs).
- :func:`generate_cir_alternate_accel_uma` (per BS->UE link: reseed RNG, draw
  the alternate LSPs + SSPs, build the CIR, convert to frequency domain; the
  SSP-then-CIR shim is folded in here).

:func:`generate_cirs_ue_accel` returns ``H`` of shape
``(numCells, sizeFFT, numRx, numTx)`` (complex) and ``accel``, a list of per-cell
:class:`~aerial_sls.channel.native.generation.LinkState` (``None`` for cells not
generated).

The drop draws each link's LSP normals
once per site, spatially correlated between UEs, so co-sited sectors share LSPs
and the path loss applies the same SF; it also draws one array orientation per
UE, shared by all of its links. Each link then reseeds fresh
``torch.Generator`` objects from two per-drop seeds: its site's SSP seed drives
TR 38.901 steps 5-9, so co-sited sectors share clusters and rays, and its
cell's seed drives the step-10 initial phases.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, SupportsFloat

import torch

from ...runtime import RuntimeContext
from ...shared.math import make_generator
from ...sim_params import SimParams
from .generation import (
    _C_LIGHT,
    BatchedLinkInputs,
    LinkState,
    _build_taps,
    channel_generation_uma_accel,
    channel_generation_uma_accel_batched,
    cir_to_frequency,
)
from .lsp import calculate_lsps_uma_alternate
from .ssp import (
    SspRawDraw,
    calculate_ssps_alternate_uma,
    calculate_ssps_raw_uma,
    ssp_angles_uma_batched,
)

if TYPE_CHECKING:
    from .uma import AttachPrep


__all__ = [
    "generate_cir_alternate_accel_uma",
    "generate_cirs_ue_accel",
]


def _bs_downtilt(p: SimParams) -> float:
    assert p.antenna_bs.tilt_deg is not None
    return float(p.antenna_bs.tilt_deg)


def _ue_speed_kmh(
    ue_speed_kmh: SupportsFloat | list[float] | tuple[float, ...] | torch.Tensor, indoor_flag: int
) -> float:
    """Select the UE speed (``Params.ueSpeedKmh`` may be scalar or [indoor, outdoor])."""
    if isinstance(ue_speed_kmh, (tuple, list, torch.Tensor)):
        vals = list(ue_speed_kmh) if not torch.is_tensor(ue_speed_kmh) else ue_speed_kmh.tolist()
        if len(vals) == 2:
            return float(vals[0]) if indoor_flag == 1 else float(vals[1])
        if len(vals) == 1:
            return float(vals[0])
        raise ValueError(f"ueSpeedKmh must have length 1 or 2, got {len(vals)}.")
    return float(ue_speed_kmh)


def _seed_triple(linkseed: Sequence[int] | torch.Tensor) -> tuple[int, int, int]:
    """Return ``(lsp_seed, ssp_seed, phase_seed)``; a shared seed would replay one stream."""
    if torch.is_tensor(linkseed):
        values = [int(v) for v in linkseed.reshape(-1).tolist()]
    elif isinstance(linkseed, Sequence) and not isinstance(linkseed, (str, bytes)):
        values = [int(v) for v in linkseed]
    else:
        raise ValueError(
            f"linkseed must be three distinct seeds (LSP, SSP, phase), got {[linkseed]!r}."
        )
    if len(values) != 3 or len(set(values)) != 3:
        raise ValueError(
            f"linkseed must be three distinct seeds (LSP, SSP, phase), got {values!r}."
        )
    return values[0], values[1], values[2]


def _stage_generator(seed: int, generator: torch.Generator | None) -> torch.Generator:
    """Return the CPU generator for one stage of the scalar/ragged LSP/SSP prologue."""
    if generator is not None:
        if generator.device.type != "cpu":
            raise ValueError(
                "Native LSP/SSP generation requires a CPU generator; "
                f"got generator on {generator.device}."
            )
        return generator
    return make_generator(seed, device="cpu")


def generate_cir_alternate_accel_uma(
    p: SimParams,
    linkseed: Sequence[int] | torch.Tensor,
    los_angles: torch.Tensor,
    dist2d: float,
    h_ue: float,
    indoor_flag: int,
    has_los: int,
    dot: float,
    dist3d: float,
    d2d_in: float,
    d2d_out: float,
    islot: int,
    switch_acceleration: bool = True,
    *,
    generator: torch.Generator | None = None,
    ue_orient: torch.Tensor | None = None,
    xi: torch.Tensor | None = None,
    delay_offset: float = 0.0,
) -> tuple[torch.Tensor, LinkState | None]:
    """One BS->UE link CIR in the frequency domain.

    ``linkseed`` is the link's distinct ``(lsp_seed, ssp_seed, phase_seed)`` triple.
    ``ue_orient`` is the UE's ``[bearing, downtilt, slant]`` in radians, and
    ``xi`` the link's ``(7,)`` LSP normals from
    :func:`~aerial_sls.channel.native.lsp.draw_lsp_normals`; the LSP stream
    draws whichever is omitted for this link alone.
    ``los_angles`` is ``[aodLOS, zodLOS, aoaLOS, zoaLOS]`` in **radians**.
    ``delay_offset`` is the link's absolute delay in seconds, added to every tap.
    ``dist3d`` / ``d2d_in`` / ``d2d_out`` are accepted for compatibility
    and are unused by the CIR math. Returns
    ``(H_fd, accel)`` with ``H_fd`` of shape ``(sizeFFT, numRx, numTx)``.
    """
    runtime = p.runtime
    real_dtype = runtime.real_dtype
    inp = p
    fc_hz = inp.carrier_frequency_ghz * 1e9
    fs_hz = p.sampling_rate_mhz * 1e6
    ue_speed = _ue_speed_kmh(inp.ue_speed_kmh, indoor_flag)

    # Separate LSP, SSP and initial-phase streams; a generator is only a test hook.
    lsp_gen, ssp_gen, phase_gen = (
        _stage_generator(seed, generator) for seed in _seed_triple(linkseed)
    )

    los_angles = torch.as_tensor(los_angles, dtype=real_dtype, device="cpu")

    ncl, nray, lsp = calculate_lsps_uma_alternate(
        fc_hz,
        float(dist2d),
        p.site_height,
        float(h_ue),
        int(indoor_flag),
        int(has_los),
        los_angles,
        release=int(getattr(p, "channel_release", 19)),
        generator=lsp_gen,
        xi=xi,
        ue_orient=ue_orient,
        runtime=runtime,
    )
    ssp, neff = calculate_ssps_alternate_uma(
        ncl,
        nray,
        int(has_los),
        int(indoor_flag),
        lsp,
        torch.rad2deg(los_angles),
        generator=ssp_gen,
        runtime=runtime,
        release=int(getattr(p, "channel_release", 19)),
    )

    h_time, accel = channel_generation_uma_accel(
        th_o=0.0,
        nty=p.antenna_bs.num_n,
        ntz=p.antenna_bs.num_m,
        subarray_v=p.subarray_v,
        subarray_h=p.subarray_h,
        spacingz=p.antenna_bs.sp_v,
        downtilt_deg=_bs_downtilt(p),
        nry=p.antenna_ue.num_n,
        nrz=p.antenna_ue.num_m,
        ut_or=lsp.ue_or,
        k_factor=lsp.k,
        c_ds=lsp.c_ds,
        ssp=ssp,
        n_cl=neff,
        m_r=nray,
        pol=p.antenna_bs.num_p,
        has_los=int(has_los),
        los_angles=los_angles,
        fc=fc_hz,
        fs=fs_hz,
        ue_speed_kmh=ue_speed,
        dot=float(dot),
        islot=int(islot),
        slot_duration=p.slot_duration,
        num_of_samples_per_slot=p.num_of_samples_per_slot,
        switch_acceleration=switch_acceleration,
        generator=phase_gen,
        runtime=runtime,
        delay_offset=delay_offset,
    )
    h_fd = cir_to_frequency(h_time, p.size_fft)
    return h_fd, accel


@dataclass
class _LinkDraw:
    """One link's per-cell ragged draws (RNG + SSP/LSP + tap raster).

    Produced by :func:`_draw_link` in strict cell order so the global RNG draw
    stream is bit-identical to the per-link eager path; then stacked + padded by
    :func:`_stack_links` into a :class:`BatchedLinkInputs` for the batched build.
    All trig that the eager path computes with Python ``math`` on the scalar UE
    orientation is pre-computed here (``cos_beta`` …) so the batched kernel only
    runs ``torch`` trig on the ray-angle tensors — identical arithmetic.

    ``raw`` carries the *un-computed* SSP draws (the order-sensitive RNG output +
    Python-float scalar coefficients); the expensive per-cluster/ray angle math
    is deferred to :func:`ssp_angles_uma_batched` inside :func:`_stack_links`, so
    the heavy SSP work batches over the link dimension exactly as the channel
    build does.
    """

    raw: SspRawDraw
    neff: int
    ncl: int
    nray: int
    in_ph: torch.Tensor
    n_taps: int
    subcl_taps: torch.Tensor
    cl_taps: torch.Tensor
    strongest: torch.Tensor
    los_tap: int
    max_doppler: float
    dot: float
    alpha: float
    cos_beta: float
    sin_beta: float
    cos_gamma: float
    sin_gamma: float
    has_los: int
    los_angles: torch.Tensor
    k_factor: float
    los_scale: float
    los_coef_mag: float
    expv_los: float


def _draw_link(
    p: SimParams,
    prep: AttachPrep,
    ue: int,
    icell: int,
    islot: int,
    generator: torch.Generator | None,
) -> _LinkDraw:
    """Per-link prologue: reseed, draw LSP/SSP/initial phases, build the tap raster.

    Maps the link's drop-level LSP normals and its UE's array orientation to
    LSPs, which draws nothing, then uses the site's SSP seed for SSPs and the
    cell's seed for initial phases. A shared generator may be supplied only as
    an explicit deterministic test hook.

    The draw *order* (LSP → SSP → ``in_ph``) and the per-cell reseed policy match
    the eager path one-for-one, so calling this over cells ``0..numCells-1``
    leaves the shared ``generator`` in the identical state and produces the
    identical random values. ``_build_taps`` draws nothing, so its position is
    immaterial to RNG parity.
    """
    runtime = p.runtime
    real_dtype = runtime.real_dtype
    inp = p
    fc_hz = inp.carrier_frequency_ghz * 1e9
    fs_hz = p.sampling_rate_mhz * 1e6
    indoor = int(prep.indoor_flag[icell, ue])
    has_los = int(prep.has_los[icell, ue])
    dot = float(prep.azimuth_rate[icell, ue])
    los_angles = torch.stack(
        [
            prep.aod_los[icell, ue],
            prep.zod_los[icell, ue],
            prep.aoa_los[icell, ue],
            prep.zoa_los[icell, ue],
        ]
    ).to(real_dtype)

    ssp_gen = _stage_generator(int(prep.ssp_seeds[icell, ue]), generator)
    phase_gen = _stage_generator(int(prep.seeds[icell, ue]), generator)

    ncl, nray, lsp = calculate_lsps_uma_alternate(
        fc_hz,
        float(prep.dist2d[icell, ue]),
        p.site_height,
        float(prep.ue_heights[icell, ue]),
        indoor,
        has_los,
        los_angles,
        release=int(getattr(p, "channel_release", 19)),
        xi=prep.lsp_normals[icell, ue],
        ue_orient=prep.ue_orientation[ue],
        runtime=runtime,
    )
    raw, neff = calculate_ssps_raw_uma(
        ncl,
        nray,
        has_los,
        indoor,
        lsp,
        torch.rad2deg(los_angles),
        generator=ssp_gen,
        runtime=runtime,
        release=int(getattr(p, "channel_release", 19)),
    )
    # in_ph is the only RNG draw inside channel_generation_uma_accel; draw it here
    # in the same order/shape so the stream advances identically.
    # Draw on CPU (generator is always CPU); _stack_links copies to device.
    in_ph = (
        2.0
        * math.pi
        * torch.rand(neff, nray, 4, generator=phase_gen, dtype=real_dtype, device="cpu")
        - math.pi
    )

    delay_offset = float(prep.delay_offset[icell, ue])
    n_taps, subcl_taps, cl_taps = _build_taps(
        raw.tau + delay_offset, lsp.c_ds, fs_hz, raw.strongest
    )

    ue_speed = _ue_speed_kmh(inp.ue_speed_kmh, indoor)
    max_doppler = (ue_speed * 1000.0 / 3600.0) * fc_hz / _C_LIGHT
    alpha, beta, gamma = float(lsp.ue_or[0]), float(lsp.ue_or[1]), float(lsp.ue_or[2])
    k = float(lsp.k)
    if has_los == 1:
        los_scale = math.sqrt(1.0 / (k + 1.0))
        los_coef_mag = math.sqrt(k / (k + 1.0))
        expv_los = (
            max_doppler * math.sin(float(los_angles[3])) * math.cos(float(los_angles[2]) - dot)
        )
    else:
        los_scale = 1.0
        los_coef_mag = 0.0
        expv_los = 0.0

    return _LinkDraw(
        raw=raw,
        neff=neff,
        ncl=ncl,
        nray=nray,
        in_ph=in_ph,
        n_taps=n_taps,
        subcl_taps=subcl_taps,
        cl_taps=cl_taps,
        strongest=raw.strongest,
        los_tap=int(cl_taps[0]),
        max_doppler=max_doppler,
        dot=dot,
        alpha=alpha,
        cos_beta=math.cos(beta),
        sin_beta=math.sin(beta),
        cos_gamma=math.cos(gamma),
        sin_gamma=math.sin(gamma),
        has_los=has_los,
        los_angles=los_angles,
        k_factor=(k if has_los == 1 else 0.0),
        los_scale=los_scale,
        los_coef_mag=los_coef_mag,
        expv_los=expv_los,
    )


# Per-link SSP scalar-coefficient layout packed into one (L, _N_SSP_COEF) tensor
# (one host->device transfer/chunk instead of ~20). Order is consumed by
# :func:`_stack_links` when slicing the columns back out.
_SSP_COEF_FIELDS = (
    "coef_aoa_main",
    "coef_aoa_y",
    "c_aoa",
    "aoa_los",
    "coef_aod_main",
    "coef_aod_y",
    "c_aod",
    "aod_los",
    "coef_zoa_main",
    "coef_zoa_y",
    "c_zoa",
    "zoa_los",
    "theta_off",
    "coef_zod_main",
    "coef_zod_y",
    "c_zod",
    "zod_offset",
    "mu_x",
    "sigma_x",
)


@dataclass
class _SspStack:
    """Padded per-cluster draws consumed by the batched SSP transform."""

    pn_fin: torch.Tensor
    kappa: torch.Tensor
    bits_aoa: torch.Tensor
    norm_aoa: torch.Tensor
    bits_aod: torch.Tensor
    norm_aod: torch.Tensor
    bits_zoa: torch.Tensor
    norm_zoa: torch.Tensor
    bits_zod: torch.Tensor
    norm_zod: torch.Tensor
    coupling: torch.Tensor
    in_ph: torch.Tensor
    pn: torch.Tensor
    cluster_mask: torch.Tensor


@dataclass
class _LinkStack:
    """Padded per-link metadata consumed by batched CIR generation."""

    subcl_taps: torch.Tensor
    strongest: torch.Tensor
    cl_taps: torch.Tensor
    n_cl: torch.Tensor
    n_taps: torch.Tensor
    max_doppler: torch.Tensor
    dot: torch.Tensor
    alpha: torch.Tensor
    cos_beta: torch.Tensor
    sin_beta: torch.Tensor
    cos_gamma: torch.Tensor
    sin_gamma: torch.Tensor
    has_los: torch.Tensor
    los_angles: torch.Tensor
    k_factor: torch.Tensor
    los_scale: torch.Tensor
    los_coef_mag: torch.Tensor
    expv_los: torch.Tensor
    los_tap: torch.Tensor


def _allocate_link_stacks(
    num_links: int, neff_max: int, nray: int, *, runtime: RuntimeContext | None = None
) -> tuple[_SspStack, _LinkStack]:
    """Allocate padded SSP and link-metadata buffers for one chunk."""
    runtime = runtime or RuntimeContext(device="cpu")
    real_dtype, device = runtime.real_dtype, runtime.device
    zeros = torch.zeros
    ssp = _SspStack(
        pn_fin=zeros(num_links, neff_max, dtype=real_dtype, device=device),
        kappa=zeros(num_links, neff_max, nray, dtype=real_dtype, device=device),
        bits_aoa=zeros(num_links, neff_max, dtype=real_dtype, device=device),
        norm_aoa=zeros(num_links, neff_max, dtype=real_dtype, device=device),
        bits_aod=zeros(num_links, neff_max, dtype=real_dtype, device=device),
        norm_aod=zeros(num_links, neff_max, dtype=real_dtype, device=device),
        bits_zoa=zeros(num_links, neff_max, dtype=real_dtype, device=device),
        norm_zoa=zeros(num_links, neff_max, dtype=real_dtype, device=device),
        bits_zod=zeros(num_links, neff_max, dtype=real_dtype, device=device),
        norm_zod=zeros(num_links, neff_max, dtype=real_dtype, device=device),
        coupling=zeros(num_links, neff_max, 4, nray, dtype=torch.long, device=device),
        in_ph=zeros(num_links, neff_max, nray, 4, dtype=real_dtype, device=device),
        pn=zeros(num_links, neff_max, dtype=real_dtype, device=device),
        cluster_mask=zeros(num_links, neff_max, dtype=torch.bool, device=device),
    )
    links = _LinkStack(
        subcl_taps=zeros(num_links, 3, 2, dtype=torch.long, device=device),
        strongest=zeros(num_links, 2, dtype=torch.long, device=device),
        cl_taps=zeros(num_links, neff_max, dtype=torch.long, device=device),
        n_cl=zeros(num_links, dtype=torch.long, device=device),
        n_taps=zeros(num_links, dtype=torch.long, device=device),
        max_doppler=zeros(num_links, dtype=real_dtype, device=device),
        dot=zeros(num_links, dtype=real_dtype, device=device),
        alpha=zeros(num_links, dtype=real_dtype, device=device),
        cos_beta=zeros(num_links, dtype=real_dtype, device=device),
        sin_beta=zeros(num_links, dtype=real_dtype, device=device),
        cos_gamma=zeros(num_links, dtype=real_dtype, device=device),
        sin_gamma=zeros(num_links, dtype=real_dtype, device=device),
        has_los=zeros(num_links, dtype=torch.bool, device=device),
        los_angles=zeros(num_links, 4, dtype=real_dtype, device=device),
        k_factor=zeros(num_links, dtype=real_dtype, device=device),
        los_scale=torch.ones(num_links, dtype=real_dtype, device=device),
        los_coef_mag=zeros(num_links, dtype=real_dtype, device=device),
        expv_los=zeros(num_links, dtype=real_dtype, device=device),
        los_tap=zeros(num_links, dtype=torch.long, device=device),
    )
    return ssp, links


def _copy_link_draws(draws: list[_LinkDraw], ssp: _SspStack, links: _LinkStack) -> None:
    """Copy ragged link draws into their padded chunk buffers."""
    for li, draw in enumerate(draws):
        neff = draw.neff
        raw = draw.raw
        ssp.pn_fin[li, :neff] = raw.pn_fin
        ssp.pn[li, :neff] = raw.pn_stored
        ssp.bits_aoa[li, :neff] = raw.bits_aoa
        ssp.norm_aoa[li, :neff] = raw.norm_aoa
        ssp.bits_aod[li, :neff] = raw.bits_aod
        ssp.norm_aod[li, :neff] = raw.norm_aod
        ssp.bits_zoa[li, :neff] = raw.bits_zoa
        ssp.norm_zoa[li, :neff] = raw.norm_zoa
        ssp.bits_zod[li, :neff] = raw.bits_zod
        ssp.norm_zod[li, :neff] = raw.norm_zod
        ssp.coupling[li, :neff] = raw.coupling
        ssp.kappa[li, :neff] = raw.kappa
        ssp.in_ph[li, :neff] = draw.in_ph
        ssp.cluster_mask[li, :neff] = True
        links.subcl_taps[li] = draw.subcl_taps
        links.strongest[li] = draw.strongest
        links.cl_taps[li, :neff] = draw.cl_taps
        links.n_cl[li] = neff
        links.n_taps[li] = draw.n_taps
        links.max_doppler[li] = draw.max_doppler
        links.dot[li] = draw.dot
        links.alpha[li] = draw.alpha
        links.cos_beta[li] = draw.cos_beta
        links.sin_beta[li] = draw.sin_beta
        links.cos_gamma[li] = draw.cos_gamma
        links.sin_gamma[li] = draw.sin_gamma
        links.has_los[li] = bool(draw.has_los)
        links.los_angles[li] = draw.los_angles
        links.k_factor[li] = draw.k_factor
        links.los_scale[li] = draw.los_scale
        links.los_coef_mag[li] = draw.los_coef_mag
        links.expv_los[li] = draw.expv_los
        links.los_tap[li] = draw.los_tap


def _stack_links(
    draws: list[_LinkDraw],
    *,
    neff_max: int,
    n_taps_max: int,
    nray: int,
    runtime: RuntimeContext | None = None,
) -> BatchedLinkInputs:
    """Pad + stack a chunk of :class:`_LinkDraw` into :class:`BatchedLinkInputs`.

    The leading ``link`` dim is ``len(draws)``; per-link ragged axes are padded to
    the chunk maxima and masked (``cluster_mask``). The order-sensitive SSP draws
    are stacked here and the expensive per-cluster/ray angle math runs once via
    :func:`ssp_angles_uma_batched` (instead of per link in the prologue). Padded
    clusters carry ``pn=0`` (the batched build masks them out of the tap
    accumulator + zeroes their non-finite angle contributions), so padding never
    perturbs a real link's arithmetic.
    """
    runtime = runtime or RuntimeContext(device="cpu")
    real_dtype, device = runtime.real_dtype, runtime.device
    L = len(draws)
    ssp, links = _allocate_link_stacks(L, neff_max, nray, runtime=runtime)

    # SSP scalar coefficients: stack all links into one (L, _N) tensor + a los
    # mask (single host->device transfer each), then slice the columns out.
    coef_rows = [[float(getattr(d.raw, f)) for f in _SSP_COEF_FIELDS] for d in draws]
    coef_mat = torch.tensor(coef_rows, dtype=real_dtype, device=device)  # (L, 19)
    los_mask = torch.tensor([[bool(d.raw.los)] for d in draws], dtype=torch.bool, device=device)
    _copy_link_draws(draws, ssp, links)

    c = {f: coef_mat[:, i : i + 1] for i, f in enumerate(_SSP_COEF_FIELDS)}
    aod, aoa, zod, zoa, xpr = ssp_angles_uma_batched(
        pn_fin=ssp.pn_fin,
        cluster_mask=ssp.cluster_mask,
        bits_aoa=ssp.bits_aoa,
        norm_aoa=ssp.norm_aoa,
        bits_aod=ssp.bits_aod,
        norm_aod=ssp.norm_aod,
        bits_zoa=ssp.bits_zoa,
        norm_zoa=ssp.norm_zoa,
        bits_zod=ssp.bits_zod,
        norm_zod=ssp.norm_zod,
        coupling=ssp.coupling,
        kappa=ssp.kappa,
        coef_aoa_main=c["coef_aoa_main"],
        coef_aoa_y=c["coef_aoa_y"],
        c_aoa=c["c_aoa"],
        aoa_los=c["aoa_los"],
        coef_aod_main=c["coef_aod_main"],
        coef_aod_y=c["coef_aod_y"],
        c_aod=c["c_aod"],
        aod_los=c["aod_los"],
        coef_zoa_main=c["coef_zoa_main"],
        coef_zoa_y=c["coef_zoa_y"],
        c_zoa=c["c_zoa"],
        zoa_los=c["zoa_los"],
        theta_off=c["theta_off"],
        coef_zod_main=c["coef_zod_main"],
        coef_zod_y=c["coef_zod_y"],
        c_zod=c["c_zod"],
        zod_offset=c["zod_offset"],
        los_mask=los_mask,
        mu_x=c["mu_x"],
        sigma_x=c["sigma_x"],
    )

    return BatchedLinkInputs(
        aoa=aoa,
        zoa=zoa,
        aod=aod,
        zod=zod,
        xpr=xpr,
        in_ph=ssp.in_ph,
        pn=ssp.pn,
        cluster_mask=ssp.cluster_mask,
        n_cl=links.n_cl,
        subcl_taps=links.subcl_taps,
        strongest=links.strongest,
        cl_taps=links.cl_taps,
        n_taps=links.n_taps,
        n_taps_max=n_taps_max,
        max_doppler=links.max_doppler,
        dot=links.dot,
        alpha=links.alpha,
        cos_beta=links.cos_beta,
        sin_beta=links.sin_beta,
        cos_gamma=links.cos_gamma,
        sin_gamma=links.sin_gamma,
        has_los=links.has_los,
        los_angles=links.los_angles,
        k_factor=links.k_factor,
        los_scale=links.los_scale,
        los_coef_mag=links.los_coef_mag,
        expv_los=links.expv_los,
        los_tap=links.los_tap,
    )


def _select_active_cells(
    num_cells: int,
    select_strong_interferers: bool,
    strong_interferers: torch.Tensor | None,
    serving_cell: int | None,
) -> list[int]:
    """Cells to generate: all of them unless the strong-interferer filter is on.

    Equivalent to the original inline predicate ``not (select_strong_interferers
    and not (ic in strong_set or ic == serving_cell))`` — filter off keeps every
    cell; filter on keeps the serving cell plus the strong-interferer set. Cell
    order (``range``) is preserved so the downstream ``_draw_link`` RNG stream is
    unchanged.
    """
    if not select_strong_interferers:
        return list(range(num_cells))
    strong_set = (
        {int(x) for x in strong_interferers.tolist()} if strong_interferers is not None else set()
    )
    return [ic for ic in range(num_cells) if ic in strong_set or ic == serving_cell]


def _build_cir_chunk(
    p: SimParams,
    sub: list[_LinkDraw],
    cells: list[int],
    *,
    nray: int,
    islot: int,
    ofdm_convention: bool,
    h: torch.Tensor,
    accel: list[LinkState | None],
) -> None:
    """Deterministic batched build for one chunk of already-drawn links.

    Draws nothing (the RNG-sensitive prologue ran in :func:`_draw_link`); pads +
    stacks the chunk, runs the batched channel build + FFT, and scatters the
    per-cell results into ``h`` / ``accel`` in place.
    """
    neff_max = max(d.neff for d in sub)
    n_taps_max = max(d.n_taps for d in sub)
    binp = _stack_links(sub, neff_max=neff_max, n_taps_max=n_taps_max, nray=nray, runtime=p.runtime)
    h_time_b, accels = channel_generation_uma_accel_batched(
        binp,
        th_o=0.0,
        nty=p.antenna_bs.num_n,
        ntz=p.antenna_bs.num_m,
        subarray_v=p.subarray_v,
        subarray_h=p.subarray_h,
        spacingz=p.antenna_bs.sp_v,
        downtilt_deg=_bs_downtilt(p),
        nry=p.antenna_ue.num_n,
        nrz=p.antenna_ue.num_m,
        pol=p.antenna_bs.num_p,
        m_r=nray,
        islot=islot,
        slot_duration=p.slot_duration,
        num_of_samples_per_slot=p.num_of_samples_per_slot,
        switch_acceleration=True,
    )
    h_fd = cir_to_frequency(h_time_b, p.size_fft, ofdm_convention=ofdm_convention)
    for j, ic in enumerate(cells):
        h[ic] = h_fd[j]
        accel[ic] = accels[j]


def generate_cirs_ue_accel(
    p: SimParams,
    prep: AttachPrep,
    ue: int,
    *,
    islot: int = 1,
    select_strong_interferers: bool = False,
    strong_interferers: torch.Tensor | None = None,
    serving_cell: int | None = None,
    generator: torch.Generator | None = None,
    ofdm_convention: bool = True,
    link_chunk: int = 0,
) -> tuple[torch.Tensor, list[LinkState | None]]:
    """All serving + interfering CIRs for one UE (``generateCIRsUE_accel``).

    ``prep`` is the :class:`~aerial_sls.channel.native.uma.AttachPrep` (per-(cell,
    UE) geometry/angles). Returns ``(H, accel)`` with ``H`` of shape
    ``(numCells, sizeFFT, numRx, numTx)`` and ``accel`` a length-``numCells``
    list (``None`` for cells skipped by the strong-interferer filter).

    **Vectorized over cells (the per-UE *link* dimension).** A two-phase version
    of the per-cell loop: a *prologue* (:func:`_draw_link`) replays each
    cell's ragged, order-sensitive RNG/SSP/LSP draws + tap binning in strict cell
    order (so the shared ``generator`` stream is bit-identical to the eager path),
    then the deterministic channel build + 4096-pt FFT run as one **batched** pass
    over a chunk of cells (:func:`channel_generation_uma_accel_batched` +
    :func:`cir_to_frequency`). On GPU this collapses the per-link kernel-launch
    overhead; on CPU/float64 the output is bit-for-bit identical to the eager
    loop. The ``link_chunk`` argument caps links per batched pass (``0`` =
    the whole active cell set, the natural per-UE chunk).
    """
    complex_dtype, device = p.runtime.complex_dtype, p.runtime.device
    num_cells = p.num_cells
    h = torch.zeros(num_cells, p.size_fft, p.num_rx, p.num_tx, dtype=complex_dtype, device=device)
    accel: list[LinkState | None] = [None] * num_cells

    active = _select_active_cells(
        num_cells, select_strong_interferers, strong_interferers, serving_cell
    )
    if not active:
        return h, accel

    # Prologue: per-cell ragged draws in strict cell order (RNG parity).
    draws = [_draw_link(p, prep, ue, ic, islot, generator) for ic in active]
    nray = draws[0].nray

    chunk = link_chunk
    chunk = len(active) if chunk <= 0 else min(chunk, len(active))

    for s in range(0, len(active), chunk):
        _build_cir_chunk(
            p,
            draws[s : s + chunk],
            active[s : s + chunk],
            nray=nray,
            islot=islot,
            ofdm_convention=ofdm_convention,
            h=h,
            accel=accel,
        )

    return h, accel

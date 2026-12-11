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

"""Per-link channel impulse response (CIR) generation.

Two functions:

- :func:`channel_generation_uma_accel` — the time-domain ``H`` builder: LOS
  spike + NLOS clusters/rays -> complex channel coefficients per tap / Rx / Tx
  antenna, using the UPA/UT array factors, the cross-polarization matrix, and
  the Doppler phase.
- :func:`update_cir_accel` — per-slot regeneration of the same ``H`` from the
  cached :class:`LinkState` struct with a fresh Doppler phase. The production
  per-slot path is the batched :func:`gen_slot_batched`; this is the serial
  reference the equivalence test compares it against.

The frequency-domain conversion ``fftshift(fft(H, N, taps))`` that the
alternate-CIR / receiver paths apply on top is exposed as
:func:`cir_to_frequency`. It uses the physical OFDM
transfer-function convention without ``1/sqrt(N)`` normalization.

H layout (batch-first). The time-domain ``H(numRx, numTx, N_taps[, 1])``
maps to torch ``(N_taps, numRx, numTx)`` (the singleton ``numOfSamplesPerSlot``
dim is dropped — see the scope guard below). The frequency-domain output of
:func:`cir_to_frequency` is ``(sizeFFT, numRx, numTx)``, matching the per-cell
slice the :class:`~aerial_sls.channel.model.ChannelModel` contract expects
(``(numCells, sizeFFT, numRx, numTx)`` stacked over cells).

Tx antenna frame. Every transmit
array here shares one panel frame: both inline NLOS Tx blocks
(:func:`channel_generation_uma_accel` and
:func:`channel_generation_uma_accel_batched`) and the standalone
:func:`~aerial_sls.channel.native.antenna.upa_array_factor` behind the LOS spike derive
their panel-local angles with the exact TR 38.901 (7.1-7)/(7.1-8) transform, use
them for the element pattern *and* the phase ramps, and rotate the LCS field into
the GCS by ``psi`` (7.1-11).

Modeling assumptions:

- **Unnormalized steering vectors:** ``ar`` / ``at`` omit ``1/sqrt(N)``
  scaling, consistent with the antenna helpers.

Scope guards (out-of-scope -> ``raise NotImplementedError``):

- ``pol != 2``: the inline NLOS path always assembles ``2x2`` polarization
  blocks (``Term2`` is ``2x2`` and the ``kron`` block size is hard-coded to 2),
  so ``pol == 1`` would mix block sizes.
- ``Nrz != 1``: the supported UE array has one vertical element (``Nry x 1``).
- ``numOfSamplesPerSlot != 1``: the implementation stores one CIR per slot.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from ...runtime import RuntimeContext
from .antenna import (
    _gcs_to_lcs_trig,
    _subarray_block,
    gcs_to_lcs,
    upa_array_factor,
    ut_array_factor,
)

if TYPE_CHECKING:
    from .ssp import Ssp


__all__ = [
    "BatchedLinkInputs",
    "BatchedLinkState",
    "LinkState",
    "build_batched_link_state",
    "channel_generation_uma_accel",
    "channel_generation_uma_accel_batched",
    "cir_to_frequency",
    "gen_slot_batched",
    "update_cir_accel",
]

# Speed of light [m/s].
_C_LIGHT = 299_792_458.0

# Table 7.5-5 ray -> sub-cluster routing (0-based ray indices).
_R1 = (0, 1, 2, 3, 4, 5, 6, 7, 18, 19)  # rays 1:8, 19, 20
_R2 = (8, 9, 10, 11, 16, 17)  # rays 9:12, 17, 18
_R3 = (12, 13, 14, 15)  # rays 13:16


@dataclass
class LinkState:
    """Cached per-link state for fast per-slot CIR regeneration.

    The ``struct_accel`` populated by :func:`channel_generation_uma_accel`
    when acceleration is enabled; consumed by :func:`update_cir_accel`.
    All tap indices are **0-based**.
    """

    max_doppler_freq: float
    n_cl: int
    m_r: int
    n_taps: int
    expv: torch.Tensor  # (N_cl, M_r) Doppler rate = fD * sin(ZOA) * cos(AOA - DoT)
    pg: torch.Tensor  # (N_cl,) path gain sqrt(Pn / M_r)
    kp: torch.Tensor  # (N_cl, M_r, numRx, numTx) per-ray kron coefficient
    subcl_taps: torch.Tensor  # (3, 2) 0-based taps of the strongest clusters' sub-clusters
    cl_taps: torch.Tensor  # (N_cl,) 0-based tap index of each surviving cluster
    tap_assign: torch.Tensor  # (N_cl, M_r) 0-based tap index per (cluster, ray)
    has_los: bool
    k_factor: float | None = None
    expv_los: float | None = None  # fD * sin(zoaLOS) * cos(aoaLOS - DoT)
    kp_los: torch.Tensor | None = None  # (numRx, numTx) LOS kron coefficient
    los_tap: int = 0  # 0-based tap of the LOS ray: the first cluster's, at the link's delay


@dataclass(frozen=True)
class _AntennaLayout:
    """Antenna geometry shared by NLOS and LOS factor builders."""

    th_o: float
    nty: int
    ntz: int
    subarray_v: int
    spacingz: float
    downtilt_deg: float
    nry: int
    nrz: int
    pol: int
    subarray_h: int


@dataclass(frozen=True)
class _LinkLosInput:
    """Dynamic LOS values paired with a link's antenna layout."""

    layout: _AntennaLayout
    has_los: int
    los_angles: torch.Tensor
    ut_or: torch.Tensor
    max_doppler: float
    dot: float
    t_los: torch.Tensor
    k_factor: float
    los_tap: int


def _polar(magnitude: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """``magnitude * exp(1j * angle)`` (real inputs -> complex_dtype)."""
    real_dtype = magnitude.real.dtype
    return torch.polar(magnitude.to(real_dtype), angle.to(real_dtype))


def _ray_sub_index(m_r: int) -> torch.Tensor:
    """0-based sub-cluster index (0/1/2) per ray (Table 7.5-5 routing)."""
    if m_r > 20:
        raise NotImplementedError(
            f"M_r={m_r} > 20: the Table 7.5-5 ray->sub-cluster sets only cover 20 rays."
        )
    ray_sub = torch.empty(20, dtype=torch.long, device="cpu")  # per-link index table, always CPU
    ray_sub[list(_R1)] = 0
    ray_sub[list(_R2)] = 1
    ray_sub[list(_R3)] = 2
    return ray_sub[:m_r]


def _build_taps(
    tau: torch.Tensor, c_ds: float, fs: float, strongest: torch.Tensor
) -> tuple[int, torch.Tensor, torch.Tensor]:
    """Construct the tap raster and split strong clusters into sub-clusters.

    ``tau`` holds the surviving clusters' delays and ``strongest`` the ``(2,)``
    indices of the two strongest of them, which step 11 splits into three
    sub-clusters each. Returns ``(N_taps, subcl_taps, cl_taps)`` with 0-based tap
    indices: ``subcl_taps[i, j]`` is sub-cluster ``i`` of ``strongest[j]``, and
    ``cl_taps`` has one entry per surviving cluster. Left-closed tap bins at
    half-sample offsets give, for a non-negative delay,
    exactly ``floor(delay/ts + 0.5)``; we evaluate that closed form instead of
    materialising the edges.
    """
    real_dtype = tau.real.dtype
    device = tau.device
    tau = tau.to(real_dtype)
    # Tap raster works on scalar delays from ssp.py (always CPU); no device= needed.
    offsets = torch.tensor([0.0, 1.28, 2.56], dtype=real_dtype, device=device)
    subclusters = tau[strongest.to(device)][None, :] + offsets[:, None] * c_ds  # (3, 2), eq. 7.5-26
    delays = torch.cat([subclusters.reshape(-1), tau])

    ts = 1.0 / fs
    d_max = float(delays.max())
    if not math.isfinite(d_max):
        raise ValueError("CIR tap raster: max(delays) is non-finite (NaN SSP.tau).")
    # Round in float64: under float32 the materialised top edge could land a ULP
    # below a delay sitting just inside the last bin, pushing it off the raster.
    tap_idx0 = torch.floor(delays.to(torch.float64) / ts + 0.5).to(torch.long)
    if bool((tap_idx0 < 0).any()):
        raise ValueError("CIR tap raster: a negative delay fell below the first tap.")

    n_taps = int(tap_idx0.max()) + 1
    return n_taps, tap_idx0[:6].reshape(3, 2), tap_idx0[6:]


def _accumulate_link_taps(
    actual_term: torch.Tensor,
    cl_taps: torch.Tensor,
    subcl_taps: torch.Tensor,
    strongest: torch.Tensor,
    n_taps: int,
    m_r: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Route one link's cluster rays into the CIR tap accumulator.

    The rays of the two ``strongest`` clusters go to their Table 7.5-5 sub-cluster
    taps; every other cluster lands on its own tap.
    """
    real_dtype = actual_term.real.dtype
    complex_dtype = torch.complex128 if real_dtype == torch.float64 else torch.complex64
    device = actual_term.device
    n_cl, _, num_rx, num_tx = actual_term.shape
    ray_sub = _ray_sub_index(m_r)
    cl_taps = cl_taps.to(device)
    subcl_taps = subcl_taps.to(device)
    ray_sub = ray_sub.to(device)
    tap_assign = cl_taps[:n_cl, None].expand(n_cl, m_r).clone()
    for j, cluster in enumerate(strongest.tolist()):
        tap_assign[cluster] = subcl_taps[ray_sub, j]
    h_time = torch.zeros(n_taps, num_rx, num_tx, dtype=complex_dtype, device=device)
    h_time.index_add_(0, tap_assign.reshape(-1), actual_term.reshape(n_cl * m_r, num_rx, num_tx))
    return h_time, tap_assign


def _orientation_trig(ut_or: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Precompute UE-orientation values with the scalar reference arithmetic."""
    real_dtype = ut_or.real.dtype
    device = ut_or.device
    alpha, beta, gamma = (float(value) for value in ut_or)
    values = (alpha, math.cos(beta), math.sin(beta), math.cos(gamma), math.sin(gamma))
    return tuple(torch.as_tensor(value, dtype=real_dtype, device=device) for value in values)


def _cross_pol_matrix(xpr: torch.Tensor, in_ph: torch.Tensor) -> torch.Tensor:
    """Build the per-ray 2x2 polarization-coupling matrix."""
    inv_sqrt_xpr = torch.sqrt(1.0 / xpr)
    pm11 = _polar(torch.ones_like(xpr), in_ph[..., 0])
    pm12 = _polar(inv_sqrt_xpr, in_ph[..., 1])
    pm21 = _polar(inv_sqrt_xpr, in_ph[..., 2])
    pm22 = _polar(torch.ones_like(xpr), in_ph[..., 3])
    return torch.stack(
        [torch.stack([pm11, pm12], dim=-1), torch.stack([pm21, pm22], dim=-1)], dim=-2
    )


def _tx_array_factor(
    aod: torch.Tensor,
    zod: torch.Tensor,
    *,
    th_o: float,
    nty: int,
    ntz: int,
    downtilt_deg: float,
    subarray_v: int,
    spacingz: float,
    subarray_h: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return Tx element-pattern and subarray factors for arbitrary leading dims."""
    real_dtype = aod.real.dtype
    complex_dtype = torch.complex128 if real_dtype == torch.float64 else torch.complex64
    device = aod.device
    zodv, aodv, psi_t = gcs_to_lcs(zod, aod, th_o, math.radians(downtilt_deg), 0.0)
    theta_3db = phi_3db = 65.0
    sla = a_max = 30.0
    g_max_el = 8.0
    a1 = -torch.clamp(12.0 * ((torch.rad2deg(zodv) - 90.0) / theta_3db) ** 2, max=sla)
    a2 = -torch.clamp(12.0 * (torch.rad2deg(aodv) / phi_3db) ** 2, max=a_max)
    pattern_lin = 10.0 ** (0.05 * (-torch.clamp(-(a1 + a2), max=a_max) + g_max_el))
    r = math.sqrt(0.5)
    pmat = torch.tensor([[r, r], [r, -r]], dtype=complex_dtype, device=device)  # +45, -45 deg
    cpt, spt = torch.cos(psi_t), torch.sin(psi_t)
    rot_t = torch.stack(
        [torch.stack([cpt, -spt], dim=-1), torch.stack([spt, cpt], dim=-1)], dim=-2
    ).to(complex_dtype)
    ft = pattern_lin[..., None, None].to(complex_dtype) * (rot_t @ pmat)

    idx_ty = torch.arange(nty, dtype=real_dtype, device=device)
    idx_tz = torch.arange(ntz, dtype=real_dtype, device=device)
    steer_ty = _polar(
        torch.ones(*aod.shape, nty, dtype=real_dtype, device=device),
        math.pi * idx_ty * (torch.sin(zodv) * torch.sin(aodv))[..., None],
    )
    steer_tz = _polar(
        torch.ones(*aod.shape, ntz, dtype=real_dtype, device=device),
        2.0 * math.pi * spacingz * idx_tz * torch.cos(zodv)[..., None],
    )
    at_tmp = steer_ty[..., :, None] * steer_tz[..., None, :]
    sub_blk_v = _subarray_block(
        ntz, subarray_v, runtime=RuntimeContext(device=device, dtype=real_dtype)
    )
    sub_blk_h = _subarray_block(
        nty, subarray_h, runtime=RuntimeContext(device=device, dtype=real_dtype)
    )
    at = sub_blk_h.transpose(-2, -1) @ torch.matmul(at_tmp, sub_blk_v)
    num_tx_spatial = (nty // subarray_h) * (ntz // subarray_v)
    return ft, at.transpose(-2, -1).reshape(*aod.shape, num_tx_spatial)


def _apply_link_los(
    h_time: torch.Tensor, inp: _LinkLosInput
) -> tuple[torch.Tensor, float | None, torch.Tensor | None]:
    """Add the LOS spike to one link and return its cached LOS state."""
    real_dtype = h_time.real.dtype
    complex_dtype = torch.complex128 if real_dtype == torch.float64 else torch.complex64
    device = h_time.device
    if inp.has_los != 1:
        return h_time, None, None
    layout = inp.layout
    expv_los = (
        inp.max_doppler
        * math.sin(float(inp.los_angles[3]))
        * math.cos(float(inp.los_angles[2]) - inp.dot)
    )
    doppler_los = _polar(
        torch.ones((), dtype=real_dtype, device=device),
        torch.as_tensor(
            2.0 * math.pi * expv_los * float(inp.t_los), dtype=real_dtype, device=device
        ),
    )
    fr_los, ar_los = ut_array_factor(
        layout.nry,
        layout.nrz,
        inp.los_angles[2],
        inp.los_angles[3],
        inp.ut_or,
        layout.pol,
    )
    ft_los, at_los = upa_array_factor(
        layout.nty,
        layout.ntz,
        inp.los_angles[0],
        inp.los_angles[1],
        layout.th_o,
        layout.pol,
        layout.downtilt_deg,
        layout.subarray_v,
        layout.spacingz,
        layout.subarray_h,
    )
    pol_mat_los = torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=complex_dtype, device=device)
    m1 = ar_los[:, None] * at_los[None, :]
    m2 = fr_los.to(complex_dtype).conj().transpose(-2, -1) @ pol_mat_los @ ft_los.to(complex_dtype)
    kp_los = torch.kron(m1, m2)
    h_time = h_time * math.sqrt(1.0 / (inp.k_factor + 1.0))
    coef = doppler_los * math.sqrt(inp.k_factor / (inp.k_factor + 1.0))
    h_time[inp.los_tap] = h_time[inp.los_tap] + coef * kp_los
    return h_time, expv_los, kp_los


def channel_generation_uma_accel(
    *,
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
    ssp: Ssp,
    n_cl: int,
    m_r: int,
    pol: int,
    has_los: int,
    los_angles: torch.Tensor,
    fc: float,
    fs: float,
    ue_speed_kmh: float,
    dot: float,
    islot: int,
    slot_duration: float,
    num_of_samples_per_slot: int,
    switch_acceleration: bool,
    generator: torch.Generator | None = None,
    in_ph: torch.Tensor | None = None,
    subarray_h: int = 1,
    runtime: RuntimeContext | None = None,
    delay_offset: float = 0.0,
) -> tuple[torch.Tensor, LinkState | None]:
    """Build the time-domain CIR ``H`` for one BS->UE link.

    ``ssp`` is the :class:`~aerial_sls.channel.native.ssp.Ssp` struct; ``los_angles`` is
    ``[aodLOS, zodLOS, aoaLOS, zoaLOS]`` in **radians**). ``in_ph`` (the random
    initial phases, shape ``(n_cl, m_r, 4)``) may be injected for exact
    validation; otherwise it is drawn from ``generator``.

    Returns ``(H, accel)`` where ``H`` is ``(N_taps, numRx, numTx)`` complex and
    ``accel`` is a :class:`LinkState` (or ``None`` if ``switch_acceleration`` is
    falsy).

    Args:
        th_o: Cell boresight azimuth, radians.
        nty: BS horizontal antenna count.
        ntz: BS vertical antenna count.
        subarray_v: Vertical elements per virtualized TXRU.
        spacingz: BS vertical element spacing, wavelengths.
        downtilt_deg: BS mechanical downtilt, degrees.
        nry: UE horizontal antenna count.
        nrz: UE vertical antenna count; must be one.
        ut_or: Real (3,) UE bearing, tilt, and slant angles, radians.
        k_factor: Linear Ricean K factor.
        c_ds: Subcluster delay spread, seconds.
        ssp: Small-scale parameters with CPU real delay and ray tensors.
        n_cl: Surviving cluster count.
        m_r: Rays per cluster; at most 20.
        pol: Polarization count; must be two.
        has_los: One for LOS propagation, otherwise zero.
        los_angles: Real (4,) departure and arrival azimuth/zenith angles, radians.
        fc: Carrier frequency, Hz.
        fs: Sampling frequency, Hz.
        ue_speed_kmh: UE speed, kilometres per hour.
        dot: Azimuth direction of travel, radians.
        islot: One-based slot index.
        slot_duration: Slot duration, seconds.
        num_of_samples_per_slot: Temporal samples per slot; must be one.
        switch_acceleration: Whether to retain Doppler regeneration state.
        generator: Optional CPU generator for initial phase draws.
        in_ph: Optional real (n_cl, m_r, 4) initial phases, radians.
        subarray_h: Horizontal elements per virtualized TXRU.
        runtime: Optional output context; otherwise inferred from SSP ray tensors. Random draws
            stay on CPU.
        delay_offset: Absolute delay added to every cluster and the LOS ray, seconds.

    Returns:
        Tuple of complex (n_taps, num_rx, num_tx) time-domain CIR on the selected device and
        optional LinkState with matching precision and placement.
    """
    runtime = runtime or RuntimeContext(device=ssp.aoa.device, dtype=ssp.aoa.dtype)
    real_dtype, device = runtime.real_dtype, runtime.device
    if pol != 2:
        raise NotImplementedError(
            f"channel_generation: pol={pol} out of scope (only cross-pol pol==2; the "
            "inline NLOS path hard-codes 2x2 polarisation blocks)."
        )
    if nrz != 1:
        raise NotImplementedError(
            f"channel_generation: Nrz={nrz} out of scope; the inline "
            "pagemtimes(ar, conj(at_vect_T)) requires the UE vertical dim to be 1."
        )
    if num_of_samples_per_slot != 1:
        raise NotImplementedError(
            f"channel_generation: numOfSamplesPerSlot={num_of_samples_per_slot} out of "
            "scope; the H(:,:,tap) write collapses the trailing sample axis "
            "(only slot 1 is populated)."
        )

    max_doppler = (ue_speed_kmh * 1000.0 / 3600.0) * fc / _C_LIGHT
    t0 = (islot - 1) * slot_duration
    # tSlot = t0 : slotDuration/numSamples : (t0+slotDuration)*0.9999  (length numSamples).
    k = torch.arange(num_of_samples_per_slot, dtype=real_dtype, device=device)
    t_slot = t0 + k * (slot_duration / num_of_samples_per_slot)
    t_val = t_slot[0]

    n_taps, subcl_taps, cl_taps = _build_taps(ssp.tau + delay_offset, c_ds, fs, ssp.strongest)
    los_tap = int(cl_taps[0])

    # --- NLOS: per-(cluster, ray) coefficients, fully vectorized --------- #
    aoa = ssp.aoa.to(device=device, dtype=real_dtype)
    zoa = ssp.zoa.to(device=device, dtype=real_dtype)
    aod = ssp.aod.to(device=device, dtype=real_dtype)
    zod = ssp.zod.to(device=device, dtype=real_dtype)
    xpr = ssp.xpr.to(device=device, dtype=real_dtype)
    pn = ssp.pn.to(device=device, dtype=real_dtype)

    if in_ph is None:
        in_ph = (
            2.0
            * math.pi
            * torch.rand(n_cl, m_r, 4, generator=generator, dtype=real_dtype, device="cpu").to(
                device
            )
            - math.pi
        )
    else:
        in_ph = in_ph.to(device=device, dtype=real_dtype)
        if tuple(in_ph.shape) != (n_cl, m_r, 4):
            raise ValueError(
                f"in_ph must be (n_cl, m_r, 4)=({n_cl},{m_r},4), got {tuple(in_ph.shape)}."
            )

    # Eq. 7.5-25 with a horizontal velocity: r_rx . v = v sin(ZOA) cos(AOA - DoT).
    expv = max_doppler * torch.sin(zoa) * torch.cos(aoa - dot)  # (N_cl, M_r)
    doppler = _polar(torch.ones_like(expv), 2.0 * math.pi * expv * t_val)
    path_gain = torch.sqrt(pn / m_r)  # (N_cl,)

    # cross-pol coupling matrix pol_mat (N_cl, M_r, 2, 2).
    pol_mat = _cross_pol_matrix(xpr, in_ph)

    alpha, cb, sb, cg, sg = _orientation_trig(ut_or.to(device=device, dtype=real_dtype))
    fr, ar_vec = _ut_factor_batched(nry, nrz, aoa, zoa, alpha, cb, sb, cg, sg, pol)

    # Tx (UPA) inline. TR 38.901 Clause 7.1.3: the panel-local angles drive both
    # the element pattern and the array phase (the element positions are in the
    # panel frame), and psi (7.1-11) rotates the LCS field into the GCS.
    ft, at_vec = _tx_array_factor(
        aod,
        zod,
        th_o=th_o,
        nty=nty,
        ntz=ntz,
        downtilt_deg=downtilt_deg,
        subarray_v=subarray_v,
        spacingz=spacingz,
        subarray_h=subarray_h,
    )

    # per-ray kron((ar*at.'), (Fr'*pol_mat*Ft)): eq. 7.5-22 steers both ends with exp(+j...).
    term2 = fr.conj().transpose(-2, -1) @ pol_mat @ ft  # (N_cl, M_r, 2, 2)
    term1 = ar_vec[..., :, None] * at_vec[..., None, :]  # (N_cl, M_r, Nr, Nt), eq. 7.5-22
    kronp = _batched_kron(term1, term2)

    x = doppler * path_gain[:, None]  # (N_cl, M_r)
    actual_term = x[..., None, None] * kronp  # (N_cl, M_r, numRx, numTx)

    h_time, tap_assign = _accumulate_link_taps(
        actual_term, cl_taps, subcl_taps, ssp.strongest, n_taps, m_r
    )

    layout = _AntennaLayout(
        th_o, nty, ntz, subarray_v, spacingz, downtilt_deg, nry, nrz, pol, subarray_h
    )
    h_time, expv_los, kp_los = _apply_link_los(
        h_time,
        _LinkLosInput(
            layout=layout,
            has_los=has_los,
            los_angles=los_angles.to(device=device, dtype=real_dtype),
            ut_or=ut_or.to(device=device, dtype=real_dtype),
            max_doppler=max_doppler,
            dot=dot,
            t_los=t_slot[-1],
            k_factor=k_factor,
            los_tap=los_tap,
        ),
    )

    accel: LinkState | None = None
    if switch_acceleration:
        accel = LinkState(
            max_doppler_freq=max_doppler,
            n_cl=n_cl,
            m_r=m_r,
            n_taps=n_taps,
            expv=expv,
            pg=path_gain,
            kp=kronp,
            subcl_taps=subcl_taps,
            cl_taps=cl_taps,
            tap_assign=tap_assign,
            has_los=bool(has_los),
            k_factor=(k_factor if has_los == 1 else None),
            expv_los=(expv_los if has_los == 1 else None),
            kp_los=(kp_los if has_los == 1 else None),
            los_tap=los_tap,
        )
    return h_time, accel


def _batched_kron(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Batched Kronecker product over leading dims: ``(..., p, q) ⊗ (..., r, s)``.

    Returns ``(..., p*r, q*s)`` with ``out[..., i*r+k, j*s+l] = a[..., i, j] *
    b[..., k, l]`` — the same elementwise outer product as :func:`torch.kron`
    on a single page, preserving the eager builder's Kronecker ordering.
    """
    *batch, p, q = a.shape
    r, s = b.shape[-2], b.shape[-1]
    out = a[..., :, None, :, None] * b[..., None, :, None, :]  # (..., p, r, q, s)
    return out.reshape(*batch, p * r, q * s)


def _ut_factor_batched(
    ny: int,
    nz: int,
    phi: torch.Tensor,
    theta: torch.Tensor,
    alpha: torch.Tensor,
    cb: torch.Tensor,
    sb: torch.Tensor,
    cg: torch.Tensor,
    sg: torch.Tensor,
    pol: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched UE (Rx) array factor (leading-``link``-dim version).

    Leading-dim version of :func:`~aerial_sls.channel.native.antenna.ut_array_factor` /
    the inline NLOS Rx in :func:`channel_generation_uma_accel`.

    The per-link path computes the orientation trig ``cb/sb/cg/sg = cos/sin(beta,
    gamma)`` with Python ``math`` on the scalar ``ut_or``; the batched caller
    pre-computes those with the **same** ``math`` functions and passes them in as
    ``(...,)`` tensors broadcastable to ``phi``/``theta``, so the only remaining
    trig (on the per-(cluster, ray) angles) is ``torch`` on tensors — identical to
    the eager path. ``alpha`` enters only via ``phi - alpha`` (subtraction is
    exact), so it is passed as a tensor too. Returns ``(Fr, ar)`` with ``Fr`` of
    shape ``(*phi, 2, 2)`` complex and ``ar`` of shape ``(*phi, nz*ny)`` complex.
    """
    real_dtype = theta.real.dtype
    complex_dtype = torch.complex128 if real_dtype == torch.float64 else torch.complex64
    device = theta.device
    if pol != 2:  # pragma: no cover - channel scope guards pol==2 upstream
        raise NotImplementedError(f"_ut_factor_batched: pol={pol} out of scope (only 2).")
    theta_1, phi_1, psi = _gcs_to_lcs_trig(theta, phi, alpha, cb, sb, cg, sg)
    # The UE element pattern is isotropic with 0 dBi gain.
    tmp = torch.ones_like(theta_1)
    cps, sps = torch.cos(psi), torch.sin(psi)
    u_mat = torch.stack([torch.stack([cps, -sps], dim=-1), torch.stack([sps, cps], dim=-1)], dim=-2)
    fr = (tmp[..., None, None] * u_mat).to(complex_dtype)  # (*B, 2, 2)
    idx_y = torch.arange(ny, dtype=real_dtype, device=device)
    idx_z = torch.arange(nz, dtype=real_dtype, device=device)
    phase_y = math.pi * idx_y * (torch.sin(theta_1) * torch.sin(phi_1))[..., None]
    phase_z = math.pi * idx_z * torch.cos(theta_1)[..., None]
    steer_y = torch.polar(torch.ones_like(phase_y), phase_y)  # (*B, ny)
    steer_z = torch.polar(torch.ones_like(phase_z), phase_z)  # (*B, nz)
    ar = (steer_z[..., :, None] * steer_y[..., None, :]).reshape(*phi.shape, nz * ny)
    return fr, ar


@dataclass
class BatchedLinkInputs:
    """Per-chunk, padded, leading-``link``-dim inputs to the batched generator.

    The batched counterpart of the per-link inputs to
    :func:`channel_generation_uma_accel_batched`.

    A chunk of ``L`` independent BS->UE links, padded to the chunk's
    ``neff_max`` surviving clusters and ``n_taps_max`` taps. All tensors share a
    leading ``L`` dim and live on :data:`device`. The per-link RNG draws +
    SSP/LSP math + tap binning happen in the caller (the ragged, order-sensitive,
    host-sync prologue); this struct carries only the *deterministic, paddable*
    state so the heavy channel build + FFT run as one batched pass.
    """

    # per-(link, cluster, ray) small-scale parameters (L, neff_max, M_r)
    aoa: torch.Tensor
    zoa: torch.Tensor
    aod: torch.Tensor
    zod: torch.Tensor
    xpr: torch.Tensor
    in_ph: torch.Tensor  # (L, neff_max, M_r, 4)
    pn: torch.Tensor  # (L, neff_max) surviving cluster powers (0 in pad)
    cluster_mask: torch.Tensor  # (L, neff_max) bool, True for real clusters
    n_cl: torch.Tensor  # (L,) long, surviving clusters per link (Neff)
    # tap raster (per link), padded
    subcl_taps: torch.Tensor  # (L, 3, 2) long, sub-cluster taps of the two strongest clusters
    strongest: torch.Tensor  # (L, 2) long, the two strongest clusters of each link
    cl_taps: torch.Tensor  # (L, neff_max) long, one tap per surviving cluster
    n_taps: torch.Tensor  # (L,) long, per-link tap count
    n_taps_max: int
    # per-link scalar tensors (L,)
    max_doppler: torch.Tensor
    dot: torch.Tensor
    # UE-orientation trig, pre-computed with Python math (L,)
    alpha: torch.Tensor
    cos_beta: torch.Tensor
    sin_beta: torch.Tensor
    cos_gamma: torch.Tensor
    sin_gamma: torch.Tensor
    # LOS spike (L,)
    has_los: torch.Tensor  # (L,) bool
    los_angles: torch.Tensor  # (L, 4) [aod, zod, aoa, zoa] rad
    k_factor: torch.Tensor  # (L,) (0 for NLOS)
    los_scale: torch.Tensor  # (L,) sqrt(1/(K+1)) for LOS else 1.0
    los_coef_mag: torch.Tensor  # (L,) sqrt(K/(K+1)) for LOS else 0.0
    expv_los: torch.Tensor  # (L,) max_doppler*sin(zoaLOS)*cos(aoaLOS - DoT) (0 for NLOS)
    los_tap: torch.Tensor  # (L,) long, the first cluster's tap, which carries the LOS ray


@dataclass(frozen=True)
class _BatchedStateArrays:
    """Computed arrays needed to materialize per-link acceleration state."""

    expv: torch.Tensor
    path_gain: torch.Tensor
    kronp: torch.Tensor
    tap_assign: torch.Tensor
    kp_los: torch.Tensor
    m_r: int


def _accumulate_batched_taps(
    inp: BatchedLinkInputs, actual_term: torch.Tensor, m_r: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Route a chunk's cluster rays into one flat tap accumulator."""
    real_dtype = actual_term.real.dtype
    complex_dtype = torch.complex128 if real_dtype == torch.float64 else torch.complex64
    device = actual_term.device
    num_links, neff_max, _, num_rx, num_tx = actual_term.shape
    ray_sub = _ray_sub_index(m_r)
    tap_assign = inp.cl_taps[:, :neff_max].unsqueeze(-1).expand(num_links, neff_max, m_r).clone()
    links = torch.arange(num_links, device=device)
    for j in range(2):
        tap_assign[links, inp.strongest[:, j]] = inp.subcl_taps[:, ray_sub, j]
    link_offset = torch.arange(num_links, device=device)[:, None, None] * inp.n_taps_max
    flat_tap = (tap_assign + link_offset).reshape(-1)
    h_flat = torch.zeros(
        num_links * inp.n_taps_max, num_rx, num_tx, dtype=complex_dtype, device=device
    )
    h_flat.index_add_(0, flat_tap, actual_term.reshape(-1, num_rx, num_tx))
    return h_flat.reshape(num_links, inp.n_taps_max, num_rx, num_tx), tap_assign


def _apply_batched_los(
    h_time: torch.Tensor, inp: BatchedLinkInputs, layout: _AntennaLayout, t_val: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Add the LOS tap-zero spike for every link in a chunk."""
    real_dtype = h_time.real.dtype
    complex_dtype = torch.complex128 if real_dtype == torch.float64 else torch.complex64
    device = h_time.device
    fr_los, ar_los = _ut_factor_batched(
        layout.nry,
        layout.nrz,
        inp.los_angles[:, 2],
        inp.los_angles[:, 3],
        inp.alpha,
        inp.cos_beta,
        inp.sin_beta,
        inp.cos_gamma,
        inp.sin_gamma,
        layout.pol,
    )
    ft_los, at_los = upa_array_factor(
        layout.nty,
        layout.ntz,
        inp.los_angles[:, 0],
        inp.los_angles[:, 1],
        layout.th_o,
        layout.pol,
        layout.downtilt_deg,
        layout.subarray_v,
        layout.spacingz,
        layout.subarray_h,
    )
    pol_mat_los = torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=complex_dtype, device=device)
    m1 = ar_los[:, :, None] * at_los[:, None, :]
    m2 = fr_los.conj().transpose(-2, -1) @ pol_mat_los @ ft_los.to(complex_dtype)
    kp_los = _batched_kron(m1, m2)
    h_time = h_time * inp.los_scale[:, None, None, None]
    doppler_los = _polar(torch.ones_like(inp.expv_los), 2.0 * math.pi * inp.expv_los * t_val)
    spike = (doppler_los * inp.los_coef_mag).to(complex_dtype)[:, None, None] * kp_los
    links = torch.arange(h_time.shape[0], device=device)
    h_time[links, inp.los_tap] = h_time[links, inp.los_tap] + torch.where(
        inp.has_los[:, None, None], spike, torch.zeros((), dtype=complex_dtype, device=device)
    )
    return h_time, kp_los


def _build_batched_accels(
    inp: BatchedLinkInputs, arrays: _BatchedStateArrays
) -> list[LinkState | None]:
    """Compact padded chunk arrays into the public per-link state objects."""
    accels: list[LinkState | None] = []
    sizes = zip(inp.n_cl.tolist(), inp.n_taps.tolist(), strict=True)
    for li, (neff, n_taps) in enumerate(sizes):
        is_los = bool(inp.has_los[li])
        accels.append(
            LinkState(
                max_doppler_freq=float(inp.max_doppler[li]),
                n_cl=int(neff),
                m_r=arrays.m_r,
                n_taps=int(n_taps),
                expv=arrays.expv[li, :neff].clone(),
                pg=arrays.path_gain[li, :neff].clone(),
                kp=arrays.kronp[li, :neff].clone(),
                subcl_taps=inp.subcl_taps[li].clone(),
                cl_taps=inp.cl_taps[li, :neff].clone(),
                tap_assign=arrays.tap_assign[li, :neff].clone(),
                has_los=is_los,
                k_factor=(float(inp.k_factor[li]) if is_los else None),
                expv_los=(float(inp.expv_los[li]) if is_los else None),
                kp_los=(arrays.kp_los[li].clone() if is_los else None),
                los_tap=int(inp.los_tap[li]),
            )
        )
    return accels


def channel_generation_uma_accel_batched(
    inp: BatchedLinkInputs,
    *,
    th_o: float,
    nty: int,
    ntz: int,
    subarray_v: int,
    spacingz: float,
    downtilt_deg: float,
    nry: int,
    nrz: int,
    pol: int,
    m_r: int,
    islot: int,
    slot_duration: float,
    num_of_samples_per_slot: int,
    switch_acceleration: bool,
    subarray_h: int = 1,
) -> tuple[torch.Tensor, list[LinkState | None]]:
    """Vectorized, chunk-batched port of :func:`channel_generation_uma_accel`.

    Builds the time-domain CIR for a whole chunk of ``L`` links at once (leading
    ``link`` dimension), collapsing the per-link Python/op dispatch of the eager
    builder into a handful of batched tensor ops. The orientation trig is
    pre-computed with the same Python ``math`` functions and padded clusters carry
    ``pn = 0``, so they mask out of the tap accumulation.

    The arithmetic is identical to the per-link path — both Tx blocks derive their
    panel-local angles with the exact TR 38.901 (7.1-7)/(7.1-8) transform — which
    ``test_batched_matches_eager`` and ``test_generate_cirs_ue_batched_parity`` in
    ``tests/channel/test_channel.py`` enforce.

    Returns ``(h_time_b, accels)`` with ``h_time_b`` of shape ``(L, n_taps_max,
    numRx, numTx)`` (zero-padded past each link's own ``n_taps``) and ``accels`` a
    length-``L`` list of per-link :class:`LinkState` (sliced + compacted to each
    link's own ``Neff`` / ``Ncl`` so it matches the eager struct exactly), or all
    ``None`` when ``switch_acceleration`` is falsy.
    """
    real_dtype = inp.aoa.real.dtype
    complex_dtype = torch.complex128 if real_dtype == torch.float64 else torch.complex64
    device = inp.aoa.device
    if pol != 2:
        raise NotImplementedError(
            f"channel_generation_batched: pol={pol} out of scope (only cross-pol pol==2)."
        )
    if nrz != 1:
        raise NotImplementedError(
            f"channel_generation_batched: Nrz={nrz} out of scope (UE vertical dim must be 1)."
        )
    if num_of_samples_per_slot != 1:
        raise NotImplementedError(
            f"channel_generation_batched: numOfSamplesPerSlot="
            f"{num_of_samples_per_slot} out of scope."
        )

    dev = device
    L = inp.aoa.shape[0]
    t_val = (islot - 1) * slot_duration  # t_slot[0] (numOfSamplesPerSlot == 1)

    aoa = inp.aoa.to(real_dtype)
    zoa = inp.zoa.to(real_dtype)
    aod = inp.aod.to(real_dtype)
    zod = inp.zod.to(real_dtype)
    xpr = inp.xpr.to(real_dtype)
    pn = inp.pn.to(real_dtype)
    in_ph = inp.in_ph.to(real_dtype)

    # broadcast helpers for the per-link scalars over (L, neff_max, M_r)
    md = inp.max_doppler[:, None, None]
    dot = inp.dot[:, None, None]
    alpha = inp.alpha[:, None, None]
    cb = inp.cos_beta[:, None, None]
    sb = inp.sin_beta[:, None, None]
    cg = inp.cos_gamma[:, None, None]
    sg = inp.sin_gamma[:, None, None]

    # --- Doppler + path gain ------------------------------------------------ #
    expv = md * torch.sin(zoa) * torch.cos(aoa - dot)  # (L, neff, M_r), eq. 7.5-25
    doppler = _polar(torch.ones_like(expv), 2.0 * math.pi * expv * t_val)
    path_gain = torch.sqrt(pn / m_r)  # (L, neff)

    # cross-pol coupling matrix (L, neff, M_r, 2, 2)
    pol_mat = _cross_pol_matrix(xpr, in_ph)

    # --- Rx (UT) inline array factor (downtilt-free, raw ZOA/AOA) ----------- #
    fr, ar_vec = _ut_factor_batched(nry, nrz, aoa, zoa, alpha, cb, sb, cg, sg, pol)

    # --- Tx (UPA) inline array factor: exact 7.1.3 transform (see eager path) - #
    ft, at_vec = _tx_array_factor(
        aod,
        zod,
        th_o=th_o,
        nty=nty,
        ntz=ntz,
        downtilt_deg=downtilt_deg,
        subarray_v=subarray_v,
        spacingz=spacingz,
        subarray_h=subarray_h,
    )

    # per-ray kron((ar*at.'), (Fr'*pol_mat*Ft))
    term2 = fr.conj().transpose(-2, -1) @ pol_mat @ ft  # (L, neff, M_r, 2, 2)
    term1 = ar_vec[..., :, None] * at_vec[..., None, :]  # (L, neff, M_r, nr, nt)
    kronp = _batched_kron(term1, term2)

    x = doppler * path_gain[..., None]  # (L, neff, M_r)
    actual_term = x[..., None, None] * kronp  # (L, neff, M_r, numRx, numTx)
    # zero out padded (non-surviving) clusters so they contribute nothing and any
    # non-finite values produced from pad angles never reach the accumulator.
    actual_term = torch.where(
        inp.cluster_mask[:, :, None, None, None],
        actual_term,
        torch.zeros((), dtype=complex_dtype, device=dev),
    )

    h_time_b, tap_assign = _accumulate_batched_taps(inp, actual_term, m_r)
    layout = _AntennaLayout(
        th_o, nty, ntz, subarray_v, spacingz, downtilt_deg, nry, nrz, pol, subarray_h
    )
    h_time_b, kp_los = _apply_batched_los(h_time_b, inp, layout, t_val)

    if not switch_acceleration:
        return h_time_b, [None] * L

    arrays = _BatchedStateArrays(expv, path_gain, kronp, tap_assign, kp_los, m_r)
    return h_time_b, _build_batched_accels(inp, arrays)


def update_cir_accel(
    accel: LinkState,
    has_los: int | bool,
    t_slot: torch.Tensor | float,
) -> torch.Tensor:
    """Regenerate the time-domain CIR ``H`` for a slot.

    ``t_slot`` is the per-slot sample-time vector (only ``t_slot[0]`` is used);
    a bare scalar is also accepted. Returns ``H`` of shape
    ``(N_taps, numRx, numTx)`` in the **time** domain (the caller applies
    :func:`cir_to_frequency`, exactly as the receiver does).

    **Backend dispatch.** This is the per-slot channel-regeneration seam the
    receiver calls. For the native :class:`LinkState` it runs the native
    Doppler-advance below (bit-exact, unchanged). A non-native backend may hand
    the receiver its own accel object that exposes
    ``update_cir(has_los, t_slot) -> H_time``; such objects are delegated to here
    so the receiver stays backend-agnostic and untouched.
    """
    if not isinstance(accel, LinkState):
        return accel.update_cir(int(bool(has_los)), t_slot)

    real_dtype, complex_dtype, device = accel.expv.dtype, accel.kp.dtype, accel.kp.device
    if torch.is_tensor(t_slot):
        t0 = t_slot.reshape(-1)[0].to(device=device, dtype=real_dtype)
    else:
        t0 = torch.as_tensor(float(t_slot), dtype=real_dtype, device=device)

    n_cl, m_r, num_rx, num_tx = accel.kp.shape
    doppler = _polar(torch.ones_like(accel.expv), 2.0 * math.pi * accel.expv * t0)
    x = doppler * accel.pg[:, None]  # (N_cl, M_r)
    actual_term = x[..., None, None] * accel.kp  # (N_cl, M_r, numRx, numTx)

    h_time = torch.zeros(accel.n_taps, num_rx, num_tx, dtype=complex_dtype, device=device)
    h_time.index_add_(
        0, accel.tap_assign.reshape(-1), actual_term.reshape(n_cl * m_r, num_rx, num_tx)
    )

    if has_los:
        assert accel.k_factor is not None
        assert accel.expv_los is not None
        assert accel.kp_los is not None
        k_factor = accel.k_factor
        doppler_los = _polar(
            torch.ones((), dtype=real_dtype, device=device),
            (2.0 * math.pi * accel.expv_los * t0).to(real_dtype),
        )
        h_time = h_time * math.sqrt(1.0 / (k_factor + 1.0))
        coef = doppler_los * math.sqrt(k_factor / (k_factor + 1.0))
        h_time[accel.los_tap] = h_time[accel.los_tap] + coef * accel.kp_los
    return h_time


def cir_to_frequency(
    h_time: torch.Tensor, size_fft: int, *, ofdm_convention: bool = True
) -> torch.Tensor:
    """``fftshift(fft(H, N, taps))`` — CIR taps to frequency-domain channel.

    Operates on the tap axis ``dim=-3`` (accepts both ``(N_taps, numRx, numTx)``
    and leading-batched ``(..., N_taps, numRx, numTx)``).

    Args:
        h_time: Time-domain CIR tensor.
        size_fft: DFT size (zero-pads if ``N_taps < size_fft``).
        ofdm_convention: If ``True`` (default), omits the division so
            ``||H_freq||² = N × ||h_time||²``, matching the physical OFDM
            transfer function ``H(fₖ) = Σ aₗ exp(-j2πfₖτₗ)``. If ``False``,
            divides by ``sqrt(N)`` so ``||H_freq||² = ||h_time||²``.
    """
    hf = torch.fft.fft(h_time, n=size_fft, dim=-3)
    hf = torch.fft.fftshift(hf, dim=-3)
    if not ofdm_convention:
        hf = hf / math.sqrt(size_fft)
    return hf


@dataclass
class BatchedLinkState:
    """Pre-stacked LinkState tensors for batched gen_slot computation.

    Holds the active (non-None) links only, padded to ``n_cl_max`` clusters,
    ready for a single batched pass through the Doppler-advance + FFT pipeline.
    """

    n_links: int  # L (active links only)
    size_fft: int
    num_ues: int  # for reshaping back
    num_cells: int  # for reshaping back
    active_mask: torch.Tensor  # (num_ues, num_cells) bool — which (ue,cell) pairs are active
    expv: torch.Tensor  # (L, n_cl_max, m_r) real
    pg: torch.Tensor  # (L, n_cl_max) real
    kp: torch.Tensor  # (L, n_cl_max, m_r, num_rx, num_tx) complex
    tap_assign: torch.Tensor  # (L, n_cl_max, m_r) long — masked below size_fft
    cluster_mask: torch.Tensor  # (L, n_cl_max) bool
    has_los_any: bool  # whether any link has LOS (skip LOS block if False)
    k_factor: torch.Tensor  # (L,) real — 0.0 for NLOS
    expv_los: torch.Tensor  # (L,) real — 0.0 for NLOS
    kp_los: torch.Tensor  # (L, num_rx, num_tx) complex — zeros for NLOS
    los_tap: torch.Tensor  # (L,) long — the first cluster's tap, where the LOS ray lands

    @classmethod
    def empty(
        cls, size_fft: int, active_mask: torch.Tensor, *, runtime: RuntimeContext | None = None
    ) -> BatchedLinkState:
        """An empty state (no active links) shaped by ``active_mask``.

        ``active_mask`` is the ``(num_ues, num_cells)`` bool grid; when no link is
        active every batched tensor collapses to its zero-length form.

        Args:
            size_fft: Frequency-domain FFT length.
            active_mask: Boolean (num_ues, num_cells) active-link grid.
            runtime: Optional placement and precision context; defaults to CPU float32.

        Returns:
            An empty batched state whose tensors use the selected device and precision.
        """
        runtime = runtime or RuntimeContext(device=active_mask.device)
        real_dtype, complex_dtype, device = (
            runtime.real_dtype,
            runtime.complex_dtype,
            runtime.device,
        )
        num_ues, num_cells = active_mask.shape
        return cls(
            n_links=0,
            size_fft=size_fft,
            num_ues=int(num_ues),
            num_cells=int(num_cells),
            active_mask=active_mask,
            expv=torch.zeros(0, 1, 1, dtype=real_dtype, device=device),
            pg=torch.zeros(0, 1, dtype=real_dtype, device=device),
            kp=torch.zeros(0, 1, 1, 1, 1, dtype=complex_dtype, device=device),
            tap_assign=torch.zeros(0, 1, 1, dtype=torch.long, device=device),
            cluster_mask=torch.zeros(0, 1, dtype=torch.bool, device=device),
            has_los_any=False,
            k_factor=torch.zeros(0, dtype=real_dtype, device=device),
            expv_los=torch.zeros(0, dtype=real_dtype, device=device),
            kp_los=torch.zeros(0, 1, 1, dtype=complex_dtype, device=device),
            los_tap=torch.zeros(0, dtype=torch.long, device=device),
        )


def _collect_active_links(
    states: list[list],
    num_ues: int,
    num_cells: int,
) -> tuple[list[tuple[int, int]], list[LinkState]]:
    """Collect active (ue, cell) positions and their :class:`LinkState` objects.

    ``None`` entries (non-active links) are skipped; only real
    :class:`LinkState` objects are included, in ``[ue][cell]`` iteration order.
    """
    active_positions: list[tuple[int, int]] = []
    active_states: list[LinkState] = []
    for ue_idx in range(num_ues):
        for cell_idx in range(num_cells):
            s = states[ue_idx][cell_idx]
            if s is not None and isinstance(s, LinkState):
                active_positions.append((ue_idx, cell_idx))
                active_states.append(s)
    return active_positions, active_states


@dataclass
class _StackedFields:
    """Batched per-link tensors produced by :func:`_stack_active_states`."""

    expv: torch.Tensor
    pg: torch.Tensor
    kp: torch.Tensor
    tap_assign: torch.Tensor
    cluster_mask: torch.Tensor
    k_factor: torch.Tensor
    expv_los: torch.Tensor
    kp_los: torch.Tensor
    los_tap: torch.Tensor
    has_los_any: bool


def _stack_active_states(
    active_states: list[LinkState], n_cl_max: int, m_r: int, num_rx: int, num_tx: int
) -> _StackedFields:
    """Stack every per-link field into batched tensors in one pass.

    The cluster-dim fields (``expv``/``pg``/``kp``/``tap_assign``) are padded to
    ``n_cl_max``; ``cluster_mask`` marks the real clusters; LOS fields contribute
    zeros for NLOS links (or LOS links with ``k_factor is None``). Iterates
    ``active_states`` once, in the caller's ``[ue][cell]`` order.
    """
    real_dtype = active_states[0].kp.real.dtype
    complex_dtype = torch.complex128 if real_dtype == torch.float64 else torch.complex64
    device = active_states[0].kp.device
    expv, pg, kp, tap, cmask = [], [], [], [], []
    k_factor, expv_los, kp_los, los_tap = [], [], [], []
    has_los_any = False
    for s in active_states:
        pad = n_cl_max - s.n_cl
        ev = s.expv.to(real_dtype).to(device)
        pgv = s.pg.to(real_dtype).to(device)
        kpv = s.kp.to(complex_dtype).to(device)
        ta = s.tap_assign.to(torch.long).to(device)
        if pad > 0:
            ev = torch.cat([ev, torch.zeros(pad, m_r, dtype=real_dtype, device=device)], dim=0)
            pgv = torch.cat([pgv, torch.zeros(pad, dtype=real_dtype, device=device)], dim=0)
            kpv = torch.cat(
                [kpv, torch.zeros(pad, m_r, num_rx, num_tx, dtype=complex_dtype, device=device)],
                dim=0,
            )
            ta = torch.cat([ta, torch.zeros(pad, m_r, dtype=torch.long, device=device)], dim=0)
        mask = torch.zeros(n_cl_max, dtype=torch.bool, device=device)
        mask[: s.n_cl] = True
        los_tap.append(int(s.los_tap))
        expv.append(ev)
        pg.append(pgv)
        kp.append(kpv)
        tap.append(ta)
        cmask.append(mask)
        if s.has_los and s.k_factor is not None:
            assert s.expv_los is not None
            assert s.kp_los is not None
            has_los_any = True
            k_factor.append(float(s.k_factor))
            expv_los.append(float(s.expv_los))
            kp_los.append(s.kp_los.to(complex_dtype).to(device))
        else:
            k_factor.append(0.0)
            expv_los.append(0.0)
            kp_los.append(torch.zeros(num_rx, num_tx, dtype=complex_dtype, device=device))
    return _StackedFields(
        expv=torch.stack(expv, dim=0),
        pg=torch.stack(pg, dim=0),
        kp=torch.stack(kp, dim=0),
        tap_assign=torch.stack(tap, dim=0),
        cluster_mask=torch.stack(cmask, dim=0),
        k_factor=torch.tensor(k_factor, dtype=real_dtype, device=device),
        expv_los=torch.tensor(expv_los, dtype=real_dtype, device=device),
        kp_los=torch.stack(kp_los, dim=0),
        los_tap=torch.tensor(los_tap, dtype=torch.long, device=device),
        has_los_any=has_los_any,
    )


def build_batched_link_state(
    states: list[list], size_fft: int, *, runtime: RuntimeContext | None = None
) -> BatchedLinkState:
    """Build a :class:`BatchedLinkState` from a ``states[ue_idx][cell_idx]`` grid.

    ``states`` is the list-of-lists produced by :meth:`NativeUMaModel.gen_drop`
    (indexed ``[ue][cell]``). ``None`` entries (non-active links) are skipped;
    only real :class:`LinkState` objects are included.

    The clusters of every active link are padded to ``n_cl_max`` (the maximum
    ``n_cl`` across all active links) so all tensors share a uniform second
    dimension.

    Tap indices at or beyond ``size_fft`` are dropped to match serial FFT truncation.

    Args:
        states: Nested [ue][cell] LinkState grid; None denotes an inactive link.
        size_fft: FFT length, also the tap truncation limit.
        runtime: Context for an entirely inactive grid; active tensors retain their input device
            and precision.

    Returns:
        Batched tensors with shape (active_links, max_clusters, ...) and an active-link grid
        preserving UE/cell ordering.
    """
    num_ues = len(states)
    num_cells = len(states[0]) if num_ues else 0

    active_positions, active_states = _collect_active_links(states, num_ues, num_cells)
    L = len(active_states)

    # Build the active_mask (num_ues, num_cells) bool tensor.
    active_mask = torch.zeros(num_ues, num_cells, dtype=torch.bool, device="cpu")
    for ue_idx, cell_idx in active_positions:
        active_mask[ue_idx, cell_idx] = True

    if L == 0:
        # No active links — return an empty BatchedLinkState.
        return BatchedLinkState.empty(size_fft, active_mask, runtime=runtime)

    # Infer num_rx, num_tx from the first active link.
    num_rx = active_states[0].kp.shape[-2]
    num_tx = active_states[0].kp.shape[-1]
    m_r = active_states[0].m_r

    # Compute n_cl_max for padding.
    n_cl_max = max(s.n_cl for s in active_states)

    # Stack every padded field in a single pass, in [ue][cell] order.
    f = _stack_active_states(active_states, n_cl_max, m_r, num_rx, num_tx)

    # Match fft(n=size_fft). Without masking, the flattened scatter would send an
    # overflowing tap into the next link's block.
    kp, tap_assign = f.kp, f.tap_assign
    overflow = tap_assign >= size_fft
    if bool(overflow.any()):
        kp = torch.where(
            overflow[..., None, None], torch.zeros((), dtype=kp.dtype, device=kp.device), kp
        )
        tap_assign = tap_assign.masked_fill(overflow, 0)
    kp_los, los_tap = f.kp_los, f.los_tap
    los_overflow = los_tap >= size_fft
    if bool(los_overflow.any()):
        kp_los = torch.where(los_overflow[:, None, None], torch.zeros_like(kp_los), kp_los)
        los_tap = los_tap.masked_fill(los_overflow, 0)

    return BatchedLinkState(
        n_links=L,
        size_fft=size_fft,
        num_ues=num_ues,
        num_cells=num_cells,
        active_mask=active_mask,
        expv=f.expv,
        pg=f.pg,
        kp=kp,
        tap_assign=tap_assign,
        cluster_mask=f.cluster_mask,
        has_los_any=f.has_los_any,
        k_factor=f.k_factor,
        expv_los=f.expv_los,
        kp_los=kp_los,
        los_tap=los_tap,
    )


def gen_slot_batched(batched: BatchedLinkState, t_slot: float) -> torch.Tensor:
    """Batched Doppler-advance + FFT for all active (UE, cell) links.

    Replaces the serial ``update_cir_accel`` + ``cir_to_frequency`` loop in
    :meth:`NativeUMaModel.gen_slot` with a single fused batched pass over all
    ``L`` active links.

    Returns ``h_out`` of shape ``(num_ues, num_cells, size_fft, num_rx, num_tx)``
    complex — zeros for inactive (UE, cell) pairs.

    Args:
        batched: Cached tensors for active links with one device and precision.
        t_slot: Doppler sample time, seconds.

    Returns:
        Complex (num_ues, num_cells, size_fft, num_rx, num_tx) channel, matching the cached state
        device and precision.
    """
    real_dtype = batched.kp.real.dtype
    complex_dtype = torch.complex128 if real_dtype == torch.float64 else torch.complex64
    device = batched.kp.device
    L = batched.n_links
    size_fft = batched.size_fft
    num_ues = batched.num_ues
    num_cells = batched.num_cells

    if L == 0:
        num_rx = batched.kp_los.shape[-2]
        num_tx = batched.kp_los.shape[-1]
        return torch.zeros(
            num_ues, num_cells, size_fft, num_rx, num_tx, dtype=complex_dtype, device=device
        )

    # Infer num_rx, num_tx from kp shape (L, n_cl_max, m_r, num_rx, num_tx).
    num_rx = batched.kp.shape[-2]
    num_tx = batched.kp.shape[-1]

    t0 = float(t_slot)

    # Step 2: Doppler phase — (L, n_cl_max, m_r) complex.
    doppler = _polar(torch.ones_like(batched.expv), 2.0 * math.pi * batched.expv * t0)

    # Step 3: weight by path gain — (L, n_cl_max, m_r).
    x = doppler * batched.pg.unsqueeze(-1)

    # Step 4: weighted channel coefficients — (L, n_cl_max, m_r, num_rx, num_tx).
    actual_term = x.unsqueeze(-1).unsqueeze(-1) * batched.kp

    # Step 5: zero out padded clusters.
    actual_term = actual_term * batched.cluster_mask.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)

    # Step 6: scatter-accumulate into h_buf (L, size_fft, num_rx, num_tx).
    link_offset = torch.arange(L, device=device) * size_fft  # (L,)
    global_idx = (batched.tap_assign + link_offset[:, None, None]).reshape(-1)  # (L*n_cl_max*m_r,)
    h_buf = torch.zeros(L * size_fft, num_rx, num_tx, dtype=complex_dtype, device=device)
    h_buf.index_add_(0, global_idx, actual_term.reshape(-1, num_rx, num_tx))
    h_buf = h_buf.reshape(L, size_fft, num_rx, num_tx)

    # Step 7: LOS correction (branchless for NLOS: k_factor=0 → scale=1, los_coef=0).
    if batched.has_los_any:
        scale = (1.0 / (batched.k_factor + 1.0)).sqrt()  # (L,)
        los_coef = (batched.k_factor / (batched.k_factor + 1.0)).sqrt()  # (L,) — 0 for NLOS
        doppler_los = (
            _polar(
                torch.ones_like(batched.expv_los),
                2.0 * math.pi * batched.expv_los * t0,
            )
            * los_coef
        )  # (L,) complex
        h_buf = h_buf * scale.view(L, 1, 1, 1)
        links = torch.arange(L, device=device)
        h_buf[links, batched.los_tap] = (
            h_buf[links, batched.los_tap] + doppler_los.view(L, 1, 1) * batched.kp_los
        )

    # The unnormalized FFT preserves the physical OFDM transfer-function convention.
    hf = torch.fft.fftshift(torch.fft.fft(h_buf, n=size_fft, dim=1), dim=1)

    # Step 9: reconstruct (num_ues, num_cells, size_fft, num_rx, num_tx).
    h_out = torch.zeros(
        num_ues, num_cells, size_fft, num_rx, num_tx, dtype=complex_dtype, device=device
    )
    active_ues, active_cells = batched.active_mask.nonzero(as_tuple=True)
    for link_idx in range(L):
        ue_idx = int(active_ues[link_idx])
        cell_idx = int(active_cells[link_idx])
        h_out[ue_idx, cell_idx] = hf[link_idx]

    return h_out

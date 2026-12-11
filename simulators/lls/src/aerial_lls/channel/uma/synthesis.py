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

"""Deterministic, reference-compatible UMa CIR and frequency response synthesis.

Rays are evaluated in the physical downlink direction, then port axes are
transposed for uplink. Delay collisions add coherently before evaluating the
CFR. Time queries evolve Doppler only; no geometry or random state is changed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from .config import UmaArray
from .parameters import SUBCLUSTER_RAYS, uma_parameters
from .state import UmaCir, UmaRealization

# Reference speed of light, metres per second.
_C = 3.0e8


def _coordinates(
    values: torch.Tensor | Sequence[float], state: UmaRealization, name: str
) -> torch.Tensor:
    values = torch.as_tensor(values, dtype=state.dtype, device=state.device)
    if (
        values.ndim != 1
        or values.numel() == 0
        or not bool(torch.isfinite(values).all())
    ):
        raise ValueError(f"{name} must be a nonempty finite one-dimensional vector")
    return values


def _round_away(values: torch.Tensor) -> torch.Tensor:
    """C/CUDA round, including negative angles (Torch round uses ties-to-even)."""
    return values.sign() * torch.floor(values.abs() + 0.5)


def _gcs_to_lcs(
    theta: torch.Tensor, phi: torch.Tensor, orientation: tuple[float, float, float]
) -> tuple[torch.Tensor, ...]:
    """38.901 7.1-7/8/15, exactly the reference's normalized rotation."""
    alpha, beta, gamma = orientation
    beta, gamma = math.radians(beta), math.radians(gamma)
    sb, cb, sg, cg = math.sin(beta), math.cos(beta), math.sin(gamma), math.cos(gamma)
    theta, dphi = torch.deg2rad(theta), torch.deg2rad(phi - alpha)
    st, ct, sd, cd = theta.sin(), theta.cos(), dphi.sin(), dphi.cos()
    local_theta = torch.acos(
        (cb * cg * ct + (sb * cg * cd - sg * sd) * st).clamp(-1, 1)
    )
    local_phi = torch.atan2(
        cb * sg * ct + (sb * sg * cd + cg * sd) * st, cb * st * cd - sb * ct
    )
    psi = torch.atan2(
        sg * cd + sb * cg * sd, sg * ct * sd + cg * (cb * st - sb * ct * cd)
    )
    return local_theta, local_phi, psi


def _panel_response(
    array: UmaArray,
    orientation: tuple[float, float, float],
    theta: torch.Tensor,
    phi: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """GCS field components and array phasors, each [port, *ray_shape]."""
    local_theta, local_phi, psi = _gcs_to_lcs(theta, phi, orientation)
    amplitude = torch.ones_like(theta)
    if array.pattern == "directional":
        # The reference evaluates a sampled integer-degree lookup table. Its
        # rounding and combined attenuation cap are part of numerical parity.
        theta_idx = _round_away(torch.rad2deg(local_theta)).remainder(360)
        theta_idx = torch.where(theta_idx > 180, 360 - theta_idx, theta_idx)
        phi_idx = _round_away(torch.rad2deg(local_phi)).remainder(360)
        phi_idx = torch.where(phi_idx >= 180, phi_idx - 360, phi_idx)
        av = -(12 * ((theta_idx - 90) / 65).square()).clamp(max=30)
        ah = -(12 * (phi_idx / 65).square()).clamp(max=30)
        amplitude = torch.pow(10.0, ((av + ah).clamp(min=-30) + 8) / 20)
    ports = torch.arange(array.num_ports, device=theta.device)
    p = len(array.polarization_deg)
    shape = (-1,) + (1,) * theta.ndim
    slant = torch.deg2rad(theta.new_tensor(array.polarization_deg)[ports % p]).reshape(
        shape
    )
    # Rotate the local field [cos(zeta), sin(zeta)] by psi into GCS.
    field_theta = amplitude * torch.cos(slant + psi)
    field_phi = amplitude * torch.sin(slant + psi)
    y = ((ports // p) % array.n).reshape(shape) * array.horizontal_spacing_wavelengths
    z = ((ports // (array.n * p)) % array.m).reshape(
        shape
    ) * array.vertical_spacing_wavelengths
    phase = (
        2 * math.pi * (local_theta.sin() * local_phi.sin() * y + local_theta.cos() * z)
    )
    return field_theta, field_phi, torch.polar(torch.ones_like(phase), phase)


def _static_rays(state: UmaRealization) -> torch.Tensor:
    """Polarization and array factors [UE port, BS port, cluster, ray]."""
    config, clusters = state.config, state.clusters
    rt, rp, ra = _panel_response(
        config.ue_array,
        config.ue_orientation_deg,
        clusters.theta_n_m_ZOA,
        clusters.phi_n_m_AoA,
    )
    tt, tp, ta = _panel_response(
        config.bs_array,
        config.bs_orientation_deg,
        clusters.theta_n_m_ZOD,
        clusters.phi_n_m_AoD,
    )
    phases = torch.polar(torch.ones_like(clusters.randomPhases), clusters.randomPhases)
    cross = clusters.xpr.rsqrt()
    tx_theta = phases[..., 0] * tt + phases[..., 1] * cross * tp
    tx_phi = phases[..., 2] * cross * tt + phases[..., 3] * tp
    return (
        (rt[:, None] * tx_theta[None, :] + rp[:, None] * tx_phi[None, :])
        * ra[:, None]
        * ta[None, :]
    )


def _doppler(
    theta: torch.Tensor, phi: torch.Tensor, state: UmaRealization, times: torch.Tensor
) -> torch.Tensor:
    theta, phi = torch.deg2rad(theta), torch.deg2rad(phi)
    vx, vy, vz = state.config.velocity_mps
    speed = theta.sin() * (phi.cos() * vx + phi.sin() * vy) + theta.cos() * vz
    phase = (
        (2 * math.pi * state.config.carrier_frequency_hz / _C)
        * speed[..., None]
        * times
    )
    return torch.polar(torch.ones_like(phase), phase)


def _los(state: UmaRealization, times: torch.Tensor) -> torch.Tensor:
    config, link = state.config, state.link
    theta_aoa = times.new_tensor(link.theta_LOS_ZOA)
    phi_aoa = times.new_tensor(link.phi_LOS_AOA)
    rt, rp, ra = _panel_response(
        config.ue_array, config.ue_orientation_deg, theta_aoa, phi_aoa
    )
    tt, tp, ta = _panel_response(
        config.bs_array,
        config.bs_orientation_deg,
        times.new_tensor(link.theta_LOS_ZOD),
        times.new_tensor(link.phi_LOS_AOD),
    )
    fields = (
        (rt[:, None] * tt[None, :] - rp[:, None] * tp[None, :])
        * ra[:, None]
        * ta[None, :]
    )
    # The reference stores distance and wavelength as float32, evaluates the
    # M_PI expression in double, then stores the phase in float32. Retain
    # this rounding even for complex128 output: a carrier-scale phase of
    # thousands of radians otherwise exceeds the shared-state tolerance.
    carrier32 = torch.tensor(
        config.carrier_frequency_hz, dtype=torch.float32, device=times.device
    )
    wavelength32 = _C / carrier32
    distance32 = torch.tensor(link.d3d, dtype=torch.float32, device=times.device)
    phase = (
        (-2 * math.pi * distance32.double() / wavelength32.double())
        .float()
        .to(times.dtype)
    )
    propagation = torch.polar(torch.ones_like(phase), phase)
    return fields[..., None] * propagation * _doppler(theta_aoa, phi_aoa, state, times)


def uma_cir(
    realization: UmaRealization,
    *,
    times_seconds: torch.Tensor | Sequence[float],
    remove_large_scale_gain: bool = False,
) -> UmaCir:
    """Return sorted sample-quantized CIR taps at fixed-geometry Doppler times.

    With propagation delay enabled, Doppler time also includes d3d/c and raster
    delays include d3d/c + delta_tau. Taps at the same sample add coherently.

    Args:
        realization: Owned state defining geometry, propagation, tensor device
            and real precision (float32 or float64).
        times_seconds: Nonempty finite one-dimensional tensor or sequence of
            absolute query times in seconds, converted to the state's device
            and precision. Geometry and random state remain fixed.
        remove_large_scale_gain: Remove only the common amplitude multiplier
            10**((-pathloss+SF)/20), preserving antenna fields and fading.

    Returns:
        UmaCir with sorted integer delay_samples at config.sample_rate_hz and
        complex coefficients [rx, tx, tap, time] on the state's device.
        Precision is complex64 for float32 state, complex128 for float64.
        Uplink uses BS-RX/UE-TX ports; downlink uses UE-RX/BS-TX ports.
    """
    times = _coordinates(times_seconds, realization, "times_seconds")
    config, link, clusters = realization.config, realization.link, realization.clusters
    if config.include_propagation_delay:
        times = times + link.d3d / _C
    static = _static_rays(realization)
    doppler = _doppler(clusters.theta_n_m_ZOA, clusters.phi_n_m_AoA, realization, times)
    los = config.outdoor and link.losInd
    k_linear = 10 ** (link.K / 10) if los else 0.0
    los_power = k_linear / (k_linear + 1)
    # UMa table 7.5-6; reference C_DS values are nanoseconds.
    c_ds_seconds = (
        uma_parameters(
            config.carrier_frequency_hz,
            outdoor=config.outdoor,
            los=los,
            parameter_version=config.parameter_version,
        ).c_ds_ns
        * 1e-9
    )
    strongest = set(clusters.strongest2clustersIdx.tolist())
    tap_delays, tap_coefficients = [], []
    for cluster in range(clusters.delays.numel()):
        power = clusters.powers[cluster]
        if los and cluster == 0:
            power = (power - los_power).clamp(min=0)
        amplitude = (power / 20).sqrt()
        groups = SUBCLUSTER_RAYS if cluster in strongest else (tuple(range(20)),)
        for subcluster, rays in enumerate(groups):
            index = torch.tensor(rays, device=realization.device)
            coeff = torch.einsum(
                "abr,rt->abt", static[:, :, cluster, index], doppler[cluster, index]
            )
            tap_coefficients.append(coeff * amplitude)
            tap_delays.append(
                clusters.delays[cluster] + subcluster * 1.28 * c_ds_seconds
            )
    coefficients = torch.stack(tap_coefficients, dim=2)
    if los:
        coefficients[:, :, 0, :] += math.sqrt(los_power) * _los(realization, times)
    delays = torch.stack(tap_delays)
    if config.include_propagation_delay:
        delays = delays + link.d3d / _C + link.delta_tau
    delay_samples = _round_away(delays * config.sample_rate_hz).to(torch.int64)
    unique, inverse = torch.unique(delay_samples, sorted=True, return_inverse=True)
    # Accumulate in dense-tap order. This also avoids CUDA index_add atomic
    # reductions, keeping a repeated query deterministic on each backend.
    merged = torch.stack(
        [coefficients[:, :, inverse == i, :].sum(dim=2) for i in range(unique.numel())],
        dim=2,
    )
    if not remove_large_scale_gain:
        merged = merged * 10 ** ((-link.pathloss + link.SF) / 20)
    if config.uplink:
        merged = merged.transpose(0, 1)
    return UmaCir(unique, merged)


def uma_frequency_response(
    realization: UmaRealization,
    *,
    times_seconds: torch.Tensor | Sequence[float],
    frequencies_hz: torch.Tensor | Sequence[float],
    remove_large_scale_gain: bool = False,
) -> torch.Tensor:
    """Evaluate the quantized CIR at signed offsets from the carrier.

    No FFT normalization, layer-power normalization or precoder scaling is
    applied. The frequency-dependent intermediate has axes [tap, frequency].

    Args:
        realization: Owned state defining geometry, propagation, tensor device
            and real precision (float32 or float64).
        times_seconds: Nonempty finite one-dimensional tensor or sequence of
            absolute Doppler query times in seconds.
        frequencies_hz: Nonempty finite one-dimensional tensor or sequence of
            signed frequency offsets from the carrier in Hz. Both coordinate
            vectors are converted to the state's device and precision.
        remove_large_scale_gain: Remove only the common pathloss/shadow-fading
            amplitude, preserving antenna fields and small-scale fading.

    Returns:
        CFR [rx, tx, frequency, time] on the state's device, complex64 for
        float32 state or complex128 for float64. Uplink uses BS-RX/UE-TX ports;
        downlink uses UE-RX/BS-TX ports, without conjugating the port transpose.
    """
    frequencies = _coordinates(frequencies_hz, realization, "frequencies_hz")
    cir = uma_cir(
        realization,
        times_seconds=times_seconds,
        remove_large_scale_gain=remove_large_scale_gain,
    )
    phase = (
        -2
        * math.pi
        * cir.delay_samples.to(realization.dtype)[:, None]
        * frequencies[None, :]
    )
    phase = phase / realization.config.sample_rate_hz
    factors = torch.polar(torch.ones_like(phase), phase)
    return torch.einsum("abkt,kf->abft", cir.coefficients, factors)

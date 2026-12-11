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

"""GPU-native explicit CDL-A/B/C realization translated from pinned LLS.

This module implements the continuous-ray subset exercised by PUSCH
performance TC7801..7808.  Static fractional-delay coefficients are prepared
once; waveform filtering, Doppler evolution, spatial projection, delay, and
CFO remain on the selected CUDA device.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as torch_functional

from aerial_lls.runtime import ThreefryStream, rng_draw_site

from .awgn import apply_time_impairments, reshape_fortran
from .cdl_parameters import CDL_PARAM

_RAY_OFFSETS = (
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
)

_PROFILE_SUFFIX = {
    "CDL-A": "A",
    "CDL-A-customized": "A",
    "CDL-B": "B",
    "CDL-C": "C",
}


def _profile_parameters(profile: str) -> tuple[np.ndarray, np.ndarray]:
    try:
        suffix = _PROFILE_SUFFIX[profile]
    except KeyError as error:
        raise NotImplementedError(f"CDL profile {profile!r} is not migrated") from error
    return (
        np.asarray(CDL_PARAM[f"DPA_{suffix}"], dtype=np.float64),
        np.asarray(CDL_PARAM[f"PCP_{suffix}"], dtype=np.float64),
    )


@dataclass(frozen=True, slots=True)
class CdlRealization:
    path_filters: torch.Tensor
    ray_initial: torch.Tensor
    ray_doppler_hz: torch.Tensor
    batched_matrix: torch.Tensor | None = None
    batch_samples: int | None = None

    @property
    def fir_length(self) -> int:
        return int(self.path_filters.shape[0])

    @property
    def path_count(self) -> int:
        return int(self.path_filters.shape[1])


def _normalize_angles(
    azimuth: torch.Tensor, zenith: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    zenith = torch.remainder(zenith, 360.0)
    reflected = zenith > 180.0
    zenith = torch.where(reflected, 360.0 - zenith, zenith)
    azimuth = torch.where(reflected, azimuth + 180.0, azimuth)
    return torch.remainder(azimuth + 180.0, 360.0) - 180.0, zenith


def _direction(azimuth: torch.Tensor, zenith: torch.Tensor) -> torch.Tensor:
    azimuth = torch.deg2rad(azimuth)
    zenith = torch.deg2rad(zenith)
    return torch.stack(
        (
            torch.sin(zenith) * torch.cos(azimuth),
            torch.sin(zenith) * torch.sin(azimuth),
            torch.cos(zenith),
        ),
        dim=-1,
    )


def _field_amplitude(
    antenna_pattern: str,
    zenith: torch.Tensor,
    azimuth: torch.Tensor,
) -> torch.Tensor:
    if antenna_pattern == "isotropic":
        return torch.ones_like(zenith)
    if antenna_pattern != "38.901":
        raise ValueError(f"unsupported CDL antenna pattern {antenna_pattern!r}")
    vertical = -torch.minimum(
        12.0 * ((zenith - 90.0) / 65.0) ** 2,
        torch.full_like(zenith, 30.0),
    )
    horizontal = -torch.minimum(
        12.0 * (azimuth / 65.0) ** 2,
        torch.full_like(azimuth, 30.0),
    )
    attenuation = -torch.minimum(
        -(vertical + horizontal), torch.full_like(zenith, 30.0)
    )
    return torch.sqrt(torch.pow(10.0, (8.0 + attenuation) / 10.0))


def _array_geometry(
    array_size: tuple[int, int, int],
    array_spacing: tuple[float, float],
    polarization_angles: tuple[float, ...],
    *,
    device: torch.device,
    dtype: torch.dtype = torch.float64,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, columns, polarizations = array_size
    vertical_spacing, horizontal_spacing = array_spacing
    if min(array_size) < 1:
        raise ValueError("CDL antenna array dimensions must be positive")
    if len(polarization_angles) < polarizations:
        raise ValueError("one CDL angle is required for each polarization")
    locations: list[tuple[float, float, float]] = []
    slants: list[float] = []
    # Preserve LLS/MATLAB element ordering: polarization, column, row.
    for polarization in range(polarizations):
        for column in range(columns):
            for row in range(rows):
                locations.append(
                    (
                        0.0,
                        (column - (columns - 1) / 2.0) * horizontal_spacing,
                        (row - (rows - 1) / 2.0) * vertical_spacing,
                    )
                )
                slants.append(polarization_angles[polarization])
    return (
        torch.as_tensor(locations, dtype=dtype, device=device).transpose(0, 1),
        torch.deg2rad(torch.as_tensor(slants, dtype=dtype, device=device)),
    )


def _delay_filters(delay_samples: np.ndarray) -> np.ndarray:
    phases = 50
    length = 16
    filter_delay = 7
    beta = 0.1102 * (70.0 - 8.71)
    count = phases * length + 1
    prototype = (
        np.sinc((np.arange(count) - (count - 1) / 2) / phases) * np.kaiser(count, beta)
    )[:-1]
    polyphase = prototype.reshape((phases, -1), order="F")
    phase_grid = np.concatenate(([0.0], np.arange(phases - 1, 0, -1) / phases, [1.0]))
    values: list[tuple[np.ndarray, np.ndarray]] = []
    maximum = 0
    for delay in delay_samples:
        integer = math.floor(float(delay))
        fractional = float(delay) % 1.0
        phase = int(np.argmin(np.abs(fractional - phase_grid)))
        if phase in {0, phases}:
            integer += int(phase == phases)
            indices = np.asarray([integer + filter_delay])
            weights = np.asarray([1.0])
        else:
            indices = integer + np.arange(length)
            weights = polyphase[phase].copy()
        values.append((indices, weights))
        maximum = max(maximum, int(indices[-1]))
    filters = np.zeros((maximum + 1, len(values)), dtype=np.complex128)
    for path, (indices, weights) in enumerate(values):
        filters[indices, path] = weights
    return filters


def _fixture_state(
    config, device: torch.device, clusters: int
) -> tuple[torch.Tensor, torch.Tensor]:
    rays = len(_RAY_OFFSETS)
    stream = ThreefryStream(config.fixture_seed, device=device)
    stream.seek(int(getattr(config, "fixture_rng_offset", 0)))
    with rng_draw_site("channel.cdl.phase"):
        phases = reshape_fortran(stream.rand(clusters * rays * 4), (clusters, rays, 4))
    phases = torch.deg2rad(360.0 * (phases - 0.5))
    resolved = torch.empty((4, clusters, rays), dtype=torch.int64, device=device)
    if int(getattr(config, "fixture_rng_offset", 0)) or getattr(
        config, "natural_ray_coupling", False
    ):
        # Mode-7 calls genCDL2 without a frozen toolbox RayCoupling array.
        # The donor therefore executes four independent randperm(20) calls
        # for every cluster.
        for cluster in range(clusters):
            for angle in range(4):
                with rng_draw_site("channel.cdl.coupling"):
                    resolved[angle, cluster] = (
                        torch.argsort(stream.rand(rays), stable=True) + 1
                    )
    else:
        # TC7801..7808 explicitly construct the 3-column MATLAB-toolbox
        # RayCoupling fixture, which genCDL2 maps to its four angle axes.
        toolbox = torch.empty((clusters, rays, 3), dtype=torch.int64, device=device)
        for cluster in range(clusters):
            for coupling in range(3):
                with rng_draw_site("channel.cdl.coupling"):
                    toolbox[cluster, :, coupling] = (
                        torch.argsort(stream.rand(rays), stable=True) + 1
                    )
        reference = torch.arange(1, rays + 1, dtype=torch.int64, device=device)
        resolved[0] = reference
        resolved[1] = toolbox[:, :, 0]
        resolved[2] = toolbox[:, :, 2]
        resolved[3] = torch.gather(toolbox[:, :, 1], 1, resolved[2] - 1)
    return phases, resolved - 1


def derive_cdl_realization(
    config,
    *,
    device: torch.device | str,
    dtype: torch.dtype = torch.complex128,
) -> CdlRealization:
    target = torch.device(device)
    if dtype not in (torch.complex64, torch.complex128):
        raise ValueError("CDL realization dtype must be complex64 or complex128")
    real_dtype = torch.float32 if dtype == torch.complex64 else torch.float64
    dpa_values, pcp = _profile_parameters(config.profile)
    if config.aod_override_degrees is not None:
        dpa_values = dpa_values.copy()
        dpa_values[:, 3] = config.aod_override_degrees
    dpa = torch.as_tensor(dpa_values, dtype=real_dtype, device=target)
    phases, coupling = _fixture_state(config, target, len(dpa_values))
    phases = phases.to(real_dtype)
    offsets = torch.as_tensor(_RAY_OFFSETS, dtype=real_dtype, device=target)
    c_asa, c_asd, c_zsa, c_zsd, xpr_db = pcp[:5]
    aod = dpa[:, 3, None] + c_asd * offsets[coupling[0]]
    aoa = dpa[:, 2, None] + c_asa * offsets[coupling[1]]
    zod = dpa[:, 5, None] + c_zsd * offsets[coupling[2]]
    zoa = dpa[:, 4, None] + c_zsa * offsets[coupling[3]]
    aod, zod = _normalize_angles(aod, zod)
    aoa, zoa = _normalize_angles(aoa, zoa)
    rx_direction = _direction(aoa, zoa)
    tx_direction = _direction(aod, zod)
    ue_positions, ue_slants = _array_geometry(
        config.ue_array_size,
        config.ue_array_spacing,
        config.ue_polarization_angles,
        device=target,
        dtype=real_dtype,
    )
    bs_positions, bs_slants = _array_geometry(
        config.gnb_array_size,
        config.gnb_array_spacing,
        config.gnb_polarization_angles,
        device=target,
        dtype=real_dtype,
    )
    if ue_positions.shape[1] != config.input_antennas:
        raise ValueError("CDL UE array geometry does not match input_antennas")
    if bs_positions.shape[1] != config.output_antennas:
        raise ValueError("CDL gNB array geometry does not match output_antennas")

    rx_amplitude = _field_amplitude(config.ue_antenna_pattern, zoa, aoa)
    tx_amplitude = _field_amplitude(config.gnb_antenna_pattern, zod, aod)
    rx_field = torch.stack(
        (
            rx_amplitude[..., None] * torch.cos(ue_slants),
            rx_amplitude[..., None] * torch.sin(ue_slants),
        ),
        dim=-1,
    )
    tx_field = torch.stack(
        (
            tx_amplitude[..., None] * torch.cos(bs_slants),
            tx_amplitude[..., None] * torch.sin(bs_slants),
        ),
        dim=-1,
    )
    phase_terms = torch.exp(1j * phases).to(dtype)
    polarization = torch.empty((*phases.shape[:2], 2, 2), dtype=dtype, device=target)
    if not math.isclose(config.xpr_db, float(xpr_db), abs_tol=1e-12):
        raise ValueError(
            f"CDL profile {config.profile!r} requires XPR {xpr_db:g} dB, "
            f"got {config.xpr_db:g} dB"
        )
    cross_polar_scale = 10.0 ** (-xpr_db / 20.0)
    polarization[..., 0, 0] = phase_terms[..., 0]
    polarization[..., 0, 1] = cross_polar_scale * phase_terms[..., 1]
    polarization[..., 1, 0] = cross_polar_scale * phase_terms[..., 2]
    polarization[..., 1, 1] = phase_terms[..., 3]
    field = torch.einsum(
        "crui,crij,crbj->crbu",
        rx_field.to(dtype),
        polarization,
        tx_field.to(dtype),
    )
    rx_spatial = torch.exp(
        1j * 2 * torch.pi * torch.einsum("crd,du->cru", rx_direction, ue_positions)
    ).to(dtype)
    tx_spatial = torch.exp(
        1j * 2 * torch.pi * torch.einsum("crd,db->crb", tx_direction, bs_positions)
    ).to(dtype)
    ray_downlink = (
        field
        * tx_spatial[..., :, None]
        * rx_spatial[..., None, :]
        / math.sqrt(len(_RAY_OFFSETS))
    )
    powers = torch.pow(10.0, dpa[:, 1] / 10.0)
    powers = powers / powers.sum()
    ray_downlink *= torch.sqrt(powers)[:, None, None, None]
    ray_initial = ray_downlink.permute(0, 1, 3, 2).contiguous()
    velocity = torch.tensor((1.0, 0.0, 0.0), dtype=real_dtype, device=target)
    ray_doppler = torch.einsum("crd,d->cr", rx_direction, velocity) * config.doppler_hz
    delays = dpa_values[:, 0] * config.delay_spread_seconds
    filters = torch.as_tensor(
        _delay_filters(delays / config.sample_period_seconds),
        dtype=dtype,
        device=target,
    )
    batched_matrix = None
    batch_samples = None
    if config.update_rate_type == "perSymbol":
        update_rate_hz = 1000.0 * (10 * 2**config.numerology) * 14
        batch_samples = max(1, math.floor(config.sample_rate_hz / update_rate_hz + 0.5))
        frame_samples = math.floor(
            config.frame_count * 10e-3 * config.sample_rate_hz + 0.5
        )
        batch_count = math.ceil(frame_samples / batch_samples)
        times = (
            torch.arange(batch_count, dtype=real_dtype, device=target)
            * batch_samples
            * config.sample_period_seconds
        )
        phasors = torch.exp(
            1j * 2 * torch.pi * times[:, None, None] * ray_doppler[None]
        ).to(dtype)
        gains = torch.einsum("tpr,prio->tpio", phasors, ray_initial)
        batched_matrix = torch.einsum("fp,tpio->ioft", filters, gains)
    elif config.update_rate_type != "perSample":
        raise ValueError(f"unsupported CDL update rate {config.update_rate_type!r}")
    return CdlRealization(
        path_filters=filters,
        ray_initial=ray_initial,
        ray_doppler_hz=ray_doppler,
        batched_matrix=batched_matrix,
        batch_samples=batch_samples,
    )


def _accumulate_exact_per_symbol_cdl_fir(
    source_samples: torch.Tensor,
    input_antennas: int,
    output_antennas: int,
    realization: CdlRealization,
    batch_count: int,
    sample_count: int,
    input_samples: torch.Tensor,
    start_batch: int,
    received_samples: torch.Tensor,
) -> None:
    """Accumulate exact per-symbol CDL FIR contributions in the original input, output and batch order."""
    batched_filters = realization.batched_matrix
    batch_samples = realization.batch_samples
    fir_length = batched_filters.shape[2]
    for input_index in range(input_antennas):
        for output_index in range(output_antennas):
            state = torch.zeros(
                fir_length - 1,
                dtype=batched_filters.dtype,
                device=source_samples.device,
            )
            for batch_index in range(batch_count):
                start = batch_index * batch_samples
                end = min((batch_index + 1) * batch_samples, sample_count)
                local = input_samples[input_index, start:end]
                taps = batched_filters[
                    input_index, output_index, :, start_batch + batch_index
                ]
                full = torch_functional.conv1d(
                    local.reshape(1, 1, -1),
                    taps.flip(0).reshape(1, 1, -1),
                    padding=fir_length - 1,
                ).reshape(-1)
                output = full[: local.numel()].clone()
                if state.numel():
                    output[: min(state.numel(), output.numel())] += state[
                        : min(state.numel(), output.numel())
                    ]
                prior_state = state
                state = full[local.numel() : local.numel() + fir_length - 1].clone()
                if local.numel() < prior_state.numel():
                    state[: prior_state.numel() - local.numel()] += prior_state[
                        local.numel() :
                    ]
                received_samples[output_index, start:end] += output


def apply_cdl_channel_per_symbol(
    samples: torch.Tensor,
    realization: CdlRealization,
    config,
    *,
    current_time_seconds: float,
    fast: bool,
) -> torch.Tensor:
    """Apply LLS's per-symbol piecewise-constant CDL FIR realization."""

    matrix = realization.batched_matrix
    batch_samples = realization.batch_samples
    if matrix is None or batch_samples is None:
        raise ValueError("per-symbol CDL realization has no batched matrix")
    if samples.device != matrix.device:
        raise ValueError("CDL samples and matrix must share a device")
    values = samples.to(matrix.dtype).transpose(0, 1)
    inputs, sample_count = values.shape
    outputs = matrix.shape[1]
    fir_length = matrix.shape[2]
    batch_period = config.sample_period_seconds * batch_samples
    batch_count = math.ceil(sample_count / batch_samples)
    start_batch = math.floor(float(current_time_seconds) / batch_period)
    if start_batch + batch_count > matrix.shape[3]:
        raise ValueError("CDL realization is shorter than the requested slot")

    result = torch.zeros(
        (outputs, sample_count), dtype=matrix.dtype, device=samples.device
    )
    if fast:
        pair_count = inputs * outputs
        state = torch.zeros(
            (inputs, outputs, fir_length - 1),
            dtype=matrix.dtype,
            device=samples.device,
        )
        for batch_index in range(batch_count):
            start = batch_index * batch_samples
            end = min((batch_index + 1) * batch_samples, sample_count)
            length = end - start
            pair_input = (
                values[:, start:end, None]
                .permute(0, 2, 1)
                .expand(inputs, outputs, length)
                .reshape(1, pair_count, length)
            )
            pair_filters = (
                matrix[:, :, :, start_batch + batch_index]
                .reshape(pair_count, fir_length)
                .flip(-1)
                .reshape(pair_count, 1, fir_length)
            )
            full = torch_functional.conv1d(
                pair_input,
                pair_filters,
                padding=fir_length - 1,
                groups=pair_count,
            ).reshape(inputs, outputs, length + fir_length - 1)
            output = full[..., :length].clone()
            if state.shape[-1]:
                consumed = min(state.shape[-1], length)
                output[..., :consumed] += state[..., :consumed]
            prior_state = state
            state = full[..., length : length + fir_length - 1].clone()
            if length < prior_state.shape[-1]:
                state[..., : prior_state.shape[-1] - length] += prior_state[
                    ..., length:
                ]
            result[:, start:end] = output.sum(dim=0)
    else:
        _accumulate_exact_per_symbol_cdl_fir(
            source_samples=samples,
            input_antennas=inputs,
            output_antennas=outputs,
            realization=realization,
            batch_count=batch_count,
            sample_count=sample_count,
            input_samples=values,
            start_batch=start_batch,
            received_samples=result,
        )
    received = result.transpose(0, 1) * config.gain
    return apply_time_impairments(
        received,
        delay_seconds=config.delay_seconds,
        cfo_hz=config.cfo_hz,
        sample_period_seconds=config.sample_period_seconds,
    )


def apply_cdl_channel(
    samples: torch.Tensor,
    realization: CdlRealization,
    config,
    *,
    current_time_seconds: float,
    filter_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply continuous-ray CDL filtering and return the retained FIR state."""

    dtype = realization.ray_initial.dtype
    real_dtype = realization.ray_doppler_hz.dtype
    values = samples.to(dtype)
    sample_count, inputs = values.shape
    paths = realization.path_count
    state_length = realization.fir_length - 1
    expected = (state_length, paths, inputs)
    state = (
        torch.zeros(expected, dtype=dtype, device=values.device)
        if filter_state is None
        else filter_state.clone()
    )
    grouped_input = (
        values.transpose(0, 1)[:, None, :]
        .expand(inputs, paths, sample_count)
        .reshape(1, inputs * paths, sample_count)
    )
    grouped_filters = (
        realization.path_filters.transpose(0, 1)[None]
        .expand(inputs, paths, realization.fir_length)
        .reshape(inputs * paths, 1, realization.fir_length)
        .flip(-1)
    )
    full = torch_functional.conv1d(
        grouped_input,
        grouped_filters,
        padding=state_length,
        groups=inputs * paths,
    ).reshape(inputs, paths, sample_count + state_length)
    delayed = full[..., :sample_count].clone()
    prior = state.permute(2, 1, 0)
    consumed = min(state_length, sample_count)
    delayed[..., :consumed] += prior[..., :consumed]
    next_state = full[..., sample_count : sample_count + state_length].clone()
    if sample_count < state_length:
        next_state[..., : state_length - sample_count] += prior[..., sample_count:]
    next_state = next_state.permute(2, 1, 0).contiguous()

    received = torch.zeros(
        (sample_count, config.output_antennas),
        dtype=dtype,
        device=values.device,
    )
    times = (
        float(current_time_seconds)
        + torch.arange(sample_count, dtype=real_dtype, device=values.device)
        * config.sample_period_seconds
    )
    for first in range(0, sample_count, 4096):
        last = min(first + 4096, sample_count)
        phasors = torch.exp(
            1j
            * 2
            * torch.pi
            * times[first:last, None, None]
            * realization.ray_doppler_hz[None]
        ).to(dtype)
        gains = torch.einsum("npr,prio->npio", phasors, realization.ray_initial)
        received[first:last] = torch.einsum(
            "ipn,npio->no", delayed[:, :, first:last], gains
        )
    received *= config.gain
    received = apply_time_impairments(
        received,
        delay_seconds=config.delay_seconds,
        cfo_hz=config.cfo_hz,
        sample_period_seconds=config.sample_period_seconds,
    )
    return received, next_state


__all__ = [
    "CdlRealization",
    "apply_cdl_channel",
    "apply_cdl_channel_per_symbol",
    "derive_cdl_realization",
]

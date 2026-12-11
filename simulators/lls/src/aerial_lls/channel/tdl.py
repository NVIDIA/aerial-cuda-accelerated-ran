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

"""GPU-native custom TDL channel translated from pinned LLS behavior."""

from __future__ import annotations

import math
from dataclasses import replace

import torch
import torch.nn.functional as torch_functional

from aerial_lls.runtime import ThreefryStream, rng_draw_site

from .awgn import reshape_fortran
from .fading import _fading_chan_batched_fast


def derive_tdl_matrix(
    config,
    *,
    device: torch.device | str,
    dtype: torch.dtype = torch.complex128,
    start_batch: int = 0,
    stable_ray_reduction: bool = False,
    num_batches: int | None = None,
) -> torch.Tensor:
    """Generate LLS's 48-ray low-correlation TDL realization on-device."""

    target = torch.device(device)
    if int(start_batch) < 0:
        raise ValueError("TDL start batch must be nonnegative")
    resolved_num_batches = (
        config.num_batches if num_batches is None else int(num_batches)
    )
    if resolved_num_batches < 1:
        raise ValueError("TDL batch count must be positive")
    if dtype not in (torch.complex64, torch.complex128):
        raise ValueError("TDL matrix dtype must be complex64 or complex128")
    real_dtype = torch.float32 if dtype == torch.complex64 else torch.float64
    # LLS initializes every UE channel from one case-level stream, while
    # UEtransmitter later resets payload/noise generation to each PDU's seed.
    stream = ThreefryStream(config.phase_rng_seed, device=target)
    stream.seek(config.ul_phase_rng_offset)
    shape = (
        config.input_antennas,
        config.output_antennas,
        len(config.path_delays_ns),
        config.paths_per_tap,
        2,
    )
    with rng_draw_site("channel.tdl.phase"):
        phases = reshape_fortran(stream.rand(math.prod(shape)), shape).to(
            real_dtype
        ) * (2 * torch.pi)
    powers = torch.as_tensor(config.path_powers_db, dtype=real_dtype, device=target)
    powers = torch.pow(10.0, powers / 10.0)
    powers = torch.sqrt(powers / (torch.sum(powers) * config.paths_per_tap))
    time = (
        torch.arange(
            int(start_batch),
            int(start_batch) + resolved_num_batches,
            dtype=real_dtype,
            device=target,
        )
        * config.sample_period_seconds
        * config.batch_samples
    )
    tap = torch.arange(len(config.path_delays_ns), dtype=real_dtype, device=target)[
        :, None
    ]
    path = torch.arange(config.paths_per_tap, dtype=real_dtype, device=target)[None, :]
    alpha = (
        torch.pi
        / 4
        / config.paths_per_tap
        * (tap + 1)
        / (len(config.path_delays_ns) + 2)
    )
    base = torch.pi / 2 / config.paths_per_tap * (path + 0.5)
    frequency_real = config.doppler_hz * torch.cos(base + alpha)
    frequency_imag = config.doppler_hz * torch.cos(base - alpha)
    phase_real = 2 * torch.pi * frequency_real[..., None] * time + phases[..., 0, None]
    phase_imag = 2 * torch.pi * frequency_imag[..., None] * time + phases[..., 1, None]
    paths = powers[None, None, :, None, None] * torch.complex(
        torch.cos(phase_real), torch.cos(phase_imag)
    )
    if stable_ray_reduction:
        # A fixed summation order makes the coefficients independent of the
        # time-axis extent, so full and per-frame realizations are bit exact.
        reduced = paths[:, :, :, 0, :].clone()
        for path_index in range(1, config.paths_per_tap):
            reduced += paths[:, :, :, path_index, :]
        reduced = reduced.to(dtype)
    else:
        # Preserve the pinned one-frame LLS boundary for existing callers.
        reduced = paths.sum(dim=3).to(dtype)
    matrix = torch.zeros(
        (
            config.input_antennas,
            config.output_antennas,
            config.fir_length,
            resolved_num_batches,
        ),
        dtype=dtype,
        device=target,
    )
    for source_tap, destination_tap in enumerate(config.fir_tap_indices):
        matrix[:, :, destination_tap, :] += reduced[:, :, source_tap, :]
    return matrix


def derive_tdl_frame(
    config,
    frame_index: int,
    *,
    device: torch.device | str,
    dtype: torch.dtype = torch.complex128,
) -> torch.Tensor:
    """Generate one globally timed frame from the case's fixed ray phases."""

    if int(frame_index) < 0 or int(frame_index) >= int(config.frame_count):
        raise ValueError("TDL frame index is outside the configured realization")
    frame_config = replace(config, frame_count=1)
    start_batch = tdl_frame_start_batch(config, frame_index)
    stop_batch = min(
        int(config.num_batches),
        (int(frame_index) + 1) * frame_config.num_batches + 1,
    )
    return derive_tdl_matrix(
        frame_config,
        device=device,
        dtype=dtype,
        start_batch=start_batch,
        stable_ray_reduction=True,
        num_batches=stop_batch - start_batch,
    )


def tdl_frame_start_batch(config, frame_index: int) -> int:
    """Absolute origin of a frame window including its left overlap."""

    if int(frame_index) < 0 or int(frame_index) >= int(config.frame_count):
        raise ValueError("TDL frame index is outside the configured realization")
    batches_per_frame = replace(config, frame_count=1).num_batches
    return max(0, int(frame_index) * batches_per_frame - 1)


def _filter_tdl_slot_batches_exact(
    config, samples, matrix, sample_count, dtype, num_batches, values, start_batch
):
    """Apply per-antenna FIR batches in the existing exact accumulation order."""
    result = torch.zeros(
        (config.output_antennas, sample_count), dtype=dtype, device=samples.device
    )
    for input_index in range(config.input_antennas):
        for output_index in range(config.output_antennas):
            state = torch.zeros(
                config.fir_length - 1, dtype=dtype, device=samples.device
            )
            for batch_index in range(num_batches):
                start = batch_index * config.batch_samples
                end = min((batch_index + 1) * config.batch_samples, sample_count)
                local = values[input_index, start:end]
                taps = matrix[input_index, output_index, :, start_batch + batch_index]
                full = torch_functional.conv1d(
                    local.reshape(1, 1, -1),
                    taps.flip(0).reshape(1, 1, -1),
                    padding=config.fir_length - 1,
                ).reshape(-1)
                output = full[: local.numel()].clone()
                if state.numel():
                    count = min(state.numel(), output.numel())
                    output[:count] += state[:count]
                prior_state = state
                state = full[
                    local.numel() : local.numel() + config.fir_length - 1
                ].clone()
                if local.numel() < prior_state.numel():
                    state[: prior_state.numel() - local.numel()] += prior_state[
                        local.numel() :
                    ]
                result[output_index, start:end] += output
    return result


def _delay_continuous_tdl_samples(
    config, matrix, output_antennas, delay_state, received, sample_count
):
    """Apply causal TDL delay and retain the next single-link delay history."""
    delay_samples = round(
        float(config.delay_seconds) / float(config.sample_period_seconds)
    )
    expected_delay = (delay_samples, output_antennas)
    history = (
        torch.zeros(expected_delay, dtype=matrix.dtype, device=matrix.device)
        if delay_state is None
        else delay_state
    )
    if tuple(history.shape) != expected_delay:
        raise ValueError("continuous TDL delay state has the wrong shape")
    if delay_samples:
        delayed_storage = torch.cat((history, received), dim=0)
        delayed = delayed_storage[:sample_count]
        next_delay = delayed_storage[sample_count : sample_count + delay_samples]
    else:
        delayed = received
        next_delay = history
    return (delayed, next_delay)


def _validate_batched_tdl_link_dimensions(
    configs, output_antennas, fir_length, batch_samples
) -> None:
    """Validate shared antenna, FIR, and fading-batch dimensions for TDL links."""
    for config in configs:
        if (
            int(config.input_antennas) != 1
            or int(config.output_antennas) != output_antennas
            or int(config.fir_length) != fir_length
            or (int(config.batch_samples) != batch_samples)
        ):
            raise ValueError("batched TDL links must share structural dimensions")


def _validate_batched_continuous_tdl_link_dimensions(
    configs, output_antennas, fir_length, batch_samples, delay_samples
) -> None:
    """Validate shared TDL link dimensions and continuous delay-history extent."""
    for config in configs:
        if (
            int(config.input_antennas) != 1
            or int(config.output_antennas) != output_antennas
            or int(config.fir_length) != fir_length
            or (int(config.batch_samples) != batch_samples)
            or (
                round(float(config.delay_seconds) / float(config.sample_period_seconds))
                != delay_samples
            )
        ):
            raise ValueError("batched continuous TDL links must share dimensions")


def _delay_batched_continuous_tdl_samples(
    ue_count,
    delay_samples,
    output_antennas,
    delay_state,
    values,
    received,
    sample_count,
):
    """Apply causal per-UE delay and retain the next batched delay histories."""
    expected_delay = (ue_count, delay_samples, output_antennas)
    history = (
        torch.zeros(expected_delay, dtype=values.dtype, device=values.device)
        if delay_state is None
        else delay_state
    )
    if tuple(history.shape) != expected_delay:
        raise ValueError("batched continuous TDL delay state has the wrong shape")
    if delay_samples:
        storage = torch.cat((history, received.permute(1, 0, 2)), dim=1)
        delayed = storage[:, :sample_count].permute(1, 0, 2)
        next_delay = storage[:, sample_count : sample_count + delay_samples]
    else:
        delayed = received
        next_delay = history
    return (delayed, next_delay)


def _resolve_batched_tdl_slot_impairments(
    configs, samples, cfo_hz, real_dtype, gains, ue_count
):
    """Resolve and validate per-UE CFO and gain tensors for a TDL slot."""
    cfo = (
        torch.as_tensor(
            [config.cfo_hz for config in configs],
            dtype=real_dtype,
            device=samples.device,
        )
        if cfo_hz is None
        else cfo_hz.to(dtype=real_dtype, device=samples.device)
    )
    gain = (
        torch.as_tensor(
            [config.gain for config in configs], dtype=real_dtype, device=samples.device
        )
        if gains is None
        else gains.to(dtype=real_dtype, device=samples.device)
    )
    if cfo.shape != (ue_count,) or gain.shape != (ue_count,):
        raise ValueError("batched TDL CFO and gain tensors must have one value per UE")
    return (cfo, gain)


def _apply_batched_continuous_tdl_cfo(
    configs,
    matrices,
    cfo_hz,
    sample_count,
    absolute_start_sample,
    first_config,
    delayed,
):
    """Apply per-UE CFO on the existing absolute sample grid."""
    cfo = (
        torch.as_tensor(
            [config.cfo_hz for config in configs],
            dtype=matrices.real.dtype,
            device=matrices.device,
        )
        if cfo_hz is None
        else cfo_hz.to(dtype=matrices.real.dtype, device=matrices.device)
    )
    indices = torch.arange(
        sample_count, dtype=matrices.real.dtype, device=matrices.device
    ) + absolute_start_sample.to(matrices.real.dtype)
    phase = (
        2
        * torch.pi
        * indices[:, None]
        * float(first_config.sample_period_seconds)
        * cfo[None, :]
    )
    impaired = delayed * torch.polar(torch.ones_like(phase), phase)[..., None]
    return impaired


def apply_tdl_channel(
    samples: torch.Tensor,
    matrix: torch.Tensor,
    config,
    *,
    slot_index: int,
    numerology: int = 1,
    fast: bool = False,
    matrix_start_batch: int = 0,
) -> torch.Tensor:
    """Apply the exact LLS per-batch FIR order, delay, gain, and CFO."""

    if samples.device != matrix.device:
        raise ValueError("TDL samples and matrix must share a device")
    dtype = matrix.dtype
    real_dtype = matrix.real.dtype
    values = samples.to(dtype).transpose(0, 1)
    sample_count = int(values.shape[1])
    num_batches = math.ceil(sample_count / config.batch_samples)
    current_time = int(slot_index) * 1e-3 / (2 ** int(numerology))
    batch_period = config.sample_period_seconds * config.batch_samples
    start_batch = math.floor(current_time / batch_period) - int(matrix_start_batch)
    if start_batch < 0:
        raise ValueError("TDL matrix starts after the requested slot")
    if start_batch + num_batches > matrix.shape[3]:
        raise ValueError("TDL realization is shorter than the requested slot")
    if fast:
        result = _apply_tdl_batched_fast(
            values,
            matrix,
            input_antennas=config.input_antennas,
            output_antennas=config.output_antennas,
            sample_count=sample_count,
            batch_samples=config.batch_samples,
            fir_length=config.fir_length,
            num_batches=num_batches,
            start_batch=start_batch,
        )
    else:
        result = _filter_tdl_slot_batches_exact(
            config=config,
            samples=samples,
            matrix=matrix,
            sample_count=sample_count,
            dtype=dtype,
            num_batches=num_batches,
            values=values,
            start_batch=start_batch,
        )
    received = result.transpose(0, 1) * config.gain
    delay_samples = round(config.delay_seconds / config.sample_period_seconds)
    received = torch.roll(received, delay_samples, dims=0)
    indices = torch.arange(sample_count, dtype=real_dtype, device=samples.device)
    phase = 2 * torch.pi * indices * config.sample_period_seconds * config.cfo_hz
    return received * torch.polar(torch.ones_like(phase), phase)[:, None]


def apply_tdl_channel_continuous(
    samples: torch.Tensor,
    matrix: torch.Tensor,
    config,
    *,
    absolute_start_sample: torch.Tensor,
    absolute_start_batch: int,
    start_offset_in_batch: int,
    matrix_start_batch: int = 0,
    fir_state: torch.Tensor | None = None,
    delay_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply TDL on the absolute fading grid and retain cross-call state.

    ``absolute_start_sample`` is a scalar device tensor so absolute CFO phase
    remains a dynamic fixed-address graph input. ``absolute_start_batch`` and
    ``start_offset_in_batch`` are structural values resolved before capture;
    callers therefore need at most one graph for each recurring batch offset.
    FIR and delay histories are explicit graph inputs/outputs. Fading matrices
    may remain frame-windowed as long as ``matrix_start_batch`` names their
    absolute first coefficient batch.
    """

    if (
        samples.device != matrix.device
        or absolute_start_sample.device != samples.device
    ):
        raise ValueError("continuous TDL inputs must share a device")
    if absolute_start_sample.numel() != 1:
        raise ValueError("absolute TDL start sample must be scalar")
    if absolute_start_batch < 0 or start_offset_in_batch < 0:
        raise ValueError("absolute TDL batch position must be nonnegative")
    values = samples.to(matrix.dtype).transpose(0, 1)
    input_antennas, sample_count = values.shape
    output_antennas = int(config.output_antennas)
    fir_length = int(config.fir_length)
    if input_antennas != int(config.input_antennas):
        raise ValueError("continuous TDL input antenna count does not match config")
    expected_fir = (input_antennas, output_antennas, fir_length - 1)
    state = (
        torch.zeros(expected_fir, dtype=matrix.dtype, device=matrix.device)
        if fir_state is None
        else fir_state
    )
    if tuple(state.shape) != expected_fir:
        raise ValueError("continuous TDL FIR state has the wrong shape")

    batch_samples = int(config.batch_samples)
    if start_offset_in_batch >= batch_samples:
        raise ValueError("TDL batch offset must be smaller than the batch")
    local_batch = int(absolute_start_batch) - int(matrix_start_batch)
    if local_batch < 0:
        raise ValueError("TDL matrix starts after the requested absolute sample")
    result = torch.zeros(
        (output_antennas, sample_count),
        dtype=matrix.dtype,
        device=matrix.device,
    )
    first = 0
    remaining_in_batch = batch_samples - int(start_offset_in_batch)
    while first < sample_count:
        length = min(remaining_in_batch, sample_count - first)
        last = first + length
        if local_batch >= matrix.shape[-1]:
            raise ValueError("TDL realization is shorter than the requested samples")
        pair_count = input_antennas * output_antennas
        pair_input = (
            values[:, first:last, None]
            .permute(0, 2, 1)
            .expand(input_antennas, output_antennas, length)
            .reshape(1, pair_count, length)
        )
        pair_filters = (
            matrix[..., local_batch]
            .reshape(pair_count, fir_length)
            .flip(-1)
            .reshape(pair_count, 1, fir_length)
        )
        prior_state = state
        full = torch_functional.conv1d(
            pair_input,
            pair_filters,
            padding=fir_length - 1,
            groups=pair_count,
        ).reshape(
            input_antennas,
            output_antennas,
            length + fir_length - 1,
        )
        output = full[..., :length].clone()
        if state.shape[-1]:
            consumed = min(state.shape[-1], length)
            output[..., :consumed] += state[..., :consumed]
        state = full[..., length : length + fir_length - 1].clone()
        if length < fir_length - 1:
            state[..., : fir_length - 1 - length] += prior_state[..., length:]
        result[:, first:last] = output.sum(dim=0)
        first = last
        local_batch += 1
        remaining_in_batch = batch_samples

    received = result.transpose(0, 1) * float(config.gain)
    delayed, next_delay = _delay_continuous_tdl_samples(
        config=config,
        matrix=matrix,
        output_antennas=output_antennas,
        delay_state=delay_state,
        received=received,
        sample_count=sample_count,
    )

    real_dtype = matrix.real.dtype
    indices = torch.arange(
        sample_count, dtype=real_dtype, device=matrix.device
    ) + absolute_start_sample.to(real_dtype)
    phase = (
        2
        * torch.pi
        * indices
        * float(config.sample_period_seconds)
        * float(config.cfo_hz)
    )
    impaired = delayed * torch.polar(torch.ones_like(phase), phase)[:, None]
    return impaired, state, next_delay


def apply_tdl_channels_batched(
    samples: torch.Tensor,
    matrices: torch.Tensor,
    configs: tuple[object, ...],
    *,
    slot_index: int,
    numerology: int = 1,
    matrix_start_batch: int = 0,
    cfo_hz: torch.Tensor | None = None,
    gains: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply independent single-antenna TDL links in one grouped GPU pass.

    ``samples`` is ``[time, UE]`` and ``matrices`` is
    ``[UE, 1, Nrx, FIR, batch]``.  This is the multi-UE fast lane used by
    slot simulations; every UE retains its own fading realization and RF
    impairments before the received waveforms are summed.
    """

    if samples.ndim != 2 or matrices.ndim != 5:
        raise ValueError("batched TDL inputs have invalid dimensions")
    ue_count = samples.shape[1]
    if matrices.shape[0] != ue_count or len(configs) != ue_count:
        raise ValueError("batched TDL UE dimensions do not match")
    if matrices.shape[1] != 1:
        raise ValueError("batched TDL currently requires one UE antenna")
    if samples.device != matrices.device:
        raise ValueError("batched TDL samples and matrices must share a device")
    first = configs[0]
    output_antennas = int(first.output_antennas)
    fir_length = int(first.fir_length)
    batch_samples = int(first.batch_samples)
    _validate_batched_tdl_link_dimensions(
        configs=configs,
        output_antennas=output_antennas,
        fir_length=fir_length,
        batch_samples=batch_samples,
    )

    values = samples.to(matrices.dtype).transpose(0, 1)
    sample_count = int(samples.shape[0])
    num_batches = math.ceil(sample_count / batch_samples)
    current_time = int(slot_index) * 1e-3 / (2 ** int(numerology))
    batch_period = first.sample_period_seconds * batch_samples
    start_batch = math.floor(current_time / batch_period) - int(matrix_start_batch)
    if start_batch < 0:
        raise ValueError("TDL matrix starts after the requested slot")
    if start_batch + num_batches > matrices.shape[4]:
        raise ValueError("TDL realization is shorter than the requested slot")

    pair_count = ue_count * output_antennas
    state = torch.zeros(
        (ue_count, output_antennas, fir_length - 1),
        dtype=values.dtype,
        device=values.device,
    )
    result = torch.zeros(
        (ue_count, output_antennas, sample_count),
        dtype=values.dtype,
        device=values.device,
    )
    for batch_index in range(num_batches):
        start = batch_index * batch_samples
        end = min((batch_index + 1) * batch_samples, sample_count)
        length = end - start
        pair_input = (
            values[:, start:end, None]
            .expand(ue_count, length, output_antennas)
            .permute(0, 2, 1)
            .reshape(1, pair_count, length)
        )
        pair_filters = (
            matrices[:, 0, :, :, start_batch + batch_index]
            .reshape(pair_count, fir_length)
            .flip(-1)
            .reshape(pair_count, 1, fir_length)
        )
        full = torch_functional.conv1d(
            pair_input,
            pair_filters,
            padding=fir_length - 1,
            groups=pair_count,
        ).reshape(ue_count, output_antennas, length + fir_length - 1)
        output = full[..., :length].clone()
        if state.shape[-1]:
            consumed = min(state.shape[-1], length)
            output[..., :consumed] += state[..., :consumed]
        prior_state = state
        state = full[..., length : length + fir_length - 1].clone()
        if length < prior_state.shape[-1]:
            state[..., : prior_state.shape[-1] - length] += prior_state[..., length:]
        result[:, :, start:end] = output

    received = result.permute(2, 0, 1)
    shifted = torch.stack(
        [
            torch.roll(
                received[:, index],
                round(config.delay_seconds / config.sample_period_seconds),
                dims=0,
            )
            for index, config in enumerate(configs)
        ],
        dim=1,
    )
    real_dtype = matrices.real.dtype
    indices = torch.arange(sample_count, dtype=real_dtype, device=samples.device)
    cfo, gain = _resolve_batched_tdl_slot_impairments(
        configs=configs,
        samples=samples,
        cfo_hz=cfo_hz,
        real_dtype=real_dtype,
        gains=gains,
        ue_count=ue_count,
    )
    phase = (
        2
        * torch.pi
        * indices[:, None]
        * float(first.sample_period_seconds)
        * cfo[None, :]
    )
    impaired = shifted * torch.polar(torch.ones_like(phase), phase)[..., None]
    return torch.sum(impaired * gain[None, :, None], dim=1)


def apply_tdl_channels_batched_continuous(
    samples: torch.Tensor,
    matrices: torch.Tensor,
    configs: tuple[object, ...],
    *,
    absolute_start_sample: torch.Tensor,
    start_offset_in_batch: int,
    fir_state: torch.Tensor | None = None,
    delay_state: torch.Tensor | None = None,
    cfo_hz: torch.Tensor | None = None,
    gains: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply independent TDL links on one absolute grid with explicit state."""

    if samples.ndim != 2 or matrices.ndim != 5:
        raise ValueError("batched continuous TDL inputs have invalid dimensions")
    ue_count = int(samples.shape[1])
    if matrices.shape[0] != ue_count or len(configs) != ue_count:
        raise ValueError("batched continuous TDL UE dimensions do not match")
    if matrices.shape[1] != 1 or samples.device != matrices.device:
        raise ValueError("batched continuous TDL requires colocated single-antenna UEs")
    first_config = configs[0]
    output_antennas = int(first_config.output_antennas)
    fir_length = int(first_config.fir_length)
    batch_samples = int(first_config.batch_samples)
    delay_samples = round(
        float(first_config.delay_seconds) / float(first_config.sample_period_seconds)
    )
    _validate_batched_continuous_tdl_link_dimensions(
        configs=configs,
        output_antennas=output_antennas,
        fir_length=fir_length,
        batch_samples=batch_samples,
        delay_samples=delay_samples,
    )
    if not 0 <= int(start_offset_in_batch) < batch_samples:
        raise ValueError("TDL batch offset must be inside the fading batch")

    values = samples.to(matrices.dtype).transpose(0, 1)
    sample_count = int(samples.shape[0])
    expected_fir = (ue_count, output_antennas, fir_length - 1)
    state = (
        torch.zeros(expected_fir, dtype=values.dtype, device=values.device)
        if fir_state is None
        else fir_state
    )
    if tuple(state.shape) != expected_fir:
        raise ValueError("batched continuous TDL FIR state has the wrong shape")
    result = torch.zeros(
        (ue_count, output_antennas, sample_count),
        dtype=values.dtype,
        device=values.device,
    )
    pair_count = ue_count * output_antennas
    first = 0
    local_batch = 0
    remaining = batch_samples - int(start_offset_in_batch)
    while first < sample_count:
        length = min(remaining, sample_count - first)
        last = first + length
        if local_batch >= matrices.shape[-1]:
            raise ValueError("batched TDL realization is shorter than the samples")
        pair_input = (
            values[:, first:last, None]
            .expand(ue_count, length, output_antennas)
            .permute(0, 2, 1)
            .reshape(1, pair_count, length)
        )
        pair_filters = (
            matrices[:, 0, :, :, local_batch]
            .reshape(pair_count, fir_length)
            .flip(-1)
            .reshape(pair_count, 1, fir_length)
        )
        prior_state = state
        full = torch_functional.conv1d(
            pair_input,
            pair_filters,
            padding=fir_length - 1,
            groups=pair_count,
        ).reshape(ue_count, output_antennas, length + fir_length - 1)
        output = full[..., :length].clone()
        if state.shape[-1]:
            consumed = min(state.shape[-1], length)
            output[..., :consumed] += state[..., :consumed]
        state = full[..., length : length + fir_length - 1].clone()
        if length < fir_length - 1:
            state[..., : fir_length - 1 - length] += prior_state[..., length:]
        result[..., first:last] = output
        first = last
        local_batch += 1
        remaining = batch_samples

    gain = (
        torch.as_tensor(
            [config.gain for config in configs],
            dtype=matrices.real.dtype,
            device=matrices.device,
        )
        if gains is None
        else gains.to(dtype=matrices.real.dtype, device=matrices.device)
    )
    received = result.permute(2, 0, 1) * gain[None, :, None]
    delayed, next_delay = _delay_batched_continuous_tdl_samples(
        ue_count=ue_count,
        delay_samples=delay_samples,
        output_antennas=output_antennas,
        delay_state=delay_state,
        values=values,
        received=received,
        sample_count=sample_count,
    )

    impaired = _apply_batched_continuous_tdl_cfo(
        configs=configs,
        matrices=matrices,
        cfo_hz=cfo_hz,
        sample_count=sample_count,
        absolute_start_sample=absolute_start_sample,
        first_config=first_config,
        delayed=delayed,
    )
    return impaired.sum(dim=1), state, next_delay


def _apply_tdl_batched_fast(
    values: torch.Tensor,
    matrix: torch.Tensor,
    *,
    input_antennas: int,
    output_antennas: int,
    sample_count: int,
    batch_samples: int,
    fir_length: int,
    num_batches: int,
    start_batch: int,
) -> torch.Tensor:
    """Apply grouped input/output FIR convolution on the fast path."""

    return _fading_chan_batched_fast(
        values=values,
        channel=matrix,
        num_inputs=input_antennas,
        num_outputs=output_antennas,
        sample_count=sample_count,
        batch_samples=batch_samples,
        fir_length=fir_length,
        num_batches=num_batches,
        start_batch=start_batch,
    )


def tdl_frequency_response_for_slot(
    matrix: torch.Tensor,
    config,
    carrier,
    *,
    slot_index: int,
    matrix_start_batch: int = 0,
) -> torch.Tensor:
    """Sample the custom TDL at OFDM-symbol centers, as LLS ``genieChannel``.

    The returned tensor is ``[Nrx, Ntx, Nsc, Nsym]``.  It remains on the
    matrix device and uses the same batch snapshot, delay phase, and gain
    as the time-domain channel path.
    """

    centers: list[float] = []
    start = 0
    local_slot = int(slot_index) % (2 ** int(carrier.numerology))
    for symbol in range(int(carrier.symbols_per_slot)):
        symbol_in_subframe = local_slot * int(carrier.symbols_per_slot) + symbol + 1
        cp = (
            int(carrier.cp_long)
            if symbol_in_subframe in (1, 1 + 7 * 2 ** int(carrier.numerology))
            else int(carrier.cp_short)
        )
        centers.append(start + cp + (int(carrier.fft_size) - 1) / 2.0)
        start += cp + int(carrier.fft_size)

    real_dtype = matrix.real.dtype
    center_tensor = torch.as_tensor(centers, dtype=real_dtype, device=matrix.device)
    current_time = int(slot_index) * 1e-3 / (2 ** int(carrier.numerology))
    absolute_start = int(round(current_time / config.sample_period_seconds))
    positions = (absolute_start + center_tensor) / int(config.batch_samples)
    floors = torch.floor(positions)
    local_floors = floors.to(torch.int64) - int(matrix_start_batch)
    lower = torch.minimum(
        local_floors,
        torch.full_like(floors, int(matrix.shape[3]) - 1, dtype=torch.int64),
    )
    if bool(torch.any(lower < 0)):
        raise ValueError("TDL matrix starts after the requested genie slot")
    symbol_firs = matrix[..., lower]
    response = torch.fft.fftshift(
        torch.fft.fft(symbol_firs, n=int(carrier.fft_size), dim=2), dim=2
    )
    first = int(carrier.fft_size) // 2 - int(carrier.subcarriers) // 2
    response = response[:, :, first : first + int(carrier.subcarriers), :].permute(
        1, 0, 2, 3
    )
    delay_samples = round(config.delay_seconds / config.sample_period_seconds)
    subcarriers = torch.arange(
        -int(carrier.subcarriers) // 2,
        int(carrier.subcarriers) // 2,
        dtype=real_dtype,
        device=matrix.device,
    )
    delay_phase = torch.exp(
        -1j * 2.0 * torch.pi * delay_samples * subcarriers / int(carrier.fft_size)
    ).to(matrix.dtype)
    return float(config.gain) * response * delay_phase[None, None, :, None]


__all__ = [
    "apply_tdl_channel",
    "apply_tdl_channel_continuous",
    "derive_tdl_frame",
    "derive_tdl_matrix",
    "tdl_frame_start_batch",
    "tdl_frequency_response_for_slot",
]

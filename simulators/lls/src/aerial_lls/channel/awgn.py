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

"""TC7201 flat AWGN channel translated from pinned LLS boundaries."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from aerial_lls.runtime import ThreefryStream, rng_draw_site
from aerial_lls.runtime.layout import flatten_fortran
from aerial_lls.runtime.layout import reshape_fortran as _reshape_fortran

if TYPE_CHECKING:
    from aerial_lls.pusch.config import AwgnChannelConfig, AwgnInterferenceConfig


@dataclass(frozen=True, slots=True)
class AwgnReceiveResult:
    """Device-resident values handed from channel preparation to the gNB."""

    channel_matrix: torch.Tensor
    clean_grid: torch.Tensor
    noise: torch.Tensor
    noisy_grid: torch.Tensor


def reshape_fortran(value: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    """Reshape using MATLAB column-major element traversal."""

    target = tuple(int(size) for size in shape)
    if math.prod(target) != value.numel():
        raise ValueError(f"cannot reshape {value.numel()} values to {target}")
    return _reshape_fortran(value, target)


def derive_channel_matrix(
    config: AwgnChannelConfig,
    *,
    device: torch.device | str,
    dtype: torch.dtype = torch.complex128,
) -> torch.Tensor:
    """Reproduce initChan's phase-only AWGN or identity P2P matrix on-device."""

    if dtype not in (torch.complex64, torch.complex128):
        raise ValueError("AWGN matrix dtype must be complex64 or complex128")
    if config.channel_type == "P2P":
        return torch.eye(
            config.input_antennas, config.output_antennas, dtype=dtype, device=device
        )
    real_dtype = torch.float32 if dtype == torch.complex64 else torch.float64
    stream = ThreefryStream(config.matrix_rng_seed, device=device)
    stream.seek(config.matrix_rng_offset)
    with rng_draw_site("channel.awgn.matrix"):
        phases = reshape_fortran(
            stream.rand(config.input_antennas * config.output_antennas),
            (config.input_antennas, config.output_antennas),
        ).to(real_dtype)
    angles = phases * (2.0 * torch.pi)
    if config.legacy_numpy_phase_projection:
        # This is a small configuration-time parity projection (not waveform
        # execution): channel application, AWGN, beamforming, and RX remain
        # on the selected GPU.
        matrix = np.exp(1j * angles.detach().cpu().numpy())
        return torch.as_tensor(matrix, dtype=dtype, device=phases.device)
    return torch.polar(torch.ones_like(angles), angles).to(dtype)


def apply_flat_channel(
    transmit_grid: torch.Tensor,
    channel_matrix: torch.Tensor,
    *,
    gain: float,
) -> torch.Tensor:
    """Apply LLS Channel.m's Fortran-shaped spatial projection on-device."""

    if transmit_grid.device != channel_matrix.device:
        raise ValueError("transmit grid and channel matrix must share a device")
    if transmit_grid.ndim not in (2, 3):
        raise ValueError("flat channel expects a time waveform or frequency grid")
    if transmit_grid.shape[-1] != channel_matrix.shape[0]:
        raise ValueError("transmit antenna count does not match the channel")
    # Preserve LLS/NumPy's left-to-right spatial accumulation order while
    # keeping every layer on the active GPU.
    projected = transmit_grid[..., :1] * channel_matrix[:1, :]
    for layer in range(1, channel_matrix.shape[0]):
        projected = projected + (
            transmit_grid[..., layer : layer + 1] * channel_matrix[layer : layer + 1, :]
        )
    return projected * float(gain)


def apply_time_impairments(
    samples: torch.Tensor,
    *,
    delay_seconds: float,
    cfo_hz: float,
    sample_period_seconds: float,
) -> torch.Tensor:
    """Apply LLS's integer sample delay then continuous CFO rotation."""

    if samples.ndim != 2:
        raise ValueError("time impairments expect sample and antenna axes")
    delay_samples = round(float(delay_seconds) / float(sample_period_seconds))
    result = torch.roll(samples, delay_samples, dims=0)
    indices = torch.arange(
        samples.shape[0], dtype=samples.real.dtype, device=samples.device
    )
    phase = 2 * torch.pi * indices * float(sample_period_seconds) * float(cfo_hz)
    return result * torch.polar(torch.ones_like(phase), phase)[:, None]


def flat_frequency_response_for_slot(
    channel_matrix: torch.Tensor,
    config: AwgnChannelConfig,
    carrier,
) -> torch.Tensor:
    """Return the flat-channel genie CFR as ``[Nrx,Ntx,Nsc,Nsym]``.

    LLS applies integer timing displacement in the time domain. Its genie
    channel includes the corresponding subcarrier phase ramp while CFO remains
    an independently measured impairment.
    """

    response = channel_matrix.transpose(0, 1)
    real_dtype = channel_matrix.real.dtype
    delay_samples = round(config.delay_seconds / config.sample_period_seconds)
    subcarriers = torch.arange(
        -int(carrier.subcarriers) // 2,
        int(carrier.subcarriers) // 2,
        dtype=real_dtype,
        device=channel_matrix.device,
    )
    delay_phase = torch.exp(
        -1j * 2.0 * torch.pi * delay_samples * subcarriers / int(carrier.fft_size)
    ).to(channel_matrix.dtype)
    return (
        float(config.gain)
        * response[:, :, None, None]
        * delay_phase[None, None, :, None]
    ).expand(
        config.output_antennas,
        config.input_antennas,
        carrier.subcarriers,
        carrier.symbols_per_slot,
    )


def add_awgn(
    values: torch.Tensor,
    snr_db: float,
    stream: ThreefryStream,
    *,
    draw_site: str = "channel.awgn.noise",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply LLS addNoise with one shared MATLAB Threefry stream."""

    if values.device != stream.device:
        raise ValueError("noise stream and values must share a device")
    standard = draw_awgn_standard(values, stream=stream, draw_site=draw_site)
    return apply_awgn_standard(values, snr_db, standard)


def add_awgn_torch(
    values: torch.Tensor,
    snr_db: float,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Add case-local Torch noise for the non-parity fast lane.

    The caller owns and resets the generator, so results do not depend on the
    process-global Torch RNG or on worker scheduling.
    """

    standard = draw_awgn_standard(values, generator=generator)
    return apply_awgn_standard(values, snr_db, standard)


def draw_awgn_standard(
    values: torch.Tensor,
    *,
    stream: ThreefryStream | None = None,
    generator: torch.Generator | None = None,
    draw_site: str = "channel.awgn.noise",
) -> torch.Tensor:
    """Draw the unscaled complex normal input outside a captured graph.

    Exactly one RNG authority is required.  Separating the random draw from
    deterministic scaling lets performance graphs replay the complete radio
    pipeline without repeating random samples or materializing all frames.
    """

    if (stream is None) == (generator is None):
        raise ValueError("AWGN standard draw requires exactly one RNG authority")
    if stream is not None:
        if values.device != stream.device:
            raise ValueError("noise stream and values must share a device")
        count = values.numel()
        with rng_draw_site(draw_site):
            normal = stream.randn(2 * count)
        real = reshape_fortran(normal[:count], tuple(values.shape))
        imag = reshape_fortran(normal[count:], tuple(values.shape))
        return torch.complex(real, imag).to(values.dtype)
    assert generator is not None
    real = torch.randn(
        values.shape,
        dtype=values.real.dtype,
        device=values.device,
        generator=generator,
    )
    imag = torch.randn(
        values.shape,
        dtype=values.real.dtype,
        device=values.device,
        generator=generator,
    )
    return torch.complex(real, imag)


def apply_awgn_standard(
    values: torch.Tensor,
    snr_db: float,
    standard: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scale a caller-owned normal tensor and add it to a received signal."""

    if (
        standard.shape != values.shape
        or standard.dtype != values.dtype
        or standard.device != values.device
    ):
        raise ValueError("AWGN standard tensor must match the receive tensor")
    scale = math.sqrt(10.0 ** (-float(snr_db) / 10.0)) * math.sqrt(0.5)
    noise = standard * scale
    return noise, values + noise


def add_awgn_interference(
    values: torch.Tensor,
    config: AwgnInterferenceConfig,
    stream: ThreefryStream,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Add LLS ``addInterference`` white sources through flat channels."""

    if values.device != stream.device:
        raise ValueError("interference stream and values must share a device")
    if values.shape[-1] != config.output_antennas:
        raise ValueError("interference output antennas do not match receive samples")
    result = values
    matrix_stream = ThreefryStream(config.matrix_rng_seed, device=values.device)
    matrix_stream.seek(config.matrix_rng_offset)
    matrix_count = config.input_antennas * config.output_antennas
    scale = math.sqrt(10.0 ** (-config.sir_db / 10.0 / config.count)) * math.sqrt(0.5)
    source_shape = (*values.shape[:-1], config.input_antennas)
    source_count = math.prod(source_shape)
    for _ in range(config.count):
        with rng_draw_site("channel.interference.matrix"):
            phases = reshape_fortran(
                matrix_stream.rand(matrix_count),
                (config.input_antennas, config.output_antennas),
            )
        matrix = torch.polar(torch.ones_like(phases), phases * (2.0 * torch.pi))
        with rng_draw_site("channel.interference.source"):
            normal = stream.randn(2 * source_count)
        real = reshape_fortran(normal[:source_count], source_shape)
        imag = reshape_fortran(normal[source_count:], source_shape)
        white = torch.complex(real, imag).to(values.dtype) * scale
        result = result + apply_flat_channel(white, matrix, gain=config.gain)
    return result - values, result


def _fp16nv_real(values: torch.Tensor, algorithm: int) -> torch.Tensor:
    """Tensor-resident LLS shared/fp16nv.py real-valued branch."""

    if algorithm in (0, 1):
        return values.to(torch.float16).to(torch.float32)
    if algorithm != 2:
        raise ValueError("fp16 algorithm is not supported")
    source = values.to(torch.float64)
    smallest_subnormal = 2.0 ** (-14 - 10)
    largest_subnormal = 2.0**-14 * (1.0 - 2.0**-10)
    largest_normal = (2.0 - 2.0**-10) * 2.0**15
    result = source.clone()
    result = torch.where(source > largest_normal, torch.inf, result)
    result = torch.where(source < -largest_normal, -torch.inf, result)
    result = torch.where(
        (source > -smallest_subnormal) & (source < smallest_subnormal),
        torch.zeros_like(result),
        result,
    )

    def matlab_round(value: torch.Tensor) -> torch.Tensor:
        return torch.sign(value) * torch.floor(torch.abs(value) + 0.5)

    positive_subnormal = (source >= smallest_subnormal) & (source <= largest_subnormal)
    result = torch.where(
        positive_subnormal,
        matlab_round(source * 2.0 ** (14 + 10)) / 2.0 ** (14 + 10),
        result,
    )
    negative_subnormal = (source <= -smallest_subnormal) & (
        source >= -largest_subnormal
    )
    step = 2.0 ** (-14 - 10)
    result = torch.where(negative_subnormal, matlab_round(source / step) * step, result)
    positive_normal = (source <= largest_normal) & (source > largest_subnormal)
    safe = torch.where(positive_normal, source, torch.ones_like(source))
    normal_step = torch.pow(2.0, torch.floor(torch.log2(safe)) - 10)
    result = torch.where(
        positive_normal, matlab_round(source / normal_step) * normal_step, result
    )
    negative_normal = (source >= -largest_normal) & (source < -largest_subnormal)
    safe = torch.where(negative_normal, -source, torch.ones_like(source))
    normal_step = torch.pow(2.0, torch.floor(torch.log2(safe)) - 10)
    result = torch.where(
        negative_normal, matlab_round(source / normal_step) * normal_step, result
    )
    return result.to(torch.float32).reshape(values.shape)


def complex_fp16nv(values: torch.Tensor, algorithm: int) -> torch.Tensor:
    """Quantize complex components independently as LLS gNBreceiver does."""

    real = _fp16nv_real(values.real, algorithm)
    imag = _fp16nv_real(values.imag, algorithm)
    return torch.complex(real, imag)


def bfp_roundtrip(
    values: torch.Tensor,
    *,
    iq_width: int = 14,
    reference_level: int = 0,
    full_scale_offset: int = 0,
    maximum_resource_elements: int = 273 * 12,
    maximum_uplink_amplitude: float = 65504.0,
) -> torch.Tensor:
    """GPU-native LLS bfpCompDecomp uplink projection."""

    shape = tuple(values.shape)
    flattened = flatten_fortran(values)
    full_scale_zero = (2.0 ** (iq_width - 1) * 2.0 ** (2**4 - 1)) ** 2
    full_scale = full_scale_zero * 2.0 ** (-int(full_scale_offset))
    _ = reference_level, maximum_resource_elements
    beta = maximum_uplink_amplitude / math.sqrt(full_scale)
    # oranCalcBeta returns float32 before the uplink reciprocal.
    beta = 1.0 / float(torch.tensor(beta, dtype=torch.float32).item())
    scaled_values = flattened * beta
    interleaved = torch.stack((scaled_values.real, scaled_values.imag), dim=1).reshape(
        -1
    )
    resource_blocks = torch.floor(interleaved).reshape(-1, 24).transpose(0, 1)
    maximum = torch.maximum(
        resource_blocks.max(dim=0).values,
        torch.abs(resource_blocks.min(dim=0).values) - 1,
    ).clamp(min=1)
    # ``maximum`` contains exact integer magnitudes. Derive its binary
    # exponent without a transcendental operation: CUDA ``log2`` can return
    # one ULP below the integer at an exact power of two (for example 8192),
    # which incorrectly lowers the O-RAN BFP exponent by one. ``frexp``
    # returns the exact bit-length exponent required by LLS's
    # floor(log2(maximum) + 1) expression.
    raw_exponent = torch.frexp(maximum)[1]
    exponent = (raw_exponent - int(iq_width) + 1).clamp(min=0)
    # Form 2**-exponent by constructing the IEEE-754 exponent field directly.
    # CUDA ``pow`` can land just below an exact binary fraction (for example
    # 1/16), turning an integer BFP mantissa into the preceding integer when
    # the following floor is applied.  ``torch.ldexp`` is exact for small
    # tensors but triggers an illegal CUDA access for full-slot tensors with
    # the supported Torch 2.11/CUDA 13 stack, so it cannot be used here.
    if maximum.dtype == torch.float64:
        scale_bits = (1023 - exponent.to(torch.int64)) << 52
        scale = scale_bits.view(torch.float64)
    else:
        scale_bits = (127 - exponent.to(torch.int32)) << 23
        scale = scale_bits.view(torch.float32)
    scaled_blocks = resource_blocks * scale.unsqueeze(0)
    compressed = torch.complex(
        torch.floor(scaled_blocks[0::2]), torch.floor(scaled_blocks[1::2])
    )
    decompressed = compressed / scale.unsqueeze(0) / beta
    return reshape_fortran(decompressed, shape).to(values.dtype)


def fixed_point_roundtrip(
    values: torch.Tensor, *, iq_width: int = 16, beta: float = 2**11
) -> torch.Tensor:
    """GPU-native LLS O-RAN signed fixed-point projection."""

    limit = 2 ** (int(iq_width) - 1)
    scaled = values * float(beta)
    real = torch.sign(scaled.real) * torch.floor(torch.abs(scaled.real) + 0.5)
    imag = torch.sign(scaled.imag) * torch.floor(torch.abs(scaled.imag) + 0.5)
    real = torch.clamp(real, -limit, limit - 1) / float(beta)
    imag = torch.clamp(imag, -limit, limit - 1) / float(beta)
    return torch.complex(real, imag).to(values.dtype)

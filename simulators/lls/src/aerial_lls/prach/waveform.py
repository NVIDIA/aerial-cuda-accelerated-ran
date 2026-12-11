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

"""GPU-native PRACH frequency/time conversion and O-RAN projection."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as functional

from aerial_lls.channel import bfp_roundtrip, complex_fp16nv
from aerial_lls.prach.tables import PrachDerivedConfig

from .config import PrachCarrierConfig


@dataclass(frozen=True, slots=True)
class PrachTimeWaveform:
    samples: torch.Tensor
    start_sample: int
    repetitions: int


def _integer(value: float) -> int:
    rounded = int(round(float(value)))
    if not math.isclose(float(value), rounded, rel_tol=0.0, abs_tol=1e-8):
        raise ValueError(f"expected an integer PRACH sample count, got {value}")
    return rounded


def _timing(
    derived: PrachDerivedConfig, carrier: PrachCarrierConfig
) -> tuple[float, float, float]:
    start_ra_symbol = int(derived.start_ra_symbol)
    t_start_l = 0.0
    n_cp_l = 0.0
    for symbol in range(start_ra_symbol + 1):
        if symbol == 0:
            t_start_l = 0.0
            n_cp_l = 144 * 64 * 2 ** (-carrier.numerology) + 16 * 64
        else:
            previous = symbol - 1
            if previous in (0, 7 * 2**carrier.numerology):
                n_cp_l = 144 * 64 * 2 ** (-carrier.numerology) + 16 * 64
            else:
                n_cp_l = 144 * 64 * 2 ** (-carrier.numerology)
            t_start_l += (carrier.useful_symbol_tc + n_cp_l) * carrier.tc_seconds
    if start_ra_symbol in (0, 7 * 2**carrier.numerology):
        n_cp_l = 144 * 64 * 2 ** (-carrier.numerology) + 16 * 64
    else:
        n_cp_l = 144 * 64 * 2 ** (-carrier.numerology)
    overlap_count = 0
    if derived.delta_f_ra_hz in (15_000, 30_000, 60_000, 120_000):
        duration = (derived.n_u_tc + derived.n_cp_ra_tc) * carrier.tc_seconds
        if t_start_l <= 0 < t_start_l + duration:
            overlap_count += 1
        if t_start_l <= 0.5e-3 < t_start_l + duration:
            overlap_count += 1
    elif derived.delta_f_ra_hz not in (1250, 5000):
        raise ValueError(f"unsupported PRACH spacing {derived.delta_f_ra_hz}")
    n_cp_l_ra = derived.n_cp_ra_tc + overlap_count * 16 * 64
    return t_start_l, n_cp_l_ra, n_cp_l


def _full_convolution(
    samples: torch.Tensor, coefficients: tuple[float, ...] | torch.Tensor
) -> torch.Tensor:
    if isinstance(coefficients, torch.Tensor):
        if (
            coefficients.device != samples.device
            or coefficients.dtype != samples.real.dtype
            or coefficients.ndim != 1
        ):
            raise ValueError("prepared PRACH FIR kernel has incompatible storage")
        kernel = coefficients.flip(0).reshape(1, 1, -1)
        padding = coefficients.numel() - 1
    else:
        kernel = torch.as_tensor(
            tuple(reversed(coefficients)),
            dtype=samples.real.dtype,
            device=samples.device,
        ).reshape(1, 1, -1)
        padding = len(coefficients) - 1
    real = functional.conv1d(samples.real.reshape(1, 1, -1), kernel, padding=padding)
    imag = functional.conv1d(samples.imag.reshape(1, 1, -1), kernel, padding=padding)
    return torch.complex(real.reshape(-1), imag.reshape(-1)).to(samples.dtype)


def prach_frequency_to_time(
    frequency_sequence: torch.Tensor,
    derived: PrachDerivedConfig,
    carrier: PrachCarrierConfig,
) -> PrachTimeWaveform:
    """Run ``convertPreamble(..., 'UE')`` without a host island."""

    values = frequency_sequence.reshape(-1)[: derived.l_ra]
    t_start, n_cp_l_ra, _ = _timing(derived, carrier)
    n_samp_ra = _integer(
        derived.n_u_tc * carrier.tc_seconds / carrier.sample_period_seconds
    )
    nfft_ra = _integer(carrier.fft_size * derived.k)
    repetitions = _integer(n_samp_ra / nfft_ra)
    if derived.k == 1:
        start_sc = int((derived.k * derived.k1 + derived.k_bar) % nfft_ra) + 1
        padded = torch.zeros(nfft_ra, dtype=values.dtype, device=values.device)
        indices = torch.remainder(
            torch.arange(start_sc, start_sc + derived.l_ra, device=values.device),
            nfft_ra,
        )
        padded[indices] = values
        symbol = torch.fft.ifft(padded) * math.sqrt(nfft_ra)
        samples = symbol.repeat(repetitions)
        cp_length = _integer(
            n_cp_l_ra * carrier.tc_seconds / carrier.sample_period_seconds
        )
        samples = torch.cat((samples[-cp_length:], samples))
    else:
        nfft = carrier.fft_size
        fft_input = torch.zeros(nfft, dtype=values.dtype, device=values.device)
        begin = nfft // 2 - derived.l_ra // 2 + 1
        fft_input[begin : begin + derived.l_ra] = values
        fft_output = torch.fft.ifft(torch.fft.fftshift(fft_input)) * math.sqrt(nfft)
        fft_output = fft_output.repeat(repetitions)
        cp_low = _integer(
            n_cp_l_ra * carrier.tc_seconds / carrier.sample_period_seconds / derived.k
        )
        guard = 10
        samples = torch.cat(
            (fft_output[-cp_low - guard :], fft_output, fft_output[:guard])
        )
        input_length = samples.numel()
        for rate, coefficients in zip(
            derived.interpolation_rates,
            derived.interpolation_coefficients,
            strict=True,
        ):
            upsampled = torch.zeros(
                samples.numel() * rate, dtype=samples.dtype, device=samples.device
            )
            upsampled[::rate] = samples * math.sqrt(rate)
            samples = _full_convolution(upsampled, coefficients)
        delay = int(
            math.floor((samples.numel() - (input_length - 2 * guard) * derived.k) / 2)
        )
        if delay:
            samples = samples[delay:-delay]
        modulation_frequency = (
            derived.k * derived.k1 + derived.k_bar + derived.l_ra // 2
        ) * derived.delta_f_ra_hz
        cp_length = _integer(
            n_cp_l_ra * carrier.tc_seconds / carrier.sample_period_seconds
        )
        times = (
            torch.arange(
                samples.numel(), dtype=samples.real.dtype, device=samples.device
            )
            - cp_length
        ) * carrier.sample_period_seconds
        samples = samples * torch.exp(1j * 2 * torch.pi * modulation_frequency * times)
    start_sample = (
        int(round(t_start / carrier.sample_period_seconds)) % carrier.samples_per_slot
    )
    return PrachTimeWaveform(
        samples=samples, start_sample=start_sample, repetitions=repetitions
    )


def place_preamble_in_slots(
    preamble: PrachTimeWaveform,
    carrier: PrachCarrierConfig,
    *,
    slot_count: int,
) -> torch.Tensor:
    output = torch.zeros(
        (slot_count * carrier.samples_per_slot, 1),
        dtype=preamble.samples.dtype,
        device=preamble.samples.device,
    )
    stop = min(output.shape[0], preamble.start_sample + preamble.samples.numel())
    count = max(0, stop - preamble.start_sample)
    output[preamble.start_sample : stop, 0] = preamble.samples[:count]
    return output


def _extract_direct_prach_antenna_spectrum(
    antenna_samples: torch.Tensor,
    fft_start_sample: int,
    preamble_fft_size: int,
    phase_correction: torch.Tensor,
    sequence_indices: torch.Tensor,
    repetition_count: int,
    carrier: PrachCarrierConfig,
) -> torch.Tensor:
    """Extract one antenna spectrum with the direct FFT phase correction."""
    frequency_parts = []
    fft_start = fft_start_sample
    for _ in range(repetition_count):
        fft_input = antenna_samples[fft_start : fft_start + preamble_fft_size]
        if fft_input.numel() < preamble_fft_size:
            break
        frequency_parts.append(
            (torch.fft.fft(fft_input, n=preamble_fft_size) * phase_correction)[
                sequence_indices
            ]
        )
        fft_start += carrier.fft_size
    return torch.cat(frequency_parts) / math.sqrt(preamble_fft_size)


def _extract_decimated_prach_antenna_spectrum(
    antenna_samples: torch.Tensor,
    demodulation_sequence: torch.Tensor,
    derived: PrachDerivedConfig,
    carrier: PrachCarrierConfig,
    interpolation_kernels: tuple[torch.Tensor, ...] | None,
    sequence_start_subcarrier: int,
    repetition_count: int,
) -> torch.Tensor:
    """Extract one antenna spectrum after PRACH demodulation and decimation."""
    filtered_samples = antenna_samples * demodulation_sequence
    input_sample_count = filtered_samples.numel()
    filter_coefficients = (
        derived.interpolation_coefficients
        if interpolation_kernels is None
        else interpolation_kernels
    )
    for interpolation_rate, filter_kernel in reversed(
        tuple(zip(derived.interpolation_rates, filter_coefficients, strict=True))
    ):
        filtered_samples = _full_convolution(
            filtered_samples, filter_kernel
        ) * math.sqrt(interpolation_rate)
        filtered_samples = filtered_samples[::interpolation_rate]
    filter_delay = int(
        math.floor((filtered_samples.numel() - input_sample_count / derived.k) / 2)
    )
    if filter_delay:
        filtered_samples = filtered_samples[filter_delay:-filter_delay]
    frequency_parts = []
    for repetition_index in range(repetition_count):
        fft_input = filtered_samples[
            repetition_index * carrier.fft_size : (repetition_index + 1)
            * carrier.fft_size
        ]
        if fft_input.numel() < carrier.fft_size:
            break
        fft_output = torch.fft.fftshift(torch.fft.fft(fft_input))
        frequency_parts.append(
            fft_output[
                sequence_start_subcarrier : sequence_start_subcarrier + derived.l_ra
            ]
        )
    return torch.cat(frequency_parts) / math.sqrt(carrier.fft_size)


def prach_time_to_frequency(
    received: torch.Tensor,
    derived: PrachDerivedConfig,
    carrier: PrachCarrierConfig,
    *,
    interpolation_kernels: tuple[torch.Tensor, ...] | None = None,
) -> torch.Tensor:
    """Run ``convertPreamble(..., 'gNB')`` on the selected device."""

    if received.ndim == 1:
        received = received[:, None]
    t_start, n_cp_l_ra, n_cp_l_mu = _timing(derived, carrier)
    if derived.k == 1:
        start_sample = (
            int(round(t_start / carrier.sample_period_seconds))
            % carrier.samples_per_slot
        )
        end_sample = int(
            math.floor(
                start_sample
                + (n_cp_l_ra + derived.n_u_tc)
                * carrier.tc_seconds
                / carrier.sample_period_seconds
                - 1
            )
        )
    else:
        start_sample = int(
            round(
                (t_start + n_cp_l_ra * carrier.tc_seconds)
                / carrier.sample_period_seconds
            )
        )
        end_sample = int(
            round(
                start_sample
                + derived.n_u_tc * carrier.tc_seconds / carrier.sample_period_seconds
                - 1
            )
        )
    signal = received[start_sample : end_sample + 1].transpose(0, 1)
    n_samp_ra = _integer(
        derived.n_u_tc * carrier.tc_seconds / carrier.sample_period_seconds
    )
    nfft_ra = _integer(carrier.fft_size * derived.k)
    repetitions = _integer(n_samp_ra / nfft_ra)
    outputs: list[torch.Tensor] = []
    if derived.k == 1:
        start_index_base = _integer(
            n_cp_l_mu * carrier.tc_seconds / carrier.sample_period_seconds
        )
        shift_base = _integer(
            (n_cp_l_ra - n_cp_l_mu) * carrier.tc_seconds / carrier.sample_period_seconds
        )
        phase_index = torch.arange(
            nfft_ra, dtype=received.real.dtype, device=received.device
        )
        phase = torch.exp(1j * 2 * torch.pi * phase_index * shift_base / nfft_ra)
        start_sc = int((derived.k * derived.k1 + derived.k_bar) % nfft_ra) + 1
        indices = torch.remainder(
            torch.arange(start_sc, start_sc + derived.l_ra, device=received.device),
            nfft_ra,
        )
        for antenna in signal:
            outputs.append(
                _extract_direct_prach_antenna_spectrum(
                    antenna_samples=antenna,
                    fft_start_sample=start_index_base,
                    preamble_fft_size=nfft_ra,
                    phase_correction=phase,
                    sequence_indices=indices,
                    repetition_count=repetitions,
                    carrier=carrier,
                )
            )
    else:
        modulation_frequency = (
            derived.k * derived.k1 + derived.k_bar + derived.l_ra // 2
        ) * derived.delta_f_ra_hz
        indices = torch.arange(
            signal.shape[1], dtype=received.real.dtype, device=received.device
        )
        demodulation = torch.exp(
            -1j
            * 2
            * torch.pi
            * modulation_frequency
            * indices
            * carrier.sample_period_seconds
        )
        begin = carrier.fft_size // 2 - derived.l_ra // 2 + 1
        for antenna in signal:
            outputs.append(
                _extract_decimated_prach_antenna_spectrum(
                    antenna_samples=antenna,
                    demodulation_sequence=demodulation,
                    derived=derived,
                    carrier=carrier,
                    interpolation_kernels=interpolation_kernels,
                    sequence_start_subcarrier=begin,
                    repetition_count=repetitions,
                )
            )
    return torch.stack(outputs)


def oran_prach_projection(
    extracted: torch.Tensor,
    derived: PrachDerivedConfig,
    *,
    bfp_width: int,
    fixed_point_width: int,
    force_zero: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad each repetition, apply FP16, then dedicated PRACH BFP quantization.

    ``fixed_point_width`` remains part of the resolved configuration and
    artifact metadata, but LLS does not apply that regular-grid control to
    the dedicated PRACH detector/FAPI grid.
    """

    antennas, samples = extracted.shape
    repetitions = derived.n_rep
    per_repetition = samples // repetitions
    oran_length = 144 if derived.l_ra == 139 else 864
    right = oran_length - derived.l_ra - derived.k_bar
    matrix = extracted.reshape(antennas, repetitions, per_repetition).transpose(1, 2)
    padded = torch.cat(
        (
            torch.zeros(
                (antennas, derived.k_bar, repetitions),
                dtype=extracted.dtype,
                device=extracted.device,
            ),
            matrix,
            torch.zeros(
                (antennas, right, repetitions),
                dtype=extracted.dtype,
                device=extracted.device,
            ),
        ),
        dim=1,
    )
    oran = padded.transpose(1, 2).contiguous().reshape(antennas, -1).transpose(0, 1)
    projected = complex_fp16nv(oran, 2).to(torch.complex64)
    uncompensated = projected
    if bfp_width != 16:
        projected = bfp_roundtrip(projected, iq_width=bfp_width)
    _ = fixed_point_width
    if force_zero:
        projected = torch.zeros_like(projected)
        uncompensated = torch.zeros_like(uncompensated)
    return projected, uncompensated


def detector_samples_from_oran(
    oran: torch.Tensor, derived: PrachDerivedConfig
) -> torch.Tensor:
    """Remove per-repetition O-RAN padding for the detector FFT input."""

    samples_by_antenna = oran.transpose(0, 1)
    blocks = samples_by_antenna.reshape(samples_by_antenna.shape[0], derived.n_rep, -1)
    useful = blocks[:, :, derived.k_bar : derived.k_bar + derived.l_ra]
    return useful.reshape(samples_by_antenna.shape[0], -1)


__all__ = [
    "PrachTimeWaveform",
    "detector_samples_from_oran",
    "oran_prach_projection",
    "place_preamble_in_slots",
    "prach_frequency_to_time",
    "prach_time_to_frequency",
]

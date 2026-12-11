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

"""Line-by-line translation of ``nr_matlab/prach/convertPreamble.m``."""

from __future__ import annotations

import math
from typing import Any as Any

import numpy as np
import torch

from ._conversion_layouts import _PrachFrequencyLayout, _PrachSampleTiming


def convertPreamble(prach, carrier, nodeType):
    """Convert a PRACH preamble between its frequency- and time-domain forms."""

    from aerial_lls.runtime.host_boundary import (
        enter_registered_host_numerical_boundary,
    )

    with enter_registered_host_numerical_boundary("reference-prach-rate-conversion"):
        return _convert_preamble_impl(prach, carrier, nodeType)


def _convert_preamble_impl(prach, carrier, nodeType):
    """Accepted NumPy rate-conversion implementation."""

    is_ue = nodeType == "UE"
    if not is_ue and nodeType != "gNB":
        raise ValueError("nodeType must be 'UE' or 'gNB'")

    mu = int(carrier.mu)
    start_ra_sym = int(prach.startRaSym)
    delta_f_ra = float(prach.delta_f_RA)
    n_cp_ra = float(prach.N_CP_RA)
    k = float(prach.K)
    k1 = float(prach.k1)
    k_bar = int(prach.kBar)
    t_c = float(carrier.T_c)
    t_samp = float(carrier.T_samp)
    n_u = float(prach.N_u)
    n_u_mu = float(carrier.N_u_mu)
    length = int(prach.L_RA)
    selected_slot = int(prach.n_slot_RA_sel)
    k_const = float(carrier.k_const)
    nfft = int(carrier.Nfft)

    start_ra_sym += selected_slot * 14
    t_start_l_mu = 0.0
    n_cp_l_mu = 0.0
    for symbol in range(start_ra_sym + 1):
        if symbol == 0:
            t_start_l_mu = 0.0
            n_cp_l_mu = 144 * k_const * 2 ** (-mu) + 16 * k_const
        else:
            previous = symbol - 1
            if previous in (0, 7 * 2**mu):
                n_cp_l_mu = 144 * k_const * 2 ** (-mu) + 16 * k_const
            else:
                n_cp_l_mu = 144 * k_const * 2 ** (-mu)
            t_start_l_mu += (n_u_mu + n_cp_l_mu) * t_c
    if start_ra_sym in (0, 7 * 2**mu):
        n_cp_l_mu = 144 * k_const * 2 ** (-mu) + 16 * k_const
    else:
        n_cp_l_mu = 144 * k_const * 2 ** (-mu)
    t_start_ra = t_start_l_mu

    overlap_count = 0
    if delta_f_ra in (15000, 30000, 60000, 120000):
        duration = (n_u + n_cp_ra) * t_c
        if t_start_ra <= 0 < t_start_ra + duration:
            overlap_count += 1
        if t_start_ra <= 0.5e-3 < t_start_ra + duration:
            overlap_count += 1
    elif delta_f_ra not in (1250, 5000):
        raise ValueError("delta_f_RA is not supported")
    n_cp_l_ra = n_cp_ra + overlap_count * 16 * k_const

    prach.y_uv_rx = []
    timing = _PrachSampleTiming(
        start_seconds=t_start_ra,
        preamble_cp_units=n_cp_l_ra,
        basic_time_unit_seconds=t_c,
        sample_period_seconds=t_samp,
        useful_duration_units=n_u,
    )
    frequency = _PrachFrequencyLayout(
        fft_length=nfft,
        sample_rate_ratio=k,
        carrier_frequency_offset=k1,
        preamble_frequency_offset=k_bar,
        subcarrier_spacing_hz=delta_f_ra,
        sequence_length=length,
    )
    if is_ue:
        _convert_prach_ue_samples(
            prach=prach,
            carrier=carrier,
            timing=timing,
            frequency=frequency,
        )
    else:
        _convert_prach_gnb_samples(
            prach=prach,
            carrier=carrier,
            n_cp_l_mu=n_cp_l_mu,
            timing=timing,
            frequency=frequency,
        )
    return prach


def _convert_prach_ue_samples(
    prach,
    carrier,
    timing: _PrachSampleTiming,
    frequency: _PrachFrequencyLayout,
) -> None:
    t_start_ra = timing.start_seconds
    n_cp_l_ra = timing.preamble_cp_units
    t_c = timing.basic_time_unit_seconds
    t_samp = timing.sample_period_seconds
    n_u = timing.useful_duration_units
    nfft = frequency.fft_length
    k = frequency.sample_rate_ratio
    k1 = frequency.carrier_frequency_offset
    k_bar = frequency.preamble_frequency_offset
    delta_f_ra = frequency.subcarrier_spacing_hz
    length = frequency.sequence_length

    y_uv = np.asarray(prach.y_uv, dtype=np.complex128).reshape(-1)
    n_samp_ra = _integer(n_u * t_c / t_samp)
    nfft_ra = _integer(nfft * k)
    repetitions = _integer(n_samp_ra / nfft_ra)

    if k == 1:
        start_sc = int((k * k1 + k_bar) % nfft_ra) + 1
        padded = np.zeros(nfft_ra, dtype=np.complex128)
        padded[(np.arange(start_sc, start_sc + length) % nfft_ra)] = y_uv
        symbol = np.fft.ifft(padded) * np.sqrt(nfft_ra)
        samples = np.tile(symbol, repetitions)
        cp_length = _integer(n_cp_l_ra * t_c / t_samp)
        samples = np.concatenate((samples[-cp_length:], samples))
    else:
        fft_input = np.zeros(nfft, dtype=np.complex128)
        begin = nfft // 2 - length // 2 + 1
        fft_input[begin : begin + length] = y_uv
        fft_output = np.fft.ifft(np.fft.fftshift(fft_input)) * np.sqrt(nfft)
        fft_output = np.tile(fft_output, repetitions)
        cp_length_low_rate = _integer(n_cp_l_ra * t_c / t_samp / k)
        guard = 10
        samples = np.concatenate(
            (fft_output[-cp_length_low_rate - guard :], fft_output, fft_output[:guard])
        )
        input_length = samples.size
        for rate, stage in zip(prach.sampRate, prach.fir):
            rate = int(rate)
            upsampled = np.zeros(samples.size * rate, dtype=np.complex128)
            upsampled[::rate] = samples * np.sqrt(rate)
            samples = np.convolve(np.asarray(stage["coef"]).reshape(-1), upsampled)
        delay = int(np.floor((samples.size - (input_length - 2 * guard) * k) / 2))
        if delay:
            samples = samples[delay:-delay]
        modulation_frequency = (k * k1 + k_bar + length // 2) * delta_f_ra
        cp_length = _integer(n_cp_l_ra * t_c / t_samp)
        times = (np.arange(samples.size) - cp_length) * t_samp
        samples *= np.exp(1j * 2 * np.pi * modulation_frequency * times)

    start_sample = int(np.round(t_start_ra / t_samp)) % int(carrier.N_samp_slot)
    prach.Nrep = repetitions
    prach.preambleSamp = samples
    prach.preambleSamp_test = samples / np.sqrt(nfft)
    prach.preambleSampStart = start_sample


def _extract_resampled_prach_repetitions(
    prach,
    signal,
    repetitions,
    timing: _PrachSampleTiming,
    frequency: _PrachFrequencyLayout,
) -> tuple[np.ndarray, int]:
    """Downconvert, decimate and extract complete resampled PRACH FFT repetitions."""
    t_samp = timing.sample_period_seconds
    nfft = frequency.fft_length
    k = frequency.sample_rate_ratio
    k1 = frequency.carrier_frequency_offset
    k_bar = frequency.preamble_frequency_offset
    delta_f_ra = frequency.subcarrier_spacing_hz
    length = frequency.sequence_length

    modulation_frequency = (k * k1 + k_bar + length // 2) * delta_f_ra
    samples = signal * np.exp(
        -1j * 2 * np.pi * modulation_frequency * np.arange(signal.size) * t_samp
    )
    input_length = samples.size
    for rate, stage in reversed(list(zip(prach.sampRate, prach.fir))):
        rate = int(rate)
        samples = np.convolve(np.asarray(stage["coef"]).reshape(-1), samples) * np.sqrt(
            rate
        )
        samples = samples[::rate]
    delay = int(np.floor((samples.size - input_length / k) / 2))
    if delay:
        samples = samples[delay:-delay]
    parts = []
    begin = nfft // 2 - length // 2 + 1
    for repetition in range(repetitions):
        fft_input = samples[repetition * nfft : (repetition + 1) * nfft]
        if fft_input.size < nfft:
            break
        fft_output = np.fft.fftshift(np.fft.fft(fft_input, nfft))
        parts.append(fft_output[begin : begin + length])
    repetitions_received = len(parts)
    y_uv = np.concatenate(parts) / np.sqrt(nfft) if parts else np.empty(0, complex)
    return (y_uv, repetitions_received)


def _convert_prach_gnb_samples(
    prach,
    carrier,
    n_cp_l_mu,
    timing: _PrachSampleTiming,
    frequency: _PrachFrequencyLayout,
):
    t_start_ra = timing.start_seconds
    n_cp_l_ra = timing.preamble_cp_units
    t_c = timing.basic_time_unit_seconds
    t_samp = timing.sample_period_seconds
    n_u = timing.useful_duration_units
    nfft = frequency.fft_length
    k = frequency.sample_rate_ratio
    k1 = frequency.carrier_frequency_offset
    k_bar = frequency.preamble_frequency_offset
    length = frequency.sequence_length

    if isinstance(prach.rxSamp, torch.Tensor):
        return _convert_prach_gnb_tensor_samples(
            prach=prach,
            carrier=carrier,
            n_cp_l_mu=n_cp_l_mu,
            timing=timing,
            frequency=frequency,
        )
    received = np.asarray(prach.rxSamp, dtype=np.complex128)
    if received.ndim == 1:
        received = received[None, :]
    if k == 1:
        start_sample = int(np.round(t_start_ra / t_samp)) % int(carrier.N_samp_slot)
        end_sample = int(np.floor(start_sample + (n_cp_l_ra + n_u) * t_c / t_samp - 1))
    else:
        start_sample = int(np.round((t_start_ra + n_cp_l_ra * t_c) / t_samp))
        end_sample = int(np.round(start_sample + n_u * t_c / t_samp - 1))

    n_samp_ra = _integer(n_u * t_c / t_samp)
    nfft_ra = _integer(nfft * k)
    repetitions = _integer(n_samp_ra / nfft_ra)
    outputs = []
    for antenna_samples in received:
        signal = antenna_samples[start_sample : end_sample + 1]
        if signal.size == 0:
            raise ValueError(
                f"PRACH extraction window is empty: start={start_sample}, "
                f"end={end_sample}, available={antenna_samples.size}"
            )
        if k == 1:
            start_index = _integer(n_cp_l_mu * t_c / t_samp)
            shift_base = _integer((n_cp_l_ra - n_cp_l_mu) * t_c / t_samp)
            parts = []
            repetitions_received = 0
            for _ in range(repetitions):
                fft_input = signal[start_index : start_index + nfft_ra]
                if fft_input.size < nfft_ra:
                    break
                fft_output = np.fft.fft(fft_input, nfft_ra)
                fft_output *= np.exp(
                    -1j * 2 * np.pi * np.arange(nfft_ra) * (-shift_base) / nfft_ra
                )
                start_sc = int((k * k1 + k_bar) % nfft_ra) + 1
                parts.append(
                    fft_output[np.arange(start_sc, start_sc + length) % nfft_ra]
                )
                start_index += nfft
                repetitions_received += 1
            y_uv = (
                np.concatenate(parts) / np.sqrt(nfft_ra)
                if parts
                else np.empty(0, complex)
            )
        else:
            y_uv, repetitions_received = _extract_resampled_prach_repetitions(
                prach=prach,
                signal=signal,
                repetitions=repetitions,
                timing=timing,
                frequency=frequency,
            )
        outputs.append(y_uv)
    prach.y_uv_rx = np.asarray(outputs)
    prach.NrepRx = repetitions_received


def _convert_prach_gnb_tensor_samples(
    prach,
    carrier,
    n_cp_l_mu,
    timing: _PrachSampleTiming,
    frequency: _PrachFrequencyLayout,
) -> None:
    """Fast CUDA gNB extraction for the native-rate PRACH path."""

    t_start_ra = timing.start_seconds
    n_cp_l_ra = timing.preamble_cp_units
    t_c = timing.basic_time_unit_seconds
    t_samp = timing.sample_period_seconds
    n_u = timing.useful_duration_units
    nfft = frequency.fft_length
    k = frequency.sample_rate_ratio
    k1 = frequency.carrier_frequency_offset
    k_bar = frequency.preamble_frequency_offset
    length = frequency.sequence_length

    if k != 1:
        host = prach.rxSamp.detach().cpu().numpy()
        prach.rxSamp = host
        _convert_prach_gnb_samples(
            prach=prach,
            carrier=carrier,
            n_cp_l_mu=n_cp_l_mu,
            timing=timing,
            frequency=frequency,
        )
        return
    received = prach.rxSamp
    if received.ndim == 1:
        received = received.unsqueeze(0)
    start_sample = int(np.round(t_start_ra / t_samp)) % int(carrier.N_samp_slot)
    end_sample = int(np.floor(start_sample + (n_cp_l_ra + n_u) * t_c / t_samp - 1))
    n_samp_ra = _integer(n_u * t_c / t_samp)
    nfft_ra = _integer(nfft * k)
    repetitions = _integer(n_samp_ra / nfft_ra)
    start_index_base = _integer(n_cp_l_mu * t_c / t_samp)
    shift_base = _integer((n_cp_l_ra - n_cp_l_mu) * t_c / t_samp)
    phase_index = torch.arange(
        nfft_ra, dtype=received.real.dtype, device=received.device
    )
    phase = torch.exp(
        torch.complex(
            torch.zeros_like(phase_index),
            2 * torch.pi * phase_index * shift_base / nfft_ra,
        )
    )
    start_sc = int((k * k1 + k_bar) % nfft_ra) + 1
    indices = torch.remainder(
        torch.arange(start_sc, start_sc + length, device=received.device),
        nfft_ra,
    )
    outputs = []
    repetitions_received = 0
    for antenna_samples in received:
        signal = antenna_samples[start_sample : end_sample + 1]
        if signal.numel() == 0:
            raise ValueError(
                f"PRACH extraction window is empty: start={start_sample}, "
                f"end={end_sample}, available={antenna_samples.numel()}"
            )
        parts = []
        start_index = start_index_base
        for _ in range(repetitions):
            fft_input = signal[start_index : start_index + nfft_ra]
            if fft_input.numel() < nfft_ra:
                break
            fft_output = torch.fft.fft(fft_input, n=nfft_ra) * phase
            parts.append(fft_output[indices])
            start_index += nfft
        repetitions_received = len(parts)
        outputs.append(
            torch.cat(parts) / math.sqrt(nfft_ra)
            if parts
            else torch.empty(0, dtype=received.dtype, device=received.device)
        )
    prach.y_uv_rx = torch.stack(outputs)
    prach.NrepRx = repetitions_received


def _integer(value):
    rounded = int(round(float(value)))
    if not np.isclose(value, rounded, rtol=0, atol=1e-8):
        raise ValueError(f"Expected an integer PRACH sample count, got {value}")
    return rounded


__all__ = ["convertPreamble"]

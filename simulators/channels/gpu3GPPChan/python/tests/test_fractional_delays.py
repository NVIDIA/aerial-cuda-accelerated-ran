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

"""Independent waveform and Fourier checks for continuous channel delays."""

from __future__ import annotations

from pathlib import Path

import h5py
import cupy as cp
import numpy as np
import numpy.typing as npt
import pytest

import gpu3gppchan._gpu3gppchan as native
from gpu3gppchan.cuda_utils import CudaStream


# TR 38.901 Tables 7.7.1-1 and 7.7.2-1 share these normalized profile-A
# delays; multiplying by delay_spread (in ns) gives physical path delays.
_PROFILE_A_DELAYS = np.array([
    0, .3819, .4025, .5868, .4610, .5375, .6708, .5750, .7618,
    1.5375, 1.8978, 2.2242, 2.1718, 2.4942, 2.5119, 3.0582,
    4.0810, 4.4579, 4.5695, 4.7966, 5.0066, 5.3043, 9.6586,
])


def _configuration(
        kind: str, *, frequency: bool = False, length: int = 256,
        **updates: object) -> native.TdlConfig | native.CdlConfig:
    config = native.TdlConfig() if kind == "tdl" else native.CdlConfig()
    if kind == "tdl":
        config.n_bs_ant = config.n_ue_ant = 1
        config.use_simplified_pdp = False
    else:
        config.bs_ant_size = config.ue_ant_size = [1, 1, 1, 1, 1]
    config.n_cell = config.n_ue = 1
    config.max_doppler_shift = config.cfo_hz = config.delay_spread = 0.0
    config.n_sc = config.n_sc_prbg = 12
    config.signal_length_per_ant = length
    config.batch_len = [length]
    config.run_mode = 2 if frequency else 0
    config.proc_sig_freq = int(frequency)
    for name, value in updates.items():
        setattr(config, name, value)
    return config


def _channel(
        kind: str, config: native.TdlConfig | native.CdlConfig,
        stream: CudaStream) -> native.TdlChan | native.CdlChan:
    channel_type = native.TdlChan if kind == "tdl" else native.CdlChan
    return channel_type(config, 0, stream)


def _run(
        channel: native.TdlChan | native.CdlChan,
        values: npt.ArrayLike | cp.ndarray,
        stream: CudaStream) -> tuple[npt.NDArray[np.complex64], npt.NDArray[np.complex64]]:
    with stream:
        signal = cp.asarray(values, dtype=cp.complex64).reshape(1, 1, 1, -1)
    channel.run(native.CudaArrayComplexFloat(signal))
    cir = np.empty(channel.get_time_chan_size(), dtype=np.complex64)
    channel.dump_cir(cir)
    stream.synchronize()
    return cp.asnumpy(cp.asarray(channel.get_rx_signal_out_array())).ravel(), cir


@pytest.mark.parametrize("kind", ["tdl", "cdl"])
@pytest.mark.parametrize("fractional", [False, True])
def test_narrowband_common_delay_uses_physical_time(
        kind: str, fractional: bool, cuda_stream: CudaStream) -> None:
    """One microsecond fits the CP, despite exceeding twelve packed REs."""
    config = _configuration(kind, frequency=True, length=12,
                            delay=1e-6, fractional_delays=fractional)
    channel = _channel(kind, config, cuda_stream)
    output, cir = _run(channel, np.ones(12), cuda_stream)
    frequencies = np.arange(-6, 6) * config.sc_spacing_hz
    common_delay = (config.delay if fractional else
                    np.floor(config.delay * config.f_samp + .5) / config.f_samp)
    expected = cir.sum() * np.exp(-2j * np.pi * frequencies * common_delay)
    np.testing.assert_allclose(output, expected, rtol=2e-5, atol=2e-5)

    config.proc_sig_freq = config.run_mode = 0
    with pytest.raises(ValueError, match="shorter than the signal"):
        _channel(kind, config, cuda_stream)


@pytest.mark.parametrize("kind", ["tdl", "cdl"])
@pytest.mark.parametrize("delay", [-1e-6, np.nan, np.inf, np.finfo(np.float32).max,
                                   2**32 / 122_880_000])
def test_common_delay_rejects_invalid_or_unrepresentable_samples(
        kind: str, delay: float | np.float32, cuda_stream: CudaStream) -> None:
    config = _configuration(kind, frequency=True, length=12, delay=float(delay))
    with pytest.raises(ValueError, match="Common channel delay|Doppler and delay non-negative"):
        _channel(kind, config, cuda_stream)


@pytest.mark.parametrize("kind", ["tdl", "cdl"])
def test_colliding_paths_match_independent_fourier_sum(
        kind: str, cuda_stream: CudaStream) -> None:
    """Keep individual fractional paths and coherently merge rounded collisions."""
    responses, coefficients = {}, {}
    for fractional in (True, False):
        config = _configuration(kind, frequency=True, length=48,
                                n_sc=48, delay_spread=3.0, delay=1e-6,
                                fractional_delays=fractional)
        channel = _channel(kind, config, cuda_stream)
        output, cir = _run(channel, np.ones(48), cuda_stream)
        path_samples = _PROFILE_A_DELAYS * config.delay_spread * 1e-9 * config.f_samp
        rounded_samples, tap_map = np.unique(np.floor(path_samples + .5), return_inverse=True)
        delays = path_samples if fractional else rounded_samples
        assert cir.size == delays.size
        frequencies = np.arange(-24, 24) * config.sc_spacing_hz
        common_delay = (config.delay if fractional else
                        np.floor(config.delay * config.f_samp + .5) / config.f_samp)
        expected = np.exp(-2j * np.pi * frequencies[:, None] *
                          (delays / config.f_samp + common_delay)) @ cir
        cfr = np.empty(channel.get_freq_chan_sc_per_link_size(), dtype=np.complex64)
        channel.dump_cfr_sc(cfr)
        np.testing.assert_allclose(cfr, expected, rtol=2e-5, atol=2e-5)
        np.testing.assert_allclose(output, expected, rtol=2e-5, atol=2e-5)
        responses[fractional], coefficients[fractional] = cfr, cir

    assert rounded_samples.size < _PROFILE_A_DELAYS.size
    merged = np.zeros(rounded_samples.size, dtype=np.complex128)
    np.add.at(merged, tap_map, coefficients[True])
    np.testing.assert_allclose(coefficients[False], merged, rtol=2e-5, atol=2e-5)
    assert np.max(np.abs(responses[True] - responses[False])) > 1e-4


@pytest.mark.parametrize("kind", ["tdl", "cdl"])
@pytest.mark.parametrize("waveform", ["tone", "edge_impulses", "integer_delay"])
def test_fractional_waveform_matches_analytic_signal(
        kind: str, waveform: str, cuda_stream: CudaStream) -> None:
    """Check phase, zero padding at both ends, and exact integer equivalence."""
    samples = np.arange(256)
    common_samples = 2.0 if waveform == "integer_delay" else 1.375
    config = _configuration(kind, fractional_delays=True,
                            delay_spread=3.0 if waveform == "tone" else 0.0)
    config.delay = common_samples / config.f_samp
    signal = np.exp(2j * np.pi * samples / 32)
    if waveform == "edge_impulses":
        signal[:] = 0
        signal[0], signal[-1] = 1, 1j
    output, cir = _run(_channel(kind, config, cuda_stream), signal, cuda_stream)
    gain = cir.sum()
    if waveform == "tone":
        # Band-limited sinusoid: x(n-d) has the independently known phase -w*d.
        # The finite 33-point interpolator approximates this phase to 2e-4.
        path_samples = _PROFILE_A_DELAYS * config.delay_spread * 1e-9 * config.f_samp
        tone_gain = np.sum(cir * np.exp(-2j * np.pi * path_samples / 32))
        expected = tone_gain * np.exp(2j * np.pi * (samples - common_samples) / 32)
        np.testing.assert_allclose(output[32:-32], expected[32:-32], rtol=0,
                                   atol=2e-4 * np.abs(cir).sum())
    elif waveform == "edge_impulses":
        # Evaluate the mathematical Lanczos kernel as a matrix over zero-extended
        # input, including out-of-range weights in the normalization.
        grid = np.arange(-32, 288)
        distance = samples[:, None] - .375 - grid[None, :]
        weights = np.sinc(distance) * np.sinc(distance / 16) * (np.abs(distance) < 16)
        padded = np.pad(signal, (32, 32))
        expected = gain * np.roll((weights @ padded) / weights.sum(axis=1), 1)
        np.testing.assert_allclose(output, expected, rtol=2e-5, atol=2e-5)
    else:
        expected = gain * np.roll(signal, 2)
        np.testing.assert_allclose(output, expected, rtol=2e-5, atol=2e-5)
        config.fractional_delays = False
        rounded, _ = _run(_channel(kind, config, cuda_stream), signal, cuda_stream)
        np.testing.assert_allclose(output, rounded, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("kind", ["tdl", "cdl"])
def test_legacy_delay_rounding_retains_double_precision(
        kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        cuda_stream: CudaStream) -> None:
    """Profile A's 0.3819 path lies just below 1.5 samples at this spread."""
    monkeypatch.chdir(tmp_path)
    config = _configuration(kind, length=256, delay_spread=31.963945388793945,
                            fractional_delays=False)
    channel = _channel(kind, config, cuda_stream)
    _run(channel, np.ones(256, dtype=np.complex64), cuda_stream)
    getattr(channel, f"save_{kind}_chan_to_h5_file")("_rounding")
    with h5py.File(next(tmp_path.glob("*.h5")), "r") as data:
        assert 1 in data["firNzIdx"][()].ravel()

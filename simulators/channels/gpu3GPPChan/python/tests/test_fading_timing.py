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

"""Independent physical-time and cache checks for the existing fading APIs."""

from pathlib import Path
from typing import Any

import cupy as cp
import h5py
import numpy as np
import pytest

import gpu3gppchan._gpu3gppchan as _native
from gpu3gppchan import FadingChannel, TdlChannelConfig
from gpu3gppchan.cuda_utils import CudaStream


_CP_CASES = [(mu, 0) for mu in range(7)] + [(2, 1)]


def _subframe_sample_oracle(mu: int, cp_type: int) -> tuple[np.ndarray, np.ndarray]:
    """TS 38.211 5.3.1: tabulated CP samples for a 4096-point FFT."""
    slots = 1 << mu
    if cp_type == 1:
        prefixes = np.full(12 * slots, 1024, dtype=np.int64)
    else:
        long_cp = (320, 352, 416, 544, 800, 1312, 2336)[mu]
        prefixes = np.full(14 * slots, 288, dtype=np.int64)
        prefixes[[0, len(prefixes) // 2]] = long_cp
    boundaries = np.r_[0, np.cumsum(4096 + prefixes)]
    assert boundaries[-1] == 61_440 * slots
    return boundaries, boundaries[:-1] + prefixes


@pytest.mark.parametrize("mu, cp_type", _CP_CASES)
@pytest.mark.parametrize("leading_symbols", [1, 3, None], ids=["one", "three", "full"])
def test_symbol_times_follow_full_subframe_samples(
        mu: int, cp_type: int, leading_symbols: int | None) -> None:
    """Partial slots retain full-slot boundaries and useful-symbol timing."""
    channel = object.__new__(FadingChannel)
    channel.numerology, channel.cp_type, channel.n_fft = mu, cp_type, 4096
    channel._symbols_per_full_slot = 12 if cp_type else 14
    channel.n_symbol_slot = leading_symbols or channel._symbols_per_full_slot
    channel.f_samp = 61_440_000 * (1 << mu)
    boundaries, useful = _subframe_sample_oracle(mu, cp_type)
    slots, symbols = 1 << mu, channel._symbols_per_full_slot
    for tti in range(2 * slots + 1):
        subframe, slot = divmod(tti, slots)
        first = slot * symbols
        expected_start = (subframe * boundaries[-1] + boundaries[first]) / channel.f_samp
        expected_offsets = (
            useful[first:first + channel.n_symbol_slot] - boundaries[first]) / channel.f_samp
        assert channel._slot_start_time(tti) == pytest.approx(expected_start, abs=1e-15)
        np.testing.assert_allclose(channel._symbol_times(tti), expected_offsets, rtol=0, atol=1e-15)
        if leading_symbols is None:
            end = expected_start + channel._symbol_times(tti)[-1] + 4096 / channel.f_samp
            assert end == pytest.approx(channel._slot_start_time(tti + 1), abs=1e-15)
    assert channel._slot_start_time(slots) == pytest.approx(1e-3, abs=1e-15)


@pytest.mark.parametrize("mu, cp_type", _CP_CASES)
def test_public_fading_uses_physical_useful_symbol_times(
        mu: int, cp_type: int, cuda_stream: CudaStream) -> None:
    """Actual run() phases follow the sample oracle through slot/subframe changes."""
    config = TdlChannelConfig(delay_spread=0.0, max_doppler_shift=0.0, cfo_hz=100.0)
    channel = FadingChannel(
        channel_config=config, n_sc=12, n_sc_prbg=12, n_symbol_slot=3,
        numerology=mu, cp_type=cp_type, cuda_stream=cuda_stream, disable_noise=True)
    tx_signal = np.ones((1, 1, 1, 3, 12), dtype=np.complex64)
    boundaries, useful = _subframe_sample_oracle(mu, cp_type)
    slots, symbols = 1 << mu, 12 if cp_type else 14
    angular_rate = 2 * np.pi * config.cfo_hz
    initial = channel.run(freq_in=tx_signal, tti_idx=0, snr_db=0.0)
    gain = complex(initial.ravel()[0]) * np.exp(-1j * angular_rate * useful[0] / channel.f_samp)
    assert abs(gain) > 1e-3
    for tti in sorted({0, 1, slots - 1, slots, slots + 1}):
        subframe, slot = divmod(tti, slots)
        samples = subframe * boundaries[-1] + useful[slot * symbols:slot * symbols + 3]
        expected = np.repeat(gain * np.exp(1j * angular_rate * samples / channel.f_samp), 12)
        actual = channel.run(freq_in=tx_signal, tti_idx=tti, snr_db=0.0)
        np.testing.assert_allclose(actual.ravel(), expected, rtol=1e-5, atol=1e-6)


def _native_timing_configuration(model: str, frequency_domain: int = 1) -> tuple[Any, Any]:
    config_type, channel_type = ((_native.TdlConfig, _native.TdlChan) if model == "tdl"
                                 else (_native.CdlConfig, _native.CdlChan))
    config = config_type()
    if model == "tdl":
        config.n_bs_ant = config.n_ue_ant = 1
        config.use_simplified_pdp = False
    else:
        config.bs_ant_size = config.ue_ant_size = [1, 1, 1, 1, 1]
    config.delay_spread = config.max_doppler_shift = 0.0
    config.cfo_hz = 100.0
    config.signal_length_per_ant = 24
    config.n_sc = config.n_sc_prbg = 12
    config.batch_len, config.batch_times = [12, 12], [0.0, 1e-3]
    config.proc_sig_freq, config.run_mode = frequency_domain, 2 if frequency_domain else 0
    return config, channel_type


def _native_output(channel: Any, tx_signal: cp.ndarray, stream: CudaStream) -> np.ndarray:
    channel.run(_native.CudaArrayComplexFloat(tx_signal), ref_time0=0.0)
    stream.synchronize()
    return cp.asnumpy(cp.asarray(channel.get_rx_signal_out_array())).reshape(2, 12)


@pytest.fixture
def h5_channel_verifier(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Use the independent NumPy reference shipped alongside the examples."""
    from importlib import import_module

    verification_dir = Path(__file__).resolve().parents[2] / "util" / "tdl_cdl_verification"
    monkeypatch.syspath_prepend(str(verification_dir.parent))
    monkeypatch.syspath_prepend(str(verification_dir))

    def verify(model: str, filename: Path) -> None:
        module = import_module(f"verify_{model}")
        errors = getattr(module, f"verify_{model}")(str(filename))
        # Match the FP32 acceptance threshold used by the verification runner.
        assert np.all(np.isfinite(errors))
        assert np.max(np.abs(errors[:, 2:])) < 0.002

    return verify


@pytest.mark.parametrize("profile", ["D", "E"])
@pytest.mark.parametrize("legacy_dump", [False, True], ids=["configured", "legacy-default"])
def test_cdl_export_preserves_velocity_direction_at_later_tti(
        profile: str, legacy_dump: bool, cuda_stream: CudaStream, tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch, h5_channel_verifier: Any) -> None:
    """The saved Doppler direction must reconstruct a later LOS channel draw."""
    monkeypatch.chdir(tmp_path)
    config, channel_type = _native_timing_configuration("cdl")
    config.delay_profile, config.delay_spread = profile, 30.0
    direction = [90.0, 0.0] if legacy_dump else [37.0, 123.0]
    config.v_direction = direction
    config.max_doppler_shift = 300.0
    config.batch_times = [0.0, 12 / config.f_samp]
    channel = channel_type(config, 7, cuda_stream)
    with cuda_stream:
        tx_signal = cp.ones((1, 1, 1, 24), dtype=cp.complex64)
    # The verifier derives the absolute epoch from TTI and subcarrier spacing.
    tti = 3
    channel.run(_native.CudaArrayComplexFloat(tx_signal),
                ref_time0=tti * 1e-3 * 15e3 / config.sc_spacing_hz)
    cuda_stream.synchronize()
    channel.save_cdl_chan_to_h5_file(f"_TTI{tti}")
    filename, = tmp_path.glob(f"*_TTI{tti}.h5")
    with h5py.File(filename, "r+") as result:
        np.testing.assert_array_equal(np.asarray(result["vDirection"]).ravel(), direction)
        if legacy_dump:
            del result["vDirection"]
    h5_channel_verifier("cdl", filename)
    from analyze_cdl_angles import analyze_file

    assert all(result.passed for result in analyze_file(filename, 0.002, 1e-5))
    with h5py.File(filename, "r+") as result:
        result["cdlRayAnglesDeg"][0, 0, 0, 0] += 1.0
    # A one-degree error on the specular ray must still fail strict analysis.
    assert not all(result.passed for result in analyze_file(filename, 0.002, 1e-5))


@pytest.mark.parametrize("model", ["tdl", "cdl"])
@pytest.mark.parametrize("profile", ["D", "E"])
@pytest.mark.parametrize("frequency_domain", [0, 1], ids=["cir", "cir-cfr"])
def test_zero_delay_los_export_verifies_single_cir_coefficient(
        model: str, profile: str, frequency_domain: int, cuda_stream: CudaStream,
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, h5_channel_verifier: Any) -> None:
    """One antenna pair, batch and delay bin retain their axes in the verifier."""
    monkeypatch.chdir(tmp_path)
    config, channel_type = _native_timing_configuration(model, frequency_domain)
    config.delay_profile = profile
    config.signal_length_per_ant = 12
    config.batch_len, config.batch_times = [12], [0.0]
    channel = channel_type(config, 7, cuda_stream)
    with cuda_stream:
        tx_signal = cp.ones((1, 1, 1, 12), dtype=cp.complex64)
    channel.run(_native.CudaArrayComplexFloat(tx_signal), ref_time0=0.0)
    cuda_stream.synchronize()
    getattr(channel, f"save_{model}_chan_to_h5_file")("_TTI0")
    filename, = tmp_path.glob("*_TTI0.h5")
    with h5py.File(filename, "r") as result:
        assert result["timeChan"].size == 1
    h5_channel_verifier(model, filename)


@pytest.mark.parametrize("model", ["tdl", "cdl"])
@pytest.mark.parametrize("frequency_domain", [0, 1], ids=["time", "frequency"])
def test_batch_time_update_refreshes_same_epoch_and_export(
        model: str, frequency_domain: int, cuda_stream: CudaStream,
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """CFO phase and fresh HDF5 timestamps must follow an update at the same epoch."""
    monkeypatch.chdir(tmp_path)
    config, channel_type = _native_timing_configuration(model, frequency_domain)
    if not frequency_domain:
        config.delay = 2 / config.f_samp  # Cross batch boundaries, including the cyclic wrap.
    channel = channel_type(config, 0, cuda_stream)
    save = getattr(channel, f"save_{model}_chan_to_h5_file")
    with cuda_stream:
        tx_signal = cp.ones((1, 1, 1, 24), dtype=cp.complex64)
    initial = _native_output(channel, tx_signal, cuda_stream)
    gain = complex(initial[0, 0])
    assert abs(gain) > 1e-3
    for times in ([0.0, 1e-3], [0.0, 2e-3]):
        if times != [0.0, 1e-3]:
            channel.set_batch_times(times)
            with pytest.raises(RuntimeError, match="invalid|run"):
                save("_stale")
            assert not list(tmp_path.glob("*_stale.h5"))
        offsets = np.repeat(times, 12)
        if not frequency_domain:
            offsets += np.tile(np.arange(12) / config.f_samp, 2)
        expected = gain * np.exp(2j * np.pi * config.cfo_hz * offsets)
        np.testing.assert_allclose(
            _native_output(channel, tx_signal, cuda_stream).ravel(), expected, rtol=1e-5, atol=1e-6)
    save("_fresh")
    with h5py.File(next(tmp_path.glob("*_fresh.h5")), "r") as result:
        np.testing.assert_allclose(result["tBatch"][:], [0.0, 2e-3], rtol=1e-6, atol=1e-9)


def test_batch_time_update_refreshes_doppler_coefficients(cuda_stream: CudaStream) -> None:
    """At the same epoch, a new batch time must advance the actual fading tap."""
    config, channel_type = _native_timing_configuration("tdl", frequency_domain=0)
    config.use_simplified_pdp, config.delay_profile = True, "A"
    config.delay_spread, config.n_path = 30.0, 1
    config.max_doppler_shift, config.cfo_hz = 1000.0, 0.0
    delta = 0.25e-3
    config.batch_times = [0.0, delta]
    channel = channel_type(config, 0, cuda_stream)
    with cuda_stream:
        tx_signal = cp.ones((1, 1, 1, 24), dtype=cp.complex64)

    def first_taps() -> np.ndarray:
        channel.run(_native.CudaArrayComplexFloat(tx_signal), ref_time0=0.0)
        coefficients = np.empty(channel.get_time_chan_size(), dtype=np.complex64)
        channel.dump_cir(coefficients)
        first = coefficients.reshape(2, -1)[:, 0].astype(np.complex128)
        return np.stack([first.real, first.imag], axis=-1)

    # Simplified TDL-A has 12 taps; its unique zero-delay tap has one cosine
    # per quadrature. Each obeys y(2d) = 2*cos(omega*d)*y(d) - y(0).
    omega = 2 * np.pi * config.max_doppler_shift * np.cos(
        np.pi / 4 + np.array([1, -1]) * np.pi / (4 * (12 + 2)))
    before = first_taps()
    assert np.max(np.abs(before)) > 1e-3
    expected = 2 * np.cos(omega * delta) * before[1] - before[0]
    assert not np.allclose(expected, before[1], rtol=1e-5, atol=1e-6)
    channel.set_batch_times([0.0, 2 * delta])
    after = first_taps()
    np.testing.assert_array_equal(after[0], before[0])
    np.testing.assert_allclose(after[1], expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("model", ["tdl", "cdl"])
@pytest.mark.parametrize("bad_times", [
    [0.0], [0.0, 1e-3, 2e-3], [0.0, np.nan], [0.0, np.inf],
    [-np.inf, 1e-3], [-1e-3, 0.0], [0.0, 0.0], [1e-3, 0.0],
], ids=["short", "long", "nan", "infinite", "negative-infinite", "negative", "equal", "decreasing"])
def test_invalid_batch_times_preserve_valid_cache(
        model: str, bad_times: list[float], cuda_stream: CudaStream,
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Constructor and update validation agree; a rejected update keeps valid state."""
    monkeypatch.chdir(tmp_path)
    config, channel_type = _native_timing_configuration(model)
    config.batch_times = bad_times
    with pytest.raises(ValueError):
        channel_type(config, 0, cuda_stream)
    config.batch_times = [0.0, 1e-3]
    channel = channel_type(config, 0, cuda_stream)
    with cuda_stream:
        tx_signal = cp.ones((1, 1, 1, 24), dtype=cp.complex64)
    baseline = _native_output(channel, tx_signal, cuda_stream)
    with pytest.raises(ValueError):
        channel.set_batch_times(bad_times)
    # Saving before another run proves rejection did not invalidate the cache.
    getattr(channel, f"save_{model}_chan_to_h5_file")("_after_rejection")
    assert len(list(tmp_path.glob("*_after_rejection.h5"))) == 1
    np.testing.assert_array_equal(_native_output(channel, tx_signal, cuda_stream), baseline)


def test_fading_config_legacy_positional_arguments() -> None:
    """The new fractional-delay option must not shift legacy antenna arguments."""
    from gpu3gppchan import TdlChannelConfig, CdlChannelConfig
    common = ("A", 30.0, 5.0, 1, 1, 0.0, 0.0, 0, 7)
    tdl = TdlChannelConfig(*common, 4, 2, fractional_delays=True)
    assert (tdl.n_bs_ant, tdl.n_ue_ant, tdl.fractional_delays) == (4, 2, True)
    bs = (1, 1, 4, 1, 1)
    cdl = CdlChannelConfig(*common, bs, fractional_delays=True)
    assert cdl.bs_ant_size == bs and cdl.fractional_delays

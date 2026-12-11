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

"""Physical drops retain explicit time/frequency coordinates and fading."""

from dataclasses import replace

import pytest
import torch

from aerial_lls.chest_model.channels import (
    ofdm_symbol_times_seconds,
    prepare_channel_drop,
)
from aerial_lls.chest_model.config import CampaignConfig, make_pusch_config


def _config(**changes):
    options = dict(
        families=("dmrs",),
        bs_rx=(4,),
        precision="fp64",
        drops=1,
        bootstrap_replicates=32,
    )
    options.update(changes)
    return CampaignConfig(**options)


def test_ofdm_centers_include_cp_and_keep_absolute_slot_time():
    carrier = make_pusch_config(
        _config(), layers=1, estimator="dft", slot_index=0
    ).carrier
    times = ofdm_symbol_times_seconds(carrier, slot_index=0)
    assert times[0].item() == pytest.approx(2399.5 / 122880000)
    assert times[2].item() == pytest.approx(11167.5 / 122880000)
    assert times[11].item() == pytest.approx(50623.5 / 122880000)
    torch.testing.assert_close(
        ofdm_symbol_times_seconds(carrier, slot_index=20), times + 0.01
    )
    assert times[0].item() != pytest.approx(0.0005 / 28)


@pytest.mark.parametrize(
    "channel", ["awgn", "tdl-a", "tdl-b", "tdl-c", "uma-los", "uma-nlos", "uma-o2i"]
)
def test_prepared_drop_replays_without_global_rng_draws(channel):
    config = _config(
        channel_model=channel, layers=(2,), resource_blocks=4, slots_per_drop=2
    )
    before = torch.random.get_rng_state().clone()
    drop = prepare_channel_drop(config, channel=channel, layers=2, drop=0)
    response = drop.frequency_response(0)
    assert response.shape == (4, 2, 48, 14)
    assert torch.isfinite(response).all()
    assert response.abs().square().sum() > 0
    torch.testing.assert_close(drop.frequency_response(0), response, rtol=0, atol=0)
    assert torch.equal(torch.random.get_rng_state(), before)
    assert drop.metadata["backend"] == "torch"


def test_forced_uma_conditions_and_common_gain_are_recorded():
    for channel, los, outdoor in [
        ("uma-los", True, True),
        ("uma-nlos", False, True),
        ("uma-o2i", False, False),
    ]:
        config = _config(channel_model=channel, resource_blocks=4, slots_per_drop=1)
        drop = prepare_channel_drop(config, channel=channel, layers=1, drop=0)
        assert drop.metadata["los"] is los
        assert drop.metadata["outdoor"] is outdoor
        assert drop.metadata["removed_gain_db"] == pytest.approx(
            -drop.metadata["pathloss_db"] + drop.metadata["shadow_fading_db"]
        )
        assert drop.metadata["bs_array"]["n"] == 2
        assert drop.metadata["ue_array"]["polarization_deg"] == [0.0]


def test_channel_seed_is_independent_of_estimator_and_snr_selection():
    first = _config(channel_model="uma-los", resource_blocks=4, slots_per_drop=1)
    second = replace(first, dmrs_estimators=("dft",), snr_db=(30.0,))
    a = prepare_channel_drop(first, channel="uma-los", layers=2, drop=0)
    b = prepare_channel_drop(second, channel="uma-los", layers=2, drop=0)
    torch.testing.assert_close(
        a.frequency_response(0), b.frequency_response(0), rtol=0, atol=0
    )
    assert a.metadata["seeds"] == b.metadata["seeds"]


def test_wheel_identity_keeps_archive_hash_without_source_locations(monkeypatch):
    from types import SimpleNamespace

    import aerial_lls.chest_model.channels as module

    distribution = SimpleNamespace(
        version="0.1.6",
        files=[],
        read_text=lambda name: (
            '{"url":"https://example.invalid/private/source.whl","archive_info":{"hashes":{"sha256":"synthetic-wheel-hash"}}}'
        ),
    )
    monkeypatch.setattr(
        module.importlib.metadata, "distribution", lambda name: distribution
    )
    identity = module._wheel_identity()
    assert "url" not in str(identity)
    assert identity["archive_info"]["hashes"]["sha256"] == "synthetic-wheel-hash"


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("layers", [1, 2])
def test_real_wheel_shared_state_and_noise_match_downstream_measurements(layers):
    pytest.importorskip("gpu3gppchan", reason="optional GPU wheel is unavailable")
    pytest.importorskip("cupy", reason="optional CuPy is unavailable")
    from aerial_lls.channel import apply_awgn_standard
    from aerial_lls.channel.uma import uma_frequency_response
    from aerial_lls.chest_model.channels import occupied_frequencies_hz
    from aerial_lls.chest_model.dmrs import (
        measure_pusch_channel_estimation,
        prepare_slot_inputs,
    )
    from aerial_lls.pusch.receiver_performance import (
        prepare_performance_channel_estimators,
    )

    config = _config(
        channel_model="uma-los",
        layers=(layers,),
        resource_blocks=4,
        slots_per_drop=1,
        backend="gpu3gppchan",
        device="cuda:0",
    )
    physical = prepare_channel_drop(config, channel="uma-los", layers=layers, drop=0)
    case = make_pusch_config(config, layers=layers, estimator="ms-mmse", slot_index=0)
    wheel = physical.frequency_response(0)
    native = uma_frequency_response(
        physical.realization,
        times_seconds=ofdm_symbol_times_seconds(
            case.carrier, slot_index=0, device="cuda:0"
        ),
        frequencies_hz=occupied_frequencies_hz(case.carrier, device="cuda:0"),
        remove_large_scale_gain=True,
    )
    relative = torch.linalg.vector_norm(native - wheel) / torch.linalg.vector_norm(
        wheel
    )
    power = 10 * torch.log10(native.abs().square().sum() / wheel.abs().square().sum())
    assert relative.item() <= 2e-4
    assert abs(power.item()) <= 0.01
    inputs = prepare_slot_inputs(
        config, case, wheel, channel="uma-los", drop=0, slot_index=0
    )
    native_inputs = replace(
        inputs,
        clean_grid=torch.einsum("rtks,kst->ksr", native, inputs.transmit.resource_grid),
        genie_channel_symbols=native / layers**0.5,
    )
    for estimator in config.dmrs_estimators:
        selected = make_pusch_config(
            config, layers=layers, estimator=estimator, slot_index=0
        )
        prepared = prepare_performance_channel_estimators(
            selected, device="cuda:0", complex_dtype=config.complex_dtype
        )
        measurements = []
        for observation in (inputs, native_inputs):
            _, received = apply_awgn_standard(
                observation.clean_grid, 6.0, observation.standard_noise
            )
            _, error, reference = measure_pusch_channel_estimation(
                selected,
                received,
                observation.transmit.trace["dmrs_sequence"],
                observation.genie_channel_symbols,
                channel_estimators=prepared,
            )
            measurements.append((error.item(), reference.item()))
        for actual, expected in zip(*measurements, strict=True):
            assert actual == pytest.approx(expected, rel=5e-4, abs=1e-10)


def test_wheel_queries_are_bounded_by_one_frame_and_reject_redrawn_state(monkeypatch):
    from types import SimpleNamespace

    import aerial_lls.channel.uma.wheel as wheel
    import aerial_lls.chest_model.channels as implementation
    from aerial_lls.channel.uma import sample_uma

    query_sizes = []
    saved = []

    def sample(config, *, seed, times_seconds, device, dtype):
        state = sample_uma(config, seed=5, device=device, dtype=dtype)
        if saved:
            state = replace(
                state,
                clusters=replace(
                    state.clusters, randomPhases=state.clusters.randomPhases + 0.1
                ),
            )
        saved.append(state)
        query_sizes.append(len(times_seconds))
        cfr = torch.ones(
            (4, 1, config.fft_size, len(times_seconds)), dtype=torch.complex128
        )
        return SimpleNamespace(realization=state, cfr=cfr)

    monkeypatch.setattr(wheel, "sample_uma_reference", sample)
    monkeypatch.setattr(
        implementation, "_wheel_identity", lambda: {"version": "synthetic"}
    )
    config = _config(
        channel_model="uma-los",
        layers=(1,),
        backend="gpu3gppchan",
        slots_per_drop=21,
        resource_blocks=4,
    )
    prepared = prepare_channel_drop(config, channel="uma-los", layers=1, drop=0)
    assert query_sizes == [280]
    assert prepared.frequency_response(0).shape == (4, 1, 48, 14)
    with pytest.raises(RuntimeError, match="realization"):
        prepared.frequency_response(20)
    assert query_sizes == [280, 14]


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_real_wheel_frame_boundary_retains_fixed_state():
    pytest.importorskip("gpu3gppchan", reason="optional GPU wheel is unavailable")
    pytest.importorskip("cupy", reason="optional CuPy is unavailable")
    from aerial_lls.channel.uma import uma_frequency_response
    from aerial_lls.chest_model.channels import occupied_frequencies_hz

    config = _config(
        channel_model="uma-los",
        layers=(1,),
        slots_per_drop=21,
        resource_blocks=4,
        backend="gpu3gppchan",
        device="cuda:0",
    )
    physical = prepare_channel_drop(config, channel="uma-los", layers=1, drop=0)
    case = make_pusch_config(config, layers=1, estimator="dft", slot_index=20)
    expected = uma_frequency_response(
        physical.realization,
        times_seconds=ofdm_symbol_times_seconds(
            case.carrier, slot_index=20, device="cuda:0"
        ),
        frequencies_hz=occupied_frequencies_hz(case.carrier, device="cuda:0"),
        remove_large_scale_gain=True,
    )
    actual = physical.frequency_response(20)
    assert (
        torch.linalg.vector_norm(actual - expected) / torch.linalg.vector_norm(expected)
    ).item() <= 2e-4

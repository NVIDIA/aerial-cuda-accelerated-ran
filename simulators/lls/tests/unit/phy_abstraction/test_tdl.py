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


"""Native TDL profile generation and retained channel behavior."""

import importlib
from dataclasses import replace
from types import ModuleType

import pytest
import torch

from tests.support.phy_abstraction import (
    small_native_siso_config as _small_native_siso_config,
)


def _tdl() -> ModuleType:
    try:
        module = importlib.import_module("aerial_lls.phy_abstraction.tdl")
    except ModuleNotFoundError:
        module = None
    assert module is not None, (
        "explicit native 23-tap TDL-A calibration adapter is missing"
    )
    return module


@pytest.mark.parametrize("delay,last_ns", [(30.0, 289.758), (100.0, 965.86)])
def test_native_tdl_calibration_uses_full_standard_profile_and_independent_noise_seed(
    delay: float, last_ns: float
) -> None:
    module = _tdl()
    config = module.TdlAProfile(delay).native_config(
        sample_rate_hz=30_720_000.0, channel_seed=101, trial_seed=202, snr_db=3.0
    )
    assert len(config.path_delays_ns) == len(config.path_powers_db) == 23
    assert config.path_delays_ns[-1] == pytest.approx(last_ns)
    assert config.phase_rng_seed == 101 and config.rng_seed == 202
    assert config.input_antennas == config.output_antennas == 1
    assert config.doppler_hz == pytest.approx(9.729, abs=0.001)


def test_tdl_adapter_samples_real_native_channel_reproducibly_without_global_rng() -> (
    None
):
    from aerial_lls.channel import derive_tdl_matrix

    module = _tdl()
    config = module.TdlAProfile(30.0).native_config(
        sample_rate_hz=30_720_000.0, channel_seed=101, trial_seed=202, snr_db=3.0
    )
    before = torch.random.get_rng_state().clone()
    first = derive_tdl_matrix(
        config, device="cpu", num_batches=3, stable_ray_reduction=True
    )
    second = derive_tdl_matrix(
        replace(config, rng_seed=303),
        device="cpu",
        num_batches=3,
        stable_ray_reduction=True,
    )
    different = derive_tdl_matrix(
        replace(config, phase_rng_seed=102),
        device="cpu",
        num_batches=3,
        stable_ray_reduction=True,
    )
    assert torch.equal(first, second) and not torch.equal(first, different)
    assert first.shape == (1, 1, 10, 3) and first.dtype == torch.complex128
    assert bool(torch.isfinite(first).all())
    assert torch.equal(before, torch.random.get_rng_state())


def test_tdl_adapter_rejects_unqualified_physical_condition() -> None:
    module = _tdl()
    with pytest.raises(ValueError, match="30.*100"):
        module.TdlAProfile(50.0)
    with pytest.raises(ValueError, match="sample"):
        module.TdlAProfile(30.0).native_config(
            sample_rate_hz=0.0, channel_seed=101, trial_seed=202, snr_db=3.0
        )


def _generation() -> ModuleType:
    module = _tdl()
    assert hasattr(module, "generate_tdl_a_parent"), (
        "sealed native TDL-A generation is missing"
    )
    return module


@pytest.mark.parametrize(
    "delay,taps,last_delay", [(30.0, 37, 289.758), (100.0, 120, 965.86)]
)
def test_native_tdl_parent_generates_complete_slot_and_preserves_23_tap_recipe(
    delay: float, taps: int, last_delay: float
) -> None:
    module = _generation()
    config = _small_native_siso_config()
    parent = module.generate_tdl_a_parent(
        config, module.TdlAProfile(delay), channel_seed=101, device="cpu"
    )
    parent.validate(config)
    assert parent.matrix.dtype == torch.complex128
    # 4096-point FFT, 30 kHz, 61440 samples/slot; 8192-sample fading
    # batches need nine time slices including the right interpolation overlap.
    assert tuple(parent.matrix.shape) == (1, 1, taps, 9)
    assert bool(torch.isfinite(parent.matrix).all())
    assert len(parent.channel_config.path_delays_ns) == 23
    assert parent.channel_config.path_delays_ns[-1] == pytest.approx(last_delay)
    assert parent.channel_config.phase_rng_seed == 101
    report = parent.report()
    assert report["phase_uniform_budget"] == 2208
    assert report["matrix_start_batch"] == 0 and report["matrix_num_batches"] == 9
    assert report["stable_ray_reduction"] is True
    assert report["runtime_eligibility"] == "not_granted"
    assert report["genie_cfr_validation"] == "not_performed"


def test_native_tdl_parent_replays_native_phase_matrix_without_realization_normalization() -> (
    None
):
    from aerial_lls.channel import derive_tdl_matrix

    module = _generation()
    config = _small_native_siso_config()
    before = torch.random.get_rng_state().clone()
    first = module.generate_tdl_a_parent(
        config, module.TdlAProfile(30.0), channel_seed=101, device="cpu"
    )
    repeat = module.generate_tdl_a_parent(
        config, module.TdlAProfile(30.0), channel_seed=101, device="cpu"
    )
    different = module.generate_tdl_a_parent(
        config, module.TdlAProfile(30.0), channel_seed=102, device="cpu"
    )
    native = module.TdlAProfile(30.0).native_config(
        sample_rate_hz=122_880_000.0, channel_seed=101, trial_seed=0, snr_db=0.0
    )
    direct = derive_tdl_matrix(
        native,
        device="cpu",
        dtype=torch.complex128,
        start_batch=0,
        num_batches=9,
        stable_ray_reduction=True,
    )
    assert torch.equal(first.matrix, direct)
    assert torch.equal(first.matrix, repeat.matrix) and first.digest == repeat.digest
    assert (
        not torch.equal(first.matrix, different.matrix)
        and first.digest != different.digest
    )
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("mutation", ["matrix", "configuration", "carrier", "source"])
def test_native_tdl_parent_rejects_changed_fading_inputs_before_cfr(
    mutation: str,
) -> None:
    module = _generation()
    config = _small_native_siso_config()
    parent = module.generate_tdl_a_parent(
        config, module.TdlAProfile(30.0), channel_seed=101, device="cpu"
    )
    if mutation == "matrix":
        parent.matrix.mul_(0.5)
    elif mutation == "configuration":
        parent = replace(
            parent, channel_config=replace(parent.channel_config, phase_rng_seed=102)
        )
    elif mutation == "carrier":
        config = replace(config, carrier=replace(config.carrier, slot_index=1))
    else:
        from aerial_lls.phy_abstraction.tables import _json_value

        report = _json_value(parent.metadata)
        report["source_digest"] = "2" * 64
        parent = replace(parent, metadata=report)
    with pytest.raises(ValueError):
        parent.genie_cfr(config)


def test_native_tdl_parent_does_not_fabricate_cpu_genie_response() -> None:
    module = _generation()
    config = _small_native_siso_config()
    parent = module.generate_tdl_a_parent(
        config, module.TdlAProfile(30.0), channel_seed=101, device="cpu"
    )
    response = parent.genie_cfr(config)
    assert tuple(response.shape) == (1, 1, config.carrier.subcarriers, 14)
    assert bool(torch.isfinite(response).all())


@pytest.mark.parametrize("mutation", ["rank", "numerology"])
def test_native_siso_tdl_parent_rejects_undeclared_physical_scope(
    mutation: str,
) -> None:
    module = _generation()
    config = _small_native_siso_config()
    if mutation == "rank":
        config = replace(
            config,
            allocation=replace(config.allocation, layers=2),
            carrier=replace(config.carrier, tx_antennas=2),
            channel=replace(config.channel, input_antennas=2, output_antennas=2),
        )
    else:
        config = replace(config, carrier=replace(config.carrier, numerology=0))
    with pytest.raises(ValueError, match="SISO|30"):
        module.generate_tdl_a_parent(
            config, module.TdlAProfile(30.0), channel_seed=101, device="cpu"
        )


@pytest.mark.parametrize("rank,budget", [(3, 19872), (4, 35328)])
@pytest.mark.parametrize("delay,taps", [(30.0, 37), (100.0, 120)])
def test_explicit_native_mimo_parent_preserves_independent_phases_and_fir(
    rank: int, budget: int, delay: float, taps: int
) -> None:
    from aerial_lls.channel import derive_tdl_matrix
    from aerial_lls.pusch.config_catalog import gentv_cfg_row, gentv_manifest
    from aerial_lls.pusch.gentv_config import PuschConfigBuilder

    module = _generation()
    row = replace(gentv_cfg_row(7201), nl=rank, Nrb=1, mcs=1)
    config = PuschConfigBuilder(gentv_manifest(7201)).resolve(row)
    config = replace(
        config,
        carrier=replace(config.carrier, tx_antennas=rank),
        channel=replace(config.channel, input_antennas=rank, output_antennas=rank),
        precoding_enabled=False,
        normalize_power_over_layers=False,
    )
    before = torch.random.get_rng_state().clone()
    parent = module.generate_tdl_a_parent(
        config,
        module.TdlAProfile(delay),
        channel_seed=101,
        device="cpu",
        antenna_mode="independent-square-mimo",
    )
    parent.validate(config)
    assert tuple(parent.matrix.shape) == (rank, rank, taps, 9)
    assert parent.channel_config.phase_uniform_count == budget
    assert parent.channel_config.dl_phase_rng_offset == budget
    expected_config = replace(
        module.TdlAProfile(delay).native_config(
            sample_rate_hz=122_880_000.0, channel_seed=101, trial_seed=0, snr_db=0.0
        ),
        input_antennas=rank,
        output_antennas=rank,
        dl_phase_rng_offset=budget,
    )
    independent = derive_tdl_matrix(
        expected_config,
        device="cpu",
        dtype=torch.complex128,
        start_batch=0,
        num_batches=9,
        stable_ray_reduction=True,
    )
    assert torch.equal(parent.matrix, independent)
    assert not torch.equal(parent.matrix[0, 0], parent.matrix[0, 1])
    report = parent.report()
    assert report["antenna_mode"] == "independent-square-mimo"
    assert report["phase_uniform_budget"] == budget
    assert report["runtime_eligibility"] == "not_granted"
    assert report["genie_cfr_validation"] == "not_performed"
    assert torch.equal(before, torch.random.get_rng_state())
    response = parent.genie_cfr(config)
    assert tuple(response.shape) == (rank, rank, config.carrier.subcarriers, 14)
    assert bool(torch.isfinite(response).all())

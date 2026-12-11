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

"""Native channel measurements, independently checked eager/graph inputs."""

import importlib
import math
from dataclasses import replace

import pytest
import torch

from aerial_lls.phy_abstraction.measurement import (
    _json_key,
    _tensor_hash,
    _validate_tdl_inputs,
    post_equalizer_rb_sinr,
)


def _measurement():
    name = "aerial_lls.phy_abstraction.measurement"
    try:
        module = importlib.import_module(name)
    except ModuleNotFoundError:
        module = None
    assert module is not None, "native calibration SINR extraction is missing"
    return module


def test_native_residual_extraction_keeps_layers_and_allocated_prbs():
    measurement = _measurement()
    residual = torch.tensor(
        [[99.0] * 12 + [0.25] * 12 + [0.5] * 12, [99.0] * 12 + [1.0] * 12 + [2.0] * 12],
        dtype=torch.float64,
    )
    result = measurement.post_equalizer_rb_sinr(
        residual, first_subcarrier=12, rb_count=2, layers=2, layout="layer_frequency"
    )
    assert result.dtype == torch.float64
    assert result.tolist() == [[4.0, 2.0], [1.0, 0.5]]


def test_sinr_is_averaged_after_inverting_native_residuals():
    measurement = _measurement()
    residual = torch.tensor([[[0.25, 1.0]] * 12], dtype=torch.float64)
    result = measurement.post_equalizer_rb_sinr(
        residual,
        first_subcarrier=0,
        rb_count=1,
        layers=1,
        layout="layer_frequency_symbol",
    )
    assert result.tolist() == [[2.5]]  # mean(4,1), not 1/mean(.25,1)


def test_real_native_siso_equalizer_residual_extracts_known_linear_sinr():
    from aerial_lls.pusch.catalogs.gentv import pusch_gentv_case
    from aerial_lls.pusch.equalizer import equalize_pusch_mmse

    measurement = _measurement()
    config = pusch_gentv_case(7208).configs[0]
    config = replace(config, receiver=replace(config.receiver, irc_enabled=False))
    frequencies = config.carrier.subcarriers
    grid = torch.zeros((frequencies, 14, 1), dtype=torch.complex128)
    channel = torch.full((1, 1, frequencies), 2.0 + 0j, dtype=torch.complex128)
    _, residual, _ = equalize_pusch_mmse(
        config=config,
        receive_grid=grid,
        channel_estimate=channel,
        covariance=torch.ones((1, 1, 1, 1), dtype=torch.complex128),
        noise_variance=torch.tensor(1.0),
    )
    # H=2, noise=1: raw MMSE diagonal=.2; native bias correction gives .25.
    # The extractor must consume .25, not return inverse(.2)=5 or dB(4).
    actual = measurement.post_equalizer_rb_sinr(
        residual,
        first_subcarrier=12 * (config.allocation.start_prb_one_based - 1),
        rb_count=config.allocation.rb_size,
        layers=1,
        layout="layer_frequency",
    )
    torch.testing.assert_close(
        actual, torch.full((1, config.allocation.rb_size), 4.0, dtype=torch.float64)
    )


@pytest.mark.parametrize(
    "mutation",
    [
        "zero",
        "negative",
        "nan",
        "infinity",
        "wrong_rank",
        "wrong_layout",
        "out_of_grid",
    ],
)
def test_invalid_or_ambiguous_sinr_extraction_fails_closed(mutation):
    measurement = _measurement()
    residual = torch.ones((1, 12), dtype=torch.float64)
    args = dict(first_subcarrier=0, rb_count=1, layers=1, layout="layer_frequency")
    if mutation in ("zero", "negative", "nan", "infinity"):
        residual[0, 0] = {
            "zero": 0.0,
            "negative": -1.0,
            "nan": float("nan"),
            "infinity": float("inf"),
        }[mutation]
    elif mutation == "wrong_rank":
        args["layers"] = 2
    elif mutation == "wrong_layout":
        args["layout"] = "layer_frequency_symbol"
    else:
        args["first_subcarrier"] = 12
    with pytest.raises(ValueError):
        measurement.post_equalizer_rb_sinr(residual, **args)


def _small_native_siso_config():
    from aerial_lls.pusch.catalogs.gentv import pusch_gentv_case

    config = pusch_gentv_case(7208).configs[0]
    return replace(
        config,
        carrier=replace(config.carrier, tx_antennas=1),
        channel=replace(config.channel, input_antennas=1, output_antennas=1),
        precoding_enabled=False,
        normalize_power_over_layers=False,
    )


def test_real_native_known_channel_trial_counts_bits_and_records_linear_sinr():
    module = _measurement()
    assert hasattr(module, "measure_known_channel_trial"), (
        "native known-channel sampler is missing"
    )
    config = _small_native_siso_config()
    cfr = torch.full(
        (1, 1, config.carrier.subcarriers, 14), 2.0 + 0j, dtype=torch.complex128
    )
    before = torch.random.get_rng_state().clone()
    report = module.measure_known_channel_trial(
        config, cfr, noise_variance=0.01, trial_seed=2026100205
    )
    assert report["counts"] == dict(
        trials=1, errors=0, transport_trials=1, transport_errors=0
    )
    assert report["measurement_path"] == "native_pusch_frequency_grid_genie"
    assert report["rate_matched_bits"] == 312
    assert report["post_eq_rb_sinr_linear"][0] == pytest.approx(
        [400.0] * config.allocation.rb_size
    )
    assert report["runtime_eligibility"] == "not_granted"
    assert report["rng"]["seed"] == 2026100205 and report["rng"]["final_offset"] > 56
    assert torch.equal(before, torch.random.get_rng_state())


def _static_native_tdl_fixture(config):
    import math

    from aerial_lls.phy_abstraction.tdl import TdlAProfile

    channel = TdlAProfile(30.0).native_config(
        sample_rate_hz=config.carrier.sample_rate_hz,
        channel_seed=101,
        trial_seed=2026100205,
        snr_db=20.0,
    )
    channel = replace(
        channel, path_delays_ns=(0.0,), path_powers_db=(0.0,), doppler_hz=0.0
    )
    batches = math.ceil(config.carrier.samples_per_slot / channel.batch_samples) + 1
    matrix = torch.full((1, 1, 1, batches), 2.0 + 0j, dtype=torch.complex128)
    cfr = torch.full(
        (1, 1, config.carrier.subcarriers, 14), 2.0 + 0j, dtype=torch.complex128
    )
    return channel, matrix, cfr


def test_native_waveform_trial_uses_fir_noise_and_ofdm_before_bit_decoding():
    import inspect

    function = _measurement().measure_known_channel_trial
    assert "tdl_config" in inspect.signature(function).parameters, (
        "native waveform path missing"
    )
    config = _small_native_siso_config()
    channel, matrix, cfr = _static_native_tdl_fixture(config)
    result = function(
        config,
        cfr,
        noise_variance=0.01,
        trial_seed=2026100205,
        tdl_config=channel,
        tdl_matrix=matrix,
    )
    assert result["measurement_path"] == "native_pusch_time_domain_fir_genie"
    assert result["time_domain_waveform_validation"] == "native_fir_ofdm_measured"
    assert result["counts"] == dict(
        trials=1, errors=0, transport_trials=1, transport_errors=0
    )
    assert result["post_eq_rb_sinr_linear"][0] == pytest.approx([400.0])
    assert result["clean_waveform_vs_genie_grid_relative_error"] < 1e-12
    assert result["runtime_eligibility"] == "not_granted"


@pytest.mark.parametrize("mutation", ["unpaired", "cfr", "sample_rate", "short_matrix"])
def test_native_waveform_trial_rejects_unbound_channel_inputs(mutation):
    import inspect

    function = _measurement().measure_known_channel_trial
    assert "tdl_config" in inspect.signature(function).parameters, (
        "native waveform path missing"
    )
    config = _small_native_siso_config()
    channel, matrix, cfr = _static_native_tdl_fixture(config)
    if mutation == "unpaired":
        matrix = None
    elif mutation == "cfr":
        cfr = cfr * 0.5
    elif mutation == "sample_rate":
        channel = replace(channel, sample_rate_hz=1.0)
    else:
        matrix = matrix[..., :1]
    with pytest.raises(ValueError):
        function(
            config,
            cfr,
            noise_variance=0.01,
            trial_seed=2026100205,
            tdl_config=channel,
            tdl_matrix=matrix,
        )


def test_known_channel_noise_is_not_rescaled_by_fading_gain():
    module = _measurement()
    assert hasattr(module, "measure_known_channel_trial"), (
        "native known-channel sampler is missing"
    )
    config = _small_native_siso_config()
    first = torch.ones((1, 1, config.carrier.subcarriers, 14), dtype=torch.complex128)
    a = module.measure_known_channel_trial(
        config, first, noise_variance=0.01, trial_seed=2026100205
    )
    b = module.measure_known_channel_trial(
        config, first * 2, noise_variance=0.01, trial_seed=2026100205
    )
    assert a["noise_sha256"] == b["noise_sha256"] and a["rng"] == b["rng"]
    assert a["post_eq_rb_sinr_linear"][0] == pytest.approx(
        [100.0] * config.allocation.rb_size
    )
    assert b["post_eq_rb_sinr_linear"][0] == pytest.approx(
        [400.0] * config.allocation.rb_size
    )


@pytest.mark.parametrize(
    "layers,prbs,mcs", [(2, 1, 1), (3, 1, 1), (4, 1, 1), (1, 30, 10)]
)
def test_known_channel_trial_preserves_layer_order_and_multiblock_payload(
    layers, prbs, mcs
):
    # Wrong LLR layer order or omitted CB-CRC removal must break decoded bits.
    from aerial_lls.pusch.config_catalog import gentv_cfg_row, gentv_manifest
    from aerial_lls.pusch.gentv_config import PuschConfigBuilder

    row = replace(gentv_cfg_row(7201), nl=layers, Nrb=prbs, mcs=mcs)
    config = PuschConfigBuilder(gentv_manifest(7201)).resolve(row)
    config = replace(
        config,
        carrier=replace(config.carrier, tx_antennas=layers),
        channel=replace(config.channel, input_antennas=layers, output_antennas=layers),
        precoding_enabled=False,
        normalize_power_over_layers=False,
    )
    cfr = torch.zeros(
        (layers, layers, config.carrier.subcarriers, 14), dtype=torch.complex128
    )
    for layer in range(layers):
        cfr[layer, layer] = layer + 1.0
    report = _measurement().measure_known_channel_trial(
        config, cfr, noise_variance=0.001, trial_seed=2026100206
    )
    assert report["counts"]["errors"] == report["counts"]["transport_errors"] == 0
    assert report["counts"]["trials"] == config.coding.code_blocks
    if layers == 1:
        assert config.coding.code_blocks > 1
    assert len(report["post_eq_rb_sinr_linear"]) == layers
    for layer, values in enumerate(report["post_eq_rb_sinr_linear"]):
        # Native unbiased residual floor is 1e-4, hence SINR <= 10000.
        assert values == pytest.approx([min(1000.0 * (layer + 1) ** 2, 10000.0)] * prbs)


@pytest.mark.parametrize("mutation", ["variance", "shape", "nonfinite", "rv"])
def test_known_channel_sampler_rejects_invalid_or_unqualified_input(mutation):
    module = _measurement()
    assert hasattr(module, "measure_known_channel_trial"), (
        "native known-channel sampler is missing"
    )
    config = _small_native_siso_config()
    cfr = torch.ones((1, 1, config.carrier.subcarriers, 14), dtype=torch.complex128)
    variance = 0.01
    if mutation == "variance":
        variance = 0.0
    elif mutation == "shape":
        cfr = cfr[..., 0]
    elif mutation == "nonfinite":
        cfr[0, 0, 0, 0] = complex(float("nan"), 0.0)
    else:
        config = replace(config, coding=replace(config.coding, redundancy_version=1))
    with pytest.raises(ValueError):
        module.measure_known_channel_trial(
            config, cfr, noise_variance=variance, trial_seed=2026100205
        )


def _prepared():
    name = "aerial_lls.phy_abstraction.measurement"
    assert importlib.util.find_spec(name) is not None, (
        "prepared native numerical trial missing"
    )
    return importlib.import_module(name).PreparedNativeTrial


def _fixture(domain):
    from aerial_lls.phy_abstraction.tdl import TdlAProfile
    from aerial_lls.pusch.catalogs.gentv import pusch_gentv_case

    config = pusch_gentv_case(7208).configs[0]
    config = replace(
        config,
        carrier=replace(config.carrier, tx_antennas=1),
        channel=replace(config.channel, input_antennas=1, output_antennas=1),
        precoding_enabled=False,
        normalize_power_over_layers=False,
    )
    cfr = torch.full(
        (1, 1, config.carrier.subcarriers, 14), 2.0 + 0j, dtype=torch.complex128
    )
    kwargs = {}
    if domain == "time_waveform":
        channel = TdlAProfile(30.0).native_config(
            sample_rate_hz=config.carrier.sample_rate_hz,
            channel_seed=101,
            trial_seed=2026100205,
            snr_db=20.0,
        )
        channel = replace(
            channel, path_delays_ns=(0.0,), path_powers_db=(0.0,), doppler_hz=0.0
        )
        batches = math.ceil(config.carrier.samples_per_slot / channel.batch_samples) + 1
        kwargs = dict(
            tdl_config=channel,
            tdl_matrix=torch.full((1, 1, 1, batches), 2.0 + 0j, dtype=torch.complex128),
        )
    return config, cfr, kwargs


@pytest.mark.parametrize("domain", ["frequency_grid", "time_waveform"])
def test_prepared_native_trial_matches_all_existing_eager_measurement_fields(domain):
    config, cfr, kwargs = _fixture(domain)
    reference = _independent_eager_trial(
        config, cfr, noise_variance=0.01, trial_seed=2026100205, **kwargs
    )
    before = torch.random.get_rng_state().clone()
    plan = _prepared()(
        config, cfr, noise_variance=0.01, numerical_mode="eager", **kwargs
    )
    measured = plan.run(2026100205)
    assert {name: measured[name] for name in reference} == reference
    assert measured["counts"] == dict(
        trials=1, errors=0, transport_trials=1, transport_errors=0
    )
    assert measured["execution_mode"] == "eager"
    assert measured["graph_qualification"] == "not_performed"
    assert plan.run(2026100205) == measured
    assert torch.equal(before, torch.random.get_rng_state())
    plan.close()
    with pytest.raises(RuntimeError, match="closed"):
        plan.run(2026100205)


def test_prepared_trial_refuses_cpu_graph_without_fallback():
    config, cfr, kwargs = _fixture("frequency_grid")
    with pytest.raises(ValueError, match="CUDA"):
        _prepared()(config, cfr, noise_variance=0.01, numerical_mode="graph", **kwargs)


def test_known_channel_sinr_is_independent_of_payload_and_noise_seed():
    config, cfr, kwargs = _fixture("frequency_grid")
    plan = _prepared()(
        config, cfr, noise_variance=0.01, numerical_mode="eager", **kwargs
    )
    try:
        first, second = plan.run(101), plan.run(202)
        assert first["payload_sha256"] != second["payload_sha256"]
        assert first["noise_sha256"] != second["noise_sha256"]
        assert first["post_eq_rb_sinr_linear"] == second["post_eq_rb_sinr_linear"]
    finally:
        plan.close()


def test_prepared_trial_rejects_modified_cfr_before_consuming_more_rng():
    config, cfr, kwargs = _fixture("frequency_grid")
    plan = _prepared()(
        config, cfr, noise_variance=0.01, numerical_mode="eager", **kwargs
    )
    first = plan.run(101)
    plan.cfr.mul_(2.0)
    with pytest.raises(ValueError):
        plan.run(102)
    assert plan.stager.stream.snapshot().logical_offset == first["rng"]["final_offset"]
    plan.close()


@pytest.mark.parametrize("name", ["payload", "noise", "cfr"])
def test_prepared_trial_rejects_replaced_graph_input_before_rng(name):
    config, cfr, kwargs = _fixture("frequency_grid")
    plan = _prepared()(
        config, cfr, noise_variance=0.01, numerical_mode="eager", **kwargs
    )
    first = plan.run(101)
    plan.inputs[name] = plan.inputs[name].clone()
    before = plan.stager.stream.snapshot()
    try:
        with pytest.raises(ValueError):
            plan.run(102)
    finally:
        assert (
            plan.stager.stream.snapshot().logical_offset == first["rng"]["final_offset"]
        )
        assert plan.stager.stream.snapshot() == before
        plan.close()


@pytest.mark.parametrize(
    "change",
    [
        "variance",
        "noise_variance",
        "covariance",
        "dmrs",
        "local_config",
        "decoder",
        "numerical_mode",
    ],
)
def test_prepared_trial_rejects_changed_fixed_numerics_before_rng(change):
    config, cfr, kwargs = _fixture("frequency_grid")
    plan = _prepared()(
        config, cfr, noise_variance=0.01, numerical_mode="eager", **kwargs
    )
    first = plan.run(101)
    if change in ("variance", "covariance", "dmrs"):
        getattr(plan, change).zero_()
    elif change == "noise_variance":
        plan.noise_variance = 0.02
    elif change == "local_config":
        plan.locals = (
            replace(
                plan.locals[0],
                receiver=replace(plan.locals[0].receiver, irc_enabled=True),
            ),
            *plan.locals[1:],
        )
    elif change == "decoder":
        plan.decoder = replace(plan.decoder, lifting_size=plan.decoder.lifting_size + 1)
    else:
        plan.numerical_mode = "graph"
    before = plan.stager.stream.snapshot()
    try:
        with pytest.raises(ValueError):
            plan.run(102)
    finally:
        assert (
            plan.stager.stream.snapshot().logical_offset == first["rng"]["final_offset"]
        )
        assert plan.stager.stream.snapshot() == before
        plan.close()


def _stager():
    name = "aerial_lls.phy_abstraction.measurement"
    assert importlib.util.find_spec(name) is not None, (
        "fixed-address native RNG staging missing"
    )
    return importlib.import_module(name).NativeTrialInputStager


def _config():
    from aerial_lls.pusch.catalogs.gentv import pusch_gentv_case

    config = pusch_gentv_case(7208).configs[0]
    return replace(
        config,
        carrier=replace(config.carrier, tx_antennas=1),
        channel=replace(config.channel, input_antennas=1, output_antennas=1),
        precoding_enabled=False,
        normalize_power_over_layers=False,
    )


@pytest.mark.parametrize("domain", ["frequency_grid", "time_waveform"])
def test_staged_draws_match_existing_native_eager_payload_noise_and_offsets(domain):
    from aerial_lls.phy_abstraction.tdl import TdlAProfile

    config = _config()
    seed = 2026100205
    shape = (1, 1, config.carrier.subcarriers, config.carrier.symbols_per_slot)
    cfr = torch.full(shape, 2.0 + 0j, dtype=torch.complex128)
    kwargs = {}
    if domain == "time_waveform":
        channel = TdlAProfile(30.0).native_config(
            sample_rate_hz=config.carrier.sample_rate_hz,
            channel_seed=101,
            trial_seed=seed,
            snr_db=20.0,
        )
        channel = replace(
            channel, path_delays_ns=(0.0,), path_powers_db=(0.0,), doppler_hz=0.0
        )
        batches = math.ceil(config.carrier.samples_per_slot / channel.batch_samples) + 1
        kwargs = dict(
            tdl_config=channel,
            tdl_matrix=torch.full((1, 1, 1, batches), 2.0 + 0j, dtype=torch.complex128),
        )
    reference = _independent_eager_trial(
        config, cfr, noise_variance=0.01, trial_seed=seed, **kwargs
    )
    before = torch.random.get_rng_state().clone()
    stager = _stager()(config, noise_variance=0.01, domain=domain, device="cpu")
    receipt = stager.stage(seed)
    assert receipt["payload_sha256"] == reference["payload_sha256"]
    assert receipt["noise_sha256"] == reference["noise_sha256"]
    assert receipt["rng"] == reference["rng"]
    assert receipt["configuration_sha256"] == reference["configuration_sha256"]
    assert receipt["runtime_eligibility"] == "not_granted"
    assert receipt["graph_qualification"] == "not_performed"
    assert stager.inputs["payload"].dtype == torch.uint8
    assert stager.inputs["noise"].dtype == torch.complex128
    assert torch.equal(before, torch.random.get_rng_state())


def test_staging_replays_distinct_transport_seeds_into_stable_owned_addresses():
    stager = _stager()(
        _config(), noise_variance=0.01, domain="frequency_grid", device="cpu"
    )
    addresses = {name: value.data_ptr() for name, value in stager.inputs.items()}
    first = stager.stage(101)
    second = stager.stage(102)
    replay = stager.stage(101)
    assert first == replay
    assert first["payload_sha256"] != second["payload_sha256"]
    assert first["noise_sha256"] != second["noise_sha256"]
    assert {
        name: value.data_ptr() for name, value in stager.inputs.items()
    } == addresses


@pytest.mark.parametrize("mutation", ["seed", "buffer", "config"])
def test_staging_rejects_changed_contract_before_consuming_rng(mutation):
    stager = _stager()(
        _config(), noise_variance=0.01, domain="frequency_grid", device="cpu"
    )
    first = stager.stage(101)
    seed = 102
    if mutation == "seed":
        seed = True
    elif mutation == "buffer":
        stager.inputs["noise"] = stager.inputs["noise"].clone()
    else:
        stager.config = replace(
            stager.config, carrier=replace(stager.config.carrier, slot_index=1)
        )
    with pytest.raises(ValueError):
        stager.stage(seed)
    assert stager.stream.snapshot().logical_offset == first["rng"]["final_offset"]


def _independent_eager_trial(
    config,
    cfr: torch.Tensor,
    *,
    noise_variance: float,
    trial_seed: int,
    allow_gpu5_overflow: bool = False,
    tdl_config=None,
    tdl_matrix=None,
):
    """One native PUSCH frequency-grid genie trial with bit-groundtruth counts.

    CFR axes are (receive antenna, transmit layer, carrier tone, OFDM symbol).
    Uses native TX mapping, per-symbol MMSE, soft demapping and FEC decoding.
    With paired native TDL config/matrix, propagate native OFDM samples through
    FIR, add unit-reference sample-domain AWGN and demodulate before decoding.
    The supplied CFR must match the native genie response. CPU diagnostics are
    restricted to static zero-delay single-tap matrices; varying native TDL
    genie extraction remains CUDA-only. This is neither graph qualification,
    source-bound campaign publication nor automatic channel eligibility.
    Full-DMRS, RV0, no-UCI/no-HARQ profiles only; unsupported inputs fail closed.
    """
    from aerial_lls.channel.awgn import draw_awgn_standard
    from aerial_lls.fec.ldpc import decode_ldpc, derate_match, prepare_ldpc_decoder
    from aerial_lls.phy_abstraction.awgn import _device, _digest
    from aerial_lls.phy_abstraction.tables import key_from_pusch
    from aerial_lls.pusch.config import PuschCaseConfig
    from aerial_lls.pusch.equalizer import equalize_pusch_mmse
    from aerial_lls.pusch.receiver_performance import (
        _soft_demap,
        prepare_pusch_performance_decode_input,
    )
    from aerial_lls.pusch.transmitter import transmit_eager
    from aerial_lls.runtime import ThreefryStream
    from aerial_lls.runtime.numerical_policy import RuntimeConfig

    if not isinstance(config, PuschCaseConfig):
        raise TypeError("native genie trial requires a typed PUSCH configuration")
    if (
        type(noise_variance) not in (int, float)
        or not math.isfinite(noise_variance)
        or noise_variance <= 0
    ):
        raise ValueError("analytic noise variance must be finite and positive")
    if type(trial_seed) is not int or not 0 <= trial_seed < 2**63:
        raise ValueError(
            "native trial seed must be a signed-64-bit nonnegative integer"
        )
    if not isinstance(cfr, torch.Tensor) or cfr.dtype != torch.complex128:
        raise ValueError("native known CFR must be complex128")
    c = config.coding
    allocation = config.allocation
    carrier = config.carrier
    shape = (
        config.channel.output_antennas,
        allocation.layers,
        carrier.subcarriers,
        carrier.symbols_per_slot,
    )
    if tuple(cfr.shape) != shape or not bool(torch.isfinite(cfr).all()):
        raise ValueError("native CFR layout/values disagree with declared allocation")
    if (
        c.mcs_table != 1
        or c.redundancy_version != 0
        or c.lbrm_enabled
        or c.nref
        or config.harq.enabled
        or config.harq_ack_bit_length
        or config.csi_part1_bit_length
        or config.csi_part2_bit_length
        or config.transform_precoding
        or config.precoding_enabled
        or config.normalize_power_over_layers
        or carrier.tx_antennas != allocation.layers
        or config.channel.input_antennas != allocation.layers
        or config.dmrs.cdm_groups_without_data != 2
    ):
        raise ValueError(
            "native genie trial profile is outside its explicit RV0/data-only scope"
        )
    target, uuid = _device(cfr.device, allow_gpu5_overflow=allow_gpu5_overflow)
    if (tdl_config is None) != (tdl_matrix is None):
        raise ValueError("native waveform channel config/matrix must be paired")
    if tdl_config is not None:
        _validate_tdl_inputs(
            config=config,
            cfr=cfr,
            channel=tdl_config,
            matrix=tdl_matrix,
            noise_variance=noise_variance,
            trial_seed=trial_seed,
        )
    runtime = RuntimeConfig.create(
        device=target,
        fidelity="exact",
        precision="fp64",
        noise_backend="threefry",
        backend="prepared",
    )
    with runtime.activated(), torch.no_grad():
        stream = ThreefryStream(trial_seed, device=target)
        payload = (stream.rand(c.transport_block_size) > 0.5).to(torch.uint8)
        transmit = transmit_eager(
            config, payload, device=target, complex_dtype=torch.complex128
        )
        clean = torch.einsum(
            "rtfs,fst->fsr", cfr, transmit.resource_grid.to(torch.complex128)
        )
        waveform_error = None
        if tdl_config is None:
            noise = draw_awgn_standard(clean, stream=stream) * math.sqrt(
                noise_variance / 2.0
            )
            received = clean + noise
        else:
            from aerial_lls.channel.tdl import apply_tdl_channel
            from aerial_lls.common.resource_grid import ofdm_demodulate

            propagated = apply_tdl_channel(
                transmit.time_waveform,
                tdl_matrix,
                tdl_config,
                slot_index=carrier.slot_index,
                numerology=carrier.numerology,
                fast=False,
            )
            noise = draw_awgn_standard(propagated, stream=stream) * math.sqrt(
                noise_variance / 2.0
            )

            def demodulate(samples):
                return ofdm_demodulate(
                    samples,
                    subcarriers=carrier.subcarriers,
                    symbols_per_slot=carrier.symbols_per_slot,
                    fft_size=carrier.fft_size,
                    cp_long=carrier.cp_long,
                    cp_short=carrier.cp_short,
                    numerology=carrier.numerology,
                    slot_index=carrier.slot_index,
                )

            clean_grid = demodulate(propagated)
            waveform_error = float(
                (
                    torch.linalg.vector_norm(clean_grid - clean)
                    / torch.linalg.vector_norm(clean).clamp_min(
                        torch.finfo(torch.float64).tiny
                    )
                ).item()
            )
            received = demodulate(propagated + noise)
        covariance = torch.eye(
            config.channel.output_antennas, dtype=torch.complex128, device=target
        )
        variance = torch.tensor(
            float(noise_variance), dtype=torch.float64, device=target
        )
        llrs = []
        residuals = []
        for symbol in allocation.data_symbols:
            local = replace(
                config,
                allocation=replace(allocation, data_symbols=(symbol,)),
                receiver=replace(config.receiver, irc_enabled=False),
            )
            _weights, residual, equalized = equalize_pusch_mmse(
                config=local,
                receive_grid=received,
                channel_estimate=cfr[..., symbol - 1],
                covariance=covariance,
                noise_variance=variance,
            )
            llrs.append(_soft_demap(local, equalized, residual).reshape(-1))
            residuals.append(residual)
        scrambled = torch.cat(llrs)
        if scrambled.numel() != c.rate_matched_bits:
            raise ValueError("native mapped/demapped bit count differs from frozen G")
        descrambled = prepare_pusch_performance_decode_input(
            config, scrambled
        ).descrambled_llrs
        derated, nodes, _indices, _sizes = derate_match(
            descrambled,
            blocks=c.code_blocks,
            modulation_order=c.modulation_order,
            layers=allocation.layers,
            base_graph=c.base_graph,
            block_size=c.code_block_size,
            filler_bits=c.filler_bits,
            block_payload_size=c.code_block_payload_size,
            lifting_size=c.lifting_size,
            redundancy_version=0,
            nref=0,
            output_length=c.rate_matched_bits,
        )
        decoder = prepare_ldpc_decoder(
            base_graph=c.base_graph,
            lifting_set_index=c.lifting_set_index,
            lifting_size=c.lifting_size,
            parity_nodes=nodes,
            device=target,
        )
        decoded, _iterations = decode_ldpc(
            derated, decoder, maximum_iterations=8, base_graph=c.base_graph, fast=False
        )
        expected = transmit.trace["code_block_segments"][: c.code_block_payload_size]
        errors = int(
            torch.any(decoded[: c.code_block_payload_size] != expected, dim=0)
            .sum()
            .item()
        )
        data_bits = c.code_block_payload_size - (24 if c.code_blocks > 1 else 0)
        recovered = (
            decoded[:data_bits].transpose(0, 1).reshape(-1)[: c.transport_block_size]
        )
        transport_error = int(bool(torch.any(recovered != payload)))
        sinr = post_equalizer_rb_sinr(
            torch.stack(residuals, dim=-1),
            first_subcarrier=12 * (allocation.start_prb_one_based - 1),
            rb_count=allocation.rb_size,
            layers=allocation.layers,
            layout="layer_frequency_symbol",
        )
        snapshot = stream.snapshot()
        return dict(
            measurement_path="native_pusch_time_domain_fir_genie"
            if tdl_config is not None
            else "native_pusch_frequency_grid_genie",
            key=_json_key(key_from_pusch(config)),
            configuration_sha256=_digest(config),
            cfr_sha256=_tensor_hash(cfr),
            noise_sha256=_tensor_hash(noise),
            payload_sha256=_tensor_hash(payload),
            decoded_sha256=_tensor_hash(decoded),
            rate_matched_bits=c.rate_matched_bits,
            noise_variance=float(noise_variance),
            post_eq_rb_sinr_linear=sinr.cpu().tolist(),
            counts=dict(
                trials=c.code_blocks,
                errors=errors,
                transport_trials=1,
                transport_errors=transport_error,
            ),
            rng=dict(seed=trial_seed, final_offset=snapshot.logical_offset),
            precision="fp64",
            noise_backend="threefry",
            decoder_iterations=8,
            device_uuid=uuid,
            receiver_policy="per-symbol native non-IRC MMSE with analytic covariance",
            time_domain_waveform_validation="native_fir_ofdm_measured"
            if tdl_config is not None
            else "not_performed",
            channel_config_sha256=_digest(tdl_config)
            if tdl_config is not None
            else None,
            channel_matrix_sha256=_tensor_hash(tdl_matrix)
            if tdl_matrix is not None
            else None,
            clean_waveform_vs_genie_grid_relative_error=waveform_error,
            runtime_eligibility="not_granted",
        )

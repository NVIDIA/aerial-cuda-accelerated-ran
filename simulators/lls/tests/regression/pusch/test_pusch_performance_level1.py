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

"""Full ordinary PUSCH performance-catalog and CDL closure gates."""

from __future__ import annotations

import hashlib
import json
from collections import Counter

import pytest
import torch

from aerial_lls.channel import derive_cdl_realization
from aerial_lls.fec.ldpc.typed import _ldpc_normalization
from aerial_lls.pusch import (
    FULL_ORDINARY_PERFORMANCE_CASES,
    MMIMO_PERFORMANCE_CASES,
    PUSCH_PERFORMANCE_CFG,
    RUNNABLE_MMIMO_PERFORMANCE_CASES,
    AwgnChannelConfig,
    CdlChannelConfig,
    PuschPerformanceConfigBuilder,
    PuschPerformancePlan,
    mmimo_performance_config,
    performance_case_config,
    performance_case_spec,
    performance_manifest,
)
from aerial_lls.pusch.performance import _uci_message_error_rate
from aerial_lls.pusch.receiver_performance import (
    _data_post_eq_evm_energies,
    _dmrs_post_eq_evm_energies,
)
from aerial_lls.regression.applications.performance.testPerformance_pusch import (
    _parse_cases,
)
from aerial_lls.runtime import ExecutionPolicy
from aerial_lls.sim.slots.pusch_mmimo import _initial_rng_offset


def test_human_readable_catalog_is_an_exact_lls_copy() -> None:
    payload = json.dumps(
        PUSCH_PERFORMANCE_CFG,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()
    assert hashlib.sha256(payload).hexdigest() == (
        "f6e616149df5f4edaa784ef1eeffed3d537d6d882c9dee952b6cf546fbc87987"
    )


def test_dmrs_evm_uses_unscaled_equalizer_output_as_reference() -> None:
    config = performance_case_config(7915)
    assert config.allocation.layers == 2
    assert config.normalize_power_over_layers
    n_prb = config.allocation.rb_size
    n_sc = config.carrier.subcarriers
    n_rx = config.channel.output_antennas
    dmrs = torch.ones((6 * n_prb, len(config.dmrs.symbols)), dtype=torch.complex64)
    receive = torch.zeros(
        (n_sc, config.carrier.symbols_per_slot, n_rx), dtype=torch.complex64
    )
    first = 12 * (config.allocation.start_prb_one_based - 1)
    frequency = first + torch.arange(0, 12 * n_prb, 2)
    focc = torch.ones(6 * n_prb, dtype=torch.complex64)
    focc[1::2] = -1
    references = (dmrs, dmrs * focc[:, None])
    transmit_amplitude = (config.dmrs.energy / config.allocation.layers) ** 0.5
    for layer, reference in enumerate(references):
        receive[
            frequency[:, None],
            torch.tensor(config.dmrs.symbols)[None, :] - 1,
            layer,
        ] = transmit_amplitude * reference

    weight = torch.zeros((config.allocation.layers, n_rx, n_sc), dtype=torch.complex64)
    for layer in range(config.allocation.layers):
        weight[layer, layer] = config.allocation.layers**0.5
    signal, error = _dmrs_post_eq_evm_energies(
        config=config,
        receive_grid=receive,
        dmrs_sequence=dmrs,
        weights=(weight,),
        cfo_angle=torch.zeros((1, config.allocation.layers)),
        timing_offset=torch.zeros((1, config.allocation.layers)),
    )
    assert signal.item() > 0
    assert error.item() == pytest.approx(0.0, abs=1e-9)


def test_data_evm_selects_occupied_res_in_transmit_order() -> None:
    config = performance_case_config(7915)
    n_sc = config.carrier.subcarriers
    layers = config.allocation.layers
    references = (
        torch.arange(
            1,
            config.allocation.data_resource_elements * layers + 1,
            dtype=torch.float32,
        )
        .to(torch.complex64)
        .reshape(-1, layers)
    )
    equalized = torch.zeros(
        (n_sc, len(config.receiver_symbols), layers), dtype=torch.complex64
    )
    first = 12 * (config.allocation.start_prb_one_based - 1)
    frequency = first + torch.arange(config.allocation.frequency_elements)
    dmrs_symbols = set(config.dmrs.symbols)
    offset = 0
    for position, symbol in enumerate(config.receiver_symbols):
        if symbol in dmrs_symbols:
            selected = frequency[1::2]
        else:
            selected = frequency
        count = selected.numel()
        equalized[selected, position] = references[offset : offset + count]
        offset += count
    assert offset == references.shape[0]

    signal, error = _data_post_eq_evm_energies(
        config,
        equalized,
        references,
    )
    assert signal.item() > 0
    assert error.item() == pytest.approx(0.0, abs=1e-9)


def test_full_ordinary_catalog_shape_matches_lls() -> None:
    assert len(FULL_ORDINARY_PERFORMANCE_CASES) == 111
    assert Counter(
        performance_case_spec(case).mode for case in FULL_ORDINARY_PERFORMANCE_CASES
    ) == {
        0: 31,
        1: 4,
        2: 6,
        3: 1,
        8: 12,
        9: 7,
        10: 8,
        11: 34,
        12: 8,
    }


def test_symbolic_mode_zero_matches_lls_and_keeps_tc7992_explicit() -> None:
    assert _parse_cases(["full"], mode=0) == list(range(7001, 7031))
    assert _parse_cases(["7992"], mode=0) == [7992]


def test_every_ordinary_catalog_case_resolves_to_a_typed_config() -> None:
    for case in FULL_ORDINARY_PERFORMANCE_CASES:
        assert performance_case_config(case).case_id == case


def test_legacy_slot_channel_is_explicit_and_opt_in() -> None:
    default = performance_case_config(7021)
    legacy = performance_case_config(7021, legacy_slot_channel=True)
    assert not default.channel.legacy_slot_channel
    assert legacy.channel.legacy_slot_channel


def test_every_mmimo_case_resolves_complete_srs_pusch_inventory() -> None:
    assert MMIMO_PERFORMANCE_CASES == tuple(range(7701, 7749))
    assert RUNNABLE_MMIMO_PERFORMANCE_CASES == MMIMO_PERFORMANCE_CASES
    for case in MMIMO_PERFORMANCE_CASES:
        config = mmimo_performance_config(case)
        expected_users = 1 if case <= 7716 else 2 if case <= 7732 else 8
        assert config.user_count == expected_users
        assert len(config.pusch) == expected_users
        assert config.srs.ue_count == expected_users
        assert config.known_channel == bool(case % 2)
        assert config.bfw_per_prg
        assert all(value.channel.output_antennas == 64 for value in config.pusch)
        assert all(value.ul_receive_beamforming_enabled for value in config.pusch)
        assert all(value.prg_size == 2 for value in config.pusch)
        assert all(value.allocation.rb_size == 272 for value in config.pusch)
        assert all(
            value.allocation.symbol_count == (12 if expected_users > 4 else 13)
            for value in config.pusch
        )
        if expected_users > 4:
            assert all(value.dmrs.max_length == 2 for value in config.pusch)
            assert all(value.dmrs.additional_position == 1 for value in config.pusch)
        assert config.srs.pdus[0].start_symbol == (12 if expected_users > 4 else 13)
        assert config.srs.algorithm.legacy_performance_prime_phase


def test_eight_ue_mmimo_srs_uses_two_orthogonal_symbol_groups() -> None:
    config = mmimo_performance_config(7734)
    assert all(value.allocation.symbol_count == 12 for value in config.pusch)
    assert tuple(pdu.start_symbol for pdu in config.srs.pdus) == (
        12,
        12,
        12,
        12,
        13,
        13,
        13,
        13,
    )
    assert tuple(pdu.comb_offset for pdu in config.srs.pdus) == (
        1,
        2,
        3,
        0,
        1,
        2,
        3,
        0,
    )


def test_mmimo_cdl_runtime_state_matches_lls_traversal() -> None:
    single_user = mmimo_performance_config(7704)
    assert single_user.pusch[0].channel.fixture_rng_offset == 69
    assert single_user.pusch[0].channel.ue_antenna_pattern == "isotropic"
    assert single_user.pusch[0].channel.update_rate_type == "perSymbol"
    assert single_user.pusch[0].channel.numerology == 1

    two_user = mmimo_performance_config(7720)
    assert tuple(config.channel.fixture_rng_offset for config in two_user.pusch) == (
        69,
        7429,
    )
    assert all(
        config.channel.ue_antenna_pattern == "isotropic" for config in two_user.pusch
    )

    cdl_b = mmimo_performance_config(7722)
    assert tuple(config.channel.fixture_rng_offset for config in cdl_b.pusch) == (
        69,
        7429,
    )
    assert all(config.channel.profile == "CDL-B" for config in cdl_b.pusch)
    assert all(config.channel.xpr_db == 8.0 for config in cdl_b.pusch)

    cdl_c = mmimo_performance_config(7724)
    assert tuple(config.channel.fixture_rng_offset for config in cdl_c.pusch) == (
        69,
        7749,
    )
    assert all(config.channel.profile == "CDL-C" for config in cdl_c.pusch)
    assert all(config.channel.xpr_db == 7.0 for config in cdl_c.pusch)
    assert _initial_rng_offset(cdl_b) == 14789
    assert _initial_rng_offset(cdl_c) == 15429

    eight_user_cdl_c = mmimo_performance_config(7748)
    assert all(value.channel.profile == "CDL-C" for value in eight_user_cdl_c.pusch)
    assert tuple(
        value.channel.aod_override_degrees for value in eight_user_cdl_c.pusch
    ) == (-52.5, -37.5, -22.5, -7.5, 7.5, 22.5, 37.5, 52.5)
    assert _initial_rng_offset(eight_user_cdl_c) == 61509


def test_ordered_builder_preserves_every_accepted_performance_manifest() -> None:
    manifests = {
        str(case): performance_manifest(case)
        for case in FULL_ORDINARY_PERFORMANCE_CASES
    }
    payload = json.dumps(
        manifests,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()
    assert hashlib.sha256(payload).hexdigest() == (
        "ff017e661ab2ea7c0957670af7c4736c8af45ee070b08d9aa9c7fced7413fcac"
    )
    assert PuschPerformanceConfigBuilder.stages == (
        "base_defaults",
        "performance_cfg_row",
        "frc_profile",
        "case_customization",
        "runtime_inputs",
        "finalize",
    )


def test_performance_runtime_overrides_are_isolated_per_build() -> None:
    baseline = performance_manifest(7001)
    modified = performance_manifest(7001, frame_count=3, snr_offset_db=2.5)
    assert baseline["configuration"]["simulation"]["N_frame"] == 1
    assert baseline["configuration"]["channel"]["SNR"] == -2.8
    assert modified["configuration"]["simulation"]["N_frame"] == 3
    assert modified["configuration"]["channel"]["SNR"] == pytest.approx(-0.3)
    assert performance_manifest(7001) == baseline


def test_performance_rng_boundaries_match_lls_initialization() -> None:
    cdl = performance_case_config(7805).channel
    assert isinstance(cdl, CdlChannelConfig)
    assert cdl.rng_seed == 7801
    assert cdl.payload_rng_offset == 69
    assert cdl.fixture_seed == 7805

    awgn = performance_case_config(7950).channel
    assert isinstance(awgn, AwgnChannelConfig)
    assert (
        awgn.payload_rng_offset == 69 + 2 * awgn.input_antennas * awgn.output_antennas
    )


@pytest.mark.gpu
@pytest.mark.parametrize(("case_id", "path_count"), ((7706, 23), (7708, 24)))
def test_mmimo_cdl_b_c_realizations_are_deterministic(
    case_id: int, path_count: int
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    channel = mmimo_performance_config(case_id).pusch[0].channel
    first = derive_cdl_realization(channel, device="cuda:0", dtype=torch.complex128)
    second = derive_cdl_realization(channel, device="cuda:0", dtype=torch.complex128)

    assert first.path_count == path_count
    assert torch.equal(first.path_filters, second.path_filters)
    assert torch.equal(first.ray_initial, second.ray_initial)
    assert torch.equal(first.ray_doppler_hz, second.ray_doppler_hz)
    assert torch.equal(first.batched_matrix, second.batched_matrix)


def test_tv_generation_offset_uses_lls_absolute_snr_sentinel() -> None:
    assert performance_case_config(7001, snr_offset_db=1000).channel.snr_db == 1000


def test_uci_report_rate_counts_erroneous_messages_not_wrong_bits() -> None:
    bit_errors = [torch.tensor(0), torch.tensor(3), torch.tensor(0)]
    message_count = torch.tensor(3)

    rate = _uci_message_error_rate(
        bit_errors,
        message_count,
        dtype=torch.float64,
    )

    assert sum(int(value) for value in bit_errors) == 3
    assert rate.item() == pytest.approx(1 / 3)


def test_ldpc_normalization_uses_lls_parity_node_table() -> None:
    assert _ldpc_normalization(1, 4) == 0.79
    assert _ldpc_normalization(1, 8) == 0.75
    assert _ldpc_normalization(1, 17) == 0.66
    assert _ldpc_normalization(2, 42) == 0.69


@pytest.mark.gpu
def test_tc7805_two_layer_cdl_matches_oracle(
    assert_matlab_pusch_measurements,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    config = performance_case_config(7805)
    result = PuschPerformancePlan(
        config,
        ExecutionPolicy(device="cuda:0", fidelity="exact", precision="fp64"),
    ).run(None)

    assert result.code_blocks.item() == 160
    assert result.code_block_errors.item() == 11
    assert result.transport_blocks.item() == 20
    assert result.transport_block_errors.item() == 9
    assert_matlab_pusch_measurements(result, config)

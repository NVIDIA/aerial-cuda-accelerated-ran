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

"""PUCCH table, defaults, override, and performance resolver coverage."""

from dataclasses import replace

import pytest
import torch

from aerial_lls.pucch import (
    PucchCarrierConfig,
    PucchPduConfig,
    gentv_case_ids,
    performance_case_ids,
    performance_selection,
    resolve_gentv_case,
    resolve_performance_case,
)
from aerial_lls.pucch.tables import load_pucch_tables
from aerial_lls.pucch.transmitter import PucchPayload, transmit_pucch
from aerial_lls.pucch.workflow import _initial_fronthaul_projection
from aerial_lls.sim import Pucch
from aerial_lls.sim.topology.mapping import scenario_from_pucch_config


def test_shared_beamformed_grid_skips_duplicate_initial_fp16_projection() -> None:
    values = torch.tensor([1.0003 + 0.5003j, -0.3334 + 0.1251j], dtype=torch.complex64)
    shared = _initial_fronthaul_projection(
        values, torch.complex64, ru_entry_fp16_applied=True
    )
    standalone = _initial_fronthaul_projection(
        values, torch.complex64, ru_entry_fp16_applied=False
    )
    assert shared is values
    assert not torch.equal(standalone, values)


def test_carrier_sample_grid_matches_lls_for_all_numerologies() -> None:
    expected = {
        0: (160, 144, (30_720,)),
        1: (352, 288, (61_440, 61_440)),
        2: (416, 288, (61_504, 61_376, 61_504, 61_376)),
        3: (
            544,
            288,
            (61_632, 61_376, 61_376, 61_376, 61_632, 61_376, 61_376, 61_376),
        ),
    }
    for numerology, (long_cp, short_cp, slot_samples) in expected.items():
        carrier = PucchCarrierConfig(
            numerology=numerology,
            grid_resource_blocks=106 if numerology == 0 else 273,
        )
        assert carrier.cp_long == long_cp
        assert carrier.cp_short == short_cp
        assert (
            tuple(carrier.samples_per_slot(slot) for slot in range(2**numerology))
            == slot_samples
        )
        assert sum(slot_samples) == round(carrier.sample_rate_hz * 1e-3)
        for slot in range(2**numerology, 10 * 2**numerology):
            assert (
                carrier.samples_per_slot(slot) == slot_samples[slot % (2**numerology)]
            )


def test_all_544_level1_rows_resolve_without_case_gaps() -> None:
    case_ids = gentv_case_ids()
    assert len(case_ids) == 544
    assert case_ids[0] == 6001
    assert case_ids[-1] == 6807
    configurations = tuple(resolve_gentv_case(case) for case in case_ids)
    assert all(
        config.case_id == case
        for case, config in zip(case_ids, configurations, strict=True)
    )
    assert all(
        config.ue_count == config.source_row.ue_count for config in configurations
    )


def test_pf3_mixed_prb_size_case_matches_matlab() -> None:
    config = resolve_gentv_case(6744)
    assert config.ue_count == 16
    assert tuple(pdu.format_type for pdu in config.pdus) == (3,) * 16
    assert tuple(pdu.prb_start for pdu in config.pdus) == tuple(range(0, 256, 16))


def test_level3_cases_cover_every_format() -> None:
    configs = tuple(resolve_gentv_case(case) for case in (6001, 6101, 6201, 6301))
    assert tuple(config.pdus[0].format_type for config in configs) == (0, 1, 2, 3)


def test_mixed_format_and_large_ue_rows_resolve_per_ue_values() -> None:
    mixed = resolve_gentv_case(6700)
    assert {pdu.format_type for pdu in mixed.pdus} == {0, 1, 2, 3}
    largest = max(
        (resolve_gentv_case(case) for case in gentv_case_ids()),
        key=lambda x: x.ue_count,
    )
    assert largest.ue_count == 126


def test_ordered_single_case_overrides_match_lls() -> None:
    assert resolve_gentv_case(6501).carrier.grid_resource_blocks == 11
    assert resolve_gentv_case(6553).carrier.numerology == 0
    for case in range(6648, 6652):
        config = resolve_gentv_case(case)
        assert config.carrier.grid_resource_blocks == 100
        assert config.pdus[0].bwp_size == 100 - config.pdus[0].bwp_start

    payload = resolve_gentv_case(6239).pdus[0]
    assert (
        payload.sr_bits,
        payload.csi_part1_bits,
        payload.max_code_rate,
    ) == (0, 10, 0)

    case = resolve_gentv_case(6605)
    assert case.channels[0].snr_db == 30.0
    assert case.channels[0].gain == 0.01
    assert case.algorithm.tdi_mode_format3 == 1

    timed = resolve_gentv_case(6179)
    assert timed.time_domain_simulation
    assert timed.channels[0].snr_db == 15.0
    assert timed.channels[0].cfo_hz == 300.0
    assert timed.channels[0].delay_seconds == 8e-7

    bwp = resolve_gentv_case(6723)
    assert bwp.pdus[0].bwp_start == 24
    assert bwp.pdus[0].bwp_size == 273

    requested = resolve_gentv_case(6728).pdus[0]
    assert (requested.rnti, requested.hopping_id) == (46, 274)


def test_compression_payload_and_multi_ue_overrides() -> None:
    assert resolve_gentv_case(6636).bfp_width == 16
    assert resolve_gentv_case(6644).bfp_width == 9
    assert resolve_gentv_case(6652).fixed_point_width == 16
    assert resolve_gentv_case(6741).force_payload == "zeros"
    configured = resolve_gentv_case(6736)
    assert tuple(pdu.rnti for pdu in configured.pdus) == tuple(
        range(1, configured.ue_count + 1)
    )
    second = resolve_gentv_case(6743).pdus[1]
    assert (second.sr_bits, second.csi_part1_bits, second.max_code_rate) == (1, 0, 4)


def test_performance_tables_and_all_mode_selections_resolve() -> None:
    assert len(performance_case_ids()) == 74
    assert len(performance_case_ids("38.141-1")) == 74
    assert len(performance_case_ids("38.141-1.v15.14")) == 54
    suites = (
        (0, 1),
        (0, 2),
        (0, 3),
        (0, 6),
        (0, 7),
        (0, 8),
        (1, 1),
        (1, 2),
        (1, 3),
        (2, 1),
        (2, 3),
        (2, 4),
        (3, 4),
    )
    for format_type, mode in suites:
        for case in performance_selection(format_type, mode):
            resolved = resolve_performance_case(
                case, format_type=format_type, test_mode=mode
            )
            assert resolved.format_type == format_type
            assert resolved.test_mode == mode


def test_ordinary_performance_payload_policy_matches_matlab() -> None:
    suites = (
        (0, 1),
        (0, 2),
        (0, 3),
        (0, 6),
        (0, 7),
        (0, 8),
        (1, 1),
        (1, 2),
        (1, 3),
        (2, 1),
        (2, 3),
        (2, 4),
        (3, 4),
    )
    for format_type, mode in suites:
        for case in performance_selection(format_type, mode):
            resolved = resolve_performance_case(
                case, format_type=format_type, test_mode=mode
            )
            assert resolved.force_payload == "random"


def test_ordinary_performance_pdus_inherit_matlab_scheduling_request_flag() -> None:
    suites = (
        (0, 1),
        (0, 2),
        (0, 3),
        (0, 6),
        (0, 7),
        (0, 8),
        (1, 1),
        (1, 2),
        (1, 3),
        (2, 1),
        (2, 3),
        (2, 4),
        (3, 4),
    )
    for format_type, mode in suites:
        for case in performance_selection(format_type, mode):
            resolved = resolve_performance_case(
                case, format_type=format_type, test_mode=mode
            )
            expected = 1 if format_type in (0, 1) else 0
            assert all(pdu.sr_flag == expected for pdu in resolved.pdus)


def test_gentv_scheduling_request_flags_remain_catalog_driven() -> None:
    """Performance parity must not rewrite independent GenTV/conformance PDUs."""

    assert tuple(pdu.sr_flag for pdu in resolve_gentv_case(6001).pdus) == (0,)


def test_legacy_slot_channel_is_explicit_and_opt_in() -> None:
    default = resolve_performance_case(6001, format_type=0, test_mode=1)
    legacy = resolve_performance_case(
        6001, format_type=0, test_mode=1, legacy_slot_channel=True
    )
    assert not default.legacy_slot_channel
    assert legacy.legacy_slot_channel


def test_performance_noiseless_snr_offset_is_absolute() -> None:
    suites = (
        (0, 1),
        (0, 2),
        (0, 3),
        (0, 6),
        (0, 7),
        (0, 8),
        (1, 1),
        (1, 2),
        (1, 3),
        (2, 1),
        (2, 3),
        (2, 4),
        (3, 4),
    )
    for format_type, mode in suites:
        for case in performance_selection(format_type, mode):
            resolved = resolve_performance_case(
                case,
                format_type=format_type,
                test_mode=mode,
                snr_offset_db=1000,
            )
            assert resolved.channel.snr_db == 1000


def test_level3_performance_case_contract() -> None:
    config = resolve_performance_case(6211, format_type=2, test_mode=4)
    assert config.row.required_snr_db == 0.3
    assert len(config.pdus) == 5
    assert {pdu.ue_index for pdu in config.pdus} == {0}
    assert all(pdu.prb_size == 9 for pdu in config.pdus)
    assert all(pdu.csi_part1_bits == 22 for pdu in config.pdus)


def test_performance_group_hopping_matches_effective_lls_configuration() -> None:
    for case, format_type, mode in (
        (6013, 0, 6),
        (6101, 1, 1),
        (6315, 3, 4),
    ):
        config = resolve_performance_case(case, format_type=format_type, test_mode=mode)
        assert all(pdu.group_hopping == 1 for pdu in config.pdus)

    format2 = resolve_performance_case(6211, format_type=2, test_mode=4)
    assert all(pdu.group_hopping == 0 for pdu in format2.pdus)


def test_typed_scenario_projection_covers_every_resolved_pucch_ue(tmp_path) -> None:
    config = resolve_gentv_case(6700)
    scenario = scenario_from_pucch_config(config)
    assert len(scenario.channels) == config.ue_count
    assert all(isinstance(allocation, Pucch) for allocation in scenario.channels)
    assert tuple(allocation.format_type for allocation in scenario.channels) == (
        tuple(pdu.format_type for pdu in config.pdus)
    )
    assert len(scenario.ues) == config.ue_count
    assert len(scenario.radio_links) == config.ue_count
    assert (
        type(scenario).from_yaml(scenario.to_yaml(tmp_path / "pucch.yaml")) == scenario
    )


@pytest.mark.parametrize("symbols", (4, 5, 13, 14))
@pytest.mark.parametrize("hopping", (0, 1))
@pytest.mark.parametrize("group_hopping", (0, 1))
@pytest.mark.parametrize("bits", ((), (0,), (1,), (0, 0), (0, 1), (1, 0), (1, 1)))
def test_format1_payload_and_resource_order_across_hops(
    symbols,
    hopping,
    group_hopping,
    bits,
) -> None:
    carrier = PucchCarrierConfig(grid_resource_blocks=12, ue_antennas=1)
    pdu = PucchPduConfig(
        ue_index=0,
        format_type=1,
        bwp_size=12,
        prb_start=1,
        second_hop_prb=10,
        start_symbol=14 - symbols,
        symbol_count=symbols,
        frequency_hopping=hopping,
        group_hopping=group_hopping,
        harq_bits=len(bits),
        sr_flag=1,
        positive_sr=1,
    )
    payload = PucchPayload(torch.tensor(bits, dtype=torch.uint8), torch.empty(0))
    tables = load_pucch_tables()
    result = transmit_pucch(
        pdu,
        carrier,
        tables,
        payload,
        slot_index=7,
        device=torch.device("cpu"),
        dtype=torch.complex128,
    )
    expected_data, expected_dmrs = [], []
    for symbol in range(symbols):
        prb = 10 if hopping and symbol >= symbols // 2 else 1
        rows = [
            (frequency, pdu.start_symbol + symbol)
            for frequency in range(12 * prb, 12 * (prb + 1))
        ]
        (expected_data if symbol % 2 else expected_dmrs).extend(rows)
    assert result.data_indices.tolist() == [list(row) for row in expected_data]
    assert result.dmrs_indices.tolist() == [list(row) for row in expected_dmrs]
    assert torch.count_nonzero(result.grid).item() == 12 * symbols

    # Zero HARQ and positive SR share the same phase reference. Changing HARQ
    # rotates only data; DMRS and the ordered resource coordinates stay fixed.
    reference = transmit_pucch(
        replace(pdu, harq_bits=2),
        carrier,
        tables,
        PucchPayload(torch.zeros(2, dtype=torch.uint8), torch.empty(0)),
        slot_index=7,
        device=torch.device("cpu"),
        dtype=torch.complex128,
    )
    real = 1 - 2 * bits[0] if bits else 1
    imag = 1 - 2 * bits[-1] if bits else 1
    rotation = complex(real, imag) / complex(1, 1)
    torch.testing.assert_close(result.data_symbols, reference.data_symbols * rotation)
    torch.testing.assert_close(
        result.dmrs_symbols, reference.dmrs_symbols, rtol=0, atol=0
    )

    unobserved = transmit_pucch(
        pdu,
        carrier,
        tables,
        payload,
        slot_index=7,
        device=torch.device("cpu"),
        dtype=torch.complex128,
        record_resource_elements=False,
    )
    torch.testing.assert_close(unobserved.grid, result.grid, rtol=0, atol=0)
    assert unobserved.data_indices.shape == unobserved.dmrs_indices.shape == (0, 2)

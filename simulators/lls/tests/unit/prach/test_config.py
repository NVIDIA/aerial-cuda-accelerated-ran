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

from __future__ import annotations

import math
from dataclasses import replace

import torch

from aerial_lls.prach import (
    derive_prach_config,
    gentv_case_ids,
    load_prach_tables,
    oran_prach_projection,
    performance_case_ids,
    performance_cfg_row,
    prepare_detector,
    resolve_gentv_case,
    resolve_performance_case,
)


def test_mu1_b4_four_antenna_threshold() -> None:
    config = resolve_performance_case(5003)
    derived = derive_prach_config(config.occasion, config.carrier)
    tables = load_prach_tables()

    assert derived.preamble_format == "B4"
    assert derived.l_ra == 139
    assert config.carrier.numerology == 1
    assert config.carrier.gnb_antennas == 4
    assert (
        prepare_detector(
            occasion=config.occasion,
            derived=derived,
            carrier=config.carrier,
            tables=tables,
            device="cpu",
        ).threshold
        == 9.5
    )

    for antennas, expected in ((2, 12.0), (3, 9.5), (4, 9.5), (5, 9.5), (8, 7.5)):
        carrier = replace(config.carrier, gnb_antennas=antennas)
        assert (
            prepare_detector(
                occasion=config.occasion,
                derived=derived,
                carrier=carrier,
                tables=tables,
                device="cpu",
            ).threshold
            == expected
        )


def test_full_level1_table_and_all_override_branches_resolve() -> None:
    case_ids = gentv_case_ids()
    assert len(case_ids) == 71
    assert len(set(case_ids)) == len(case_ids)
    for case_id in case_ids:
        config = resolve_gentv_case(case_id)
        assert config.case_id == case_id
        assert config.ue_count >= 1
        for occasion in config.occasions:
            derived = derive_prach_config(occasion, config.carrier)
            assert derived.preamble_format in {"0", "1", "B4"}
            assert derived.l_ra in {139, 839}


def test_multi_ue_multi_ro_and_quantization_overrides() -> None:
    assert resolve_gentv_case(5011).ue_count == 2
    assert resolve_gentv_case(5012).ue_count == 4
    assert len(resolve_gentv_case(5013).occasions) == 4
    assert resolve_gentv_case(5013).ue_count == 16
    assert tuple(o.n_ra_start for o in resolve_gentv_case(5024).occasions) == (
        0,
        55,
        80,
        105,
    )
    assert resolve_gentv_case(5018).force_receive_zero
    assert resolve_gentv_case(5019).bfp_width == 16
    assert resolve_gentv_case(5021).bfp_width == 9
    assert resolve_gentv_case(5025).fixed_point_width == 16
    assert len(resolve_gentv_case(5807).occasions) == 8
    assert len(resolve_gentv_case(5807).scheduled_occasions) == 1
    assert resolve_gentv_case(5807).ue_count == 8
    assert len(resolve_gentv_case(5807).occasions) == 8


def test_power_bandwidth_and_performance_tv_customization() -> None:
    assert resolve_gentv_case(5014).channels[0].gain == math.sqrt(10.0)
    assert resolve_gentv_case(5015).channels[0].gain == math.sqrt(0.1)
    assert resolve_gentv_case(5016).channels[0].gain == 0.01
    assert resolve_gentv_case(5017).channels[0].gain == 100.0
    assert resolve_gentv_case(5201).carrier.grid_resource_blocks == 11
    assert resolve_gentv_case(5213).carrier.grid_resource_blocks == 273
    assert resolve_gentv_case(5214).carrier.grid_resource_blocks == 25
    assert resolve_gentv_case(5222).carrier.grid_resource_blocks == 100
    assert resolve_gentv_case(5803).ue_count == 2
    assert resolve_gentv_case(5806).carrier.grid_resource_blocks == 106


def test_dedicated_prach_projection_ignores_regular_grid_fixed_point() -> None:
    config = resolve_gentv_case(5025)
    derived = derive_prach_config(config.occasions[0], config.carrier)
    values = torch.complex(
        torch.linspace(-0.83, 0.91, derived.n_rep * derived.l_ra),
        torch.linspace(0.77, -0.69, derived.n_rep * derived.l_ra),
    ).reshape(1, -1)
    projected, uncompensated = oran_prach_projection(
        values,
        derived,
        bfp_width=config.bfp_width,
        fixed_point_width=config.fixed_point_width,
        force_zero=False,
    )
    donor_projection, donor_uncompensated = oran_prach_projection(
        values,
        derived,
        bfp_width=config.bfp_width,
        fixed_point_width=0,
        force_zero=False,
    )
    assert torch.equal(projected, donor_projection)
    assert torch.equal(uncompensated, donor_uncompensated)


def test_tc5001_resolves_to_pinned_lls_timing() -> None:
    config = resolve_gentv_case(5001)
    derived = derive_prach_config(config.occasions[0], config.carrier)
    assert derived.preamble_format == "B4"
    assert derived.delta_f_ra_hz == 30_000
    assert derived.l_ra == 139
    assert derived.n_u_tc == 786_432
    assert derived.n_cp_ra_tc == 29_952
    assert derived.n_rep == 12
    assert derived.n_cs == 10
    assert derived.selected_slot == 1
    assert derived.k_bar == 2
    assert derived.k == 1
    assert derived.k1 == -1638


def test_full_performance_table_and_channel_branches_resolve() -> None:
    case_ids = performance_case_ids()
    assert case_ids == tuple(range(5001, 5025))
    assert (
        sum(performance_cfg_row(case).channel_type == "AWGN" for case in case_ids) == 12
    )
    assert (
        sum(
            performance_cfg_row(case).channel_type == "TDLC300-100-Low"
            for case in case_ids
        )
        == 12
    )
    for case_id in case_ids:
        config = resolve_performance_case(
            case_id, frames=2, snr_offset_db=1.5, false_detection=True
        )
        derived = derive_prach_config(config.occasion, config.carrier)
        assert config.case_id == case_id
        assert config.frames == 2
        assert config.false_detection
        assert config.channel.snr_db == config.row.required_snr_db + 1.5
        assert config.channel.delay_seconds == (
            0.5 * derived.n_cs / (derived.delta_f_ra_hz * derived.l_ra)
        )
        assert derived.subframe_numbers == tuple(range(10))


def test_performance_noiseless_snr_offset_is_absolute() -> None:
    for case_id in performance_case_ids():
        assert (
            resolve_performance_case(case_id, snr_offset_db=1000).channel.snr_db == 1000
        )

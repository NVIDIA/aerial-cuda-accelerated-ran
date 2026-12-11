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

"""Readable Level-2 PUSCH selection and resolved-case gates."""

from __future__ import annotations

import torch

from aerial_lls.pusch import PuschCaseConfig
from aerial_lls.pusch.gentv_catalog import DAILY_GENTV_CASES, gentv_manifest
from aerial_lls.pusch.transmitter import precoding_matrix
from aerial_lls.pusch.uci import calculate_uci_lengths


def _config(case_id: int) -> PuschCaseConfig:
    return PuschCaseConfig.from_semantic_manifest(gentv_manifest(case_id))


def test_level2_selection_is_the_readable_daily_inventory() -> None:
    assert len(DAILY_GENTV_CASES) == 55
    assert len(set(DAILY_GENTV_CASES)) == 55
    assert {7201, 7220, 7258, 7301, 7315, 7332, 7358, 7868} <= {
        int(case_id) for case_id in DAILY_GENTV_CASES
    }
    assert all(
        gentv_manifest(case_id) == gentv_manifest(case_id)
        for case_id in DAILY_GENTV_CASES
    )


def test_first_level2_batch_resolves_post_builder_lls_values() -> None:
    expected = {
        7018: (1, 6, 0, 6),
        7040: (1, 4, 0, 6),
        7087: (273, 6, 0, 6),
        7123: (273, 8, 0, 8),
        7258: (60, 4, 1, 8),
        7251: (273, 10, 0, 8),
        7273: (270, 10, 0, 6),
        7295: (270, 7, 0, 6),
        7301: (1, 4, 0, 6),
        7315: (273, 10, 0, 8),
        7332: (5, 12, 0, 8),
        7341: (273, 16, 0, 8),
        7346: (247, 68, 0, 6),
        7354: (8, 14, 0, 6),
        7358: (270, 10, 0, 8),
        7365: (273, 4, 0, 6),
        7373: (273, 16, 0, 8),
        7401: (8, 6, 0, 6),
        7420: (273, 10, 0, 8),
        7427: (273, 8, 0, 8),
        7433: (4, 10, 0, 8),
        7445: (273, 12, 0, 8),
        7476: (273, 10, 0, 8),
        7486: (273, 12, 0, 8),
        7601: (11, 10, 0, 8),
        7614: (25, 10, 0, 8),
        7702: (273, 10, 0, 8),
        7800: (42, 10, 0, 8),
        7816: (273, 16, 0, 8),
        7898: (8, 8, 0, 8),
        7901: (8, 4, 0, 6),
        7910: (273, 6, 0, 6),
        7950: (273, 10, 0, 8),
    }
    for case_id, values in expected.items():
        config = _config(case_id)
        rb_size, reserved_harq, mapping_type, max_qm = values
        assert config.allocation.rb_size == rb_size
        assert calculate_uci_lengths(config)[1] == reserved_harq
        assert config.dmrs.mapping_type == mapping_type
        assert config.max_modulation_order == max_qm


def test_quantized_input_cases_resolve_lls_fronthaul_projection() -> None:
    bfp = _config(7341)
    fixed = _config(7373)
    assert (bfp.bfp_for_cuphy, bfp.fixed_point_for_cuphy) == (16, 0)
    assert (fixed.bfp_for_cuphy, fixed.fixed_point_for_cuphy) == (14, 16)


def test_tc7401_resolves_lls_time_domain_cfo_channel() -> None:
    config = _config(7401)
    assert config.channel.time_domain
    assert config.channel.cfo_hz == 500
    assert config.channel.delay_seconds == 0
    assert config.channel.sample_period_seconds == 1 / 122_880_000


def test_tc7433_resolves_lls_tdl_and_subslot_covariance_controls() -> None:
    config = _config(7433)
    assert config.channel.profile == "TDLC300-100-Low"
    assert config.channel.ul_phase_rng_offset == 69
    assert config.channel.dl_phase_rng_offset == 9285
    assert config.channel.payload_rng_offset == 18501
    assert config.receiver.covariance_shrinkage_method == 1
    assert config.receiver.covariance_frequency_average_enabled
    assert config.receiver.covariance_frequency_window == 3
    assert config.receiver.covariance_frequency_threshold_db == 3
    assert config.receiver.subslot_processing_option == 2


def test_tc7486_resolves_lls_legacy_tdl_a_estimator() -> None:
    config = _config(7486)
    assert config.channel.profile == "TDLA30-10-Low"
    assert config.channel.time_domain
    assert config.receiver.channel_estimator == 0
    assert config.receiver.tdi_mode == 1


def test_tc7251_resolves_lls_codebook_precoding_matrix() -> None:
    config = _config(7251)
    matrix = precoding_matrix(config, torch.device("cpu"))
    assert config.precoding_matrix_index == 4
    assert matrix is not None
    assert matrix.shape == (4, 1)
    assert torch.equal(
        matrix[:, 0],
        torch.tensor(
            [0.5 + 0j, 0 + 0.5j, 0 + 0.5j, -0.5 + 0j],
            dtype=torch.complex128,
        ),
    )


def test_tc7253_resolves_lls_three_layer_complex_precoding_matrix() -> None:
    config = PuschCaseConfig.from_semantic_manifest(gentv_manifest(7253))
    matrix = precoding_matrix(config, torch.device("cpu"))
    assert config.precoding_matrix_index == 10
    assert matrix is not None
    assert torch.equal(
        matrix,
        torch.tensor(
            [
                [0.28857421875 + 0j, 0.28857421875 + 0j, 0.28857421875 + 0j],
                [-0.28857421875 + 0j, 0.28857421875 + 0j, -0.28857421875 + 0j],
                [0 + 0.28857421875j, 0 + 0.28857421875j, 0 - 0.28857421875j],
                [0 - 0.28857421875j, 0 + 0.28857421875j, 0 + 0.28857421875j],
            ],
            dtype=torch.complex128,
        ),
    )


def test_tc7254_resolves_lls_four_layer_complex_precoding_matrix() -> None:
    config = PuschCaseConfig.from_semantic_manifest(gentv_manifest(7254))
    matrix = precoding_matrix(config, torch.device("cpu"))
    assert config.precoding_matrix_index == 12
    assert matrix is not None
    assert torch.equal(
        matrix,
        torch.tensor(
            [
                [0.25 + 0j, 0.25 + 0j, 0.25 + 0j, 0.25 + 0j],
                [0.25 + 0j, -0.25 + 0j, 0.25 + 0j, -0.25 + 0j],
                [0 + 0.25j, 0 + 0.25j, 0 - 0.25j, 0 - 0.25j],
                [0 + 0.25j, 0 - 0.25j, 0 - 0.25j, 0 + 0.25j],
            ],
            dtype=torch.complex128,
        ),
    )


def test_tc7296_resolves_lls_non_table2_lbrm_modulation_ceiling() -> None:
    config = PuschCaseConfig.from_semantic_manifest(gentv_manifest(7296))
    assert config.max_modulation_order == 6


def test_tc7321_resolves_lls_lbrm_reference_length() -> None:
    config = PuschCaseConfig.from_semantic_manifest(gentv_manifest(7321))
    assert config.coding.lbrm_enabled
    assert config.coding.nref == 17915


def test_tc7325_resolves_lls_two_transmission_harq_policy() -> None:
    config = PuschCaseConfig.from_semantic_manifest(gentv_manifest(7325))
    assert config.harq.enabled
    assert config.harq.minimum_transmissions == 1
    assert config.harq.maximum_transmissions == 2
    assert config.harq.redundancy_versions == (0, 2, 3, 1)


def test_tc7326_preserves_explicit_flat_awgn_time_domain_transport() -> None:
    config = PuschCaseConfig.from_semantic_manifest(gentv_manifest(7326))
    assert config.channel.time_domain

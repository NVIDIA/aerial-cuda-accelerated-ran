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

"""LLS PUSCH FAPI measurement quantization."""

from __future__ import annotations

import hashlib

import torch

from aerial_lls.artifacts.pusch import (
    _artifact_dmrs_positions,
    _low_papr_parameters,
    _quantize_post_eq_sinr,
    _quantize_sinr,
)
from aerial_lls.common.reference_signals import generate_transform_precoding_dmrs
from aerial_lls.pusch import PuschCaseConfig
from aerial_lls.pusch.gentv_catalog import gentv_manifest
from aerial_lls.regression.applications.gentv.testCompGenTV_pusch import _case_configs


def test_post_eq_sinr_upper_half_step_guard_matches_lls() -> None:
    config = PuschCaseConfig.from_semantic_manifest(gentv_manifest(7272))
    assert _quantize_post_eq_sinr(36.509018, config) == 18254


def test_post_eq_sinr_regular_value_retains_matlab_rounding() -> None:
    config = PuschCaseConfig.from_semantic_manifest(gentv_manifest(7272))
    assert _quantize_post_eq_sinr(36.5102, config) == 18255


def test_tc7322_raw_sinr_half_step_guard_matches_lls() -> None:
    config = PuschCaseConfig.from_semantic_manifest(gentv_manifest(7322))
    assert _quantize_sinr(46.390995, config) == 23196


def test_artifact_dmrs_depth_uses_materialized_occasions() -> None:
    zero_start = PuschCaseConfig.from_semantic_manifest(gentv_manifest(7260))
    nonzero_start = PuschCaseConfig.from_semantic_manifest(gentv_manifest(7281))
    assert _artifact_dmrs_positions(zero_start) == 2
    assert _artifact_dmrs_positions(nonzero_start) == 2


def test_multi_pdu_single_symbol_dmrs_override_exposes_full_depth() -> None:
    configs = _case_configs(gentv_manifest(7933))

    assert _artifact_dmrs_positions(configs[0]) == 2
    assert _artifact_dmrs_positions(configs[-1]) == 3


def test_group_hopping_serializes_first_lls_low_papr_value() -> None:
    config = PuschCaseConfig.from_semantic_manifest(gentv_manifest(7292))
    assert _low_papr_parameters(config, device=torch.device("cpu")) == (13, 0)


def test_fronthaul_and_gain_controls_resolve_from_lls_manifest() -> None:
    bfp9 = PuschCaseConfig.from_semantic_manifest(gentv_manifest(7343))
    gain40 = PuschCaseConfig.from_semantic_manifest(gentv_manifest(7350))
    max_er = PuschCaseConfig.from_semantic_manifest(gentv_manifest(7353))

    assert bfp9.bfp_for_cuphy == 9
    assert gain40.ul_gain_calibration == 40.0
    assert max_er.oran_maximum_resource_elements == 1272
    assert max_er.maximum_uplink_amplitude == 32767.0


def test_five_prb_transform_dmrs_matches_lls_mzc30_sequence() -> None:
    dmrs, groups, sequences = generate_transform_precoding_dmrs(
        slot_number=0,
        frame_slots=20,
        symbols_per_slot=14,
        rb_size=5,
        symbols=(3,),
        pusch_identity=129,
        group_or_sequence_hopping=0,
        device=torch.device("cpu"),
        dtype=torch.complex128,
    )
    assert groups.tolist() == [9]
    assert sequences.tolist() == [0]
    assert hashlib.sha256(dmrs[:, 0].numpy().tobytes()).hexdigest() == (
        "6065c5b1d475833d7013267153cac8620faffbd652f58f204b4244bf4e518f67"
    )

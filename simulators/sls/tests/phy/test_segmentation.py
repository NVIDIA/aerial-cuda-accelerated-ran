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

import hashlib
import json

import pytest

from aerial_sls import RuntimeContext
from aerial_sls.phy.parameters import build_phy_params
from aerial_sls.phy.segmentation import (
    LdpcSegmentation,
    segment_transport_block,
    select_base_graph,
    transport_block_size,
)


def test_small_bg2_matches_provider_vector() -> None:
    assert segment_transport_block(528, 120 / 1024) == LdpcSegmentation(
        tbs_bits=528,
        base_graph=2,
        tb_crc_bits=16,
        num_code_blocks=1,
        code_block_crc_bits=0,
        segmented_bits=544,
        cbs_bits=544,
        lifting_size=72,
        lifted_code_block_bits=720,
        filler_bits_per_block=176,
    )


def test_large_segmented_bg1_matches_provider_vector() -> None:
    result = segment_transport_block(540776, 948 / 1024)

    assert result.base_graph == 1
    assert result.tb_crc_bits == 24
    assert result.num_code_blocks == 65
    assert result.code_block_crc_bits == 24
    assert result.segmented_bits == 542360
    assert result.cbs_bits == 8344
    assert result.lifting_size == 384
    assert result.lifted_code_block_bits == 8448
    assert result.filler_bits_per_block == 104


def test_all_prb_boundary_matches_cuphy_provider_vectors() -> None:
    assert segment_transport_block(3824, 120 / 1024).cbs_bits == 3840
    assert segment_transport_block(3848, 120 / 1024) == LdpcSegmentation(
        tbs_bits=3848,
        base_graph=2,
        tb_crc_bits=24,
        num_code_blocks=2,
        code_block_crc_bits=24,
        segmented_bits=3920,
        cbs_bits=1960,
        lifting_size=208,
        lifted_code_block_bits=2080,
        filler_bits_per_block=120,
    )


@pytest.mark.parametrize(
    ("tbs_bits", "target_code_rate", "expected"),
    [
        (292, 0.9, 2),
        (293, 0.9, 1),
        (9000, 0.25, 2),
        (3824, 0.67, 2),
        (3825, 0.67, 1),
    ],
)
def test_base_graph_thresholds_are_inclusive(
    tbs_bits: int, target_code_rate: float, expected: int
) -> None:
    assert select_base_graph(tbs_bits, target_code_rate) == expected


@pytest.mark.parametrize(
    ("tbs_bits", "target_code_rate", "expected_blocks"),
    [
        (8424, 0.9, 1),
        (8425, 0.9, 2),
        (3816, 0.2, 1),
        (3825, 0.2, 2),
    ],
)
def test_segmentation_uses_crc_adjusted_base_graph_limits(
    tbs_bits: int, target_code_rate: float, expected_blocks: int
) -> None:
    assert segment_transport_block(tbs_bits, target_code_rate).num_code_blocks == expected_blocks


@pytest.mark.parametrize(
    ("tbs_bits", "expected_zc", "expected_filler"),
    [
        (176, 32, 128),
        (177, 26, 67),
        (544, 72, 160),
        (545, 64, 79),
        (624, 72, 80),
        (625, 72, 79),
    ],
)
def test_bg2_kb_thresholds_select_the_smallest_lifting_size(
    tbs_bits: int, expected_zc: int, expected_filler: int
) -> None:
    result = segment_transport_block(tbs_bits, 0.2)
    assert result.lifting_size == expected_zc
    assert result.filler_bits_per_block == expected_filler


@pytest.mark.parametrize(
    ("n_info_bits", "target_code_rate", "expected"),
    [
        (532.5, 120 / 1024, 528),
        (3824.1, 120 / 1024, 3848),
        (538464.0, 948 / 1024, 540776),
    ],
)
def test_transport_block_size_matches_provider_inputs(
    n_info_bits: float, target_code_rate: float, expected: int
) -> None:
    assert transport_block_size(n_info_bits, target_code_rate) == expected


def test_cuphy_256_rb_parameter_tensors_match_campaign_derivation() -> None:
    params = build_phy_params(max_rbs_scheduled=256, runtime=RuntimeContext(device="cpu"))
    expected = {
        "tbs": "ac67b8386849c128fb1c8fa792d5d2e8d38df9e4af942c46b6ad9d1faf6de967",
        "base_graph": "8797e0903e465e10922260f8fdf934e98d21f8895df25b7e4dc6af34853c075e",
        "code_block_count": "16d8fc0f61fd9f256d46b0c6c8dab0f0791808525a8c29df360c2c62bfbf6d9a",
    }

    for name, digest in expected.items():
        payload = json.dumps(getattr(params, name).tolist(), separators=(",", ":")).encode()
        assert hashlib.sha256(payload).hexdigest() == digest

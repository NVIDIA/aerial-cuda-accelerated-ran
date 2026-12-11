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

"""TC7501 UCI-on-PUSCH configuration, GPU, and LLS artifact gates."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from aerial_lls.artifacts.pusch import _structured_complex, _structured_complex_fp16
from aerial_lls.pusch import PuschCaseConfig, PuschCasePlan
from aerial_lls.pusch.uci import calculate_uci_lengths
from aerial_lls.runtime import ExecutionPolicy

CASE_MANIFESTS = Path(__file__).parent / "fixtures" / "case_manifests"


def _config() -> PuschCaseConfig:
    manifest = json.loads(
        (CASE_MANIFESTS / "tc7501_semantic_manifest.json").read_text()
    )
    return PuschCaseConfig.from_semantic_manifest(manifest)


def _sha256(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def test_tc7501_resolves_lls_uci_configuration() -> None:
    config = _config()
    assert config.case_id == 7501
    assert config.pdu_bitmap == 3
    assert config.harq_ack_bit_length == 10
    assert config.beta_offset_harq_ack == 11
    assert config.receiver.pusch_sinr_selector == 2
    assert config.coding.transport_block_size == 16136
    assert config.coding.rate_matched_bits == 85176
    assert calculate_uci_lengths(config) == (968, 0, 84208)


@pytest.mark.gpu
def test_tc7501_gpu_matches_frozen_lls_tx_channel_rx_boundaries() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    result = PuschCasePlan(
        _config(),
        ExecutionPolicy(device="cuda:0", fidelity="exact", precision="fp64"),
    ).run(None)

    payload = result.payload.detach().cpu().numpy().astype("<u4").reshape(1, -1)
    tx_grid = _structured_complex(
        result.transmit.resource_grid.detach().cpu().numpy().transpose(2, 1, 0)
    )
    data_rx = _structured_complex_fp16(
        result.receiver.receive_grid.detach().cpu().numpy().transpose(2, 1, 0)
    )
    assert _sha256(payload) == (
        "ce6623abdf48ad45a1b5b60b8fcfbbc10602be5fc1f000c2e72fa07e43ac7c88"
    )
    assert _sha256(tx_grid) == (
        "4b163c1a7233fc72d2dce18846dc4dba2d99bc32bda88b0196132bde6f820636"
    )
    assert _sha256(data_rx) == (
        "ac63d50df6dd0663eba90fdb990b2d3847eabea5391ad601a6cd5e055ff4253d"
    )
    assert torch.equal(result.receiver.decoded_transport_block, result.payload)
    assert result.receiver.trace["decoded_harq_payload"].tolist() == [
        0,
        1,
        1,
        1,
        1,
        0,
        1,
        1,
        0,
        0,
    ]
    assert int(result.receiver.transport_block_error) == 0
    assert {
        tensor.device.type
        for tensor in (
            result.payload,
            result.transmit.resource_grid,
            result.receiver.receive_grid,
            result.receiver.decoded_transport_block,
            result.receiver.trace["decoded_harq_payload"],
        )
    } == {"cuda"}

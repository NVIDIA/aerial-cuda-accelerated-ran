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

"""TC7868 four-layer static/dynamic-beamforming migration gates."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from aerial_lls.artifacts.pusch import _structured_complex, _structured_complex_fp16
from aerial_lls.pusch import PuschCaseConfig, PuschCasePlan
from aerial_lls.runtime import ExecutionPolicy

CASE_MANIFESTS = Path(__file__).parent / "fixtures" / "case_manifests"


def _config() -> PuschCaseConfig:
    manifest = json.loads(
        (CASE_MANIFESTS / "tc7868_semantic_manifest.json").read_text()
    )
    return PuschCaseConfig.from_semantic_manifest(manifest)


def _sha256(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def test_tc7868_resolves_lls_mimo_beamforming_configuration() -> None:
    config = _config()
    assert config.case_id == 7868
    assert config.allocation.layers == 4
    assert config.channel.output_antennas == 8
    assert config.dmrs.symbols == (3, 4)
    assert config.dmrs.max_length == 2
    assert config.dmrs.additional_position == 0
    assert config.coding.modulation_order == 6
    assert config.coding.transport_block_size == 417976
    assert config.coding.code_blocks == 50
    assert config.coding.rate_matched_bits == 471744
    assert config.static_dynamic_beamforming_enabled
    assert config.dynamic_beamforming_enabled
    assert config.digital_beamforming_interfaces == 8
    assert config.beam_indices == tuple(range(1, 9))


@pytest.mark.gpu
def test_tc7868_gpu_matches_frozen_lls_tx_channel_rx_boundaries() -> None:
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
        "bc12d00454a92243ac941e2196a4b4137c2e0c80e9f877db45121d38c258a80d"
    )
    assert _sha256(tx_grid) == (
        "ddef72873a5a04bcd3d63a72c6cb3c6e9b7e162e8cdf4c17a8720e2132a555c5"
    )
    assert _sha256(data_rx) == (
        "a8657247bfbceaffe8dee8dc5639d8ace49d2bcdaa036f1ced2c80ffa0353afa"
    )
    assert torch.equal(result.receiver.decoded_transport_block, result.payload)
    assert int(result.receiver.transport_block_error) == 0
    assert result.receiver.channel_estimate.estimate.shape == (8, 4, 3276)
    assert result.receiver.equalizer.weights.shape == (1, 4, 8, 3276)
    assert result.receiver.soft_demapper.grid.shape == (8, 4, 3276, 6)
    assert {
        tensor.device.type
        for tensor in (
            result.payload,
            result.transmit.resource_grid,
            result.clean_receive_grid,
            result.receiver.receive_grid,
            result.receiver.decoded_transport_block,
        )
    } == {"cuda"}

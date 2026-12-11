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

"""Complete TC7201 GPU workflow tests."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from aerial_lls.pusch import PuschCaseConfig, PuschCasePlan
from aerial_lls.pusch.receiver import receive_pusch
from aerial_lls.runtime import ExecutionPolicy
from tests._paths import PROJECT_ROOT

ROOT = PROJECT_ROOT


@pytest.mark.gpu
def test_tc7201_gpu_workflow_matches_data_rx_and_decodes() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    config = PuschCaseConfig.from_semantic_manifest(
        json.loads(
            (
                ROOT / "tests/fixtures/tc7201/tc7201_lls_semantic_manifest.json"
            ).read_text()
        )
    )
    plan = PuschCasePlan(
        config,
        ExecutionPolicy(device="cuda", fidelity="exact", precision="fp64"),
    )
    result = plan.run(None)
    with np.load(ROOT / "tests/fixtures/tc7201/tc7201_lls_rx_trace.npz") as oracle:
        expected = torch.from_numpy(oracle["DataRx"].transpose(2, 1, 0).copy()).to(
            result.receiver.receive_grid.device
        )
    assert torch.equal(result.receiver.receive_grid, expected)
    assert torch.equal(result.receiver.decoded_transport_block, result.payload)
    assert int(result.receiver.transport_block_error) == 0
    expected_offset = (
        config.coding.transport_block_size
        + 2
        * config.carrier.subcarriers
        * config.carrier.symbols_per_slot
        * config.channel.output_antennas
        + 2 * np.prod(PuschCasePlan.PRACH_SHAPE)
    )
    assert int(result.rng_final_offset) == expected_offset
    tensors = [
        result.payload,
        result.channel_matrix,
        result.clean_receive_grid,
        result.channel_noise,
        result.raw_receive_grid,
        result.raw_prach_grid,
        result.rng_final_offset,
        *result.receiver.trace.values(),
    ]
    assert {value.device.type for value in tensors} == {"cuda"}


@pytest.mark.gpu
def test_tc7201_code_block_boundary_stops_before_tb_reassembly() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    config = PuschCaseConfig.from_semantic_manifest(
        json.loads(
            (
                ROOT / "tests/fixtures/tc7201/tc7201_lls_semantic_manifest.json"
            ).read_text()
        )
    )
    plan = PuschCasePlan(
        config,
        ExecutionPolicy(device="cuda", fidelity="exact", precision="fp64"),
    )
    full = plan.run(None)
    blocks = receive_pusch(
        config=config,
        raw_receive_grid=full.raw_receive_grid,
        dmrs_sequence=full.transmit.trace["dmrs_sequence"],
        channel_estimators=plan._channel_estimators,
        uci_route=plan._uci_route,
        ldpc_decoder=plan._ldpc_decoder,
        output_boundary="cb",
    )
    assert torch.equal(
        blocks.trace["decoded_code_blocks"],
        full.receiver.trace["decoded_code_blocks"],
    )
    assert blocks.decoded_transport_block.numel() == 0
    assert blocks.trace["decoded_transport_with_crc"].numel() == 0

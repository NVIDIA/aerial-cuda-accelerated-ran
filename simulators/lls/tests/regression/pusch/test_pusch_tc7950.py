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

"""TC7950-TC7956 forced/overflow receive negative-TV oracle gates."""

from __future__ import annotations

import hashlib

import pytest
import torch

from aerial_lls.artifacts.pusch import _structured_complex_fp16
from aerial_lls.pusch import PuschCaseConfig, PuschCasePlan
from aerial_lls.pusch.gentv_catalog import gentv_manifest
from aerial_lls.runtime import ExecutionPolicy

DATA_RX_SHA256 = {
    7950: "5945d9d18927de056f5ea3ded28dee88145cc0b0a56bc67260d52cd407d7c511",
    7951: "89ed245714dcf024da6e689b7ce173cecdbfa1bdfd3c5ac0b72834bd7e687096",
    7952: "9f32beed175b8f6593e16e9731dbee52db9fb866e67a79fee2200829a6507480",
    7953: "a0eac97d2c4228ec96e088d3f7023415489115c540d5f05f3a033e3e8a1fa145",
}


def _config(case_id: int = 7950) -> PuschCaseConfig:
    return PuschCaseConfig.from_semantic_manifest(gentv_manifest(case_id))


def test_tc7950_resolves_lls_negative_tv_configuration() -> None:
    config = _config()
    assert config.force_receive_value == 1
    assert config.channel.output_antennas == 4
    assert config.allocation.rb_size == 273
    assert config.allocation.layers == 1


def test_tc7951_tc7956_resolve_lls_receive_boundaries() -> None:
    configs = [_config(case_id) for case_id in range(7951, 7957)]

    assert [config.force_receive_value for config in configs] == [2, 3, 4, 0, 0, 0]
    assert [config.channel.snr_db for config in configs] == [
        40.0,
        40.0,
        40.0,
        1000.0,
        40.0,
        40.0,
    ]
    assert [config.channel.gain for config in configs] == [
        1.0,
        1.0,
        1.0,
        1.0,
        10000.0,
        0.0,
    ]


@pytest.mark.gpu
def test_tc7950_matches_lls_forced_receive_oracle() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    result = PuschCasePlan(
        _config(),
        ExecutionPolicy(device="cuda:0", fidelity="exact", precision="fp64"),
    ).run(None)

    expected = torch.full_like(result.raw_receive_grid, 65504.0 + 65504.0j)
    assert torch.equal(result.raw_receive_grid, expected)
    assert torch.equal(result.receiver.receive_grid, expected)
    assert bool(result.receiver.transport_block_error)
    digest = hashlib.sha256(
        _structured_complex_fp16(
            result.receiver.receive_grid.detach().cpu().numpy().transpose(2, 1, 0)
        ).tobytes()
    ).hexdigest()
    assert digest == DATA_RX_SHA256[7950]


@pytest.mark.gpu
@pytest.mark.parametrize("case_id", [7951, 7952, 7953])
def test_randomized_force_receive_modes_match_lls_oracles(
    case_id: int,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    result = PuschCasePlan(
        _config(case_id),
        ExecutionPolicy(device="cuda:0", fidelity="exact", precision="fp64"),
    ).run(None)

    assert bool(result.receiver.transport_block_error)
    digest = hashlib.sha256(
        _structured_complex_fp16(
            result.receiver.receive_grid.detach().cpu().numpy().transpose(2, 1, 0)
        ).tobytes()
    ).hexdigest()
    assert digest == DATA_RX_SHA256[case_id]

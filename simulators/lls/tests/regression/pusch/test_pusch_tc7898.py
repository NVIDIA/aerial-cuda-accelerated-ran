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

"""TC7898 seven-transmission mMIMO HARQ oracle gates."""

from __future__ import annotations

import hashlib

import pytest
import torch

from aerial_lls.artifacts.pusch import _structured_complex_fp16
from aerial_lls.pusch import PuschCaseConfig, PuschHarqPlan
from aerial_lls.pusch.gentv_catalog import gentv_manifest
from aerial_lls.runtime import ExecutionPolicy

PHYSICAL_DATA_RX_SHA256 = (
    "19bc6e4083d7dda427a44d844219c2eac727f09e77bde8fdd663eb3495437435",
    "65c9d814d258e033c005b6f9a0982db652d3078fb23c1f0cb95df22586621c2c",
    "732ec182201b154701955f98969362facff459def0b1a600b5594e36e0143fc3",
    "76d66254e07d9bee89c310e1055a747e8026d112c1537c34987aeda93118ef57",
    "ceb6a9a414dfc9bcb33e760c4e4d5883d89c19f61f6e8fb46392743c184053dc",
    "89ab1b9759bfd54afd2adf67d42bf118961d5984d49e0b5ab93430c9afa2eb64",
    "f2fb9bb97a152a6e4e394f68cdb9e7dc0fa3a3097d1d9479dee57832b42c1285",
)


def _config() -> PuschCaseConfig:
    return PuschCaseConfig.from_semantic_manifest(gentv_manifest(7898))


def test_tc7898_resolves_lls_mimo_harq_configuration() -> None:
    config = _config()
    assert config.channel.rng_seed == 0
    assert config.channel.matrix_rng_seed == 7898
    assert config.channel.output_antennas == 16
    assert config.carrier.srs_receive_antennas == 64
    assert config.carrier.fronthaul_uplink_ports == 16
    assert config.allocation.layers == 2
    assert config.digital_beamforming_interfaces == 0
    assert config.static_dynamic_beamforming_enabled
    assert config.harq.enabled
    assert config.harq.minimum_transmissions == 1
    assert config.harq.maximum_transmissions == 7


@pytest.mark.gpu
def test_tc7898_matches_lls_seven_transmission_oracle() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    result = PuschHarqPlan(
        _config(),
        ExecutionPolicy(device="cuda:0", fidelity="exact", precision="fp64"),
        redundancy_versions=(0, 2, 3, 1, 0, 2, 3),
        new_data_indicators=(1, 0, 0, 0, 0, 0, 0),
    ).run(None)

    assert result.redundancy_versions == (0, 2, 3, 1, 0, 2, 3)
    assert result.new_data_indicators == (1, 0, 0, 0, 0, 0, 0)
    assert len(result.slots) == 7
    assert all(slot.physical_receive_grid is not None for slot in result.slots)
    assert all(slot.raw_receive_grid.shape[-1] == 16 for slot in result.slots)
    assert all(slot.receiver.receive_grid.shape[-1] == 2 for slot in result.slots)

    hashes = tuple(
        hashlib.sha256(
            _structured_complex_fp16(
                slot.physical_receive_grid.detach().cpu().numpy().transpose(2, 1, 0)
            ).tobytes()
        ).hexdigest()
        for slot in result.slots
        if slot.physical_receive_grid is not None
    )
    assert hashes == PHYSICAL_DATA_RX_SHA256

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

"""TC7354 two-transmission negative HARQ oracle gates."""

from __future__ import annotations

import hashlib

import pytest
import torch

from aerial_lls.artifacts.pusch import _structured_complex_fp16
from aerial_lls.pusch import PuschCaseConfig, PuschHarqPlan
from aerial_lls.pusch.gentv_catalog import gentv_manifest
from aerial_lls.regression.applications.gentv.testCompGenTV_pusch import (
    _harq_transmission_configs,
)
from aerial_lls.runtime import ExecutionPolicy

DATA_RX_SHA256 = (
    "3b88f60d53f0189b0df3f3182d6d94cf3537df47b4dee407ea619a921d167519",
    "8b6c1d3964839881fe9b3da3cca46439a117cc5f2a5689898e5ea29af00eb704",
)


def _config() -> PuschCaseConfig:
    return PuschCaseConfig.from_semantic_manifest(gentv_manifest(7354))


def test_tc7354_resolves_lls_harq_configuration() -> None:
    config = _config()
    assert config.coding.transport_block_size == 272
    assert config.coding.transport_crc == "16"
    assert config.coding.base_graph == 2
    assert config.allocation.rb_size == 8
    assert config.channel.snr_db == -8
    assert config.harq.enabled
    assert config.harq.minimum_transmissions == 1
    assert config.harq.maximum_transmissions == 2


def test_tc7356_and_tc7357_resolve_adaptive_retransmissions() -> None:
    expected = {
        7356: ((0, 8, 2, 120.0, 272), (29, 6, 2, 120.0, 272)),
        7357: ((28, 8, 6, 948.0, 6400), (31, 10, 6, 948.0, 6400)),
    }
    for case_id, wanted in expected.items():
        configs = _harq_transmission_configs(case_id, gentv_manifest(case_id), (0, 2))
        assert configs is not None
        resolved = tuple(
            (
                config.coding.mcs_index,
                config.allocation.rb_size,
                config.coding.modulation_order,
                config.coding.target_code_rate,
                config.coding.transport_block_size,
            )
            for config in configs
        )
        assert resolved == wanted


@pytest.mark.gpu
def test_tc7354_matches_lls_two_transmission_oracle() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    result = PuschHarqPlan(
        _config(),
        ExecutionPolicy(device="cuda:0", fidelity="exact", precision="fp64"),
        redundancy_versions=(0, 2),
        new_data_indicators=(1, 0),
    ).run(None)

    assert [int(slot.receiver.transport_block_error) for slot in result.slots] == [1, 0]
    assert [int(slot.rng_final_offset) for slot in result.slots] == [245760, 245760]
    assert result.detected
    hashes = tuple(
        hashlib.sha256(
            _structured_complex_fp16(
                slot.receiver.receive_grid.detach().cpu().numpy().transpose(2, 1, 0)
            ).tobytes()
        ).hexdigest()
        for slot in result.slots
    )
    assert hashes == DATA_RX_SHA256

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

"""TC7910 adaptive four-transmission HARQ oracle gates."""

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
    "9181e7d2793c794f5b358aa184d62ac64b341db6e19a0cac3f215d7b87688a6a",
    "d7f85bb94c03b59da5cda469ce15ab641b6d894839b894ffe5f852046819f06a",
    "d3884f6f99fe8064fc3e82890db404518fa1185b911bdc1ba408edd9cebea1b7",
    "f472d0ebe238d95093b56c6600a1ec9e246d6fd46e5b147929b57c5c2e9da54d",
)


def _manifest() -> dict[str, object]:
    return gentv_manifest(7910)


def test_tc7910_resolves_lls_adaptive_harq_configuration() -> None:
    config = PuschCaseConfig.from_semantic_manifest(_manifest())
    assert config.harq.enabled
    assert config.harq.minimum_transmissions == 1
    assert config.harq.maximum_transmissions == 4
    configs = _harq_transmission_configs(7910, _manifest(), (0, 2, 3, 1))
    assert configs is not None
    assert [value.allocation.rb_size for value in configs] == [273, 105, 270, 50]
    assert [value.coding.mcs_index for value in configs] == [28, 31, 31, 31]
    assert [value.coding.modulation_order for value in configs] == [6] * 4
    assert [value.coding.redundancy_version for value in configs] == [0, 2, 3, 1]
    assert [value.coding.transport_block_size for value in configs] == [217128] * 4
    assert [value.coding.rate_matched_bits for value in configs] == [
        235872,
        90720,
        233280,
        43200,
    ]


@pytest.mark.gpu
def test_tc7910_matches_lls_adaptive_harq_oracle() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    manifest = _manifest()
    config = PuschCaseConfig.from_semantic_manifest(manifest)
    configs = _harq_transmission_configs(7910, manifest, (0, 2, 3, 1))
    assert configs is not None
    result = PuschHarqPlan(
        config,
        ExecutionPolicy(device="cuda:0", fidelity="exact", precision="fp64"),
        transmission_configs=configs,
    ).run(None)

    assert [int(slot.receiver.transport_block_error) for slot in result.slots] == [
        1,
        1,
        1,
        1,
    ]
    hashes = tuple(
        hashlib.sha256(
            _structured_complex_fp16(
                slot.receiver.receive_grid.detach().cpu().numpy().transpose(2, 1, 0)
            ).tobytes()
        ).hexdigest()
        for slot in result.slots
    )
    assert hashes == DATA_RX_SHA256

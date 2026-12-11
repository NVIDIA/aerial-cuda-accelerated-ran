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

"""Pinned LLS multi-UE auto-HARQ closure for TC7326."""

from __future__ import annotations

import hashlib

import pytest
import torch

from aerial_lls.artifacts.pusch import _structured_complex_fp16
from aerial_lls.pusch import PuschCaseConfig, PuschMultiUeHarqPlan
from aerial_lls.pusch.gentv_catalog import gentv_manifest
from aerial_lls.runtime import ExecutionPolicy

DATA_RX_SHA256 = (
    "379c273a9a5e14bd60b85475d095929a03c323d67bf18ab82abf279af2a0dbfc",
    "25b3849516e2e460d0f94383824149e1118331572b418ea2c4f7f84f2ee22136",
)


def _configs() -> tuple[PuschCaseConfig, ...]:
    manifest = gentv_manifest(7326)
    return tuple(
        PuschCaseConfig.from_semantic_manifest(
            {
                **manifest,
                "configuration": {
                    **manifest["configuration"],
                    "pusch": pusch,
                },
            }
        )
        for pusch in manifest["configuration"]["pusch_all"]
    )


@pytest.mark.gpu
def test_tc7326_matches_lls_per_ue_harq_scheduler_and_received_iq() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    result = PuschMultiUeHarqPlan(
        _configs(),
        ExecutionPolicy(device="cuda:0", fidelity="exact", precision="fp64"),
        transmissions=2,
    ).run(None)

    assert result.redundancy_versions == ((0, 0), (2, 0))
    assert result.new_data_indicators == ((1, 1), (0, 1))
    assert [
        [int(user.receiver.transport_block_error) for user in slot.users]
        for slot in result.slots
    ] == [[1, 0], [0, 0]]
    assert (
        tuple(
            hashlib.sha256(
                _structured_complex_fp16(
                    slot.users[-1]
                    .receiver.receive_grid.detach()
                    .cpu()
                    .numpy()
                    .transpose(2, 1, 0)
                ).tobytes()
            ).hexdigest()
            for slot in result.slots
        )
        == DATA_RX_SHA256
    )

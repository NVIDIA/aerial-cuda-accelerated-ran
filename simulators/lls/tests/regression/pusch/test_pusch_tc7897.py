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

"""TC7895-TC7899 persistent multi-slot PUSCH gates."""

from __future__ import annotations

import pytest
import torch

from aerial_lls.pusch import (
    PuschMultiUeHarqPlan,
    PuschMultiUePersistentPlan,
)
from aerial_lls.regression.applications.gentv.testCompGenTV_pusch import (
    _case_configs,
    _manifest,
)
from aerial_lls.runtime import ExecutionPolicy


def test_tc7895_tc7899_resolve_lls_multi_slot_controls() -> None:
    tc7895 = _case_configs(_manifest(7895))
    tc7896 = _case_configs(_manifest(7896))
    tc7897 = _case_configs(_manifest(7897))
    tc7899 = _case_configs(_manifest(7899))

    assert len(tc7895) == 1
    assert tc7895[0].harq.maximum_transmissions == 4
    assert tc7895[0].channel.snr_db == -9.5

    assert len(tc7896) == 4
    assert [config.dmrs.port_indices for config in tc7896] == [
        (7, 8),
        (1, 2),
        (5, 6),
        (3, 4),
    ]

    assert len(tc7897) == 2
    assert [config.channel.cfo_hz for config in tc7897] == [500.0, 300.0]
    assert [config.fo_forget_coefficient for config in tc7897] == [0.7, 0.8]
    assert all(config.receiver.weighted_average_cfo_enabled for config in tc7897)

    assert len(tc7899) == 2
    assert [config.pdu_bitmap for config in tc7899] == [1, 17]
    assert [config.harq_process_id for config in tc7899] == [1, 1]


@pytest.mark.gpu
def test_tc7897_persists_weighted_cfo_across_four_slots() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    result = PuschMultiUePersistentPlan(
        _case_configs(_manifest(7897)),
        ExecutionPolicy(device="cuda:0", fidelity="exact", precision="fp64"),
        slots=4,
        snr_decrement_db=15.0,
    ).run(None)

    assert len(result.slots) == 4
    assert [slot[0].channel.snr_db for slot in result.configs] == [
        25.0,
        10.0,
        10.0,
        -5.0,
    ]
    for slot in range(1, 4):
        for user in range(2):
            previous = (
                result.slots[slot - 1]
                .users[user]
                .receiver.equalizer.fo_compensation_buffer_output.item()
            )
            assert result.configs[slot][user].fo_compensation_buffer == previous


@pytest.mark.gpu
def test_tc7899_mixes_new_processes_and_one_bundled_harq_process() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    result = PuschMultiUeHarqPlan(
        _case_configs(_manifest(7899)),
        ExecutionPolicy(device="cuda:0", fidelity="exact", precision="fp64"),
        transmissions=4,
        increment_harq_process_on_success=True,
    ).run(None)

    assert result.redundancy_versions == (
        (0, 0),
        (0, 2),
        (0, 3),
        (0, 1),
    )
    assert result.new_data_indicators == (
        (1, 1),
        (1, 0),
        (1, 0),
        (1, 0),
    )
    assert [slot[0].harq_process_id for slot in result.configs] == [1, 2, 3, 4]
    assert [slot[1].harq_process_id for slot in result.configs] == [1, 1, 1, 1]

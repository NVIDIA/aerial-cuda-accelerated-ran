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

"""TC7933-TC7935 multi-UE UCI and allocation-edge gates."""

from __future__ import annotations

from aerial_lls.regression.applications.gentv.testCompGenTV_pusch import (
    _case_configs,
    _manifest,
)


def test_tc7933_resolves_six_frequency_multiplexed_uci_users() -> None:
    configs = _case_configs(_manifest(7933))

    assert len(configs) == 6
    assert [config.ue_index for config in configs] == list(range(6))
    assert [config.ue_group_index for config in configs] == list(range(6))
    assert [config.rnti for config in configs] == [
        0,
        2000,
        3000,
        4000,
        5000,
        6000,
    ]
    assert [config.allocation.rb_start for config in configs] == [
        0,
        45,
        90,
        135,
        180,
        225,
    ]
    assert all(config.pdu_bitmap == 35 for config in configs)
    assert all(
        (
            config.harq_ack_bit_length,
            config.csi_part1_bit_length,
            config.csi_part2_bit_length,
        )
        == (4, 37, 5)
        for config in configs
    )
    assert [config.dmrs.symbols for config in configs] == [
        (3, 12),
        (3, 12),
        (3, 12),
        (3, 12),
        (3, 12),
        (3, 8, 12),
    ]


def test_tc7934_tc7935_resolve_allocation_edges() -> None:
    low_mcs = _case_configs(_manifest(7934))[0]
    one_prb = _case_configs(_manifest(7935))[0]

    assert (
        low_mcs.allocation.rb_size,
        low_mcs.allocation.layers,
        low_mcs.coding.mcs_index,
    ) == (45, 2, 0)
    assert (
        one_prb.allocation.rb_size,
        one_prb.allocation.layers,
        one_prb.coding.mcs_index,
    ) == (1, 4, 27)

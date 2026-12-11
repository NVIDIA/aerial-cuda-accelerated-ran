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

"""TC7965-TC7970 64TR LDPC-sweep configuration gates."""

from __future__ import annotations

from aerial_lls.regression.applications.gentv.testCompGenTV_pusch import (
    _case_configs,
    _manifest,
)


def test_tc7965_tc7970_resolve_lls_ldpc_sweep() -> None:
    cases = {
        case_id: _case_configs(_manifest(case_id)) for case_id in range(7965, 7971)
    }

    assert [len(cases[case_id]) for case_id in cases] == [8, 4, 4, 4, 4, 4]
    assert [cases[case_id][0].coding.mcs_table for case_id in cases] == [
        1,
        2,
        2,
        1,
        1,
        1,
    ]
    assert [cases[case_id][0].coding.mcs_index for case_id in cases] == [
        27,
        8,
        21,
        5,
        27,
        27,
    ]
    assert [cases[case_id][0].allocation.rb_size for case_id in cases] == [
        273,
        273,
        6,
        273,
        273,
        54,
    ]
    assert [cases[case_id][0].coding.base_graph for case_id in cases] == [
        1,
        2,
        2,
        1,
        1,
        1,
    ]
    assert all(
        config.coding.lifting_size == 384
        for configs in cases.values()
        for config in configs
    )
    assert [config.allocation.layers for config in cases[7965]] == [1] * 8
    assert [config.dmrs.port_indices for config in cases[7965]] == [
        (1,),
        (2,),
        (3,),
        (4,),
        (5,),
        (6,),
        (7,),
        (8,),
    ]
    for case_id in range(7966, 7971):
        assert [config.allocation.layers for config in cases[case_id]] == [2] * 4
        assert [config.dmrs.port_indices for config in cases[case_id]] == [
            (1, 2),
            (3, 4),
            (5, 6),
            (7, 8),
        ]
    assert all(
        config.ue_group_index == 0
        and config.static_dynamic_beamforming_enabled
        and config.channel.output_antennas == 16
        for configs in cases.values()
        for config in configs
    )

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

"""TC7153-TC7160 final Kb=9 and 4TR LDPC-sweep gates."""

from __future__ import annotations

from aerial_lls.regression.applications.gentv.testCompGenTV_pusch import (
    _case_configs,
    _manifest,
)


def test_tc7153_tc7154_preserve_manual_kb_nine_boundaries() -> None:
    configs = [_case_configs(_manifest(case_id))[0] for case_id in (7153, 7154)]

    assert [config.allocation.rb_size for config in configs] == [24, 6]
    assert [config.allocation.symbol_count for config in configs] == [10, 4]
    assert [config.coding.mcs_index for config in configs] == [0, 27]
    assert [config.coding.base_graph for config in configs] == [2, 1]
    assert [config.coding.code_blocks for config in configs] == [1, 1]


def test_tc7156_tc7160_preserve_lls_4tr_ldpc_matrix() -> None:
    cases = {
        case_id: _case_configs(_manifest(case_id)) for case_id in range(7156, 7161)
    }

    assert [len(cases[case_id]) for case_id in cases] == [6, 1, 1, 2, 2]
    assert [cases[case_id][0].allocation.rb_size for case_id in cases] == [
        45,
        273,
        5,
        136,
        136,
    ]
    assert [cases[case_id][0].coding.base_graph for case_id in cases] == [
        1,
        2,
        2,
        1,
        1,
    ]
    assert all(
        config.coding.lifting_size == 384
        and config.allocation.layers == 2
        and config.channel.output_antennas == 4
        for configs in cases.values()
        for config in configs
    )

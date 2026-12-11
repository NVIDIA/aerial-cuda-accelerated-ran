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

"""TC7900 and TC7902-TC7905 PUSCH control-family gates."""

from __future__ import annotations

from aerial_lls.pusch.receiver import _ldpc_iteration_limit
from aerial_lls.regression.applications.gentv.testCompGenTV_pusch import (
    _case_configs,
    _manifest,
)


def test_tc7900_resolves_per_ue_ldpc_dmi_limits() -> None:
    configs = _case_configs(_manifest(7900))

    assert len(configs) == 2
    assert [config.receiver.ldpc_dmi_method for config in configs] == [2, 2]
    assert [config.receiver.ldpc_max_iterations_per_ue for config in configs] == [
        20,
        24,
    ]
    assert [_ldpc_iteration_limit(config) for config in configs] == [20, 24]


def test_tc7903_tc7904_resolve_forced_dynamic_csi2_lengths() -> None:
    tc7902 = _case_configs(_manifest(7902))[0]
    tc7903 = _case_configs(_manifest(7903))[0]
    tc7904 = _case_configs(_manifest(7904))[0]
    tc7905 = _case_configs(_manifest(7905))[0]

    assert [config.pdu_bitmap for config in (tc7902, tc7903, tc7904, tc7905)] == [
        1,
        35,
        35,
        1,
    ]
    assert [
        config.forced_csi2_bit_length for config in (tc7902, tc7903, tc7904, tc7905)
    ] == [0, 2, 20, 0]
    assert tc7903.csi_part2_bit_length == 2
    assert tc7904.csi_part2_bit_length == 20

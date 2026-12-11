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

"""TC7018-TC7066 configured 3GPP LDPC lifting-size sweep gates."""

from __future__ import annotations

from aerial_lls.regression.applications.gentv.testCompGenTV_pusch import (
    _case_configs,
    _manifest,
)

_CASES = (
    *range(7018, 7024),
    *range(7026, 7032),
    *range(7033, 7039),
    *range(7040, 7045),
    *range(7046, 7057),
    *range(7058, 7067),
)

_LIFTING_SIZES = (
    8,
    16,
    32,
    64,
    128,
    256,
    12,
    24,
    48,
    96,
    192,
    384,
    10,
    20,
    40,
    80,
    160,
    320,
    14,
    28,
    56,
    112,
    224,
    18,
    36,
    72,
    144,
    288,
    11,
    22,
    44,
    88,
    176,
    352,
    26,
    52,
    104,
    208,
    15,
    30,
    60,
    120,
    240,
)


def test_configured_lifting_size_sweep_matches_lls() -> None:
    configs = [_case_configs(_manifest(case_id))[0] for case_id in _CASES]

    assert len(configs) == len(_LIFTING_SIZES) == 43
    assert tuple(config.coding.lifting_size for config in configs) == _LIFTING_SIZES
    assert {config.coding.lifting_set_index for config in configs} == set(range(1, 9))
    assert all(config.allocation.layers == 1 for config in configs)
    assert all(config.channel.output_antennas == 4 for config in configs)

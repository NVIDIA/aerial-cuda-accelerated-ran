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

"""TC7067-TC7152 full-allocation MCS sweep configuration gates."""

from __future__ import annotations

from aerial_lls.regression.applications.gentv.testCompGenTV_pusch import (
    _case_configs,
    _manifest,
)


def test_tc7067_tc7095_cover_every_mcs_table_zero_index() -> None:
    configs = [_case_configs(_manifest(case_id))[0] for case_id in range(7067, 7096)]

    assert [config.coding.mcs_table for config in configs] == [0] * 29
    assert [config.coding.mcs_index for config in configs] == list(range(29))
    assert all(config.allocation.rb_size == 273 for config in configs)
    assert all(config.allocation.symbol_count == 4 for config in configs)
    assert all(config.allocation.layers == 1 for config in configs)


def test_tc7096_tc7123_cover_every_mcs_table_one_index() -> None:
    configs = [_case_configs(_manifest(case_id))[0] for case_id in range(7096, 7124)]

    assert [config.coding.mcs_table for config in configs] == [1] * 28
    assert [config.coding.mcs_index for config in configs] == list(range(28))
    assert all(config.allocation.rb_size == 273 for config in configs)
    assert all(config.allocation.symbol_count == 4 for config in configs)
    assert all(config.allocation.layers == 1 for config in configs)


def test_tc7124_tc7152_cover_every_mcs_table_two_index() -> None:
    configs = [_case_configs(_manifest(case_id))[0] for case_id in range(7124, 7153)]

    assert [config.coding.mcs_table for config in configs] == [2] * 29
    assert [config.coding.mcs_index for config in configs] == list(range(29))
    assert all(config.allocation.rb_size == 273 for config in configs)
    assert all(config.allocation.symbol_count == 4 for config in configs)
    assert all(config.allocation.layers == 1 for config in configs)

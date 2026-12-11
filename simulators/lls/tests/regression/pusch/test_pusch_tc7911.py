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

"""TC7911-TC7932 mapping-B and UCI-matrix gates."""

from __future__ import annotations

from aerial_lls.regression.applications.gentv.testCompGenTV_pusch import (
    _case_configs,
    _manifest,
)


def _config(case_id: int):
    return _case_configs(_manifest(case_id))[0]


def test_tc7911_tc7914_resolve_mapping_b_modulation_sweep() -> None:
    configs = [_config(case_id) for case_id in range(7911, 7915)]

    assert [config.coding.mcs_index for config in configs] == [1, 10, 19, 27]
    assert [config.coding.modulation_order for config in configs] == [2, 4, 6, 8]
    assert [config.allocation.start_symbol_one_based for config in configs] == [
        11,
    ] * 4
    assert [config.allocation.symbol_count for config in configs] == [4] * 4
    assert [config.dmrs.symbols for config in configs] == [(11,)] * 4


def test_tc7915_tc7932_resolve_lls_uci_matrix() -> None:
    modulation = [_config(case_id) for case_id in range(7915, 7919)]
    dynamic_csi2 = [_config(case_id) for case_id in range(7919, 7923)]
    csi1_only = [_config(case_id) for case_id in range(7923, 7927)]
    harq_only = [_config(case_id) for case_id in range(7927, 7931)]

    assert [config.coding.modulation_order for config in modulation] == [2, 4, 6, 8]
    assert [config.harq_ack_bit_length for config in dynamic_csi2] == [0, 1, 2, 3]
    assert [config.csi_part2_bit_length for config in dynamic_csi2] == [5] * 4
    assert [config.harq_ack_bit_length for config in csi1_only] == [1, 2, 3, 4]
    assert [config.csi_part1_bit_length for config in csi1_only] == [37] * 4
    assert [config.harq_ack_bit_length for config in harq_only] == [1, 2, 3, 4]
    assert [config.csi_part1_bit_length for config in harq_only] == [0] * 4

    csi1_without_harq = _config(7931)
    compact = _config(7932)
    assert (
        csi1_without_harq.harq_ack_bit_length,
        csi1_without_harq.csi_part1_bit_length,
        csi1_without_harq.csi_part2_bit_length,
    ) == (0, 37, 0)
    assert (compact.allocation.rb_size, compact.coding.mcs_index) == (10, 0)
    assert compact.pdu_bitmap == 35

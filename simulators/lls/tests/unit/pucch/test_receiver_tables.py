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

"""PUCCH Format-3 filtering for more than four PRBs."""

import pytest
import torch

from aerial_lls.pucch.receiver import _filter_f3
from aerial_lls.pucch.receiver_tables import prepare_receiver_tables


@pytest.mark.parametrize("prb", (4, 5, 6, 8, 16))
def test_f3_filter_uses_raw_overlapping_four_prb_blocks(prb: int) -> None:
    tables = prepare_receiver_tables(
        1, device=torch.device("cpu"), dtype=torch.complex128
    )
    raw = torch.randn(12 * prb, 2, 2, dtype=torch.complex128)
    expected = torch.empty_like(raw)
    blocks = (prb + 3) // 4
    matrix = tables.f3_frequency[3]
    for symbol in range(2):
        for antenna in range(2):
            for block in range(blocks):
                target = 48 * block
                end = min(target + 48, 12 * prb)
                overlap = 12 * (blocks * 4 - prb) if block == blocks - 1 else 0
                source = target - overlap
                values = matrix @ raw[source : source + 48, symbol, antenna]
                expected[target:end, symbol, antenna] = values[
                    overlap : overlap + end - target
                ]
    assert torch.allclose(_filter_f3(raw, prb, tables), expected)

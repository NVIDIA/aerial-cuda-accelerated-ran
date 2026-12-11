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

"""Scalar and batched SCH routing retain the same LLR workspace contract."""

from types import SimpleNamespace

import pytest
import torch

from aerial_lls.pusch.receiver import _reconstruct_pusch_ulsch_llrs


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("workspace", [False, True])
def test_sch_routing_preserves_input_views_sentinel_and_punctures(axis, workspace):
    full = torch.tensor([[10.0, 11.0, 12.0, 13.0], [20.0, 21.0, 22.0, 23.0]])
    current = torch.tensor([[100.0, 101.0, 102.0], [200.0, 201.0, 202.0]])
    route = SimpleNamespace(
        sch_length=6 if workspace else -1,
        sch_source_indices=torch.tensor([2, 4, 0]),
        sch_destination_indices=torch.tensor([1, 2, 5]),
        ulsch_indices=torch.tensor([2, 0]),
        ulsch_puncture_indices=torch.tensor([0]),
    )
    expected = (
        torch.tensor(
            [[0.0, 12.0, 0.0, 0.0, 0.0, 10.0], [0.0, 22.0, 0.0, 0.0, 0.0, 20.0]]
        )
        if workspace
        else torch.tensor([[0.0, 100.0], [0.0, 200.0]])
    )
    if axis == 0:
        actual = torch.stack(
            tuple(
                _reconstruct_pusch_ulsch_llrs(route, full[row], current[row])
                for row in range(2)
            )
        )
    else:
        actual = _reconstruct_pusch_ulsch_llrs(route, full, current, axis=axis)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert full.tolist() == [[10.0, 11.0, 12.0, 13.0], [20.0, 21.0, 22.0, 23.0]]
    assert current.tolist() == [[100.0, 101.0, 102.0], [200.0, 201.0, 202.0]]

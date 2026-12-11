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

"""Inverse-Ree artifact workspace grouping, rank and allocation contracts."""

from types import SimpleNamespace

import numpy as np
import pytest

from aerial_lls.artifacts.pusch_multi_projection import merge_ree_inverse_workspaces


def _config(group, layers, start, *, symbols=(2,)):
    return SimpleNamespace(
        ue_group_index=group,
        allocation=SimpleNamespace(
            layers=layers, bwp_start=1, rb_start=start, rb_size=3
        ),
        dmrs=SimpleNamespace(symbols=symbols, max_length=1),
    )


@pytest.mark.parametrize(
    "groups,layers,starts,regions",
    [
        ((7, 7), (1, 1), (2, 2), [(3, 0, 1, 1), (3, 1, 2, 2)]),
        ((7, 8), (1, 1), (2, 7), [(3, 0, 1, 1), (8, 0, 1, 2)]),
        ((7, 7), (3, 2), (2, 2), [(3, 0, 2, 1)]),
    ],
)
def test_inverse_ree_workspace_preserves_group_layers_and_absolute_rb_offsets(
    groups, layers, starts, regions
):
    configs = tuple(
        _config(group, rank, start)
        for group, rank, start in zip(groups, layers, starts, strict=True)
    )
    handles = [
        {"Ree_inv_ULPIA_input": np.full((273, 2, 12), value, dtype=np.float64)}
        for value in (1, 2)
    ]
    actual = merge_ree_inverse_workspaces(handles, configs)
    expected = np.zeros((273, 2, 12), dtype=np.float32)
    for start, first_layer, last_layer, value in regions:
        expected[start : start + 3, first_layer:last_layer, :] = value
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)


def test_inverse_ree_workspace_preserves_mixed_ranks_and_dmrs_depth():
    first = np.empty((3, 273, 2, 12), dtype=np.float32)
    first[:] = np.asarray([10.25, 20.25, 30.25], dtype=np.float32)[:, None, None, None]
    second = np.full((273, 2, 12), 2.25, dtype=np.float32)
    actual = merge_ree_inverse_workspaces(
        [{"Ree_inv_ULPIA_input": first}, {"Ree_inv_ULPIA_input": second}],
        (_config(7, 1, 2, symbols=(2, 8)), _config(7, 1, 2, symbols=(2, 8, 11))),
    )
    expected = np.zeros((3, 273, 2, 12), dtype=np.float32)
    expected[0, 3:6, 0, :] = 10.25
    expected[1, 3:6, 0, :] = 20.25
    expected[0, 3:6, 1, :] = 2.25
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)

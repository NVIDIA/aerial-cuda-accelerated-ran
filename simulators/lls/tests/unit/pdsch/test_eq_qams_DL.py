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

"""PDSCH equalizer application branches required by mixed-DL cases."""

from __future__ import annotations

import numpy as np
import torch

from aerial_lls.pdsch.eq_qams_DL import eq_qams_DL


def _arguments(coefficients):
    grid = torch.full((12, 1, 1), 2 + 3j, dtype=torch.complex128)
    return (
        grid,
        4,
        [1, 2, 3, 4],
        0,
        1,
        0,
        1,
        1,
        [1],
        [],
        2,
        torch.zeros((12, 1), dtype=torch.bool),
        coefficients,
        1,
        [1],
    )


def test_single_rx_antenna_multi_layer_equalizer_keeps_all_layers() -> None:
    coefficients = torch.tensor(
        [[[[1], [2], [3], [4]]]], dtype=torch.complex128
    ).expand(12, -1, -1, -1)
    actual = eq_qams_DL(*_arguments(coefficients))
    one_re = torch.tensor(
        [(2 + 3j) * value for value in (1, 2, 3, 4)],
        dtype=torch.complex128,
    )
    expected = one_re.repeat(12)
    assert actual.shape == (48,)
    torch.testing.assert_close(actual, expected)


def test_numpy_singleton_axis_branch_matches_torch() -> None:
    coefficients = np.tile(
        np.asarray([[[[1], [2], [3], [4]]]], dtype=np.complex128),
        (12, 1, 1, 1),
    )
    arguments = list(_arguments(torch.as_tensor(coefficients)))
    arguments[0] = arguments[0].numpy()
    arguments[11] = arguments[11].numpy()
    arguments[12] = coefficients
    actual = eq_qams_DL(*arguments)
    np.testing.assert_allclose(
        actual,
        np.tile([(2 + 3j) * value for value in (1, 2, 3, 4)], 12),
    )

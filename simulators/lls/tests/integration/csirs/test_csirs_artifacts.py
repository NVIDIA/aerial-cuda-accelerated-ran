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

"""CSI-RS artifact parameter serialization."""

from types import SimpleNamespace

import numpy as np

from aerial_lls.artifacts.csirs_parameters import csirs_pars_array


def test_csirs_parameters_preserve_wire_fields_and_empty_input():
    params = SimpleNamespace(
        Row=3, FreqDensity=1, StartRB=12, NrOfRBs=24, SymbL0=4, SymbL1=8, FreqDomain=513
    )
    result = csirs_pars_array(np, [params])
    assert result.dtype.descr == [
        ("Row", "|u1"),
        ("FreqDensity", "|u1"),
        ("StartRB", "<u2"),
        ("NrOfRBs", "<u2"),
        ("SymbL0", "|u1"),
        ("SymbL1", "|u1"),
        ("FreqDomain", "<u2"),
    ]
    assert result.shape == (1,)
    assert result.tolist() == [(3, 1, 12, 24, 4, 8, 513)]
    empty = csirs_pars_array(np, [])
    assert empty.shape == (0, 0)
    assert empty.dtype == np.dtype(np.float64)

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

"""CSI-RS cuPHY parameter serialization helpers."""

from __future__ import annotations

from typing import Any


def csirs_pars_array(np: Any, csirsPduList: list[Any]):
    if not csirsPduList:
        return np.zeros((0, 0), dtype=np.float64)
    dtype = np.dtype(
        [
            ("Row", "u1"),
            ("FreqDensity", "u1"),
            ("StartRB", "<u2"),
            ("NrOfRBs", "<u2"),
            ("SymbL0", "u1"),
            ("SymbL1", "u1"),
            ("FreqDomain", "<u2"),
        ]
    )
    out = np.empty(len(csirsPduList), dtype=dtype)
    for idx, pdu in enumerate(csirsPduList):
        out[idx] = (
            pdu.Row,
            pdu.FreqDensity,
            pdu.StartRB,
            pdu.NrOfRBs,
            pdu.SymbL0,
            pdu.SymbL1,
            pdu.FreqDomain,
        )
    return out

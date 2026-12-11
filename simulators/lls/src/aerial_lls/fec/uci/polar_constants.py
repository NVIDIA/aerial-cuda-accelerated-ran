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

"""3GPP Polar constants used by shared UCI helpers."""

from __future__ import annotations

from aerial_lls.fec.polar.constants import _P, _P_IL_MAX, _Q_TABLE_DATA

P: list[int] = list(_P)

# 38.212 Table 5.3.1.1-1.  MATLAB stores this as ``P_IL_max.mat`` and
# selects the entries that survive the K-dependent 164-bit window.
P_IL_MAX: list[int] = list(_P_IL_MAX)

_Q_TABLE: str = _Q_TABLE_DATA


def _parse_q_table():
    values = [int(value) for value in _Q_TABLE.split()]
    out = [0] * 1024
    for idx in range(0, len(values), 16):
        row = values[idx : idx + 16]
        for col in range(0, 16, 2):
            out[row[col]] = row[col + 1]
    return out


Q_N_MAX = _parse_q_table()

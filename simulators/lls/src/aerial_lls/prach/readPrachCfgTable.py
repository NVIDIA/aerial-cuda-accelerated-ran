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

"""Translation of ``prach/readPrachCfgTable.m``."""

from __future__ import annotations

import numpy as np


def readPrachCfgTable(prachCfgIdx, FR, duplex, prachTable):
    if int(FR) == 1 and int(duplex) == 1:
        config_table = prachTable.prachCfg_FR1TDD
    elif int(FR) == 1 and int(duplex) == 0:
        config_table = prachTable.prachCfg_FR1FDD
    else:
        config_table = prachTable.prachCfg_FR2

    table = np.asarray(config_table, dtype=object)
    row_index = int(prachCfgIdx)
    if table.ndim == 1:
        row = table[row_index]
    else:
        row = table[row_index, :]
    row = np.asarray(row, dtype=object).reshape(-1)
    if row.size < 9:
        raise ValueError(
            "PRACH configuration table rows must contain at least nine columns"
        )
    return (
        _cell_value(row[1]),
        _cell_value(row[2]),
        _cell_value(row[3]),
        _cell_value(row[4]),
        _cell_value(row[5]),
        _cell_value(row[6]),
        _cell_value(row[7]),
        _cell_value(row[8]),
    )


def _cell_value(value):
    while isinstance(value, (list, tuple, np.ndarray)):
        array = np.asarray(value, dtype=object)
        if array.size == 0:
            return []
        if array.size != 1:
            return value
        value = array.reshape(-1, order="F")[0]
    return value.item() if isinstance(value, np.generic) else value

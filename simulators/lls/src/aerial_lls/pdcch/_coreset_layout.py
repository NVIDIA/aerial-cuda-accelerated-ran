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

"""Borrowed CORESET bundle maps and resource geometry for PDCCH processing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

_PdcchInteger = int | np.integer
_PdcchFloat = float | np.floating


@dataclass(frozen=True, slots=True, kw_only=True)
class _PdcchCoresetLayout:
    bundle_size: _PdcchInteger
    physical_bundle_count: int
    physical_bundle_table: list[int]
    bundle_mapping: list[int]
    dmrs_per_bundle_symbol: _PdcchFloat
    prbs_per_bundle_symbol: int
    dmrs_end_rb: _PdcchInteger
    qam_subcarrier_offsets: NDArray[np.generic]


def _pdcch_dci_bundle_mask(
    dci: Any,
    layout: _PdcchCoresetLayout,
) -> NDArray[np.bool_]:
    """Mark the physical bundles assigned to a DCI aggregation range."""
    used = np.zeros(layout.physical_bundle_count, dtype=bool)
    for cce in range(int(dci.cceIdx), int(dci.cceIdx + dci.aggrL)):
        for logical in range(
            int(6 * cce / layout.bundle_size),
            int(6 * (cce + 1) / layout.bundle_size),
        ):
            used[layout.physical_bundle_table[layout.bundle_mapping[logical]]] = True
    return used

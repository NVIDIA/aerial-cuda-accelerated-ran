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

"""Human-readable PDCCH CFG table and ordered configuration.

This follows ``testCompGenTV_pdcch.m``: the authored CFG appears first,
followed by the channel configuration and case-specific customization.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Sequence

from aerial_lls.interop.matlab.structure import struct, to_plain
from aerial_lls.sim.configuration.initSysPar import initSysPar
from aerial_lls.sim.configuration.syspar_yaml_view import syspar_yaml_view

# fmt: off
CFG = (
    # change only one parameter from the base case
    # TC# slotIdx nBWP BWP0 sym0  Nsym crstIdx intl nBndl nIntl nShift nDCI isCSS rnti scrbId scrbRnti aggrL dbQam dbDmrs Npaylod
    [2001, 0, 273, 0, 0, 1, 1, 0, 6, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 39],  # base case
    [2002, 1, 273, 0, 0, 1, 1, 0, 6, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 39],  # slotIdx > 0
    [2003, 0, 48, 0, 0, 1, 1, 0, 6, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 39],  # nBWP < 273
    [2004, 0, 48, 114, 0, 1, 1, 0, 6, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 39],  # nBWP0 > 0
    [2005, 0, 273, 0, 1, 1, 1, 0, 6, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 39],  # sym0 > 0
    [2006, 0, 273, 0, 0, 2, 1, 0, 6, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 39],  # Nsym = 2
    [2007, 0, 273, 0, 0, 3, 1, 0, 6, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 39],  # Nsym = 3
    [2008, 0, 273, 0, 0, 1, 0, 1, 6, 2, 41, 1, 1, 65535, 41, 0, 2, 0, 0, 39],  # crstIdx = 0
    [2009, 0, 273, 0, 0, 1, 2, 0, 6, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 39],  # crstIdx = 2
    [2010, 0, 273, 0, 0, 1, 1, 1, 6, 2, 0, 1, 0, 0, 0, 0, 2, 0, 0, 39],  # intl = 1
    [2011, 0, 273, 0, 0, 3, 1, 1, 3, 2, 0, 1, 0, 0, 0, 0, 2, 0, 0, 39],  # nBndl = 3
    [2012, 0, 273, 0, 0, 1, 1, 1, 2, 2, 0, 1, 0, 0, 0, 0, 2, 0, 0, 39],  # nBnd = 2
    [2013, 0, 273, 0, 0, 3, 1, 1, 6, 3, 0, 1, 0, 0, 0, 0, 2, 0, 0, 39],  # nIntl = 3
    [2014, 0, 273, 0, 0, 3, 1, 1, 6, 6, 0, 1, 0, 0, 0, 0, 2, 0, 0, 39],  # nIntl = 6
    [2015, 0, 273, 0, 0, 1, 1, 1, 6, 2, 41, 1, 0, 0, 0, 0, 2, 0, 0, 39],  # nShift > 0
    [2016, 0, 273, 0, 0, 1, 1, 0, 6, 0, 0, 1, 1, 0, 0, 0, 2, 0, 0, 39],  # isCSS = 1
    [2017, 0, 273, 0, 0, 1, 1, 0, 6, 0, 0, 1, 0, 2000, 0, 0, 2, 0, 0, 39],  # rnti > 0
    [2018, 0, 273, 0, 0, 1, 1, 0, 6, 0, 0, 1, 0, 0, 41, 0, 2, 0, 0, 39],  # scrbId > 0
    [2019, 0, 273, 0, 0, 1, 1, 0, 6, 0, 0, 1, 0, 0, 0, 3, 2, 0, 0, 39],  # scrbRnti > 0
    [2020, 0, 273, 0, 0, 1, 1, 0, 6, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 39],  # aggrL = 1
    [2021, 0, 273, 0, 0, 1, 1, 0, 6, 0, 0, 1, 0, 0, 0, 0, 4, 0, 0, 39],  # aggrL = 4
    [2022, 0, 273, 0, 0, 1, 1, 0, 6, 0, 0, 1, 0, 0, 0, 0, 8, 0, 0, 39],  # aggrL = 8
    [2023, 0, 273, 0, 0, 1, 1, 0, 6, 0, 0, 1, 0, 0, 0, 0, 2, 3, 3, 39],  # dbQam
    [2024, 0, 273, 0, 0, 1, 1, 0, 6, 0, 0, 1, 0, 0, 0, 0, 2, -3, -3, 39],  # dbDmrs
    [2025, 0, 273, 0, 0, 1, 1, 0, 6, 0, 0, 1, 0, 0, 0, 0, 8, 0, 0, 140],  # Npayload = 140
    [2026, 0, 273, 0, 0, 1, 1, 0, 6, 0, 0, 1, 0, 0, 0, 0, 8, 0, 0, 39],  # coresetMap
    [2027, 0, 273, 0, 0, 1, 1, 0, 6, 0, 0, 1, 0, 0, 0, 0, 8, 0, 0, 39],  # coresetMap
    [2028, 0, 273, 0, 0, 1, 1, 0, 6, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 39],  # nDCI > 1
    [2029, 0, 273, 0, 0, 1, 1, 0, 6, 0, 0, 1, 0, 0, 0, 0, 8, 0, 0, 12],  # Npayload = 12
    [2030, 0, 273, 0, 0, 1, 1, 0, 6, 0, 0, 1, 0, 0, 0, 0, 16, 0, 0, 39],  # aggrL = 16
    [2031, 0, 273, 0, 0, 1, 1, 0, 6, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 39],  # precoding
    [2032, 0, 273, 0, 0, 1, 1, 0, 6, 0, 0, 1, 0, 0, 0, 0, 2, 3, 3, 39],  # modComp
    [2033, 0, 48, 108, 0, 1, 0, 1, 6, 2, 41, 1, 1, 65535, 41, 0, 8, 0, 0, 39],  # batching w/ multiple coresets
    [2034, 0, 273, 0, 0, 1, 1, 0, 6, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 39],  # 4-BWP
    [2035, 0, 48, 108, 0, 2, 0, 1, 6, 2, 41, 1, 1, 65535, 41, 0, 8, 0, 0, 39],  # 1+16+16 DCIs
    [2036, 0, 273, 0, 0, 2, 2, 0, 6, 0, 0, 1, 0, 30, 10, 20, 1, 0, 0, 39],  # testModel
    [2037, 0, 273, 0, 0, 1, 1, 1, 6, 2, 0, 1, 0, 0, 0, 0, 4, 3, 3, 39],  # modComp, intl = 1
    # change multiple parameters from the base case
    # TC# slotIdx nBWP BWP0 sym0  Nsym crstIdx intl nBndl nIntl nShift nDCI isCSS rnti scrbId scrbRnti aggrL dbQam dbDmrs Npaylod
    [2101, 2, 90, 12, 2, 2, 2, 1, 2, 3, 1, 1, 1, 30, 10, 20, 1, 0, 0, 40],  # intl = 1, aggrL = 1
    [2102, 3, 273, 0, 3, 1, 1, 1, 2, 2, 3, 1, 0, 30, 10, 20, 2, 0, 0, 43],  # intl = 1, aggrL = 2
    [2103, 0, 90, 12, 1, 3, 2, 1, 3, 6, 1, 1, 0, 30, 10, 20, 4, 0, 0, 40],  # intl = 1, aggrL = 4
    [2104, 1, 90, 12, 0, 2, 0, 1, 6, 2, 41, 1, 1, 30, 10, 0, 8, 0, 0, 43],  # intl = 1, aggrL = 8
    [2105, 1, 273, 0, 0, 2, 1, 1, 6, 2, 41, 8, 1, 30, 10, 0, 0, 0, 0, 43],  # intl = 1, nDCI = 8
    [2106, 2, 90, 12, 2, 2, 2, 0, 6, 0, 1, 1, 1, 30, 10, 20, 1, 0, 0, 40],  # intl = 0, aggrL = 1
    [2107, 3, 273, 0, 3, 1, 1, 0, 6, 0, 0, 1, 0, 30, 10, 20, 2, 0, 0, 43],  # intl = 0, aggrL = 2
    [2108, 0, 90, 12, 1, 3, 2, 0, 6, 0, 0, 1, 0, 30, 10, 20, 4, 0, 0, 40],  # intl = 0, aggrL = 4
    [2109, 1, 90, 12, 0, 2, 1, 0, 6, 0, 0, 1, 1, 30, 10, 0, 8, 0, 0, 43],  # intl = 0, aggrL = 8
    [2110, 1, 273, 0, 0, 2, 1, 0, 6, 0, 0, 8, 1, 30, 10, 0, 0, 0, 0, 43],  # intl = 0, nDCI = 8
    [2111, 1, 90, 12, 0, 2, 0, 1, 6, 2, 41, 1, 1, 30, 10, 0, 16, 0, 0, 43],  # intl = 1, aggrL = 16
    [2112, 1, 260, 12, 0, 2, 1, 0, 6, 0, 0, 1, 1, 30, 10, 0, 16, 0, 0, 43],  # intl = 0, aggrL = 16
    # different BW
    # mu = 1
    # TC# slotIdx nBWP BWP0 sym0  Nsym crstIdx intl nBndl nIntl nShift nDCI isCSS rnti scrbId scrbRnti aggrL dbQam dbDmrs Npaylod
    [2201, 0, 11, 0, 0, 2, 1, 0, 6, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 39],  # 5 MHz
    [2202, 0, 24, 0, 0, 2, 1, 0, 6, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 39],  # 10 MHz
    [2203, 0, 38, 0, 0, 2, 1, 0, 6, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 39],  # 15 MHz
    [2204, 0, 51, 0, 0, 2, 1, 0, 6, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 39],  # 20 MHz
    [2205, 0, 65, 0, 0, 2, 1, 0, 6, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 39],  # 25 MHz
    [2206, 0, 78, 0, 0, 2, 1, 0, 6, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 39],  # 30 MHz
    [2207, 0, 106, 0, 0, 2, 1, 0, 6, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 39],  # 40 MHz
    [2208, 0, 133, 0, 0, 2, 1, 0, 6, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 39],  # 50 MHz
    [2209, 0, 162, 0, 0, 2, 1, 0, 6, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 39],  # 60 MHz
    [2210, 0, 189, 0, 0, 2, 1, 0, 6, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 39],  # 70 MHz
    [2211, 0, 217, 0, 0, 2, 1, 0, 6, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 39],  # 80 MHz
    [2212, 0, 245, 0, 0, 2, 1, 0, 6, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 39],  # 90 MHz
    [2213, 0, 273, 0, 0, 2, 1, 0, 6, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 39],  # 100 MHz
    # mu = 0
    [2214, 0, 25, 0, 0, 2, 1, 0, 6, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 39],  # 5 MHz
    [2215, 0, 52, 0, 0, 2, 1, 0, 6, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 39],  # 10 MHz
    [2216, 0, 79, 0, 0, 2, 1, 0, 6, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 39],  # 15 MHz
    [2217, 0, 106, 0, 0, 2, 1, 0, 6, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 39],  # 20 MHz
    [2218, 0, 133, 0, 0, 2, 1, 0, 6, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 39],  # 25 MHz
    [2219, 0, 160, 0, 0, 2, 1, 0, 6, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 39],  # 30 MHz
    [2220, 0, 216, 0, 0, 2, 1, 0, 6, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 39],  # 40 MHz
    [2221, 0, 270, 0, 0, 2, 1, 0, 6, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 39],  # 50 MHz
    # additional BW test cases
    [2222, 0, 100, 0, 0, 2, 1, 0, 6, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 39],  # 40 MHz
    [2223, 1, 24, 0, 0, 2, 1, 0, 6, 0, 0, 1, 1, 211, 41, 0, 8, 0, 0, 39],  # 10 MHz
    [2224, 11, 24, 0, 0, 1, 1, 0, 6, 0, 0, 1, 1, 20000, 41, 0, 2, 0, 0, 39],  # 10 MHz
    [2225, 2, 18, 6, 0, 2, 0, 1, 6, 2, 41, 1, 1, 65535, 41, 0, 4, 0, 0, 39],  # 10 MHz
    [2226, 0, 24, 0, 0, 1, 1, 0, 6, 0, 0, 1, 1, 3, 7, 4, 1, 0, 0, 45],  # 10 MHz
    [2227, 1, 24, 0, 0, 2, 1, 0, 6, 0, 0, 1, 0, 20001, 0, 4, 4, 3, 3, 44],  # 10 MHz
    # Perf test vectors
    # F14 PDCCH
    [2801, 0, 273, 0, 0, 2, 2, 0, 6, 0, 0, 91, 0, 0, 0, 0, 0, 0, 0, 39],  # full cell (91 DCIs)
    [2802, 0, 273, 0, 0, 2, 2, 0, 6, 0, 0, 25, 0, 0, 0, 0, 0, 0, 0, 39],  # average cell (25 DCIs)
    # F08 PDCCH
    [2803, 0, 273, 0, 0, 1, 2, 0, 6, 0, 0, 40, 0, 0, 0, 0, 0, 0, 0, 39],  # full cell (40 DCIs)
    [2804, 0, 273, 0, 0, 2, 2, 0, 6, 0, 0, 12, 0, 0, 0, 0, 0, 0, 0, 39],  # average cell (12 DCIs)
    # F09 PDCCH
    [2805, 0, 273, 0, 0, 2, 2, 0, 6, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0, 39],  # full cell (6 DCIs)
    # 2806,   0,     273,  0,   0,    2,    2,    0,    6,    0,   0,    12,    0,    0,     0,     0,     0,      0,     0,   39; % average cell (12 DCIs)
    # F08 but 20 DCIs for half traffic
    [2807, 0, 273, 0, 0, 1, 2, 0, 6, 0, 0, 20, 0, 0, 0, 0, 0, 0, 0, 39],
    # F08 relaxed complexity, 12 DCIs
    [2808, 0, 273, 0, 0, 1, 2, 0, 6, 0, 0, 12, 0, 0, 0, 0, 0, 0, 0, 39],
    # F08 FDD
    [2809, 0, 53, 0, 0, 2, 2, 0, 6, 0, 0, 12, 0, 0, 0, 0, 0, 0, 0, 39],  # full cell (12 DCIs)
    # F14 PDCCH 16 DCI
    [2810, 0, 273, 0, 0, 1, 2, 0, 6, 0, 0, 16, 0, 0, 0, 0, 0, 0, 0, 39],
    # F14 PDCCH 16 DCI, 20 MHz, 2 symbols
    [2811, 0, 51, 0, 0, 2, 2, 0, 6, 0, 0, 16, 0, 0, 0, 0, 0, 0, 0, 39],
    # specific configuration for TV generation
    # TC# slotIdx nBWP BWP0 sym0  Nsym crstIdx intl nBndl nIntl nShift nDCI isCSS rnti scrbId scrbRnti aggrL dbQam dbDmrs Npaylod
    [2901, 1, 273, 0, 0, 1, 1, 0, 6, 0, 0, 1, 1, 211, 41, 0, 4, 0, 0, 39],  # demo_msg2
    [2902, 11, 273, 0, 0, 1, 1, 0, 6, 0, 0, 1, 1, 20000, 41, 0, 4, 0, 0, 39],  # demo_msg4
    [2903, 2, 48, 108, 0, 1, 0, 1, 6, 2, 41, 1, 1, 65535, 41, 0, 8, 0, 0, 39],  # demo_coreset0
    [2904, 0, 273, 0, 0, 1, 1, 0, 6, 0, 0, 1, 1, 3, 7, 4, 4, 0, 0, 45],  # demo_traffic_dl
    [2905, 1, 273, 0, 0, 1, 1, 0, 6, 0, 0, 1, 0, 20001, 0, 4, 4, 3, 3, 44],  # demo_msg5
    # requested TCs
    [2906, 0, 273, 0, 0, 1, 1, 1, 6, 3, 0, 1, 0, 0, 0, 0, 2, 0, 0, 39],  # intl = 3
    [2907, 0, 273, 0, 0, 1, 1, 1, 6, 6, 0, 1, 0, 0, 0, 0, 2, 0, 0, 39],  # intl = 6
    [2908, 0, 273, 0, 0, 2, 1, 1, 6, 3, 41, 8, 0, 30, 10, 0, 0, 0, 0, 43],  # intl = 3, nDCI = 8
    [2909, 0, 273, 0, 0, 2, 1, 1, 6, 6, 41, 8, 0, 30, 10, 0, 0, 0, 0, 43],  # intl = 6, nDCI = 8
)
# fmt: on


CFG_FIELD_NAMES = (
    "caseNum",
    "slotIdx",
    "BWPSize",
    "BWPStart",
    "StartSymbolIndex",
    "DurationSymbols",
    "coresetIdx",
    "CceRegMappingType",
    "RegBundleSize",
    "InterleaverSize",
    "ShiftIndex",
    "numDlDci",
    "isCSS",
    "RNTI",
    "ScramblingId",
    "ScramblingRNTI",
    "AggregationLevel",
    "dbQam",
    "dbDmrs",
    "PayloadSizeBits",
)


@dataclass(frozen=True, slots=True)
class PdcchCfgRow:
    caseNum: int
    slotIdx: int
    BWPSize: int
    BWPStart: int
    StartSymbolIndex: int
    DurationSymbols: int
    coresetIdx: int
    CceRegMappingType: int
    RegBundleSize: int
    InterleaverSize: int
    ShiftIndex: int
    numDlDci: int
    isCSS: int
    RNTI: int
    ScramblingId: int
    ScramblingRNTI: int
    AggregationLevel: int
    dbQam: int
    dbDmrs: int
    PayloadSizeBits: int

    @classmethod
    def from_sequence(cls, values: Sequence[Any]) -> "PdcchCfgRow":
        if len(values) != len(CFG_FIELD_NAMES):
            raise ValueError(
                f"PDCCH row has {len(values)} fields; expected {len(CFG_FIELD_NAMES)}"
            )
        return cls(*map(int, values))

    def as_sequence(self) -> tuple[int, ...]:
        return tuple(int(getattr(self, name)) for name in CFG_FIELD_NAMES)

    def as_mapping(self) -> dict[str, int]:
        return dict(zip(CFG_FIELD_NAMES, self.as_sequence(), strict=True))


@lru_cache(maxsize=1)
def _rows() -> tuple[tuple[PdcchCfgRow, ...], dict[int, PdcchCfgRow]]:
    ordered = tuple(PdcchCfgRow.from_sequence(row) for row in CFG)
    indexed = {row.caseNum: row for row in ordered}
    if len(indexed) != len(ordered):
        raise ValueError("PDCCH CFG contains duplicate case numbers")
    return ordered, indexed


def config_case_ids() -> tuple[int, ...]:
    return tuple(row.caseNum for row in _rows()[0])


def config_row(case_id: int) -> PdcchCfgRow:
    try:
        return _rows()[1][int(case_id)]
    except KeyError as error:
        raise ValueError(f"PDCCH case {case_id} is not defined") from error


def _bits(stream: Any, count: int) -> list[int]:
    return stream.payload_bits(int(count)).astype(int).tolist()


def _apply_composite_coreset_customization(
    system: Any, case_id: int, stream: Any
) -> None:
    """Apply the large MATLAB customization blocks for cases 2033--2035."""

    base = system.pdcch[0]
    if case_id == 2033:
        pdu = deepcopy(base)
        pdu.BWPSize = 273
        pdu.BWPStart = 0
        pdu.StartSymbolIndex = 0
        pdu.DurationSymbols = 1
        pdu.coresetIdx = 1
        pdu.CceRegMappingType = 0
        pdu.RegBundleSize = 6
        pdu.InterleaverSize = 0
        pdu.ShiftIndex = 0
        pdu.isCSS = 0
        pdu.coresetMap = [1] * 12
        pdu.numDlDci = 2
        pdu.idxUE = 1
        first = deepcopy(pdu.DCI[0])
        first.RNTI = 3
        first.ScramblingId = 7
        first.ScramblingRNTI = 4
        first.AggregationLevel = 4
        first.PayloadSizeBits = 45
        first.Payload = _bits(stream, 45)
        second = deepcopy(first)
        second.RNTI = 13
        second.ScramblingId = 17
        second.ScramblingRNTI = 14
        second.AggregationLevel = 2
        second.PayloadSizeBits = 37
        second.Payload = _bits(stream, 37)
        pdu.DCI = [first, second]
        system.pdcch.append(pdu)
        system.testAlloc.pdcch = 2
        system.SimCtrl.N_UE = 2
    elif case_id == 2034:
        pdus = []
        for index, (size, start, payload_size) in enumerate(
            ((72, 0, 45), (60, 72, 43), (66, 132, 41), (75, 198, 39))
        ):
            pdu = base if index == 0 else deepcopy(base)
            pdu.BWPSize = size
            pdu.BWPStart = start
            pdu.idxUE = index
            pdu.DCI[0].PayloadSizeBits = payload_size
            pdu.DCI[0].Payload = _bits(stream, payload_size)
            pdus.append(pdu)
        system.pdcch = pdus
        system.testAlloc.pdcch = 4
        system.SimCtrl.N_UE = 4
    elif case_id == 2035:
        for index in (1, 2):
            pdu = deepcopy(base)
            pdu.forceCceIndex = 1
            pdu.BWPSize = 273
            pdu.BWPStart = 0
            pdu.StartSymbolIndex = 0
            pdu.DurationSymbols = 2
            pdu.coresetIdx = index
            pdu.CceRegMappingType = 0
            pdu.RegBundleSize = 6
            pdu.InterleaverSize = 0
            pdu.ShiftIndex = 0
            pdu.isCSS = 0
            pdu.coresetMap = [1] * 18 if index == 1 else [0] * 26 + [1] * 18
            pdu.dciUL = 0 if index == 1 else 1
            pdu.numDlDci = 16
            pdu.idxUE = index
            pdu.DCI = []
            for dci_index in range(16):
                dci = deepcopy(base.DCI[0])
                dci.RNTI = dci_index + 2
                dci.ScramblingId = (dci_index + 1) * 2 + 1
                dci.ScramblingRNTI = (dci_index + 1) * 3 - 1
                dci.beta_PDCCH_1_0 = 8
                dci.powerControlOffsetSS = 1
                dci.powerControlOffsetSSProfileNR = 0
                dci.AggregationLevel = 2
                dci.cceIndex = 2 * dci_index
                dci.prcdBf = 0
                dci.seed = 0
                dci.PayloadSizeBits = 35 + int(stream.rand(1)[0] * 10 + 0.5)
                dci.Payload = _bits(stream, dci.PayloadSizeBits)
                pdu.DCI.append(dci)
            system.pdcch.append(pdu)
        system.testAlloc.pdcch = 3
        system.SimCtrl.N_UE = 3


def _pdcch_dci_placement(row, index, default_level):
    """Resolve the coupled aggregation level and optional forced CCE placement."""
    if row.numDlDci == 1:
        return row.AggregationLevel, None
    if row.caseNum in (2801, 2803, 2805, 2807, 2808, 2810, 2811):
        return 1, index
    if row.caseNum == 2802:
        if index < 14:
            return 2, 2 * index
        if index < 22:
            return 4, 4 * (index - 14) + 28
        return 8, 8 * (index - 22) + 60
    if row.caseNum in (2804, 2806):
        if index < 5:
            return 2, 2 * index
        if index < 10:
            return 4, 4 * (index - 5) + 10
        return 8, 8 * (index - 10) + 30
    return default_level, None


def _populate_pdcch_catalog_dcis(row, system, stream, pdu):
    """Populate ordered DCIs, composite CORESETs and deterministic payload draws."""
    prototype = deepcopy(pdu.DCI[0])
    pdu.DCI = []
    for index in range(pdu.numDlDci):
        dci = deepcopy(prototype) if index == 0 else struct()
        dci.RNTI = row.RNTI + index
        dci.ScramblingId = row.ScramblingId + index
        dci.ScramblingRNTI = row.ScramblingRNTI + index
        dci.AggregationLevel, cce_index = _pdcch_dci_placement(
            row, index, 2 ** ((index + 1) % 4)
        )
        dci.beta_PDCCH_1_0 = row.dbQam + 8
        dci.powerControlOffsetSS = row.dbQam / 3 + 1
        dci.powerControlOffsetSSProfileNR = row.dbQam
        dci.PayloadSizeBits = row.PayloadSizeBits + index
        dci.prcdBf = prototype.prcdBf
        dci.seed = prototype.seed
        if cce_index is not None:
            dci.cceIndex = cce_index
        if row.caseNum == 2031:
            dci.prcdBf = (index + 1) % 2 + 3
        pdu.DCI.append(dci)
        if index == 0:
            _apply_composite_coreset_customization(system, row.caseNum, stream)
        pdu = system.pdcch[0]
        dci = pdu.DCI[index]
        if 2801 <= row.caseNum <= 2811:
            dci.PayloadSizeBits = row.PayloadSizeBits
        if row.caseNum == 2809:
            dci.AggregationLevel = 1
            dci.cceIndex = index
        dci.prcdBf = pdu.DCI[0].prcdBf
        dci.seed = pdu.DCI[0].seed
        dci.Payload = _bits(stream, dci.PayloadSizeBits)
    return pdu


def _apply_pdcch_performance_and_demo_cases(row, pdu, system) -> None:
    """Apply performance-pattern CCE placement and demo CORESET maps."""
    # Performance-pattern full-cell DCI cases; force authored CCE placement.
    if 2801 <= row.caseNum <= 2808 or row.caseNum in (2810, 2811):
        pdu.forceCceIndex = 1
        pdu.coresetMap = [1] * 46
    elif row.caseNum == 2809:
        pdu.forceCceIndex = 1
        pdu.coresetMap = [1] * 6
        system.carrier.N_grid_size_mu = 106
        system.carrier.duplex = 0
        system.prach[0].configurationIndex = 198
        system.testAlloc.prach = 0
    # Demo-message cases with explicit nonzero-BWP CORESET maps.
    elif row.caseNum == 2901:
        pdu.coresetMap = [0] * 18 + [1] * 8
    elif row.caseNum == 2902:
        pdu.coresetMap = [0] * 18 + [1] * 8
    elif row.caseNum == 2903:
        pdu.coresetMap = [1] * 8
    elif row.caseNum == 2904:
        pdu.coresetMap = [0] * 27 + [1] * 15 + [0] * 3
    elif row.caseNum == 2905:
        pdu.coresetMap = [0] * 19 + [1] * 16
    elif 2906 <= row.caseNum <= 2909:
        pdu.coresetMap = [1] * 24


def _apply_pdcch_coreset_catalog_cases(row, pdu, system) -> None:
    """Apply authored CORESET maps, bandwidths and fronthaul message modes."""
    if row.caseNum == 2026:
        pdu.coresetMap = [0] * 4 + [1] * 8
    elif row.caseNum == 2027:
        pdu.coresetMap = [1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    elif row.caseNum == 2030:
        pdu.coresetMap = [1] * 32
    elif row.caseNum == 2032:
        system.SimCtrl.genTV.fhMsgMode = 2
    elif row.caseNum == 2036:
        pdu.testModel = 1
        pdu.coresetMap = [1]
    elif row.caseNum == 2037:
        system.SimCtrl.genTV.fhMsgMode = 2
        pdu.coresetMap = [1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    # Full-width CORESET maps used by batching and multi-DCI cases.
    elif row.caseNum in (2105, 2110, 2111, 2112):
        pdu.coresetMap = [1] * 32
    # Numerology-one and numerology-zero bandwidth sweeps.
    elif 2201 <= row.caseNum <= 2213 or row.caseNum == 2222:
        pdu.coresetMap = [1]
        system.carrier.N_grid_size_mu = pdu.BWPSize
    elif 2223 <= row.caseNum <= 2227:
        pdu.coresetMap = [1] * (3 if row.caseNum == 2225 else 4)
        system.carrier.N_grid_size_mu = 24 if row.caseNum == 2225 else pdu.BWPSize
    elif 2214 <= row.caseNum <= 2221:
        pdu.coresetMap = [1]
        system.carrier.N_grid_size_mu = pdu.BWPSize
        system.carrier.mu = 0
    else:
        _apply_pdcch_performance_and_demo_cases(row, pdu, system)


def _configure_pdcch_dci_beam_interfaces(system) -> None:
    """Resolve each DCI digital beam interface count and beam indices."""
    for configured in system.pdcch:
        for dci in configured.DCI:
            interfaces = (
                1
                if dci.prcdBf == 0
                else 2
                if dci.prcdBf in (1, 2, 5, 6)
                else 4
                if dci.prcdBf in range(3, 13)
                else None
            )
            if interfaces is None:
                raise ValueError("prcdBf is not supported")
            dci.digBFInterfaces = interfaces
            dci.beamIdx = list(range(1, interfaces + 1))


def build_system(
    case_id: int,
    *,
    gen_tv: bool = True,
    rel_num: int = 10000,
) -> Any:
    """Resolve every authored PDCCH configuration branch in real time."""

    row = config_row(case_id)
    system = initSysPar(
        struct(
            dl=1,
            ul=0,
            ssb=0,
            pdcch=1,
            pdsch=0,
            csirs=0,
            prach=0,
            pucch=0,
            pusch=0,
            srs=0,
            bfw=0,
        ),
        rng_seed=row.caseNum,
        rng_generator="threefry",
    )
    stream = system.SimCtrl.matlabRngStream
    system.SimCtrl.relNum = int(rel_num)
    system.SimCtrl.N_frame = 1
    if gen_tv:
        system.SimCtrl.genTV.enable = 1
        system.SimCtrl.genTV.enableUE = 0
        system.SimCtrl.genTV.genYamlCfg = 0
        system.SimCtrl.genTV.TVname = f"TVnr_{row.caseNum:04d}"
        system.SimCtrl.N_slot_run = row.slotIdx + 1
        system.SimCtrl.genTV.slotIdx = [row.slotIdx]

    pdu = system.pdcch[0]
    for name in (
        "BWPSize",
        "BWPStart",
        "StartSymbolIndex",
        "DurationSymbols",
        "coresetIdx",
        "CceRegMappingType",
        "RegBundleSize",
        "InterleaverSize",
        "ShiftIndex",
        "numDlDci",
        "isCSS",
    ):
        setattr(pdu, name, int(getattr(row, name)))
    pdu = _populate_pdcch_catalog_dcis(row=row, system=system, stream=stream, pdu=pdu)

    # Case-specific customization follows testCompGenTV_pdcch.m in case order.
    # Explicit CORESET maps and modulation-compression message modes.
    _apply_pdcch_coreset_catalog_cases(row, pdu, system)

    _configure_pdcch_dci_beam_interfaces(system)
    system.SimCtrl.oranComp.Nre_max = system.carrier.N_grid_size_mu * 12
    if row.caseNum == 2031:
        system.SimCtrl.alg.enablePrcdBf = 1
    return system


def config_manifest(case_id: int) -> dict[str, Any]:
    system = build_system(case_id, gen_tv=True)
    return {
        "configuration": to_plain(syspar_yaml_view(system)),
        "case_table_row": config_row(case_id).as_mapping(),
        "rng": {
            "family": "threefry",
            "seed": int(case_id),
            "configuration_offset": int(system.SimCtrl.matlabRngStream.offset),
        },
    }


def compliance_bypassed(case_id: int) -> bool:
    case_id = int(case_id)
    return case_id in (2031, 2035, 2036) or 2801 <= case_id <= 2811


def detection_bypassed(case_id: int) -> bool:
    return int(case_id) == 2036


__all__ = [
    "CFG",
    "CFG_FIELD_NAMES",
    "PdcchCfgRow",
    "build_system",
    "compliance_bypassed",
    "config_case_ids",
    "config_manifest",
    "config_row",
    "detection_bypassed",
]

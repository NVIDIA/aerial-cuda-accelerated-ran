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

"""Compact complete translation of the declarative ``loadFRC.m`` switch."""

from __future__ import annotations

import re

_L = {
    *(f"L1T1M{mcs:02d}B{rb:03d}" for rb in (24, 273) for mcs in range(28)),
    *(f"L2T1M{mcs:02d}B{rb:03d}" for rb in (24, 273) for mcs in (0, 9, 18, 27)),
    *(f"L1T5M{mcs:02d}B{rb:03d}" for rb in (24, 273) for mcs in range(6)),
    "L1T1M00B001",
    "L1T1M00B008",
    "L1T1M19B008",
    "L2T1M19B273",
    "L2T1M27B008",
    "L3T1M27B273",
    "L4T1M27B273",
}


_G = {
    "G-FR1-A1-5": (4, 0, 1, 51),
    "G-FR1-A2-5": (16, 0, 1, 51),
    "G-FR1-A3-10": (1, 1, 1, 106),
    "G-FR1-A3-14": (1, 1, 1, 273),
    "G-FR1-A3-24": (1, 1, 2, 106),
    "G-FR1-A3-28": (1, 1, 2, 273),
    "G-FR1-A3-31": (1, 1, 1, 25),
    "G-FR1-A3-32": (1, 1, 1, 24),
    "G-FR1-A3A-3": (5, 2, 1, 24),
    "G-FR1-A4-10": (10, 1, 1, 106),
    "G-FR1-A4-11": (10, 1, 1, 24),
    "G-FR1-A4-14": (10, 1, 1, 273),
    "G-FR1-B4-14": (10, 1, 1, 273),
    "G-FR1-A4-24": (10, 1, 2, 106),
    "G-FR1-A4-28": (10, 1, 2, 273),
    "G-FR1-A5-10": (13, 1, 1, 106),
    "G-FR1-A5-14": (13, 1, 1, 273),
}


def loadFRC(pusch_in, FRCcfg):
    profile = str(FRCcfg)
    match = re.fullmatch(r"L(\d+)T(\d+)M(\d+)B(\d+)", profile)
    if profile in _L:
        layers, table, mcs, rb = map(int, match.groups())
    elif profile in _G:
        mcs, table, layers, rb = _G[profile]
    else:
        raise ValueError("FRCcfg is not supported")
    pusch_in.mcsIndex = mcs
    pusch_in.mcsTable = table
    pusch_in.nrOfLayers = layers
    pusch_in.DmrsSymbPos = (
        [0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0]
        if profile == "G-FR1-B4-14"
        else [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0]
    )
    pusch_in.rbStart = 0
    pusch_in.rbSize = rb
    pusch_in.StartSymbolIndex = 0
    pusch_in.NrOfSymbols = 14
    return pusch_in


__all__ = ["loadFRC"]

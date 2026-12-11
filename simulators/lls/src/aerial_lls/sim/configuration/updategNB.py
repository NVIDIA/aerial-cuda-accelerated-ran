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

"""Complete translation of ``config/updategNB.m`` and local subfunctions."""

from __future__ import annotations

from copy import deepcopy

from aerial_lls.sim.configuration.initgNB import (
    _find_preamble,
    _find_ssb_symbols,
)
from aerial_lls.sim.configuration.initgNB import (
    genMac2PhyConfig as _genMac2PhyConfig,
)
from aerial_lls.sim.configuration.initgNB import (
    gNbMacSendConfigToPhy as _gNbMacSendConfigToPhy,
)
from aerial_lls.sim.configuration.initgNB import (
    gNbPhyInitConfig as _gNbPhyInitConfig,
)


def updategNB(SysPar, gNB):
    gNB.Mac = gNbMacUpdateConfig(SysPar, gNB.Mac)
    return gNB


def gNbMacUpdateConfig(SysPar, Mac):
    allocation = SysPar.testAlloc
    if allocation.ssb:
        ssb = deepcopy(SysPar.ssb)
        symbols = _find_ssb_symbols(
            fc=Mac.Config.carrier.carrierFreq,
            duplex=Mac.Config.carrier.duplex,
            case_type=ssb.caseType,
            ssb=ssb,
        )
        ssb.L_max = len(symbols)
        ssb.block_idx = 0
        if SysPar.SimCtrl.genTV.forceSlotIdxFlag:
            first = next(
                (index for index, enabled in enumerate(ssb.ssbBitMap) if enabled),
                None,
            )
            # ``find(..., 1) - 1`` is [] when the bitmap has no set bit.
            ssb.block_idx = [] if first is None else (first // 2) * 2
        Mac.Config.ssb = ssb
    for channel in ("pdcch", "pdsch", "csirs", "pucch", "pusch", "srs", "bfw"):
        if getattr(allocation, channel, 0):
            Mac.Config[channel] = deepcopy(SysPar[channel])
    if allocation.prach:
        Mac.Config.prach = [
            _find_preamble(deepcopy(item), Mac.Config.carrier, Mac.Config.table)
            for item in SysPar.prach
        ]
    Mac.tx.alloc = deepcopy(SysPar.SimCtrl.gNB.tx.alloc)
    Mac.rx.alloc = deepcopy(SysPar.SimCtrl.gNB.rx.alloc)
    return Mac


def gNbMacSendConfigToPhy(Mac):
    return _gNbMacSendConfigToPhy(Mac)


def genMac2PhyConfig(MacConfig, configType):
    return _genMac2PhyConfig(MacConfig, configType)


def gNbPhyInitConfig(FAPIconfig, SysPar):
    return _gNbPhyInitConfig(FAPIconfig, SysPar)

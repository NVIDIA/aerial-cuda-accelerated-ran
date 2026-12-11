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

"""Line-by-line translation seed for ``nr_matlab/config/cfgPucch.m``."""

from __future__ import annotations

from aerial_lls.interop.matlab.structure import struct


def cfgPucch() -> struct:
    """Create PUCCH defaults mirroring ``cfgPucch.m``."""

    pucch = struct()
    pucch.BWPSize = 273
    pucch.BWPStart = 0
    pucch.RNTI = 46
    pucch.FormatType = 0
    pucch.multiSlotTxIndicator = 0
    pucch.pi2Bpsk = 0
    pucch.maxCodeRate = 0
    pucch.prbStart = 1
    pucch.prbSize = 1
    pucch.startSym = 0
    pucch.nSym = 8
    pucch.freqHopFlag = 1
    pucch.secondHopPRB = 200
    pucch.groupHopFlag = 1
    pucch.sequenceHopFlag = 0
    pucch.hoppingId = 100
    pucch.cs0 = 2
    pucch.dataScramblingId = 0
    pucch.tOCCidx = 0
    pucch.PreDftOccIdx = 0
    pucch.PreDftOccLen = 0
    pucch.AddDmrsFlag = 0
    pucch.DmrsScramblingId = 0
    pucch.DMRScyclicshift = 0
    pucch.digBFInterfaces = 4
    pucch.beamIdx = [1, 2, 3, 4]
    pucch.SRFlag = 1
    pucch.BitLenHarq = 0
    pucch.BitLenSr = 0
    pucch.BitLenCsiPart1 = 0
    pucch.positiveSR = 0
    pucch.DTX = 0
    pucch.idxUE = 0
    pucch.DTXthreshold = 1
    pucch.rank = 1
    pucch.rankBitOffset = 0
    pucch.rankBitSize = 2
    pucch.UciP1ToP2Crpd = struct(numPart2s=0)
    return pucch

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

"""Line-by-line translation seed for ``nr_matlab/config/cfgPdcch.m``."""

from __future__ import annotations

from aerial_lls.interop.matlab.payload import MatlabRngStream
from aerial_lls.interop.matlab.structure import struct


def cfgPdcch(rng_stream: MatlabRngStream) -> struct:
    """Create PDCCH defaults mirroring ``cfgPdcch.m``."""

    pdcch = struct()
    pdcch.BWPSize = 273
    pdcch.BWPStart = 0
    pdcch.StartSymbolIndex = 0
    pdcch.DurationSymbols = 2
    pdcch.coresetIdx = 1
    pdcch.coresetMap = [1, 1, 1, 1, 1, 1, 1, 1]
    pdcch.CceRegMappingType = 0
    pdcch.RegBundleSize = 6
    pdcch.InterleaverSize = 2
    pdcch.ShiftIndex = 1
    pdcch.precoderGranularity = 0
    pdcch.numDlDci = 1
    pdcch.testModel = 0
    pdcch.isCSS = 0
    pdcch.forceCceIndex = 0
    pdcch.DCI = []
    for idxDCI in range(1, pdcch.numDlDci + 1):
        DCI = struct()
        DCI.RNTI = idxDCI * 3
        DCI.ScramblingId = idxDCI * 7
        DCI.ScramblingRNTI = DCI.RNTI + 1
        DCI.beta_PDCCH_1_0 = 8
        DCI.powerControlOffsetSS = 1
        DCI.powerControlOffsetSSProfileNR = 0
        DCI.AggregationLevel = 1
        DCI.cceIndex = idxDCI - 1
        DCI.PayloadSizeBits = 45
        DCI.prcdBf = 0
        DCI.digBFInterfaces = 1
        DCI.beamIdx = 1
        DCI.seed = 0
        DCI.Payload = rng_stream.payload_bits(DCI.PayloadSizeBits).astype(int).tolist()
        pdcch.DCI.append(DCI)
    pdcch.dciUL = 0
    pdcch.idxUE = 0
    return pdcch

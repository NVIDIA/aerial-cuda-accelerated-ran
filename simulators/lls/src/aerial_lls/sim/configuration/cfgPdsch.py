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

"""Line-by-line translation seed for ``nr_matlab/config/cfgPdsch.m``."""

from __future__ import annotations

from aerial_lls.interop.matlab.structure import struct


def cfgPdsch():
    pdsch = struct()
    pdsch.pduBitmap = 0
    pdsch.BWPSize = 273
    pdsch.BWPStart = 0
    pdsch.RNTI = 46
    pdsch.NrOfCodewords = 1
    pdsch.targetCodeRate = 0
    pdsch.qamModOrder = 0
    pdsch.TBSize = 0
    pdsch.mcsIndex = 27
    pdsch.mcsTable = 1
    pdsch.rvIndex = 0
    pdsch.dataScramblingId = 40
    pdsch.nrOfLayers = 4
    pdsch.portIdx = list(range(pdsch.nrOfLayers))
    pdsch.transmissionScheme = 0
    pdsch.refPoint = 0
    pdsch.DmrsSymbPos = [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    pdsch.DmrsMappingType = 0
    pdsch.dmrsConfigType = 0
    pdsch.DmrsScramblingId = 40
    pdsch.SCID = 0
    pdsch.numDmrsCdmGrpsNoData = 2
    pdsch.resourceAlloc = 1
    pdsch.rbBitmap = [255] * 34 + [1, 0]
    pdsch.rbStart = 120
    pdsch.rbSize = 100
    pdsch.VRBtoPRBMapping = 0
    pdsch.StartSymbolIndex = 2
    pdsch.NrOfSymbols = 10
    pdsch.prcdBf = 0
    pdsch.digBFInterfaces = 4
    pdsch.beamIdx = [1, 2, 3, 4]
    pdsch.powerControlOffset = 8
    pdsch.powerControlOffsetSS = 1
    pdsch.IsLastCbPresent = 0
    pdsch.isInlineTbCrc = 0
    pdsch.dlTbCrc = 0
    pdsch.testModel = 0
    pdsch.I_LBRM = 1
    pdsch.maxLayers = 4
    pdsch.maxQm = 8
    pdsch.n_PRB_LBRM = 273
    pdsch.Xtf_remap = []
    pdsch.seed = 0
    pdsch.payload = []
    pdsch.idxUE = 0
    pdsch.idxUeg = 0
    pdsch.nlAbove16 = 0
    return pdsch

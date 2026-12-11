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

"""Line-by-line translation seed for ``nr_matlab/config/cfgPusch.m``."""

from __future__ import annotations

from aerial_lls.interop.matlab.structure import struct


def cfgPusch(SimCtrl):
    """Create the default PUSCH configuration struct."""

    pusch = struct()
    pusch.pduBitmap = 1
    pusch.BWPSize = 273
    pusch.BWPStart = 0
    pusch.RNTI = 46
    pusch.NrOfCodewords = 1
    pusch.pi2BPSK = 0
    pusch.targetCodeRate = 0
    pusch.qamModOrder = 0
    pusch.TBSize = 0
    pusch.mcsIndex = 27
    pusch.mcsTable = 1
    pusch.rvIndex = 0
    pusch.newDataIndicator = 1
    pusch.harqProcessID = 0
    pusch.TransformPrecoding = 1
    pusch.dataScramblingId = 41
    pusch.nrOfLayers = 1
    pusch.portIdx = list(range(pusch.nrOfLayers))
    pusch.DmrsSymbPos = [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    pusch.DmrsMappingType = 0
    pusch.dmrsConfigType = 0
    pusch.DmrsScramblingId = 41
    pusch.puschIdentity = 0
    pusch.SCID = 0
    pusch.numDmrsCdmGrpsNoData = 2
    pusch.resourceAlloc = 1
    pusch.rbBitmap = []
    pusch.rbStart = 120
    pusch.rbSize = 100
    pusch.VRBtoPRBMapping = 0
    pusch.FrequencyHopping = 0
    pusch.txDirectCurrentLocation = 0
    pusch.uplinkFrequencyShift7p5khz = 0
    pusch.StartSymbolIndex = 0
    pusch.NrOfSymbols = 8
    pusch.prcdBf = 0
    pusch.I_LBRM = 0
    pusch.maxLayers = 4
    pusch.maxQm = 8
    pusch.n_PRB_LBRM = 273
    pusch.digBFInterfaces = 4
    pusch.beamIdx = [1, 2, 3, 4]
    pusch.seed = 0
    pusch.payload = []
    pusch.idxUE = 0
    pusch.idxUeg = 0
    pusch.harqAckBitLength = 0
    pusch.harqPayload = []
    pusch.csiPart1BitLength = 0
    pusch.csiPart1Payload = []
    pusch.csiPart2Payload = []
    pusch.alphaScaling = 3
    pusch.betaOffsetHarqAck = 0
    pusch.betaOffsetCsi1 = 0
    pusch.betaOffsetCsi2 = 0
    pusch.rank = 1
    pusch.rankBitOffset = 0
    pusch.rankBitSize = 2
    pusch.DTXthreshold = 1
    pusch.groupOrSequenceHopping = 0
    pusch.flagCsiPart2 = 0
    pusch.part2SizeMapping = [5, 5, 4, 4]
    pusch.prgSize = 273
    pusch.enable_prg_chest = 0
    pusch.csiPart2BitLength = 255

    max_num_csi1_prm = SimCtrl.MAX_NUM_CSI1_PRM
    max_num_csi2_reports = SimCtrl.MAX_NUM_CSI2_REPORTS
    pusch.calcCsi2Size_csi2MapIdx = [0] * max_num_csi2_reports
    pusch.calcCsi2Size_nPart1Prms = [0] * max_num_csi2_reports
    pusch.calcCsi2Size_prmOffsets = [0] * (max_num_csi1_prm * max_num_csi2_reports)
    pusch.calcCsi2Size_prmSizes = [0] * (max_num_csi1_prm * max_num_csi2_reports)
    pusch.calcCsi2Size_prmValues = [0] * (max_num_csi1_prm * max_num_csi2_reports)
    pusch.nCsi2Reports = 0
    pusch.foForgetCoeff = 0.0
    pusch.foCompensationBuffer = 1.0
    pusch.ldpcEarlyTerminationPerUe = 0
    pusch.ldpcMaxNumItrPerUe = 10
    return pusch

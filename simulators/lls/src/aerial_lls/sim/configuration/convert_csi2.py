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

"""Complete translation of ``pxsch/convert_CSI2_prms_from_FAPI_02_to_04.m``."""

from __future__ import annotations

import numpy as np


def convert_CSI2_prms_from_FAPI_02_to_04(SysPar):
    max_num_csi1_prm = int(SysPar.SimCtrl.MAX_NUM_CSI1_PRM)
    max_num_csi2_reports = int(SysPar.SimCtrl.MAX_NUM_CSI2_REPORTS)
    for pusch in SysPar.pusch:
        is_csi2_present = int(pusch.pduBitmap) & (1 << 5)
        if SysPar.SimCtrl.enable_multi_csiP2_fapiv3 == 0 and is_csi2_present > 0:
            map_indices = np.zeros((max_num_csi2_reports, 1), dtype=float)
            part1_counts = np.zeros((max_num_csi2_reports, 1), dtype=float)
            offsets = np.zeros((max_num_csi1_prm, max_num_csi2_reports), dtype=float)
            sizes = np.zeros_like(offsets)
            values = np.zeros_like(offsets)
            map_indices[0, 0] = 0
            part1_counts[0, 0] = 1
            offsets[0, 0] = pusch.rankBitOffset
            sizes[0, 0] = pusch.rankBitSize
            values[0, 0] = pusch.rank - 1
            pusch.calcCsi2Size_csi2MapIdx = map_indices.reshape(-1, order="F")
            pusch.calcCsi2Size_nPart1Prms = part1_counts.reshape(-1, order="F")
            pusch.calcCsi2Size_prmOffsets = offsets.reshape(-1, order="F")
            pusch.calcCsi2Size_prmSizes = sizes.reshape(-1, order="F")
            pusch.calcCsi2Size_prmValues = values.reshape(-1, order="F")
            pusch.nCsi2Reports = 1
            pusch.flagCsiPart2 = 65535
    return SysPar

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

"""Line-by-line translation seed for ``nr_matlab/fhComp/initFhMsgParams.m``."""

from __future__ import annotations

from aerial_lls.interop.matlab.structure import struct


def initFhMsgParams(sectionType: int, extType: int):
    if sectionType != 1:
        raise ValueError("sectionType is not supported ...")

    fhMsgParams = struct()
    fhMsgParams.startSymbolid = 0
    fhMsgParams.sectionType = sectionType
    fhMsgParams.rb = 0
    fhMsgParams.symInc = 0
    fhMsgParams.startPrbc = 0
    fhMsgParams.numPrbc = 0
    fhMsgParams.reMask = [1] * 12
    fhMsgParams.udIqWidth = 0
    fhMsgParams.udCompMeth = 0
    fhMsgParams.extType = extType
    if extType == 4:
        fhMsgParams.csf = 1
        fhMsgParams.modCompScaler = 1
    elif extType == 5:
        fhMsgParams.mcScaleReMask = [[1] * 12, [1] * 12]
        fhMsgParams.csf = [1, 1]
        fhMsgParams.mcScaleOffset = [1, 1]
    elif extType != 0:
        raise ValueError("extType is not supported ...")
    fhMsgParams.csiRsCompression = 0
    return fhMsgParams

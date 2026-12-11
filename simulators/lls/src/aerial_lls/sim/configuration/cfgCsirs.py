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

"""Line-by-line translation seed for ``nr_matlab/config/cfgCsirs.m``."""

from __future__ import annotations

from aerial_lls.interop.matlab.structure import struct


def cfgCsirs() -> struct:
    csirs = struct()
    csirs.BWPSize = 273
    csirs.BWPStart = 0
    csirs.StartRB = 100
    csirs.NrOfRBs = 52
    csirs.CSIType = 1
    csirs.Row = 3
    csirs.FreqDomain = [1] * 12
    csirs.SymbL0 = 0
    csirs.SymbL1 = 10
    csirs.CDMType = 1
    csirs.FreqDensity = 0
    csirs.ScrambId = 0
    csirs.prcdBf = 0
    csirs.digBFInterfaces = 2
    csirs.beamIdx = [1, 2]
    csirs.powerControlOffset = 8
    csirs.powerControlOffsetSS = 1
    csirs.idxUE = 0
    return csirs

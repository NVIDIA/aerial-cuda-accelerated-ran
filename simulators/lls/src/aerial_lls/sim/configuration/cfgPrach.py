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

"""Line-by-line translation seed for ``nr_matlab/config/cfgPrach.m``."""

from __future__ import annotations

from aerial_lls.interop.matlab.structure import struct


def cfgPrach() -> struct:
    """Create PRACH defaults mirroring ``cfgPrach.m``."""

    prach = struct()
    prach.configurationIndex = 158
    prach.restrictedSet = 0
    prach.rootSequenceIndex = 0
    prach.zeroCorrelationZone = 10
    prach.n_RA_start = 0
    prach.msg1_FDM = 1
    prach.N_nc = 1
    prach.prmbIdx = 10
    prach.ssbIdx = 0
    prach.digBFInterfaces = 4
    prach.beamIdx = [1, 2, 3, 4]
    prach.betaPrach = 1
    prach.allSubframes = 0
    prach.force_thr0 = 0
    prach.idxUE = 0
    return prach

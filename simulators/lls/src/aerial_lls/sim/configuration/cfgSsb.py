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

"""Line-by-line translation seed for ``nr_matlab/config/cfgSsb.m``."""

from __future__ import annotations

from aerial_lls.interop.matlab.payload import MatlabRngStream
from aerial_lls.interop.matlab.structure import struct


def cfgSsb(rng_stream: MatlabRngStream) -> struct:
    """Create SSB defaults mirroring ``nr_matlab/config/cfgSsb.m``."""

    ssb = struct()
    ssb.ssbSubcarrierOffset = 12
    ssb.SsbOffsetPointA = 6
    ssb.periodFrame = 1
    ssb.caseType = "case_C"
    ssb.n_hf = 0
    ssb.prcdBf_vec = [0, 0, 0, 0]
    ssb.digBFInterfaces_0 = 1
    ssb.beamIdx_0 = 1
    ssb.digBFInterfaces_1 = 1
    ssb.beamIdx_1 = 2
    ssb.digBFInterfaces_2 = 1
    ssb.beamIdx_2 = 3
    ssb.digBFInterfaces_3 = 1
    ssb.beamIdx_3 = 4
    ssb.betaPss = 0
    ssb.seed = 0
    ssb.mib = rng_stream.payload_bits(24).astype(int).tolist()
    ssb.cfgTx = 1
    ssb.L_max = 8
    ssb.symIdxInFrame = [2, 8, 16, 22, 30, 36, 44, 50]
    ssb.ssbBitMap = [0, 1, 0, 0, 0, 0, 0, 0]
    ssb.idxUE = 0
    return ssb

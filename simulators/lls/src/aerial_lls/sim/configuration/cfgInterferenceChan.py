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

"""Line-by-line translation seed for ``nr_matlab/config/cfgInterferenceChan.m``."""

from __future__ import annotations

from aerial_lls.interop.matlab.structure import struct


def cfgInterferenceChan() -> struct:
    """Create interference channel defaults mirroring ``cfgInterferenceChan.m``."""

    Interf_Chan = struct()
    Interf_Chan.type = "AWGN"
    Interf_Chan.DelayProfile = "CDL-A"
    Interf_Chan.DelaySpread = 30e-9
    Interf_Chan.MaximumDopplerShift = 10
    Interf_Chan.CDL_updateRateType = "perSample"
    Interf_Chan.gNB_AntPolarizationAngles = [45, -45]
    Interf_Chan.UE_AntPolarizationAngles = [45, -45]
    Interf_Chan.gNB_AntArraySize = [1, 2, 2]
    Interf_Chan.UE_AntArraySize = [1, 1, 2]
    Interf_Chan.gNB_AntPattern = "38.901"
    Interf_Chan.UE_AntPattern = "isotropic"
    Interf_Chan.MIMOCorrelation = "Low"
    Interf_Chan.SIR = 40
    Interf_Chan.delay = 0
    Interf_Chan.CFO = 0
    Interf_Chan.model_source = "MATLAB5Gtoolbox"
    Interf_Chan.simplifiedDelayProfile = 1
    Interf_Chan.gain = 1
    return Interf_Chan

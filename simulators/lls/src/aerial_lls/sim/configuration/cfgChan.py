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

"""Line-by-line translation seed for ``nr_matlab/config/cfgChan.m``."""

from __future__ import annotations

from aerial_lls.interop.matlab.structure import struct


def cfgChan():
    """Create the default 5GModel channel configuration."""

    Chan = struct()
    Chan.type = "AWGN"
    Chan.DelayProfile = "CDL-A"
    Chan.DelaySpread = 30e-9
    Chan.MaximumDopplerShift = 10
    Chan.CDL_updateRateType = "perSample"
    Chan.gNB_AntPolarizationAngles = [45, -45]
    Chan.UE_AntPolarizationAngles = [45, -45]
    Chan.gNB_AntArraySize = [1, 2, 2]
    Chan.UE_AntArraySize = [1, 1, 2]
    Chan.gNB_AntPattern = "38.901"
    Chan.UE_AntPattern = "isotropic"
    Chan.gNB_AntSpacing = [0.5, 0.5]
    Chan.UE_AntSpacing = [0.5, 0.5]
    Chan.MIMOCorrelation = "Low"
    Chan.CDL_DPA = []
    Chan.CDL_PCP = []

    Chan.SNR = 40
    Chan.delay = 0.0
    Chan.CFO = 0
    Chan.model_source = "custom"
    Chan.simplifiedDelayProfile = 1
    Chan.gain = 1
    return Chan

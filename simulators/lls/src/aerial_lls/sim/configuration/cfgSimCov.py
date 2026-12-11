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

"""Complete translation of ``nr_matlab/config/cfgSimCov.m``."""

from __future__ import annotations

import numpy as np

from aerial_lls.interop.matlab.structure import struct

SimCov = None


def cfgSimCov(*_reserved):
    global SimCov
    if not isinstance(SimCov, dict):
        SimCov = struct(doCodeCoverage=0)
        if SimCov.doCodeCoverage == 1:
            SimCov.pxsch = struct()
            SimCov.pxsch.Zc_finder = struct(
                count=np.zeros((51, 1)),
                mcsTable=np.zeros((51, 1)),
                mcsIndex=np.zeros((51, 1)),
                nrb=np.zeros((51, 1)),
                nsym=np.zeros((51, 1)),
            )
    return SimCov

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

"""Line-by-line translation seed for ``nr_matlab/standalone/standalone_uci_polar/derive_polarUciSegPrms.m``."""

from __future__ import annotations

import math

from aerial_lls.interop.matlab.structure import struct


def derive_polarUciSegPrms(A_seg, E_seg):
    A_seg = int(A_seg)
    E_seg = int(E_seg)
    polarUciSegPrms = struct()
    polarUciSegPrms.A_seg = A_seg
    polarUciSegPrms.E_seg = E_seg
    polarUciSegPrms.nCrcBits = 6 if A_seg <= 19 else 11

    if ((A_seg >= 360) and (E_seg >= 1088)) or (A_seg >= 1013):
        polarUciSegPrms.nCbs = 2
        polarUciSegPrms.K_cw = math.ceil(A_seg / 2) + polarUciSegPrms.nCrcBits
        polarUciSegPrms.E_cw = math.floor(E_seg / 2)
        polarUciSegPrms.zeroInsertFlag = A_seg % 2
    else:
        polarUciSegPrms.nCbs = 1
        polarUciSegPrms.K_cw = A_seg + polarUciSegPrms.nCrcBits
        polarUciSegPrms.E_cw = E_seg
        polarUciSegPrms.zeroInsertFlag = 0

    n_temp = math.ceil(math.log2(polarUciSegPrms.E_cw)) - 1
    if (polarUciSegPrms.E_cw <= 9 / 8 * 2**n_temp) and (
        polarUciSegPrms.K_cw / polarUciSegPrms.E_cw <= 9 / 16
    ):
        n_1 = n_temp
    else:
        n_1 = n_temp + 1

    n_2 = math.ceil(math.log2(polarUciSegPrms.K_cw * 8))
    n_min = 5
    n_max = 10
    polarUciSegPrms.n_cw = max(min(n_1, n_2, n_max), n_min)
    polarUciSegPrms.N_cw = 2**polarUciSegPrms.n_cw
    return polarUciSegPrms

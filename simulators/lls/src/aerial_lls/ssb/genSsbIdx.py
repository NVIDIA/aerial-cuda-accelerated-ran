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

"""Complete translation of ``ssb/genSsbIdx.m`` (function ``genSsbIdx_r001``)."""

import numpy as np

from aerial_lls.interop.matlab.structure import struct


def genSsbIdx_r001(N_id):
    pss_idx = np.arange(56, 183)
    sss_idx = pss_idx + 480
    basic_dmrs = np.array([0, 4, 8]) + int(N_id) % 4
    basic_qam = np.delete(np.arange(12), basic_dmrs)
    dmrs, qam = [], []
    for rb in range(20):
        dmrs.extend(basic_dmrs + 12 * rb + 240)
        qam.extend(basic_qam + 12 * rb + 240)
    for rb in range(4):
        dmrs.extend(basic_dmrs + 12 * rb + 480)
        qam.extend(basic_qam + 12 * rb + 480)
    for rb in range(4):
        dmrs.extend(basic_dmrs + 12 * rb + 480 + 192)
        qam.extend(basic_qam + 12 * rb + 480 + 192)
    for rb in range(20):
        dmrs.extend(basic_dmrs + 12 * rb + 720)
        qam.extend(basic_qam + 12 * rb + 720)
    return struct(
        dmrs_idx=np.asarray(dmrs),
        qam_idx=np.asarray(qam),
        pss_idx=pss_idx,
        sss_idx=sss_idx,
    )


genSsbIdx = genSsbIdx_r001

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

"""Complete translation of ``fhComp/loadCapSamp.m``."""

import numpy as np

from aerial_lls.fronthaul.dec2fp16 import dec2fp16
from aerial_lls.fronthaul.oranCalcBeta import oranCalcBeta
from aerial_lls.fronthaul.oranDecompress import oranDecompress


def loadCapSamp(
    capFileName,
    sim_is_uplink,
    iqWidth,
    FSOffset,
    Ref_c,
    total_num_REs,
    max_amp_ul,
    Nprb,
    Nsym,
    Nant,
):
    Nprb, Nsym, Nant = int(Nprb), int(Nsym), int(Nant)
    if 9 <= iqWidth <= 14:
        raw = np.loadtxt(capFileName, dtype=str)
        packed = np.asarray([int(x, 16) for x in raw.reshape(-1)], dtype=np.uint8)
        block = iqWidth * 24 // 8 + 1
        required = int(Nprb * block * Nsym * Nant)
        packed = np.pad(packed, (0, max(0, required - packed.size)))
        beta = oranCalcBeta(
            sim_is_uplink=sim_is_uplink,
            iqWidth=iqWidth,
            FSOffset=FSOffset,
            Ref_c=Ref_c,
            Nre_max=total_num_REs,
            max_amp_ul=max_amp_ul,
        )
        if sim_is_uplink == 0:
            beta = 1 / beta
        return oranDecompress(
            cSamples_uint8=packed,
            iqWidth=iqWidth,
            Nprb=Nprb,
            Nsym=Nsym,
            Nant=Nant,
            beta_scale=beta,
        )
    # PURE_CSV is hard-coded true in MATLAB, so its dead binary-fp16 branch
    # remains below as a separately callable mapping for structural fidelity.
    values = np.loadtxt(capFileName, delimiter=",")
    complex_values = values[:, 0] + 1j * values[:, 1]
    return complex_values.reshape((Nprb * 12, Nsym, Nant), order="F")


def loadCapSamp_binary_fp16(capFileName, Nprb, Nsym, Nant):
    raw = np.loadtxt(capFileName, dtype=str)
    packed = np.asarray([int(x, 16) for x in raw.reshape(-1)], dtype=np.uint8)
    bits = "".join(f"{int(x):08b}" for x in packed)
    words = np.asarray(
        [int(bits[i : i + 16], 2) for i in range(0, len(bits), 16)], dtype=np.uint16
    )
    # MATLAB swaps the two bytes before half decoding.
    words = ((words & 0xFF) << 8) | (words >> 8)
    values = dec2fp16(words)
    output = values[0::2] + 1j * values[1::2]
    return output.reshape((Nprb * 12, Nant, Nsym), order="F").transpose(0, 2, 1)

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

"""Line-by-line translation of ``deriveF3UciSeqTxSize.m``."""

from __future__ import annotations

import math

import numpy as np

from aerial_lls.interop.matlab.structure import struct

_TIME_ALLOCATION = {
    5: ([1, 2, 4], [0, 3]),
    6: ([0, 2, 3, 5], [1, 4]),
    7: ([0, 2, 3, 5, 6], [1, 4]),
    8: ([0, 2, 3, 4, 6, 7], [1, 5]),
    9: ([0, 2, 3, 4, 5, 7, 8], [1, 6]),
}
_NORMAL = {
    10: ([0, 1, 3, 4, 5, 6, 8, 9], [2, 7]),
    11: ([0, 1, 3, 4, 5, 6, 8, 9, 10], [2, 7]),
    12: ([0, 1, 3, 4, 5, 6, 7, 9, 10, 11], [2, 8]),
    13: ([0, 1, 3, 4, 5, 6, 7, 8, 10, 11, 12], [2, 9]),
    14: ([0, 1, 2, 4, 5, 6, 7, 8, 9, 11, 12, 13], [3, 10]),
}
_ADDITIONAL = {
    10: ([0, 2, 4, 5, 7, 9], [1, 3, 6, 8]),
    11: ([0, 2, 4, 5, 7, 8, 10], [1, 3, 6, 9]),
    12: ([0, 2, 3, 5, 6, 8, 9, 11], [1, 4, 7, 10]),
    13: ([0, 2, 3, 5, 6, 8, 9, 10, 12], [1, 4, 7, 11]),
    14: ([0, 2, 3, 4, 6, 7, 9, 10, 11, 13], [1, 5, 8, 12]),
}


def deriveF3UciSeqTxSize(
    BitLenSr,
    BitLenHarq,
    BitLenCsiPart1,
    BitLenCsiPart2,
    freqHopFlag,
    AddDmrsFlag,
    maxCodeRate,
    pi2Bpsk,
    nSym,
    nPrb,
):
    n_sym = int(nSym)
    if n_sym == 4:
        data, dmrs = ([1, 3], [0, 2]) if int(freqHopFlag) else ([0, 2, 3], [1])
    elif n_sym in _TIME_ALLOCATION:
        data, dmrs = _TIME_ALLOCATION[n_sym]
    elif n_sym in _NORMAL:
        data, dmrs = (_ADDITIONAL if int(AddDmrsFlag) else _NORMAL)[n_sym]
    else:
        raise ValueError(f"nSym = {n_sym} not supported")
    segment = np.asarray(
        [int(BitLenHarq) + int(BitLenSr) + int(BitLenCsiPart1), int(BitLenCsiPart2)],
        dtype=int,
    )
    crc = 0 if segment[0] <= 11 else 6 if segment[0] <= 19 else 11
    bits_per_re = 1 if int(pi2Bpsk) else 2
    total = bits_per_re * 12 * len(data) * int(nPrb)
    rates = (0.08, 0.15, 0.25, 0.35, 0.45, 0.60, 0.80)
    rate = rates[int(maxCodeRate)]
    encoded = np.zeros(2, dtype=int)
    if segment[1] <= 0:
        encoded[0] = total
    else:
        encoded[0] = min(
            total, math.ceil((segment[0] + crc) / rate / bits_per_re) * bits_per_re
        )
        encoded[1] = total - encoded[0]
    return struct(
        A_seg=segment,
        E_seq=encoded,
        pi2Bpsk=int(pi2Bpsk),
        nSymData=len(data),
        nBitsPerRe=bits_per_re,
        nSC=12 * int(nPrb),
        prbSize=int(nPrb),
        AddDmrsFlag=int(AddDmrsFlag),
        freqHopFlag=int(freqHopFlag),
        SetSymData=np.asarray(data, dtype=int),
        SetSymDmrs=np.asarray(dmrs, dtype=int),
    )


__all__ = ["deriveF3UciSeqTxSize"]

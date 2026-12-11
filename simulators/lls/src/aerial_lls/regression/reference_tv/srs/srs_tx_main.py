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

"""Reference SRS TX path for compatibility TVs."""

from copy import deepcopy

import numpy as np

from .derive_srsPdu import derive_srsPdu
from .srs_tx_kernel import srs_tx_kernel


def srs_tx_main(gnb, srs):
    parameters = [derive_srsPdu(pdu, srs.symIdx) for pdu in srs.pdu_cell]
    combs = []
    for resource, item in enumerate(parameters):
        if item.cyclicShift >= 6 and item.numAntPorts == 4 and item.combSize == 4:
            first = deepcopy(item)
            first.numAntPorts = 2
            first.portMapping = [0, 2]
            first.resIdx = resource
            second = deepcopy(item)
            second.numAntPorts = 2
            second.cyclicShift = (second.cyclicShift + 3) % 12
            second.combOffset = (second.combOffset + 2) % 4
            second.portMapping = [1, 3]
            second.resIdx = resource
            combs.extend((first, second))
        else:
            comb = deepcopy(item)
            comb.portMapping = list(range(int(comb.numAntPorts)))
            comb.resIdx = resource
            combs.append(comb)
    signal = np.zeros(
        (4, int(gnb.Nf), int(srs.nSym), int(srs.nRes)), dtype=np.complex128
    )
    for comb in combs:
        signal = srs_tx_kernel(signal, comb)
    return signal


__all__ = ["srs_tx_main"]

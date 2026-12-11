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

"""Derive the standalone SRS compatibility PDU."""

import math

import numpy as np

from aerial_lls.common.table_loader import loadTable
from aerial_lls.interop.matlab.structure import struct


def derive_srsPdu(combPdu, symIdx, table=None):
    symbols = np.asarray(symIdx).reshape(-1)
    matches = np.flatnonzero(symbols == int(combPdu.timeStartPosition))
    if matches.size == 0:
        raise ValueError("SRS start symbol is not present in the slot SRS symbol list")
    start_sym = int(matches[0])
    n_sym = (1, 2, 4)[int(combPdu.numSymbols)]

    table = table or loadTable()
    bandwidth_table = np.asarray(table.srs_BW_table)
    config = int(combPdu.configIndex)
    bandwidth = int(combPdu.bandwidthIndex)
    n_prb = int(bandwidth_table[config, 2 * bandwidth])
    n_b = int(bandwidth_table[config, 2 * bandwidth + 1])
    start_prb = int(combPdu.frequencyShift)
    for _b in range(bandwidth + 1):
        nb = math.floor(4 * int(combPdu.frequencyPosition) / n_prb) % n_b
        start_prb += nb * n_prb

    comb_size = (2, 4)[int(combPdu.combSize)]
    n_sc_prb = 12 // comb_size
    n_srs = n_sc_prb * n_prb
    primes = np.asarray(table.srsPrimes).reshape(-1)
    n_zc = int(primes[primes < n_srs][-1])
    u = int(combPdu.sequenceId) % 30
    q_bar = n_zc * (u + 1) / 31
    q = math.floor(q_bar + 0.5)
    num_ports = (1, 2, 4)[int(combPdu.numAntPorts)]
    return struct(
        startPrb=start_prb,
        nPrb=n_prb,
        startSym=start_sym,
        nSym=n_sym,
        combSize=comb_size,
        nScPrb=n_sc_prb,
        combOffset=int(combPdu.combOffset),
        N_zc=n_zc,
        q=q,
        cyclicShift=int(combPdu.cyclicShift),
        numAntPorts=num_ports,
    )


__all__ = ["derive_srsPdu"]

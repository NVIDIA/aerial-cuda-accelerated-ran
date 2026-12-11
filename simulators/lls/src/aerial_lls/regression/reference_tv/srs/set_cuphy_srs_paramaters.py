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

"""Build cuPHY parameters for standalone SRS compatibility TVs."""

import math

import numpy as np

from aerial_lls.common.table_loader import loadTable
from aerial_lls.interop.matlab.structure import struct


def set_cuphy_srs_paramaters(gnb, srs, srsChEst):
    n_srs = 3 * 272
    primes = np.asarray(loadTable().srsPrimes).reshape(-1)
    n_zc = int(primes[primes < n_srs][-1])
    u = int(srs.pdu_cell[0].sequenceId) % 30
    q_bar = n_zc * (u + 1) / 31
    q = math.floor(q_bar + 0.5)
    return struct(
        Lgnb=int(gnb.L),
        nUe=8,
        nPrb=int(gnb.Nf) // 12,
        scs=float(gnb.df),
        nSym=2,
        symIdx=list(srs.symIdx),
        N_zc=n_zc,
        q=q,
        delaySpread=float(srsChEst.delaySpread),
        nPrbPerThreadBlock=int(srsChEst.nPrbPerThreadBlock),
    )


__all__ = ["set_cuphy_srs_paramaters"]

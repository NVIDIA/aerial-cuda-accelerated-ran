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

"""Reference SRS TX kernel for compatibility TVs."""

import numpy as np


def srs_tx_kernel(s_tx, combPar):
    n_srs = int(combPar.nPrb) * int(combPar.nScPrb)
    indices = np.arange(n_srs, dtype=np.int64)
    zc_indices = indices % int(combPar.N_zc)
    zc = np.exp(
        -1j * np.pi * int(combPar.q) * zc_indices * (zc_indices + 1) / int(combPar.N_zc)
    )
    cs_max = 8 if int(combPar.combSize) == 2 else 12
    sequences = np.zeros((n_srs, int(combPar.numAntPorts)), dtype=np.complex128)
    for port in range(int(combPar.numAntPorts)):
        cyclic_shift = (
            int(combPar.cyclicShift) + cs_max * port / int(combPar.numAntPorts)
        ) % cs_max
        alpha = 2 * np.pi * cyclic_shift / cs_max
        sequences[:, port] = np.exp(1j * alpha * indices) * zc

    frequency = (
        12 * int(combPar.startPrb)
        + np.arange(0, 12 * int(combPar.nPrb), int(combPar.combSize))
        + int(combPar.combOffset)
    )
    times = np.arange(int(combPar.startSym), int(combPar.startSym + combPar.nSym))
    ports = np.asarray(combPar.portMapping, dtype=int).reshape(-1)
    resource = int(combPar.resIdx)
    for local_port, port in enumerate(ports):
        s_tx[port, frequency[:, None], times[None, :], resource] = sequences[
            :, local_port, None
        ]
    return s_tx


__all__ = ["srs_tx_kernel"]

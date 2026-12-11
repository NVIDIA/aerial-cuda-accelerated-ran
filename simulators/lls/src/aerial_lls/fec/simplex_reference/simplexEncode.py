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

"""Line-by-line translation seed for ``nr_matlab/standalone/standalone_simplex/simplexEncode.m``."""

from __future__ import annotations


def simplexEncode(payload, K, E, Qm):
    np = _import_numpy()
    payload = np.asarray(payload, dtype=np.int16).reshape(-1)
    K = int(K)
    E = int(E)
    Qm = int(Qm)

    if K == 1:
        simplexCw = -1 * np.ones(Qm, dtype=np.int16)
        simplexCw[0] = payload[0]
        if Qm > 1:
            simplexCw[1] = -2
    else:
        simplexCw = -1 * np.ones(3 * Qm, dtype=np.int16)
        c2 = (int(payload[0]) + int(payload[1])) % 2
        simplexCw[0] = payload[0]
        simplexCw[1] = payload[1]
        if Qm == 1:
            simplexCw[2] = c2
        else:
            simplexCw[Qm] = c2
            simplexCw[2 * Qm + 1] = c2
            simplexCw[Qm + 1] = payload[0]
            simplexCw[2 * Qm] = payload[1]

    rmSimplexCw = np.zeros(E, dtype=np.int16)
    period = Qm if K == 1 else 3 * Qm
    for bitIdx in range(E):
        IdxTemp = bitIdx % period
        rmSimplexCw[bitIdx] = simplexCw[IdxTemp]
    return rmSimplexCw.reshape(-1, 1)


def _import_numpy():
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install numpy to run native simplex encoding") from exc
    return np

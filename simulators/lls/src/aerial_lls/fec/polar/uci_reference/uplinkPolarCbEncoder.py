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

"""Line-by-line translation seed for ``nr_matlab/standalone/standalone_uci_polar/uplinkPolarCbEncoder.m``."""

from __future__ import annotations


def uplinkPolarCbEncoder(polarCbPrms, cwBitTypes, polCbCrcEncoded):
    np = _import_numpy()
    N_cw = int(polarCbPrms.N_cw)
    n_cw = int(polarCbPrms.n_cw)
    cwBitTypes = np.asarray(cwBitTypes, dtype=np.uint8).reshape(-1)
    polCbCrcEncoded = np.asarray(polCbCrcEncoded, dtype=np.uint8).reshape(-1)

    polCw = np.zeros(N_cw, dtype=np.uint8)
    inputBitIdx = 0
    y0 = y1 = y2 = y3 = y4 = 0
    for cwIdx in range(N_cw):
        yt = y0
        y0 = y1
        y1 = y2
        y2 = y3
        y3 = y4
        y4 = yt
        if cwBitTypes[cwIdx] == 1:
            polCw[cwIdx] = polCbCrcEncoded[inputBitIdx]
            y0 = (y0 + int(polCbCrcEncoded[inputBitIdx])) % 2
            inputBitIdx += 1
        elif cwBitTypes[cwIdx] == 2:
            polCw[cwIdx] = y0

    for i in range(n_cw):
        s = 2**i
        m = N_cw // (2 * s)
        for j in range(1, m + 1):
            start_idx = 2 * s * (j - 1)
            for k in range(1, s + 1):
                polCw[start_idx + k - 1] = int(
                    bool(polCw[start_idx + k - 1]) ^ bool(polCw[start_idx + k + s - 1])
                )
    return polCw.reshape(-1, 1)


def _import_numpy():
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install numpy to run native polar CB encoding") from exc
    return np

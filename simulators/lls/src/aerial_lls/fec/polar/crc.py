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

"""Line-by-line translation seed for ``nr_matlab/standalone/standalone_uci_polar/add_CRC.m``."""

from __future__ import annotations

CRC_POLY = {
    "24A": [1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 0, 1, 1],
    "24B": [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1],
    "24C": [1, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 1],
    "16": [1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    "11": [1, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    "6": [1, 1, 0, 0, 0, 0, 1],
}


def add_CRC(x, crc_str):
    np = _import_numpy()
    g = CRC_POLY[str(crc_str)]
    x = np.asarray(x, dtype=np.uint8).reshape(-1)
    n = len(x)
    r = len(g) - 1
    z = np.concatenate((x.copy(), np.zeros(r, dtype=np.uint8))).astype(np.uint8)
    for i in range(n):
        if z[i]:
            for j in range(r):
                z[i + j + 1] = int(bool(z[i + j + 1]) ^ bool(g[j + 1]))
    crc = z[-r:]
    y = np.concatenate((x, crc)).astype(np.uint8)
    return y.reshape(-1, 1), crc.reshape(-1, 1)


def _import_numpy():
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install numpy to run native polar CRC") from exc
    return np

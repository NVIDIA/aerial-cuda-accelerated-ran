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

"""Line-by-line translation seed for ``nr_matlab/standalone/standalone_uci_polar/polarCbSegment.m``."""

from __future__ import annotations


def polarCbSegment(polarUciSegPrms, uciSegPayload):
    np = _import_numpy()
    nCbs = int(polarUciSegPrms.nCbs)
    zeroInsertFlag = int(polarUciSegPrms.zeroInsertFlag)
    K_cw = int(polarUciSegPrms.K_cw)
    nCrcBits = int(polarUciSegPrms.nCrcBits)
    uciSegPayload = np.asarray(uciSegPayload, dtype=np.uint8).reshape(-1)

    nInfoCbBits = K_cw - nCrcBits
    polCbs = np.zeros((nInfoCbBits, nCbs), dtype=np.uint8)
    if nCbs == 1:
        polCbs[:, 0] = uciSegPayload
    else:
        polCbs[zeroInsertFlag:, 0] = uciSegPayload[: nInfoCbBits - zeroInsertFlag]
        polCbs[:, 1] = uciSegPayload[nInfoCbBits - zeroInsertFlag :]
    return polCbs


def _import_numpy():
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install numpy to run native polar CB segmentation") from exc
    return np

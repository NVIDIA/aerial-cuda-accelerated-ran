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

"""Line-by-line translation seed for ``nr_matlab/shared/measureRssi.m``."""

from __future__ import annotations

from typing import Any


def measureRssi(
    Xtf: Any, measStartPrb: int, nMeasPrb: int, measSymIdxs: Any, maxLength: int
):
    np = _import_numpy()

    NscPerPrb = 12

    startScIdx = (int(measStartPrb) - 1) * NscPerPrb
    endScIdx = ((int(measStartPrb) - 1) + int(nMeasPrb)) * NscPerPrb
    scIdxs = np.arange(startScIdx, endScIdx)
    measSymIdxs = np.asarray(measSymIdxs, dtype=np.int64).reshape(-1) - 1

    Xtf = np.asarray(Xtf)
    absVals = np.abs(Xtf[np.ix_(scIdxs, measSymIdxs, np.arange(Xtf.shape[2]))])
    avgPwrLin = np.sum(absVals**2, axis=0)

    with np.errstate(divide="ignore"):
        rssiDb = 10 * np.log10(avgPwrLin)

    rssi = np.sum(np.mean(avgPwrLin, axis=0), axis=0)
    with np.errstate(divide="ignore"):
        rssiReportedDb = 10 * np.log10(rssi)

    absVals_ehq = np.abs(
        Xtf[np.ix_(scIdxs, measSymIdxs[: int(maxLength)], np.arange(Xtf.shape[2]))]
    )
    avgPwrLin_ehq = np.sum(absVals_ehq**2, axis=0)
    rssi_ehq = np.sum(np.mean(avgPwrLin_ehq, axis=0), axis=0)
    with np.errstate(divide="ignore"):
        rssiReportedDb_ehq = 10 * np.log10(rssi_ehq)
    return rssiReportedDb, rssiReportedDb_ehq, rssiDb


def _import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install numpy to run RSSI measurement") from exc
    return np

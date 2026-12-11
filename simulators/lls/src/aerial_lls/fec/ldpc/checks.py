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

"""Line-by-line translation seed for ``nr_matlab/pxsch/compute_check.m``."""

from __future__ import annotations

from typing import Any

from .tables import TannerPar


def compute_check(i: int, Zc: int, cb: Any, TannerPar: TannerPar):
    np = _import_numpy()
    check_idx = i - 1
    numNeighbors = int(TannerPar.numNeighbors[check_idx])
    NeighborIdx = np.asarray(TannerPar.NeighborIdx[check_idx], dtype=np.int64)
    NeighborShift = np.asarray(TannerPar.NeighborShift[check_idx], dtype=np.int64)

    values = np.asarray(cb)[:, NeighborIdx[:numNeighbors] - 1]
    shifts = NeighborShift[:numNeighbors]
    rows = (np.arange(Zc, dtype=np.int64)[:, None] + shifts[None, :]) % Zc
    shifted = np.take_along_axis(values, rows, axis=0)
    return np.sum(shifted, axis=1)


def _import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Install numpy to run native PDSCH check computation"
        ) from exc
    return np

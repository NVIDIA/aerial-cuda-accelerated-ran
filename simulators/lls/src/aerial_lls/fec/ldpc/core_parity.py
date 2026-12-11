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

"""Line-by-line translation seed for ``nr_matlab/pxsch/compute_core_pairity.m``."""

from __future__ import annotations

from typing import Any

from .checks import compute_check
from .tables import TannerPar


def compute_core_parity(
    CodedCb: Any, TannerPar: TannerPar, BGN: int, Zc: int, i_LS: int
):
    np = _import_numpy()
    c_init = np.zeros((Zc, 4), dtype=np.int16)
    for i in range(1, 5):
        c_init[:, i - 1] = compute_check(i=i, Zc=Zc, cb=CodedCb, TannerPar=TannerPar)

    CorePairity = np.zeros((Zc, 4), dtype=np.int16)
    if BGN == 1:
        if i_LS == 7:
            CorePairity[:, 0] = np.roll(np.sum(c_init, axis=1), 105 % Zc)
            CorePairity[:, 1] = c_init[:, 0] + CorePairity[:, 0]
            CorePairity[:, 3] = c_init[:, 3] + CorePairity[:, 0]
            CorePairity[:, 2] = c_init[:, 2] + CorePairity[:, 3]
        else:
            CorePairity[:, 0] = np.sum(c_init, axis=1)
            CorePairity[:, 1] = c_init[:, 0] + np.roll(CorePairity[:, 0], -1)
            CorePairity[:, 2] = c_init[:, 1] + CorePairity[:, 0] + CorePairity[:, 1]
            CorePairity[:, 3] = c_init[:, 2] + CorePairity[:, 2]

    if BGN == 2:
        if (i_LS == 4) or (i_LS == 8):
            CorePairity[:, 0] = np.sum(c_init, axis=1)
            CorePairity[:, 1] = c_init[:, 0] + np.roll(CorePairity[:, 0], -1)
            CorePairity[:, 2] = c_init[:, 1] + CorePairity[:, 1]
            CorePairity[:, 3] = c_init[:, 2] + CorePairity[:, 0] + CorePairity[:, 2]
        else:
            CorePairity[:, 0] = np.roll(np.sum(c_init, axis=1), 1)
            CorePairity[:, 1] = c_init[:, 0] + CorePairity[:, 0]
            CorePairity[:, 2] = c_init[:, 1] + CorePairity[:, 1]
            CorePairity[:, 3] = c_init[:, 3] + CorePairity[:, 0]

    return CorePairity


def _import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install numpy to run native PDSCH core parity") from exc
    return np

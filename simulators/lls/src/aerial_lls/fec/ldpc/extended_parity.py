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

"""Line-by-line translation seed for ``nr_matlab/pxsch/compute_ext_pairity.m``."""

from __future__ import annotations

from typing import Any

from .checks import compute_check
from .tables import TannerPar


def compute_extended_parity(CodedCb: Any, TannerPar: TannerPar, Zc: int):
    np = _import_numpy()
    nV = TannerPar.nV
    nV_sym = TannerPar.nV_sym
    nV_ext = nV - (nV_sym + 4)
    ExtPairity = np.zeros((Zc, nV_ext), dtype=np.int16)
    for i in range(1, nV_ext + 1):
        ExtPairity[:, i - 1] = compute_check(
            i=4 + i, Zc=Zc, cb=CodedCb, TannerPar=TannerPar
        )
    return ExtPairity


def _import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install numpy to run native PDSCH extended parity") from exc
    return np

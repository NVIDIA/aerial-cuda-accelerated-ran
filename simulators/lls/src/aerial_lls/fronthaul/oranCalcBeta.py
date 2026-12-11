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

"""Line-by-line translation seed for ``nr_matlab/fhComp/oranCalcBeta.m``."""

from __future__ import annotations

from typing import Any


def oranCalcBeta(
    sim_is_uplink: int,
    iqWidth: int,
    FSOffset: int = 0,
    Ref_c: int = 0,
    Nre_max: int = 273 * 12,
    max_amp_ul: float = 65504.0,
) -> float:
    np = _import_numpy()
    m = int(iqWidth)
    FSOffset = int(FSOffset)
    Ref_c = float(Ref_c)
    Nre_max = float(Nre_max)
    max_amp_ul = float(max_amp_ul)
    e = 4
    FS0 = (2 ** (m - 1) * 2 ** (2**e - 1)) ** 2
    FS = FS0 * 2.0 ** (-FSOffset)
    if sim_is_uplink:
        beta = max_amp_ul / np.sqrt(FS)
    else:
        beta = np.sqrt(FS * 10 ** (Ref_c / 10) / Nre_max)
    return float(np.float32(beta))


def _import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install numpy to run native ORAN beta calculation") from exc
    return np

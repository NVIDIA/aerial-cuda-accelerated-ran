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

"""Line-by-line translation seed for ``combine_uciCbEsts.m``."""

from __future__ import annotations

from typing import Any


def combine_uciCbEsts(cbEst0: Any, cbEst1: Any, polarUciSegPrms: Any):
    np = _import_numpy()
    A_seg = int(polarUciSegPrms.A_seg)
    zeroInsertFlag = int(polarUciSegPrms.zeroInsertFlag)
    cbEst0 = np.asarray(cbEst0, dtype=np.uint8).reshape(-1)
    cbEst1 = np.asarray(cbEst1, dtype=np.uint8).reshape(-1)
    A_seg_half = A_seg // 2
    uciSegEst = np.zeros(A_seg, dtype=np.uint8)
    uciSegEst[:A_seg_half] = cbEst0[zeroInsertFlag:]
    uciSegEst[A_seg_half:] = cbEst1
    return uciSegEst.reshape(-1, 1)


def _import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install numpy to combine UCI codeblock estimates") from exc
    return np

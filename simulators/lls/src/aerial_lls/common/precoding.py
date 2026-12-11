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

"""Line-by-line translation of ``nr_matlab/shared/loadPrecodingMatrix.m``."""

from __future__ import annotations

from typing import Any

from aerial_lls.fronthaul.fp16 import fp16nv

# fmt: off
PM_DATA = [
    ((1, 2), [0.70703125, 0.0], [0.0, 0.70703125]),
    ((1, 2), [0.70703125, 0.0], [0.0, -0.70703125]),
    ((1, 4), [0.5, 0.0, -0.5, 0.0], [0.0, 0.5, 0.0, -0.5]),
    ((1, 4), [0.5, 0.0, 0.0, -0.5], [0.0, 0.5, 0.5, 0.0]),
    ((2, 2), [0.5, 0.5, 0.5, -0.5], [0.0, 0.0, 0.0, 0.0]),
    ((2, 2), [0.5, 0.0, 0.5, 0.0], [0.0, 0.5, 0.0, -0.5]),
    ((2, 4), [0.353515625, 0.0, 0.353515625, 0.0, 0.353515625, 0.0, -0.353515625, 0.0], [0.0, -0.353515625, 0.0, -0.353515625, 0.0, -0.353515625, 0.0, 0.353515625]),
    ((2, 4), [0.353515625, 0.0, 0.0, 0.353515625, 0.353515625, 0.0, 0.0, -0.353515625], [0.0, -0.353515625, 0.353515625, 0.0, 0.0, -0.353515625, -0.353515625, 0.0]),
    ((3, 4), [0.28857421875, -0.28857421875, 0.28857421875, -0.28857421875, 0.28857421875, 0.28857421875, 0.28857421875, 0.28857421875, 0.28857421875, -0.28857421875, -0.28857421875, 0.28857421875], [0.0] * 12),
    ((3, 4), [0.28857421875, -0.28857421875, 0.0, 0.0, 0.28857421875, 0.28857421875, 0.0, 0.0, 0.28857421875, -0.28857421875, 0.0, 0.0], [0.0, 0.0, 0.28857421875, -0.28857421875, 0.0, 0.0, 0.28857421875, 0.28857421875, 0.0, 0.0, -0.28857421875, 0.28857421875]),
    ((4, 4), [0.25, 0.25, 0.25, 0.25, 0.25, -0.25, 0.25, -0.25, 0.25, 0.25, -0.25, -0.25, 0.25, -0.25, -0.25, 0.25], [0.0] * 16),
    ((4, 4), [0.25, 0.25, 0.0, 0.0, 0.25, -0.25, 0.0, 0.0, 0.25, 0.25, 0.0, 0.0, 0.25, -0.25, 0.0, 0.0], [0.0, 0.0, 0.25, 0.25, 0.0, 0.0, 0.25, -0.25, 0.0, 0.0, -0.25, -0.25, 0.0, 0.0, -0.25, 0.25]),
    ((1, 2), [1.0, 1.0], [0.0, 0.0]),
    ((4, 4), [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0], [0.0] * 16),
    ((1, 4), [1.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0]),
]
# fmt: on


def loadPrecodingMatrix(prcdBf: Any, table: Any):
    np = _import_numpy()
    if prcdBf:
        prcdBf = int(prcdBf)
        if prcdBf > 0:
            enablePrcdBf = 1
            PM_W = np.asarray(table.PM_W[prcdBf - 1], dtype=np.complex128)
            sim_ctrl = getattr(table, "SimCtrl", None)
            if sim_ctrl is None:
                from aerial_lls.runtime.configuration_context import SimCtrl as sim_ctrl
            fp16_algo = int(getattr(sim_ctrl, "fp16AlgoSel", 2))
            PM_W = fp16nv(np.real(PM_W), fp16_algo) + 1j * fp16nv(
                np.imag(PM_W), fp16_algo
            )
            return enablePrcdBf, PM_W
    return 0, []


def precoding_matrices():
    np = _import_numpy()
    matrices = []
    for (nLayers, nPorts), real, imag in PM_DATA:
        values = np.asarray(real, dtype=np.float64) + 1j * np.asarray(
            imag, dtype=np.float64
        )
        matrices.append(values.reshape(nPorts, nLayers, order="F"))
    return matrices


def _import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Install numpy to run native precoding matrix loading"
        ) from exc
    return np

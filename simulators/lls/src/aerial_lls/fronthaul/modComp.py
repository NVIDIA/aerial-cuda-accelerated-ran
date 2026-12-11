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

"""Line-by-line translation seed for ``nr_matlab/fhComp/modComp.m``."""

from __future__ import annotations

import math
from typing import Any


def modComp(iqSamp: Any, udIqWidth: int, reMask: Any, scaler: Any, csf: Any):
    np = _import_numpy()
    iqSamp = np.asarray(iqSamp, dtype=np.complex128)
    original_shape = iqSamp.shape
    if iqSamp.ndim == 1:
        iqSamp = iqSamp[:, None, None]
    elif iqSamp.ndim == 2:
        iqSamp = iqSamp[:, :, None]
    elif iqSamp.ndim != 3:
        raise ValueError("iqSamp must have one, two, or three dimensions")
    reMask = np.asarray(reMask, dtype=np.uint8)
    if reMask.ndim == 1:
        reMask = reMask.reshape(1, 12)
    scaler = np.asarray(scaler, dtype=np.float64).reshape(-1)
    csf = np.asarray(csf, dtype=np.uint8).reshape(-1)

    nSc, nSym, nPort = iqSamp.shape
    if nSc % 12:
        raise ValueError("iqSamp subcarrier dimension must be divisible by 12")
    if reMask.shape[1] != 12:
        raise ValueError("reMask must have 12 columns")
    if reMask.shape[0] != scaler.size or reMask.shape[0] != csf.size:
        raise ValueError("reMask, scaler, and csf must have matching mask counts")

    nRB = nSc // 12
    rb_values = iqSamp.reshape(nRB, 12, nSym, nPort)
    packed_values = np.zeros_like(rb_values, dtype=np.uint64)
    modulus = 2**udIqWidth
    scale = 2 ** (udIqWidth - 1)
    for idxMask in range(reMask.shape[0]):
        usedRe = np.flatnonzero(reMask[idxMask, :])
        selected = rb_values[:, usedRe, :, :] / (scaler[idxMask] * math.sqrt(2))
        if csf[idxMask] == 1:
            selected = selected - (1 + 1j) / modulus
        selected = selected * scale
        real = _matlab_round(np.real(selected)).astype(np.int64)
        imag = _matlab_round(np.imag(selected)).astype(np.int64)
        real = real + (real < 0) * modulus
        imag = imag + (imag < 0) * modulus
        packed_values[:, usedRe, :, :] = (
            imag.astype(np.uint64) + real.astype(np.uint64) * modulus
        )
    modCompSamp = packed_values.reshape(iqSamp.shape)
    return modCompSamp.reshape(original_shape, order="F")


def _matlab_round(values: Any):
    """Match MATLAB ``round``: nearest integer with ties away from zero."""
    np = _import_numpy()
    values = np.asarray(values, dtype=np.float64)
    return np.sign(values) * np.floor(np.abs(values) + 0.5)


def _import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install numpy to run modulation compression") from exc
    return np

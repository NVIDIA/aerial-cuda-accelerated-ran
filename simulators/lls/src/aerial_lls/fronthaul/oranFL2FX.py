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

"""Line-by-line translation seed for ``nr_matlab/fhComp/oranFL2FX.m``."""

from __future__ import annotations

from typing import Any


def oranFL2FX(X_tf: Any, iqWidth: int, beta: float):
    np = _import_numpy()
    X_tf = np.asarray(X_tf, dtype=np.complex128)
    xtf = _matlab_round(np.real(X_tf * beta)) + 1j * _matlab_round(np.imag(X_tf * beta))
    limit = 2 ** (iqWidth - 1)
    real_xtf = np.clip(xtf.real, -limit, limit - 1)
    imag_xtf = np.clip(xtf.imag, -limit, limit - 1)
    real_xtf = real_xtf + (2**iqWidth) * (real_xtf < 0)
    imag_xtf = imag_xtf + (2**iqWidth) * (imag_xtf < 0)
    interleaved = np.empty(real_xtf.size * 2, dtype=np.uint64)
    interleaved[0::2] = real_xtf.reshape(-1, order="F").astype(np.uint64)
    interleaved[1::2] = imag_xtf.reshape(-1, order="F").astype(np.uint64)
    return _pack_unsigned_values(interleaved, iqWidth).reshape(1, -1)


def _matlab_round(values: Any):
    np = _import_numpy()
    arr = np.asarray(values, dtype=np.float64)
    return np.sign(arr) * np.floor(np.abs(arr) + 0.5)


def _pack_unsigned_values(values: Any, width: int):
    np = _import_numpy()
    values = np.asarray(values, dtype=np.uint64).reshape(-1)
    if int(width) in (8, 16, 32, 64):
        # Fixed-point FAPI TVs normally use 16 bits.  Emit its big-endian byte
        # representation directly instead of allocating one uint8 per bit.
        dtype = np.dtype(f">u{int(width) // 8}")
        return values.astype(dtype, copy=False).view(np.uint8).reshape(-1)
    shifts = np.arange(width - 1, -1, -1, dtype=np.uint64)
    bits = ((values[:, None] >> shifts) & 1).astype(np.uint8).reshape(-1)
    return np.packbits(bits, bitorder="big")


def _import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install numpy to run native ORAN FL2FX conversion") from exc
    return np

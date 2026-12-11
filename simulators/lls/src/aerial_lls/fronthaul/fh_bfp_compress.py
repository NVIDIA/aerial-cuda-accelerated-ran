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

"""Line-by-line translation seed for ``nr_matlab/fhComp/fh_bfp_compress.m``."""

from __future__ import annotations

from typing import Any


def fh_bfp_compress(ucSamples: Any, iqWidth: int, bypass: int = 0):
    del bypass
    np = _import_numpy()
    ucSamples = np.asarray(ucSamples, dtype=np.complex128).reshape(-1, order="F")
    nSamp = len(ucSamples)
    nPRB = nSamp // 12

    iqSamples = np.vstack((np.floor(ucSamples.real), np.floor(ucSamples.imag)))
    fPRB = iqSamples.reshape(24, nPRB, order="F")
    maxValue = np.maximum(np.max(fPRB, axis=0), np.abs(np.min(fPRB, axis=0)) - 1)
    maxValue[maxValue < 1] = 1

    raw_exp = np.floor(np.log2(maxValue) + 1)
    exponent = np.maximum(raw_exp - iqWidth + 1, np.zeros(nPRB)).astype(np.uint64)
    scaler = 2.0 ** (-exponent.astype(np.float64))
    sPRB = fPRB * scaler.reshape(1, -1)

    negComp = 2**iqWidth
    cPRB = sPRB + (sPRB < 0) * negComp
    cPRB = cPRB.astype(np.uint64)
    return _pack_prb_bytes(exponent, cPRB, iqWidth)


def _pack_prb_bytes(exponent, samples, width):
    """Pack exponent and IQ values without a sample-by-bit expansion.

    Every BFP PRB record is byte aligned: one exponent byte followed by 24
    fixed-width signed values.  A fixed 24-field loop keeps work vectorized
    over all PRBs and avoids the large ``nSamples x iqWidth`` uint8 matrix.
    """

    np = _import_numpy()
    values = np.asarray(samples, dtype=np.uint64)
    if values.ndim != 2 or values.shape[0] != 24:
        raise ValueError("BFP samples must have shape (24, nPRB)")
    n_prb = values.shape[1]
    record_bits = 8 + 24 * int(width)
    if record_bits % 8:
        raise ValueError("BFP PRB record is not byte aligned")
    packed = np.zeros((n_prb, record_bits // 8), dtype=np.uint8)
    packed[:, 0] = np.asarray(exponent, dtype=np.uint8).reshape(-1)
    bit_offset = 8
    for field in range(24):
        byte_offset = bit_offset // 8
        leading = bit_offset % 8
        field_bytes = (leading + int(width) + 7) // 8
        trailing = field_bytes * 8 - leading - int(width)
        shifted = values[field] << np.uint64(trailing)
        for byte in range(field_bytes):
            shift = np.uint64(8 * (field_bytes - 1 - byte))
            packed[:, byte_offset + byte] |= (
                (shifted >> shift) & np.uint64(0xFF)
            ).astype(np.uint8)
        bit_offset += int(width)
    return packed.reshape(1, -1)


def _import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install numpy to run native BFP compression") from exc
    return np

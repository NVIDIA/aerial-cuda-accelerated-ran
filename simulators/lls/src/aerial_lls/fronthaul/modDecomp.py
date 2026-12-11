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

"""Complete translation of ``fhComp/modDecomp.m``."""

import numpy as np


def modDecomp(modCompSamp, udIqWidth, reMask, scaler, csf):
    compressed = np.asarray(modCompSamp)
    original_shape = compressed.shape
    if compressed.ndim == 1:
        compressed = compressed[:, None, None]
    elif compressed.ndim == 2:
        compressed = compressed[:, :, None]
    elif compressed.ndim != 3:
        raise ValueError("modCompSamp must have one, two, or three dimensions")
    masks = np.atleast_2d(reMask)
    n_sc, n_sym, n_port = compressed.shape
    scaler = np.asarray(scaler).reshape(-1)
    csf = np.asarray(csf).reshape(-1)
    if n_sc % 12:
        raise ValueError("modCompSamp subcarrier dimension must be divisible by 12")
    if masks.shape[1] != 12:
        raise ValueError("reMask must have 12 columns")
    if masks.shape[0] != scaler.size or masks.shape[0] != csf.size:
        raise ValueError("reMask, scaler, and csf must have matching mask counts")
    n_rb = n_sc // 12
    rb_values = compressed.reshape(n_rb, 12, n_sym, n_port)
    output_rb = np.zeros_like(rb_values, dtype=complex)
    modulus = 2**udIqWidth
    sign = 2 ** (udIqWidth - 1)
    for mask_index, mask in enumerate(masks):
        used = np.flatnonzero(mask)
        packed = rb_values[:, used, :, :].astype(np.int64)
        imag = packed % modulus
        real = packed // modulus
        imag = np.where(imag >= sign, imag - modulus, imag)
        real = np.where(real >= sign, real - modulus, real)
        values = (real + 1j * imag) / sign
        if csf[mask_index] == 1:
            values += (1 + 1j) / modulus
        output_rb[:, used, :, :] = values * scaler[mask_index] * np.sqrt(2)
    output = output_rb.reshape((n_sc, n_sym, n_port))
    return output.reshape(original_shape, order="F")

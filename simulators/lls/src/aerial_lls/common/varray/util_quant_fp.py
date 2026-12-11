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

"""Translate ``nr_matlab/Varray/util_quant_fp.m``."""

from __future__ import annotations

import numpy as np


def util_quant_fp(x, E, M):
    values = np.asarray(x)
    original_shape = values.shape
    is_real = np.isrealobj(values)
    if is_real:
        work = values.astype(np.float64, copy=True).reshape(-1, order="F")
    else:
        flattened = values.reshape(-1, order="F")
        work = np.concatenate((np.real(flattened), np.imag(flattened))).astype(
            np.float64,
            copy=False,
        )

    exponent_bits = int(E)
    mantissa_bits = int(M)
    emax = 2 ** (exponent_bits - 1) - 1
    emin = 1 - emax
    emin_subnormal = emin - mantissa_bits
    smallest_subnormal = 2.0**emin_subnormal
    largest_subnormal = 2.0**emin * (1.0 - 2.0 ** (-mantissa_bits))
    largest_normal = 2.0**emax * (2.0 - 2.0 ** (-mantissa_bits))

    result = work.copy()
    result[work > largest_normal] = np.inf
    result[work < -largest_normal] = -np.inf
    result[np.abs(work) < smallest_subnormal] = 0.0

    finite = np.isfinite(work)
    subnormal = (
        finite
        & (np.abs(work) >= smallest_subnormal)
        & (np.abs(work) <= largest_subnormal)
    )
    subnormal_step = 2.0**emin_subnormal
    result[subnormal] = _matlab_round(work[subnormal] / subnormal_step) * subnormal_step

    normal = (
        finite & (np.abs(work) > largest_subnormal) & (np.abs(work) <= largest_normal)
    )
    normal_values = work[normal]
    if normal_values.size:
        step = 2.0 ** (np.floor(np.log2(np.abs(normal_values))) - mantissa_bits)
        result[normal] = _matlab_round(normal_values / step) * step

    if is_real:
        return result.reshape(original_shape, order="F")
    half = result.size // 2
    return (result[:half] + 1j * result[half:]).reshape(
        original_shape,
        order="F",
    )


def _matlab_round(values):
    """Round ties away from zero, matching MATLAB ``round``."""

    array = np.asarray(values, dtype=np.float64)
    return np.sign(array) * np.floor(np.abs(array) + 0.5)


__all__ = ["util_quant_fp"]

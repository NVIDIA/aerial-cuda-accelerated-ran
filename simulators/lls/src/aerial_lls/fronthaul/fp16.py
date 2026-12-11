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

"""Line-by-line translation of ``nr_matlab/shared/fp16nv.m``."""

from __future__ import annotations

from typing import Any


def fp16nv(x: Any, fp16AlgoSel: int = 2, returnDouble: bool = False):
    try:
        import torch
    except ModuleNotFoundError:
        torch = None
    if torch is not None and isinstance(x, torch.Tensor):
        return _fp16nv_torch(
            x=x, fp16AlgoSel=fp16AlgoSel, returnDouble=returnDouble, torch=torch
        )
    np = _import_numpy()
    tensorDims = np.asarray(x).shape
    if fp16AlgoSel in (0, 1):
        # MATLAB's half() and vfp16() branches both quantize to IEEE binary16;
        # fp16nv then promotes the result according to returnDouble.
        y = np.asarray(x, dtype=np.float16).reshape(tensorDims)
        return y.astype(np.float64 if returnDouble else np.float32)
    if fp16AlgoSel != 2:
        raise ValueError("fp16AlgoSel is not supported")
    if np.iscomplexobj(x):
        return _fp16nv_complex(
            x=x, tensorDims=tensorDims, returnDouble=returnDouble, np=np
        )
    x = np.asarray(x, dtype=np.float64).reshape(-1)

    smallest_subnormal = 2 ** (-14 - 10)
    largest_subnormal = 2**-14 * (1 - 2**-10)
    largest_normal = (2 - 2**-10) * 2**15

    y = x.copy()
    y[x > largest_normal] = np.inf
    y[x < -largest_normal] = -np.inf

    zeroIdx = (x > -smallest_subnormal) & (x < smallest_subnormal)
    y[zeroIdx] = 0

    posSubnormalIdx = (x >= smallest_subnormal) & (x <= largest_subnormal)
    y[posSubnormalIdx] = _matlab_round(x[posSubnormalIdx] * 2 ** (14 + 10)) / 2 ** (
        14 + 10
    )

    negSubnormalIdx = (x <= -smallest_subnormal) & (x >= -largest_subnormal)
    stepSize = 2 ** (-14 - 10)
    y[negSubnormalIdx] = _matlab_round(x[negSubnormalIdx] / stepSize) * stepSize

    posNormalIdx = (x <= largest_normal) & (x > largest_subnormal)
    x_posNormal = x[posNormalIdx]
    if x_posNormal.size:
        stepSize = 2.0 ** (np.floor(np.log2(x_posNormal)) - 10)
        y[posNormalIdx] = _matlab_round(x_posNormal / stepSize) * stepSize

    negNormalIdx = (x >= -largest_normal) & (x < -largest_subnormal)
    x_negNormal = x[negNormalIdx]
    if x_negNormal.size:
        stepSize = 2.0 ** (np.floor(np.log2(-x_negNormal)) - 10)
        y[negNormalIdx] = _matlab_round(x_negNormal / stepSize) * stepSize

    y = y.reshape(tensorDims)
    if returnDouble:
        return y.astype(np.float64)
    return y.astype(np.float32)


def _fp16nv_torch(x: Any, fp16AlgoSel: int, returnDouble: bool, torch: Any):
    """Tensor-resident equivalent of the real-valued NVIDIA fp16 model."""

    if x.is_complex():
        # All live Torch callers quantize real and imaginary components
        # independently.  Keep the unusual MATLAB complex-input branch as a
        # named compatibility boundary instead of silently changing it.
        raise TypeError(
            "fp16nv Torch input must be real; quantize complex components separately"
        )
    output_dtype = torch.float64 if returnDouble else torch.float32
    values = x.to(torch.float64)
    if fp16AlgoSel in (0, 1):
        return values.to(torch.float16).to(output_dtype).reshape(x.shape)
    if fp16AlgoSel != 2:
        raise ValueError("fp16AlgoSel is not supported")

    smallest_subnormal = 2 ** (-14 - 10)
    largest_subnormal = 2**-14 * (1 - 2**-10)
    largest_normal = (2 - 2**-10) * 2**15
    result = values.clone()
    result = torch.where(values > largest_normal, torch.inf, result)
    result = torch.where(values < -largest_normal, -torch.inf, result)
    zero = (values > -smallest_subnormal) & (values < smallest_subnormal)
    result = torch.where(zero, torch.zeros_like(result), result)

    def matlab_round(value: Any) -> Any:
        return torch.sign(value) * torch.floor(torch.abs(value) + 0.5)

    positive_subnormal = (values >= smallest_subnormal) & (values <= largest_subnormal)
    positive_value = matlab_round(values * 2 ** (14 + 10)) / 2 ** (14 + 10)
    result = torch.where(positive_subnormal, positive_value, result)
    negative_subnormal = (values <= -smallest_subnormal) & (
        values >= -largest_subnormal
    )
    step = 2 ** (-14 - 10)
    result = torch.where(negative_subnormal, matlab_round(values / step) * step, result)

    positive_normal = (values <= largest_normal) & (values > largest_subnormal)
    safe_positive = torch.where(positive_normal, values, torch.ones_like(values))
    step_positive = torch.pow(2.0, torch.floor(torch.log2(safe_positive)) - 10)
    result = torch.where(
        positive_normal, matlab_round(values / step_positive) * step_positive, result
    )
    negative_normal = (values >= -largest_normal) & (values < -largest_subnormal)
    safe_negative = torch.where(negative_normal, -values, torch.ones_like(values))
    step_negative = torch.pow(2.0, torch.floor(torch.log2(safe_negative)) - 10)
    result = torch.where(
        negative_normal, matlab_round(values / step_negative) * step_negative, result
    )
    return result.to(output_dtype).reshape(x.shape)


def _fp16nv_complex(x: Any, tensorDims: Any, returnDouble: bool, np: Any):
    """Preserve MATLAB's complex-input behavior in the NVIDIA algorithm.

    MATLAB relational tests on complex arrays use the real component, while
    ``round`` and ``floor`` act component-wise.  This matters for the SRS RKHS
    tables, where the source intentionally calls ``fp16nv(complex(buffer))``.
    """

    values = np.asarray(x, dtype=np.complex128).reshape(-1)
    real = values.real
    smallest_subnormal = 2 ** (-14 - 10)
    largest_subnormal = 2**-14 * (1 - 2**-10)
    largest_normal = (2 - 2**-10) * 2**15
    result = values.copy()

    result[real > largest_normal] = np.inf
    result[real < -largest_normal] = -np.inf

    zero = (real > -smallest_subnormal) & (real < smallest_subnormal)
    result[zero] = 0

    positive_subnormal = (real >= smallest_subnormal) & (real <= largest_subnormal)
    result[positive_subnormal] = _matlab_round(
        values[positive_subnormal] * 2 ** (14 + 10)
    ) / 2 ** (14 + 10)

    negative_subnormal = (real <= -smallest_subnormal) & (real >= -largest_subnormal)
    step = 2 ** (-14 - 10)
    result[negative_subnormal] = _matlab_round(values[negative_subnormal] / step) * step

    positive_normal = (real <= largest_normal) & (real > largest_subnormal)
    normal_values = values[positive_normal]
    if normal_values.size:
        exponent = _matlab_floor(np.log2(normal_values)) - 10
        step = np.power(2.0 + 0j, exponent)
        result[positive_normal] = _matlab_round(normal_values / step) * step

    negative_normal = (real >= -largest_normal) & (real < -largest_subnormal)
    normal_values = values[negative_normal]
    if normal_values.size:
        exponent = _matlab_floor(np.log2(-normal_values)) - 10
        step = np.power(2.0 + 0j, exponent)
        result[negative_normal] = _matlab_round(normal_values / step) * step

    dtype = np.complex128 if returnDouble else np.complex64
    return result.reshape(tensorDims).astype(dtype)


def _matlab_round(x: Any):
    np = _import_numpy()
    arr = np.asarray(x)
    if np.iscomplexobj(arr):
        return _matlab_round(arr.real) + 1j * _matlab_round(arr.imag)
    arr = arr.astype(np.float64)
    return np.sign(arr) * np.floor(np.abs(arr) + 0.5)


def _matlab_floor(x: Any):
    np = _import_numpy()
    arr = np.asarray(x)
    if np.iscomplexobj(arr):
        return np.floor(arr.real) + 1j * np.floor(arr.imag)
    return np.floor(arr)


def _import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install numpy to run native fp16nv") from exc
    return np

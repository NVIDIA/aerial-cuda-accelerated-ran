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

"""Line-by-line translation of ``cuPhySoftDemapper.m``."""

from __future__ import annotations

import numpy as np
import torch

from aerial_lls.runtime.numerical_policy import active_dtype_policy, resolve_device


def _linear_interp(x, y, values):
    """Mirror the local MATLAB ``linearInterp`` including extrapolation.

    The MATLAB helper calls ``find(x > in, 1)``.  For a vector ``in``, MATLAB
    scans the first implicit-expansion column first, then applies that single
    line segment to the complete vector.
    """
    x = np.asarray(x)
    y = np.asarray(y)
    values = np.asarray(values)
    upper = int(np.searchsorted(x, values.reshape(-1)[0], side="right"))
    if upper == 0:
        lower, upper = 0, 1
    elif upper >= x.size:
        lower, upper = x.size - 2, x.size - 1
    else:
        lower = upper - 1
    return (y[upper] - y[lower]) / (x[upper] - x[lower]) * (values - x[lower]) + y[
        lower
    ]


def cuPhySoftDemapper(in_value, T, QAM_bits, QAM_noise_var):
    if isinstance(in_value, torch.Tensor) or isinstance(QAM_noise_var, torch.Tensor):
        return cuPhySoftDemapper_torch(
            in_value=in_value, T=T, QAM_bits=QAM_bits, QAM_noise_var=QAM_noise_var
        )
    values = np.atleast_1d(in_value)
    pam_bits = max(int(QAM_bits) // 2, 1)
    llr = np.zeros((int(QAM_bits), values.size))
    if int(QAM_bits) == 1:
        llr[:] = values.real
    else:
        for ii in range(pam_bits):
            llr[2 * ii] = _linear_interp(T[:, 0], T[:, ii + 1], values.real)
            llr[2 * ii + 1] = _linear_interp(T[:, 0], T[:, ii + 1], values.imag)
    return (llr.reshape(-1, order="F") / (QAM_noise_var / 2)).reshape(-1)


def cuPhySoftDemapper_torch(
    in_value,
    T,
    QAM_bits,
    QAM_noise_var,
    *,
    device=None,
    real_dtype=None,
):
    target = (
        in_value.device
        if isinstance(in_value, torch.Tensor) and device is None
        else resolve_device(device)
    )
    dtype = real_dtype or active_dtype_policy().real
    complex_dtype = torch.complex128 if dtype == torch.float64 else torch.complex64
    values = torch.as_tensor(in_value, dtype=complex_dtype, device=target).reshape(-1)
    table = torch.as_tensor(T, dtype=dtype, device=target)
    noise = torch.as_tensor(QAM_noise_var, dtype=dtype, device=target)
    qam = int(QAM_bits)
    llr = torch.zeros((qam, values.numel()), dtype=dtype, device=target)
    if qam == 1:
        llr[:] = values.real
    else:
        x = table[:, 0].contiguous()
        # Preserve the MATLAB helper's one-segment selection from the first input.
        for index in range(max(qam // 2, 1)):
            y = table[:, index + 1]
            for output, component in (
                (2 * index, values.real),
                (2 * index + 1, values.imag),
            ):
                upper = int(
                    torch.searchsorted(x, component[:1].contiguous(), right=True).item()
                )
                upper = min(max(upper, 1), x.numel() - 1)
                lower = upper - 1
                llr[output] = (y[upper] - y[lower]) / (x[upper] - x[lower]) * (
                    component - x[lower]
                ) + y[lower]
    return llr.transpose(0, 1).reshape(-1) / (noise / 2)


__all__ = ["cuPhySoftDemapper", "cuPhySoftDemapper_torch"]

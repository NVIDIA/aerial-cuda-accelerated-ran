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

"""Line-by-line translation of ``softDemapper_DL.m``."""

from __future__ import annotations

import numpy as np
import torch

from aerial_lls.fronthaul.fp16 import fp16nv
from aerial_lls.pdsch.cuPhySoftDemapper import cuPhySoftDemapper as cuPhySoftDemapper
from aerial_lls.pdsch.max_pam_LLR import max_pam_LLR
from aerial_lls.runtime.device_constants import device_owner_value, device_tuple
from aerial_lls.runtime.numerical_policy import active_dtype_policy, resolve_device


def softDemapper_DL(Qams_eq, Ree, table, nl, Nt_data, Nf, nPrb, startPrb, qam, n_scid):
    if isinstance(Qams_eq, torch.Tensor) or isinstance(Ree, torch.Tensor):
        return softDemapper_DL_torch(
            Qams_eq=Qams_eq,
            Ree=Ree,
            table=table,
            nl=nl,
            Nt_data=Nt_data,
            Nf=Nf,
            nPrb=nPrb,
            startPrb=startPrb,
            qam=qam,
            n_scid=n_scid,
        )
    del nl, Nt_data, Nf, nPrb, startPrb, n_scid
    sim = table.SimCtrl
    d = {
        2: getattr(table, "d_qpsk", np.sqrt(0.5)),
        4: getattr(table, "d_qam16", np.sqrt(0.1)),
        6: getattr(table, "d_qam64", np.sqrt(1 / 42)),
        8: getattr(table, "d_qam256", np.sqrt(1 / 170)),
    }[int(qam)]
    mode = int(sim.useCuphySoftDemapper)
    # softDemapper_DL.m treats every non-zero selector identically.  Although
    # cfgSimCtrl documents selector 2 as the newer demapper, that distinction
    # exists only in the PUSCH softDemapper.m implementation.
    if mode:
        T = {
            2: table.QAM4_LLR,
            4: table.QAM16_LLR,
            6: table.QAM64_LLR,
            8: table.QAM256_LLR,
        }[int(qam)]
        T = np.asarray(fp16nv(T, sim.fp16AlgoSel), dtype=float)
    values = np.asarray(Qams_eq, dtype=np.complex128).reshape(-1)
    pam = int(qam) // 2
    if mode:
        llr = np.empty((int(qam), values.size), dtype=np.float64)
        for ii in range(pam):
            llr[2 * ii] = _linear_interp_pointwise(T[:, 0], T[:, ii + 1], values.real)
            llr[2 * ii + 1] = _linear_interp_pointwise(
                T[:, 0], T[:, ii + 1], values.imag
            )
        llr /= np.asarray(Ree, dtype=np.float64) / 2
    else:
        real = max_pam_LLR(y=values.real, N0=Ree, d=d, m=pam)
        imag = max_pam_LLR(y=values.imag, N0=Ree, d=d, m=pam)
        llr = np.empty((int(qam), values.size), dtype=np.float64)
        llr[0::2] = real
        llr[1::2] = imag
    return np.nan_to_num(np.real(llr), nan=1.0).reshape(-1, 1, order="F")


def softDemapper_DL_torch(
    Qams_eq,
    Ree,
    table,
    nl,
    Nt_data,
    Nf,
    nPrb,
    startPrb,
    qam,
    n_scid,
    *,
    device=None,
    real_dtype=None,
):
    del nl, Nt_data, Nf, nPrb, startPrb, n_scid
    target = (
        Qams_eq.device
        if isinstance(Qams_eq, torch.Tensor) and device is None
        else resolve_device(device)
    )
    dtype = real_dtype or active_dtype_policy().real
    complex_dtype = torch.complex128 if dtype == torch.float64 else torch.complex64
    values = torch.as_tensor(Qams_eq, dtype=complex_dtype, device=target).reshape(-1)
    if isinstance(Ree, torch.Tensor):
        noise = Ree.to(dtype=dtype, device=target)
    else:
        noise = device_tuple((float(Ree),), dtype, str(target))[0]
    qam = int(qam)
    d_value = {
        2: getattr(table, "d_qpsk", np.sqrt(0.5)),
        4: getattr(table, "d_qam16", np.sqrt(0.1)),
        6: getattr(table, "d_qam64", np.sqrt(1 / 42)),
        8: getattr(table, "d_qam256", np.sqrt(1 / 170)),
    }[qam]
    d = device_tuple((float(d_value),), dtype, str(target))[0]
    mode = int(table.SimCtrl.useCuphySoftDemapper)
    if mode:
        source = {
            2: table.QAM4_LLR,
            4: table.QAM16_LLR,
            6: table.QAM64_LLR,
            8: table.QAM256_LLR,
        }[qam]
        lookup = device_owner_value(
            source,
            ("pdsch-llr", qam, int(table.SimCtrl.fp16AlgoSel)),
            fp16nv(source, table.SimCtrl.fp16AlgoSel),
            dtype=dtype,
            device=target,
        )
        llr = torch.empty((qam, values.numel()), dtype=dtype, device=target)
        x = lookup[:, 0].contiguous()
        for index in range(qam // 2):
            y = lookup[:, index + 1]
            for output, component in (
                (2 * index, values.real),
                (2 * index + 1, values.imag),
            ):
                upper = torch.searchsorted(x, component.contiguous(), right=True).clamp(
                    1, x.numel() - 1
                )
                lower = upper - 1
                llr[output] = (y[upper] - y[lower]) / (x[upper] - x[lower]) * (
                    component - x[lower]
                ) + y[lower]
        llr = llr / (noise / 2)
    else:
        from aerial_lls.common.pxsch.soft_demapper import _max_pam_llr_torch

        real = _max_pam_llr_torch(y=values.real, noise=noise, d=d, m=qam // 2)
        imag = _max_pam_llr_torch(y=values.imag, noise=noise, d=d, m=qam // 2)
        llr = torch.empty((qam, values.numel()), dtype=dtype, device=target)
        llr[0::2], llr[1::2] = real, imag
    return torch.nan_to_num(llr.real, nan=1.0).transpose(0, 1).reshape(-1, 1)


def _linear_interp_pointwise(x, y, values):
    """Apply the scalar MATLAB interpolation rule to an array of samples."""

    x = np.asarray(x)
    y = np.asarray(y)
    values = np.asarray(values)
    upper = np.searchsorted(x, values, side="right")
    upper = np.clip(upper, 1, x.size - 1)
    lower = upper - 1
    return (y[upper] - y[lower]) / (x[upper] - x[lower]) * (values - x[lower]) + y[
        lower
    ]


__all__ = ["softDemapper_DL", "softDemapper_DL_torch"]

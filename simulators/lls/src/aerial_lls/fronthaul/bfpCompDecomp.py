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

"""Line-by-line translation seed for ``nr_matlab/fhComp/bfpCompDecomp.m``."""

from __future__ import annotations

from typing import Any

import torch

from aerial_lls.fronthaul.oranCalcBeta import oranCalcBeta
from aerial_lls.runtime.layout import flatten_fortran, reshape_fortran
from aerial_lls.runtime.numerical_policy import active_dtype_policy


def bfpCompDecomp(
    X_tf: Any,
    iqWidth: int,
    Ref_c: int,
    FSOffset: int,
    Nre_max: int,
    max_amp_ul: float,
    sim_is_uplink: int,
):
    if isinstance(X_tf, torch.Tensor):
        return bfpCompDecomp_torch(
            X_tf=X_tf,
            iqWidth=iqWidth,
            Ref_c=Ref_c,
            FSOffset=FSOffset,
            Nre_max=Nre_max,
            max_amp_ul=max_amp_ul,
            sim_is_uplink=sim_is_uplink,
        )
    np = _import_numpy()
    X_tf = np.asarray(X_tf, dtype=np.complex128)
    size_Xtf = X_tf.shape
    ucSamples = X_tf.reshape(-1, order="F")

    beta = oranCalcBeta(
        sim_is_uplink=sim_is_uplink,
        iqWidth=iqWidth,
        FSOffset=FSOffset,
        Ref_c=Ref_c,
        Nre_max=Nre_max,
        max_amp_ul=max_amp_ul,
    )
    if sim_is_uplink:
        beta = 1 / beta

    ucSamples = ucSamples * beta
    nSamp = ucSamples.size
    nPRB = nSamp // 12

    iqSamples = np.floor(
        np.vstack(
            (np.real(ucSamples).reshape(1, -1), np.imag(ucSamples).reshape(1, -1))
        )
    )
    fPRB = iqSamples.reshape(12 * 2, nPRB, order="F")
    maxValue = np.maximum(np.max(fPRB, axis=0), np.abs(np.min(fPRB, axis=0)) - 1)
    maxValue[maxValue < 1] = 1

    raw_exp = np.floor(np.log2(maxValue) + 1)
    exponent = np.maximum(raw_exp - iqWidth + 1, np.zeros((nPRB,)))

    scaler = 2.0**-exponent
    sPRB = fPRB * np.tile(scaler.reshape(1, -1), (24, 1))

    cSamples = np.floor(sPRB[0::2, :]) + 1j * np.floor(sPRB[1::2, :])
    cSamples = cSamples / np.tile(scaler.reshape(1, -1), (12, 1))

    cSamples = cSamples / beta
    return cSamples.reshape(size_Xtf, order="F")


def bfpCompDecomp_torch(
    X_tf: torch.Tensor,
    iqWidth: int,
    Ref_c: int,
    FSOffset: int,
    Nre_max: int,
    max_amp_ul: float,
    sim_is_uplink: int,
):
    """Torch-native O-RAN BFP compression/decompression projection."""

    shape = tuple(X_tf.shape)
    values = flatten_fortran(X_tf.to(active_dtype_policy().complex))
    beta = oranCalcBeta(
        sim_is_uplink=sim_is_uplink,
        iqWidth=iqWidth,
        FSOffset=FSOffset,
        Ref_c=Ref_c,
        Nre_max=Nre_max,
        max_amp_ul=max_amp_ul,
    )
    if sim_is_uplink:
        beta = 1 / beta
    values = values * beta
    n_prb = values.numel() // 12
    interleaved = torch.stack((torch.real(values), torch.imag(values)), dim=1).reshape(
        -1
    )
    prbs = torch.floor(interleaved).reshape(n_prb, 24).transpose(0, 1)
    maximum = torch.maximum(
        prbs.max(dim=0).values, torch.abs(prbs.min(dim=0).values) - 1
    )
    maximum = torch.clamp(maximum, min=1)
    exponent = torch.clamp(torch.floor(torch.log2(maximum) + 1) - iqWidth + 1, min=0)
    scale = torch.pow(
        torch.tensor(2.0, dtype=maximum.dtype, device=maximum.device), -exponent
    )
    scaled = prbs * scale[None, :]
    compressed = torch.complex(torch.floor(scaled[0::2]), torch.floor(scaled[1::2]))
    decompressed = compressed / scale[None, :] / beta
    return reshape_fortran(flatten_fortran(decompressed), shape)


def _import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install numpy to run native BFP comp/decomp") from exc
    return np


__all__ = ["bfpCompDecomp", "bfpCompDecomp_torch"]

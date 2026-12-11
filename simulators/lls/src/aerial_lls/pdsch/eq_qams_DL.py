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

"""Line-by-line translation of ``eq_qams_DL.m``."""

from __future__ import annotations

import numpy as np
import torch

from aerial_lls.runtime.device_constants import device_tuple
from aerial_lls.runtime.layout import flatten_fortran


def eq_qams_DL(
    xTF,
    nl,
    portIdx,
    n_scid,
    nPrb,
    BWPStart,
    startPrb,
    N_data,
    symIdx_data,
    symIdx_dmrs,
    numDmrsCdmGrpsNoData,
    Xtf_remap,
    eq_coef,
    resourceAlloc,
    rbBitmap,
):
    if isinstance(xTF, torch.Tensor) or isinstance(eq_coef, torch.Tensor):
        return eq_qams_DL_torch(
            xTF=xTF,
            nl=nl,
            portIdx=portIdx,
            n_scid=n_scid,
            nPrb=nPrb,
            BWPStart=BWPStart,
            startPrb=startPrb,
            N_data=N_data,
            symIdx_data=symIdx_data,
            symIdx_dmrs=symIdx_dmrs,
            numDmrsCdmGrpsNoData=numDmrsCdmGrpsNoData,
            Xtf_remap=Xtf_remap,
            eq_coef=eq_coef,
            resourceAlloc=resourceAlloc,
            rbBitmap=rbBitmap,
        )
    del portIdx, n_scid, N_data
    xTF = np.asarray(xTF)
    data_sym = np.asarray(symIdx_data, dtype=int).reshape(-1)
    dmrs_sym = np.asarray(symIdx_dmrs, dtype=int).reshape(-1)
    if int(numDmrsCdmGrpsNoData) == 1:
        data_sym = np.arange(
            min(data_sym[0], dmrs_sym[0]), max(data_sym[-1], dmrs_sym[-1]) + 1
        )
        dmrs_remap = np.zeros(xTF.shape[:2], dtype=int)
        dmrs_remap[0::2, dmrs_sym - 1] = 1
        no_data = np.asarray(Xtf_remap) + dmrs_remap
    else:
        no_data = np.asarray(Xtf_remap)
    chunks = []
    for pos, symbol_one in enumerate(data_sym):
        symbol = int(symbol_one) - 1
        if int(resourceAlloc) == 0:
            bitmap = np.asarray(rbBitmap).astype(bool).reshape(-1)
            bitmap = np.r_[
                np.zeros(int(BWPStart), bool), bitmap[: len(bitmap) - int(BWPStart)]
            ]
            re_bitmap = np.repeat(bitmap, 12)
            freq = np.flatnonzero(re_bitmap)
        else:
            freq = 12 * (int(startPrb) - 1) + np.arange(int(nPrb) * 12)
        values = np.empty((len(freq), int(nl)), complex)
        for re_pos, freq_idx in enumerate(freq):
            coefficients = eq_coef[re_pos, pos]
            if (
                coefficients.shape[0] != xTF.shape[2]
                and coefficients.shape[1] == xTF.shape[2]
            ):
                # MATLAB's squeeze/single-column branch represents a
                # single-RX-antenna multi-layer equalizer as [layer, 1].
                coefficients = coefficients.T
            values[re_pos] = xTF[freq_idx, symbol, :].reshape(1, -1) @ coefficients
        values = values[~no_data[freq, symbol].astype(bool)]
        chunks.append(values)
    combined = np.vstack(chunks) if chunks else np.empty((0, int(nl)), complex)
    return combined.T.reshape(-1, order="F")


def eq_qams_DL_torch(
    xTF,
    nl,
    portIdx,
    n_scid,
    nPrb,
    BWPStart,
    startPrb,
    N_data,
    symIdx_data,
    symIdx_dmrs,
    numDmrsCdmGrpsNoData,
    Xtf_remap,
    eq_coef,
    resourceAlloc,
    rbBitmap,
):
    """Torch PDSCH resource extraction/equalization (IMPLEMENTED-UNVALIDATED)."""
    del portIdx, n_scid, N_data
    device = xTF.device if isinstance(xTF, torch.Tensor) else eq_coef.device
    grid = torch.as_tensor(xTF, dtype=eq_coef.dtype, device=device)
    data_sym = [int(v) for v in symIdx_data]
    dmrs_sym = [int(v) for v in symIdx_dmrs]
    no_data_values = np.asarray(Xtf_remap, dtype=bool)
    if int(numDmrsCdmGrpsNoData) == 1:
        data_sym = list(
            range(min(data_sym[0], dmrs_sym[0]), max(data_sym[-1], dmrs_sym[-1]) + 1)
        )
        dmrs_remap = np.zeros(tuple(grid.shape[:2]), dtype=bool)
        dmrs_remap[0::2, np.asarray(dmrs_sym, dtype=int) - 1] = True
        no_data_values = no_data_values | dmrs_remap
    chunks = []
    for pos, symbol_one in enumerate(data_sym):
        symbol = symbol_one - 1
        if int(resourceAlloc) == 0:
            bitmap_values = np.asarray(rbBitmap, dtype=bool).reshape(-1)
            bitmap_values = np.r_[
                np.zeros(int(BWPStart), dtype=bool),
                bitmap_values[: len(bitmap_values) - int(BWPStart)],
            ]
            frequency_values = np.flatnonzero(np.repeat(bitmap_values, 12))
        else:
            frequency_values = 12 * (int(startPrb) - 1) + np.arange(int(nPrb) * 12)
        frequency = device_tuple(
            tuple(int(v) for v in frequency_values), torch.long, str(device)
        )
        coefficients = eq_coef[:, pos]
        if (
            coefficients.shape[-2] != grid.shape[2]
            and coefficients.shape[-1] == grid.shape[2]
        ):
            # See the NumPy branch above: normalize MATLAB's singleton-axis
            # special case to [RE, RX antenna, layer].
            coefficients = coefficients.transpose(-2, -1)
        values = torch.einsum("ra,ral->rl", grid[frequency, symbol, :], coefficients)
        valid_positions = np.flatnonzero(~no_data_values[frequency_values, symbol])
        valid = device_tuple(
            tuple(int(v) for v in valid_positions), torch.long, str(device)
        )
        chunks.append(values.index_select(0, valid))
    combined = (
        torch.cat(chunks, dim=0)
        if chunks
        else torch.empty((0, int(nl)), dtype=grid.dtype, device=device)
    )
    return flatten_fortran(combined.transpose(0, 1))


__all__ = ["eq_qams_DL", "eq_qams_DL_torch"]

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

"""Line-by-line translation of ``nr_matlab/pxsch/embed_qams_DL.m``."""

from __future__ import annotations

from dataclasses import dataclass
from types import ModuleType as _ModuleType
from typing import Any

import torch

from aerial_lls.runtime.device_constants import device_tuple
from aerial_lls.runtime.layout import reshape_fortran
from aerial_lls.runtime.numerical_policy import active_dtype_policy, resolve_device


@dataclass(frozen=True, slots=True)
class PreparedQamMapping:
    """Static resource-element and antenna indices for one PDSCH mapping."""

    symbols: tuple[int, ...]
    frequencies: tuple[torch.Tensor, ...]
    antennas: torch.Tensor


def _accumulate_numpy_pdsch_precoded_qams(
    precoding_matrix: Any,
    layer_qams: Any,
    resource_grid: Any,
    numpy_module: _ModuleType,
    qam_offset: int,
    symbol_elements: int,
    frequency_indices: Any,
    symbol: int,
) -> Any:
    """Accumulate NumPy PDSCH QAM precoding with the existing complex-single casts and residue cutoff."""
    precoding_matrix = numpy_module.asarray(
        precoding_matrix, dtype=numpy_module.complex64
    )
    qam_values = layer_qams[qam_offset : qam_offset + symbol_elements, :].astype(
        numpy_module.complex64
    )
    precoded_qams = qam_values @ precoding_matrix.T
    precoded_qams.real[numpy_module.abs(precoded_qams.real) < 1e-15] = 0.0
    precoded_qams.imag[numpy_module.abs(precoded_qams.imag) < 1e-15] = 0.0
    for antenna in range(precoded_qams.shape[1]):
        resource_grid[frequency_indices, symbol - 1, antenna] = (
            resource_grid[frequency_indices, symbol - 1, antenna].astype(
                numpy_module.complex64
            )
            + precoded_qams[:, antenna]
        ).astype(numpy_module.complex64)
    return precoding_matrix


def embed_qams_DL(
    xTF: Any,
    Qams: Any,
    nl: int,
    portIdx: list[int],
    n_scid: int,
    nlAbove16: int,
    nPrb: int,
    BWPStart: int,
    startPrb: int,
    N_data: int,
    symIdx_data: list[int],
    symIdx_dmrs: list[int],
    Xtf_remap: Any,
    numDmrsCdmGrpsNoData: int,
    enablePrcdBf: int,
    PM_W: Any,
    resourceAlloc: int,
    rbBitmap: Any,
    *,
    prepared_mapping: PreparedQamMapping | None = None,
):
    if isinstance(xTF, torch.Tensor) or isinstance(Qams, torch.Tensor):
        return embed_qams_DL_torch(
            xTF=xTF,
            Qams=Qams,
            nl=nl,
            portIdx=portIdx,
            n_scid=n_scid,
            nlAbove16=nlAbove16,
            nPrb=nPrb,
            BWPStart=BWPStart,
            startPrb=startPrb,
            N_data=N_data,
            symIdx_data=symIdx_data,
            symIdx_dmrs=symIdx_dmrs,
            Xtf_remap=Xtf_remap,
            numDmrsCdmGrpsNoData=numDmrsCdmGrpsNoData,
            enablePrcdBf=enablePrcdBf,
            PM_W=PM_W,
            resourceAlloc=resourceAlloc,
            rbBitmap=rbBitmap,
            prepared_mapping=prepared_mapping,
        )
    np = _import_numpy()
    Qams = np.asarray(Qams, dtype=np.complex128).reshape(nl, int(N_data), order="F").T
    Xtf_remap = np.asarray(Xtf_remap)

    idxQam = 0
    antIdx = [port - 1 + n_scid * 8 + nlAbove16 * 16 for port in portIdx]
    symAll = range(
        min(symIdx_data[0], symIdx_dmrs[0]), max(symIdx_data[-1], symIdx_dmrs[-1]) + 1
    )
    if resourceAlloc == 0:
        rbBitmap = _rb_bitmap_per_prb(
            np=np,
            rbBitmap=rbBitmap,
            numOutputPrbs=xTF.shape[0] // 12,
            BWPStart=BWPStart,
        )
        reBitmap = np.repeat(rbBitmap, 12)
        freqIdx_data = np.where(reBitmap == 1)[0]
        startPrb = 1
    else:
        freqIdx_data = np.arange(12 * (startPrb - 1), 12 * (startPrb + nPrb - 1))

    for idxSym in symAll:
        if resourceAlloc == 0:
            freqIdx = freqIdx_data[
                np.where(Xtf_remap[freqIdx_data, idxSym - 1] == 0)[0]
            ]
        else:
            freqIdx = np.where(Xtf_remap[freqIdx_data, idxSym - 1] == 0)[0]
        if idxSym in symIdx_dmrs:
            if numDmrsCdmGrpsNoData == 1:
                freqIdx = freqIdx[1::2]
            else:
                continue
        nREinSym = len(freqIdx)
        tf_idx = freqIdx + 12 * (startPrb - 1)
        if enablePrcdBf:
            PM_W = _accumulate_numpy_pdsch_precoded_qams(
                precoding_matrix=PM_W,
                layer_qams=Qams,
                resource_grid=xTF,
                numpy_module=np,
                qam_offset=idxQam,
                symbol_elements=nREinSym,
                frequency_indices=tf_idx,
                symbol=idxSym,
            )
            idxQam = idxQam + nREinSym
            continue
        qam_slice = Qams[idxQam : idxQam + nREinSym, :]
        for ant_col, ant in enumerate(antIdx):
            xTF[tf_idx, idxSym - 1, ant] = (
                xTF[tf_idx, idxSym - 1, ant] + qam_slice[:, ant_col]
            )
        idxQam = idxQam + nREinSym
    return xTF


def embed_qams_DL_torch(
    xTF,
    Qams,
    nl,
    portIdx,
    n_scid,
    nlAbove16,
    nPrb,
    BWPStart,
    startPrb,
    N_data,
    symIdx_data,
    symIdx_dmrs,
    Xtf_remap,
    numDmrsCdmGrpsNoData,
    enablePrcdBf,
    PM_W,
    resourceAlloc,
    rbBitmap,
    *,
    prepared_mapping: PreparedQamMapping | None = None,
):
    """Torch-native PDSCH data mapping (IMPLEMENTED-UNVALIDATED)."""

    device = xTF.device if isinstance(xTF, torch.Tensor) else resolve_device()
    dtype = (
        xTF.dtype if isinstance(xTF, torch.Tensor) else active_dtype_policy().complex
    )
    grid = torch.as_tensor(xTF, dtype=dtype, device=device)
    qams = reshape_fortran(
        torch.as_tensor(Qams, dtype=dtype, device=device),
        (int(nl), int(N_data)),
    ).transpose(0, 1)
    remap = torch.as_tensor(Xtf_remap, dtype=torch.bool, device=device)
    if int(enablePrcdBf):
        # MATLAB's mixed-type matrix product promotes the QAM operand to the
        # precoder's complex-single type.  A complex128 GEMM changes
        # cancellation residues at FP16 tie points.
        weights = torch.as_tensor(PM_W, dtype=torch.complex64, device=device)
    else:
        weights = None
    mapping = prepared_mapping or prepare_qam_mapping(
        grid=grid,
        portIdx=portIdx,
        n_scid=n_scid,
        nlAbove16=nlAbove16,
        nPrb=nPrb,
        BWPStart=BWPStart,
        startPrb=startPrb,
        symIdx_data=symIdx_data,
        symIdx_dmrs=symIdx_dmrs,
        remap=remap,
        numDmrsCdmGrpsNoData=numDmrsCdmGrpsNoData,
        enablePrcdBf=enablePrcdBf,
        PM_W=PM_W,
        resourceAlloc=resourceAlloc,
        rbBitmap=rbBitmap,
    )

    qam_index = 0
    for symbol, frequency in zip(mapping.symbols, mapping.frequencies, strict=True):
        count = int(frequency.numel())
        values = qams[qam_index : qam_index + count]
        if weights is not None:
            values = _precoding_complex64(values, weights).to(dtype)
            index = (frequency[:, None], symbol - 1, mapping.antennas[None, :])
            grid[index] = (
                grid[index].to(torch.complex64) + values.to(torch.complex64)
            ).to(dtype)
        else:
            grid[frequency[:, None], symbol - 1, mapping.antennas[None, :]] += values
        qam_index += count
    return grid


def _precoding_complex64(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Match MATLAB's single-precision mixed-type matrix product."""

    values = values.to(torch.complex64)
    weights = weights.to(torch.complex64)
    result = values @ weights.transpose(0, 1)
    real = torch.where(result.real.abs() < 1e-15, 0.0, result.real)
    imag = torch.where(result.imag.abs() < 1e-15, 0.0, result.imag)
    return torch.complex(real, imag)


def prepare_qam_mapping(
    grid,
    portIdx,
    n_scid,
    nlAbove16,
    nPrb,
    BWPStart,
    startPrb,
    symIdx_data,
    symIdx_dmrs,
    remap,
    numDmrsCdmGrpsNoData,
    enablePrcdBf,
    PM_W,
    resourceAlloc,
    rbBitmap,
) -> PreparedQamMapping:
    """Derive fixed PDSCH data-mapping indices outside the repeated path."""

    device = grid.device
    data_symbols = [int(value) for value in symIdx_data]
    dmrs_symbols = {int(value) for value in symIdx_dmrs}
    symbol_range = range(
        min(data_symbols[0], min(dmrs_symbols)),
        max(data_symbols[-1], max(dmrs_symbols)) + 1,
    )
    if int(resourceAlloc) == 0:
        bitmap = _rb_bitmap_bits_torch(
            rbBitmap, grid.shape[0] // 12 - int(BWPStart), device
        )
        bitmap = torch.cat(
            (torch.zeros(int(BWPStart), dtype=torch.bool, device=device), bitmap)
        )
        frequency_base = torch.nonzero(
            torch.repeat_interleave(bitmap, 12), as_tuple=False
        ).reshape(-1)
        frequency_offset = 0
    else:
        frequency_base = _device_arange(
            start=12 * (int(startPrb) - 1),
            stop=12 * (int(startPrb) + int(nPrb) - 1),
            step=1,
            device_key=str(device),
        )
        frequency_offset = 12 * (int(startPrb) - 1)

    symbols: list[int] = []
    frequencies: list[torch.Tensor] = []
    for symbol in symbol_range:
        if int(resourceAlloc) == 0:
            frequency = frequency_base[~remap[frequency_base, symbol - 1]]
        else:
            local = torch.nonzero(
                ~remap[frequency_base, symbol - 1], as_tuple=False
            ).reshape(-1)
            frequency = local + frequency_offset
        if symbol in dmrs_symbols:
            if int(numDmrsCdmGrpsNoData) == 1:
                frequency = frequency[1::2]
            else:
                continue
        symbols.append(symbol)
        frequencies.append(frequency)

    if int(enablePrcdBf):
        weights = torch.as_tensor(PM_W, device=device)
        antennas = _device_arange(
            start=0, stop=int(weights.shape[0]), step=1, device_key=str(device)
        )
    else:
        antennas = _device_int64_tensor(
            tuple(
                int(port) - 1 + int(n_scid) * 8 + int(nlAbove16) * 16
                for port in portIdx
            ),
            str(device),
        )
    return PreparedQamMapping(tuple(symbols), tuple(frequencies), antennas)


def _rb_bitmap_bits_torch(rb_bitmap, limit, device):
    values = [int(value) for value in rb_bitmap]
    bits = (
        values
        if all(value in (0, 1) for value in values)
        else [int(bit) for value in values for bit in f"{value:08b}"[::-1]]
    )
    return torch.tensor(bits[: int(limit)], dtype=torch.bool, device=device)


def _device_int64_tensor(values: tuple[int, ...], device_key: str) -> torch.Tensor:
    """Return an immutable device index tensor prepared before graph capture."""

    return device_tuple(values, torch.int64, device_key)


def _device_arange(start: int, stop: int, step: int, device_key: str) -> torch.Tensor:
    """Return an immutable device range prepared before graph capture."""

    return device_tuple(tuple(range(start, stop, step)), torch.int64, device_key)


def _import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install numpy to run native PDSCH QAM embedding") from exc
    return np


def _rb_bitmap_per_prb(np, rbBitmap, numOutputPrbs: int, BWPStart: int):
    values = [int(value) for value in rbBitmap]
    rbBitmap_perbit = values if all(value in (0, 1) for value in values) else []
    if not rbBitmap_perbit:
        for value in values:
            rbBitmap_perbit.extend(int(bit) for bit in f"{value:08b}"[::-1])
    rbBitmap_perbit = rbBitmap_perbit[: numOutputPrbs - BWPStart]
    return np.concatenate(
        [
            np.zeros(BWPStart, dtype=np.uint8),
            np.asarray(rbBitmap_perbit, dtype=np.uint8),
        ]
    )


__all__ = [
    "PreparedQamMapping",
    "embed_qams_DL",
    "embed_qams_DL_torch",
    "prepare_qam_mapping",
]

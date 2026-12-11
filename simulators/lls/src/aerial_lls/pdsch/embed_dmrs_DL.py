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

"""Line-by-line translation of ``nr_matlab/pxsch/embed_dmrs_DL.m``."""

from __future__ import annotations

from dataclasses import dataclass
from types import ModuleType as _ModuleType
from typing import Any

import torch

from aerial_lls.runtime.device_constants import device_tuple
from aerial_lls.runtime.numerical_policy import active_dtype_policy, resolve_device


@dataclass(frozen=True, slots=True)
class PreparedDmrsMapping:
    """Static indices and OCC tensors for one PDSCH DMRS mapping."""

    symbols: torch.Tensor
    scrambling: torch.Tensor
    frequency: torch.Tensor
    f_occ: torch.Tensor
    t_occ: torch.Tensor
    antennas: torch.Tensor | None


def _accumulate_numpy_pdsch_precoded_dmrs(
    precoding_matrix: Any,
    dmrs_symbols: list[int],
    dmrs_energy: float,
    resource_grid: Any,
    numpy_module: _ModuleType,
    dmrs_layer_reference: Any,
    layer_index: int,
    dmrs_frequencies: Any,
    port_frequency_offset: int,
) -> Any:
    """Accumulate NumPy PDSCH DMRS precoding with the existing complex-single casts and residue cutoff."""
    precoding_matrix = numpy_module.asarray(
        precoding_matrix, dtype=numpy_module.complex64
    )
    antenna_count = precoding_matrix.shape[0]
    for dmrs_index, symbol in enumerate(dmrs_symbols):
        dmrs_values = (
            numpy_module.sqrt(dmrs_energy)
            * dmrs_layer_reference[:, dmrs_index : dmrs_index + 1]
        ).astype(numpy_module.complex64)
        precoded_dmrs = (
            dmrs_values @ precoding_matrix[:, layer_index : layer_index + 1].T
        )
        precoded_dmrs.real[numpy_module.abs(precoded_dmrs.real) < 1e-15] = 0.0
        precoded_dmrs.imag[numpy_module.abs(precoded_dmrs.imag) < 1e-15] = 0.0
        for antenna in range(antenna_count):
            resource_grid[
                dmrs_frequencies + port_frequency_offset, symbol - 1, antenna
            ] = (
                resource_grid[
                    dmrs_frequencies + port_frequency_offset, symbol - 1, antenna
                ].astype(numpy_module.complex64)
                + precoded_dmrs[:, antenna]
            ).astype(numpy_module.complex64)
    return precoding_matrix


def embed_dmrs_DL(
    Xtf: Any,
    r_dmrs: Any,
    nl: int,
    portIdx: list[int],
    n_scid: int,
    nlAbove16: int,
    symIdx_dmrs: list[int],
    Nt_dmrs: int,
    energy: float,
    nPrb: int,
    BWPStart: int,
    startPrb: int,
    pdschTable: Any,
    refPoint: int,
    enablePrcdBf: int,
    PM_W: Any,
    resourceAlloc: int,
    rbBitmap: Any,
    *,
    prepared_mapping: PreparedDmrsMapping | None = None,
):
    if isinstance(Xtf, torch.Tensor) or isinstance(r_dmrs, torch.Tensor):
        return embed_dmrs_DL_torch(
            Xtf=Xtf,
            r_dmrs=r_dmrs,
            nl=nl,
            portIdx=portIdx,
            n_scid=n_scid,
            nlAbove16=nlAbove16,
            symIdx_dmrs=symIdx_dmrs,
            Nt_dmrs=Nt_dmrs,
            energy=energy,
            nPrb=nPrb,
            BWPStart=BWPStart,
            startPrb=startPrb,
            pdschTable=pdschTable,
            refPoint=refPoint,
            enablePrcdBf=enablePrcdBf,
            PM_W=PM_W,
            resourceAlloc=resourceAlloc,
            rbBitmap=rbBitmap,
            prepared_mapping=prepared_mapping,
        )
    np = _import_numpy()

    fOCC_table = pdschTable.fOCC_table
    grid_table = pdschTable.grid_table
    tOCC_table = pdschTable.tOCC_table

    if resourceAlloc == 0:
        len_r_dmrs = r_dmrs.shape[0]
        numOutputPrbs = Xtf.shape[0] // 12
        tmp_scramIdx = np.arange(len_r_dmrs).reshape(6, -1, order="F")
        rbBitmap_unpadded = _rb_bitmap_bits(np, rbBitmap, numOutputPrbs - BWPStart)
        rbBitmap = np.concatenate(
            [np.zeros(BWPStart, dtype=np.uint8), rbBitmap_unpadded]
        )
        nPrb = int(np.sum(rbBitmap))
        if refPoint == 0:
            scramIdx = tmp_scramIdx[:, rbBitmap.astype(bool)].reshape(-1, order="F")
        else:
            scram_bitmap = np.concatenate(
                [
                    rbBitmap_unpadded,
                    np.zeros(numOutputPrbs - rbBitmap_unpadded.size, dtype=np.uint8),
                ]
            )
            scramIdx = tmp_scramIdx[:, scram_bitmap.astype(bool)].reshape(-1, order="F")
    elif refPoint == 0:
        scramIdx = np.arange((startPrb - 1) * 6, (startPrb + nPrb - 1) * 6)
    else:
        scramIdx = (startPrb - 1 - BWPStart) * 6 + np.arange(nPrb * 6)

    r = r_dmrs[np.ix_(scramIdx, [sym - 1 for sym in symIdx_dmrs], [n_scid])][:, :, 0]
    _unused_nDmrs = len(symIdx_dmrs)

    if resourceAlloc == 0:
        reBitmap_dmrs = np.repeat(rbBitmap, 12)
        reBitmap_dmrs[1::2] = 0
        freqIdx_dmrs = np.where(reBitmap_dmrs == 1)[0]
    else:
        freqIdx_dmrs = 12 * (startPrb - 1) + np.arange(0, nPrb * 12, 2)

    fOCC = np.ones((6 * nPrb, 1), dtype=np.float64)
    fOCC[1::2, 0] = -1
    fOCC = np.tile(fOCC, (1, Nt_dmrs))

    tOCC = np.ones((1, Nt_dmrs), dtype=np.float64)
    tOCC[0, 1::2] = -1
    tOCC = np.tile(tOCC, (6 * nPrb, 1))

    for i in range(nl):
        r_layer = r.copy()
        port = portIdx[i]
        if fOCC_table[port - 1]:
            r_layer = fOCC * r_layer
        if tOCC_table[port - 1]:
            r_layer = tOCC * r_layer
        delta = grid_table[port - 1]
        if enablePrcdBf:
            PM_W = _accumulate_numpy_pdsch_precoded_dmrs(
                precoding_matrix=PM_W,
                dmrs_symbols=symIdx_dmrs,
                dmrs_energy=energy,
                resource_grid=Xtf,
                numpy_module=np,
                dmrs_layer_reference=r_layer,
                layer_index=i,
                dmrs_frequencies=freqIdx_dmrs,
                port_frequency_offset=delta,
            )
            continue
        ant = port - 1 + 8 * n_scid + nlAbove16 * 16
        Xtf[np.ix_(freqIdx_dmrs + delta, [sym - 1 for sym in symIdx_dmrs], [ant])] = (
            Xtf[np.ix_(freqIdx_dmrs + delta, [sym - 1 for sym in symIdx_dmrs], [ant])]
            + np.sqrt(energy) * r_layer[:, :, None]
        )
    return Xtf


def embed_dmrs_DL_torch(
    Xtf,
    r_dmrs,
    nl,
    portIdx,
    n_scid,
    nlAbove16,
    symIdx_dmrs,
    Nt_dmrs,
    energy,
    nPrb,
    BWPStart,
    startPrb,
    pdschTable,
    refPoint,
    enablePrcdBf,
    PM_W,
    resourceAlloc,
    rbBitmap,
    *,
    prepared_mapping: PreparedDmrsMapping | None = None,
):
    """Torch-native PDSCH DMRS mapping (IMPLEMENTED-UNVALIDATED)."""

    device = Xtf.device if isinstance(Xtf, torch.Tensor) else resolve_device()
    dtype = (
        Xtf.dtype if isinstance(Xtf, torch.Tensor) else active_dtype_policy().complex
    )
    grid = torch.as_tensor(Xtf, dtype=dtype, device=device)
    dmrs = torch.as_tensor(r_dmrs, dtype=dtype, device=device)
    mapping = prepared_mapping or prepare_dmrs_mapping(
        grid=grid,
        dmrs=dmrs,
        symIdx_dmrs=symIdx_dmrs,
        Nt_dmrs=Nt_dmrs,
        nPrb=nPrb,
        BWPStart=BWPStart,
        startPrb=startPrb,
        refPoint=refPoint,
        enablePrcdBf=enablePrcdBf,
        PM_W=PM_W,
        resourceAlloc=resourceAlloc,
        rbBitmap=rbBitmap,
    )
    symbols = mapping.symbols
    values = dmrs[mapping.scrambling[:, None], symbols[None, :], int(n_scid)]
    weights = (
        torch.as_tensor(PM_W, dtype=torch.complex64, device=device)
        if int(enablePrcdBf)
        else None
    )
    amplitude = float(energy) ** 0.5
    for layer in range(int(nl)):
        layer_values = values
        port = int(portIdx[layer])
        if bool(pdschTable.fOCC_table[port - 1]):
            layer_values = mapping.f_occ * layer_values
        if bool(pdschTable.tOCC_table[port - 1]):
            layer_values = mapping.t_occ * layer_values
        layer_frequency = mapping.frequency + int(pdschTable.grid_table[port - 1])
        if weights is not None:
            assert mapping.antennas is not None
            # MATLAB casts the DMRS layer and precoder to complex single
            # before multiplication, then removes negligible cancellation
            # residues before accumulating into the double-precision grid.
            dmrs_layer = (amplitude * layer_values).to(torch.complex64)
            contribution = dmrs_layer[:, :, None] * weights[:, layer][None, None, :]
            real = torch.where(contribution.real.abs() < 1e-15, 0.0, contribution.real)
            imag = torch.where(contribution.imag.abs() < 1e-15, 0.0, contribution.imag)
            contribution = torch.complex(real, imag).to(dtype)
            index = (
                layer_frequency[:, None, None],
                symbols[None, :, None],
                mapping.antennas[None, None, :],
            )
            grid[index] = (
                grid[index].to(torch.complex64) + contribution.to(torch.complex64)
            ).to(dtype)
        else:
            antenna = port - 1 + 8 * int(n_scid) + 16 * int(nlAbove16)
            grid[layer_frequency[:, None], symbols[None, :], antenna] += (
                amplitude * layer_values
            )
    return grid


def prepare_dmrs_mapping(
    grid,
    dmrs,
    symIdx_dmrs,
    Nt_dmrs,
    nPrb,
    BWPStart,
    startPrb,
    refPoint,
    enablePrcdBf,
    PM_W,
    resourceAlloc,
    rbBitmap,
) -> PreparedDmrsMapping:
    """Derive fixed PDSCH DMRS indices and OCC tensors before replay."""

    device = grid.device
    dtype = grid.dtype
    symbols = _device_int64_tensor(
        tuple(int(symbol) - 1 for symbol in symIdx_dmrs), str(device)
    )
    if int(resourceAlloc) == 0:
        unpadded = _rb_bitmap_bits_torch(
            rbBitmap, grid.shape[0] // 12 - int(BWPStart), device
        )
        bitmap = torch.cat(
            (torch.zeros(int(BWPStart), dtype=torch.bool, device=device), unpadded)
        )
        nPrb = int(bitmap.sum().item())
        temp = (
            _device_arange(
                start=0, stop=int(dmrs.shape[0]), step=1, device_key=str(device)
            )
            .reshape(-1, 6)
            .transpose(0, 1)
        )
        selected = (
            bitmap
            if int(refPoint) == 0
            else torch.cat(
                (
                    unpadded,
                    torch.zeros(
                        temp.shape[1] - unpadded.numel(),
                        dtype=torch.bool,
                        device=device,
                    ),
                )
            )
        )
        scrambling = temp[:, selected].transpose(0, 1).reshape(-1)
        re_bitmap = torch.repeat_interleave(bitmap, 12)
        re_bitmap[1::2] = False
        frequency = torch.nonzero(re_bitmap, as_tuple=False).reshape(-1)
    else:
        base = (
            int(startPrb) - 1
            if int(refPoint) == 0
            else int(startPrb) - 1 - int(BWPStart)
        )
        scrambling = base * 6 + _device_arange(
            start=0, stop=int(nPrb) * 6, step=1, device_key=str(device)
        )
        frequency = 12 * (int(startPrb) - 1) + _device_arange(
            start=0, stop=int(nPrb) * 12, step=2, device_key=str(device)
        )
    f_occ = torch.ones((6 * int(nPrb), int(Nt_dmrs)), dtype=dtype, device=device)
    f_occ[1::2] = -1
    t_occ = torch.ones_like(f_occ)
    t_occ[:, 1::2] = -1
    antennas = None
    if int(enablePrcdBf):
        weights = torch.as_tensor(PM_W, device=device)
        antennas = _device_arange(
            start=0, stop=int(weights.shape[0]), step=1, device_key=str(device)
        )
    return PreparedDmrsMapping(
        symbols=symbols,
        scrambling=scrambling,
        frequency=frequency,
        f_occ=f_occ,
        t_occ=t_occ,
        antennas=antennas,
    )


def _rb_bitmap_bits_torch(rb_bitmap, limit, device):
    values = [int(value) for value in rb_bitmap]
    bits = (
        values
        if all(value in (0, 1) for value in values)
        else [int(bit) for value in values for bit in f"{value:08b}"[::-1]]
    )
    return torch.tensor(bits[: int(limit)], dtype=torch.bool, device=device)


def _device_int64_tensor(values: tuple[int, ...], device_key: str) -> torch.Tensor:
    return device_tuple(values, torch.int64, device_key)


def _device_arange(start: int, stop: int, step: int, device_key: str) -> torch.Tensor:
    return device_tuple(tuple(range(start, stop, step)), torch.int64, device_key)


def _import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install numpy to run native PDSCH DMRS embedding") from exc
    return np


def _rb_bitmap_per_prb(np, rbBitmap, numOutputPrbs: int, BWPStart: int):
    rbBitmap_perbit = _rb_bitmap_bits(np, rbBitmap, numOutputPrbs - BWPStart)
    return np.concatenate(
        [
            np.zeros(BWPStart, dtype=np.uint8),
            np.asarray(rbBitmap_perbit, dtype=np.uint8),
        ]
    )


def _rb_bitmap_bits(np, rbBitmap, limit: int):
    values = [int(value) for value in rbBitmap]
    rbBitmap_perbit = values if all(value in (0, 1) for value in values) else []
    if not rbBitmap_perbit:
        for value in values:
            rbBitmap_perbit.extend(int(bit) for bit in f"{value:08b}"[::-1])
    return np.asarray(rbBitmap_perbit[:limit], dtype=np.uint8)


__all__ = [
    "PreparedDmrsMapping",
    "embed_dmrs_DL",
    "embed_dmrs_DL_torch",
    "prepare_dmrs_mapping",
]

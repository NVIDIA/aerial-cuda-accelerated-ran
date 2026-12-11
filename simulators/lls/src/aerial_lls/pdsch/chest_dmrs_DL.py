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

"""Line-by-line translation of ``chest_dmrs_DL.m``."""

from __future__ import annotations

from typing import Any as _Any

import numpy as np
import torch

from aerial_lls.runtime.device_constants import device_tuple
from aerial_lls.runtime.numerical_policy import active_dtype_policy, resolve_device


def _estimate_pdsch_dmrs_per_re_numpy(
    layers: int,
    received_grid: np.ndarray,
    pdsch_tables: _Any,
    dmrs_energy: float,
    frequency_indices: np.ndarray,
    symbol_indices: np.ndarray,
    dmrs_ports: np.ndarray,
    dmrs_reference: np.ndarray,
    frequency_cover: np.ndarray,
    time_cover: np.ndarray,
) -> np.ndarray:
    """Estimate PDSCH channel coefficients per DMRS resource element with port cover codes."""
    estimates = np.empty(
        (
            len(frequency_indices),
            len(symbol_indices),
            int(layers),
            received_grid.shape[2],
        ),
        complex,
    )
    for antenna in range(received_grid.shape[2]):
        for layer, port in enumerate(dmrs_ports):
            layer_reference = dmrs_reference.copy()
            if bool(np.asarray(pdsch_tables.fOCC_table).reshape(-1)[port]):
                layer_reference *= frequency_cover
            if bool(np.asarray(pdsch_tables.tOCC_table).reshape(-1)[port]):
                layer_reference *= time_cover
            delta = int(np.asarray(pdsch_tables.grid_table).reshape(-1)[port])
            estimates[:, :, layer, antenna] = (
                received_grid[
                    np.ix_(frequency_indices + delta, symbol_indices, [antenna])
                ][:, :, 0]
                * np.conj(layer_reference)
                / np.sqrt(dmrs_energy)
            )
    return estimates


def _estimate_pdsch_dmrs_per_re_torch(
    layers: int,
    pdsch_tables: _Any,
    dmrs_energy: float,
    frequency_indices: torch.Tensor,
    symbol_indices: torch.Tensor,
    received_grid: torch.Tensor,
    dtype: torch.dtype,
    device: torch.device,
    dmrs_ports: list[int],
    dmrs_reference: torch.Tensor,
    frequency_cover: torch.Tensor,
    time_cover: torch.Tensor,
) -> torch.Tensor:
    """Estimate PDSCH channel coefficients per DMRS resource element with port cover codes."""
    estimates = torch.empty(
        (
            frequency_indices.numel(),
            symbol_indices.numel(),
            int(layers),
            received_grid.shape[2],
        ),
        dtype=dtype,
        device=device,
    )
    for antenna in range(received_grid.shape[2]):
        for layer, port in enumerate(dmrs_ports):
            layer_reference = dmrs_reference
            if bool(pdsch_tables.fOCC_table[port]):
                layer_reference = frequency_cover * layer_reference
            if bool(pdsch_tables.tOCC_table[port]):
                layer_reference = time_cover * layer_reference
            delta = int(pdsch_tables.grid_table[port])
            estimates[:, :, layer, antenna] = (
                received_grid[
                    (frequency_indices + delta)[:, None],
                    symbol_indices[None, :],
                    antenna,
                ]
                * layer_reference.conj()
                / float(dmrs_energy) ** 0.5
            )
    return estimates


def chest_dmrs_DL(
    Xtf,
    r_dmrs,
    nl,
    portIdx,
    n_scid,
    symIdx_dmrs,
    Nt_dmrs,
    energy,
    nPrb,
    BWPStart,
    startPrb,
    pdschTable,
    refPoint,
    AdditionalPosition,
    resourceAlloc,
    rbBitmap,
):
    if isinstance(Xtf, torch.Tensor) or isinstance(r_dmrs, torch.Tensor):
        return chest_dmrs_DL_torch(
            Xtf=Xtf,
            r_dmrs=r_dmrs,
            nl=nl,
            portIdx=portIdx,
            n_scid=n_scid,
            symIdx_dmrs=symIdx_dmrs,
            Nt_dmrs=Nt_dmrs,
            energy=energy,
            nPrb=nPrb,
            BWPStart=BWPStart,
            startPrb=startPrb,
            pdschTable=pdschTable,
            refPoint=refPoint,
            AdditionalPosition=AdditionalPosition,
            resourceAlloc=resourceAlloc,
            rbBitmap=rbBitmap,
        )
    Xtf = np.asarray(Xtf)
    r_dmrs = np.asarray(r_dmrs)
    sym = np.asarray(symIdx_dmrs, dtype=int).reshape(-1) - 1
    ports = np.asarray(portIdx, dtype=int).reshape(-1) - 1
    if int(resourceAlloc) == 0:
        bitmap = np.asarray(rbBitmap).astype(bool).reshape(-1)
        num_output_prbs = Xtf.shape[0] // 12
        bitmap = np.r_[
            np.zeros(int(BWPStart), dtype=bool),
            bitmap[: num_output_prbs - int(BWPStart)],
        ]
        nPrb = int(np.sum(bitmap))
        tmp = np.arange(r_dmrs.shape[0]).reshape(6, -1, order="F")
        selected = bitmap if int(refPoint) == 0 else bitmap[int(BWPStart) :]
        # MATLAB permits a shorter logical index and applies it to the leading
        # columns.  NumPy requires an exact axis-length match.
        scram_idx = tmp[:, : selected.size][:, selected].reshape(-1, order="F")
    else:
        base = (
            int(startPrb) - 1
            if int(refPoint) == 0
            else int(startPrb) - 1 - int(BWPStart)
        )
        scram_idx = base * 6 + np.arange(int(nPrb) * 6)
    r = r_dmrs[np.ix_(scram_idx, sym, [int(n_scid)])][:, :, 0]

    if int(resourceAlloc) == 0:
        re_bitmap = np.repeat(bitmap, 12)
        re_bitmap[1::2] = False
        freq = np.flatnonzero(re_bitmap)
    else:
        freq = 12 * (int(startPrb) - 1) + np.arange(0, int(nPrb) * 12, 2)
    f_occ = np.ones((6 * int(nPrb), int(Nt_dmrs)))
    f_occ[1::2, :] = -1
    t_occ = np.ones((6 * int(nPrb), int(Nt_dmrs)))
    t_occ[:, 1::2] = -1
    per_re = _estimate_pdsch_dmrs_per_re_numpy(
        layers=nl,
        received_grid=Xtf,
        pdsch_tables=pdschTable,
        dmrs_energy=energy,
        frequency_indices=freq,
        symbol_indices=sym,
        dmrs_ports=ports,
        dmrs_reference=r,
        frequency_cover=f_occ,
        time_cover=t_occ,
    )
    max_len = int(Nt_dmrs) // (int(AdditionalPosition) + 1)
    out = np.empty(
        (12 * int(nPrb), int(AdditionalPosition) + 1, int(nl), Xtf.shape[2]), complex
    )
    for ant in range(Xtf.shape[2]):
        for layer in range(int(nl)):
            for pos in range(int(AdditionalPosition) + 1):
                temp = np.mean(
                    per_re[:, pos * max_len : (pos + 1) * max_len, layer, ant], axis=1
                )
                per_prb = np.mean(temp.reshape(6, -1, order="F"), axis=0)
                out[:, pos, layer, ant] = np.repeat(per_prb, 12)
    return out


def chest_dmrs_DL_torch(
    Xtf,
    r_dmrs,
    nl,
    portIdx,
    n_scid,
    symIdx_dmrs,
    Nt_dmrs,
    energy,
    nPrb,
    BWPStart,
    startPrb,
    pdschTable,
    refPoint,
    AdditionalPosition,
    resourceAlloc,
    rbBitmap,
):
    """Torch PDSCH LS channel estimator (IMPLEMENTED-UNVALIDATED)."""
    device = Xtf.device if isinstance(Xtf, torch.Tensor) else resolve_device()
    dtype = (
        Xtf.dtype if isinstance(Xtf, torch.Tensor) else active_dtype_policy().complex
    )
    grid = torch.as_tensor(Xtf, dtype=dtype, device=device)
    dmrs = torch.as_tensor(r_dmrs, dtype=dtype, device=device)
    symbols = device_tuple(
        tuple(int(v) - 1 for v in symIdx_dmrs), torch.long, str(device)
    )
    ports = [int(v) - 1 for v in portIdx]
    if int(resourceAlloc) == 0:
        bitmap_values = np.asarray(rbBitmap, dtype=bool).reshape(-1)
        n_output = grid.shape[0] // 12
        bitmap_values = np.concatenate(
            (
                np.zeros(int(BWPStart), dtype=bool),
                bitmap_values[: n_output - int(BWPStart)],
            )
        )
        nPrb = int(np.count_nonzero(bitmap_values))
        selected_values = (
            bitmap_values if int(refPoint) == 0 else bitmap_values[int(BWPStart) :]
        )
        selected_indices = device_tuple(
            tuple(int(value) for value in np.flatnonzero(selected_values)),
            torch.long,
            str(device),
        )
        temp = torch.arange(dmrs.shape[0], device=device).reshape(-1, 6).transpose(0, 1)
        scrambling = (
            temp[:, : selected_values.size]
            .index_select(1, selected_indices)
            .transpose(0, 1)
            .reshape(-1)
        )
        re_bitmap = np.repeat(bitmap_values, 12)
        re_bitmap[1::2] = False
        frequency = device_tuple(
            tuple(int(value) for value in np.flatnonzero(re_bitmap)),
            torch.long,
            str(device),
        )
    else:
        base = (
            int(startPrb) - 1
            if int(refPoint) == 0
            else int(startPrb) - 1 - int(BWPStart)
        )
        scrambling = base * 6 + torch.arange(int(nPrb) * 6, device=device)
        frequency = 12 * (int(startPrb) - 1) + torch.arange(
            0, int(nPrb) * 12, 2, device=device
        )
    reference = dmrs[scrambling[:, None], symbols[None, :], int(n_scid)]
    f_occ = torch.ones((6 * int(nPrb), int(Nt_dmrs)), dtype=dtype, device=device)
    f_occ[1::2] = -1
    t_occ = torch.ones_like(f_occ)
    t_occ[:, 1::2] = -1
    per_re = _estimate_pdsch_dmrs_per_re_torch(
        layers=nl,
        pdsch_tables=pdschTable,
        dmrs_energy=energy,
        frequency_indices=frequency,
        symbol_indices=symbols,
        received_grid=grid,
        dtype=dtype,
        device=device,
        dmrs_ports=ports,
        dmrs_reference=reference,
        frequency_cover=f_occ,
        time_cover=t_occ,
    )
    max_len = int(Nt_dmrs) // (int(AdditionalPosition) + 1)
    out = torch.empty(
        (12 * int(nPrb), int(AdditionalPosition) + 1, int(nl), grid.shape[2]),
        dtype=dtype,
        device=device,
    )
    for pos in range(int(AdditionalPosition) + 1):
        temp = per_re[:, pos * max_len : (pos + 1) * max_len].mean(dim=1)
        per_prb = temp.reshape(int(nPrb), 6, int(nl), grid.shape[2]).mean(dim=1)
        out[:, pos] = torch.repeat_interleave(per_prb, 12, dim=0)
    return out


__all__ = ["chest_dmrs_DL", "chest_dmrs_DL_torch"]

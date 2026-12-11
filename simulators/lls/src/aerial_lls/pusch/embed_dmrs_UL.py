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

"""Line-by-line translation seed for ``nr_matlab/pxsch/embed_dmrs_UL.m``."""

from __future__ import annotations

from types import ModuleType as _ModuleType
from typing import Any

import torch

from aerial_lls.runtime.numerical_policy import active_dtype_policy, resolve_device


def _resolve_numpy_pusch_dmrs_layer_scale(
    pdsch_tables: Any, layers: int, numpy_module: _ModuleType
) -> float:
    """Resolve the existing NumPy PUSCH DMRS layer normalization without changing control reads."""
    simulation_control = getattr(pdsch_tables, "SimCtrl", None)
    normalization_scale = (
        1 / numpy_module.sqrt(layers)
        if simulation_control is not None
        and int(getattr(simulation_control, "normalize_pusch_tx_power_over_layers", 0))
        else 1.0
    )
    return normalization_scale


def embed_dmrs_UL(
    Xtf: Any,
    r_dmrs: Any,
    nl: int,
    portIdx: list[int],
    n_scid: int,
    symIdx_dmrs: list[int],
    Nt_dmrs: int,
    energy: float,
    nPrb: int,
    startPrb: int,
    pdschTable: Any,
    enableTfPrcd: bool,
    enablePrcdBf: int,
    PM_W: Any,
    scrSeq: Any | None = None,
):
    if isinstance(Xtf, torch.Tensor) or isinstance(r_dmrs, torch.Tensor):
        return embed_dmrs_UL_torch(
            Xtf=Xtf,
            r_dmrs=r_dmrs,
            nl=nl,
            portIdx=portIdx,
            n_scid=n_scid,
            symIdx_dmrs=symIdx_dmrs,
            Nt_dmrs=Nt_dmrs,
            energy=energy,
            nPrb=nPrb,
            startPrb=startPrb,
            pdschTable=pdschTable,
            enableTfPrcd=enableTfPrcd,
            enablePrcdBf=enablePrcdBf,
            PM_W=PM_W,
            scrSeq=scrSeq,
        )
    del scrSeq
    np = _import_numpy()
    r_dmrs = np.asarray(r_dmrs, dtype=np.complex128)
    grid_table = pdschTable.grid_table
    nDmrs = len(symIdx_dmrs)

    freqIdx_dmrs = 12 * (startPrb - 1) + np.arange(0, nPrb * 12, 2)
    scramIdx = (startPrb - 1) * 6 + np.arange(nPrb * 6)

    if not enableTfPrcd:
        fOCC_table = pdschTable.fOCC_table
        tOCC_table = pdschTable.tOCC_table
        r = r_dmrs[np.ix_(scramIdx, [sym - 1 for sym in symIdx_dmrs], [n_scid])][
            :, :, 0
        ]
        fOCC = np.ones((6 * nPrb, 1), dtype=np.float64)
        fOCC[1::2, 0] = -1
        fOCC = np.tile(fOCC, (1, Nt_dmrs))
        tOCC = np.ones((1, Nt_dmrs), dtype=np.float64)
        tOCC[0, 1::2] = -1
        tOCC = np.tile(tOCC, (6 * nPrb, 1))
    else:
        r = r_dmrs[np.ix_(scramIdx, [sym - 1 for sym in symIdx_dmrs])]
        fOCC_table = []
        tOCC_table = []

    for i in range(nl):
        if not enableTfPrcd:
            r_layer = r.copy()
            if fOCC_table[portIdx[i] - 1]:
                r_layer = fOCC * r_layer
            if tOCC_table[portIdx[i] - 1]:
                r_layer = tOCC * r_layer
        else:
            r_layer = r.copy()

        delta = grid_table[portIdx[i] - 1]
        antIdx = i

        if enablePrcdBf:
            PM_W = np.asarray(PM_W, dtype=np.complex128)
            qamPrcd = (energy**0.5) * r_layer @ PM_W[:, i : i + 1].T
            nQam = qamPrcd.shape[0]
            nAnt = PM_W[:, i].size
            qamPrcd = qamPrcd.reshape(nQam, nDmrs, nAnt, order="F")
            Xtf[
                np.ix_(
                    freqIdx_dmrs + delta, [sym - 1 for sym in symIdx_dmrs], range(nAnt)
                )
            ] = (
                Xtf[
                    np.ix_(
                        freqIdx_dmrs + delta,
                        [sym - 1 for sym in symIdx_dmrs],
                        range(nAnt),
                    )
                ]
                + qamPrcd
            )
        else:
            layer_scale = _resolve_numpy_pusch_dmrs_layer_scale(pdschTable, nl, np)
            Xtf[
                np.ix_(freqIdx_dmrs + delta, [sym - 1 for sym in symIdx_dmrs], [antIdx])
            ] = (
                Xtf[
                    np.ix_(
                        freqIdx_dmrs + delta, [sym - 1 for sym in symIdx_dmrs], [antIdx]
                    )
                ]
                + layer_scale * (energy**0.5) * r_layer[:, :, None]
            )
    return Xtf


def embed_dmrs_UL_torch(
    Xtf: Any,
    r_dmrs: Any,
    nl: int,
    portIdx: list[int],
    n_scid: int,
    symIdx_dmrs: list[int],
    Nt_dmrs: int,
    energy: float,
    nPrb: int,
    startPrb: int,
    pdschTable: Any,
    enableTfPrcd: bool,
    enablePrcdBf: int,
    PM_W: Any,
    scrSeq: Any | None = None,
) -> torch.Tensor:
    """Embed PUSCH DMRS while preserving a device-resident resource grid."""

    del scrSeq
    device = Xtf.device if isinstance(Xtf, torch.Tensor) else resolve_device()
    dtype = (
        Xtf.dtype if isinstance(Xtf, torch.Tensor) else active_dtype_policy().complex
    )
    grid = torch.as_tensor(Xtf, dtype=dtype, device=device)
    dmrs = torch.as_tensor(r_dmrs, dtype=dtype, device=device)
    symbol_indices = torch.tensor(
        [int(symbol) - 1 for symbol in symIdx_dmrs],
        dtype=torch.int64,
        device=device,
    )
    frequency = 12 * (int(startPrb) - 1) + torch.arange(
        0, int(nPrb) * 12, 2, dtype=torch.int64, device=device
    )
    scrambling = (int(startPrb) - 1) * 6 + torch.arange(
        int(nPrb) * 6, dtype=torch.int64, device=device
    )

    if not enableTfPrcd:
        values = dmrs[scrambling[:, None], symbol_indices[None, :], int(n_scid)]
        f_occ = torch.ones((6 * int(nPrb), int(Nt_dmrs)), dtype=dtype, device=device)
        f_occ[1::2, :] = -1
        t_occ = torch.ones((6 * int(nPrb), int(Nt_dmrs)), dtype=dtype, device=device)
        t_occ[:, 1::2] = -1
        f_occ_table = pdschTable.fOCC_table
        t_occ_table = pdschTable.tOCC_table
    else:
        values = dmrs[scrambling[:, None], symbol_indices[None, :]]
        f_occ = t_occ = None
        f_occ_table = t_occ_table = []

    weights = None
    if int(enablePrcdBf):
        weights = torch.as_tensor(PM_W, dtype=dtype, device=device)

    normalize = getattr(pdschTable, "SimCtrl", None) is not None and int(
        getattr(
            pdschTable.SimCtrl,
            "normalize_pusch_tx_power_over_layers",
            0,
        )
    )
    layer_scale = 1.0 / float(nl) ** 0.5 if normalize else 1.0
    amplitude = float(energy) ** 0.5

    for layer in range(int(nl)):
        layer_values = values
        if not enableTfPrcd:
            if f_occ_table[int(portIdx[layer]) - 1]:
                layer_values = f_occ * layer_values
            if t_occ_table[int(portIdx[layer]) - 1]:
                layer_values = t_occ * layer_values
        delta = int(pdschTable.grid_table[int(portIdx[layer]) - 1])
        layer_frequency = frequency + delta
        if weights is not None:
            contribution = (
                amplitude * layer_values[:, :, None] * weights[:, layer][None, None, :]
            )
            antennas = torch.arange(weights.shape[0], device=device)
            grid[
                layer_frequency[:, None, None],
                symbol_indices[None, :, None],
                antennas[None, None, :],
            ] += contribution
        else:
            grid[
                layer_frequency[:, None],
                symbol_indices[None, :],
                layer,
            ] += layer_scale * amplitude * layer_values
    return grid


def _import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install numpy to run native PUSCH DMRS embedding") from exc
    return np


__all__ = ["embed_dmrs_UL", "embed_dmrs_UL_torch"]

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

"""Line-by-line translation seed for ``nr_matlab/pxsch/LDPC_encode.m``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from aerial_lls.runtime.device_constants import device_resource
from aerial_lls.runtime.numerical_policy import resolve_device

from .core_parity import compute_core_parity
from .extended_parity import compute_extended_parity
from .tables import load_Tanner


@dataclass(frozen=True)
class _PreparedCheckBatch:
    rows: torch.Tensor
    columns: torch.Tensor
    mask: torch.Tensor


@dataclass(frozen=True)
class PreparedLdpcEncodeState:
    """Device-resident Tanner gather plan shared by every matching transport block."""

    core: _PreparedCheckBatch
    extension: _PreparedCheckBatch
    n_variables: int
    n_systematic_variables: int


def LDPC_encode(
    TbCbs: Any,
    C: int,
    K: int,
    F: int,
    BGN: int,
    i_LS: int,
    Zc: int,
    pdschTable: Any | None = None,
):
    if isinstance(TbCbs, torch.Tensor):
        return LDPC_encode_torch(
            TbCbs=TbCbs, C=C, K=K, F=F, BGN=BGN, i_LS=i_LS, Zc=Zc, pdschTable=pdschTable
        )
    np = _import_numpy()
    C = int(C)
    K = int(K)
    F = int(F)
    BGN = int(BGN)
    i_LS = int(i_LS)
    Zc = int(Zc)
    TannerPar = load_Tanner(BGN=BGN, i_LS=i_LS, Zc=Zc, table=pdschTable)
    nV = TannerPar.nV
    nV_sym = TannerPar.nV_sym

    TbCbs = np.asarray(TbCbs, dtype=np.int16).reshape(Zc, nV_sym, C, order="F").copy()
    TbCbs[TbCbs == -1] = 0

    TbCodedCbs = np.zeros((Zc, nV, C), dtype=np.int16)
    TbCodedCbs[:, :nV_sym, :] = TbCbs

    for c in range(C):
        TbCodedCbs[:, nV_sym : nV_sym + 4, c] = compute_core_parity(
            CodedCb=TbCodedCbs[:, :, c], TannerPar=TannerPar, BGN=BGN, Zc=Zc, i_LS=i_LS
        )
        TbCodedCbs[:, nV_sym + 4 :, c] = compute_extended_parity(
            TbCodedCbs[:, :, c], TannerPar, Zc
        )

    TbCodedCbs = np.mod(TbCodedCbs, 2)
    TbCodedCbs = TbCodedCbs.reshape(Zc * nV, C, order="F")

    CleanCW = TbCodedCbs.copy()
    TbCodedCbs[K - F : K, :] = -1
    TbCodedCbs = TbCodedCbs[2 * Zc :, :]
    return TbCodedCbs, CleanCW


def LDPC_encode_torch(
    TbCbs: Any,
    C: int,
    K: int,
    F: int,
    BGN: int,
    i_LS: int,
    Zc: int,
    pdschTable: Any | None = None,
    *,
    device=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    target = (
        TbCbs.device
        if isinstance(TbCbs, torch.Tensor) and device is None
        else resolve_device(device)
    )
    blocks, k, filler = int(C), int(K), int(F)
    bgn, lifting_size = int(BGN), int(Zc)
    tanner = load_Tanner(BGN=bgn, i_LS=int(i_LS), Zc=lifting_size, table=pdschTable)
    prepared = _prepared_ldpc_encode_state(
        bgn=bgn, i_ls=int(i_LS), lifting_size=lifting_size, device_key=str(target)
    )
    values = torch.as_tensor(TbCbs, dtype=torch.int16, device=target)
    values = (
        values.reshape(k, blocks)
        .transpose(0, 1)
        .reshape(blocks, tanner.nV_sym, lifting_size)
        .permute(2, 1, 0)
        .clone()
    )
    values[values == -1] = 0
    coded = torch.zeros(
        (lifting_size, tanner.nV, blocks), dtype=torch.int16, device=target
    )
    coded[:, : tanner.nV_sym] = values

    core_initial = _compute_check_batch(coded, prepared.core)
    core = _compute_core_parity_batch(
        initial=core_initial, bgn=bgn, lifting_size=lifting_size, i_ls=int(i_LS)
    )
    coded[:, tanner.nV_sym : tanner.nV_sym + 4, :] = core
    coded[:, tanner.nV_sym + 4 :, :] = _compute_check_batch(coded, prepared.extension)

    coded = torch.remainder(coded, 2)
    matrix = coded.permute(2, 1, 0).reshape(blocks, -1).transpose(0, 1)
    clean = matrix.clone()
    matrix[k - filler : k] = -1
    return matrix[2 * lifting_size :], clean


def _compute_check_batch(
    coded: torch.Tensor, prepared: _PreparedCheckBatch
) -> torch.Tensor:
    """Evaluate a group of independent Tanner rows for all code blocks."""

    gathered = coded[prepared.rows, prepared.columns]
    summed = torch.sum(gathered * prepared.mask[..., None], dim=2, dtype=torch.int64)
    return summed.permute(1, 0, 2).to(torch.int16)


def _compute_core_parity_batch(
    initial: torch.Tensor, bgn: int, lifting_size: int, i_ls: int
) -> torch.Tensor:
    """Solve the four core parity columns for every code block together."""

    parity = torch.zeros_like(initial)
    if bgn == 1:
        if i_ls == 7:
            parity[:, 0] = torch.roll(initial.sum(dim=1), 105 % lifting_size, dims=0)
            parity[:, 1] = initial[:, 0] + parity[:, 0]
            parity[:, 3] = initial[:, 3] + parity[:, 0]
            parity[:, 2] = initial[:, 2] + parity[:, 3]
        else:
            parity[:, 0] = initial.sum(dim=1)
            parity[:, 1] = initial[:, 0] + torch.roll(parity[:, 0], -1, dims=0)
            parity[:, 2] = initial[:, 1] + parity[:, 0] + parity[:, 1]
            parity[:, 3] = initial[:, 2] + parity[:, 2]
    elif i_ls in (4, 8):
        parity[:, 0] = initial.sum(dim=1)
        parity[:, 1] = initial[:, 0] + torch.roll(parity[:, 0], -1, dims=0)
        parity[:, 2] = initial[:, 1] + parity[:, 1]
        parity[:, 3] = initial[:, 2] + parity[:, 0] + parity[:, 2]
    else:
        parity[:, 0] = torch.roll(initial.sum(dim=1), 1, dims=0)
        parity[:, 1] = initial[:, 0] + parity[:, 0]
        parity[:, 2] = initial[:, 1] + parity[:, 1]
        parity[:, 3] = initial[:, 3] + parity[:, 0]
    return parity


def _prepared_ldpc_encode_state(
    bgn: int, i_ls: int, lifting_size: int, device_key: str
) -> PreparedLdpcEncodeState:
    key = (int(bgn), int(i_ls), int(lifting_size), str(device_key))
    return device_resource(
        "ldpc:encode-state",
        key,
        lambda: _build_prepared_ldpc_encode_state(*key),
        family="ldpc",
        kind="device-plan",
    )


def _build_prepared_ldpc_encode_state(
    bgn: int, i_ls: int, lifting_size: int, device_key: str
) -> PreparedLdpcEncodeState:
    tanner = load_Tanner(bgn, i_ls, lifting_size)
    target = torch.device(device_key)
    return PreparedLdpcEncodeState(
        core=_prepare_check_batch(
            tanner=tanner, checks=range(4), lifting_size=lifting_size, device=target
        ),
        extension=_prepare_check_batch(
            tanner=tanner,
            checks=range(4, tanner.nC),
            lifting_size=lifting_size,
            device=target,
        ),
        n_variables=int(tanner.nV),
        n_systematic_variables=int(tanner.nV_sym),
    )


def _prepare_check_batch(tanner, checks, lifting_size, device):
    checks = tuple(int(check) for check in checks)
    counts = [int(tanner.numNeighbors[check]) for check in checks]
    max_neighbors = max(counts, default=0)
    rows = torch.zeros((len(checks), lifting_size, max_neighbors), dtype=torch.int64)
    columns = torch.zeros_like(rows)
    mask = torch.zeros_like(rows, dtype=torch.int16)
    base_rows = torch.arange(lifting_size, dtype=torch.int64)[:, None]
    for output, (check, count) in enumerate(zip(checks, counts, strict=True)):
        indices = (
            torch.as_tensor(tanner.NeighborIdx[check], dtype=torch.int64)[:count] - 1
        )
        shifts = torch.as_tensor(tanner.NeighborShift[check], dtype=torch.int64)[:count]
        rows[output, :, :count] = torch.remainder(
            base_rows + shifts[None, :], lifting_size
        )
        columns[output, :, :count] = indices[None, :]
        mask[output, :, :count] = 1
    return _PreparedCheckBatch(
        rows=rows.to(device), columns=columns.to(device), mask=mask.to(device)
    )


def _import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install numpy to run native PDSCH LDPC encode") from exc
    return np


__all__ = ["LDPC_encode", "LDPC_encode_torch", "PreparedLdpcEncodeState"]

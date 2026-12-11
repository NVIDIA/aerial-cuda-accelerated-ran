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

"""Inter-cell interference covariance for the receiver.

The per-UE receive processing now lives in
:mod:`aerial_sls.receiver.receive_batch` (the single batched receiver). This
module retains the shared inter-cell covariance accumulation:

* :func:`_cov_sequential` — the bit-exact reference accumulation order
  (``for tmpi in strong``), the CPU / ``float64`` reference path.
* :func:`_cov_batched` — the grouped-by-rank batched accumulation (the CUDA
  path), float-equal to the sequential reference.
* :func:`_inter_cell_cov` — dispatches to the batched form on CUDA, the
  sequential form otherwise.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch

from .covariance import _covariance_dtype, _interference_outer

__all__ = [
    "_cov_batched",
    "_cov_sequential",
    "_inter_cell_cov",
    "inter_cell_cov_ue_batched",
]


def _cov_sequential(
    strong: Iterable[int],
    n_alloc: int,
    nsub: int,
    total_res: int,
    num_rx: int,
    rnk_h: torch.Tensor,
    bf: torch.Tensor,
    icir: torch.Tensor,
) -> torch.Tensor:
    """Inter-cell interference covariance, one tiny kernel per (interferer, PRBG).

    ``rcov[sl] += (icir·bf)(icir·bf)ᴴ`` summed over every strong interferer and PRBG
    allocation, accumulating into the per-allocation subcarrier block. This is the
    reference accumulation order (``for tmpi in strong``). Complex64 channels
    use complex128 outer products and accumulation to retain the noise floor.
    """
    rcov = torch.zeros(total_res, num_rx, num_rx, dtype=_covariance_dtype(icir), device=icir.device)
    for tmpi in strong:
        for i_prbg in range(n_alloc):
            totrnk = int(rnk_h[tmpi, 0, :, i_prbg].sum())
            if totrnk == 0:
                continue
            sl = slice(i_prbg * nsub, (i_prbg + 1) * nsub)
            bf_h = icir[tmpi, sl] @ bf[tmpi, :, 0:totrnk, i_prbg]
            rcov[sl] = rcov[sl] + _interference_outer(bf_h)
    return rcov


def _build_cov_groups(
    strong: Iterable[int],
    n_alloc: int,
    rnk_h: torch.Tensor,
    dev: torch.device,
) -> dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Pre-build rank-group index tensors for :func:`_cov_batched`.

    Factored out so callers can build groups once per unique ``strong`` set per
    slot and reuse them across the 30 per-UE ``_cov_batched`` calls, eliminating
    repeated ``torch.tensor([...], device=dev)`` H2D copies.

    Returns a dict mapping each distinct total-rank value to ``(ti, ai, ar)``
    CUDA index tensors (``int64``, shape ``(G,)``).
    """
    by_rank: dict[int, list[tuple[int, int]]] = {}
    for tmpi in strong:
        for i_prbg in range(n_alloc):
            r = int(rnk_h[tmpi, 0, :, i_prbg].sum())
            if r > 0:
                by_rank.setdefault(r, []).append((tmpi, i_prbg))
    return {
        r: (
            torch.tensor([t for t, _ in grp], device=dev),
            torch.tensor([a for _, a in grp], device=dev),
            torch.arange(len(grp), device=dev),
        )
        for r, grp in by_rank.items()
    }


def _cov_batched(
    strong: Iterable[int],
    n_alloc: int,
    nsub: int,
    total_res: int,
    num_rx: int,
    num_tx: int,
    rnk_h: torch.Tensor,
    bf: torch.Tensor,
    icir: torch.Tensor,
    groups: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
) -> torch.Tensor:
    """Same covariance, with the per-term work **grouped by total rank** and batched.

    The per-(interferer, PRBG) terms are evaluated as batched matmul / Hermitian-outer
    / ``index_add_`` instead of one tiny kernel each.
    Grouping by rank keeps every batch dense because the beamformer column count
    is constant within a group. This avoids padding and reduces the launch count
    from O(|strong|·n_alloc) tiny kernels to O(distinct ranks) batched kernels.

    Reorders the per-term float accumulation, so it is used **only on CUDA** (already
    distributional, not bit-parity); the CPU reference uses :func:`_cov_sequential`.

    Args:
        strong: Set of interferer cell indices.
        n_alloc: Number of allocated PRBGs.
        nsub: Subcarriers per PRBG.
        total_res: Total resource blocks (``n_alloc * nsub``).
        num_rx: Number of receive antennas.
        num_tx: Number of transmit antennas.
        rnk_h: Channel matrix rank tensor, shape ``(numCells, 1, numLayers, n_alloc)``.
        bf: Beamformer matrices, shape ``(numCells, numTx, maxRank, n_alloc)``.
        icir: Inter-cell interference + noise covariance, shape
            ``(numCells, total_res, num_rx, num_tx)``.
        groups: Optional pre-built rank-group index tensors from
            :func:`_build_cov_groups`.  When provided the ``torch.tensor``
            H2D copies that dominate per-UE overhead are skipped entirely.
    """
    dev = icir.device
    if groups is None:
        groups = _build_cov_groups(strong, n_alloc, rnk_h, dev)
    rcov = torch.zeros(n_alloc, nsub, num_rx, num_rx, dtype=_covariance_dtype(icir), device=dev)
    if groups:
        icir_b = icir.view(icir.shape[0], n_alloc, nsub, num_rx, num_tx)
        for r, (ti, ai, ar) in groups.items():
            icir_g = icir_b[ti, ai]  # (G, nsub, numRx, numTx)
            bf_g = bf[ti, :, 0:r, :][ar, :, :, ai]  # (G, numTx, r)
            bf_h = icir_g @ bf_g.unsqueeze(1)  # (G, nsub, numRx, r)
            rcov.index_add_(0, ai, _interference_outer(bf_h))
    return rcov.view(total_res, num_rx, num_rx)


def _cov_group_terms_ue(
    masks_cpu: torch.Tensor,
    n_alloc: int,
    totrnk_cpu: torch.Tensor,
) -> dict[int, list[tuple[int, int, int]]]:
    """Group the ``(e, tmpi, i_prbg)`` covariance term triples by shared total rank.

    Enumerates in the reference ``(e, tmpi, i_prbg)`` order — keeping UE ``e`` treats
    cell ``tmpi`` as a strong interferer and ``totrnk(tmpi, i_prbg) > 0`` — so the
    rank-key insertion order and each group's membership order are deterministic.
    """
    by_rank: dict[int, list[tuple[int, int, int]]] = {}
    E, num_cells = masks_cpu.shape
    for e in range(E):
        for tmpi in range(num_cells):
            if not bool(masks_cpu[e, tmpi]):
                continue
            for i_prbg in range(n_alloc):
                r = int(totrnk_cpu[tmpi, i_prbg])
                if r > 0:
                    by_rank.setdefault(r, []).append((e, tmpi, i_prbg))
    return by_rank


def _cov_groups_ue_to_tensors(
    by_rank: dict[int, list[tuple[int, int, int]]],
    dev: torch.device,
) -> dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Materialize each rank group's ``(ue_idx, cell_idx, alloc_idx)`` index tensors."""
    return {
        r: (
            torch.tensor([e for e, _, _ in grp], device=dev),
            torch.tensor([t for _, t, _ in grp], device=dev),
            torch.tensor([a for _, _, a in grp], device=dev),
        )
        for r, grp in by_rank.items()
    }


def _build_cov_groups_ue(
    strong_masks: torch.Tensor,
    n_alloc: int,
    rnk_h: torch.Tensor,
    dev: torch.device,
) -> dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Pre-build rank-group index tensors for :func:`inter_cell_cov_ue_batched`.

    The UE-axis analog of :func:`_build_cov_groups`: enumerates the term triples
    ``(e, tmpi, i_prbg)`` where UE ``e`` treats cell ``tmpi`` as a strong interferer
    and the shared total rank ``totrnk(tmpi, i_prbg) > 0``. ``totrnk`` is shared
    across UEs (it depends only on ``rnk_h``), so it is computed once.

    Returns a dict mapping each distinct total-rank value ``r`` to
    ``(ue_idx, cell_idx, alloc_idx)`` int64 index tensors, each shape ``(G_r,)``.
    """
    del n_alloc, dev
    totrnk = rnk_h[:, 0].sum(dim=1).round().long()
    hits = (strong_masks[:, :, None] & (totrnk > 0)[None]).nonzero()
    if hits.numel() == 0:
        return {}
    ranks = totrnk[hits[:, 1], hits[:, 2]]
    groups = {}
    for rank in torch.unique(ranks).tolist():
        ue_indices, cell_indices, allocations = hits[ranks == rank].unbind(dim=1)
        groups[rank] = (ue_indices, cell_indices, allocations)
    return groups


def inter_cell_cov_ue_batched(
    strong_masks: torch.Tensor,
    n_alloc: int,
    nsub: int,
    total_res: int,
    num_rx: int,
    num_tx: int,
    rnk_h: torch.Tensor,
    bf: torch.Tensor,
    cfr_interf: torch.Tensor,
) -> torch.Tensor:
    """Inter-cell covariance for E eligible UEs at once (CUDA fast path).

    Equivalent (up to float-accumulation order) to looping :func:`_inter_cell_cov`
    over the E UEs. Groups the ``(UE, interferer-cell, PRBG)`` terms by total rank so
    each batch is dense, then ``bf_h = cfr_interf·bf`` -> interference covariance ->
    scatter-add into the per-UE ``rcov``. Mirrors :func:`_cov_batched`'s 3-line core,
    with a UE axis folded into the scatter index.

    Args:
        strong_masks: ``(E, num_cells)`` bool — each UE's strong interferers.
        n_alloc: Number of allocated PRBGs.
        nsub: Subcarriers per PRBG.
        total_res: Total resource blocks (``n_alloc * nsub``).
        num_rx: Number of receive antennas.
        num_tx: Number of transmit antennas.
        rnk_h: ``(num_cells, 1, num_layers, n_alloc)`` — shared rank tensor.
        bf:    ``(num_cells, num_tx, max_rank, n_alloc)`` — shared beamformers.
        cfr_interf: ``(E, num_cells, total_res, num_rx, num_tx)`` — per-UE interferer CFR.

    Returns:
        ``(E, total_res, num_rx, num_rx)`` linear interference covariance on the
        channel device; complex64 channels use complex128 covariance accumulation.
    """
    dev = cfr_interf.device
    E = strong_masks.shape[0]
    groups = _build_cov_groups_ue(strong_masks, n_alloc, rnk_h, dev)
    # rcov flattened over (UE, PRBG); each scatter index is e*n_alloc + alloc.
    rcov = torch.zeros(
        E * n_alloc, nsub, num_rx, num_rx, dtype=_covariance_dtype(cfr_interf), device=dev
    )
    if groups:
        # view the per-UE CFR by allocation so a single index picks one (nsub, Rx, Tx) block
        cfr_b = cfr_interf.view(E, cfr_interf.shape[1], n_alloc, nsub, num_rx, num_tx)
        for r, (ue_idx, cell_idx, alloc_idx) in groups.items():
            cfr_g = cfr_b[ue_idx, cell_idx, alloc_idx]  # (G, nsub, numRx, numTx)
            n = cell_idx.numel()
            # (G, numTx, r)
            bf_g = bf[cell_idx, :, 0:r, :][torch.arange(n, device=dev), :, :, alloc_idx]
            bf_h = cfr_g @ bf_g.unsqueeze(1)  # (G, nsub, numRx, r)
            rcov.index_add_(0, ue_idx * n_alloc + alloc_idx, _interference_outer(bf_h))
    return rcov.view(E, total_res, num_rx, num_rx)


def _inter_cell_cov(
    strong: Iterable[int],
    n_alloc: int,
    nsub: int,
    total_res: int,
    num_rx: int,
    num_tx: int,
    rnk_h: torch.Tensor,
    bf: torch.Tensor,
    icir: torch.Tensor,
    groups: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
) -> torch.Tensor:
    """Dispatch the inter-cell covariance: batched-by-rank on CUDA, sequential else.

    Same value either way (up to float-accumulation order); the split keeps the CPU
    reference accumulation order while letting CUDA collapse the launch-bound
    per-(interferer, PRBG) loop into a handful of dense batched kernels.

    Args:
        strong: Set of interferer cell indices.
        n_alloc: Number of allocated PRBGs.
        nsub: Subcarriers per PRBG.
        total_res: Total resource blocks (``n_alloc * nsub``).
        num_rx: Number of receive antennas.
        num_tx: Number of transmit antennas.
        rnk_h: Channel matrix rank tensor, shape ``(numCells, 1, numLayers, n_alloc)``.
        bf: Beamformer matrices, shape ``(numCells, numTx, maxRank, n_alloc)``.
        icir: Inter-cell interference + noise covariance, shape
            ``(numCells, total_res, num_rx, num_tx)``.
        groups: Optional pre-built rank-group tensors (CUDA path only); see
            :func:`_build_cov_groups`.
    """
    if icir.device.type == "cuda":
        return _cov_batched(
            strong, n_alloc, nsub, total_res, num_rx, num_tx, rnk_h, bf, icir, groups=groups
        )
    return _cov_sequential(strong, n_alloc, nsub, total_res, num_rx, rnk_h, bf, icir)

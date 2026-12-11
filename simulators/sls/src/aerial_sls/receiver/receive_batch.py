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

"""Two-pass batched MMSE-IRC downlink receiver.

The first pass collects channel and covariance matrices for every scheduled
HARQ process. One batched MMSE-IRC solve feeds the HARQ, EESM, and OLLA work in
the second pass.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from ..feedback.csirs import generate_user_feedback_prbg
from ..harq import harq_model_from_params
from ..harq.protocol import HarqModel, HarqStepInput
from ..link_adaptation import OllaFeedback
from ..phy.eesm import eesm_rx, eesm_rx_batched
from ..phy.mmse import mmse_irc
from ..shared.rng import draw_device
from ..state import occupied
from .bler import _validate_bler
from .covariance import _covariance_dtype, _interference_outer
from .frequency import (
    frequency_interference_covariance,
    instance_precoders,
    physical_frequency_samples,
)
from .receive import _build_cov_groups, _inter_cell_cov

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ..feedback.process import CsiFeedbackReport, FeedbackProcess, _FeedbackUpdates
    from ..phy.parameters import PhyParams
    from ..sim_params import SimParams
    from ..state import LinkState


# Cached rows are keyed by UE and retain the channel coherence-block index.
type _ChannelCache = dict[int, tuple[int, torch.Tensor]]
# Pass 1 returns beamformed channels, covariances, process metadata, and link state.
type _Pass1Result = tuple[list[torch.Tensor], list[torch.Tensor], list[_ProcMeta], LinkState]


def _configured_phy(p: SimParams) -> PhyParams:
    assert p.phy is not None
    return p.phy


__all__: list[str] = []


# ---------------------------------------------------------------------------
# Slot prefetch: move slot-invariant tensors to CPU, once per slot
# ---------------------------------------------------------------------------


@dataclass
class _CpuTables:
    """The CPU-resident scheduling + HARQ tables the per-process Pass-1 helpers read.

    Bundles the prefetched **scheduling** tensors and **HARQ scalar state**
    (moved to CPU once per slot, so the per-UE receiver loop issues no
    device-to-host transfers), then threaded through ``_ue_proc_matrices`` ->
    ``_proc_alloc_matrices`` / ``_proc_harq_state`` as one bundle instead of a
    dozen loose parameters. On the CPU path every ``.cpu()`` is a no-op.
    """

    # scheduling tensors
    served_ues: torch.Tensor
    served_processes: torch.Tensor
    rnk: torch.Tensor
    mcs: torch.Tensor
    tbs: torch.Tensor
    # HARQ scalar state + MCS table
    harq_allocation_mask: torch.Tensor
    harq_num_attempts: torch.Tensor
    harq_sinr_rows: torch.Tensor
    harq_sinr_cols: torch.Tensor
    harq_coded_tbs: torch.Tensor
    harq_payload_bits: torch.Tensor
    harq_initial_slot: torch.Tensor
    mcs_table: torch.Tensor
    payload_bits: torch.Tensor | None = None

    @classmethod
    def from_link(cls, link: LinkState, p: SimParams) -> _CpuTables:
        """Snapshot canonical scheduling and HARQ tables on the CPU."""
        assert p.phy is not None
        harq = link.harq
        return cls(
            served_ues=link.schedule.served_ues.cpu(),
            served_processes=link.schedule.served_processes.cpu(),
            rnk=link.schedule.rank.cpu(),
            mcs=link.schedule.mcs.cpu(),
            tbs=link.schedule.tbs.cpu(),
            harq_allocation_mask=harq.allocation_mask.cpu(),
            harq_num_attempts=harq.num_attempts.cpu(),
            harq_sinr_rows=harq.sinr_rows.cpu(),
            harq_sinr_cols=harq.sinr_cols.cpu(),
            harq_coded_tbs=harq.coded_tbs.cpu(),
            harq_payload_bits=harq.payload_bits.cpu(),
            harq_initial_slot=harq.initial_slot.cpu(),
            mcs_table=p.phy.mcs_table.cpu(),
            payload_bits=(
                None if link.schedule.payload_bits is None else link.schedule.payload_bits.cpu()
            ),
        )


@dataclass(slots=True)
class _SlotPrefetch:
    """CPU-resident snapshot of slot-invariant state tensors.

    Built once per slot via :func:`_make_slot_prefetch` so that the
    per-UE receiver loop never issues its own device-to-host transfers.
    On the CPU path all ``.cpu()`` calls are no-ops.

    This is the *whole* per-slot prefetch — the single bulk device→host transfer
    the CUDA fast path does once per slot. It holds three things used at different
    depths, which is why it is more than a :class:`_CpuTables`:

    * the per-UE **selectors** (``serving_cell`` / ``active_ues``),
      sliced per UE by the slot loop and ``_collect_ue_pass1`` (never passed to the
      per-process helpers);
    * a :class:`_CpuTables` **bundle** — the minimal scheduling/HARQ table set the
      per-process helpers actually consume (also built *standalone* via
      :meth:`_CpuTables.from_link` on the CPU path, where there is no prefetch
      to precompute);
    * the **covariance rank-group** index tensors (CUDA only).

    ``harq_sinr_buf`` is intentionally excluded — it is large and lives on the runtime device
    for the GPU Chase-combine step.
    """

    # per-UE selectors (kept out of _CpuTables — used to slice per UE)
    serving_cell: torch.Tensor  # (num_ues,) int32
    active_ues: torch.Tensor  # (num_ues,)
    # scheduling + HARQ tables consumed by the per-process Pass-1 helpers
    tables: _CpuTables
    # pre-built _cov_batched rank-group index tensors (CUDA covariance precompute)
    # Maps frozenset(strong) → {rank: (ti, ai, ar)} built once per unique strong set.
    cov_groups: dict  # dict[frozenset, dict[int, (Tensor, Tensor, Tensor)]]
    scheduled_precoders: dict[tuple[int, int], torch.Tensor]


def _build_scheduled_precoders(link: LinkState, tables: _CpuTables) -> dict:
    """Build each occupied cell/allocation precoder layout once per slot."""
    ranks = tables.rnk[:, 0].permute(0, 2, 1).long()
    occupied_mask = occupied(tables.served_ues).permute(0, 2, 1)
    max_rank = max(1, int(ranks.max()))
    offsets = ranks.cumsum(dim=-1) - ranks
    layers = torch.arange(max_rank, device=ranks.device)
    columns = offsets[..., None] + layers
    valid = occupied_mask[..., None] & (layers < ranks[..., None])

    source = link.tx_precoder.permute(0, 3, 1, 2)
    columns = columns.clamp(max=source.shape[-1] - 1).to(source.device)
    valid = valid.to(source.device)
    index = columns[:, :, None].expand(-1, -1, source.shape[2], -1, -1)
    gathered = source[:, :, :, None].expand(-1, -1, -1, ranks.shape[-1], -1)
    layouts = (gathered.gather(-1, index) * valid[:, :, None]).permute(0, 1, 2, 4, 3)

    occupied_allocations = occupied_mask.any(dim=-1).nonzero(as_tuple=False)
    return {
        (int(cell), int(allocation)): layouts[cell, allocation]
        for cell, allocation in occupied_allocations.tolist()
    }


def _make_slot_prefetch(
    link: LinkState,
    p: SimParams,
    serving_cell: torch.Tensor,
    strong_interferers: list | None = None,
    *,
    build_cov_groups: bool = True,
) -> _SlotPrefetch:
    """Move slot-invariant state tensors to CPU in one bulk transfer.

    Call once per slot, before the per-UE receiver loop.  The returned
    :class:`_SlotPrefetch` eliminates all per-UE / per-process device-to-host syncs in
    ``_collect_ue_pass1``: the scheduling tables and HARQ scalar state + MCS
    table.  ``harq_sinr_buf`` stays on the runtime device.

    When ``strong_interferers`` is provided, it also pre-builds
    :func:`~aerial_sls.receiver.receive._build_cov_groups` index tensors
    once per unique strong set (typically 3 unique sets for 30 UEs at
    Tier 0), eliminating per-UE ``torch.tensor([...], device=dev)`` H2D
    copies inside ``_cov_batched``.
    """
    tables = _CpuTables.from_link(link, p)

    # Covariance precompute: build _cov_batched rank groups per unique strong set.
    cov_groups: dict = {}
    if (
        build_cov_groups
        and strong_interferers is not None
        and p.runtime.device.type == "cuda"
        and link.schedule.frequency_instances is None
    ):
        dev = torch.device(p.runtime.device)
        for si in strong_interferers:
            key = frozenset(int(x) for x in si.reshape(-1).tolist())
            if key not in cov_groups:
                cov_groups[key] = _build_cov_groups(key, p.num_prbgs, tables.rnk, dev)

    return _SlotPrefetch(
        serving_cell=serving_cell.cpu(),
        active_ues=link.traffic.active_mask.cpu(),
        tables=tables,
        cov_groups=cov_groups,
        scheduled_precoders=(
            _build_scheduled_precoders(link, tables)
            if link.schedule.frequency_instances is None
            else {}
        ),
    )


# ---------------------------------------------------------------------------
# Two-pass batched MMSE-IRC
# ---------------------------------------------------------------------------


@dataclass
class _ProcMeta:
    """Receiver inputs for one HARQ process at a zero-based engine slot."""

    ue: int
    cp: int
    slot: int
    n_matrices: int  # Total frequency samples across this process's instances.
    rnk_ue: int  # rank (uniform within proc)
    mcs_ue: int
    harq_retr: bool
    n_attempts: int
    payload_bits: float
    coded_tbs: float
    prb_inds: list  # active allocation indices
    num_mu_list: list  # sorted unique MU-MIMO occupancy (for OLLA)
    mcs_table: torch.Tensor  # CPU lookup table
    stored_sinr: (
        torch.Tensor | None
    )  # the runtime device slice from harq_sinr_buf; None on initial tx
    physical_prbs: int | None = None


@dataclass(frozen=True)
class _ProcessOutcome:
    """One receiver result routed independently to HARQ and OLLA."""

    harq: HarqStepInput
    olla: OllaFeedback | None


def _mmse_one_ue(
    bf_h_allocs: list[torch.Tensor],
    rcov_allocs: list[torch.Tensor],
    num_rx: int,
) -> list[torch.Tensor]:
    """Single ``mmse_irc`` call over all allocation matrices for one UE.

    Thin wrapper over :func:`_batch_all_mmse` that returns one ``(nsub, rnk)``
    tensor per allocation.
    """
    if not bf_h_allocs:
        return []
    rnks = [bfh.shape[-1] for bfh in bf_h_allocs]
    sinr_all = _batch_all_mmse(bf_h_allocs, rcov_allocs, num_rx)
    results: list[torch.Tensor] = []
    offset = 0
    for block, rnk in zip(bf_h_allocs, rnks, strict=True):
        count = block.shape[0]
        results.append(sinr_all[offset : offset + count, :rnk])
        offset += count
    return results


def _pack_mmse_inputs(
    all_bf_h: list[torch.Tensor],
    all_rcov: list[torch.Tensor],
    num_rx: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack frequency blocks with different sample counts and transmission ranks."""
    rnks = [bfh.shape[-1] for bfh in all_bf_h]
    max_rnk = max(rnks)
    counts = [block.shape[0] for block in all_bf_h]
    bf_all = torch.zeros(
        sum(counts),
        num_rx,
        max_rnk,
        dtype=all_bf_h[0].dtype,
        device=all_bf_h[0].device,
    )
    starts = [0]
    for count in counts[:-1]:
        starts.append(starts[-1] + count)
    uniform_width = len(set(counts)) == 1
    for rnk in sorted(set(rnks)):
        indices = [index for index, value in enumerate(rnks) if value == rnk]
        blocks = torch.cat([all_bf_h[index] for index in indices], dim=0)
        if uniform_width:
            nsub = counts[0]
            rank_starts = torch.tensor(indices, device=bf_all.device)[:, None] * nsub
            rows = (rank_starts + torch.arange(nsub, device=bf_all.device)).reshape(-1)
        else:
            rows = torch.cat(
                [
                    torch.arange(starts[index], starts[index] + counts[index], device=bf_all.device)
                    for index in indices
                ]
            )
        bf_all[rows, :, :rnk] = blocks
    rcov_all = torch.cat(all_rcov, dim=0)  # (total_matrices, num_rx, num_rx)
    return bf_all, rcov_all


def _batch_all_mmse(
    all_bf_h: list[torch.Tensor],
    all_rcov: list[torch.Tensor],
    num_rx: int,
) -> torch.Tensor:
    """One ``mmse_irc`` call over all allocation matrices in the slot."""
    bf_all, rcov_all = _pack_mmse_inputs(all_bf_h, all_rcov, num_rx)
    return mmse_irc(bf_all, rcov_all)  # (total_matrices, max_rnk)


def _cfr_h_mat(
    channel_cache: _ChannelCache,
    ue: int,
) -> torch.Tensor:
    """Return this UE's channel from the per-coherence-block prefetch."""
    cached = channel_cache.get(ue)
    if cached is None:
        raise RuntimeError(
            f"no prefetched channel for UE {ue}; ChannelModel.gen_slot must run "
            "before the receiver for every coherence block"
        )
    return cached[1]


def _cfr_matrices(
    *,
    h_mat: torch.Tensor,
    serving: int,
    strong: set,
    range_loss: torch.Tensor,
    freq_idx: torch.Tensor | slice,
    num_cells: int,
    total_res: int,
    num_rx: int,
    num_tx: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Range-loss-scaled serving + interferer CFR matrices from ``h_mat``.

    ``freq_idx`` selects the frequency axis: the subcarrier index tensor for the
    subcarrier path, or ``slice(None)`` for prb/prbg (channel already at band
    granularity).  The per-cell interference gather iterates ``strong`` in its
    native iteration order.
    """
    cfr_serv = (10.0 ** (0.05 * range_loss[serving])).to(h_mat.dtype) * h_mat[serving, freq_idx]
    cfr_interf = torch.zeros(
        num_cells, total_res, num_rx, num_tx, dtype=h_mat.dtype, device=h_mat.device
    )
    for tmpi in strong:
        cfr_interf[tmpi] = (10.0 ** (0.05 * range_loss[tmpi])).to(h_mat.dtype) * h_mat[
            tmpi, freq_idx
        ]
    return cfr_serv, cfr_interf


def _ue_cfr(
    *,
    granularity: str,
    ue: int,
    serving: int,
    strong: set,
    range_loss: torch.Tensor,
    channel_cache: _ChannelCache,
    num_cells: int,
    num_rx: int,
    num_tx: int,
    total_res: int,
    subc: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Serving + interferer CFR (frequency-domain channel) for one UE.

    Returns ``(cfr_serv, cfr_interf, h_mat)`` where:

    * ``cfr_serv`` — serving-cell CFR, shape ``(total_res, num_rx, num_tx)``.
    * ``cfr_interf`` — interferer CFR, shape ``(num_cells, total_res, num_rx, num_tx)``.
    * ``h_mat`` — the underlying per-cell channel tensor (also consumed by the
      CSI feedback step in :func:`_collect_ue_pass1`).
    """
    h_mat = _cfr_h_mat(channel_cache, ue)
    # subcarrier: H is on the full FFT grid, so select the occupied subcarriers.
    # prb/prbg: H is already at scheduled-band granularity (n_freq == total_res).
    freq_idx: torch.Tensor | slice = subc if granularity == "subcarrier" else slice(None)

    cfr_serv, cfr_interf = _cfr_matrices(
        h_mat=h_mat,
        serving=serving,
        strong=strong,
        range_loss=range_loss,
        freq_idx=freq_idx,
        num_cells=num_cells,
        total_res=total_res,
        num_rx=num_rx,
        num_tx=num_tx,
    )
    return cfr_serv, cfr_interf, h_mat


def _alloc_cov(
    *,
    rcov_sl: torch.Tensor,
    served_ues_col: torch.Tensor,
    bf_ue_all: torch.Tensor,
    tmp_h: torch.Tensor,
    indx: int,
    totrnk: int,
    rnk_ue: int,
    num_tx: int,
    noisefloor: float,
    eye: torch.Tensor,
) -> torch.Tensor:
    """Per-allocation MMSE covariance: co-UE interference + noise floor.

    ``bf_ue_all`` is ``(port, layer, UE)`` or ``(sample, port, layer, UE)``;
    ``served_ues_col`` is the matching occupancy column. When the total scheduled
    rank exceeds this UE's rank, the co-UE outer products are added to the
    covariance (the covariance-group dispatch).
    """
    rcov_alloc = rcov_sl.to(_covariance_dtype(rcov_sl))
    if totrnk > rnk_ue:
        nz = occupied(served_ues_col).nonzero(as_tuple=True)[0]
        co_pos = [int(x) for x in nz.tolist() if int(x) != indx]
        if co_pos:
            # Zero padding makes it safe to combine all other UEs' layer columns.
            bf_co = bf_ue_all[..., co_pos]
            bf_h_co = tmp_h @ bf_co.reshape(*bf_co.shape[:-3], num_tx, -1)
            rcov_alloc = rcov_alloc + _interference_outer(bf_h_co)
    return rcov_alloc + noisefloor * eye.to(rcov_alloc.dtype)


def _scheduled_precoders(
    link: LinkState,
    cell: int,
    allocation: int,
) -> torch.Tensor:
    """Derive each scheduled UE's precoder from the committed joint precoder."""
    served = link.schedule.served_ues[cell, :, allocation]
    max_rank = max(1, int(link.schedule.rank[cell, 0, :, allocation].max()))
    result = torch.zeros(
        link.tx_precoder.shape[1],
        max_rank,
        served.shape[0],
        dtype=link.tx_precoder.dtype,
        device=link.tx_precoder.device,
    )
    column = 0
    for position in occupied(served).nonzero(as_tuple=True)[0].tolist():
        rank = int(link.schedule.rank[cell, 0, position, allocation])
        result[:, :rank, position] = link.tx_precoder[cell, :, column : column + rank, allocation]
        column += rank
    return result


def _proc_alloc_matrices(
    *,
    ue: int,
    curr: int,
    serving: int,
    cfr_serv: torch.Tensor,
    rcov: torch.Tensor,
    link: LinkState,
    n_alloc: int,
    nsub: int,
    num_tx: int,
    eye: torch.Tensor,
    noisefloor: float,
    served_ues_cell: torch.Tensor,
    served_proc_cell: torch.Tensor,
    tables: _CpuTables,
    scheduled_precoders: dict[tuple[int, int], torch.Tensor] | None,
) -> tuple[list[int], list[torch.Tensor], list[torch.Tensor], int, int]:
    """Beamformed-channel + covariance matrices for one HARQ proc's allocations.

    Iterates the scheduled PRBG allocations belonging to proc ``curr``, applying
    the per-alloc MMSE beamforming and covariance-group dispatch
    (:func:`_alloc_cov`).  Returns ``(prb_inds, bf_h_allocs, rcov_allocs,
    rnk_ue, mcs_ue)``; ``rnk_ue``/``mcs_ue`` carry the last allocation's values
    (uniform within a proc).
    """
    prb_inds: list[int] = []
    bf_h_allocs: list[torch.Tensor] = []
    rcov_allocs: list[torch.Tensor] = []
    rnk_ue, mcs_ue = 0, -1

    for i_prbg in range(n_alloc):
        pos = (served_ues_cell[:, i_prbg] == ue).nonzero(as_tuple=True)[0]
        if pos.numel() == 0 or int(served_proc_cell[pos[0], i_prbg]) != curr:
            continue
        prb_inds.append(i_prbg)
        indx = int(pos[0])
        sl = slice(i_prbg * nsub, (i_prbg + 1) * nsub)
        rnk_ue = int(tables.rnk[serving, 0, indx, i_prbg])
        totrnk = int(tables.rnk[serving, 0, :, i_prbg].sum())
        mcs_ue = int(tables.mcs[serving, 0, indx, i_prbg])

        bf_ue_all = (
            _scheduled_precoders(link, serving, i_prbg)
            if scheduled_precoders is None
            else scheduled_precoders[serving, i_prbg]
        )
        bf_ue = bf_ue_all[:, 0:rnk_ue, indx]
        tmp_h = cfr_serv[sl]
        bf_h = tmp_h @ bf_ue  # (nsub, num_rx, rnk_ue)

        rcov_alloc = _alloc_cov(
            rcov_sl=rcov[sl],
            served_ues_col=served_ues_cell[:, i_prbg],
            bf_ue_all=bf_ue_all,
            tmp_h=tmp_h,
            indx=indx,
            totrnk=totrnk,
            rnk_ue=rnk_ue,
            num_tx=num_tx,
            noisefloor=noisefloor,
            eye=eye,
        )

        bf_h_allocs.append(bf_h)
        rcov_allocs.append(rcov_alloc)

    return prb_inds, bf_h_allocs, rcov_allocs, rnk_ue, mcs_ue


def _plan_allocations(
    *,
    eligible: list[int],
    servings: list[int],
    n_alloc: int,
    tables: _CpuTables,
    layout_keys: list[tuple[int, int]],
) -> tuple[dict, dict]:
    """Group CPU allocations and initialize process output buffers.

    Entries contain the channel row, allocation, layout index, MU position,
    co-user positions, process key, and output position. Traversal preserves
    first matching UE positions, the -1 occupancy sentinel, and last-allocation
    rank/MCS metadata; groups and process outputs retain first-seen order.
    """
    results = {}
    groups = {}
    cell_tables = {
        cell: (
            tables.served_ues[cell].T.tolist(),
            tables.served_processes[cell].T.tolist(),
            tables.rnk[cell, 0].T.tolist(),
            tables.mcs[cell, 0].T.tolist(),
        )
        for cell in set(servings)
    }
    layout_indices = {key: index for index, key in enumerate(layout_keys)}
    for row, (ue, cell) in enumerate(zip(eligible, servings, strict=True)):
        served, processes, ranks, mcs = cell_tables[cell]
        for allocation in range(n_alloc):
            column = served[allocation]
            if ue not in column:
                continue
            position = column.index(ue)
            process = int(processes[allocation][position])
            rank = int(ranks[allocation][position])
            co_positions = (
                [index for index, value in enumerate(column) if value != -1 and index != position]
                if sum(ranks[allocation]) > rank
                else []
            )
            result = results.setdefault((ue, process), ([], [], [], rank, -1))
            result[0].append(allocation)
            result[1].append(None)
            result[2].append(None)
            results[ue, process] = (*result[:3], rank, int(mcs[allocation][position]))
            groups.setdefault((rank, len(co_positions)), []).append(
                (
                    row,
                    allocation,
                    layout_indices[cell, allocation],
                    position,
                    co_positions,
                    (ue, process),
                    len(result[0]) - 1,
                )
            )

    return results, groups


def _batch_proc_alloc_matrices(
    *,
    eligible: list[int],
    servings: list[int],
    cfr_serv: torch.Tensor,
    rcov: torch.Tensor,
    n_alloc: int,
    nsub: int,
    num_tx: int,
    eye: torch.Tensor,
    noisefloor: float,
    tables: _CpuTables,
    scheduled_precoders: dict[tuple[int, int], torch.Tensor],
) -> dict:
    """Assemble fixed-grid allocations in one UE chunk by desired rank and MU width.

    Channels have shape ``(eligible_UEs, n_alloc*nsub, Rx, Tx)`` and covariances
    have shape ``(eligible_UEs, n_alloc*nsub, Rx, Rx)``, in eligible-UE order.
    Results retain increasing allocation order within each ``(UE, process)``;
    each value has the same five fields as ``_proc_alloc_matrices``.
    """
    layout_keys = list(scheduled_precoders)
    results, groups = _plan_allocations(
        eligible=eligible,
        servings=servings,
        n_alloc=n_alloc,
        tables=tables,
        layout_keys=layout_keys,
    )

    if not groups:
        return results

    layout_bank = torch.stack([scheduled_precoders[key] for key in layout_keys])
    channels = cfr_serv.reshape(len(eligible), n_alloc, nsub, *cfr_serv.shape[-2:])
    covariances = rcov.reshape(len(eligible), n_alloc, nsub, *rcov.shape[-2:])
    device = cfr_serv.device
    noise = noisefloor * eye.to(_covariance_dtype(rcov))
    for (rank, num_co), entries in groups.items():
        indices = torch.tensor([entry[:4] for entry in entries], device=device)
        rows, allocations, layouts, positions = indices.unbind(1)
        precoders = layout_bank[layouts]
        tmp_h = channels[rows, allocations]
        desired_index = positions[:, None, None, None].expand(-1, num_tx, precoders.shape[2], 1)
        desired = precoders.gather(-1, desired_index).squeeze(-1)[:, :, :rank]
        bf_h = tmp_h @ desired[:, None]
        rcov_alloc = covariances[rows, allocations].to(_covariance_dtype(rcov))
        if num_co:
            co_index = torch.tensor([entry[4] for entry in entries], device=device)
            co_index = co_index[:, None, None].expand(-1, num_tx, precoders.shape[2], -1)
            # Keep the legacy rank-major/co-position order without subtracting desired power.
            co_precoders = precoders.gather(-1, co_index).reshape(len(entries), num_tx, -1)
            co_channels = tmp_h @ co_precoders[:, None]
            rcov_alloc = rcov_alloc + _interference_outer(co_channels)
        rcov_alloc = rcov_alloc + noise
        for entry, channel, covariance in zip(
            entries, bf_h.unbind(), rcov_alloc.unbind(), strict=True
        ):
            result = results[entry[5]]
            result[1][entry[6]] = channel
            result[2][entry[6]] = covariance
    return results


def _proc_frequency_matrices(
    *,
    ue: int,
    curr: int,
    serving: int,
    cfr_serv: torch.Tensor,
    rcov: torch.Tensor,
    link: LinkState,
    samples_per_prb: int,
    num_tx: int,
    eye: torch.Tensor,
    noisefloor: float,
    tables: _CpuTables,
) -> tuple[list[int], list[torch.Tensor], list[torch.Tensor], int, int]:
    """Apply each committed frequency instance to its physical PRB range."""
    allocations: list[int] = []
    channels: list[torch.Tensor] = []
    covariances: list[torch.Tensor] = []
    rank, mcs = 0, -1
    assert link.schedule.frequency_instances is not None
    for instance in link.schedule.frequency_instances[serving]:
        allocation = instance.allocation
        served = tables.served_ues[serving, :, allocation]
        ranks = tables.rnk[serving, 0, :, allocation]
        processes = tables.served_processes[serving, :, allocation]
        positions = ((served == ue) & (processes == curr)).nonzero(as_tuple=True)[0]
        if positions.numel() == 0:
            continue
        position = int(positions[0])
        if allocation not in allocations:
            allocations.append(allocation)
        rank = int(ranks[position])
        mcs = int(tables.mcs[serving, 0, position, allocation])
        start = instance.prb_start * samples_per_prb
        stop = (instance.prb_start + instance.prb_length) * samples_per_prb
        channel = cfr_serv[start:stop]
        precoders = instance_precoders(instance, served, ranks, samples_per_prb=samples_per_prb)
        channels.append(channel @ precoders[..., :rank, position])
        covariances.append(
            _alloc_cov(
                rcov_sl=rcov[start:stop],
                served_ues_col=served,
                bf_ue_all=precoders,
                tmp_h=channel,
                indx=position,
                totrnk=int(ranks.sum()),
                rnk_ue=rank,
                num_tx=num_tx,
                noisefloor=noisefloor,
                eye=eye,
            )
        )
    return allocations, channels, covariances, rank, mcs


def _proc_harq_state(
    *,
    ue: int,
    cp: int,
    serving: int,
    link: LinkState,
    tables: _CpuTables,
) -> tuple[bool, int, float, float, torch.Tensor | None]:
    """HARQ state for one proc from CPU-prefetched tensors.

    Returns ``(harq_retr, n_attempts, coded_tbs, payload_bits, stored_sinr)``. On an initial
    transmission ``stored_sinr`` is ``None``; on a retransmission it is sliced
    from the canonical SINR buffer.
    """
    if not bool(tables.harq_allocation_mask[ue, cp].any()):
        harq_retr = False
        n_attempts = 0
        hits = (
            (tables.served_ues[serving] == ue) & (tables.served_processes[serving] == cp)
        ).nonzero(as_tuple=False)
        if hits.numel() == 0:
            raise ValueError(f"UE {ue} process {cp} has no scheduled allocation")
        position, allocation = hits[0].tolist()
        if int(tables.harq_initial_slot[ue, cp]) >= 0:
            coded_tbs = float(tables.harq_coded_tbs[ue, cp])
            payload_bits = float(tables.harq_payload_bits[ue, cp])
        else:
            # Standalone receiver calls may omit the slot runner's schedule commit.
            coded_tbs = float(tables.tbs[serving, 0, position, allocation])
            payload = tables.tbs if tables.payload_bits is None else tables.payload_bits
            payload_bits = float(payload[serving, 0, position, allocation])
        stored_sinr = None
    else:
        harq_retr = True
        n_attempts = int(tables.harq_num_attempts[ue, cp])
        stored_rows = int(tables.harq_sinr_rows[ue, cp])
        stored_cols = int(tables.harq_sinr_cols[ue, cp])
        stored_sinr = link.harq.sinr_buffer[ue, cp, :stored_rows, :stored_cols]
        coded_tbs = float(tables.harq_coded_tbs[ue, cp])
        payload_bits = float(tables.harq_payload_bits[ue, cp])
    return harq_retr, n_attempts, coded_tbs, payload_bits, stored_sinr


def _ue_proc_matrices(
    *,
    ue: int,
    slot: int,
    serving: int,
    cfr_serv: torch.Tensor,
    rcov: torch.Tensor,
    link: LinkState,
    n_alloc: int,
    nsub: int,
    num_tx: int,
    eye: torch.Tensor,
    noisefloor: float,
    tables: _CpuTables,
    scheduled_precoders: dict[tuple[int, int], torch.Tensor] | None = None,
    allocation_matrices: dict | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[_ProcMeta]]:
    """Per-HARQ-proc beamformed-channel + covariance matrices for one UE.

    Returns ``(bf_h_list, rcov_list, proc_metas)``: the per-process beamformed
    channel matrices, the per-process covariance matrices, and the ``_ProcMeta``
    records (one per active HARQ proc), ordered by proc then by allocation.
    """
    served_ues_cell = tables.served_ues[serving]  # (maxUesMuMimo, n_alloc) CPU
    served_proc_cell = tables.served_processes[serving]  # CPU
    proc_ids = [int(x) for x in torch.unique(served_proc_cell[served_ues_cell == ue]).tolist()]

    all_bf_h: list[torch.Tensor] = []
    all_rcov: list[torch.Tensor] = []
    proc_metas: list[_ProcMeta] = []

    for curr in proc_ids:
        cp = curr

        if link.schedule.frequency_instances is not None:
            prb_inds, bf_h_allocs, rcov_allocs, rnk_ue, mcs_ue = _proc_frequency_matrices(
                ue=ue,
                curr=curr,
                serving=serving,
                cfr_serv=cfr_serv,
                rcov=rcov,
                link=link,
                samples_per_prb=nsub,
                num_tx=num_tx,
                eye=eye,
                noisefloor=noisefloor,
                tables=tables,
            )
        elif allocation_matrices is not None:
            prb_inds, bf_h_allocs, rcov_allocs, rnk_ue, mcs_ue = allocation_matrices.get(
                (ue, curr), ([], [], [], 0, -1)
            )
        else:
            prb_inds, bf_h_allocs, rcov_allocs, rnk_ue, mcs_ue = _proc_alloc_matrices(
                ue=ue,
                curr=curr,
                serving=serving,
                cfr_serv=cfr_serv,
                rcov=rcov,
                link=link,
                n_alloc=n_alloc,
                nsub=nsub,
                num_tx=num_tx,
                eye=eye,
                noisefloor=noisefloor,
                served_ues_cell=served_ues_cell,
                served_proc_cell=served_proc_cell,
                tables=tables,
                scheduled_precoders=scheduled_precoders,
            )

        if not bf_h_allocs:
            continue

        n_matrices = sum(block.shape[0] for block in bf_h_allocs)

        harq_retr, n_attempts, coded_tbs, payload_bits, stored_sinr = _proc_harq_state(
            ue=ue,
            cp=cp,
            serving=serving,
            link=link,
            tables=tables,
        )

        # Precompute MU occupancy for OLLA (avoids re-accessing served_ues in Pass 2)
        num_mu_list = (
            sorted({int(occupied(served_ues_cell[:, i]).sum()) for i in prb_inds})
            if not harq_retr
            else []
        )

        all_bf_h.extend(bf_h_allocs)
        all_rcov.extend(rcov_allocs)
        proc_metas.append(
            _ProcMeta(
                ue=ue,
                cp=cp,
                slot=slot,
                n_matrices=n_matrices,
                rnk_ue=rnk_ue,
                mcs_ue=mcs_ue,
                harq_retr=harq_retr,
                n_attempts=n_attempts,
                payload_bits=payload_bits,
                coded_tbs=coded_tbs,
                prb_inds=prb_inds,
                num_mu_list=num_mu_list,
                mcs_table=tables.mcs_table,
                stored_sinr=stored_sinr,
                physical_prbs=(
                    int(link.schedule.prb_length[serving, prb_inds].sum())
                    if link.schedule.prb_length is not None
                    else None
                ),
            )
        )

    return all_bf_h, all_rcov, proc_metas


def _generate_due_feedback(
    *,
    slot: int,
    p: SimParams,
    ue: int,
    range_loss: torch.Tensor,
    h_mat: torch.Tensor,
    rcov: torch.Tensor,
    serving: int,
    n_alloc: int,
    nsub: int,
    noisefloor: float,
    feedback_processes: tuple[FeedbackProcess, ...],
    feedback_updates: _FeedbackUpdates | None,
    previous_feedback: Mapping[str, CsiFeedbackReport] | None,
    generator: torch.Generator | None,
) -> None:
    if not feedback_processes:
        return

    assert feedback_updates is not None
    rcov_fb = torch.zeros(n_alloc, dtype=p.runtime.real_dtype, device=p.runtime.device)
    for allocation in range(n_alloc):
        block = rcov[allocation * nsub : (allocation + 1) * nsub].mean(dim=0)
        rcov_fb[allocation] = block.diagonal().mean().real + noisefloor

    for process in feedback_processes:
        previous = None if previous_feedback is None else previous_feedback.get(process.source)
        previous_rank = None
        if previous is not None:
            previous_rank = int(previous.reported_rank[ue].reshape(-1)[0])
        report = generate_user_feedback_prbg(
            0,
            p,
            range_loss,
            h_mat,
            rcov_fb,
            serving,
            slot=slot,
            process=process,
            previous_rank=1 if previous_rank is None else previous_rank,
            generator=generator,
        )
        feedback_updates[process.source][ue] = report.persisted()


def _collect_ue_pass1(
    slot: int,
    p: SimParams,
    link: LinkState,
    serving_cell_ues: torch.Tensor,
    range_loss: torch.Tensor,
    ue: int,
    select_strong_interferers: int,
    r_weak: float,
    strong_interfs_ue: torch.Tensor,
    *,
    channel_cache: _ChannelCache,
    generator: torch.Generator | None = None,
    prefetch: _SlotPrefetch | None = None,
    feedback_processes: tuple[FeedbackProcess, ...] = (),
    feedback_updates: _FeedbackUpdates | None = None,
    previous_feedback: Mapping[str, CsiFeedbackReport] | None = None,
) -> _Pass1Result:
    """Channel setup + covariance collection for all HARQ procs of one UE.

    Builds the beamformed channel and per-alloc covariance tensors for every
    active HARQ proc without calling ``mmse_irc``.  Performs the CSI feedback
    update (once per UE) as a side effect.

    Returns:
        ``(bf_h_mats, rcov_mats, proc_metas, link)`` where the first two lists
        are the raw MMSE inputs for all procs of this UE, ordered by proc then
        by allocation, and ``proc_metas`` carries all metadata needed for
        Pass-2 ``_apply_proc``.
    """
    phy_abs_method = p.phy_abs_method
    if phy_abs_method != 2:
        raise NotImplementedError(f"phy_abs_method={phy_abs_method} is unsupported")

    num_cells = p.num_cells
    num_rx = p.num_rx
    num_tx = p.num_tx
    total_res = p.total_res
    n_alloc = p.num_prbgs
    # Short local alias for the per-PRBG frequency-sample count used in the dense
    # slicing math below.
    nsub = getattr(p, "freq_samples_per_prbg", None)
    if nsub is None:
        nsub = p.scheduler_allocation_size_rbs * 12
    granularity = getattr(p, "freq_granularity", "subcarrier")
    noisefloor = p.noise_floor_sc
    subc = p.subcarrier_inds

    if prefetch is not None:
        serving_cell_cpu = prefetch.serving_cell
        tables = prefetch.tables
    else:
        serving_cell_cpu = serving_cell_ues.cpu()
        tables = _CpuTables.from_link(link, p)

    serving = int(serving_cell_cpu[ue])
    strong = {int(x) for x in strong_interfs_ue.reshape(-1).tolist()}
    eye = torch.eye(num_rx, dtype=p.runtime.complex_dtype, device=p.runtime.device)

    # ── Step 1: serving + interferer CFR ────────────────────────────────── #
    cfr_serv, cfr_interf, h_mat = _ue_cfr(
        granularity=granularity,
        ue=ue,
        serving=serving,
        strong=strong,
        range_loss=range_loss,
        channel_cache=channel_cache,
        num_cells=num_cells,
        num_rx=num_rx,
        num_tx=num_tx,
        total_res=total_res,
        subc=subc,
    )

    # ── Step 2: inter-cell covariance ───────────────────────────────────── #
    strong_key = frozenset(strong)
    prebuilt = prefetch.cov_groups.get(strong_key) if prefetch is not None else None
    instances = link.schedule.frequency_instances
    if instances is not None:
        cfr_serv, samples_per_prb = physical_frequency_samples(
            cfr_serv,
            granularity=granularity,
            rbs_per_prbg=p.rbs_per_prbg,
            frequency_axis=0,
        )
        cfr_interf, _ = physical_frequency_samples(
            cfr_interf,
            granularity=granularity,
            rbs_per_prbg=p.rbs_per_prbg,
            frequency_axis=1,
        )
        rcov = frequency_interference_covariance(
            strong, instances, cfr_interf, samples_per_prb=samples_per_prb
        )
    else:
        rcov = _inter_cell_cov(
            strong,
            n_alloc,
            nsub,
            total_res,
            num_rx,
            num_tx,
            tables.rnk,
            link.tx_precoder,
            cfr_interf,
            groups=prebuilt,
        )
    if select_strong_interferers == 1:
        rcov = rcov + r_weak * eye

    # ── Step 3: per-process beamformed-channel + covariance matrices ───────── #
    all_bf_h, all_rcov, proc_metas = _ue_proc_matrices(
        ue=ue,
        slot=slot,
        serving=serving,
        cfr_serv=cfr_serv,
        rcov=rcov,
        link=link,
        n_alloc=n_alloc,
        nsub=(samples_per_prb if instances is not None else nsub),
        num_tx=num_tx,
        eye=eye,
        noisefloor=noisefloor,
        tables=tables,
        scheduled_precoders=(None if prefetch is None else prefetch.scheduled_precoders),
    )

    _generate_due_feedback(
        slot=slot,
        p=p,
        ue=ue,
        range_loss=range_loss,
        h_mat=h_mat,
        rcov=rcov,
        serving=serving,
        n_alloc=n_alloc,
        nsub=(samples_per_prb * p.scheduler_allocation_size_rbs if instances is not None else nsub),
        noisefloor=noisefloor,
        feedback_processes=feedback_processes,
        feedback_updates=feedback_updates,
        previous_feedback=previous_feedback,
        generator=generator,
    )

    return all_bf_h, all_rcov, proc_metas, link


def _apply_proc(
    meta: _ProcMeta,
    sinr_raw: torch.Tensor,
    p: SimParams,
    harq_model: HarqModel,
    generator: torch.Generator | None = None,
    rand_value: float | None = None,
) -> _ProcessOutcome:
    """Pass-2: produce HARQ and OLLA outcomes for one received process.

    Args:
        meta: metadata captured by :func:`_collect_ue_pass1`.
        sinr_raw: ``(n_matrices, max_rnk)`` slice of the global batch MMSE output.
        p: simulation parameters.
        harq_model: HARQ combining implementation (Chase / IR / off).
        generator: RNG for the NACK/ACK draw.
        rand_value: pre-drawn value (overrides ``generator``; used by tests).

    Returns:
        Outcomes for the independent HARQ and OLLA consumers.
    """
    # Trim global-rank padding to the actual rank for this proc
    sinr_f = sinr_raw[:, : meta.rnk_ue]  # (n_matrices, rnk_ue)

    sinr_f, mcs_eff, n_rx_tx = harq_model.combine(
        sinr_f,
        meta.stored_sinr,
        mcs_ue=meta.mcs_ue,
        n_attempts=meta.n_attempts,
        mcs_table=meta.mcs_table,
        harq_retr=meta.harq_retr,
    )
    bler = float(
        eesm_rx(
            sinr_f,
            _configured_phy(p).eesm_tables,
            n_rx_tx,
            mcs_eff,
            len(meta.prb_inds),
            num_physical_prbs=meta.physical_prbs,
        )
    )
    _validate_bler(bler, ue=meta.ue, process=meta.cp, slot=meta.slot)

    if rand_value is None:
        rand_value = float(
            torch.rand(
                (), generator=generator, dtype=p.runtime.real_dtype, device=draw_device(generator)
            )
        )
    is_harq = 1 if rand_value < bler else 0

    return _ProcessOutcome(
        harq=HarqStepInput(
            uu=meta.ue,
            cp=meta.cp,
            is_harq=is_harq,
            n_attempts=meta.n_attempts,
            sinr_f=sinr_f,
            slot=meta.slot,
            payload_bits=meta.payload_bits,
            coded_tbs=meta.coded_tbs,
            prb_inds=meta.prb_inds,
            ri_harq=meta.rnk_ue,
            mcs_ue=meta.mcs_ue,
        ),
        olla=(
            OllaFeedback(
                ue=meta.ue,
                mu_orders=tuple(meta.num_mu_list),
                nack=bool(is_harq),
                mcs=meta.mcs_ue,
            )
            if meta.num_mu_list
            else None
        ),
    )


def _apply_procs(
    proc_metas: list[_ProcMeta],
    sinr_batch: torch.Tensor,
    p: SimParams,
    harq_model: HarqModel,
    generator: torch.Generator | None = None,
    rand_draws: torch.Tensor | None = None,
) -> list[_ProcessOutcome]:
    """Apply HARQ combining and EESM to a process batch."""
    if not proc_metas:
        return []

    combined = []
    offset = 0
    for meta in proc_metas:
        sinr_f = sinr_batch[offset : offset + meta.n_matrices, : meta.rnk_ue]
        combined.append(
            harq_model.combine(
                sinr_f,
                meta.stored_sinr,
                mcs_ue=meta.mcs_ue,
                n_attempts=meta.n_attempts,
                mcs_table=meta.mcs_table,
                harq_retr=meta.harq_retr,
            )
        )
        offset += meta.n_matrices

    flattened = [sinr_f.reshape(-1).to(p.runtime.real_dtype) for sinr_f, _, _ in combined]
    padded = torch.nn.utils.rnn.pad_sequence(flattened, batch_first=True)
    device = padded.device
    blers = eesm_rx_batched(
        padded,
        torch.tensor([value.numel() for value in flattened], device=device),
        _configured_phy(p).eesm_tables,
        num_streams=torch.tensor(
            [sinr_f.shape[1] // n_rx_tx for sinr_f, _, n_rx_tx in combined], device=device
        ),
        mcs=torch.tensor([mcs_eff for _, mcs_eff, _ in combined], device=device),
        num_allocations=torch.tensor([len(meta.prb_inds) for meta in proc_metas], device=device),
        num_physical_prbs=(
            torch.tensor([meta.physical_prbs for meta in proc_metas], device=device)
            if proc_metas[0].physical_prbs is not None
            else None
        ),
    ).cpu()

    for meta, bler in zip(proc_metas, blers, strict=True):
        _validate_bler(float(bler), ue=meta.ue, process=meta.cp, slot=meta.slot)

    outcomes = []
    for index, (meta, (sinr_f, _, _), bler) in enumerate(
        zip(proc_metas, combined, blers, strict=True)
    ):
        rand_value = None if rand_draws is None else float(rand_draws[index])
        if rand_value is None:
            rand_value = float(
                torch.rand(
                    (),
                    generator=generator,
                    dtype=p.runtime.real_dtype,
                    device=draw_device(generator),
                )
            )
        is_harq = 1 if rand_value < float(bler) else 0
        outcomes.append(
            _ProcessOutcome(
                harq=HarqStepInput(
                    uu=meta.ue,
                    cp=meta.cp,
                    is_harq=is_harq,
                    n_attempts=meta.n_attempts,
                    sinr_f=sinr_f,
                    slot=meta.slot,
                    payload_bits=meta.payload_bits,
                    coded_tbs=meta.coded_tbs,
                    prb_inds=meta.prb_inds,
                    ri_harq=meta.rnk_ue,
                    mcs_ue=meta.mcs_ue,
                ),
                olla=(
                    OllaFeedback(
                        ue=meta.ue,
                        mu_orders=tuple(meta.num_mu_list),
                        nack=bool(is_harq),
                        mcs=meta.mcs_ue,
                    )
                    if meta.num_mu_list
                    else None
                ),
            )
        )
    return outcomes


def _receive_ue(
    slot: int,
    p: SimParams,
    link: LinkState,
    serving_cell_ues: torch.Tensor,
    range_loss: torch.Tensor,
    ue: int,
    select_strong_interferers: int,
    r_weak: float,
    strong_interfs_ue: torch.Tensor,
    *,
    channel_cache: _ChannelCache,
    harq_model: HarqModel | None = None,
    generator: torch.Generator | None = None,
    rand_draws: torch.Tensor | None = None,
    prefetch: _SlotPrefetch | None = None,
) -> tuple[LinkState, list[HarqStepInput], list[OllaFeedback]]:
    """Run the receiver pipeline for one UE.

    Runs :func:`_collect_ue_pass1`, :func:`_batch_all_mmse`, and
    :func:`_apply_proc` for one UE.
    """
    bf_h_mats, rcov_mats, proc_metas, link = _collect_ue_pass1(
        slot,
        p,
        link,
        serving_cell_ues,
        range_loss,
        ue,
        select_strong_interferers,
        r_weak,
        strong_interfs_ue,
        generator=generator,
        channel_cache=channel_cache,
        prefetch=prefetch,
    )

    if not bf_h_mats:
        return link, [], []

    if harq_model is None:
        harq_model = harq_model_from_params(p.harq)

    sinr_batch = _batch_all_mmse(bf_h_mats, rcov_mats, p.num_rx)

    outcomes = _apply_procs(proc_metas, sinr_batch, p, harq_model, generator, rand_draws)
    step_inputs = [outcome.harq for outcome in outcomes]
    olla_feedback = [outcome.olla for outcome in outcomes if outcome.olla is not None]

    return link, step_inputs, olla_feedback

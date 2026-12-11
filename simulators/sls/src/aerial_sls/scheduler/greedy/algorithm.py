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

"""Greedy MU-MIMO proportional-fair scheduler with HARQ pairing.

For one cell (``icell``) in one slot this schedules UEs onto every per-PRB-group
scheduler allocation. The algorithm:

1. **Per-UE / per-allocation candidate metrics.** For each active UE in the cell
   and each allocation, form the single-UE MMSE precoder from the reported
   beamformer (`reportBfServ`) + reported SINR (`reportSinrServ`), compute the
   post-BF per-layer SINR (with the single-UE OLLA), map it through the EESM PHY
   abstraction (:func:`~aerial_sls.phy.eesm_tx`) to a best MCS /
   TBS, and retain full-power effective channel columns without OLLA.
2. **HARQ-status classification.** Each UE is status 1 (new transport block only),
   2 (one HARQ retransmission + a new transport block), or 3 (two HARQ retransmissions),
   based on which of its occupied processes are scheduled to retransmit in this
   slot. New-process candidates are selected via
   :func:`~aerial_sls.harq.find_next_avail_harq_process`.
3. **Per-allocation greedy pairing.** First place the required HARQ
   retransmissions (status 2/3), then greedily add layers from new UEs while the
   sum proportional-fair metric (SPFM) strictly increases (subject to an `rcond`
   conditioning gate), recomputing the joint MMSE precoder + MU-MIMO SINR for
   each candidate. The selected group updates the BF matrix, served UEs,
   ranks, MCS, and per-allocation scheduled TBS.
4. **Post-processing.** Apply the single-MCS constraint to each new transport block
   (toggled NDI), write the per-UE TBS, advance the cross-slot PF accumulator
   (``scheduledTbs``). Packet payload is committed after the complete schedule.
   The surrounding :func:`~aerial_sls.harq.commit_harq_schedule` call records selected process
   IDs; new-process candidates omitted from the schedule remain free.

Downlink scheduling uses the EESM PHY abstraction. Optional TDD SRS channels
retain CSI-RS quality and rank, replacing its codebook directions with reciprocal
sounding directions. One precoder is committed per PRBG and evaluated on every
sounded PRB before EESM combines each transport block's samples.

Index conventions:

* ``eligible_ues`` retains the preprocessing order. ``_CandidateQueue`` holds
  global UE ids in the precomputed priority order consumed by scheduling.
  ``i_ue`` indexes the aligned per-UE state and that queue.
* ``served_ues`` stores global UE ids and ``served_proc`` stores HARQ-process
  ids (``-1`` = empty slot) — matching how the receiver consumes them.
* ``sec_dim`` is kept 1-based; ``num_prbs`` / ``last_mcs`` second-dimension
  columns are indexed ``sec_dim - 1``.

Modeling assumptions:

* **Nominal-TBS admission uses allocation index 1.** The default
  ``admission_metric="nominal_tbs"`` scores each candidate using the first
  allocation column, regardless of its accumulated width. Selecting
  ``"full_tb_delta"`` instead scores changes in complete transport-block
  capacity. Both choices are independent of ``use_srs_channel``.
* **TBS-tie first-match.** Step-1 re-derives the MCS by locating the TBS in
  the column; with a strictly increasing TBS column this is the single MCS
  already chosen, and a TBS tie would be ill-defined. Never triggered in scope;
  we take the first match.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from ...feedback.process import SchedulerReport
from ...harq.mac import current_retry_due_slot
from ...link_adaptation import ILLA
from ...phy.eesm import eesm_bler, eesm_bler_grouped
from ...shared.math import rcond
from ..model import ScheduledGroup

# The precoder and post-BF SINR live in scheduler/precoding.py, shared with RAT 1.
# `benchmarks/` rebinds these names on this module to time the precoder, so the
# call sites below must keep resolving them as module globals.
from ..precoding import post_rzf_sinr, rzf_precoder
from .channel_estimation import csirs_quality, fixed_precoder_sinr, scaled_srs_channel
from .config import GreedyParameters

if TYPE_CHECKING:
    from ...sim_params import SimParams
    from ...state import LinkState


def _assert_supported_bf_config(p: SimParams) -> None:
    """Raise ``NotImplementedError`` if the beamforming / PHY-abstraction mode is unsupported.

    Downlink quality uses the CSI-RS/perfect report layout and EESM. Optional
    reciprocal SRS directions leave that quality-report selection unchanged.
    """
    if p.srs_or_csirs_based_dl_bf != 2:
        raise NotImplementedError(
            "GreedyPfScheduler requires CSI-RS or perfect downlink quality reports "
            "(srs_or_csirs_based_dl_bf == 2). For reciprocal SRS channel estimation, "
            "enable use_srs_channel with dl_report_source='csirs' and both CSI-RS "
            "and SRS processes in downlink-only TDD."
        )
    if p.phy_abs_method != 2:
        raise NotImplementedError(
            f"GreedyPfScheduler: phy_abs_method="
            f"{p.phy_abs_method} out of scope; only the EESM method "
            "(2) is supported."
        )


@dataclass(frozen=True)
class _CandidateQueue:
    """Canonical UE order consumed by greedy pairing and post-processing.

    `tie_break_order` contains queue positions in the original eligible-UE order.
    """

    ue_ids: tuple[int, ...]
    ue_ids_tensor: torch.Tensor
    tie_break_order: tuple[int, ...]


class _Cell:
    """Shared read-only config + per-cell mutable working state.

    Carries the derived scalar parameters, tensor/state handles, and the per-UE
    accumulators that persist across allocations. Threaded through the phase
    helpers so their signatures stay small; every field maps one-to-one onto a
    local of the original monolithic function.
    """

    def __init__(
        self,
        p: SimParams,
        link: LinkState,
        num_valid_slots: int,
        csi_report: SchedulerReport,
        illa: ILLA,
        *,
        srs_report: SchedulerReport | None = None,
    ) -> None:
        assert isinstance(p.scheduler.parameters, GreedyParameters)
        assert p.phy is not None
        self.p = p
        self.runtime = p.runtime
        self.link = link
        self.pf_average_tbs = link.pf_average_tbs
        self.num_valid_slots = num_valid_slots
        self.csi = csi_report
        self.srs_report = srs_report
        self.illa = illa
        self.n_alloc = p.num_prbgs
        self.n_ports = p.num_antenna_ports_report
        self.max_ue_rank = p.max_ue_rank
        self.target = p.target_bler_pdsch
        self.reg = p.scheduler.parameters.rzf_regularization
        self.min_rcond = p.scheduler.parameters.min_rcond
        self.full_tb_admission = p.scheduler.parameters.admission_metric == "full_tb_delta"
        self.direction_conditioning = p.scheduler.parameters.conditioning_basis == "directions"
        self.alpha = p.alpha_sched
        self.max_proc_slot = p.harq.max_harq_proc_per_slot
        self.max_mu = link.schedule.served_ues.shape[1]
        self.tbs = p.phy.tbs  # (numMcs, maxRank, maxAllocs)
        self.phy = p.phy.eesm_tables
        self.traffic = bool(p.traffic_model)
        self.payload_state = link.traffic.payload_state

        self.sched_tbs_local = link.pf_average_tbs.clone()

        # Populated by _collect_active_ues:
        self.eligible_ues: list[int] = []
        self.eligible_ues_t: torch.Tensor
        self.n_ue = 0
        # num_prbs is a pure per-(UE, sec-dim) allocation *counter* (only bumped
        # and used as a 1-based index / EESM arg, never returned), so it lives as
        # plain python ints — bit-exact (values are tiny exact integers) and free
        # of the per-pick ``int(num_prbs[...])`` host syncs that stall the CUDA
        # greedy.
        self.num_prbs: list[list[int]] = []
        self.last_mcs: torch.Tensor
        self.sinr_accum: list[list[torch.Tensor | None]] = []

        # Populated by _candidate_metrics (phase 1):
        self.h_sel: torch.Tensor
        self.sinr_sel: torch.Tensor | None = None
        self.mcss_sel: torch.Tensor | None = None
        self.tbss_sel: torch.Tensor
        self.rank_sel: torch.Tensor
        self.ranks_all_py: list[list[int]] = []
        self.prb_channel: torch.Tensor | None = None
        self.single_ue_sinr: torch.Tensor | None = None

        # Populated by _classify_harq (phase 2):
        self.ue_status: list[int] = []
        self.active_processes: list[list[int]] = []
        self.order_last_mcs: torch.Tensor
        self.deferred_retries: set[tuple[int, int]] = set()


def _collect_active_ues(c: _Cell, serving_cell_ues: torch.Tensor, icell: int) -> bool:
    """Gather the cell's active UEs and init the per-UE accumulators.

    Returns ``False`` (nothing to schedule) when no active UE is served here.
    """
    eligible_ues = (serving_cell_ues.to(c.runtime.real_dtype) == icell).nonzero(as_tuple=True)[0]
    if eligible_ues.numel() > 0:
        if c.payload_state is None:
            eligible_ues = eligible_ues[c.link.traffic.active_mask[eligible_ues]]
        else:
            queued = c.link.traffic.file_size_remaining[eligible_ues] > 0
            due = (c.link.harq.due_processes[eligible_ues] >= 0).any(dim=1)
            eligible_ues = eligible_ues[queued | due]
    if eligible_ues.numel() == 0:
        return False

    eligible_ues = eligible_ues.tolist()
    n_ue = len(eligible_ues)
    c.eligible_ues = eligible_ues
    c.n_ue = n_ue
    c.num_prbs = [[0] * c.max_proc_slot for _ in range(n_ue)]
    c.last_mcs = torch.full(
        (n_ue, c.max_proc_slot), -1, dtype=c.runtime.real_dtype, device=c.runtime.device
    )
    c.sinr_accum = [[None] * c.max_proc_slot for _ in range(n_ue)]
    return True


# 1. per-UE / per-allocation candidate metrics (hSel/sinrSel/mcs/tbs)
def _reported_effective_channel(
    precoder: torch.Tensor, sinr: torch.Tensor, rank: int, source: str
) -> torch.Tensor:
    """Convert ``(..., port, layer)`` beams and linear SINR to full-power columns."""
    # CSI-RS splits power in both its beams and SINR; perfect SVD feedback splits neither.
    scale = rank if source == "csirs" else 1
    return scale * precoder * sinr.sqrt().to(precoder.dtype).unsqueeze(-2)


def _candidate_metrics(c: _Cell) -> None:
    """Phase 1: fill ``h_sel``/``sinr_sel``/``mcss_sel``/``tbss_sel``/``rank_sel``.

    Per UE the rank ``ri`` is fixed and the initial PHY query spans one nominal
    allocation at that rank. The metric block vectorizes over **both** the UE and
    the allocation axes: UEs are grouped by reported rank and each group's
    precoder solve + post-BF SINR + EESM BLER + bler->mcs->tbs map runs as one
    batched ``(G, n_alloc, ...)`` op (one EESM call per rank instead of per UE).
    The batched form preserves the sequential scheduler result.
    """
    assert c.csi.reported_sinr is not None
    assert c.p.dl_report_source is not None
    if c.srs_report is not None:
        _srs_candidate_metrics(c)
        return
    link = c.link
    n_ue, n_alloc, n_ports, max_ue_rank = c.n_ue, c.n_alloc, c.n_ports, c.max_ue_rank
    reg, target, tbs, phy = c.reg, c.target, c.tbs, c.phy

    h_sel = torch.zeros(
        n_ue,
        n_alloc,
        n_ports,
        max_ue_rank,
        max_ue_rank,
        dtype=c.runtime.complex_dtype,
        device=c.runtime.device,
    )
    sinr_sel = torch.zeros(
        n_ue, n_alloc, max_ue_rank, max_ue_rank, dtype=c.runtime.real_dtype, device=c.runtime.device
    )
    mcss_sel = torch.full((n_alloc, n_ue), -1, dtype=c.runtime.real_dtype, device=c.runtime.device)
    tbss_sel = torch.zeros(n_alloc, n_ue, dtype=c.runtime.real_dtype, device=c.runtime.device)
    rank_sel = torch.zeros(n_alloc, n_ue, dtype=c.runtime.real_dtype, device=c.runtime.device)

    eligible_ues_t = torch.tensor(c.eligible_ues, device=c.runtime.device)
    ri_all = c.csi.reported_rank[eligible_ues_t].to(torch.long)  # (n_ue,)
    rank_sel[:] = ri_all.to(c.runtime.real_dtype).unsqueeze(0)
    zero0 = torch.zeros((), dtype=c.runtime.real_dtype, device=c.runtime.device)
    for ri in sorted({int(r) for r in ri_all.tolist()}):
        gidx = (ri_all == ri).nonzero(as_tuple=True)[0]  # local indices
        gids = eligible_ues_t[gidx]  # global UE ids
        ng = gidx.numel()
        bf_a = c.csi.reported_precoder[gids][:, :, 0:ri, :, ri - 1].permute(
            0, 3, 1, 2
        )  # (G, n_alloc, n_ports, ri)
        sinr_a = c.csi.reported_sinr[gids][:, 0:ri, :, ri - 1].permute(0, 2, 1)  # (G, n_alloc, ri)
        h_eff = _reported_effective_channel(bf_a, sinr_a, ri, c.p.dl_report_source)
        w_n = rzf_precoder(h_eff, reg)
        olla_a = link.olla_offsets[gids, 0].view(ng, 1, 1) * torch.ones(
            ng, n_alloc, ri, dtype=c.runtime.real_dtype, device=c.runtime.device
        )
        sinr_bf = post_rzf_sinr(h_eff, w_n, olla_a)  # (G, n_alloc, ri)
        sinr_sel[gidx, :, 0:ri, ri - 1] = sinr_bf
        h_sel[gidx, :, :, 0:ri, ri - 1] = h_eff

        bler = eesm_bler(sinr_bf, phy, ri, 1)  # (G, n_alloc, numMcs)
        mcss_loc = c.illa.select_mcs_batched(bler, target).to(torch.long)  # (G, n_alloc)
        col = tbs[:, ri - 1, 0]  # (numMcs,)
        has_mcs = mcss_loc >= 0
        tbss_loc = torch.where(has_mcs, col[mcss_loc.clamp(min=0)], zero0)  # (G, n_alloc)
        nonzero = tbss_loc != 0.0
        # Re-derive the MCS as the first TBS-column match.
        first_match = (
            (col.view(1, 1, -1) == tbss_loc.unsqueeze(-1)).to(c.runtime.real_dtype).argmax(dim=-1)
        )
        mcss_sel[:, gidx] = torch.where(
            nonzero, first_match.to(c.runtime.real_dtype), zero0 - 1.0
        ).transpose(0, 1)
        tbss_sel[:, gidx] = torch.where(nonzero, tbss_loc, zero0).transpose(0, 1)

    c.eligible_ues_t = eligible_ues_t
    c.h_sel, c.sinr_sel = h_sel, sinr_sel
    c.mcss_sel, c.tbss_sel, c.rank_sel = mcss_sel, tbss_sel, rank_sel
    # Hoist rank lookup — avoids 16 × (.to(long) + .tolist()) inside the loop.
    c.ranks_all_py = rank_sel.to(torch.long).tolist()


def _srs_candidate_metrics(c: _Cell) -> None:
    """Evaluate CSI-RS ranks using fixed PRBG beams and sounded PRB channels."""
    assert c.csi.reported_sinr is not None
    assert c.srs_report is not None
    assert c.srs_report.singular_values is not None
    ids = torch.tensor(c.eligible_ues, device=c.runtime.device)
    reported_ranks = c.csi.reported_rank[ids]
    process = next(p for p in c.p.feedback_processes if p.source == "csirs")
    quality = csirs_quality(c.csi.reported_sinr[ids], reported_ranks)
    ranks = reported_ranks.to(torch.long)
    channel = scaled_srs_channel(
        c.srs_report.reported_precoder[ids],
        c.srs_report.singular_values[ids],
        quality,
        ranks,
        cqi_granularity=process.cqi_granularity,
    )[..., : c.max_ue_rank]
    width = c.p.scheduler_allocation_size_rbs
    if channel.shape[2] == 1:
        channel = channel.expand(-1, -1, width, -1, -1)
    elif channel.shape[2] != width:
        raise ValueError("SRS channel samples must cover every PRB in a scheduler allocation")
    if channel.shape[1] != c.n_alloc or channel.shape[3:] != (c.n_ports, c.max_ue_rank):
        raise ValueError("SRS channel dimensions must match the greedy scheduler grid and modes")
    c.prb_channel = channel
    c.eligible_ues_t = ids
    c.h_sel = torch.zeros(
        c.n_ue,
        c.n_alloc,
        c.n_ports,
        c.max_ue_rank,
        c.max_ue_rank,
        dtype=c.runtime.complex_dtype,
        device=c.runtime.device,
    )
    for rank in range(1, c.max_ue_rank + 1):
        c.h_sel[..., :rank, rank - 1] = channel[:, :, width // 2, :, :rank]
    c.single_ue_sinr = torch.zeros(
        c.n_ue, c.n_alloc, width, c.max_ue_rank, dtype=c.runtime.real_dtype, device=c.runtime.device
    )
    c.rank_sel = ranks.to(c.runtime.real_dtype).unsqueeze(0).expand(c.n_alloc, -1).clone()
    c.tbss_sel = torch.zeros(c.n_alloc, c.n_ue, dtype=c.runtime.real_dtype, device=c.runtime.device)
    for rank in sorted(set(ranks.tolist())):
        rows = (ranks == rank).nonzero(as_tuple=True)[0]
        precoder = rzf_precoder(c.h_sel[rows, ..., :rank, rank - 1], c.reg)
        sinr = fixed_precoder_sinr([channel[rows]], [rank], precoder)
        sinr = sinr * c.link.olla_offsets[ids[rows], 0, None, None, None]
        c.single_ue_sinr[rows, ..., :rank] = sinr
        bler = eesm_bler(sinr.flatten(-2), c.phy, rank, 1)
        mcs = c.illa.select_mcs_batched(bler, c.target).to(torch.long)
        sizes = torch.where(mcs >= 0, c.tbs[mcs.clamp_min(0), rank - 1, 0], 0.0)
        c.tbss_sel[:, rows] = sizes.transpose(0, 1)
    c.ranks_all_py = c.rank_sel.to(torch.long).tolist()


def _single_ue_segment(c: _Cell, row: int, allocation: int, rank: int) -> torch.Tensor:
    """Return one allocation's SINR samples without changing its nominal width."""
    if c.single_ue_sinr is not None:
        return c.single_ue_sinr[row, allocation, :, :rank]
    assert c.sinr_sel is not None
    return c.sinr_sel[row, allocation, :rank, rank - 1].reshape(1, rank)


# 2. HARQ-status classification (per UE)
def _classify_harq(c: _Cell) -> None:
    """Phase 2: read each UE's prepared HARQ scheduling state."""
    n_ue, n_alloc = c.n_ue, c.n_alloc
    ue_status = [0] * n_ue
    active_processes: list[list[int]] = [[] for _ in range(n_ue)]
    order_last_mcs = torch.zeros(n_alloc, n_ue, dtype=c.runtime.real_dtype, device=c.runtime.device)
    harq = c.link.harq
    if not harq.scheduling_prepared:
        raise ValueError("HARQ state must be prepared before scheduling")
    for i_ue in range(n_ue):
        ue = c.eligible_ues[i_ue]
        due = [int(process) for process in harq.due_processes[ue].tolist() if process >= 0]
        new_process = int(harq.new_process[ue])
        if c.payload_state is not None and c.payload_state.queued_bits(ue) == 0:
            new_process = -1
        active_processes[i_ue] = [*due, *([new_process] if new_process >= 0 else [])]
        ue_status[i_ue] = len(due) + 1
        if len(due) == 2:
            first, second = harq.allocation_mask[ue, due]
            order_last_mcs[first, i_ue] = 1
            # An overlapping retry must wait as a whole to retain its original TB and samples.
            if not bool((first & second).any()):
                order_last_mcs[second, i_ue] = 2
    c.ue_status = ue_status
    c.active_processes = active_processes
    c.order_last_mcs = order_last_mcs
    _reserve_harq_capacity(c)


def _reserve_harq_capacity(c: _Cell) -> None:
    """Admit complete retries by due date, then UE and process ID, within the MU limit."""
    harq = c.link.harq
    candidates = []
    for row, ue in enumerate(c.eligible_ues):
        due = c.active_processes[row][: c.ue_status[row] - 1]
        for position, process in enumerate(due):
            if position == 1 and not bool((c.order_last_mcs[:, row] == 2).any()):
                continue
            candidates.append((current_retry_due_slot(harq, ue, process), ue, process))
    reserved = torch.zeros(c.n_alloc, dtype=torch.long, device=c.runtime.device)
    for _, ue, process in sorted(candidates):
        mask = harq.allocation_mask[ue, process]
        if bool((reserved[mask] >= c.max_mu).any()):
            c.deferred_retries.add((ue, process))
        else:
            reserved[mask] += 1


def _align_candidates(c: _Cell, order: torch.Tensor) -> None:
    """Put every UE-local working array in the precomputed priority order."""
    positions = order.tolist()
    c.num_prbs = [c.num_prbs[i] for i in positions]
    c.last_mcs = c.last_mcs[order]
    c.sinr_accum = [c.sinr_accum[i] for i in positions]
    c.h_sel = c.h_sel[order]
    if c.sinr_sel is not None:
        c.sinr_sel = c.sinr_sel[order]
    if c.prb_channel is not None:
        c.prb_channel = c.prb_channel[order]
        assert c.single_ue_sinr is not None
        c.single_ue_sinr = c.single_ue_sinr[order]
    if c.mcss_sel is not None:
        c.mcss_sel = c.mcss_sel[:, order]
    c.tbss_sel = c.tbss_sel[:, order]
    c.rank_sel = c.rank_sel[:, order]
    c.ranks_all_py = [[ranks[i] for i in positions] for ranks in c.ranks_all_py]
    c.ue_status = [c.ue_status[i] for i in positions]
    c.active_processes = [c.active_processes[i] for i in positions]
    c.order_last_mcs = c.order_last_mcs[:, order]
    c.n_ue = len(positions)


class _AllocState:
    """Mutable per-allocation working set for the greedy pairing of one ``i_prbg``.

    Every field maps one-to-one onto a per-allocation local of the original loop.
    """

    def __init__(self, n_ue: int, queue: _CandidateQueue) -> None:
        self.queue = queue
        self.num_sched = 0
        self.sched_ues: list[int] = []  # global UE ids
        self.sched_idx: list[int] = []  # local indices into queue and aligned state
        self.sched_ri: list[int] = []
        self.sched_tbi: list[int] = []
        self.num_harqs = 0
        self.sched_mcs: list[float] = []
        self.sched_tbs: list[float] = []
        self.rem = [1] * n_ue
        self.is_harq_ue = [0] * n_ue
        self.active_proc_ialloc = [-1] * n_ue  # 0-based proc id per UE this alloc (-1 = none)
        self.h_eff_curr: torch.Tensor | None = None
        self.pfm_harq = 0.0
        self.sec_dim = [0] * n_ue
        self.layer_ue: list[int] = []  # global UE id per scheduled BF layer
        self.sched_mcs_orig: list[float] = []
        self.sched_tbs_orig: list[float] = []
        self.spfm_sel = 0.0
        self.h_eff_sel: torch.Tensor
        self.num_layers_sel = 0
        self.new_tbs_before: tuple[float, ...] | None = None


def _commit_harq_layer(c: _Cell, a: _AllocState, i_prbg: int, i_ue: int, st: int) -> None:
    """Place one required HARQ-retransmission layer for UE ``i_ue`` this alloc."""
    assert c.csi.reported_sinr is not None
    assert c.p.dl_report_source is not None
    link = c.link
    ue = a.queue.ue_ids[i_ue]
    a.is_harq_ue[i_ue] = 1
    if st == 2:
        a.sec_dim[i_ue] = 1
    elif st == 3:
        a.sec_dim[i_ue] = int(c.order_last_mcs[i_prbg, i_ue])
    sd = a.sec_dim[i_ue]
    cp = a.active_proc_ialloc[i_ue]
    ri = int(link.harq.rank[ue, cp])
    mcs = float(link.harq.mcs[ue, cp])

    c.last_mcs[i_ue, sd - 1] = mcs
    c.num_prbs[i_ue][sd - 1] += 1

    a.num_harqs += 1
    a.num_sched += 1
    a.sched_ues.append(ue)
    a.sched_idx.append(i_ue)
    a.sched_ri.append(ri)
    a.sched_tbi.append(1)
    a.sched_mcs.append(mcs)
    cur_tbs = float(c.tbs[int(mcs), ri - 1, c.num_prbs[i_ue][sd - 1] - 1])
    a.sched_tbs.append(cur_tbs)
    a.pfm_harq += cur_tbs / (float(c.sched_tbs_local[ue]) ** c.alpha)

    if c.prb_channel is not None:
        contrib = c.h_sel[i_ue, i_prbg, :, :ri, ri - 1]
    else:
        bf = c.csi.reported_precoder[ue, :, 0:ri, i_prbg, ri - 1]
        sinr = c.csi.reported_sinr[ue, 0:ri, i_prbg, ri - 1]
        contrib = _reported_effective_channel(bf, sinr, ri, c.p.dl_report_source)
    a.h_eff_curr = contrib if a.h_eff_curr is None else torch.cat([a.h_eff_curr, contrib], dim=1)
    a.layer_ue.extend([ue] * ri)


def _harq_decide_retx1(c: _Cell, a: _AllocState, i_prbg: int, i_ue: int) -> int:
    """Status-2 decision: choose this UE's retransmission process for the allocation.

    Retransmit on this allocation if the process is positioned here; else fall
    back to the reserved new process (or drop the UE).
    """
    ue = a.queue.ue_ids[i_ue]
    tmp_s = c.active_processes[i_ue]
    if bool(c.link.harq.allocation_mask[ue, tmp_s[0], i_prbg]):
        a.active_proc_ialloc[i_ue] = tmp_s[0]
        return 1
    if len(tmp_s) == 2:
        a.active_proc_ialloc[i_ue] = tmp_s[1]
    else:
        a.rem[i_ue] = 0
    return 0


def _harq_decide(c: _Cell, a: _AllocState, i_prbg: int, i_ue: int, st: int) -> int:
    """Decide whether UE ``i_ue`` must retransmit this alloc (status 2/3).

    Returns ``1`` when a HARQ retransmission is required (``is_harq``); as a side
    effect sets ``active_proc_ialloc`` (the process to (re)transmit) and clears
    ``rem`` for UEs with no transport block to place.
    """
    if st == 1:
        if c.active_processes[i_ue]:
            a.active_proc_ialloc[i_ue] = c.active_processes[i_ue][0]
        else:
            a.rem[i_ue] = 0
        return 0
    if st == 2:
        return _harq_decide_retx1(c, a, i_prbg, i_ue)
    if st == 3:
        tmp_s = c.active_processes[i_ue]
        olm = int(c.order_last_mcs[i_prbg, i_ue])
        if olm > 0:
            a.active_proc_ialloc[i_ue] = tmp_s[0] if olm == 1 else tmp_s[1]
            return 1
    return 0


def _place_harq_retx(c: _Cell, a: _AllocState, i_prbg: int) -> None:
    """Place the required HARQ retransmissions (status 2/3) for this alloc."""
    required = []
    for i_ue in range(c.n_ue):
        st = c.ue_status[i_ue]
        if _harq_decide(c, a, i_prbg, i_ue, st) == 1:
            retry = (a.queue.ue_ids[i_ue], a.active_proc_ialloc[i_ue])
            if retry in c.deferred_retries:
                a.rem[i_ue] = 0
            else:
                required.append((i_ue, st))
    if len(required) > c.max_mu:
        raise ValueError(
            f"allocation {i_prbg} requires {len(required)} HARQ retransmissions "
            f"but max_mu_ues is {c.max_mu}"
        )
    for i_ue, st in required:
        _commit_harq_layer(c, a, i_prbg, i_ue, st)

    # Status-3 UEs cannot carry a new transport block in this allocation.
    for kk in range(c.n_ue):
        if c.ue_status[kk] == 3:
            a.rem[kk] = 0
            a.is_harq_ue[kk] = 1


def _seed_estimates(c: _Cell, a: _AllocState, i_prbg: int) -> dict[int, _MemberEstimate]:
    """Batch eligible single-user histories while preserving their individual widths."""
    buckets: dict[tuple[int, int, int], list[tuple[int, torch.Tensor]]] = {}
    for row in a.queue.tie_break_order:
        if not a.rem[row] or a.is_harq_ue[row]:
            continue
        rank = int(c.rank_sel[i_prbg, row])
        sd = 0 if c.ue_status[row] == 1 else 1
        segment = _single_ue_segment(c, row, i_prbg, rank)
        previous = c.sinr_accum[row][sd]
        samples = torch.cat((previous, segment)) if previous is not None else segment
        key = rank, c.num_prbs[row][sd] + 1, samples.shape[0]
        buckets.setdefault(key, []).append((row, samples))
    if not buckets:
        return {}
    groups, rows, ranks, counts = [], [], [], []
    for (rank, count, _), values in buckets.items():
        samples = torch.stack([samples for _, samples in values]).reshape(len(values), -1)
        groups.append((samples, rank, count))
        rows.extend(values)
        ranks.extend([rank - 1] * len(values))
        counts.extend([count - 1] * len(values))
    bler = eesm_bler_grouped(groups, c.phy)
    mcs = c.illa.select_mcs_batched(bler, c.target).to(torch.long)
    tbs, full_tbs = _transport_block_sizes(c, mcs, ranks, counts)
    return {
        row: _MemberEstimate(samples, mcs_value, tbs_value, full_value)
        for (row, samples), mcs_value, tbs_value, full_value in zip(
            rows, mcs.tolist(), tbs, full_tbs, strict=True
        )
        if mcs_value >= 0
    }


def _seed_single_ue(c: _Cell, a: _AllocState, i_prbg: int) -> None:
    """Choose the highest PF score supported over each UE's accumulated PRBGs."""
    estimates = _seed_estimates(c, a, i_prbg)
    best = None
    best_score = 0.0
    for row in a.queue.tie_break_order:
        if row not in estimates:
            continue
        estimate = estimates[row]
        if a.new_tbs_before is not None:
            assert estimate.full_tbs is not None
            gain = estimate.full_tbs - a.new_tbs_before[row]
        else:
            gain = estimate.tbs
        score = gain / (float(c.sched_tbs_local[a.queue.ue_ids[row]]) ** c.alpha)
        if score > best_score:
            best_score, best = score, row
    if best is None:
        return
    row = best
    rank = int(c.rank_sel[i_prbg, row])
    sd = 0 if c.ue_status[row] == 1 else 1
    estimate = estimates[row]
    mcs, tbs, samples = estimate.mcs, estimate.tbs, estimate.sinr_samples
    a.sec_dim[row] = sd + 1
    a.spfm_sel = best_score
    a.h_eff_sel = c.h_sel[row, i_prbg, :, :rank, rank - 1]
    a.num_layers_sel = rank
    a.layer_ue.extend([a.queue.ue_ids[row]] * rank)
    a.num_sched = 1
    a.sched_idx.append(row)
    a.rem[row] = 0
    a.sched_ues.append(a.queue.ue_ids[row])
    a.sched_ri.append(rank)
    a.sched_tbi.append(1)
    a.sched_mcs.append(float(mcs))
    a.sched_tbs.append(tbs)
    c.sinr_accum[row][sd] = samples
    c.last_mcs[row, sd] = mcs
    c.num_prbs[row][sd] += 1


def _seed(c: _Cell, a: _AllocState, i_prbg: int) -> None:
    """Initialize the group with due HARQ layers or the best UE for new data."""
    if a.num_harqs > 0:
        a.spfm_sel = a.pfm_harq
        assert a.h_eff_curr is not None
        a.h_eff_sel = a.h_eff_curr
        a.num_layers_sel = a.h_eff_sel.shape[1]
        for i in a.sched_idx:
            a.rem[i] = 0
        # Trial additions must preserve the retransmissions' retained MCS and TBS.
        a.sched_mcs_orig = list(a.sched_mcs)
        a.sched_tbs_orig = list(a.sched_tbs)
        weights = c.link.olla_offsets[a.layer_ue, a.num_sched - 1]
        precoder = rzf_precoder(a.h_eff_sel, c.reg)
        if c.prb_channel is not None:
            channels = [c.prb_channel[row, i_prbg] for row in a.sched_idx]
            sinr = fixed_precoder_sinr(channels, a.sched_ri, precoder) * weights
        else:
            sinr = post_rzf_sinr(a.h_eff_sel, precoder, weights).unsqueeze(0)
        first = 0
        for row, rank in zip(a.sched_idx, a.sched_ri, strict=True):
            sd = a.sec_dim[row] - 1
            segment = sinr[:, first : first + rank]
            previous = c.sinr_accum[row][sd]
            c.sinr_accum[row][sd] = (
                torch.cat((previous, segment)) if previous is not None else segment
            )
            first += rank
    else:
        _seed_single_ue(c, a, i_prbg)


@dataclass(frozen=True)
class _MemberEstimate:
    """One member's SINR, MCS and TBS in bits; full TBS is unused for HARQ retries."""

    sinr_samples: torch.Tensor
    mcs: int
    tbs: float
    full_tbs: float | None = None


@dataclass(frozen=True)
class _TrialEvaluation:
    """A candidate group's PF score and estimates, with shared tensor references."""

    score: float
    effective_channel: torch.Tensor
    rank: int
    member_estimates: tuple[_MemberEstimate, ...]


@dataclass(frozen=True)
class _MemberBatch:
    """One member position's ``(trial, sample, layer)`` histories at a common width."""

    position: int
    trials: tuple[int, ...]
    samples: torch.Tensor
    count: int


def _trial_histories(
    c: _Cell, a: _AllocState, candidates: list[int], rank: int, sinr: torch.Tensor
) -> list[_MemberBatch]:
    """Replace incumbents' current PRBG block and append candidates' PRB samples."""
    if sinr.ndim == 2:
        sinr = sinr.unsqueeze(1)
    batches = []
    first = 0
    trials = tuple(range(len(candidates)))
    for position, (row, member_rank) in enumerate(zip(a.sched_idx, a.sched_ri, strict=True)):
        sd = a.sec_dim[row] - 1
        segment = sinr[:, :, first : first + member_rank]
        history = c.sinr_accum[row][sd]
        assert history is not None
        previous = history[: -segment.shape[1]]
        samples = torch.cat((previous.unsqueeze(0).expand(len(trials), -1, -1), segment), dim=1)
        batches.append(_MemberBatch(position, trials, samples, c.num_prbs[row][sd]))
        first += member_rank
    additions: dict[tuple[int, int], list[tuple[int, torch.Tensor]]] = {}
    for trial, row in enumerate(candidates):
        sd = a.sec_dim[row] - 1
        segment = sinr[trial, :, first : first + rank]
        previous = c.sinr_accum[row][sd]
        samples = torch.cat((previous, segment)) if previous is not None else segment
        key = c.num_prbs[row][sd] + 1, samples.shape[0]
        additions.setdefault(key, []).append((trial, samples))
    for (count, _), values in additions.items():
        trials = tuple(trial for trial, _ in values)
        samples = torch.stack([samples for _, samples in values])
        batches.append(_MemberBatch(a.num_sched, trials, samples, count))
    return batches


@dataclass(frozen=True)
class _MemberRates:
    """Rates in batch/trial order: BLER by MCS, chosen MCS, and TBS values in bits."""

    batches: list[_MemberBatch]
    bler: torch.Tensor
    mcs: list[int]
    nominal_tbs: list[float]
    full_tbs: list[float | None]


def _transport_block_sizes(
    c: _Cell, mcs: torch.Tensor, ranks: list[int], counts: list[int]
) -> tuple[list[float], list[float | None]]:
    """Look up nominal and optional full-width TBS using zero-based rank/count indices."""
    rank_indices = torch.tensor(ranks, device=mcs.device, dtype=torch.long)
    nominal = c.tbs[mcs.clamp_min(0), rank_indices, 0].tolist()
    full = (
        c.tbs[mcs.clamp_min(0), rank_indices, torch.tensor(counts, device=mcs.device)].tolist()
        if c.full_tb_admission
        else [None] * len(ranks)
    )
    return nominal, full


def _member_rates(c: _Cell, batches: list[_MemberBatch]) -> _MemberRates:
    """Pool equal-shaped histories together, then decode all trial members once."""
    buckets: dict[tuple[int, int, int], list[_MemberBatch]] = {}
    for batch in batches:
        key = batch.samples.shape[-1], batch.count, batch.samples.shape[1]
        buckets.setdefault(key, []).append(batch)
    groups, ordered, ranks, counts = [], [], [], []
    for (rank, count, _), values in buckets.items():
        samples = torch.cat([batch.samples for batch in values])
        groups.append((samples.reshape(samples.shape[0], -1), rank, count))
        ordered.extend(values)
        ranks.extend([rank - 1] * samples.shape[0])
        counts.extend([count - 1] * samples.shape[0])
    bler = eesm_bler_grouped(groups, c.phy)
    mcs = c.illa.select_mcs_batched(bler, c.target).to(torch.long)
    tbs, full_tbs = _transport_block_sizes(c, mcs, ranks, counts)
    return _MemberRates(ordered, bler, mcs.tolist(), tbs, full_tbs)


def _trial_member_estimates(
    c: _Cell, a: _AllocState, batches: list[_MemberBatch], trial_count: int
) -> list[list[_MemberEstimate | None]]:
    """Decode supported trial members while retaining fixed HARQ parameters."""
    rates = _member_rates(c, batches)
    estimates: list[list[_MemberEstimate | None]] = [
        [None] * (a.num_sched + 1) for _ in range(trial_count)
    ]
    index = 0
    for batch in rates.batches:
        for offset, trial in enumerate(batch.trials):
            mcs, tbs, full_tbs = rates.mcs[index], rates.nominal_tbs[index], rates.full_tbs[index]
            supported = mcs >= 0
            if batch.position < a.num_harqs:
                mcs = int(a.sched_mcs_orig[batch.position])
                tbs = a.sched_tbs_orig[batch.position]
                full_tbs = None
                if float(rates.bler[index, mcs]) >= c.target:
                    supported = False
            if supported:
                estimates[trial][batch.position] = _MemberEstimate(
                    batch.samples[offset], mcs, tbs, full_tbs
                )
            index += 1
    return estimates


def _score_groups(
    c: _Cell, a: _AllocState, candidates: list[int], rank: int, sinr: torch.Tensor
) -> list[tuple[float, tuple[_MemberEstimate, ...]] | None]:
    """Score independent additions together without changing live member histories."""
    batches = _trial_histories(c, a, candidates, rank, sinr)
    estimates = _trial_member_estimates(c, a, batches, len(candidates))
    scores: list[tuple[float, tuple[_MemberEstimate, ...]] | None] = []
    for candidate, possible_members in zip(candidates, estimates, strict=True):
        if any(member is None for member in possible_members):
            scores.append(None)
            continue
        members = [member for member in possible_members if member is not None]
        if a.new_tbs_before is not None:
            assert members[-1].full_tbs is not None
            candidate_gain = members[-1].full_tbs - a.new_tbs_before[candidate]
            if candidate_gain <= 0:
                scores.append(None)
                continue
        score = 0.0
        for position, (row, member) in enumerate(
            zip([*a.sched_idx, candidate], members, strict=True)
        ):
            if a.new_tbs_before is not None and position >= a.num_harqs:
                assert member.full_tbs is not None
                gain = member.full_tbs - a.new_tbs_before[row]
            else:
                gain = member.tbs
            score += gain / (float(c.sched_tbs_local[a.queue.ue_ids[row]]) ** c.alpha)
        scores.append((score, tuple(members)))
    return scores


def _direction_gram(gram: torch.Tensor) -> torch.Tensor:
    """Remove column powers from a ``(..., layer, layer)`` channel Gram matrix."""
    power = gram.diagonal(dim1=-2, dim2=-1).real
    scale = torch.where(power > 0, power.rsqrt(), 0.0)
    directions = gram * scale.unsqueeze(-1) * scale.unsqueeze(-2)
    # Exact unit diagonals keep orthogonal channels admissible at min_rcond=1.
    directions.diagonal(dim1=-2, dim2=-1).copy_(power > 0)
    return directions


def _eval_rank_group(
    c: _Cell,
    a: _AllocState,
    i_prbg: int,
    crank: int,
    group: list[int],
    num_sched_curr: int,
    olla_prefix: torch.Tensor,
    trials: dict[int, _TrialEvaluation],
) -> None:
    """Solve candidate precoders in a batch, then score every affected member."""
    link = c.link
    g = len(group)
    for ll in group:
        a.sec_dim[ll] = 1 if c.ue_status[ll] == 1 else 2
    # joint effective channel per candidate: [hEff_sel | added layers].
    add = c.h_sel[group, i_prbg, :, :crank, crank - 1]  # (g, n_ports, crank)
    h_eff_g = torch.cat(
        [a.h_eff_sel.unsqueeze(0).expand(g, c.n_ports, a.num_layers_sel), add], dim=2
    )  # (g, n_ports, L)
    gram = h_eff_g.conj().transpose(-2, -1) @ h_eff_g
    conditioning_gram = _direction_gram(gram) if c.direction_conditioning else gram
    pass_list = (rcond(conditioning_gram) >= c.min_rcond).tolist()
    keep = [gi for gi in range(g) if pass_list[gi]]
    if not keep:  # all rcond-gated out
        return
    # The RZF solve retains full channel powers even when the gate uses directions.
    h_eff_p = h_eff_g[keep]  # (P, n_ports, L) — list index, no tensor()
    ue_p = a.queue.ue_ids_tensor[[group[gi] for gi in keep]]
    olla_suf = link.olla_offsets[ue_p, num_sched_curr - 1].unsqueeze(-1).expand(len(keep), crank)
    olla_p = torch.cat(
        [olla_prefix.unsqueeze(0).expand(len(keep), a.num_layers_sel), olla_suf],
        dim=1,
    )
    w_p = rzf_precoder(h_eff_p, c.reg, gram=gram[keep])
    candidates = [group[group_index] for group_index in keep]
    if c.prb_channel is not None:
        channels = [c.prb_channel[row, i_prbg] for row in a.sched_idx]
        channels.append(c.prb_channel[candidates, i_prbg])
        sinr_bf_p = fixed_precoder_sinr(channels, [*a.sched_ri, crank], w_p)
        sinr_bf_p = sinr_bf_p * olla_p.unsqueeze(1)
    else:
        sinr_bf_p = post_rzf_sinr(h_eff_p, w_p, olla_p)
    scores = _score_groups(c, a, candidates, crank, sinr_bf_p)
    for position, (candidate, scored) in enumerate(zip(candidates, scores, strict=True)):
        if scored is None:
            continue
        score, estimates = scored
        trials[candidate] = _TrialEvaluation(score, h_eff_p[position], crank, estimates)


def _eval_candidates(
    c: _Cell, a: _AllocState, i_prbg: int, ranks_py: list[int]
) -> dict[int, _TrialEvaluation]:
    """Evaluate all remaining candidates without committing any trial."""
    link = c.link
    cand_lls = [ll for ll in range(c.n_ue) if a.rem[ll] > 0]
    trials: dict[int, _TrialEvaluation] = {}
    num_sched_curr = a.num_sched + 1

    # The maintained layer-to-UE map lets one gather the existing layers' OLLA
    # weights for the candidate group's UE count.
    if a.layer_ue:
        layer_ue_t = torch.tensor(a.layer_ue, device=c.runtime.device)
        olla_prefix = link.olla_offsets[layer_ue_t, num_sched_curr - 1]
    else:
        olla_prefix = torch.zeros(0, dtype=c.runtime.real_dtype, device=c.runtime.device)

    for crank in sorted({ranks_py[row] for row in cand_lls}):
        group = [row for row in cand_lls if ranks_py[row] == crank]
        _eval_rank_group(c, a, i_prbg, crank, group, num_sched_curr, olla_prefix, trials)
    return trials


def _commit_greedy(c: _Cell, a: _AllocState, max_ind: int, trial: _TrialEvaluation) -> None:
    """Add the winning UE to the selected group."""
    a.spfm_sel = trial.score
    i_ue_curr = max_ind
    a.rem[i_ue_curr] = 0
    a.num_layers_sel = a.num_layers_sel + trial.rank
    a.num_sched += 1
    sd_win = a.sec_dim[i_ue_curr]
    a.sched_idx.append(i_ue_curr)
    a.sched_ues.append(a.queue.ue_ids[i_ue_curr])
    a.sched_ri.append(trial.rank)
    a.sched_tbi.append(1)
    c.num_prbs[i_ue_curr][sd_win - 1] += 1
    a.sched_mcs = []
    a.sched_tbs = []
    for row, estimate in zip(a.sched_idx, trial.member_estimates, strict=True):
        sd = a.sec_dim[row] - 1
        # Retain only the winning history, releasing the other trials' batch storage.
        c.sinr_accum[row][sd] = estimate.sinr_samples.clone()
        c.last_mcs[row, sd] = estimate.mcs
        a.sched_mcs.append(float(estimate.mcs))
        a.sched_tbs.append(estimate.tbs)
    a.h_eff_sel = trial.effective_channel
    a.layer_ue.extend([a.queue.ue_ids[i_ue_curr]] * trial.rank)


def _greedy_add(c: _Cell, a: _AllocState, i_prbg: int) -> None:
    """Add a UE only when the recomputed group sum-PF strictly improves."""
    ranks_py = c.ranks_all_py[i_prbg]
    while a.num_sched < c.max_mu:
        trials = _eval_candidates(c, a, i_prbg, ranks_py)
        max_ind = max(
            a.queue.tie_break_order, key=lambda row: trials[row].score if row in trials else 0.0
        )
        trial = trials.get(max_ind)
        if trial is not None and trial.score > a.spfm_sel:
            _commit_greedy(c, a, max_ind, trial)
        else:
            break


def _completed_group(c: _Cell, a: _AllocState, i_prbg: int) -> ScheduledGroup:
    precoder = rzf_precoder(a.h_eff_sel, c.reg)
    return ScheduledGroup(
        allocation=i_prbg,
        precoder=precoder,
        served_ues=tuple(a.sched_ues),
        served_processes=tuple(a.active_proc_ialloc[i] for i in a.sched_idx),
        ranks=tuple(a.sched_ri),
        tb_counts=tuple(a.sched_tbi),
        mcs=tuple(a.sched_mcs),
        scheduled_tbs=tuple(a.sched_tbs),
    )


# 3. per-allocation greedy MU-MIMO pairing
def _new_process_tbs_before(c: _Cell, i_prbg: int) -> tuple[float, ...]:
    """Read each new process's supported bit count before the current PRBG is appended."""
    before = [0.0] * c.n_ue
    rows, mcs, ranks, counts = [], [], [], []
    last_mcs = c.last_mcs.tolist()
    for row, status in enumerate(c.ue_status):
        target = _single_mcs_target(c, row, status)
        if target is None:
            continue
        sd = target[1] - 1
        count = c.num_prbs[row][sd]
        if count == 0 or last_mcs[row][sd] < 0:
            continue
        rows.append(row)
        mcs.append(int(last_mcs[row][sd]))
        ranks.append(c.ranks_all_py[i_prbg][row] - 1)
        counts.append(count - 1)
    if rows:
        values = c.tbs[mcs, ranks, counts].tolist()
        for row, value in zip(rows, values, strict=True):
            before[row] = value
    return tuple(before)


def _greedy_pair(c: _Cell, queue: _CandidateQueue, i_prbg: int) -> ScheduledGroup | None:
    """Phase 3: schedule one allocation — forced HARQ, seed, greedy add."""
    a = _AllocState(c.n_ue, queue)
    if c.full_tb_admission:
        a.new_tbs_before = _new_process_tbs_before(c, i_prbg)
    _place_harq_retx(c, a, i_prbg)
    _seed(c, a, i_prbg)
    if a.num_sched == 0:
        return None
    _greedy_add(c, a, i_prbg)
    return _completed_group(c, a, i_prbg)


# 4a. single-MCS constraint for new transport blocks (toggled NDI)
def _single_mcs_target(c: _Cell, i_ue: int, st: int) -> tuple[int, int] | None:
    """The (proc_change, proc_change_idx) of the new transport block, or ``None``.

    Status 3 is skipped by the caller; status 1 targets the reserved new process,
    status 2 the second process for a new transport block when one was reserved.
    """
    if st == 1:
        if c.active_processes[i_ue]:
            return c.active_processes[i_ue][0], 1
        # Without a free process, the UE has no new transport block.
    elif st == 2 and len(c.active_processes[i_ue]) == 2:
        return c.active_processes[i_ue][1], 2
    return None


def _apply_single_mcs(c: _Cell, queue: _CandidateQueue, icell: int) -> None:
    """Phase 4a: apply the single-MCS constraint to each new transport block."""
    schedule = c.link.schedule
    for i_ue in range(c.n_ue):
        st = c.ue_status[i_ue]
        if st == 3:
            continue
        target = _single_mcs_target(c, i_ue, st)
        if target is None:
            continue
        proc_change, proc_change_idx = target
        ue = queue.ue_ids[i_ue]
        served = schedule.served_ues[icell]  # (mu, n_alloc)
        hits = (served == ue).nonzero(as_tuple=False)
        for pos, i_prbg in hits.tolist():
            if int(schedule.served_processes[icell, pos, i_prbg]) == proc_change:
                schedule.mcs[icell, 0, pos, i_prbg] = c.last_mcs[i_ue, proc_change_idx - 1]


def _write_process_tbs(c: _Cell, cell: int, ue: int, process: int, value: float) -> None:
    """Write one process TBS to each allocation that schedules it."""
    schedule = c.link.schedule
    hits = (
        (schedule.served_ues[cell] == ue) & (schedule.served_processes[cell] == process)
    ).nonzero(as_tuple=False)
    for position, allocation in hits.tolist():
        schedule.tbs[cell, 0, position, allocation] = value


def _finalize_status2(c: _Cell, icell: int, i_ue: int, ue: int, ri1: int) -> None:
    """Write coded TB sizes and advance PF for a status-2 UE's new data."""
    tbs = c.tbs
    for ipr in (1, 2):
        if float(c.last_mcs[i_ue, ipr - 1]) < 0:
            if ipr == 1 and (ue, c.active_processes[i_ue][0]) not in c.deferred_retries:
                raise ValueError(
                    "ue_status==2 HARQ transport block should have been scheduled "
                    "(last_mcs[i_ue, 0] must be >= 0)."
                )
            continue
        tbsc = (
            float(c.link.harq.coded_tbs[ue, c.active_processes[i_ue][0]])
            if ipr == 1
            else float(tbs[int(c.last_mcs[i_ue, 1]), ri1 - 1, c.num_prbs[i_ue][1] - 1])
        )
        _write_process_tbs(c, icell, ue, c.active_processes[i_ue][ipr - 1], tbsc)
        if ipr == 2:
            c.pf_average_tbs[ue] += tbsc / (c.num_valid_slots + 1)
            if c.traffic and c.payload_state is None:
                c.link.traffic.consume_bits(ue, tbsc)


def _finalize_status3(c: _Cell, icell: int, i_ue: int, ue: int) -> None:
    """Write per-UE TBS for a status-3 UE (two HARQ retransmissions)."""
    for ipr in (1, 2):
        if float(c.last_mcs[i_ue, ipr - 1]) >= 0:
            process = c.active_processes[i_ue][ipr - 1]
            _write_process_tbs(c, icell, ue, process, float(c.link.harq.coded_tbs[ue, process]))


# 4b. write per-UE TBS and advance the PF accumulator
def _finalize_tbs(c: _Cell, queue: _CandidateQueue, icell: int) -> None:
    """Phase 4b: write coded TB sizes and advance new-data PF history."""
    tbs = c.tbs
    for i_ue in range(c.n_ue):
        ue = queue.ue_ids[i_ue]
        st = c.ue_status[i_ue]
        ri1 = int(c.rank_sel[0, i_ue])
        if st == 1:
            if float(c.last_mcs[i_ue, 0]) >= 0:
                tbsc = float(tbs[int(c.last_mcs[i_ue, 0]), ri1 - 1, c.num_prbs[i_ue][0] - 1])
                _write_process_tbs(c, icell, ue, c.active_processes[i_ue][0], tbsc)
                c.pf_average_tbs[ue] += tbsc / (c.num_valid_slots + 1)
                if c.traffic and c.payload_state is None:
                    c.link.traffic.consume_bits(ue, tbsc)
        elif st == 2:
            _finalize_status2(c, icell, i_ue, ue, ri1)
        elif st == 3:
            _finalize_status3(c, icell, i_ue, ue)


def _postprocess(c: _Cell, queue: _CandidateQueue, icell: int) -> None:
    """Apply the single-MCS constraint and finalize process TB sizes."""
    _apply_single_mcs(c, queue, icell)
    _finalize_tbs(c, queue, icell)

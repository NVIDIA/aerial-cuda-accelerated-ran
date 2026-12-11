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

"""Greedy MU-MIMO UL scheduler.

For one cell in one slot:
1. Pre-compute per-UE per-allocation SINR from SVD Rx BF.
2. HARQ-first: lock in retransmissions.
3. Greedy add: while SPFM improves and rank budget remains, add UEs.

SPFM = sum proportional-fair metric: the sum over the scheduled group of
``tbs / pf_average_tbs**alpha`` (the greedy add accepts a partner only when it
strictly increases this).

State is threaded through two objects that mirror the downlink scheduler
(:mod:`aerial_sls.scheduler.greedy`): :class:`_UlCell` (per-cell config + working
state, like DL ``_Cell``) and :class:`_UlAllocState` (per-allocation scheduled
group, like DL ``_AllocState``). The phase helpers take ``(c, a, i_prbg)`` and
mutate ``a`` / ``c`` in place, so their signatures stay small and the
correspondence with the downlink side is direct.
"""

from __future__ import annotations

import torch

from ..feedback.process import SchedulerReport
from ..link_adaptation import ILLA
from ..phy.mmse import mmse_irc
from ..sim_params import SimParams
from ..state import EMPTY_SLOT, LinkState

__all__ = ["schedule_greedy_ul"]

_SINR_PAIR_THRESHOLD_DB = 10.0

# Stored per-(allocation, local-UE) Rx-beamformed channel: each entry is a
# (sched_sz, nb, ri) tensor, or None if that (allocation, UE) was never filled.
_HStored = list[list[torch.Tensor | None]]


class _UlCell:
    """Shared per-cell config + working state for the greedy UL scheduler.

    Downlink counterpart: ``_Cell`` in :mod:`aerial_sls.scheduler.greedy`. Bundles
    the invariant scheduler configuration, the per-cell handles (served-UE list,
    PF accumulator), the cross-allocation power budget (``tx_consumed``), and the
    pre-computed per-UE candidate metrics (filled by :func:`_ul_candidate_metrics`),
    so the phase helpers take ``(c, a, i_prbg)`` rather than a dozen loose args.
    """

    def __init__(
        self,
        p: SimParams,
        link: LinkState,
        cell: int,
        cell_ues: list[int],
        num_valid_slots: int,
        tx_powers: torch.Tensor,
        r_cov_ul: float,
        csi_report: SchedulerReport,
    ) -> None:
        # Handles / per-cell inputs.
        self.runtime = p.runtime
        self.link = link
        self.csi = csi_report
        self.cell = cell
        self.cell_ues = cell_ues  # global UE ids; local index j indexes this list
        self.n_ues = len(cell_ues)
        self.pf_average_tbs = link.pf_average_tbs
        self.num_valid_slots = num_valid_slots

        # Invariant configuration (hoisted setup).
        self.n_alloc = p.num_prbgs
        self.nb = p.num_tx  # BS Rx antennas
        self.max_rank = p.max_ue_rank
        self.max_mu = p.max_num_ues_mu_mimo
        self.sinr_gap = 10.0 ** (0.1 * p.sinr_gap_cqi_db)
        self.alpha = p.alpha_sched
        self.target_bler = p.target_bler_pdsch
        # Power threshold is max_power_ul + 0.1 dB, in linear [mW].
        self.max_power_lin = 10.0 ** (0.1 * (p.max_power_ul + 0.1))
        assert p.phy is not None
        self.phy = p.phy
        # Noise covariance per PRB (scalar * I), shape (sched_sz, nb, nb).
        self.R_noise = (
            (r_cov_ul * torch.eye(self.nb, dtype=p.runtime.complex_dtype, device=p.runtime.device))
            .unsqueeze(0)
            .expand(p.sched_alloc_size, -1, -1)
        )

        # Per-cell working state (mutated across allocations).
        self.tx_p_lin = 10.0 ** (0.1 * tx_powers[cell_ues])  # (n_ues,) [mW]
        self.tx_consumed = torch.zeros(
            self.n_ues, dtype=p.runtime.real_dtype, device=p.runtime.device
        )  # (n_ues,) committed [mW]

        # Per-UE per-allocation candidate metrics (filled by _ul_candidate_metrics):
        self.ri_sel: torch.Tensor  # (na, n_ues) reported rank
        self.sinr_comp_db: torch.Tensor  # (na, n_ues) comparison SINR [dB]
        self.mcs_sel: torch.Tensor  # (na, n_ues) MCS
        self.tbs_sel: torch.Tensor  # (na, n_ues) TBS
        self.h_stored: _HStored  # per-(allocation, UE) stored Rx BF


class _UlAllocState:
    """Mutable per-allocation scheduled group for the greedy pairing of one ``i_prbg``.

    Downlink counterpart: ``_AllocState`` in :mod:`aerial_sls.scheduler.greedy`; the
    ``sched_*`` fields carry the scheduled group with the same names. The downlink
    side additionally keeps ``h_eff`` / ``spfm`` for the current and selected groups
    and tracks HARQ-layering state (``sec_dim``, NDI, …) that the simpler uplink
    greedy does not need, so this is a subset of ``_AllocState``.
    """

    def __init__(self) -> None:
        self.sched_idx: list[int] = []  # local indices into cell_ues
        self.sched_ri: list[int] = []
        self.sched_mcs: list[int] = []
        self.sched_tbs: list[float] = []
        self.sched_proc: list[int] = []
        self.h_eff: torch.Tensor | None = None  # (sched_sz, nb, total_rank)
        self.spfm = 0.0
        self.num_harqs = 0


def _ul_candidate_metrics(c: _UlCell) -> None:
    """Pre-compute each UE's standalone (single-user) metrics on every allocation.

    For every (allocation ``i_prbg``, local UE ``j``) pair, forms the SVD Rx
    beamformer from the reported per-UE channel, runs a single-user MMSE-IRC to
    get the post-combining SINR, and maps it through the PHY abstraction to a best
    MCS / TBS.

    Mutates in place: fills ``c.ri_sel`` / ``sinr_comp_db`` / ``mcs_sel`` /
    ``tbs_sel`` / ``h_stored``.

    Args:
        c: per-cell scheduler state (read config/handles, write candidate metrics).
    """
    assert c.csi.effective_channel is not None
    na = c.n_alloc
    n_ues = c.n_ues
    ri_sel = torch.zeros(na, n_ues, dtype=torch.long, device=c.runtime.device)
    sinr_comp_db = torch.zeros(na, n_ues, dtype=c.runtime.real_dtype, device=c.runtime.device)
    mcs_sel = torch.full((na, n_ues), -1, dtype=torch.long, device=c.runtime.device)
    tbs_sel = torch.zeros(na, n_ues, dtype=c.runtime.real_dtype, device=c.runtime.device)
    h_stored: _HStored = [[None] * n_ues for _ in range(na)]

    for j, ue in enumerate(c.cell_ues):
        for i_prbg in range(na):
            ri = int(c.csi.reported_rank[ue, i_prbg].item())
            process = c.link.harq.process_for_allocation(ue, i_prbg)
            if process is not None:
                ri = int(c.link.harq.rank[ue, process])
            ri = max(ri, 1)
            ri_sel[i_prbg, j] = ri

            # Rx BF stored as (num_bs_rx, max_ue_rank, sched_sz)
            # take first ri columns: (nb, ri, sched_sz), permute to (sched_sz, nb, ri)
            H_bf = c.csi.effective_channel[ue, :, :ri, :, i_prbg]  # (nb, ri, sched_sz)
            H_bf_batched = H_bf.permute(2, 0, 1).contiguous()  # (sched_sz, nb, ri)
            # Cast to match R_noise dtype (complex64)
            if H_bf_batched.dtype != c.R_noise.dtype:
                H_bf_batched = H_bf_batched.to(c.R_noise.dtype)
            h_stored[i_prbg][j] = H_bf_batched

            sinr_prb = mmse_irc(H_bf_batched, c.R_noise)  # (sched_sz, ri)
            sinr_db_raw = 10.0 * sinr_prb.mean().clamp(min=1e-10).log10()
            sinr_comp_db[i_prbg, j] = float(sinr_db_raw)

            sinr_gap_corr = sinr_prb / c.sinr_gap  # (sched_sz, ri)
            sinr_db_m = 10.0 * sinr_gap_corr.clamp(min=1e-10).log10()
            sinr_db_mean = sinr_db_m.mean(dim=0)  # (ri,)
            rnk_t = torch.full((ri,), ri, dtype=torch.long, device=c.runtime.device)
            mcs_v, tbs_v = ILLA.bler_to_mcs_to_tbs(
                sinr_db_mean,
                rnk_t,
                c.phy,
                target_bler=c.target_bler,
                max_rank=c.max_rank,
            )
            # Keep the original tie-to-even rate averaging while returning standard indices.
            mcs_sel[i_prbg, j] = int((mcs_v.float().mean() + 1).round().item()) - 1
            tbs_sel[i_prbg, j] = float(tbs_v.mean())

    c.ri_sel = ri_sel
    c.sinr_comp_db = sinr_comp_db
    c.mcs_sel = mcs_sel
    c.tbs_sel = tbs_sel
    c.h_stored = h_stored


def _ul_harq_first(c: _UlCell, a: _UlAllocState, i_prbg: int) -> None:
    """Seed the allocation's group with its forced HARQ retransmissions.

    Every UE flagged for retransmission on allocation ``i_prbg`` is placed
    unconditionally (before any greedy new-UE add), stacking its stored channel
    into the joint effective channel.

    Mutates in place: appends each retransmitting UE to ``a.sched_*``, extends
    ``a.h_eff``, and advances ``a.spfm`` / ``a.num_harqs``.

    Args:
        c: per-cell scheduler state (read-only).
        a: per-allocation group to seed.
        i_prbg: allocation index.
    """
    for j, ue in enumerate(c.cell_ues):
        process = c.link.harq.process_for_allocation(ue, i_prbg)
        if process is None:
            continue
        ri = max(int(c.link.harq.rank[ue, process]), 1)
        mcs_h = int(c.link.harq.mcs[ue, process])
        tbs_h = float(c.link.harq.coded_tbs[ue, process])
        H_j = c.h_stored[i_prbg][j]
        assert H_j is not None
        a.h_eff = H_j if a.h_eff is None else torch.cat([a.h_eff, H_j], dim=-1)
        a.sched_idx.append(j)
        a.sched_ri.append(ri)
        a.sched_mcs.append(mcs_h)
        a.sched_tbs.append(tbs_h)
        a.sched_proc.append(process)
        a.num_harqs += 1
        denom = max(float(c.pf_average_tbs[ue]) ** c.alpha, 1e-6)
        a.spfm += tbs_h / denom


def _ul_pick_first_ue(c: _UlCell, a: _UlAllocState, i_prbg: int) -> bool:
    """Pick the first (best single-user PF) UE for an allocation with no retransmission.

    Considers only power-feasible UEs and selects the one with the highest PF
    metric ``tbs / pf_average_tbs**alpha``.

    Mutates in place: on success, fills ``a.sched_*`` / ``h_eff`` /
    ``spfm`` with the single chosen UE and adds its power to ``c.tx_consumed``.

    Args:
        c: per-cell scheduler state (``c.tx_consumed`` mutated).
        a: per-allocation group to seed.
        i_prbg: allocation index.

    Returns:
        ``True`` if a UE was picked, ``False`` if none is power-feasible with
        positive PF (the caller skips the allocation).
    """
    pf = torch.zeros(c.n_ues, dtype=c.runtime.real_dtype, device=c.runtime.device)
    for j, ue in enumerate(c.cell_ues):
        power_ok = (c.tx_consumed[j] + c.tx_p_lin[j]) <= c.max_power_lin
        if power_ok:
            denom = max(float(c.pf_average_tbs[ue]) ** c.alpha, 1e-6)
            pf[j] = c.tbs_sel[i_prbg, j] / denom
    if pf.max() <= 0:
        return False
    best_j = int(pf.argmax().item())
    ue = c.cell_ues[best_j]
    ri = int(c.ri_sel[i_prbg, best_j].item())
    a.h_eff = c.h_stored[i_prbg][best_j]
    a.sched_idx = [best_j]
    a.sched_ri = [ri]
    a.sched_mcs = [int(c.mcs_sel[i_prbg, best_j].item())]
    a.sched_tbs = [float(c.tbs_sel[i_prbg, best_j])]
    a.sched_proc = [EMPTY_SLOT]
    denom = max(float(c.pf_average_tbs[ue]) ** c.alpha, 1e-6)
    a.spfm = float(c.tbs_sel[i_prbg, best_j]) / denom
    c.tx_consumed[best_j] = c.tx_consumed[best_j] + c.tx_p_lin[best_j]
    return True


def _ul_score_candidate(
    c: _UlCell, a: _UlAllocState, j: int, ri: int, sinr_try_db: torch.Tensor
) -> tuple[float, list[int], list[float]] | None:
    """Re-score the whole group after tentatively adding candidate UE ``j``.

    Keeps retransmission MCS / TBS fixed, re-derives them for new transmissions
    from the joint post-MMSE SINR, and sums the PF metric. Pure — no mutation.

    Args:
        c: per-cell scheduler state (read-only).
        a: current per-allocation group (read-only).
        j: candidate local-UE index being scored.
        ri: candidate's rank.
        sinr_try_db: ``(sched_sz, total_rank + ri)`` joint post-MMSE SINR [dB].

    Returns:
        ``(spfm_try, new_mcs, new_tbs)`` for the joint group, or ``None`` if any
        stream has non-positive TBS (candidate rejected).
    """
    spfm_try = 0.0
    col = 0
    new_tbs: list[float] = []
    new_mcs: list[int] = []
    for k, (sj, sr) in enumerate(zip([*a.sched_idx, j], [*a.sched_ri, ri], strict=True)):
        su = c.cell_ues[sj]
        if k < a.num_harqs:
            mcs_k_val = a.sched_mcs[k]
            tbs_k_val = a.sched_tbs[k]
        else:
            sinr_k = sinr_try_db[:, col : col + sr].mean()
            rnk_t = torch.tensor([sr], dtype=torch.long, device=c.runtime.device)
            mcs_k, tbs_k = ILLA.bler_to_mcs_to_tbs(
                sinr_k.unsqueeze(0),
                rnk_t,
                c.phy,
                target_bler=c.target_bler,
                max_rank=c.max_rank,
            )
            tbs_k_val = float(tbs_k[0])
            mcs_k_val = int(mcs_k[0])
            if tbs_k_val <= 0:
                return None
        denom = max(float(c.pf_average_tbs[su]) ** c.alpha, 1e-6)
        spfm_try += tbs_k_val / denom
        new_tbs.append(tbs_k_val)
        new_mcs.append(mcs_k_val)
        col += sr
    return spfm_try, new_mcs, new_tbs


def _ul_best_partner(
    c: _UlCell,
    a: _UlAllocState,
    i_prbg: int,
    sinr_first_db: float,
    already: set[int],
    cur_rank: int,
) -> tuple[int, int, list[int], list[float], torch.Tensor, float] | None:
    """Find the single best PF-improving UE to add to the current group.

    Scans every not-yet-scheduled UE that is power-feasible, SINR-compatible
    (within ``_SINR_PAIR_THRESHOLD_DB`` of the first UE), and within the rank
    budget; scores each via a joint MMSE re-solve; returns the one that most
    increases the SPFM. Pure — no mutation.

    Args:
        c: per-cell scheduler state (read-only).
        a: current per-allocation group (read-only).
        i_prbg: allocation index.
        sinr_first_db: comparison SINR [dB] of the first scheduled UE.
        already: local-UE indices already scheduled (skip set).
        cur_rank: sum of scheduled ranks so far.

    Returns:
        ``(j, ri, new_mcs, new_tbs, h_try, spfm_try)`` for the best partner, or
        ``None`` if no candidate strictly improves the SPFM.
    """
    best_candidate = None
    best_spfm_try = a.spfm

    for j, _ue in enumerate(c.cell_ues):
        if j in already:
            continue
        power_ok = (c.tx_consumed[j] + c.tx_p_lin[j]) <= c.max_power_lin
        sinr_ok = abs(sinr_first_db - float(c.sinr_comp_db[i_prbg, j])) < _SINR_PAIR_THRESHOLD_DB
        if not (power_ok and sinr_ok):
            continue
        ri = int(c.ri_sel[i_prbg, j].item())
        if cur_rank + ri > c.nb:
            continue
        H_j = c.h_stored[i_prbg][j]
        assert H_j is not None
        assert a.h_eff is not None
        h_try = torch.cat([a.h_eff, H_j], dim=-1)  # (sched_sz, nb, total+ri)

        sinr_try = mmse_irc(h_try, c.R_noise)  # (sched_sz, total+ri)
        sinr_try_db = 10.0 * (sinr_try / c.sinr_gap).clamp(min=1e-10).log10()

        scored = _ul_score_candidate(c, a, j, ri, sinr_try_db)
        if scored is None:
            continue
        spfm_try, new_mcs, new_tbs = scored
        if spfm_try > best_spfm_try:
            best_spfm_try = spfm_try
            best_candidate = (j, ri, new_mcs, new_tbs, h_try, spfm_try)

    return best_candidate


def _ul_greedy_pair(c: _UlCell, a: _UlAllocState, i_prbg: int, sinr_first_db: float) -> None:
    """Greedily pair more UEs onto the allocation while it keeps improving.

    Repeatedly asks :func:`_ul_best_partner` for the best PF-improving UE and adds
    it, until the MU limit or rank budget is hit or no candidate improves the SPFM.

    Mutates in place:
        - ``a.sched_idx`` / ``sched_ri`` / ``sched_mcs`` / ``sched_tbs``:
          each accepted partner is appended, and every already-scheduled UE's
          MCS/TBS is refreshed to the joint-group value.
        - ``a.h_eff`` / ``a.spfm``: updated to describe the accepted group.
        - ``c.tx_consumed``: the accepted partner's power is added.

    Args:
        c: per-cell scheduler state (``c.tx_consumed`` mutated).
        a: per-allocation group being extended.
        i_prbg: allocation index.
        sinr_first_db: comparison SINR [dB] of the first scheduled UE.
    """
    already = set(a.sched_idx)
    cur_rank = sum(a.sched_ri)

    while len(a.sched_idx) < c.max_mu and cur_rank < c.nb:
        best_candidate = _ul_best_partner(c, a, i_prbg, sinr_first_db, already, cur_rank)
        if best_candidate is None:
            break
        j, ri, new_mcs, new_tbs, h_try, spfm_try = best_candidate
        for k in range(a.num_harqs, len(a.sched_idx)):
            a.sched_tbs[k] = new_tbs[k]
            a.sched_mcs[k] = new_mcs[k]
        a.sched_idx.append(j)
        a.sched_ri.append(ri)
        a.sched_mcs.append(new_mcs[-1])
        a.sched_tbs.append(new_tbs[-1])
        a.sched_proc.append(EMPTY_SLOT)
        a.h_eff = h_try
        a.spfm = spfm_try
        already.add(j)
        c.tx_consumed[j] = c.tx_consumed[j] + c.tx_p_lin[j]
        cur_rank += ri


def _ul_write_allocation(c: _UlCell, a: _UlAllocState, i_prbg: int) -> None:
    """Commit one allocation's scheduled group and advance PF.

    Mutates in place:
        - the schedule and transmit precoder for this cell and allocation;
        - ``c.pf_average_tbs``: each served UE's PF accumulator is advanced by
          ``tbs / (num_valid_slots + 1)``.

    Args:
        c: per-cell scheduler state.
        a: the final scheduled group for this allocation.
        i_prbg: allocation index being written.
    """
    for pos, (j, ri, mcs_k, tbs_k, process) in enumerate(
        zip(
            a.sched_idx,
            a.sched_ri,
            a.sched_mcs,
            a.sched_tbs,
            a.sched_proc,
            strict=True,
        )
    ):
        ue = c.cell_ues[j]
        c.link.schedule.served_ues[c.cell, pos, i_prbg] = ue
        c.link.schedule.served_processes[c.cell, pos, i_prbg] = process
        c.link.schedule.rank[c.cell, 0, pos, i_prbg] = ri
        c.link.schedule.mcs[c.cell, 0, pos, i_prbg] = mcs_k
        c.link.schedule.tbs[c.cell, 0, pos, i_prbg] = tbs_k
        # Commit the UE Tx BF at the *scheduled* rank; the receiver reads this, not
        # the reported BF, so a later feedback update cannot move it under the slot.
        c.link.tx_precoder[c.cell, :, :ri, :, pos, i_prbg] = c.csi.reported_precoder[
            ue, :, :ri, :, i_prbg
        ]

        # Update PF accumulator.
        denom = max(1, c.num_valid_slots + 1)
        c.pf_average_tbs[ue] += tbs_k / denom


def schedule_greedy_ul(
    p: SimParams,
    link: LinkState,
    serving_cell_ssp: torch.Tensor,
    cell: int,
    num_valid_slots: int,
    tx_powers: torch.Tensor,
    r_cov_ul: float,
    *,
    csi_report: SchedulerReport,
) -> tuple[SimParams, LinkState]:
    """Schedule UL MU-MIMO for one cell (greedy proportional-fair).

    Per allocation (in a randomized order): seed with forced HARQ retransmissions
    (or, if none, the best single-user PF UE), then greedily pair in more UEs
    while the sum PF metric strictly improves and the rank/MU budget allows, and
    finally commit the group.

    Mutates the cell schedule, transmit precoder, and PF accumulator in place.

    Args:
        p: simulation parameters.
        link: canonical uplink state.
        serving_cell_ssp: ``(num_ues,)`` 0-based serving cell per UE.
        cell: 0-based cell index being scheduled.
        num_valid_slots: window denominator for the PF update.
        tx_powers: ``(num_ues,)`` current UE Tx power [dBm].
        r_cov_ul: scalar interference-plus-noise covariance level.
        csi_report: CSI used to score scheduling candidates.

    Returns:
        The same parameters and link state.
    """
    if csi_report.direction != "ul" or csi_report.effective_channel is None:
        raise ValueError("uplink scheduling requires uplink CSI with an effective channel")

    # Identify UEs served by this cell.
    cell_ues = (serving_cell_ssp == cell).nonzero(as_tuple=True)[0].tolist()
    if not cell_ues:
        return p, link

    # Reset this cell's scheduler outputs (all slots empty).
    link.schedule.clear_cell(cell)
    link.tx_precoder[cell].zero_()

    c = _UlCell(
        p,
        link,
        cell,
        cell_ues,
        num_valid_slots,
        tx_powers,
        r_cov_ul,
        csi_report,
    )
    _ul_candidate_metrics(c)

    # Randomise the allocation order (alloc_vec = randperm(...)).
    alloc_order = torch.randperm(c.n_alloc, device="cpu").tolist()

    for i_prbg in alloc_order:
        a = _UlAllocState()
        # HARQ-first: retransmitting UEs get scheduled unconditionally.
        _ul_harq_first(c, a, i_prbg)
        if a.num_harqs == 0 and not _ul_pick_first_ue(c, a, i_prbg):
            continue

        sinr_first_db = float(c.sinr_comp_db[i_prbg, a.sched_idx[0]])
        _ul_greedy_pair(c, a, i_prbg, sinr_first_db)
        _ul_write_allocation(c, a, i_prbg)

    return p, link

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

"""UL cell receiver.

For one cell in one slot:
  1. Scale UE channels by path loss + Tx power.
  2. Assemble the effective channel from the committed UE transmit precoder.
  3. MMSE-IRC → post-processing SINR per stream per subcarrier.
  4. Per UE: HARQ combine, EESM BLER, ACK/NACK, OLLA, TBS accumulation.
  5. Optional closed-loop power control (pc_mode == 2).
  6. At CSI-rate slots: regenerate UL feedback for each cell UE.
"""

from __future__ import annotations

import torch

from ..harq import NoHarq, harq_model_from_params
from ..harq.mac import step_uplink_harq
from ..harq.protocol import HarqModel
from ..phy.eesm import eesm_rx
from ..phy.mmse import mmse_irc
from ..phy.parameters import EesmTables, PhyParams
from ..shared.rng import draw_device
from ..sim_params import SimParams
from ..state import EMPTY_SLOT, LinkState
from .bler import _validate_bler
from .ce_error import apply_ce_error

__all__ = ["receiver_cell_ul"]


def _configured_phy(p: SimParams) -> PhyParams:
    assert p.phy is not None
    return p.phy


def _ul_scale_channels(
    H_mat: torch.Tensor,
    range_loss_ul: torch.Tensor,
    tx_powers: torch.Tensor,
    serving_cell: int,
    ues_cell: list[int],
) -> torch.Tensor:
    """Scale UE channels by path loss + Tx power (amplitude scale)."""
    cir_ue = torch.zeros_like(H_mat)  # (nb, num_ue_tx, total_sc, nu_cell)
    for j, ue in enumerate(ues_cell):
        amp = 10.0 ** (0.05 * (float(range_loss_ul[serving_cell, ue]) + float(tx_powers[ue])))
        cir_ue[:, :, :, j] = amp * H_mat[:, :, :, j]
    return cir_ue


def _ul_scheduled_positions(served: torch.Tensor) -> list[tuple[int, int]]:
    """Which UE positions in this allocation are scheduled?"""
    return [
        (pos, int(served[pos].item()))  # (layer slot, global UE id)
        for pos in range(served.shape[0])
        if int(served[pos].item()) != EMPTY_SLOT
    ]


def _ul_build_cov(
    p: SimParams, R_cov_cell: torch.Tensor, lo: int, hi: int, nb: int
) -> torch.Tensor:
    """Noise + interference covariance: (sc_slice, nb, nb)."""
    R_alloc = R_cov_cell[:, :, lo:hi].permute(2, 0, 1).clone()  # (sc_slice, nb, nb)
    noise_I = p.noise_floor_sc_ul * torch.eye(
        nb, dtype=p.runtime.complex_dtype, device=R_cov_cell.device
    )
    return R_alloc + noise_I.unsqueeze(0)


def _ul_gather_streams(
    link: LinkState,
    cir_ue: torch.Tensor,
    scheduled_pos: list[tuple[int, int]],
    ranks: list[int],
    ues_cell: list[int],
    serving_cell: int,
    i_prbg: int,
    lo: int,
    hi: int,
    sc_slice: int,
    nb: int,
    total_rank: int,
) -> torch.Tensor:
    """Assemble bfH: (sc_slice, nb, total_rank).

    The transmit precoder is the scheduler output committed for this slot.
    """
    bfH = torch.zeros(sc_slice, nb, total_rank, dtype=cir_ue.dtype, device=cir_ue.device)
    col = 0
    for idx, (pos, ue) in enumerate(scheduled_pos):
        rnk = max(ranks[idx], 1)
        if ue not in ues_cell:
            col += rnk
            continue
        j = ues_cell.index(ue)
        # (num_ue_tx, rnk, sched_sz) -> per-RE by repeating each PRB over its 12 SCs.
        V_prb = link.tx_precoder[serving_cell, :, :rnk, :, pos, i_prbg]
        V_re = V_prb.repeat_interleave(12, dim=-1)  # (num_ue_tx, rnk, sc_slice)
        H_ue = cir_ue[:, :, lo:hi, j]  # (nb, num_ue_tx, sc_slice)
        # bfH_ue = H_ue @ V_re per subcarrier: (sc_slice, nb, rnk)
        H_ue_batched = H_ue.permute(2, 0, 1)  # (sc_slice, nb, num_ue_tx)
        V_re_batched = V_re.permute(2, 0, 1)  # (sc_slice, num_ue_tx, rnk)
        bfH[:, :, col : col + rnk] = torch.bmm(H_ue_batched, V_re_batched.to(H_ue_batched.dtype))
        col += rnk
    return bfH


def _ul_apply_ce_error(p: SimParams, bfH: torch.Tensor, R_alloc: torch.Tensor) -> torch.Tensor:
    """Optional CE error model: perturb beamformed channel before MMSE-IRC."""
    if not (p.include_ce_error_model and p.nmse_vs_sinr is not None):
        return bfH

    # apply_ce_error expects (num_rx, num_streams, sc); bfH is (sc, num_rx, num_streams)
    return (
        apply_ce_error(
            bfH.permute(1, 2, 0),
            p.nmse_vs_sinr,
            R_alloc.permute(1, 2, 0),
        )
        .permute(2, 0, 1)
        .to(p.runtime.complex_dtype)
    )


def _ul_harq_combine(
    link: LinkState,
    serving_cell: int,
    i_prbg: int,
    pos: int,
    ue: int,
    mcs_idx: int,
    sinr_ue: torch.Tensor,
    harq_model: HarqModel,
    mcs_table: torch.Tensor,
) -> tuple[torch.Tensor, int, bool, int, float, int]:
    """HARQ PHY combining for one UL allocation."""
    process = int(link.schedule.served_processes[serving_cell, pos, i_prbg])
    mask_harq = process != EMPTY_SLOT
    n_attempts = 0
    stored_payload_bits = 0.0
    stored: torch.Tensor | None = None
    if mask_harq:
        rows = int(link.harq.sinr_rows[ue, process])
        cols = int(link.harq.sinr_cols[ue, process])
        stored = link.harq.sinr_buffer[ue, process, :rows, :cols]
        n_attempts = int(link.harq.num_attempts[ue, process])
        stored_payload_bits = float(link.harq.payload_bits[ue, process])
    sinr_ue_cc, mcs_eff, n_rx_tx = harq_model.combine(
        sinr_ue,
        stored,
        mcs_ue=mcs_idx,
        n_attempts=n_attempts,
        mcs_table=mcs_table,
        harq_retr=mask_harq,
    )
    return sinr_ue_cc, mcs_eff, mask_harq, n_attempts, stored_payload_bits, n_rx_tx


def _ul_olla_update(
    p: SimParams,
    link: LinkState,
    ue: int,
    nack: bool,
    mcs_idx: int,
    scheduled_pos: list[tuple[int, int]],
) -> None:
    """OLLA update (first transmission only)."""
    n_mu = len(scheduled_pos)
    index = min(n_mu - 1, link.olla_offsets.shape[1] - 1)
    olla = float(link.olla_offsets[ue, index])
    max_mcs = int(_configured_phy(p).mcs_table[:, 0].max())
    if nack:
        olla = max(olla * p.olla.step_dn, 10 ** (-0.1 * 6))
    elif mcs_idx < max_mcs:
        olla = min(olla * p.olla.step_up, 10 ** (0.1 * 6))
    link.olla_offsets[ue, index] = olla


def _ul_process_one_ue(
    p: SimParams,
    link: LinkState,
    post_sinr_lin: torch.Tensor,
    user_tbs: torch.Tensor,
    serving_cell: int,
    i_prbg: int,
    pos: int,
    ue: int,
    rnk: int,
    mcs_idx: int,
    sinr_ue: torch.Tensor,
    scheduled_pos: list[tuple[int, int]],
    max_retx: int,
    phy: EesmTables,
    harq_model: HarqModel,
    generator: torch.Generator | None,
    slot: int,
) -> None:
    """One scheduled UE: HARQ combine, EESM, ACK/NACK, OLLA, HARQ, TBS."""
    sinr_ue_cc, mcs_eff, mask_harq, n_attempts, stored_payload_bits, n_rx_tx = _ul_harq_combine(
        link,
        serving_cell,
        i_prbg,
        pos,
        ue,
        mcs_idx,
        sinr_ue,
        harq_model,
        _configured_phy(p).mcs_table,
    )

    # Keep post-processing SINR linear for feedback and link adaptation.
    post_sinr_lin[i_prbg, ue] = sinr_ue_cc.mean()

    # EESM BLER for this UE's MCS.
    # sinr input: (num_samples, numStreams) linear — subcarriers x layers
    # sinr_ue_cc is (N_sc, rnk); pass as-is so num_streams = rnk
    sinr_in = sinr_ue_cc.to(torch.float32)  # (N_sc, rnk)
    bler = float(eesm_rx(sinr_in, phy, n_rx_tx, mcs_eff, 1))
    process = int(link.schedule.served_processes[serving_cell, pos, i_prbg]) if mask_harq else None
    _validate_bler(bler, ue=ue, process=process, slot=slot)

    # ACK/NACK coin toss.
    coin = torch.rand(
        1,
        generator=generator,
        dtype=p.runtime.real_dtype,
        device=draw_device(generator),
    ).item()
    nack = coin < bler

    link.harq.ack_nack[ue, 0, i_prbg] = not nack
    link.harq.ack_nack[ue, 1, i_prbg] = False

    # TBS accumulation.
    tbs_val = float(link.schedule.tbs[serving_cell, 0, pos, i_prbg].item())

    # OLLA update (first transmission only).
    if not mask_harq:
        _ul_olla_update(p, link, ue, nack, mcs_idx, scheduled_pos)

    # HARQ state update.
    user_tbs[ue] += step_uplink_harq(
        link.harq,
        ue=ue,
        process=process,
        allocation=i_prbg,
        slot=slot,
        rank=rnk,
        mcs=mcs_idx,
        nack=nack,
        n_attempts=n_attempts,
        coded_tbs=tbs_val if process is None else float(link.harq.coded_tbs[ue, process]),
        payload_bits=tbs_val if process is None else stored_payload_bits,
        sinr=sinr_ue_cc,
        max_retrans=max_retx,
    )


def _ul_process_allocation(
    p: SimParams,
    link: LinkState,
    cir_ue: torch.Tensor,
    post_sinr_lin: torch.Tensor,
    user_tbs: torch.Tensor,
    serving_cell: int,
    ues_cell: list[int],
    R_cov_cell: torch.Tensor,
    i_prbg: int,
    sched_sz: int,
    nb: int,
    max_retx: int,
    phy: EesmTables,
    harq_model: HarqModel,
    generator: torch.Generator | None,
    slot: int,
) -> None:
    """Run reception for a single scheduler allocation (one PRB group)."""
    lo = i_prbg * sched_sz * 12
    hi = lo + sched_sz * 12
    sc_slice = hi - lo  # = sched_sz * 12

    served = link.schedule.served_ues[serving_cell, :, i_prbg]  # (mu,)
    scheduled_pos = _ul_scheduled_positions(served)
    if not scheduled_pos:
        return

    R_alloc = _ul_build_cov(p, R_cov_cell, lo, hi, nb)

    # Collect ranks for this allocation.
    ranks = [
        int(link.schedule.rank[serving_cell, 0, pos, i_prbg].item()) for pos, _ in scheduled_pos
    ]
    total_rank = sum(max(r, 1) for r in ranks)

    bfH = _ul_gather_streams(
        link,
        cir_ue,
        scheduled_pos,
        ranks,
        ues_cell,
        serving_cell,
        i_prbg,
        lo,
        hi,
        sc_slice,
        nb,
        total_rank,
    )
    bfH = _ul_apply_ce_error(p, bfH, R_alloc)

    # MMSE-IRC: (sc_slice, total_rank) real linear SINR
    sinr_out = mmse_irc(bfH, R_alloc)

    # Per-UE processing.
    col = 0
    for idx, (pos, ue) in enumerate(scheduled_pos):
        rnk = max(ranks[idx], 1)
        mcs_idx = int(link.schedule.mcs[serving_cell, 0, pos, i_prbg].item())
        if mcs_idx < 0:
            col += rnk
            continue

        sinr_ue = sinr_out[:, col : col + rnk]  # (sc_slice, rnk)
        col += rnk

        _ul_process_one_ue(
            p,
            link,
            post_sinr_lin,
            user_tbs,
            serving_cell,
            i_prbg,
            pos,
            ue,
            rnk,
            mcs_idx,
            sinr_ue,
            scheduled_pos,
            max_retx,
            phy,
            harq_model,
            generator,
            slot,
        )


CLPC_RX_SINR_CEILING_DB = 30.0
"""Rx-SINR above which a closed-loop power-controlled UE backs off, in dB."""


def _ul_apply_clpc(
    p: SimParams, post_sinr_lin: torch.Tensor, tx_powers: torch.Tensor, ues_cell: list[int]
) -> None:
    """Adjust UE transmit power from receive SINR when ``pc_mode == 2``."""
    if p.pc_mode != 2:
        return
    for ue in ues_cell:
        vals = post_sinr_lin[:, ue]
        valid = vals[~vals.isnan()]
        if valid.numel() == 0:
            continue
        rx_sinr_db = 10.0 * float(valid.mean().log10())
        delta_adj = 0.0
        if rx_sinr_db < p.target_sinr:
            delta_adj = 1.0
        elif rx_sinr_db > p.target_sinr and rx_sinr_db > CLPC_RX_SINR_CEILING_DB:
            delta_adj = -1.0
        tx_powers[ue] = min(p.max_power_ul, float(tx_powers[ue]) + delta_adj)


def _ul_fb_cov(p: SimParams, R_cov_cell: torch.Tensor, na: int, sched_sz: int) -> torch.Tensor:
    """Per-allocation scalar covariance for next UL feedback call."""
    r_cov_ue_fb = torch.zeros(na, dtype=p.runtime.real_dtype, device=R_cov_cell.device)
    for i_prbg in range(na):
        lo = i_prbg * sched_sz * 12
        hi = lo + sched_sz * 12
        diag_mean = R_cov_cell[:, :, lo:hi].diagonal(dim1=0, dim2=1).real.mean()
        r_cov_ue_fb[i_prbg] = float(diag_mean) + p.noise_floor_sc_ul
    return r_cov_ue_fb


def receiver_cell_ul(
    p: SimParams,
    link: LinkState,
    *,
    user_tbs: torch.Tensor,
    slot: int,
    serving_cell: int,
    range_loss_ul: torch.Tensor,
    H_mat: torch.Tensor,
    ues_cell: list[int],
    R_cov_cell: torch.Tensor,
    tx_powers: torch.Tensor,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run UL reception for one cell in one slot.

    Args:
        p: simulation parameters.
        link: uplink state, mutated in place.
        slot: zero-based wall-clock slot of this transmission.
        user_tbs: ``(num_ues,)`` cumulative TBS [bits] (mutated in-place).
        serving_cell: 0-based cell index.
        range_loss_ul: ``(num_cells, num_ues)`` path loss [dB].
        H_mat: ``(num_bs_rx, num_ue_tx, total_sc, len(ues_cell))`` channel.
        ues_cell: 0-based UE indices served by this cell.
        R_cov_cell: ``(num_bs_rx, num_bs_rx, total_sc)`` inter-cell covariance.
        tx_powers: ``(num_ues,)`` UE Tx power [dBm] (mutated for CLPC).
        generator: optional RNG for coin toss.

    Returns:
        ``(user_tbs, tx_powers, r_cov_ue_fb, post_sinr_lin)`` where
        ``r_cov_ue_fb`` is ``(num_alloc,)`` per-allocation scalar covariance and
        ``post_sinr_lin`` is ``(num_alloc, num_ues)`` mean SINR [**linear**], NaN
        where the UE was not scheduled.

    Raises:
        FloatingPointError: A scheduled UE's BLER is nonfinite or outside
            ``[0, 1]``, before drawing or recording that UE's decoding outcome.
    """
    na = p.num_prbgs
    sched_sz = p.sched_alloc_size
    nb = p.num_tx  # BS Rx antennas
    harq_model = harq_model_from_params(p.harq)
    max_retx = 0 if isinstance(harq_model, NoHarq) else p.harq.max_harq_retransmission
    phy = _configured_phy(p).eesm_tables

    # Scale UE channels by path loss + Tx power (amplitude scale).
    cir_ue = _ul_scale_channels(H_mat, range_loss_ul, tx_powers, serving_cell, ues_cell)

    post_sinr_lin = torch.full(
        (na, p.num_ues), float("nan"), dtype=p.runtime.real_dtype, device=H_mat.device
    )

    for i_prbg in range(na):
        _ul_process_allocation(
            p,
            link,
            cir_ue,
            post_sinr_lin,
            user_tbs,
            serving_cell,
            ues_cell,
            R_cov_cell,
            i_prbg,
            sched_sz,
            nb,
            max_retx,
            phy,
            harq_model,
            generator,
            slot,
        )

    # Closed-loop power control (pc_mode == 2).
    _ul_apply_clpc(p, post_sinr_lin, tx_powers, ues_cell)

    # Per-allocation scalar covariance for next UL feedback call.
    r_cov_ue_fb = _ul_fb_cov(p, R_cov_cell, na, sched_sz)

    return user_tbs, tx_powers, r_cov_ue_fb, post_sinr_lin

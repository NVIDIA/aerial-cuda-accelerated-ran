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

"""Channel State Information Reference Signal (CSI-RS) feedback.

Selects Type-I codebook precoders and reports per-stream SINR for each
scheduler allocation. Warmup chooses a rank; periodic reports reuse it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from ..phy.mmse import mmse_irc
from ..shared.math import argmax_first_dim, hermitian_outer
from .codebook import flatten_for_search
from .process import CsiFeedbackReport, CsiSource, FeedbackProcess
from .srs import _generate_dl_feedback

if TYPE_CHECKING:
    from ..sim_params import SimParams

__all__ = ["generate_user_feedback_prbg", "warmup_feedback"]

_RANK_TWO_SELECTION_THRESHOLD = 1.5


@dataclass(frozen=True)
class _DlFeedbackWork:
    """Preallocated output tensors and dimensions for one DL feedback report."""

    reported_precoder: torch.Tensor  # Precoder output by allocation and candidate rank.
    reported_sinr: torch.Tensor  # Per-layer linear-SINR output.
    eye: torch.Tensor  # Receive-space identity for scalar covariance.
    sinr_gap: float  # Linear CQI calibration divisor.
    n_alloc: int  # Scheduler allocations in the report.
    nsub: int  # Frequency samples per allocation.
    max_rank: int  # Highest rank evaluated for the feedback process.


def _beam_rank1(cir_allocs: torch.Tensor, wc1: torch.Tensor) -> torch.Tensor:
    """Select rank-1 precoders by average beamformed power."""
    h_ch = cir_allocs @ wc1  # (A, frequency, numRx, ncols)
    powers = h_ch.abs().square().mean(dim=1).sum(dim=1)  # (A, ncols)
    maxi = argmax_first_dim(powers, dim=-1)  # (A,)
    return wc1[:, maxi].transpose(0, 1).unsqueeze(-1)  # (A, numTx, 1)


def _beam_rank2(cir_allocs: torch.Tensor, wc2: torch.Tensor) -> torch.Tensor:
    """Select rank-2 precoders by average beamformed power."""
    prod = torch.einsum("asnt,tlc->asnlc", cir_allocs, wc2)  # (A, frequency, numRx, 2, ncols)
    pow_tmp = prod.abs().square().mean(dim=1).sum(dim=(1, 2))  # (A, ncols)
    maxi = argmax_first_dim(pow_tmp, dim=-1)  # (A,)
    return wc2[:, :, maxi].permute(2, 0, 1)  # (A, numTx, 2)


def _build_interference_cov(
    p: SimParams,
    range_loss_ue: torch.Tensor,
    h_mat_fd_ue: torch.Tensor,
    serving: int,
    n_axis: int,
    num_cells: int,
    num_rx: int,
    eye: torch.Tensor,
) -> torch.Tensor:
    """Build non-serving-cell covariance with isotropic unit-total-power transmission."""
    r_cov_full = torch.zeros(
        n_axis, num_rx, num_rx, dtype=p.runtime.complex_dtype, device=p.runtime.device
    )
    for ic in range(num_cells):
        if ic == serving:  # setdiff(1:numCells, serving)
            continue
        tmp_i = (10.0 ** (0.05 * range_loss_ue[ic])).to(p.runtime.complex_dtype) * h_mat_fd_ue[ic]
        r_cov_full = r_cov_full + hermitian_outer(tmp_i) / h_mat_fd_ue.shape[-1]
    return r_cov_full + p.noise_floor_sc * eye


def _csirs_warmup_select(
    cir_allocs: torch.Tensor,
    r_alloc: torch.Tensor,
    wc1: torch.Tensor,
    wc2: torch.Tensor,
    sinr_gap: float,
    mmse_irc: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    max_rank: int = 2,
) -> tuple[int, torch.Tensor, torch.Tensor]:
    """Choose the warmup CSI-RS rank and return its precoder and SINR."""
    if max_rank not in (1, 2):
        raise NotImplementedError(f"max_rank={max_rank}: only rank-1/2 codebooks exist.")
    ww1 = _beam_rank1(cir_allocs, wc1)  # (A, numTx, 1)
    sinr1 = mmse_irc(cir_allocs @ ww1.unsqueeze(1), r_alloc)  # (A, nsub, 1)
    rnk_sel, ww_sel, sinr_sel = 1, ww1, sinr1
    if max_rank == 2:
        ww2 = _beam_rank2(cir_allocs, wc2)  # (A, numTx, 2)
        sinr2 = mmse_irc(cir_allocs @ ww2.unsqueeze(1), r_alloc)  # (A, nsub, 2)
        check1 = sinr1.mean(dim=1).sum(dim=-1)  # (A,) sum over streams
        check2 = sinr2.mean(dim=1).sum(dim=-1)  # (A,)
        rnk_per_alloc = torch.where(check1 >= check2, 1.0, 2.0)
        if float(rnk_per_alloc.mean()) > _RANK_TWO_SELECTION_THRESHOLD:
            rnk_sel, ww_sel, sinr_sel = 2, ww2, sinr2
    return rnk_sel, ww_sel, (sinr_sel / sinr_gap).mean(dim=1)  # (A, rnk_sel)


def _csirs_periodic_select(
    cir_allocs: torch.Tensor,
    r_cov_ue: torch.Tensor,
    eye: torch.Tensor,
    wc1: torch.Tensor,
    wc2: torch.Tensor,
    sinr_gap: float,
    mmse_irc: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    previous_rank: int = 1,
    max_rank: int = 2,
) -> tuple[int, torch.Tensor, torch.Tensor]:
    """Refresh CSI-RS precoders and SINR at the warmup-selected rank."""
    rnk_sel = previous_rank
    if rnk_sel < 1 or rnk_sel > max_rank:
        raise ValueError(f"reported rank must be in [1, {max_rank}]")
    r_cov_ue = r_cov_ue.to(cir_allocs.dtype)
    r_alloc = (r_cov_ue[:, None, None] * eye).unsqueeze(1)  # (A, 1, numRx, numRx)
    ww_all = _beam_rank1(cir_allocs, wc1) if rnk_sel == 1 else _beam_rank2(cir_allocs, wc2)
    sinr_all = (mmse_irc(cir_allocs @ ww_all.unsqueeze(1), r_alloc) / sinr_gap).mean(dim=1)
    return rnk_sel, ww_all, sinr_all


def _pool_wideband_cqi(sinr_all: torch.Tensor) -> torch.Tensor:
    """Collapse ``(allocation, layer)`` linear SINR to the one CQI a UE reports.

    Arithmetic mean across frequency, then geometric mean across layers; the order
    does not commute. Returns the input shape with the pooled value in every
    position, so the layer axis goes flat with the frequency axis — one CQI for a
    two-layer codeword is one number, and recovering the per-layer split is the
    scheduler's job from the singular values it has.
    """
    per_layer = sinr_all.mean(dim=0)  # (layer,) arithmetic across frequency
    pooled = per_layer.prod().pow(1.0 / per_layer.shape[0])  # geometric across layers
    return pooled.expand_as(sinr_all)


def _resolve_dl_process(
    p: SimParams,
    process: FeedbackProcess | None,
) -> tuple[CsiSource, int]:
    """Resolve an explicit process or the legacy unambiguous default."""
    if process is not None:
        if process.source not in ("csirs", "srs", "perfect"):
            raise ValueError(f"unsupported CSI source {process.source!r}")
        return process.source, process.max_rank

    processes = getattr(p, "feedback_processes", ())
    configured = {process.source for process in processes}
    if len(configured) == 1:
        return configured.pop(), p.max_ue_rank
    source = "srs" if p.srs_or_csirs_based_dl_bf == 1 else "csirs"
    return source, p.max_ue_rank


def generate_user_feedback_prbg(
    warmup_switch: int,
    p: SimParams,
    range_loss_ue: torch.Tensor,
    h_mat_fd_ue: torch.Tensor,
    r_cov_ue: torch.Tensor | None,
    serving_cell: int,
    *,
    slot: int = -1,
    process: FeedbackProcess | None = None,
    previous_rank: int = 1,
    generator: torch.Generator | None = None,
) -> CsiFeedbackReport:
    """Generate a per-allocation CSI feedback report for one UE.

    Args:
        warmup_switch: ``1`` rank-decision (attach) / ``0`` periodic (receiver).
        p: simulation parameters (reads codebook, subcarrier indices, noise floor).
        range_loss_ue: ``(numCells,)`` per-cell range loss (dB).
        h_mat_fd_ue: ``(numCells, sizeFFT, numRx, numTx)`` complex channel.
        r_cov_ue: ``(numSchedulerAllocations,)`` per-allocation noise+interf power
            (regular mode); unused / ``None`` in warmup mode.
        serving_cell: 0-based serving-cell index.
        slot: Slot index recorded on the passive report.
        process: Resolved CSI source and source-local rank limit. An unambiguous
            source is inferred when omitted.
        previous_rank: Rank retained by this source for a periodic CSI-RS report.
        generator: RNG reserved for stochastic feedback models.

    Returns:
        A source-local snapshot of the generated CSI.
    """
    report_source, selected_max_rank = _resolve_dl_process(p, process)
    if selected_max_rank not in (1, 2):
        raise NotImplementedError("only rank-1 and rank-2 feedback are supported")

    sinr_gap = 10.0 ** (0.1 * p.sinr_gap_cqi_db)
    num_cells = p.num_cells
    num_rx = p.num_rx
    size_fft = p.size_fft
    n_alloc = p.num_prbgs
    reported_precoder = torch.zeros(
        getattr(p, "num_antenna_ports_report", h_mat_fd_ue.shape[-1]),
        p.max_ue_rank,
        n_alloc,
        p.max_ue_rank,
        dtype=p.runtime.complex_dtype,
        device=h_mat_fd_ue.device,
    )
    reported_sinr = torch.zeros(
        p.max_ue_rank,
        n_alloc,
        p.max_ue_rank,
        dtype=p.runtime.real_dtype,
        device=h_mat_fd_ue.device,
    )
    granularity = getattr(p, "freq_granularity", "subcarrier")
    # Subcarrier channels use the FFT grid; PRB/PRBG channels are already sliced.
    nsub = getattr(p, "freq_samples_per_prbg", p.scheduler_allocation_size_rbs * 12)
    n_axis = size_fft if granularity == "subcarrier" else int(p.n_freq)
    freq_index = p.subcarrier_inds if granularity == "subcarrier" else slice(None)

    serving = int(serving_cell)
    range_loss_ue = range_loss_ue.to(p.runtime.real_dtype)
    eye = torch.eye(num_rx, dtype=p.runtime.complex_dtype, device=p.runtime.device)
    work = _DlFeedbackWork(
        reported_precoder,
        reported_sinr,
        eye,
        sinr_gap,
        n_alloc,
        nsub,
        selected_max_rank,
    )

    serv_ch = h_mat_fd_ue[serving]  # (sizeFFT, numRx, numTx)
    scale = (10.0 ** (0.05 * range_loss_ue[serving])).to(p.runtime.complex_dtype)

    # Warmup derives interference covariance from the full channel grid.
    r_cov_full: torch.Tensor | None = None
    if warmup_switch:
        r_cov_full = _build_interference_cov(
            p, range_loss_ue, h_mat_fd_ue, serving, n_axis, num_cells, num_rx, eye
        )

    if report_source in {"srs", "perfect"}:
        channel_estimate = _generate_dl_feedback(
            warmup_switch,
            p,
            work,
            serv_ch,
            scale,
            r_cov_full,
            r_cov_ue,
        )
        reported_rank = (
            torch.tensor(selected_max_rank, dtype=p.runtime.real_dtype, device=serv_ch.device)
            if report_source == "perfect"
            else torch.full(
                (n_alloc,), selected_max_rank, dtype=p.runtime.real_dtype, device=serv_ch.device
            )
        )
        return CsiFeedbackReport(
            source=report_source,
            measured_direction="dl",
            updated_slot=slot,
            channel_estimate=channel_estimate,
            reported_precoder=reported_precoder,
            reported_rank=reported_rank,
            reported_sinr=reported_sinr,
        )

    # Codebook-only, since no other source reports a CQI.
    cqi_granularity = process.cqi_granularity if process is not None else "per_allocation"

    cb = p.codebooks
    assert cb is not None
    wc1 = flatten_for_search(cb.rank1, 1)  # (numTx, ncols1)
    wc2 = flatten_for_search(cb.rank2, 2)  # (numTx, 2, ncols2)
    # Search all allocations in one batch.
    cir_allocs = scale * serv_ch[freq_index].reshape(n_alloc, nsub, num_rx, -1)

    if warmup_switch:
        assert r_cov_full is not None
        r_alloc = r_cov_full[freq_index].reshape(n_alloc, nsub, num_rx, num_rx)
        rnk_sel, ww_all, sinr_all = _csirs_warmup_select(
            cir_allocs, r_alloc, wc1, wc2, sinr_gap, mmse_irc, selected_max_rank
        )
    else:
        assert r_cov_ue is not None
        rnk_sel, ww_all, sinr_all = _csirs_periodic_select(
            cir_allocs,
            r_cov_ue,
            eye,
            wc1,
            wc2,
            sinr_gap,
            mmse_irc,
            previous_rank,
            selected_max_rank,
        )

    # The rank decision above reads per-allocation SINR because the UE measures
    # per subband; only what it reports back collapses.
    if cqi_granularity == "wideband":
        sinr_all = _pool_wideband_cqi(sinr_all)

    reported_precoder[:, 0:rnk_sel, :, rnk_sel - 1] = ww_all.permute(1, 2, 0)
    reported_sinr[0:rnk_sel, :, rnk_sel - 1] = sinr_all.transpose(0, 1)
    return CsiFeedbackReport(
        source=report_source,
        measured_direction="dl",
        updated_slot=slot,
        channel_estimate=cir_allocs,
        reported_precoder=reported_precoder,
        reported_rank=torch.tensor(rnk_sel, dtype=p.runtime.real_dtype, device=serv_ch.device),
        reported_sinr=reported_sinr,
    )


def warmup_feedback(
    p: SimParams,
    range_loss_ue: torch.Tensor,
    h_mat_fd_ue: torch.Tensor,
    serving_cell: int,
    *,
    slot: int = -1,
    process: FeedbackProcess | None = None,
    generator: torch.Generator | None = None,
) -> CsiFeedbackReport:
    """Generate the initial CSI report used before the first schedule."""
    return generate_user_feedback_prbg(
        1,
        p,
        range_loss_ue,
        h_mat_fd_ue,
        None,
        serving_cell,
        slot=slot,
        process=process,
        generator=generator,
    )

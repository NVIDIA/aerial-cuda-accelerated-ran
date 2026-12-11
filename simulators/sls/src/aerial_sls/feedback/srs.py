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

"""Sounding Reference Signal (SRS) feedback.

Builds SVD-based beamformers from an SRS channel estimate and selects the rank
that maximizes transport-block size. Supports uplink and reciprocal downlink.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from ..link_adaptation import ILLA
from ..phy.mmse import mmse_irc
from .process import CsiFeedbackReport, CsiSource

if TYPE_CHECKING:
    from ..phy.parameters import PhyParams
    from ..sim_params import SimParams
    from .csirs import _DlFeedbackWork

__all__ = ["generate_user_feedback_ul", "generate_user_feedback_ul_batched"]

_DEFAULT_WORKSPACE_BYTES = 256 << 20
_EIGENSOLVER_WORKSPACE_BYTES_PER_UE = 134 << 20


def _generate_dl_feedback(
    warmup_switch: int,
    p: SimParams,
    work: _DlFeedbackWork,
    serv_ch: torch.Tensor,
    scale: torch.Tensor,
    r_cov_full: torch.Tensor | None,
    r_cov_ue: torch.Tensor | None,
) -> torch.Tensor:
    """Generate SVD-based downlink precoder feedback.

    Each allocation reports one wideband precoder: the leading eigenvectors of
    its frequency-averaged ``H^H H``, which are orthonormal and unaffected by a
    common phase on any frequency sample, such as a propagation-delay ramp.
    """
    channel_estimate = torch.empty(
        (work.n_alloc, work.nsub, p.num_rx, serv_ch.shape[-1]),
        dtype=p.runtime.complex_dtype,
        device=serv_ch.device,
    )
    if not warmup_switch:
        assert r_cov_ue is not None
        r_cov_ue = r_cov_ue.to(p.runtime.real_dtype)
    for allocation in range(work.n_alloc):
        sub = slice(allocation * work.nsub, (allocation + 1) * work.nsub)
        # PRB/PRBG channels contain only occupied-band samples, without FFT guard bins.
        if getattr(p, "freq_granularity", "subcarrier") == "subcarrier":
            sub = p.subcarrier_inds[sub]
        channel = scale * serv_ch[sub]
        channel_estimate[allocation] = channel
        if warmup_switch:
            assert r_cov_full is not None
            covariance = r_cov_full[sub]
        else:
            assert r_cov_ue is not None
            covariance = r_cov_ue[allocation].to(p.runtime.complex_dtype) * work.eye
        # Stacking the samples sums their H^H H, so no per-sample phase can cancel the beam.
        stacked_channel = channel.reshape(-1, channel.shape[-1])
        # Common amplitude scaling preserves the beams and keeps the solve well scaled.
        normalized_channel = _normalize_channel_amplitude(stacked_channel)
        vectors = _right_singular_vectors(normalized_channel)
        for rank in range(1, work.max_rank + 1):
            precoder = vectors[:, :rank]
            sinr = (mmse_irc(channel @ precoder, covariance) / work.sinr_gap).mean(dim=0)
            work.reported_precoder[:, :rank, allocation, rank - 1] = precoder
            work.reported_sinr[:rank, allocation, rank - 1] = sinr
    return channel_estimate


def _score_rank(
    H_paged: torch.Tensor,
    V_paged: torch.Tensor,
    rnk: int,
    R_prb: torch.Tensor,
    phy: PhyParams,
    target_bler: float,
) -> tuple[float, torch.Tensor]:
    """Score a rank after splitting fixed UE transmit power across its layers."""
    V_scored = (1.0 / math.sqrt(rnk)) * V_paged[:, :, :rnk]
    sinr = mmse_irc(torch.bmm(H_paged, V_scored), R_prb)  # (sched_sz, rnk) linear
    _, tbs = ILLA.pooled_sinr_to_mcs_to_tbs(sinr, rnk, phy, target_bler=target_bler)
    return tbs, sinr


@dataclass(frozen=True)
class _UlReportBuffers:
    """Zeroed per-UE SRS report buffers.

    All but ``rank`` are laid out ``(port, layer, PRB in the allocation,
    allocation)``. They split by meaning, which is what decides how far each is
    filled. ``sinr`` records the **rank decision**, so it stays zero past
    ``rank``: it is measured per rank candidate and nothing derives it.
    ``singular_values``, ``vectors`` and ``channel`` describe the **channel**,
    so they are filled for every layer up to ``max_ue_rank`` — a rank-1 UE
    still reports its second beam, which is what lets a later consumer pick a
    rank this report did not choose.

    There is no masked precoder or effective-channel buffer, because each would
    be one of these zeroed past ``rank``. `SchedulerReport.from_report` carries
    these straight through, so the sounding is stored once rather than as a
    prefix duplicated inside a second pair.
    """

    rank: torch.Tensor
    singular_values: torch.Tensor
    sinr: torch.Tensor
    vectors: torch.Tensor
    channel: torch.Tensor


def _ul_report_buffers(
    p: SimParams,
    num_bs_rx: int,
    num_ue_tx: int,
    sched_sz: int,
    na: int,
    device: torch.device,
) -> _UlReportBuffers:
    """Allocate the per-UE SRS report buffers."""
    layers = (p.max_ue_rank, sched_sz, na)
    return _UlReportBuffers(
        rank=torch.zeros(na, dtype=p.runtime.real_dtype, device=device),
        singular_values=torch.zeros(layers, dtype=p.runtime.real_dtype, device=device),
        sinr=torch.zeros(layers, dtype=p.runtime.real_dtype, device=device),
        vectors=torch.zeros(num_ue_tx, *layers, dtype=p.runtime.complex_dtype, device=device),
        channel=torch.zeros(num_bs_rx, *layers, dtype=p.runtime.complex_dtype, device=device),
    )


def generate_user_feedback_ul(
    p: SimParams,
    range_loss: float,
    H_fd: torch.Tensor,
    r_cov: torch.Tensor,
    serving_cell: int,
    locked_rank: torch.Tensor | None = None,
    *,
    slot: int = -1,
    source: CsiSource = "srs",
    max_rank: int | None = None,
) -> CsiFeedbackReport:
    """Compute an uplink SRS feedback report for one UE.

    Args:
        p: simulation parameters.
        range_loss: path+power amplitude scale [dB] applied to ``H_fd``.
        H_fd: ``(num_bs_rx, num_ue_tx, total_subcarriers)`` complex channel.
        r_cov: ``(num_alloc,)`` per-allocation scalar noise+interference covariance.
        serving_cell: 0-based serving cell index.
        locked_rank: optional ``(num_alloc,)`` rank to pin per allocation; a
            non-zero entry skips the rank search for that allocation and reports
            that rank. Zero (or ``None``) selects freely.
        slot: Slot index recorded on the passive report.
        source: ``"srs"`` or exact-channel ``"perfect"`` report source.
        max_rank: Source-local rank limit; defaults to ``p.max_ue_rank``.
    """
    if source not in {"srs", "perfect"}:
        raise ValueError(f"unsupported uplink SRS source {source!r}")
    na = p.num_prbgs
    sched_sz = p.sched_alloc_size
    num_bs_rx = p.num_tx  # BS Rx antennas (many)
    num_ue_tx = p.num_rx  # UE Tx antennas (few)
    max_rank = p.max_ue_rank if max_rank is None else max_rank
    if max_rank < 1 or max_rank > p.max_ue_rank:
        raise ValueError(f"max_rank must be in [1, {p.max_ue_rank}]")
    phy = p.phy
    assert phy is not None
    target_bler = p.target_bler_pdsch
    channel_estimate = torch.empty(
        (na, sched_sz, num_bs_rx, num_ue_tx),
        dtype=p.runtime.complex_dtype,
        device=H_fd.device,
    )
    buf = _ul_report_buffers(p, num_bs_rx, num_ue_tx, sched_sz, na, H_fd.device)

    scale = 10.0 ** (0.05 * range_loss)

    for i_prbg in range(na):
        lo = i_prbg * sched_sz * 12
        hi = lo + sched_sz * 12
        H_slice = scale * H_fd[:, :, lo:hi]  # (num_bs_rx, num_ue_tx, sched_sz*12)

        # Average resource elements into one channel sample per PRB.
        H_alloc = H_slice.reshape(num_bs_rx, num_ue_tx, sched_sz, 12).mean(dim=-1)

        H_paged = H_alloc.permute(2, 0, 1)  # (sched_sz, num_bs_rx, num_ue_tx)
        channel_estimate[i_prbg] = H_paged
        _, S_paged, Vh = torch.linalg.svd(H_paged, full_matrices=False)
        V_paged = Vh.mH  # (sched_sz, num_ue_tx, min(num_bs_rx, num_ue_tx))
        stored = min(p.max_ue_rank, S_paged.shape[-1])
        buf.singular_values[:stored, :, i_prbg] = S_paged[:, :stored].mT.to(p.runtime.real_dtype)
        # Every layer, not just the reported rank. `bmm` rather than scaling the
        # left singular vectors by S, so no layer is divided by a value the
        # caller may never use.
        buf.vectors[:, :stored, :, i_prbg] = V_paged[:, :, :stored].permute(1, 2, 0)
        buf.channel[:, :stored, :, i_prbg] = torch.bmm(H_paged, V_paged[:, :, :stored]).permute(
            1, 2, 0
        )

        noise_val = float(r_cov[i_prbg])
        eye = (
            torch.eye(num_bs_rx, dtype=p.runtime.real_dtype, device=H_fd.device)
            .unsqueeze(0)
            .expand(sched_sz, -1, -1)
        )
        R_prb = (noise_val * eye).to(p.runtime.complex_dtype)

        best_tbs = -1.0
        best_rank = 1
        best_sinr = None

        pinned = 0 if locked_rank is None else int(locked_rank[i_prbg])
        candidates = (min(pinned, max_rank),) if pinned else range(1, max_rank + 1)
        for rnk in candidates:
            tbs_val, sinr_val = _score_rank(H_paged, V_paged, rnk, R_prb, phy, target_bler)
            if tbs_val > best_tbs:
                best_tbs = tbs_val
                best_rank = rnk
                best_sinr = sinr_val  # post power-split, the rank that won

        # Only the decision and its SINR: the beams the winning rank would have
        # reported are `buf.vectors`/`buf.channel` up to `best_rank`.
        assert best_sinr is not None
        buf.rank[i_prbg] = best_rank
        buf.sinr[:best_rank, :, i_prbg] = best_sinr.mT.to(p.runtime.real_dtype)

    return CsiFeedbackReport(
        source=source,
        measured_direction="ul",
        updated_slot=slot,
        channel_estimate=channel_estimate,
        reported_rank=buf.rank,
        reported_sinr=buf.sinr,
        singular_values=buf.singular_values,
        singular_vectors=buf.vectors,
        singular_channel=buf.channel,
    )


def _mmse_scalar_covariance(h: torch.Tensor, covariance: torch.Tensor) -> torch.Tensor:
    """Return MMSE SINR for a batched channel and scalar covariance."""
    solve_dtype = torch.complex128 if h.dtype == torch.complex64 else h.dtype
    h_solve = h.to(solve_dtype)
    denominator = covariance.to(h_solve.real.dtype)[(...,) + (None,) * 3]
    gram = h_solve.mH @ h_solve / denominator
    eye = torch.eye(h.shape[-1], dtype=gram.dtype, device=gram.device)
    inverse = torch.linalg.inv(gram + eye)
    sinr = 1.0 / inverse.diagonal(dim1=-2, dim2=-1).real - 1.0
    return sinr.to(torch.float32 if h.dtype == torch.complex64 else torch.float64)


def _singular_values_and_vectors(h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Singular values and right singular vectors, both in descending order.

    Via the Gram matrix, so the values are the **square roots** of eigenvalues:
    ``eigh`` returns those ascending, hence the shared ``flip``. Squaring costs
    precision on the small values relative to an SVD of ``h`` — acceptable
    because the consumer wants the ratio of the leading ones. The clamp absorbs
    the tiny negative eigenvalues a rank-deficient Gram can produce.
    """
    eigenvalues, vectors = torch.linalg.eigh(h.mH @ h)
    return eigenvalues.clamp_min(0).sqrt().flip(-1), vectors.flip(-1)


def _normalize_channel_amplitude(h: torch.Tensor) -> torch.Tensor:
    """Normalize the last two axes by one common amplitude, preserving zero matrices."""
    scale = h.abs().amax(dim=(-2, -1), keepdim=True)
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    return h / scale


def _right_singular_vectors(h: torch.Tensor) -> torch.Tensor:
    """Return right singular vectors in descending singular-value order."""
    return _singular_values_and_vectors(h)[1]


def _bytes_per_ue(p: SimParams, dtype: torch.dtype) -> int:
    """Estimate batched feedback workspace for one UE."""
    complex_bytes = dtype.itemsize
    real_bytes = complex_bytes // 2
    pages = p.num_prbgs * p.sched_alloc_size * p.num_tx * p.num_rx
    vectors = p.num_prbgs * p.sched_alloc_size * p.num_rx * p.num_rx
    effective = p.num_prbgs * p.sched_alloc_size * p.num_tx * p.max_ue_rank
    scores = p.num_prbgs * p.max_ue_rank
    # Singular values, stored SINR, and the retained per-rank SINR candidates.
    layers = p.num_prbgs * p.sched_alloc_size * p.max_ue_rank
    # The retained factors: one buffer at each port count. No masked pair beside
    # them — the scheduler view carries these, so it is never a chunk buffer.
    precoders = p.num_prbgs * p.sched_alloc_size * p.num_rx * p.max_ue_rank
    visible = (
        complex_bytes * (3 * pages + 2 * vectors + 3 * effective + precoders)
        + real_bytes * 4 * scores
        + real_bytes * (2 + p.max_ue_rank) * layers
    )
    return visible + _EIGENSOLVER_WORKSPACE_BYTES_PER_UE


def _chunk_size(
    p: SimParams,
    num_ues: int,
    dtype: torch.dtype,
    workspace_bytes: int,
) -> int:
    if num_ues < 1:
        raise ValueError("at least one UE is required")
    if workspace_bytes < 1:
        raise ValueError("workspace_bytes must be positive")
    per_ue = _bytes_per_ue(p, dtype)
    if per_ue > workspace_bytes:
        raise MemoryError(
            f"SRS feedback needs {per_ue} bytes per UE, exceeding the "
            f"{workspace_bytes}-byte workspace"
        )
    return min(num_ues, workspace_bytes // per_ue)


@dataclass(frozen=True)
class _SrsChunkResult:
    """One chunk of uplink SRS soundings, in the batched path's paged layout.

    Batch-major, with the allocation and PRB axes ahead of the matrix axes the
    paged products need::

        reported_rank     (UE, allocation)
        channel_estimate  (UE, allocation, PRB, num_bs_rx, num_ue_tx)
        singular_values   (UE, allocation, PRB, layer)
        reported_sinr     (UE, allocation, PRB, layer)
        singular_vectors  (UE, allocation, PRB, num_ue_tx, layer)
        singular_channel  (UE, allocation, PRB, num_bs_rx, layer)

    PRB counts within the allocation and layer runs to ``max_ue_rank``. This is
    not the report layout: `generate_user_feedback_ul_batched` permutes to
    ``(UE, port, layer, PRB, allocation)`` on the way out, which is what the
    scalar path builds directly. Nothing outside this module should see these
    axes in this order.

    Only ``reported_sinr`` is masked past the reported rank, for the reason
    `_UlReportBuffers` gives: it is measured per rank candidate, so the losing
    candidates' figures have to go, and nothing derives it.
    """

    reported_rank: torch.Tensor
    channel_estimate: torch.Tensor
    singular_values: torch.Tensor
    reported_sinr: torch.Tensor
    singular_vectors: torch.Tensor
    singular_channel: torch.Tensor


def _select_srs_rank(
    pages: torch.Tensor,
    vectors: torch.Tensor,
    covariance: torch.Tensor,
    phy: PhyParams,
    target_bler: float,
    locked_rank: torch.Tensor | None,
    max_rank: int,
    num_layers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score prepared channel pages and select the winning rank and SINR.

    Args:
        pages: Complex ``(UE, allocation, PRB, BS port, UE port)`` channel pages.
        vectors: Descending right singular vectors, shaped
            ``(UE, allocation, PRB, UE port, singular vector)``.
        covariance: Positive scalar covariance ``(UE, allocation)``.
        phy: Shared PHY tables used to score pooled SINR by TBS.
        target_bler: Strict upper bound on predicted transport-block BLER.
        locked_rank: Optional ``(UE, allocation)`` ranks; positive entries
            override the first rank maximizing TBS, while zero selects freely.
        max_rank: Source-local scoring cap, also limited by channel port counts.
        num_layers: Output SINR layer count, including zero padding; at least
            the scoring cap and any locked rank.

    Returns:
        A pair of tensors on the channel device: long selected ranks shaped
        ``(UE, allocation)`` and real power-split linear SINR shaped
        ``(UE, allocation, PRB, num_layers)``, using the channel's real dtype
        with zeros past each selected rank.
        Input shapes, covariance, and locked ranks are validated by the caller.
    """
    batch, allocations, samples = pages.shape[:3]
    scoring_rank = min(max_rank, pages.shape[-2], pages.shape[-1])
    tbs_by_rank = []
    sinr_by_rank = []
    for rank in range(1, scoring_rank + 1):
        effective = pages @ (vectors[..., :rank] / math.sqrt(rank))
        sinr = _mmse_scalar_covariance(effective, covariance)
        _, tbs = ILLA.batched_pooled_sinr_to_mcs_to_tbs(
            sinr,
            rank,
            phy,
            target_bler=target_bler,
        )
        tbs_by_rank.append(tbs)
        sinr_by_rank.append(sinr)

    reported_rank = torch.stack(tbs_by_rank, dim=-1).argmax(dim=-1) + 1
    if locked_rank is not None:
        reported_rank = torch.where(locked_rank > 0, locked_rank.to(torch.long), reported_rank)

    stored_sinr = torch.zeros(
        batch,
        allocations,
        samples,
        num_layers,
        dtype=pages.real.dtype,
        device=pages.device,
    )
    # SINR belongs to the winning candidate, unlike the unmasked channel factors.
    for rank in range(1, scoring_rank + 1):
        chosen = reported_rank == rank
        stored_sinr[..., :rank] = torch.where(
            chosen[..., None, None],
            sinr_by_rank[rank - 1],
            stored_sinr[..., :rank],
        )

    return reported_rank, stored_sinr


def _generate_srs_chunk(
    p: SimParams,
    range_loss: torch.Tensor,
    h_fd: torch.Tensor,
    covariance: torch.Tensor,
    locked_rank: torch.Tensor | None,
    max_rank: int,
) -> _SrsChunkResult:
    """Sound one chunk of UEs, scoring the rank and retaining the SVD factors."""
    batch = h_fd.shape[0]
    allocations = p.num_prbgs
    samples = p.sched_alloc_size
    pages = (
        h_fd.reshape(batch, p.num_tx, p.num_rx, allocations, samples, 12)
        .mean(dim=-1)
        .permute(0, 3, 4, 1, 2)
    )
    scale = (10.0 ** (0.05 * range_loss.to(torch.float64))).to(pages.real.dtype)
    pages = pages * scale[:, None, None, None, None]
    values, vectors = _singular_values_and_vectors(pages)

    assert p.phy is not None
    selected_rank, selected_sinr = _select_srs_rank(
        pages,
        vectors,
        covariance,
        p.phy,
        p.target_bler_pdsch,
        locked_rank,
        max_rank,
        p.max_ue_rank,
    )
    # Retention reaches the full buffer cap even when this source scores fewer ranks.
    retained_rank = min(p.max_ue_rank, vectors.shape[-1])
    stored_s = torch.zeros(
        batch, allocations, samples, p.max_ue_rank, dtype=pages.real.dtype, device=h_fd.device
    )
    all_v = torch.zeros(
        batch, allocations, samples, p.num_rx, p.max_ue_rank, dtype=h_fd.dtype, device=h_fd.device
    )
    all_h = torch.zeros(
        batch, allocations, samples, p.num_tx, p.max_ue_rank, dtype=h_fd.dtype, device=h_fd.device
    )
    stored_s[..., :retained_rank] = values[..., :retained_rank]
    all_v[..., :retained_rank] = vectors[..., :retained_rank]
    all_h[..., :retained_rank] = pages @ vectors[..., :retained_rank]
    return _SrsChunkResult(
        reported_rank=selected_rank,
        channel_estimate=pages,
        singular_values=stored_s,
        reported_sinr=selected_sinr,
        singular_vectors=all_v,
        singular_channel=all_h,
    )


def generate_user_feedback_ul_batched(
    p: SimParams,
    range_loss: torch.Tensor,
    h_fd: torch.Tensor,
    covariance: torch.Tensor,
    locked_rank: torch.Tensor | None = None,
    *,
    workspace_bytes: int = _DEFAULT_WORKSPACE_BYTES,
    slot: int = -1,
    source: CsiSource = "srs",
    max_rank: int | None = None,
) -> CsiFeedbackReport:
    """Generate an SRS feedback report for a batch of UEs."""
    if source not in {"srs", "perfect"}:
        raise ValueError(f"unsupported uplink SRS source {source!r}")
    selected_max_rank = p.max_ue_rank if max_rank is None else max_rank
    if selected_max_rank < 1 or selected_max_rank > p.max_ue_rank:
        raise ValueError(f"max_rank must be in [1, {p.max_ue_rank}]")
    num_ues = int(range_loss.numel())
    total_sc = p.num_prbgs * p.sched_alloc_size * 12
    expected_h = (num_ues, p.num_tx, p.num_rx, total_sc)
    expected_covariance = (num_ues, p.num_prbgs)
    if tuple(h_fd.shape) != expected_h:
        raise ValueError(f"h_fd must have shape {expected_h}, got {tuple(h_fd.shape)}")
    if tuple(range_loss.shape) != (num_ues,):
        raise ValueError(f"range_loss must have shape ({num_ues},)")
    if tuple(covariance.shape) != expected_covariance:
        raise ValueError(f"covariance must have shape {expected_covariance}")
    if locked_rank is not None and tuple(locked_rank.shape) != expected_covariance:
        raise ValueError(f"locked_rank must have shape {expected_covariance}")
    if h_fd.dtype not in (torch.complex64, torch.complex128):
        raise ValueError("h_fd must be complex64 or complex128")
    if not bool(torch.isfinite(covariance).all()) or bool((covariance <= 0).any()):
        raise ValueError("covariance must be positive and finite")
    if locked_rank is not None and (
        bool((locked_rank < 0).any()) or bool((locked_rank > selected_max_rank).any())
    ):
        raise ValueError(f"locked_rank values must be in [0, {selected_max_rank}]")

    chunk_size = _chunk_size(p, num_ues, h_fd.dtype, workspace_bytes)
    channel_parts = []
    rank_parts = []
    value_parts = []
    sinr_parts = []
    all_vector_parts = []
    all_channel_parts = []
    for start in range(0, num_ues, chunk_size):
        stop = min(start + chunk_size, num_ues)
        chunk_lock = None if locked_rank is None else locked_rank[start:stop]
        chunk = _generate_srs_chunk(
            p,
            range_loss[start:stop],
            h_fd[start:stop],
            covariance[start:stop],
            chunk_lock,
            selected_max_rank,
        )
        channel_parts.append(chunk.channel_estimate.detach().clone())
        rank_parts.append(chunk.reported_rank.detach().clone())
        # (batch, alloc, sample, rank) -> (batch, rank, sample, alloc): the
        # precoder layout without its port axis, matching the scalar path.
        value_parts.append(chunk.singular_values.permute(0, 3, 2, 1).detach().clone())
        sinr_parts.append(chunk.reported_sinr.permute(0, 3, 2, 1).detach().clone())
        all_vector_parts.append(chunk.singular_vectors.permute(0, 3, 4, 2, 1).detach().clone())
        all_channel_parts.append(chunk.singular_channel.permute(0, 3, 4, 2, 1).detach().clone())

    return CsiFeedbackReport(
        source=source,
        measured_direction="ul",
        updated_slot=slot,
        channel_estimate=torch.cat(channel_parts),
        reported_rank=torch.cat(rank_parts),
        reported_sinr=torch.cat(sinr_parts),
        singular_values=torch.cat(value_parts),
        singular_vectors=torch.cat(all_vector_parts),
        singular_channel=torch.cat(all_channel_parts),
    )

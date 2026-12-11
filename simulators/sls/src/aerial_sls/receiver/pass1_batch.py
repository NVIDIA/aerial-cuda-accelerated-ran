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

"""CUDA UE-batched receiver Pass-1 — reproduces _collect_ue_pass1 batched across eligible UEs."""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import TYPE_CHECKING

import torch

from ..runtime import RuntimeContext
from .receive import inter_cell_cov_ue_batched
from .receive_batch import (
    _batch_proc_alloc_matrices,
    _collect_ue_pass1,
    _generate_due_feedback,
    _ProcMeta,
    _SlotPrefetch,
    _ue_proc_matrices,
)

if TYPE_CHECKING:
    from ..feedback.process import CsiFeedbackReport, FeedbackProcess, _FeedbackUpdates
    from ..sim_params import SimParams
    from ..state import LinkState
    from .receive_batch import _ChannelCache, _Pass1Result

__all__ = ["collect_slot_pass1_batched", "gather_cfr_batched"]


def _receiver_thread_count(configured: int, num_ues: int, gil_enabled: bool) -> int:
    """Resolve automatic receiver assembly to at most three workers."""
    if configured == 0:
        configured = 1 if gil_enabled else 3
    return max(1, min(configured, num_ues))


def _ordered_receiver_map[Input, Output](
    function: Callable[[Input], Output],
    items: Iterable[Input],
    *,
    num_threads: int,
    runtime: RuntimeContext | None = None,
) -> list[Output]:
    """Apply independent receiver assembly work while retaining UE order."""
    runtime = RuntimeContext(device="cpu") if runtime is None else runtime
    if num_threads <= 1:
        return [function(item) for item in items]
    initializer = (
        partial(torch.cuda.set_device, runtime.device) if runtime.device.type == "cuda" else None
    )
    with ThreadPoolExecutor(max_workers=num_threads, initializer=initializer) as pool:
        return list(pool.map(function, items))


def gather_cfr_batched(
    h_all: torch.Tensor,
    range_loss_all: torch.Tensor,
    serving_idx: torch.Tensor,
    strong_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched serving + interferer CFR for E eligible UEs (CUDA fast path).

    Reproduces the per-UE _ue_cfr prb/prbg scaling for all eligible UEs at once.

    Args:
        h_all: (E, num_cells, total_res, num_rx, num_tx) complex — per-UE CFR.
        range_loss_all: (E, num_cells) real — per-UE per-cell range loss [dB].
        serving_idx: (E,) long — serving cell per eligible UE.
        strong_mask: (E, num_cells) bool — True for each UE's strong interferers.

    Returns:
        cfr_serv:   (E, total_res, num_rx, num_tx) complex — serving CFR, range-loss scaled.
        cfr_interf: (E, num_cells, total_res, num_rx, num_tx) complex — interferer CFR,
                    range-loss scaled, zero for non-strong cells.
    """
    E = h_all.shape[0]

    # Per-UE per-cell range-loss amplitude (dB → linear voltage), cast to complex.
    # Keep amplitude scaling in the channel precision.
    amp = (10.0 ** (0.05 * range_loss_all)).to(h_all.dtype)  # (E, num_cells)

    rows = torch.arange(E, device=h_all.device)

    # Serving: pick each UE's serving-cell CFR and scale by that cell's amplitude.
    cfr_serv = amp[rows, serving_idx][:, None, None, None] * h_all[rows, serving_idx]

    # Interferer: scale every cell's CFR, then zero out non-strong cells.
    cfr_interf = amp[:, :, None, None, None] * h_all
    cfr_interf = cfr_interf * strong_mask[:, :, None, None, None].to(h_all.dtype)

    return cfr_serv, cfr_interf


def _stack_eligible_inputs(
    eligible: list[int],
    channel_cache: _ChannelCache,
    range_loss: torch.Tensor,
    prefetch: _SlotPrefetch,
    strong_interferers: list[torch.Tensor],
    num_cells: int,
    num_rx: int,
    num_tx: int,
    total_res: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    """Stack the per-UE Pass-1 inputs for the E eligible UEs into batched tensors.

    Reproduces the per-UE ``_collect_ue_pass1`` input gather: pulls each UE's
    prefetched CFR, per-cell range loss, serving cell, and strong-interferer mask.
    """
    del num_rx, num_tx, total_res
    cached_rows = []
    for ue in eligible:
        cached = channel_cache.get(ue) if channel_cache is not None else None
        if cached is None:
            raise RuntimeError(
                "prb/prbg batched receiver requires a prefetched per-UE channel in channel_cache"
            )
        cached_rows.append(cached[1])

    h_all = torch.stack(cached_rows)
    eligible_idx = torch.tensor(eligible, dtype=torch.long, device=range_loss.device)
    range_loss_all = range_loss.index_select(1, eligible_idx).T.contiguous().to(h_all.device)

    servings = [int(prefetch.serving_cell[ue]) for ue in eligible]
    serving_idx = torch.tensor(servings, dtype=torch.long, device=h_all.device)
    strong_mask_cpu = torch.zeros(len(eligible), num_cells, dtype=torch.bool, device="cpu")
    for row, ue in enumerate(eligible):
        indices = strong_interferers[ue].reshape(-1).cpu().long()
        strong_mask_cpu[row, indices] = True
    strong_mask = strong_mask_cpu.to(h_all.device)

    return h_all, range_loss_all, serving_idx, strong_mask, servings


def _collect_one_ue_matrices(
    *,
    e: int,
    ue: int,
    serving: int,
    slot: int,
    p: SimParams,
    link: LinkState,
    cfr_serv_e: torch.Tensor,
    rcov_ue: torch.Tensor,
    range_loss: torch.Tensor,
    channel_cache: _ChannelCache,
    prefetch: _SlotPrefetch,
    n_alloc: int,
    nsub: int,
    num_tx: int,
    eye: torch.Tensor,
    noisefloor: float,
    feedback_processes: tuple[FeedbackProcess, ...],
    feedback_updates: _FeedbackUpdates | None,
    previous_feedback: Mapping[str, CsiFeedbackReport] | None,
    generator: torch.Generator | None,
    allocation_matrices: dict | None = None,
) -> _Pass1Result:
    """Per-UE per-proc matrix assembly + CSI feedback (one eligible UE).

    Same accumulation the per-UE ``_collect_ue_pass1`` loop produces: assembles the
    beamformed-channel / covariance matrices via ``_ue_proc_matrices`` and, on CSI
    slots, performs the once-per-UE feedback draw.
    """
    bf_h, rcov, metas = _ue_proc_matrices(
        ue=ue,
        slot=slot,
        serving=serving,
        cfr_serv=cfr_serv_e,
        rcov=rcov_ue,
        link=link,
        n_alloc=n_alloc,
        nsub=nsub,
        num_tx=num_tx,
        eye=eye,
        noisefloor=noisefloor,
        tables=prefetch.tables,
        scheduled_precoders=prefetch.scheduled_precoders,
        allocation_matrices=allocation_matrices,
    )

    _generate_due_feedback(
        slot=slot,
        p=p,
        ue=ue,
        range_loss=range_loss[:, ue],
        h_mat=channel_cache[ue][1],
        rcov=rcov_ue,
        serving=serving,
        n_alloc=n_alloc,
        nsub=nsub,
        noisefloor=noisefloor,
        feedback_processes=feedback_processes,
        feedback_updates=feedback_updates,
        previous_feedback=previous_feedback,
        generator=generator,
    )

    return bf_h, rcov, metas, link


def collect_slot_pass1_batched(
    slot: int,
    p: SimParams,
    link: LinkState,
    serving_cell: torch.Tensor,
    range_loss: torch.Tensor,
    select_strong: int,
    eligible: list[int],
    r_weak_list: list[float],
    strong_interferers: list[torch.Tensor],
    channel_cache: _ChannelCache,
    prefetch: _SlotPrefetch,
    *,
    generator: torch.Generator | None = None,
    feedback_processes: tuple[FeedbackProcess, ...] = (),
    feedback_updates: _FeedbackUpdates | None = None,
    previous_feedback: Mapping[str, CsiFeedbackReport] | None = None,
) -> _Pass1Result:
    """Slot-level batched Pass-1 (CFR gather + inter-cell covariance) for CUDA prb/prbg.

    Reproduces the per-UE ``_collect_ue_pass1`` accumulation over the eligible UE set,
    but computes the two heavy stages — serving/interferer CFR gather and the
    inter-cell covariance — batched across all E eligible UEs at once
    (:func:`gather_cfr_batched`, :func:`inter_cell_cov_ue_batched`). The per-proc
    allocation matrices are grouped by desired rank and co-UE count within the
    incoming UE chunk. Per-process metadata and CSI feedback retain UE order.
    Nonself precoder columns retain their original order when forming covariance;
    floating-point batched products can differ from the per-UE path within tolerance.

    Args:
        slot: Zero-based engine slot index.
        p: SimParams.
        link: canonical downlink state.
        serving_cell: ``(num_ues,)`` serving cell index per UE (on the channel device).
        range_loss: ``(num_cells, num_ues)`` path loss [dB] (on the channel device).
        select_strong: ``p.select_strong_interferers`` flag.
        eligible: list[int] of eligible UE ids (same predicate as the slot loop).
        r_weak_list: list[float] weak-interferer covariance power, one per eligible UE.
        strong_interferers: per-UE strong-interferer cell index tensors.
        channel_cache: ``{ue: (block, H)}`` prefetched per-UE channel; H is
            ``(num_cells, total_res, num_rx, num_tx)`` at prb/prbg granularity.
        prefetch: ``_SlotPrefetch`` for this slot.
        generator: optional seeded RNG for the CSI feedback draw.
        feedback_processes: source processes due in this slot.
        feedback_updates: per-source output mappings populated by this pass.
        previous_feedback: reports used to retain source-local rank state.

    Returns:
        ``(all_bf_h, all_rcov, all_proc_metas, link)`` — same accumulation the per-UE
        loop produces.
    """
    if link.schedule.frequency_instances is not None:
        channels, covariances, metadata = [], [], []
        for ue, weak_power in zip(eligible, r_weak_list, strict=True):
            bf_h, rcov, metas, _ = _collect_ue_pass1(
                slot,
                p,
                link,
                serving_cell,
                range_loss[:, ue],
                ue,
                select_strong,
                weak_power,
                strong_interferers[ue],
                channel_cache=channel_cache,
                generator=generator,
                prefetch=prefetch,
                feedback_processes=feedback_processes,
                feedback_updates=feedback_updates,
                previous_feedback=previous_feedback,
            )
            channels.extend(bf_h)
            covariances.extend(rcov)
            metadata.extend(metas)
        return channels, covariances, metadata, link

    if p.phy_abs_method != 2:
        raise NotImplementedError(
            f"collect_slot_pass1_batched: phy_abs_method={p.phy_abs_method} out of scope"
        )

    num_cells = p.num_cells
    num_rx = p.num_rx
    num_tx = p.num_tx
    total_res = p.total_res
    n_alloc = p.num_prbgs
    nsub = getattr(p, "freq_samples_per_prbg", None)
    if nsub is None:
        nsub = p.scheduler_allocation_size_rbs * 12
    noisefloor = p.noise_floor_sc

    eye = torch.eye(num_rx, dtype=p.runtime.complex_dtype, device=p.runtime.device)

    all_bf_h: list[torch.Tensor] = []
    all_rcov: list[torch.Tensor] = []
    all_proc_metas: list[_ProcMeta] = []

    if not eligible:
        return all_bf_h, all_rcov, all_proc_metas, link

    # ── Stack per-UE inputs ──────────────────────────────────────────────── #
    h_all, range_loss_all, serving_idx, strong_mask, servings = _stack_eligible_inputs(
        eligible,
        channel_cache,
        range_loss,
        prefetch,
        strong_interferers,
        num_cells,
        num_rx,
        num_tx,
        total_res,
    )

    # ── Batched serving + interferer CFR ─────────────────────────────────── #
    cfr_serv, cfr_interf = gather_cfr_batched(h_all, range_loss_all, serving_idx, strong_mask)

    # ── Batched inter-cell covariance ────────────────────────────────────── #
    rcov_all = inter_cell_cov_ue_batched(
        strong_mask,
        n_alloc,
        nsub,
        total_res,
        num_rx,
        num_tx,
        prefetch.tables.rnk.to(p.runtime.device),
        link.tx_precoder,
        cfr_interf,
    )
    # Per-UE weak-interferer noise term — matches _collect_ue_pass1 exactly.
    if select_strong == 1:
        r_weak_t = torch.tensor(
            r_weak_list, dtype=p.runtime.real_dtype, device=p.runtime.device
        )  # (E,)
        rcov_all = rcov_all + r_weak_t[:, None, None, None] * eye

    allocation_matrices = (
        _batch_proc_alloc_matrices(
            eligible=eligible,
            servings=servings,
            cfr_serv=cfr_serv,
            rcov=rcov_all,
            n_alloc=n_alloc,
            nsub=nsub,
            num_tx=num_tx,
            eye=eye,
            noisefloor=noisefloor,
            tables=prefetch.tables,
            scheduled_precoders=prefetch.scheduled_precoders,
        )
        if p.runtime.device.type == "cuda"
        and getattr(p, "freq_granularity", "subcarrier") in ("prb", "prbg")
        else None
    )

    # Feedback owns a shared RNG and output mapping, so feedback occasions retain
    # the deterministic serial order. Other slots fan out read-only matrix assembly.
    gil_enabled = getattr(sys, "_is_gil_enabled", lambda: True)()
    num_threads = _receiver_thread_count(
        getattr(p, "receiver_num_threads", 0), len(eligible), gil_enabled
    )
    if feedback_processes:
        num_threads = 1

    def assemble(
        item: tuple[int, int],
    ) -> _Pass1Result:
        e, ue = item
        return _collect_one_ue_matrices(
            e=e,
            ue=ue,
            serving=servings[e],
            slot=slot,
            p=p,
            link=link,
            cfr_serv_e=cfr_serv[e],
            rcov_ue=rcov_all[e],
            range_loss=range_loss,
            channel_cache=channel_cache,
            prefetch=prefetch,
            n_alloc=n_alloc,
            nsub=nsub,
            num_tx=num_tx,
            eye=eye,
            noisefloor=noisefloor,
            feedback_processes=feedback_processes,
            feedback_updates=feedback_updates,
            previous_feedback=previous_feedback,
            generator=generator,
            allocation_matrices=allocation_matrices,
        )

    results = _ordered_receiver_map(
        assemble, enumerate(eligible), num_threads=num_threads, runtime=p.runtime
    )
    for bf_h, rcov, metas, _link in results:
        all_bf_h.extend(bf_h)
        all_rcov.extend(rcov)
        all_proc_metas.extend(metas)

    return all_bf_h, all_rcov, all_proc_metas, link

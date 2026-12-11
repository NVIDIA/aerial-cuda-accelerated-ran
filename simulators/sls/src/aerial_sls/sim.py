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

"""Directional slot kernels used by the unified simulation engine.

The simulation call graph is:

    place_base_station_sites
      └─ per trial:
           init_sim_state
           channel_model.gen_drop      (CIR generation + serving-cell selection → ChannelDrop)
    warmup_all                  (CSI-RS warmup feedback for all UEs)
           ue_arrival                  (NFB; full-buffer is a no-op stub)
           └─ per slot:
                detect_active_ues
                SchedulerModel.schedule_cell     (per cell)
                _collect_ue_pass1               (pass 1: channel + cov, per eligible UE)
                _batch_all_mmse                 (one mmse_irc for the whole slot)
                _apply_proc                     (pass 2: HARQ combine/EESM/OLLA, per proc)
                HarqModel.step                  (HARQ state machine, once)

Per-UE delivered TBS, per-cell/per-slot delivered TBS, scheduler layer/UE counts,
and the NFB resource-utilization factor are collected into ``SimResults``.

Random draws for UE placement, channel generation, traffic arrivals, and
receiver outcomes use simulation-owned generators.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Generator, Iterable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .channel.model import ChannelDrop, ChannelModel, ChannelObserver
    from .feedback.process import _FeedbackUpdates
    from .feedback.warmup import WarmupCallback
    from .harq.protocol import HarqModel, HarqStepInput
    from .link_adaptation import LinkAdaptationModel
    from .link_adaptation.illa import ILLA
    from .link_adaptation.olla import OllaFeedback
    from .receiver.receive_batch import _ChannelCache, _Pass1Result
    from .scheduler.model import SchedulerModel

from concurrent.futures import ThreadPoolExecutor, wait

from .feedback.process import (
    CsiFeedbackReport,
    CsiSource,
    FeedbackProcess,
    SchedulerFeedback,
    SchedulerReport,
    due_feedback_processes,
    merge_feedback_reports,
    run_due_feedback,
)
from .feedback.srs import generate_user_feedback_ul, generate_user_feedback_ul_batched
from .feedback.state import FeedbackState
from .harq import commit_harq_schedule, harq_model_from_params, prepare_harq_for_scheduling
from .harq.dynamic import commit_dynamic_schedule
from .harq.fixed import commit_fixed_schedule
from .harq.transmission import transmission_identity
from .link_adaptation import link_adaptation_model_from_params
from .memory import check_host_allocation
from .receiver.pass1_batch import collect_slot_pass1_batched
from .receiver.receive_batch import (
    _apply_procs,
    _batch_all_mmse,
    _collect_ue_pass1,
    _make_slot_prefetch,
    _ProcMeta,  # kept importable for external profiling harnesses
    _SlotPrefetch,
)
from .receiver.ul_interference import cov_matrix_other_cell_ul
from .receiver.ul_receive import receiver_cell_ul
from .scheduler.factory import scheduler_model_from_params
from .scheduler.metadata import SchedulerDecisionHistory
from .scheduler.model import CellScheduleContext, PriorityResult
from .scheduler.offload import cpu_offloaded_scheduler, move_tensors_to_device
from .scheduler.service_reporting import finish_file_scheduling, prepare_file_scheduling
from .scheduler.ul_greedy import schedule_greedy_ul
from .sim_params import SimParams
from .state import LinkState, ScheduleState, occupied
from .traffic import ArrivalSchedule, detect_active_ues
from .traffic.metrics import TrafficContext, _TrafficRecorder
from .traffic.payload import FilePayloadState

# Test/diagnostic toggle: force the per-UE Pass-1 loop even on the CUDA prb/prbg
# fast path. Used by the golden-harness equivalence test to capture the per-UE
# baseline page set against the batched dispatch. Production leaves this False.
_FORCE_PER_UE_PASS1 = False


def _uplink_channel_matrix(
    p: SimParams,
    h_slot: torch.Tensor,
    ues: list[int],
    cell: int,
) -> torch.Tensor:
    """Return reciprocal UL channels as ``(BS Rx, UE Tx, SC, UE)``."""
    total_sc = p.num_prbgs * p.sched_alloc_size * 12
    if getattr(p, "freq_granularity", "subcarrier") == "subcarrier":
        bins = p.subcarrier_inds[:total_sc].to(h_slot.device)
        channels = [h_slot[ue, cell, bins].permute(2, 1, 0) for ue in ues]
    else:
        repeats, remainder = divmod(total_sc, h_slot.shape[2])
        if remainder:
            raise ValueError("channel frequency bins must divide scheduled subcarriers")
        channels = [
            h_slot[ue, cell].permute(2, 1, 0).repeat_interleave(repeats, dim=-1) for ue in ues
        ]
    return torch.stack(channels, dim=-1)


def _uplink_serving_channel_matrix(
    p: SimParams,
    h_serving: torch.Tensor,
    ues: list[int],
) -> torch.Tensor:
    """Return serving-cell channels as ``(BS Rx, UE Tx, SC, UE)``."""
    selected = h_serving[ues]
    total_sc = p.num_prbgs * p.sched_alloc_size * 12
    if getattr(p, "freq_granularity", "subcarrier") == "subcarrier":
        selected = selected[:, p.subcarrier_inds[:total_sc].to(h_serving.device)]
    else:
        repeats, remainder = divmod(total_sc, selected.shape[1])
        if remainder:
            raise ValueError("channel frequency bins must divide scheduled subcarriers")
        selected = selected.repeat_interleave(repeats, dim=1)
    return selected.permute(3, 2, 1, 0).contiguous()


def _validate_feedback_reports(
    reports: dict[str, CsiFeedbackReport],
    source: str | None,
    direction: str,
) -> None:
    if source is None or source not in reports:
        raise ValueError(f"configured {direction} report source {source!r} is unavailable")
    for name, report in reports.items():
        if report.source != name:
            raise ValueError(f"{name} entry contains a {report.source} report")
    if reports[source].measured_direction != direction:
        raise NotImplementedError("reciprocal scheduler reports are not implemented")


@dataclass
class UplinkSlotRuntime:
    """Uplink accumulators with a borrowed reference to shared feedback."""

    link: LinkState
    """Mutable uplink state shared with the simulation engine."""
    serving_cell: torch.Tensor
    """Zero-based serving-cell identifier for each UE, shaped ``(U,)``."""
    r_cov_ul: torch.Tensor
    """Uplink interference-plus-noise covariance used by the receiver."""
    tx_powers: torch.Tensor
    """Current UE transmit powers."""
    user_tbs: torch.Tensor
    """Cumulative delivered transport-block bits by UE, shaped ``(U,)``."""
    cell_tbs: torch.Tensor
    """Delivered bits by cell and wall-clock slot, shaped ``(C, S)``."""
    num_layers: torch.Tensor
    """Scheduled layers by allocation, cell, and slot, shaped ``(A, C, S)``."""
    num_ues: torch.Tensor
    """Scheduled UEs by allocation, cell, and slot, shaped ``(A, C, S)``."""
    feedback: FeedbackState
    """Shared feedback reports and occasion history."""
    feedback_source: str
    """Feedback process selected for uplink scheduling."""
    last_slot: int = -1
    """Most recent wall-clock slot processed, or ``-1`` before the first slot."""


def initialize_uplink_slots(
    p: SimParams,
    link: LinkState,
    serving_cell: torch.Tensor,
    tx_powers: torch.Tensor,
    r_cov_ul: torch.Tensor | None,
    *,
    feedback: FeedbackState,
) -> UplinkSlotRuntime:
    """Initialize the state owned by the uplink slot runner."""
    if p.traffic_model:
        raise NotImplementedError("uplink NFB traffic is not implemented")
    if r_cov_ul is None:
        r_cov_ul = torch.full(
            (p.num_cells,),
            float(p.noise_floor_sc_ul),
            dtype=p.runtime.real_dtype,
            device="cpu",
        )
    feedback_source = getattr(p, "ul_report_source", None) or "srs"
    _validate_feedback_reports(feedback.reports, feedback_source, "ul")
    shape = (p.num_prbgs, p.num_cells, p.num_slots)
    return UplinkSlotRuntime(
        link=link,
        serving_cell=serving_cell,
        r_cov_ul=r_cov_ul,
        tx_powers=tx_powers.clone(),
        user_tbs=torch.zeros(p.num_ues, dtype=p.runtime.real_dtype, device="cpu"),
        cell_tbs=torch.zeros(p.num_cells, p.num_slots, dtype=p.runtime.real_dtype, device="cpu"),
        num_layers=torch.zeros(shape, dtype=p.runtime.real_dtype, device="cpu"),
        num_ues=torch.zeros(shape, dtype=p.runtime.real_dtype, device="cpu"),
        feedback=feedback,
        feedback_source=feedback_source,
    )


def _uplink_feedback_channels(p: SimParams, h_serving: torch.Tensor) -> torch.Tensor:
    selected = h_serving
    total_sc = p.num_prbgs * p.sched_alloc_size * 12
    if getattr(p, "freq_granularity", "subcarrier") == "subcarrier":
        selected = selected[:, p.subcarrier_inds[:total_sc].to(h_serving.device)]
    else:
        repeats, remainder = divmod(total_sc, selected.shape[1])
        if remainder:
            raise ValueError("channel frequency bins must divide scheduled subcarriers")
        selected = selected.repeat_interleave(repeats, dim=1)
    return selected.transpose(-2, -1).permute(0, 2, 3, 1).contiguous()


def update_uplink_feedback(
    p: SimParams,
    *,
    slot: int,
    h_serving: torch.Tensor,
    serving_cell: torch.Tensor,
    range_loss_ul: torch.Tensor,
    tx_powers: torch.Tensor,
    feedback_covariance: torch.Tensor,
    feedback: FeedbackState,
    locked_rank: torch.Tensor | None = None,
    sources: set[str] | None = None,
) -> None:
    """Generate and store uplink feedback for the current U slot.

    Each configured feedback process that accepts U slots is updated when
    the slot matches its reporting period and offset. The function receives
    measurement inputs directly, so it can operate without uplink payload
    transmission.

    Every UE axis uses global UE identifiers: entry u refers to UE u,
    regardless of its serving cell or position in a scheduler queue.

    Args:
        p: Simulation parameters, including the configured feedback processes.
        slot: Zero-based slot index in the complete simulation timeline,
            including downlink, uplink, and special slots.
        h_serving: Complex channel coefficients between each UE and its
            serving cell, shaped (UE, frequency, UE port, BS port).
            The frequency axis follows p.freq_granularity.
        serving_cell: Serving-cell index for each UE, shaped (UE,).
        range_loss_ul: Signed propagation scale in dB, shaped (cell, UE).
            Negative values represent attenuation. This scale excludes
            transmit power and is zero when propagation attenuation is
            already included in the channel coefficients.
        tx_powers: Uplink transmit-power setting for each UE in dBm,
            shaped (UE,).
        feedback_covariance: Noise and interference power in linear mW,
            shaped (cell, allocation). Each scalar is applied equally
            to the BS receive ports.
        feedback: Shared reports and successful update slots, indexed by source.
            Each successful update replaces the source's previous report and
            appends slot to its occasion history.
        locked_rank: Optional tensor shaped (UE, allocation). A positive
            entry fixes the reported number of layers for that UE and allocation.
            Zero allows rank selection; None allows it for every entry.
        sources: Optional set of source names allowed to update. None permits
            every configured process that is due in this slot.

    Stored reports describe uplink measurements, even when subsequently
    used for downlink scheduling. If no process is due, the stored reports
    and occasion histories remain unchanged.

    Each successful process updates its report and occasion history even
    if another process fails. Generation and report-validation errors are
    raised after all due processes have been attempted. A single error is
    re-raised; multiple errors are raised as an ExceptionGroup.
    """
    processes = tuple(
        process
        for process in due_feedback_processes(getattr(p, "feedback_processes", ()), slot, "U")
        if sources is None or process.source in sources
    )
    if not processes:
        return

    ue_ids = torch.arange(p.num_ues, device=h_serving.device)
    serving = serving_cell.to(h_serving.device, dtype=torch.long)
    losses = range_loss_ul[serving, ue_ids].to(torch.float64) + tx_powers.to(
        h_serving.device, dtype=torch.float64
    )
    covariance_by_ue = feedback_covariance.to(h_serving.device)[serving]
    channels = _uplink_feedback_channels(p, h_serving)
    errors: list[Exception] = []
    for process in processes:
        try:
            run_due_feedback(
                (process,),
                feedback.reports,
                slot=slot,
                slot_type="U",
                generate=lambda process, report_slot: generate_user_feedback_ul_batched(
                    p,
                    losses,
                    channels,
                    covariance_by_ue,
                    locked_rank,
                    slot=report_slot,
                    source=process.source,
                    max_rank=process.max_rank,
                ).persisted(),
            )
        except Exception as error:
            error.add_note(f"Uplink feedback source {process.source!r}, slot {slot}.")
            errors.append(error)
        else:
            feedback.occasion_slots.setdefault(process.source, []).append(slot)

    if len(errors) == 1:
        raise errors[0]
    if errors:
        raise ExceptionGroup(f"Uplink feedback failed in slot {slot}", errors)


def run_uplink_slot(
    p: SimParams,
    state: UplinkSlotRuntime,
    *,
    slot: int,
    h_slot: torch.Tensor | None = None,
    h_serving: torch.Tensor | None = None,
    range_loss_ul: torch.Tensor,
    r_cov_ul_weak: torch.Tensor,
    generator: torch.Generator | None = None,
) -> None:
    """Run one zero-based uplink data slot."""
    if slot < 0 or slot >= p.num_slots:
        raise ValueError(f"slot {slot} is outside the simulation")
    if slot <= state.last_slot:
        raise ValueError(f"slot {slot} must follow slot {state.last_slot}")
    if (h_slot is None) == (h_serving is None):
        raise ValueError("provide exactly one of h_slot or h_serving")
    if h_serving is None:
        assert h_slot is not None
        ue = torch.arange(p.num_ues, device=h_slot.device)
        serving = state.serving_cell.to(device=h_slot.device, dtype=torch.long)
        h_serving = h_slot[ue, serving]
    islot = slot + 1
    num_valid = islot - max(1, islot - p.window_sched + 1)
    csi_report = SchedulerReport.from_report(
        state.feedback.reports[state.feedback_source], direction="ul"
    )
    csi_report = move_tensors_to_device(csi_report, p.runtime.device)
    processes = due_feedback_processes(getattr(p, "feedback_processes", ()), slot, "U")
    for cell in range(p.num_cells):
        schedule_greedy_ul(
            p,
            state.link,
            state.serving_cell,
            cell=cell,
            num_valid_slots=num_valid,
            tx_powers=state.tx_powers,
            r_cov_ul=float(state.r_cov_ul[cell]),
            csi_report=csi_report,
        )
        state.num_layers[:, cell, slot] = state.link.schedule.rank[cell, 0].sum(dim=0)
        state.num_ues[:, cell, slot] = (
            occupied(state.link.schedule.served_ues[cell]).sum(dim=0).to(p.runtime.real_dtype)
        )

    covariance = cov_matrix_other_cell_ul(
        p,
        state.link,
        cir_accel=None,
        r_cov_ul_weak=r_cov_ul_weak,
        serving_cell_ssp=state.serving_cell,
        t_slot=slot * p.slot_duration,
        range_loss_ul=range_loss_ul,
        tx_powers=state.tx_powers,
    )
    serving_cell = state.serving_cell.cpu()
    feedback_covariance = state.r_cov_ul[:, None].expand(p.num_cells, p.num_prbgs).clone()
    for cell in range(p.num_cells):
        ues = (serving_cell == cell).nonzero(as_tuple=True)[0].tolist()
        if not ues:
            continue
        previous_tbs = state.user_tbs[ues].clone()
        state.user_tbs, state.tx_powers, r_cov_feedback, _ = receiver_cell_ul(
            p,
            state.link,
            user_tbs=state.user_tbs,
            slot=slot,
            serving_cell=cell,
            range_loss_ul=range_loss_ul,
            H_mat=_uplink_serving_channel_matrix(p, h_serving, ues),
            ues_cell=ues,
            R_cov_cell=covariance[..., cell],
            tx_powers=state.tx_powers,
            generator=generator,
        )
        if r_cov_feedback is not None:
            feedback_covariance[cell] = r_cov_feedback
        state.cell_tbs[cell, slot] = (state.user_tbs[ues] - previous_tbs).sum()
    if processes:
        locked_rank = None
        if p.harq.retx_csi_rank == "locked":
            locked_rank = state.link.harq.rank_by_allocation()
        update_uplink_feedback(
            p,
            slot=slot,
            h_serving=h_serving,
            serving_cell=state.serving_cell,
            range_loss_ul=range_loss_ul,
            tx_powers=state.tx_powers,
            feedback_covariance=feedback_covariance,
            feedback=state.feedback,
            locked_rank=locked_rank,
        )
    state.last_slot = slot


def _make_ul_warmup_fn(
    p: SimParams,
    *,
    range_loss_ul: torch.Tensor,
    tx_powers: torch.Tensor,
    r_cov_ul: torch.Tensor,
    source: CsiSource = "srs",
    max_rank: int | None = None,
) -> WarmupCallback[CsiFeedbackReport]:
    """Build the UL feedback closure used during warmup."""
    na = p.num_prbgs

    def _ul_warmup(
        p_: SimParams,
        ue: int,
        range_loss_ue: torch.Tensor,  # DL range loss — unused; the UL attach values are captured
        H: torch.Tensor,
        s_cell: int,
    ) -> CsiFeedbackReport:
        H_ul = _uplink_feedback_channels(p_, H[s_cell].unsqueeze(0))[0].to(p_.runtime.complex_dtype)
        return generate_user_feedback_ul(
            p_,
            float(range_loss_ul[s_cell, ue]) + float(tx_powers[ue]),
            H_ul,
            r_cov_ul[s_cell].expand(na),
            s_cell,
            source=source,
            max_rank=max_rank,
        )

    return _ul_warmup


# ---------------------------------------------------------------------------
# Per-trial DL slot-loop core
# ---------------------------------------------------------------------------


def _scheduler_thread_count(configured: int, num_cells: int, gil_enabled: bool) -> int:
    """Resolve 0=automatic to one worker per cell only when Python can run them."""
    if configured == 0:
        return 1 if gil_enabled else num_cells
    return min(configured, num_cells)


def _schedule_one_cell(
    scheduler_model: SchedulerModel,
    p: SimParams,
    link: LinkState,
    serving: torch.Tensor,
    cell: int,
    num_valid: int,
    feedback: SchedulerFeedback,
    illa: ILLA,
) -> PriorityResult | None:
    return scheduler_model.schedule_cell(
        CellScheduleContext(
            params=p,
            link=link,
            serving_cell_ues=serving,
            cell=cell,
            num_valid_slots=num_valid,
            feedback=feedback,
            illa=illa,
        )
    )


@contextmanager
def _scheduler_worker_pool(p: SimParams, state: DownlinkSlotRuntime | None) -> Generator[None]:
    """Own cell workers for an engine run, leaving direct slot calls self-contained."""
    is_gil_enabled = getattr(sys, "_is_gil_enabled", lambda: True)
    num_threads = _scheduler_thread_count(
        getattr(p, "scheduler_num_threads", 0), p.num_cells, is_gil_enabled()
    )
    if state is None or num_threads <= 1:
        yield
        return
    with ThreadPoolExecutor(max_workers=num_threads) as pool:
        state._scheduler_pool = pool
        try:
            yield
        finally:
            state._scheduler_pool = None


def _ordered_cell_dispatch[T](
    pool: ThreadPoolExecutor, schedule_cell: Callable[[int], T], num_cells: int
) -> list[T]:
    """Return results in cell order and drain all submitted work before raising."""
    futures = []
    try:
        futures.extend(pool.submit(schedule_cell, cell) for cell in range(num_cells))
        return [future.result() for future in futures]
    except BaseException:
        for future in futures:
            future.cancel()
        wait(futures)
        raise


def _run_cells(
    p: SimParams,
    link: LinkState,
    sc: torch.Tensor,
    num_cells: int,
    num_valid: int,
    feedback: SchedulerFeedback,
    scheduler_model: SchedulerModel,
    illa: ILLA,
    pool: ThreadPoolExecutor | None = None,
) -> list[PriorityResult | None]:
    """Schedule every cell serially or across a free-threaded worker pool.

    The model mutates ``link`` in place; the threaded path relies on the cells'
    disjointness, so the result is identical to the serial loop. Each worker pins
    torch to one intra-op thread to avoid oversubscribing cores (N cells × 1 thread
    each).
    """
    is_gil_enabled = getattr(sys, "_is_gil_enabled", lambda: True)
    num_threads = _scheduler_thread_count(
        getattr(p, "scheduler_num_threads", 0), num_cells, is_gil_enabled()
    )
    if num_threads <= 1:
        return [
            _schedule_one_cell(
                scheduler_model,
                p,
                link,
                sc,
                cc,
                num_valid,
                feedback,
                illa,
            )
            for cc in range(num_cells)
        ]
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)

    def schedule_cell(cell: int) -> PriorityResult | None:
        return _schedule_one_cell(scheduler_model, p, link, sc, cell, num_valid, feedback, illa)

    try:
        if pool is not None:
            return _ordered_cell_dispatch(pool, schedule_cell, num_cells)
        with ThreadPoolExecutor(max_workers=num_threads) as temporary:
            return _ordered_cell_dispatch(temporary, schedule_cell, num_cells)
    finally:
        torch.set_num_threads(prev_threads)


def _slot_schedule(
    p: SimParams,
    link: LinkState,
    serving_cell: torch.Tensor,
    num_cells: int,
    num_valid: int,
    slot: int,
    feedback: Mapping[CsiSource, SchedulerReport],
    scheduler_model: SchedulerModel,
    link_adaptation_model: LinkAdaptationModel,
    scheduler_decisions: SchedulerDecisionHistory | None = None,
    pool: ThreadPoolExecutor | None = None,
) -> tuple[SimParams, LinkState]:
    """Prepare HARQ, schedule every cell, and commit one zero-based engine slot.

    ``_run_cells`` invokes ``SchedulerModel.schedule_cell`` with one
    ``CellScheduleContext`` per cell. The current greedy MU-MIMO PF model is
    doubly-sequential over tiny tensors, so on CUDA it is kernel-launch /
    dependency bound (not host-sync bound) and runs faster on the host; offload
    the whole per-slot cell loop to the CPU on the CUDA path. Packet payload
    tracking stages scheduling state on both devices until finalization succeeds.

    Returns the possibly mutated parameters and link state.
    """
    commit_reporting = None
    with cpu_offloaded_scheduler(link, p) as (scheduler_link, scheduler_p):
        sched_dev = scheduler_p.runtime.device
        sc = serving_cell.to(sched_dev)
        # One transfer per source: the mapping is the only representation, so the
        # configured source is an entry here rather than a second report copied
        # alongside it.
        feedback = SchedulerFeedback(
            {
                source: move_tensors_to_device(report, sched_dev)
                for source, report in feedback.items()
            }
        )
        prepare_harq_for_scheduling(
            scheduler_link.harq,
            range(scheduler_p.num_ues),
            slot,
            enabled=getattr(scheduler_p.harq, "mode", "chase") != "off",
        )
        cells = _run_cells(
            scheduler_p,
            scheduler_link,
            sc,
            num_cells,
            num_valid,
            feedback,
            scheduler_model,
            link_adaptation_model.illa,
            pool,
        )
        if scheduler_decisions is not None:
            scheduler_decisions.record_slot(slot, cells, scheduler_link)
        file_transmissions = _prepare_file_payloads(scheduler_link)
        payload = link.traffic.payload_state
        if payload is not None:
            assert isinstance(payload, FilePayloadState)
            commit_reporting = prepare_file_scheduling(
                scheduler_link,
                cells,
                sc,
                progress=payload.scheduling,
                slot=slot,
                transmissions=file_transmissions,
            )
        commit_harq_schedule(scheduler_link.harq, scheduler_link.schedule, slot=slot)
        _commit_file_payloads(scheduler_link, file_transmissions)
        finish_schedule = (
            commit_dynamic_schedule
            if scheduler_link.harq.allocation_history is not None
            else commit_fixed_schedule
        )
        finish_schedule(
            scheduler_link.harq,
            scheduler_link.schedule,
            slot=slot,
            retx_delay=scheduler_p.harq.retransmission_delay_slots,
            pattern=_harq_pattern(scheduler_p),
        )
    if commit_reporting is not None:
        commit_reporting()
    return p, link


def _prepare_file_payloads(link: LinkState) -> tuple[tuple[int, int, int, bool], ...]:
    """Set useful payload and return (UE, process, bits, is_new) before HARQ commit."""
    payload_state = link.traffic.payload_state
    if payload_state is None:
        return ()

    schedule = link.schedule
    if schedule.payload_bits is None:
        raise ValueError("file payload tracking requires schedule payload storage")
    allocations_by_process: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    for cell, position, allocation in occupied(schedule.served_ues).nonzero().tolist():
        ue = int(schedule.served_ues[cell, position, allocation])
        process = int(schedule.served_processes[cell, position, allocation])
        if process < 0:
            raise ValueError("a scheduled UE requires a valid HARQ process")
        allocations_by_process.setdefault((ue, process), []).append((cell, position, allocation))

    unassigned_bits_by_ue: dict[int, int] = {}
    finalized = []
    for (ue, process), positions in allocations_by_process.items():
        cell, position, allocation = positions[0]
        capacity = float(schedule.tbs[cell, 0, position, allocation])
        if not math.isfinite(capacity) or capacity <= 0 or int(capacity) != capacity:
            raise ValueError("a finalized TB requires a positive integer coded capacity")
        is_new = int(link.harq.initial_slot[ue, process]) < 0
        if is_new:
            available = unassigned_bits_by_ue.setdefault(ue, payload_state.queued_bits(ue))
            payload_bits = min(int(capacity), available)
            if payload_bits == 0:
                raise ValueError("a new finite-traffic TB requires queued payload")
            unassigned_bits_by_ue[ue] = available - payload_bits
        else:
            identity = transmission_identity(link.harq, ue, process)
            payload_bits = payload_state.payload_for(identity).payload_bits
        for cell, position, allocation in positions:
            schedule.payload_bits[cell, 0, position, allocation] = payload_bits
        finalized.append((ue, process, payload_bits, is_new))
    return tuple(finalized)


def _commit_file_payloads(
    link: LinkState, transmissions: tuple[tuple[int, int, int, bool], ...]
) -> None:
    """Bind FIFO ranges once per validated TB, preserving retry associations."""
    payload_state = link.traffic.payload_state
    if payload_state is None:
        return
    for ue, process, payload_bits, is_new in transmissions:
        identity = transmission_identity(link.harq, ue, process)
        selection = (
            payload_state.select_payload(ue, payload_bits)
            if is_new
            else payload_state.payload_for(identity)
        )
        link.traffic.commit_payload(identity, selection)


def _slot_accumulate_sched_stats(
    link: LinkState,
    si: int,
    *,
    traffic: bool,
    num_cells: int,
    num_layers: torch.Tensor,
    num_ues_arr: torch.Tensor,
    ru_factor: torch.Tensor | None,
    ue_sched_prbgs: torch.Tensor,
    allocation_size_rbs: int,
) -> None:
    """Record per-slot scheduler layer / UE counts (read back after offload)."""
    if link.schedule.prb_start is not None:
        _accumulate_frequency_layout_stats(
            link.schedule,
            si,
            num_layers=num_layers,
            num_ues=num_ues_arr,
            ru_factor=ru_factor,
            ue_sched_prbgs=ue_sched_prbgs,
            allocation_size_rbs=allocation_size_rbs,
        )
        return
    for cc in range(num_cells):
        served = link.schedule.served_ues[cc]
        occ = occupied(served)
        if traffic:
            assert ru_factor is not None
            ru_factor[cc, si] = int(occ.any(dim=0).sum())
        num_layers[:, cc, si] = link.schedule.rank[cc, 0].sum(dim=0)
        num_ues_arr[:, cc, si] = occ.sum(dim=0).to(num_ues_arr.dtype)
        # Count, per UE, how many (PRBG, MU-slot) entries it occupied this slot.
        if occ.any():
            # index_add_ requires its index, source, and accumulator on one device.
            dev = ue_sched_prbgs.device
            ids = served[occ].round().long().to(dev)
            ue_sched_prbgs[:, si].index_add_(
                0, ids, torch.ones(ids.numel(), dtype=num_ues_arr.dtype, device=dev)
            )


def _accumulate_frequency_layout_stats(
    schedule: ScheduleState,
    slot: int,
    *,
    num_layers: torch.Tensor,
    num_ues: torch.Tensor,
    ru_factor: torch.Tensor | None,
    ue_sched_prbgs: torch.Tensor,
    allocation_size_rbs: int,
) -> None:
    """Average layer and UE counts over each nominal allocation's physical PRBs."""
    assert schedule.prb_start is not None
    assert schedule.prb_length is not None
    device = schedule.prb_start.device
    nominal_start = torch.arange(num_layers.shape[0], device=device) * allocation_size_rbs
    for cell in range(schedule.served_ues.shape[0]):
        start = schedule.prb_start[cell, :, None]
        end = start + schedule.prb_length[cell, :, None]
        overlap = (
            torch.minimum(end, nominal_start + allocation_size_rbs)
            - torch.maximum(start, nominal_start)
        ).clamp_min(0)
        weights = overlap.to(num_layers.dtype) / allocation_size_rbs
        served = schedule.served_ues[cell]
        occupied = served >= 0
        layer_count = schedule.rank[cell].sum(dim=(0, 1)).to(num_layers.dtype)
        num_layers[:, cell, slot] = (weights.T @ layer_count).to(num_layers)
        num_ues[:, cell, slot] = (weights.T @ occupied.sum(dim=0).to(num_layers.dtype)).to(num_ues)
        if ru_factor is not None:
            ru_factor[cell, slot] = weights[occupied.any(dim=0)].sum().to(ru_factor)
        if bool(occupied.any()):
            ids = served[occupied].long().to(ue_sched_prbgs.device)
            widths = weights.sum(dim=1).expand_as(served)[occupied].to(ue_sched_prbgs)
            ue_sched_prbgs[:, slot].index_add_(0, ids, widths)


def _ue_weak_cov_power(
    recv_prefetch: _SlotPrefetch,
    ue: int,
    serving: int,
    *,
    traffic: bool,
    num_cells: int,
    strong_sets: list[set[int]],
    r_cov_pow_cell_nfb: torch.Tensor | None,
    r_cov_weak: torch.Tensor,
) -> float:
    """Weak-interferer covariance power for one eligible UE (per-path identical).

    NFB (traffic) sums the per-cell weak power over occupied non-serving,
    non-strong cells; full-buffer uses the precomputed aggregate ``r_cov_weak``.
    """
    if not traffic:
        return float(r_cov_weak[ue])
    r_weak_ue = 0.0
    for ii in range(num_cells):
        if ii == serving or ii in strong_sets[ue]:
            continue
        if bool(occupied(recv_prefetch.tables.served_ues[ii]).any()):
            assert r_cov_pow_cell_nfb is not None
            r_weak_ue += float(r_cov_pow_cell_nfb[ii, ue])
    return r_weak_ue


def _slot_eligibility(
    recv_prefetch: _SlotPrefetch,
    *,
    feedback_due: bool,
    traffic: bool,
    num_cells: int,
    num_ues: int,
    strong_sets: list[set[int]],
    r_cov_pow_cell_nfb: torch.Tensor | None,
    r_cov_weak: torch.Tensor,
) -> tuple[list[int], list[float]]:
    """Eligible-UE list + per-UE weak-interferer covariance power for the slot.

    A UE is eligible if it was scheduled this slot, or it is an active UE due to
    report CSI this slot. Identical for both the batched and per-UE receiver paths.

    UEs are returned in ascending order, as required by chunked Pass 2.
    """
    eligible_ues: list[int] = []
    ue_weak_cov_pwrs: list[float] = []
    for ue in range(num_ues):
        serving = int(recv_prefetch.serving_cell[ue])
        served_any = bool((recv_prefetch.tables.served_ues[serving] == ue).any())
        csi_slot = feedback_due and int(recv_prefetch.active_ues[ue]) == 1
        if not (served_any or csi_slot):
            continue

        r_weak_ue = _ue_weak_cov_power(
            recv_prefetch,
            ue,
            serving,
            traffic=traffic,
            num_cells=num_cells,
            strong_sets=strong_sets,
            r_cov_pow_cell_nfb=r_cov_pow_cell_nfb,
            r_cov_weak=r_cov_weak,
        )
        eligible_ues.append(ue)
        ue_weak_cov_pwrs.append(r_weak_ue)

    return eligible_ues, ue_weak_cov_pwrs


@dataclass(frozen=True)
class _DownlinkReceiveWork:
    """Per-slot receiver selections derived before channel streaming."""

    eligible_ues: list[int]  # UEs with traffic or feedback work this slot
    ue_weak_cov_pwrs: list[float]  # Weak-interferer covariance powers, in `eligible_ues` order
    feedback_processes: tuple[FeedbackProcess, ...]  # Processes due this slot
    prefetch: _SlotPrefetch  # Slot-invariant receiver tensors


def _collect_chunk_pass1(
    *,
    slot: int,
    p: SimParams,
    link: LinkState,
    drop: ChannelDrop,
    work: _DownlinkReceiveWork,
    chunk_eligible: list[int],
    weak_covariance_by_ue: dict[int, float],
    channel_cache: _ChannelCache,
    batched: bool,
    feedback_updates: _FeedbackUpdates,
    previous_feedback: Mapping[str, CsiFeedbackReport] | None,
    generator: torch.Generator | None,
) -> _Pass1Result:
    """Collect a channel chunk in UE order using the selected receiver path."""
    feedback_processes = work.feedback_processes
    if batched:
        return collect_slot_pass1_batched(
            slot,
            p,
            link,
            drop.serving_cell,
            drop.range_loss,
            p.select_strong_interferers,
            chunk_eligible,
            [weak_covariance_by_ue[u] for u in chunk_eligible],
            drop.strong_interferers,
            channel_cache,
            work.prefetch,
            generator=generator,
            feedback_processes=feedback_processes,
            feedback_updates=feedback_updates,
            previous_feedback=previous_feedback,
        )

    all_bf_h: list[torch.Tensor] = []
    all_rcov: list[torch.Tensor] = []
    all_proc_metas: list[_ProcMeta] = []
    for ue in chunk_eligible:
        bf_h, rcov, metas, link = _collect_ue_pass1(
            slot,
            p,
            link,
            drop.serving_cell,
            drop.range_loss[:, ue],
            ue,
            p.select_strong_interferers,
            weak_covariance_by_ue[ue],
            drop.strong_interferers[ue],
            generator=generator,
            channel_cache=channel_cache,
            prefetch=work.prefetch,
            feedback_processes=feedback_processes,
            feedback_updates=feedback_updates,
            previous_feedback=previous_feedback,
        )
        all_bf_h.extend(bf_h)
        all_rcov.extend(rcov)
        all_proc_metas.extend(metas)
    return all_bf_h, all_rcov, all_proc_metas, link


def _collect_slot_pass1(
    *,
    slot: int,
    p: SimParams,
    link: LinkState,
    drop: ChannelDrop,
    work: _DownlinkReceiveWork,
    channel_model: ChannelModel | None,
    chunk: int | None,
    feedback_updates: _FeedbackUpdates,
    previous_feedback: Mapping[str, CsiFeedbackReport] | None,
    generator: torch.Generator | None,
    channel_observer: ChannelObserver | None = None,
) -> _Pass1Result:
    """Stream eligible channel rows and collect pages for one slot-wide MMSE batch."""
    eligible_ues = work.eligible_ues
    ue_weak_cov_pwrs = work.ue_weak_cov_pwrs
    all_bf_h: list[torch.Tensor] = []
    all_rcov: list[torch.Tensor] = []
    all_proc_metas: list[_ProcMeta] = []
    batched = _uses_batched_pass1(p)

    eligible_set = set(eligible_ues)
    weak_covariance_by_ue = dict(zip(eligible_ues, ue_weak_cov_pwrs, strict=True))
    block = slot // max(1, int(p.channel_coherence_slots))

    chunks = (
        channel_model.gen_slot_chunks(drop.states, slot + 1, chunk=chunk)
        if channel_model is not None
        else [(eligible_ues, None)]
    )
    for ue_ids, h_chunk in chunks:
        if channel_observer is not None and h_chunk is not None:
            channel_observer(slot, ue_ids, h_chunk)
        chunk_eligible = [u for u in ue_ids if u in eligible_set]
        if not chunk_eligible:
            del h_chunk
            continue
        # Cache rows are views and must not outlive h_chunk.
        row_of = {u: i for i, u in enumerate(ue_ids)}
        cache = {} if h_chunk is None else {u: (block, h_chunk[row_of[u]]) for u in chunk_eligible}

        bf_h, rcov, metas, link = _collect_chunk_pass1(
            slot=slot,
            p=p,
            link=link,
            drop=drop,
            work=work,
            chunk_eligible=chunk_eligible,
            weak_covariance_by_ue=weak_covariance_by_ue,
            channel_cache=cache,
            batched=batched,
            feedback_updates=feedback_updates,
            previous_feedback=previous_feedback,
            generator=generator,
        )
        all_bf_h.extend(bf_h)
        all_rcov.extend(rcov)
        all_proc_metas.extend(metas)
        del cache, h_chunk
    return all_bf_h, all_rcov, all_proc_metas, link


def _slot_receive(
    slot: int,
    p: SimParams,
    state: DownlinkSlotRuntime,
    drop: ChannelDrop,
    work: _DownlinkReceiveWork,
    *,
    channel_model: ChannelModel | None,
    chunk: int | None = None,
    generator: torch.Generator | None = None,
    channel_observer: ChannelObserver | None = None,
) -> tuple[LinkState, list[HarqStepInput], list[OllaFeedback], dict[str, CsiFeedbackReport]]:
    """Two-pass Phase B receiver for one zero-based engine slot.

    Pass 1 (per eligible UE): channel + covariance setup, beamformed channel
    collection, CSI feedback — no mmse_irc yet. Batch: one mmse_irc for all
    pages from all UEs in the slot. Pass 2 (per proc): EESM produces
    independent HARQ and OLLA outcomes for the slot orchestrator.

    The channel is generated and consumed one UE chunk at a time.
    """
    link = state.link
    eligible_ues = work.eligible_ues
    feedback_processes = work.feedback_processes
    previous_feedback = state.feedback.reports
    harq_inputs: list[HarqStepInput] = []
    olla_feedback: list[OllaFeedback] = []
    feedback_updates: _FeedbackUpdates = {
        process.source: {} for process in feedback_processes or ()
    }

    if not eligible_ues and channel_observer is None:
        return link, harq_inputs, olla_feedback, {}

    all_bf_h, all_rcov, all_proc_metas, link = _collect_slot_pass1(
        slot=slot,
        p=p,
        link=link,
        drop=drop,
        work=work,
        channel_model=channel_model,
        chunk=chunk,
        feedback_updates=feedback_updates,
        previous_feedback=previous_feedback,
        generator=generator,
        channel_observer=channel_observer,
    )

    # Batch MMSE: one mmse_irc for the entire slot.
    if all_bf_h:
        sinr_batch_slot = _batch_all_mmse(all_bf_h, all_rcov, p.num_rx)

        # Pass 2: HARQ combine + one EESM batch + OLLA.
        for outcome in _apply_procs(
            all_proc_metas, sinr_batch_slot, p, state.harq_model, generator
        ):
            harq_inputs.append(outcome.harq)
            if outcome.olla is not None:
                olla_feedback.append(outcome.olla)

    merged_feedback: dict[str, CsiFeedbackReport] = {
        process.source: merge_feedback_reports(
            None if previous_feedback is None else previous_feedback.get(process.source),
            feedback_updates[process.source],
            source=process.source,
            slot=slot,
            num_ues=p.num_ues,
        )
        for process in feedback_processes or ()
        if feedback_updates[process.source]
    }
    return link, harq_inputs, olla_feedback, merged_feedback


def _uses_batched_pass1(p: SimParams) -> bool:
    """Whether the slot uses the CUDA PRB/PRBG receiver path."""
    granularity = getattr(p, "freq_granularity", "subcarrier")
    return (
        p.runtime.device.type == "cuda"
        and granularity in ("prb", "prbg")
        and not _FORCE_PER_UE_PASS1
    )


def _harq_pattern(p: SimParams) -> tuple[str, ...] | None:
    """Return the configured TDD pattern, or ``None`` for FDD retry timing."""
    return tuple(p.tdd_pattern) if p.simulation_mode in {3, 4, 5} else None


def _slot_harq_update(
    harq_model: HarqModel, link: LinkState, p: SimParams, harq_inputs: list[HarqStepInput]
) -> list[float]:
    """Apply receiver feedback to HARQ process state."""
    outcome_preparer = (
        {"prepare_outcomes": link.traffic.prepare_payload_outcomes}
        if link.traffic.payload_state is not None
        else {}
    )
    return harq_model.step(
        link.harq,
        harq_inputs,
        retx_delay=p.harq.retransmission_delay_slots,
        max_retrans=p.harq.max_harq_retransmission,
        pattern=_harq_pattern(p),
        direction="dl",
        **outcome_preparer,
    )


def _slot_accumulate_kpis(
    p: SimParams,
    state: DownlinkSlotRuntime,
    islot: int,
    *,
    eligible_ues: list[int],
    harq_inputs: list[HarqStepInput],
    tbs_list: list[float],
    prev_tbs: torch.Tensor,
    recv_prefetch: _SlotPrefetch,
) -> None:
    """Accumulate delivered TBS (per-UE + per-cell/slot) and NFB latency."""
    for hin, tbs in zip(harq_inputs, tbs_list, strict=True):
        state.user_tbs[hin.uu] = state.user_tbs[hin.uu] + tbs
    for ue in eligible_ues:
        serving = int(recv_prefetch.serving_cell[ue])
        state.cell_tbs[serving, islot - 1] += float(state.user_tbs[ue]) - float(prev_tbs[ue])

        # NFB latency / active-status update.
        if (
            state.traffic
            and state.link.traffic.payload_state is None
            and float(state.link.traffic.file_size_remaining[ue]) <= 0
        ):
            assert state.ue_latency_slots is not None
            state.ue_latency_slots[ue] = islot - float(state.link.traffic.arrival_slot[ue])
            state.link.traffic.active_mask[ue] = False
            state.link.traffic.arrival_slot[ue] = -1


def _finalize_nfb_latency(
    p: SimParams,
    link: LinkState,
    num_ues: int,
    num_slots: int,
    ue_latency_slots: torch.Tensor | None,
    ue_tx_tbs: torch.Tensor | None,
) -> None:
    """NFB end-of-trial latency + delivered-bytes gather for still-active UEs."""
    if link.traffic.payload_state is not None:
        return
    assert ue_latency_slots is not None
    assert ue_tx_tbs is not None
    for ue in range(num_ues):
        if bool(link.traffic.active_mask[ue]):
            ue_latency_slots[ue] = num_slots - float(link.traffic.arrival_slot[ue])
            ue_tx_tbs[ue] -= float(link.traffic.file_size_remaining[ue])


@dataclass
class DownlinkSlotRuntime:
    """Downlink accumulators with a borrowed reference to shared feedback.

    Args:
        link: Mutable downlink state shared with the engine.
        link_adaptation_model: SINR-to-MCS and BLER mapping implementation.
        scheduler_model: Policy creating each cell's schedule.
        user_tbs: Cumulative delivered bits, shaped ``(UE,)``.
        cell_tbs: Delivered bits, shaped ``(cell, slot)``.
        num_layers: Scheduled layers, shaped ``(allocation, cell, slot)``.
        num_ues: Scheduled UEs, shaped like ``num_layers``.
        ru_factor: NFB resource-use fractions, shaped ``(cell, slot)``, or None.
        pf_weights: PF history, shaped ``(UE, slot)``.
        ue_sched_prbgs: Scheduled PRBG counts, shaped ``(UE, slot)``.
        ue_latency_slots: Legacy per-UE latency in slots, or None for tracked files.
        ue_tx_tbs: Legacy per-UE bit counts, or None for tracked files.
        strong_sets: Strong-interferer cell identifiers for each global UE.
        harq_model: HARQ state-machine implementation.
        traffic: Whether finite-file traffic is configured.
        feedback: Shared reports and occasion history borrowed from the drop.
        scheduler_decisions: Per-slot decisions retained for reporting.
        last_slot: Most recent zero-based downlink slot, initially -1.
        last_arrival_slot: Most recent ingested wall-clock slot, initially -1.
        _scheduler_pool: Optional cell worker pool reused during an engine run.
        traffic_history: Optional end-of-slot payload recorder.
        traffic_context: Optional configured offered load and slot pattern.
    """

    link: LinkState
    """Mutable downlink state shared with the simulation engine."""
    link_adaptation_model: LinkAdaptationModel
    """Link-adaptation algorithm used to map SINR to MCS and BLER."""
    scheduler_model: SchedulerModel
    """Scheduler algorithm used to create each cell schedule."""
    user_tbs: torch.Tensor
    """Cumulative delivered transport-block bits by UE, shaped ``(U,)``."""
    cell_tbs: torch.Tensor
    """Delivered bits by cell and wall-clock slot, shaped ``(C, S)``."""
    num_layers: torch.Tensor
    """Scheduled layers by allocation, cell, and slot, shaped ``(A, C, S)``."""
    num_ues: torch.Tensor
    """Scheduled UEs by allocation, cell, and slot, shaped ``(A, C, S)``."""
    ru_factor: torch.Tensor | None
    """NFB resource use by cell and slot, or ``None`` for full-buffer traffic."""
    pf_weights: torch.Tensor
    """Proportional-fair weight history by UE and slot, shaped ``(U, S)``."""
    ue_sched_prbgs: torch.Tensor
    """Scheduled PRBG count by UE and slot, shaped ``(U, S)``."""
    ue_latency_slots: torch.Tensor | None
    """Legacy per-UE latency in slots, shaped ``(U,)``; absent for tracked files."""
    ue_tx_tbs: torch.Tensor | None
    """Legacy NFB bits by UE, shaped ``(U,)``; absent for tracked files."""
    strong_sets: list[set[int]]
    """Strong-interferer cell identifiers for each global UE."""
    harq_model: HarqModel
    """HARQ state-machine implementation used by the receiver path."""
    traffic: bool
    """Whether non-full-buffer traffic bookkeeping is active."""
    feedback: FeedbackState
    """Shared feedback reports and occasion history."""
    scheduler_decisions: SchedulerDecisionHistory
    """Per-slot scheduler decisions retained for result reporting."""
    last_slot: int = -1
    """Most recent downlink data slot processed, or ``-1`` before the first slot."""
    last_arrival_slot: int = -1
    """Most recent wall-clock slot ingested into traffic state, initially ``-1``."""
    _scheduler_pool: ThreadPoolExecutor | None = field(default=None, repr=False)
    """Cell workers reused during an engine run; direct slot calls use temporary workers."""
    traffic_history: _TrafficRecorder | None = None
    """Optional CPU end-of-slot finite-traffic buffer recorder."""
    traffic_context: TrafficContext | None = None
    """Immutable offered-load configuration for detached traffic results."""


def initialize_downlink_slots(
    p: SimParams,
    link: LinkState,
    strong_interferers: Iterable[torch.Tensor],
    *,
    feedback: FeedbackState,
) -> DownlinkSlotRuntime:
    """Initialize the state owned by the downlink slot runner.

    Args:
        p: Runtime parameters defining UE, cell, allocation and slot counts,
            scheduler and PHY settings, feedback source and traffic model.
        link: Borrowed mutable downlink state, including its traffic owner.
        strong_interferers: One tensor of interfering cell identifiers per UE.
        feedback: Shared feedback reports and occasion history.

    Returns:
        DownlinkSlotRuntime with fresh KPI and scheduler-history accumulators.
        Tracked finite files retain their latency and payload accounting in
        traffic state instead of legacy per-UE latency and bit arrays.

    Raises:
        ValueError: Required downlink feedback is unavailable.
    """
    shape = (p.num_prbgs, p.num_cells, p.num_slots)
    traffic = bool(p.traffic_model)
    _validate_feedback_reports(feedback.reports, p.dl_report_source, "dl")
    link_adaptation_model = link_adaptation_model_from_params(p)
    if traffic:
        check_host_allocation(
            (2 * p.num_ues * p.num_slots + p.num_ues) * torch.int64.itemsize,
            context="traffic buffer history",
        )
    return DownlinkSlotRuntime(
        link=link,
        link_adaptation_model=link_adaptation_model,
        scheduler_model=scheduler_model_from_params(p),
        user_tbs=torch.zeros(p.num_ues, dtype=p.runtime.real_dtype, device="cpu"),
        cell_tbs=torch.zeros(p.num_cells, p.num_slots, dtype=p.runtime.real_dtype, device="cpu"),
        num_layers=torch.zeros(shape, dtype=p.runtime.real_dtype, device="cpu"),
        num_ues=torch.zeros(shape, dtype=p.runtime.real_dtype, device="cpu"),
        ru_factor=(
            torch.zeros(p.num_cells, p.num_slots, dtype=p.runtime.real_dtype, device="cpu")
            if traffic
            else None
        ),
        pf_weights=torch.zeros(p.num_ues, p.num_slots, dtype=p.runtime.real_dtype, device="cpu"),
        ue_sched_prbgs=torch.zeros(
            p.num_ues, p.num_slots, dtype=p.runtime.real_dtype, device="cpu"
        ),
        ue_latency_slots=(
            None
            if link.traffic.payload_state is not None
            else torch.zeros(p.num_ues, dtype=p.runtime.real_dtype, device="cpu")
        ),
        ue_tx_tbs=(
            None
            if link.traffic.payload_state is not None
            else (
                torch.full(
                    (p.num_ues,), p.traffic_size_file, dtype=p.runtime.real_dtype, device="cpu"
                )
                if traffic
                else torch.zeros(p.num_ues, dtype=p.runtime.real_dtype, device="cpu")
            )
        ),
        strong_sets=[
            {int(value) for value in interferers.reshape(-1).tolist()}
            for interferers in strong_interferers
        ],
        harq_model=harq_model_from_params(p.harq),
        traffic=traffic,
        feedback=feedback,
        scheduler_decisions=SchedulerDecisionHistory.allocate(
            p.num_ues,
            p.max_tb_rank,
            link.schedule.served_ues.shape[-1],
            p.num_slots,
            record_prb_extents=link.schedule.prb_start is not None,
        ),
        traffic_history=_TrafficRecorder(p.num_ues, p.num_slots) if traffic else None,
        traffic_context=(
            TrafficContext(
                p.traffic_lambda,
                int(p.traffic_size_file),
                p.tdd_pattern or "D",
            )
            if traffic
            else None
        ),
    )


def _advance_downlink_traffic(
    p: SimParams,
    state: DownlinkSlotRuntime,
    slot: int,
    arrivals: ArrivalSchedule | None,
    *,
    record_current: bool = True,
) -> None:
    """Ingest each wall-clock slot once, including slots without downlink service."""
    if slot < 0 or slot >= p.num_slots:
        raise ValueError(f"slot {slot} is outside the simulation")
    if slot < state.last_arrival_slot:
        raise ValueError(f"slot {slot} precedes traffic slot {state.last_arrival_slot}")
    for wall_slot in range(state.last_arrival_slot + 1, slot + 1):
        detect_active_ues(state.link.traffic, p, wall_slot, arrivals)
        state.last_arrival_slot = wall_slot
        if state.traffic_history is not None and (wall_slot < slot or record_current):
            payload = state.link.traffic.payload_state
            assert isinstance(payload, FilePayloadState)
            state.traffic_history.record(payload, wall_slot)


def run_downlink_slot(
    p: SimParams,
    state: DownlinkSlotRuntime,
    drop: ChannelDrop,
    *,
    slot: int,
    arrivals: ArrivalSchedule | None,
    channel_model: ChannelModel,
    stream_chunk: int | None = None,
    generator: torch.Generator | None = None,
    channel_observer: ChannelObserver | None = None,
) -> None:
    """Run one downlink data slot and ingest intervening packet arrivals.

    Args:
        p: Runtime simulation parameters, including traffic and radio settings.
        state: Mutable downlink runtime with per-link traffic and HARQ state.
        drop: Attached channel, geometry and propagation inputs for this drop.
        slot: Zero-based wall-clock slot of this downlink transmission.
        arrivals: Packet-arrival schedule for non-full-buffer traffic, or
            ``None`` for full-buffer traffic.
        channel_model: Channel backend used to obtain this slot's channel samples.
        stream_chunk: Optional number of UEs per generated channel chunk.
        generator: Optional PyTorch generator for channel and reception randomness.
        channel_observer: Optional callback receiving the zero-based slot, global
            UE indices, and borrowed raw channel chunk shaped
            ``(UE, cell, FFT bin, Rx port, Tx port)`` before estimation error.
            Consumers must copy retained values and leave the tensors unchanged.

    Returns:
        None. Updates traffic queues, schedules, feedback, HARQ and slot statistics.

    Raises:
        ValueError: The slot is outside the run, does not follow the previous
            downlink slot, or NFB traffic has an invalid arrival schedule.
    """
    if slot < 0 or slot >= p.num_slots:
        raise ValueError(f"slot {slot} is outside the simulation")
    if slot <= state.last_slot:
        raise ValueError(f"slot {slot} must follow slot {state.last_slot}")
    islot = slot + 1
    _advance_downlink_traffic(p, state, slot, arrivals, record_current=False)
    num_valid = islot - max(1, islot - p.window_sched + 1)
    p, state.link = _slot_schedule(
        p,
        state.link,
        drop.serving_cell,
        p.num_cells,
        num_valid,
        slot,
        SchedulerFeedback.from_reports(state.feedback.reports, direction="dl"),
        state.scheduler_model,
        state.link_adaptation_model,
        state.scheduler_decisions,
        state._scheduler_pool,
    )
    state.pf_weights[:, slot] = state.link.pf_average_tbs.cpu()
    _slot_accumulate_sched_stats(
        state.link,
        slot,
        traffic=state.traffic,
        num_cells=p.num_cells,
        num_layers=state.num_layers,
        num_ues_arr=state.num_ues,
        ru_factor=state.ru_factor,
        ue_sched_prbgs=state.ue_sched_prbgs,
        allocation_size_rbs=p.scheduler_allocation_size_rbs,
    )
    recv_prefetch = _make_slot_prefetch(
        state.link,
        p,
        drop.serving_cell,
        drop.strong_interferers,
        build_cov_groups=not _uses_batched_pass1(p),
    )
    previous_tbs = state.user_tbs.clone()
    processes = due_feedback_processes(getattr(p, "feedback_processes", ()), slot, "D")
    eligible_ues, ue_weak_cov_pwrs = _slot_eligibility(
        recv_prefetch,
        feedback_due=bool(processes),
        traffic=state.traffic,
        num_cells=p.num_cells,
        num_ues=p.num_ues,
        strong_sets=state.strong_sets,
        r_cov_pow_cell_nfb=drop.r_cov_pow_cell_nfb,
        r_cov_weak=drop.r_cov_weak,
    )
    receive_work = _DownlinkReceiveWork(eligible_ues, ue_weak_cov_pwrs, processes, recv_prefetch)
    state.link, harq_inputs, olla_feedback, feedback_updates = _slot_receive(
        slot,
        p,
        state,
        drop,
        receive_work,
        channel_model=channel_model,
        chunk=stream_chunk,
        generator=generator,
        channel_observer=channel_observer,
    )
    if feedback_updates:
        updated = run_due_feedback(
            getattr(p, "feedback_processes", ()),
            state.feedback.reports,
            slot=slot,
            slot_type="D",
            generate=lambda process, _: feedback_updates[process.source],
        )
        for source in updated:
            state.feedback.occasion_slots.setdefault(source, []).append(slot)
    tbs_list = _slot_harq_update(state.harq_model, state.link, p, harq_inputs)
    finish_file_scheduling(state.link, slot=slot)
    state.link_adaptation_model.olla.apply_feedback_batch(p, state.link.olla_offsets, olla_feedback)
    _slot_accumulate_kpis(
        p,
        state,
        islot,
        eligible_ues=eligible_ues,
        harq_inputs=harq_inputs,
        tbs_list=tbs_list,
        prev_tbs=previous_tbs,
        recv_prefetch=recv_prefetch,
    )
    # Delivered, not scheduled: HARQ has resolved this slot by now.
    state.scheduler_model.observe_delivered_tbs(p, state.link, state.user_tbs - previous_tbs, slot)
    state.last_slot = slot
    if state.traffic_history is not None:
        payload = state.link.traffic.payload_state
        assert isinstance(payload, FilePayloadState)
        state.traffic_history.record(payload, slot)

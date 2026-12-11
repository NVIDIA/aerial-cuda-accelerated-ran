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

"""Directional execution for an already-generated channel drop."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal, TypedDict

import torch

from .feedback.csirs import warmup_feedback
from .feedback.process import (
    CsiFeedbackReport,
    FeedbackProcess,
    due_feedback_processes,
    merge_feedback_reports,
)
from .feedback.state import FeedbackState
from .feedback.warmup import WarmupCallback, warmup_channel
from .results import FeedbackStats, LinkResults, RunMetadata, SchedulerStats, SimResults, TrialStats
from .scheduler.greedy.config import validate_srs_channel_runtime
from .scheduler.service_reporting import summarize_file_scheduling
from .sim import (
    DownlinkSlotRuntime,
    UplinkSlotRuntime,
    _advance_downlink_traffic,
    _finalize_nfb_latency,
    _make_ul_warmup_fn,
    _scheduler_worker_pool,
    initialize_downlink_slots,
    initialize_uplink_slots,
    run_downlink_slot,
    run_uplink_slot,
    update_uplink_feedback,
)
from .state import init_sim_state
from .traffic import ArrivalSchedule, ue_arrival
from .traffic.factory import tracks_file_payload
from .traffic.payload import FilePayloadState
from .traffic.results import snapshot_traffic

if TYPE_CHECKING:
    from .channel.model import ChannelDrop, ChannelModel, ChannelObserver
    from .sim_params import SimParams
    from .state import LinkState

__all__ = ["run_attached_simulation", "validate_public_run_config", "validate_run_config"]


class _DecisionFields(TypedDict, total=False):
    algorithm: str
    allocation_size_rbs: int
    max_spatial_layers: int
    eligible: torch.Tensor
    priority: torch.Tensor
    queue_position: torch.Tensor
    harq_pending: torch.Tensor
    transmission_state: torch.Tensor | None
    buffer_bits: torch.Tensor
    spatial_position: torch.Tensor
    process_id: torch.Tensor
    is_retransmission: torch.Tensor
    rank: torch.Tensor
    mcs: torch.Tensor
    tbs: torch.Tensor
    prb_start: torch.Tensor | None
    prb_length: torch.Tensor | None


def _slot_types(p: SimParams) -> tuple[str, ...]:
    if p.simulation_mode in {1, 2}:
        slot = "D" if p.direction == "dl" else "U"
        return (slot,) * p.num_slots
    frame = tuple(p.tdd_pattern)
    return tuple(frame[slot % len(frame)] for slot in range(p.num_slots))


def _validate_baseline_feedback_config(p: SimParams) -> None:
    """Require reciprocal beams and CSI-RS reports for baseline downlink."""
    if p.simulation_mode not in {3, 4, 5}:
        raise ValueError("the baseline scheduler requires TDD reciprocity for SRS beams")
    configured_sources = {process.source for process in p.feedback_processes}
    for source in ("csirs", "srs"):
        if source not in configured_sources:
            raise ValueError(
                f"the baseline scheduler requires a configured {source!r} feedback process"
            )
    if p.dl_report_source != "csirs":
        raise ValueError("the baseline scheduler requires dl_report_source='csirs'")


def validate_run_config(p: SimParams) -> None:
    """Validate configurations supported by the internal simulation engine.

    Args:
        p: Runtime simulation parameters, including resolved feedback processes,
            duplex mode, payload direction and scheduler settings.

    Returns:
        None. Supported configurations are left unchanged.

    Raises:
        ValueError: The selected scheduler lacks required feedback or reciprocity.
        NotImplementedError: The payload, traffic or feedback configuration is
            outside the supported internal simulation scope.
    """
    if p.scheduler.algorithm == "greedy":
        validate_srs_channel_runtime(p)
    if p.scheduler.algorithm == "baseline" and p.direction in {"dl", "both"}:
        _validate_baseline_feedback_config(p)
    if p.simulation_mode not in {3, 4, 5}:
        return
    if p.traffic_model and not tracks_file_payload(p, p.direction):
        raise NotImplementedError("TDD NFB traffic requires downlink greedy or baseline")
    if p.direction == "both" and any(
        process.source == "perfect" for process in p.feedback_processes
    ):
        raise NotImplementedError("bidirectional perfect feedback needs distinct source names")
    if p.direction in {"dl", "both"} and p.dl_report_source not in {"csirs", "perfect"}:
        raise NotImplementedError("reciprocal downlink scheduler reports are not implemented")
    if p.direction in {"ul", "both"} and p.ul_report_source not in {"srs", "perfect"}:
        raise NotImplementedError("reciprocal uplink scheduler reports are not implemented")
    if p.direction in {"ul", "both"} and p.harq.mode != "off":
        raise NotImplementedError("TDD uplink HARQ timing is not implemented")


def validate_public_run_config(p: SimParams) -> None:
    """Require engine support and completed validation for public simulation runs.

    Args:
        p: Runtime parameters specifying scheduler, feedback sources, traffic,
            duplexing, payload direction, and HARQ mode.

    Returns:
        None. Leaves the parameters unchanged.

    Raises:
        ValueError: The selected scheduler lacks required feedback or reciprocity.
        NotImplementedError: The configuration is unsupported or still restricted
            to internal integration tests.
    """
    validate_run_config(p)
    if p.direction in {"ul", "both"}:
        raise NotImplementedError("uplink simulation requires manual validation")


def _serving_channels(
    p: SimParams,
    channel_model: ChannelModel,
    states: list[list],
    serving_cell: torch.Tensor,
    slot: int,
    chunk: int | None,
) -> torch.Tensor:
    channels = None
    for ue_ids, h_chunk in channel_model.gen_slot_chunks(states, slot + 1, chunk=chunk):
        if channels is None:
            channels = h_chunk.new_empty((p.num_ues, *h_chunk.shape[2:]))
        ids = torch.as_tensor(ue_ids, dtype=torch.long, device=h_chunk.device)
        cells = serving_cell.to(h_chunk.device, dtype=torch.long)[ids]
        rows = torch.arange(ids.numel(), device=h_chunk.device)
        channels[ids] = h_chunk[rows, cells]
    if channels is None:
        raise ValueError("channel generator returned no UE chunks")
    return channels


def _scheduler_stats(stats: TrialStats, p: SimParams) -> SchedulerStats | None:
    if stats.pf_weights_history is None:
        return None
    if stats.olla_values is None:
        raise ValueError("scheduler statistics are missing final OLLA values")
    decisions = stats.scheduler_decisions
    decision_fields: _DecisionFields = {}
    if decisions is not None:
        decision_fields = {
            "algorithm": p.scheduler.algorithm,
            "allocation_size_rbs": getattr(p, "sched_alloc_size", p.scheduler_allocation_size_rbs),
            "max_spatial_layers": p.max_bs_rank,
            "eligible": decisions.eligible,
            "priority": decisions.priority,
            "queue_position": decisions.queue_position,
            "harq_pending": decisions.harq_pending,
            "transmission_state": decisions.transmission_state,
            "buffer_bits": decisions.buffer_bits,
            "spatial_position": decisions.spatial_position,
            "process_id": decisions.process_id,
            "is_retransmission": decisions.is_retransmission,
            "rank": decisions.rank,
            "mcs": decisions.mcs,
            "tbs": decisions.tbs,
            "prb_start": decisions.prb_start,
            "prb_length": decisions.prb_length,
        }
    return SchedulerStats(
        pf_weights=stats.pf_weights_history,
        ues_scheduled=(stats.num_ues.sum(dim=0) > 0).int(),
        olla_offset=stats.olla_values.detach().clone(),
        **decision_fields,
    )


def _link_results(
    direction: Literal["dl", "ul"],
    stats: TrialStats,
    p: SimParams,
    slot_types: tuple[str, ...],
) -> LinkResults:
    active_slot = "D" if direction == "dl" else "U"
    active = torch.tensor(
        [slot == active_slot for slot in slot_types],
        dtype=torch.bool,
        device=stats.cell_tbs.device,
    )
    traffic = stats.traffic
    if (
        traffic is not None
        and traffic.scheduling
        and traffic.scheduling[0] is not None
        and stats.scheduler_decisions is not None
    ):
        snapshot = summarize_file_scheduling(
            traffic.scheduling[0],
            stats.scheduler_decisions,
            stats.serving_cell,
            downlink_slots=active,
            allocation_size_rbs=p.scheduler_allocation_size_rbs,
            max_rbs_scheduled=p.max_rbs_scheduled,
        )
        traffic = replace(traffic, scheduling=(snapshot,))
    return LinkResults(
        direction=direction,
        user_tbs=stats.user_tbs.unsqueeze(0),
        cell_tbs=stats.cell_tbs.unsqueeze(0),
        num_layers=stats.num_layers.unsqueeze(0),
        num_ues=stats.num_ues.unsqueeze(0),
        active_slot_mask=active,
        serving_cell=stats.serving_cell.unsqueeze(0),
        ru_factor=None if stats.ru_factor is None else stats.ru_factor.unsqueeze(0),
        ue_sched_prbgs=(
            None if stats.ue_sched_prbgs is None else stats.ue_sched_prbgs.unsqueeze(0)
        ),
        scheduler=_scheduler_stats(stats, p),
        traffic=traffic,
    )


def _warmup_downlink(
    p: SimParams, drop: ChannelDrop, channel_model: ChannelModel, generator: torch.Generator | None
) -> dict[str, CsiFeedbackReport]:
    feedback_reports = {}
    for process in p.feedback_processes:
        if process.source not in {"csirs", "perfect"} or "D" not in process.slot_types:
            continue
        updates = {}

        def collect(
            p_: SimParams,
            ue: int,
            range_loss: torch.Tensor,
            channel: torch.Tensor,
            serving_cell: int,
            process: FeedbackProcess = process,
            updates: dict[int, CsiFeedbackReport] = updates,
        ) -> None:
            updates[ue] = warmup_feedback(
                p_,
                range_loss,
                channel,
                serving_cell,
                slot=-1,
                process=process,
                generator=generator,
            ).persisted()

        warmup_channel(p, drop, channel_model, feedback_fn=collect)
        feedback_reports[process.source] = merge_feedback_reports(
            None,
            updates,
            source=process.source,
            slot=-1,
            num_ues=p.num_ues,
        )
    return feedback_reports


def _warmup_uplink(
    p: SimParams, drop: ChannelDrop, channel_model: ChannelModel, *, sources: set[str] | None = None
) -> dict[str, CsiFeedbackReport]:
    assert drop.range_loss_ul is not None
    assert drop.tx_powers_ul is not None
    assert drop.r_cov_ul is not None
    feedback_reports = {}
    for process in p.feedback_processes:
        if process.source not in {"srs", "perfect"} or "U" not in process.slot_types:
            continue
        if sources is not None and process.source not in sources:
            continue
        updates = {}
        generate = _make_ul_warmup_fn(
            p,
            range_loss_ul=drop.range_loss_ul,
            tx_powers=drop.tx_powers_ul,
            r_cov_ul=drop.r_cov_ul,
            source=process.source,
            max_rank=process.max_rank,
        )

        def collect(
            p_: SimParams,
            ue: int,
            range_loss: torch.Tensor,
            channel: torch.Tensor,
            serving_cell: int,
            updates: dict[int, CsiFeedbackReport] = updates,
            generate: WarmupCallback[CsiFeedbackReport] = generate,
        ) -> None:
            updates[ue] = generate(p_, ue, range_loss, channel, serving_cell).persisted()

        warmup_channel(p, drop, channel_model, feedback_fn=collect)
        feedback_reports[process.source] = merge_feedback_reports(
            None,
            updates,
            source=process.source,
            slot=-1,
            num_ues=p.num_ues,
        )
    return feedback_reports


def _runtime_stats(
    runtime: DownlinkSlotRuntime | UplinkSlotRuntime,
    serving_cell: torch.Tensor,
    *,
    direction: Literal["dl", "ul"],
    num_slots: int,
    slot_duration: float,
) -> TrialStats:
    if direction == "dl":
        assert isinstance(runtime, DownlinkSlotRuntime)
        payload_state = runtime.link.traffic.payload_state
        assert payload_state is None or isinstance(payload_state, FilePayloadState)
        history = None
        if runtime.traffic_history is not None:
            history = runtime.traffic_history.finish(serving_cell)
        return TrialStats(
            user_tbs=runtime.user_tbs,
            cell_tbs=runtime.cell_tbs,
            num_layers=runtime.num_layers,
            num_ues=runtime.num_ues,
            serving_cell=serving_cell.clone(),
            scheduled_tbs=runtime.link.pf_average_tbs,
            ru_factor=runtime.ru_factor,
            ue_latency_slots=runtime.ue_latency_slots,
            ue_tx_tbs=runtime.ue_tx_tbs,
            pf_weights_history=runtime.pf_weights,
            ue_sched_prbgs=runtime.ue_sched_prbgs,
            scheduler_decisions=runtime.scheduler_decisions,
            olla_values=runtime.link.olla_offsets.detach().clone(),
            traffic=(
                None
                if payload_state is None
                else snapshot_traffic(
                    payload_state,
                    num_slots=num_slots,
                    slot_duration=slot_duration,
                    history=history,
                    context=runtime.traffic_context,
                )
            ),
        )
    return TrialStats(
        user_tbs=runtime.user_tbs,
        cell_tbs=runtime.cell_tbs,
        num_layers=runtime.num_layers,
        num_ues=runtime.num_ues,
        serving_cell=serving_cell.clone(),
        scheduled_tbs=runtime.link.pf_average_tbs,
        olla_values=runtime.link.olla_offsets.detach().clone(),
    )


def _validate_warmup_reports(
    p: SimParams,
    reports: Mapping[str, CsiFeedbackReport],
    *,
    downlink: bool,
    uplink: bool,
    srs_only: bool,
) -> None:
    for process in p.feedback_processes:
        expected = (
            (downlink and process.source in {"csirs", "perfect"} and "D" in process.slot_types)
            or (uplink and process.source in {"srs", "perfect"} and "U" in process.slot_types)
            or (srs_only and process.source == "srs")
        )
        if expected and process.source not in reports:
            raise ValueError(
                f"configured {process.source!r} feedback process produced no report during warmup"
            )


def _standalone_uplink_processes(p: SimParams) -> tuple[FeedbackProcess, ...]:
    """Return configured TDD sounding processes without an uplink payload runner."""
    if p.direction in {"ul", "both"} or p.simulation_mode not in {3, 4, 5}:
        return ()
    return tuple(process for process in p.feedback_processes if process.source == "srs")


def _initialize_feedback(
    p: SimParams,
    drop: ChannelDrop,
    channel_model: ChannelModel,
    feedback: FeedbackState,
    generator: torch.Generator | None,
) -> None:
    downlink = p.direction in {"dl", "both"}
    uplink = p.direction in {"ul", "both"}
    srs_only = bool(_standalone_uplink_processes(p))
    if downlink:
        feedback.reports.update(_warmup_downlink(p, drop, channel_model, generator))
    if uplink:
        feedback.reports.update(_warmup_uplink(p, drop, channel_model))
    elif srs_only:
        feedback.reports.update(_warmup_uplink(p, drop, channel_model, sources={"srs"}))
    _validate_warmup_reports(
        p,
        feedback.reports,
        downlink=downlink,
        uplink=uplink,
        srs_only=srs_only,
    )


@dataclass(frozen=True)
class _SlotRuntimes:
    downlink: DownlinkSlotRuntime | None
    uplink: UplinkSlotRuntime | None
    arrivals: ArrivalSchedule | None
    feedback: FeedbackState


def _prepare_slot_runtimes(
    p: SimParams, drop: ChannelDrop, channel_model: ChannelModel, generator: torch.Generator | None
) -> _SlotRuntimes:
    try:
        sim_state = init_sim_state(p, drop)
        _initialize_feedback(p, drop, channel_model, sim_state.feedback, generator)
    finally:
        drop.release_channel()
    dl = sim_state.downlink
    ul = sim_state.uplink

    downlink_runtime = None
    arrivals = None
    if dl is not None:
        downlink_runtime = initialize_downlink_slots(
            p,
            dl,
            drop.strong_interferers,
            feedback=sim_state.feedback,
        )
        arrivals = ue_arrival(p, generator=generator)
    uplink_runtime = None
    if ul is not None:
        assert drop.tx_powers_ul is not None
        assert drop.r_cov_ul is not None
        uplink_runtime = initialize_uplink_slots(
            p,
            ul,
            drop.serving_cell,
            drop.tx_powers_ul,
            drop.r_cov_ul,
            feedback=sim_state.feedback,
        )
    return _SlotRuntimes(downlink_runtime, uplink_runtime, arrivals, sim_state.feedback)


def _dispatch_uplink_slot(
    p: SimParams,
    drop: ChannelDrop,
    runtimes: _SlotRuntimes,
    *,
    slot: int,
    h_serving: torch.Tensor,
    sources: set[str] | None,
    generator: torch.Generator | None,
) -> None:
    """Run uplink payload reception or standalone feedback on the prepared serving channel."""
    assert drop.range_loss_ul is not None
    assert drop.tx_powers_ul is not None
    assert drop.r_cov_ul is not None
    if runtimes.uplink is not None:
        assert drop.r_cov_ul_weak is not None
        run_uplink_slot(
            p,
            runtimes.uplink,
            slot=slot,
            h_serving=h_serving,
            range_loss_ul=drop.range_loss_ul,
            r_cov_ul_weak=drop.r_cov_ul_weak,
            generator=generator,
        )
    else:
        update_uplink_feedback(
            p,
            slot=slot,
            h_serving=h_serving,
            serving_cell=drop.serving_cell,
            range_loss_ul=drop.range_loss_ul,
            tx_powers=drop.tx_powers_ul,
            feedback_covariance=drop.r_cov_ul[:, None].expand(-1, p.num_prbgs),
            feedback=runtimes.feedback,
            sources=sources,
        )


def _execute_slot_loop(
    p: SimParams,
    drop: ChannelDrop,
    channel_model: ChannelModel,
    runtimes: _SlotRuntimes,
    *,
    generator: torch.Generator | None,
    stream_chunk: int | None,
    progress: Callable[[Iterable[int]], Iterable[int]] | None,
    downlink_observer: Callable[[int, LinkState], None] | None = None,
    channel_observers: Mapping[int, ChannelObserver] | None = None,
) -> None:
    slot_types = _slot_types(p)
    slots: Iterable[int] = range(p.num_slots)
    if progress is not None:
        slots = progress(slots)
    h_ul = None
    h_ul_block = -1
    coherence = max(1, int(p.channel_coherence_slots))
    for slot in slots:
        slot_type = slot_types[slot]
        if slot_type != "D" and p.traffic_model and runtimes.downlink is not None:
            _advance_downlink_traffic(p, runtimes.downlink, slot, runtimes.arrivals)
        if slot_type == "D" and runtimes.downlink is not None:
            run_downlink_slot(
                p,
                runtimes.downlink,
                drop,
                slot=slot,
                arrivals=runtimes.arrivals,
                channel_model=channel_model,
                stream_chunk=stream_chunk,
                generator=generator,
                channel_observer=(
                    None if channel_observers is None else channel_observers.get(slot)
                ),
            )
            if downlink_observer is not None:
                downlink_observer(slot, runtimes.downlink.link)
        elif slot_type == "U":
            standalone_processes = due_feedback_processes(
                _standalone_uplink_processes(p), slot, slot_type
            )
            if runtimes.uplink is None and not standalone_processes:
                continue
            block = slot // coherence
            if h_ul is None or block != h_ul_block:
                h_ul = None
                h_ul = _serving_channels(
                    p,
                    channel_model,
                    drop.states,
                    drop.serving_cell,
                    slot,
                    stream_chunk,
                )
                h_ul_block = block
            _dispatch_uplink_slot(
                p,
                drop,
                runtimes,
                slot=slot,
                h_serving=h_ul,
                sources={process.source for process in standalone_processes},
                generator=generator,
            )


def _finalize_downlink_latency(p: SimParams, runtime: DownlinkSlotRuntime | None) -> None:
    if runtime is not None and getattr(runtime, "traffic", False):
        _finalize_nfb_latency(
            p,
            runtime.link,
            p.num_ues,
            p.num_slots,
            runtime.ue_latency_slots,
            runtime.ue_tx_tbs,
        )


def _collect_slot_stats(
    runtimes: _SlotRuntimes, serving_cell: torch.Tensor, *, num_slots: int, slot_duration: float
) -> tuple[TrialStats | None, TrialStats | None, FeedbackStats]:
    downlink_stats = None
    if runtimes.downlink is not None:
        downlink_stats = _runtime_stats(
            runtimes.downlink,
            serving_cell,
            direction="dl",
            num_slots=num_slots,
            slot_duration=slot_duration,
        )
    uplink_stats = None
    if runtimes.uplink is not None:
        uplink_stats = _runtime_stats(
            runtimes.uplink,
            serving_cell,
            direction="ul",
            num_slots=num_slots,
            slot_duration=slot_duration,
        )
    feedback_stats = FeedbackStats(
        occasion_slots={
            source: tuple(slots) for source, slots in runtimes.feedback.occasion_slots.items()
        }
    )
    return downlink_stats, uplink_stats, feedback_stats


def _run_slots(
    p: SimParams,
    drop: ChannelDrop,
    channel_model: ChannelModel,
    generator: torch.Generator | None,
    stream_chunk: int | None,
    progress: Callable[[Iterable[int]], Iterable[int]] | None,
    downlink_observer: Callable[[int, LinkState], None] | None = None,
    channel_observers: Mapping[int, ChannelObserver] | None = None,
) -> tuple[TrialStats | None, TrialStats | None, FeedbackStats]:
    validate_run_config(p)
    try:
        runtimes = _prepare_slot_runtimes(p, drop, channel_model, generator)
        with _scheduler_worker_pool(p, runtimes.downlink):
            _execute_slot_loop(
                p,
                drop,
                channel_model,
                runtimes,
                generator=generator,
                stream_chunk=stream_chunk,
                progress=progress,
                downlink_observer=downlink_observer,
                channel_observers=channel_observers,
            )
        _finalize_downlink_latency(p, runtimes.downlink)
        stats = _collect_slot_stats(
            runtimes, drop.serving_cell, num_slots=p.num_slots, slot_duration=p.slot_duration
        )
    finally:
        channel_model.release_slot_cache()
    return stats


def run_attached_simulation(
    p: SimParams,
    drop: ChannelDrop,
    channel_model: ChannelModel,
    *,
    generator: torch.Generator | None = None,
    stream_chunk: int | None = None,
    progress: Callable[[Iterable[int]], Iterable[int]] | None = None,
    seed: int | None = None,
    gen_drop_seconds: float | None = None,
    downlink_observer: Callable[[int, LinkState], None] | None = None,
    channel_observers: Mapping[int, ChannelObserver] | None = None,
) -> SimResults:
    """Run the configured direction against one existing channel drop.

    Args:
        p: Resolved radio, feedback, scheduler, and run parameters.
        drop: Generated channel state and per-UE attachment information.
        channel_model: Backend owning the drop and per-slot channel generation.
        generator: Optional generator for traffic and reception randomness.
        stream_chunk: Optional maximum number of UEs per generated channel chunk.
        progress: Optional callable wrapping the zero-based slot iterable.
        seed: Seed recorded in the returned run metadata, or ``None``.
        gen_drop_seconds: Optional measured drop-generation duration in seconds.
        downlink_observer: Optional callback receiving the zero-based slot and
            borrowed completed downlink LinkState after reception. Consumers must
            copy retained tensors and leave the live state unchanged.
        channel_observers: Optional mapping from zero-based slots to callbacks,
            each receiving its slot, global UE indices, and a borrowed raw complex chunk shaped
            ``(UE, cell, FFT bin, Rx port, Tx port)`` before estimation error.
            Consumers must copy retained values and leave the tensors unchanged.
            Unlisted slots do not generate channels solely for observation.

    Returns:
        SimResults: Directional delivered-bit and scheduling statistics with a
        leading size-one trial dimension, run metadata, and timings in seconds.

    Raises:
        ValueError: The feedback or scheduler configuration is inconsistent.
        NotImplementedError: The requested simulation combination is unsupported.
        MemoryError: A runtime allocation or history exceeds its memory budget.
    """
    t0 = time.perf_counter()
    validate_run_config(p)
    slot_types = _slot_types(p)
    metadata = RunMetadata(
        num_slots=p.num_slots,
        slot_duration=p.slot_duration,
        slot_types=slot_types,
        seed=seed,
    )
    downlink_stats, uplink_stats, feedback_stats = _run_slots(
        p,
        drop,
        channel_model,
        generator,
        stream_chunk,
        progress,
        downlink_observer,
        channel_observers,
    )
    results = SimResults(
        downlink=(
            None if downlink_stats is None else _link_results("dl", downlink_stats, p, slot_types)
        ),
        uplink=(None if uplink_stats is None else _link_results("ul", uplink_stats, p, slot_types)),
        feedback=feedback_stats,
        metadata=metadata,
        gen_drop_seconds=gen_drop_seconds,
    )
    results.run_seconds = time.perf_counter() - t0
    return results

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

"""Registered performance adapters and common campaign production."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace
from typing import Mapping

import torch

from aerial_lls.pdsch.catalogs.performance import pdsch_performance_case
from aerial_lls.runtime import ExecutionPolicy, ObservationKind, ObservationSpec
from aerial_lls.runtime.numerical_policy import active_optimization_backend

from .campaign import (
    CAMPAIGN_ADAPTERS,
    AcceptanceSpec,
    CampaignKind,
    CampaignObserverRef,
    CampaignPlan,
    CampaignWorkItem,
    CaptureSpec,
    FailureMode,
    NumericalOutcome,
    StateEvolution,
    SweepSpec,
)


@dataclass(frozen=True, slots=True)
class PerformancePointRequest:
    """Immutable Block-1 overlay for one resolved performance sweep."""

    task: object
    snr_offsets_db: tuple[float, ...]
    version: str
    legacy_slot_channel: bool
    pusch_channel_estimator: int | None = None
    srs_channel_estimator: int | None = None
    mcs_index: int | None = None

    def __post_init__(self) -> None:
        if not self.snr_offsets_db:
            raise ValueError("performance request requires an SNR point")


@dataclass(frozen=True, slots=True)
class PerformanceSweepResult:
    """Host-only counter envelope for one prepare-once sweep."""

    points: tuple[object, ...]
    measured_values: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.points or len(self.points) != len(self.measured_values):
            raise ValueError("performance sweep points and metrics must align")


@dataclass(frozen=True, slots=True)
class PerformanceReportRecord:
    """Ordered, host-only Block-3 projection for report consumers."""

    stage: str
    channel: str
    case_id: int
    result: PerformanceSweepResult
    accepted: tuple[bool, ...]
    graph_qualified: bool = True
    message: str = ""

    @property
    def campaign_passed(self) -> bool:
        return self.graph_qualified

    @property
    def verdicts(self) -> tuple[bool, ...]:
        if self.graph_qualified:
            return self.accepted
        return (False,) * len(self.accepted)


@dataclass(frozen=True, slots=True)
class CompatibilityPerformanceCase:
    """One legacy command row projected from the common campaign outcome."""

    task: object
    points: tuple[object, ...]
    accepted: tuple[bool, ...]
    output: str
    runtime_seconds: float


class _DiagnosticCollector:
    def __init__(self, policy: ExecutionPolicy) -> None:
        self.policy = policy
        self.device = torch.device(policy.device)
        self.counters: dict[str, int] = {}
        self.rng_final_offset: int | None = None
        if self.device.type == "cuda":
            torch.empty(0, device=self.device)
            torch.cuda.reset_peak_memory_stats(self.device.index)

    def merge(self, values: Mapping[str, int]) -> None:
        for name, value in values.items():
            self.counters[name] = self.counters.get(name, 0) + int(value)

    def finish(self):
        from aerial_lls.regression.applications.performance.run_perfsim import (
            PerformanceDiagnostics,
        )
        from aerial_lls.runtime.channel_graph_cache import (
            active_channel_graph_telemetry_snapshot,
        )

        channel_graph = active_channel_graph_telemetry_snapshot()
        if channel_graph is not None:
            self.merge(channel_graph.counters)

        if self.device.type == "cuda":
            peak_allocated = int(torch.cuda.max_memory_allocated(self.device.index))
            peak_reserved = int(torch.cuda.max_memory_reserved(self.device.index))
        else:
            peak_allocated = peak_reserved = 0
        return PerformanceDiagnostics(
            backend=active_optimization_backend(),
            rng_final_offset=self.rng_final_offset,
            peak_allocated_bytes=peak_allocated,
            peak_reserved_bytes=peak_reserved,
            telemetry_counters=tuple(sorted(self.counters.items())),
        )


def _catalog_snr_offsets(
    selected_snr_db: float,
    catalog_snr_db: float,
    point_offsets_db: tuple[float, ...],
) -> tuple[float, ...]:
    """Translate offsets around a selected SNR to the catalog's SNR origin."""

    shift = float(selected_snr_db) - float(catalog_snr_db)
    return tuple(shift + offset for offset in point_offsets_db)


def _request(value: object) -> PerformancePointRequest:
    if not isinstance(value, PerformancePointRequest):
        raise TypeError("performance adapter requires PerformancePointRequest")
    return value


def _result(
    request: PerformancePointRequest,
    *,
    snr_offset_db: float,
    trials: int,
    errors: int,
    rate: float,
    started: float,
    diagnostics: object,
    details: object | None = None,
    accepted: bool | None = None,
):
    from aerial_lls.regression.applications.performance.run_perfsim import (
        PerformanceResult,
    )

    return PerformanceResult(
        task=request.task,
        trials=int(trials),
        errors=int(errors),
        error_rate=float(rate),
        snr_offset_db=float(snr_offset_db),
        runtime_seconds=time.perf_counter() - started,
        diagnostics=diagnostics,
        details=details,
        accepted=accepted,
    )


def _measurements(**values: object) -> object:
    from aerial_lls.regression.applications.performance.run_perfsim import (
        PerformanceMeasurements,
    )

    return PerformanceMeasurements(**values)


def _sweep_outcome(
    results: list[object], measured: list[float], diagnostics: object
) -> NumericalOutcome:
    envelope = PerformanceSweepResult(tuple(results), tuple(measured))
    return NumericalOutcome(envelope, max(measured), diagnostics)


def _tber_counters(
    task: object,
    *,
    aggregate_blocks: int,
    aggregate_errors: int,
    per_user_blocks: object = (),
    per_user_errors: object = (),
) -> tuple[int, int, float]:
    """Project aggregate or worst-UE transport-block counters."""

    reduction = str(getattr(task, "tber_reduction", "aggregate"))
    if reduction == "aggregate":
        rate = aggregate_errors / aggregate_blocks if aggregate_blocks else 0.0
        return aggregate_blocks, aggregate_errors, rate
    if reduction != "worst-ue":
        raise ValueError(f"unsupported TBER reduction: {reduction}")

    blocks = (
        []
        if per_user_blocks is None
        else per_user_blocks.tolist()
        if isinstance(per_user_blocks, torch.Tensor)
        else list(per_user_blocks)
    )
    errors = (
        []
        if per_user_errors is None
        else per_user_errors.tolist()
        if isinstance(per_user_errors, torch.Tensor)
        else list(per_user_errors)
    )
    if not blocks or len(blocks) != len(errors):
        raise RuntimeError("worst-UE TBER requires aligned per-UE counters")
    if any(int(value) <= 0 for value in blocks):
        raise RuntimeError("worst-UE TBER requires positive per-UE TB counts")
    rates = [
        int(error) / int(total) for error, total in zip(errors, blocks, strict=True)
    ]
    worst = max(range(len(rates)), key=rates.__getitem__)
    return int(blocks[worst]), int(errors[worst]), float(rates[worst])


def _validate_active_rate(rate: torch.Tensor, *, metric: str, case_id: int) -> None:
    """Reject invalid selected rates before counters can obscure the value."""

    raw_rate = float(rate.item())
    if not math.isfinite(raw_rate) or not 0.0 <= raw_rate <= 1.0:
        raise ValueError(f"invalid active {metric} rate for case {case_id}: {raw_rate}")


def run_pusch_performance_point(
    resolved: object,
    policy: ExecutionPolicy,
    sweep: SweepSpec | None,
    capture: CaptureSpec,
) -> NumericalOutcome:
    del sweep, capture
    request = _request(resolved)
    task = request.task
    started = time.perf_counter()
    collector = _DiagnosticCollector(policy)
    from aerial_lls.pusch.catalogs.performance import pusch_performance_case
    from aerial_lls.sim import SimulationSession

    sessions: list[SimulationSession] = []

    def session_factory(selected_policy: ExecutionPolicy) -> SimulationSession:
        session = SimulationSession(selected_policy)
        sessions.append(session)
        return session

    case = pusch_performance_case(task.case_id)
    points = case.run(
        frames=task.frames,
        snr_offsets_db=_catalog_snr_offsets(
            task.required_snr_db,
            case.spec.required_snr_db,
            request.snr_offsets_db,
        ),
        policy=policy,
        session_factory=session_factory,
        plan_observer=lambda plan: collector.merge(plan.telemetry.snapshot().counters),
        resource_blocks=getattr(task, "pusch_resource_blocks", None),
        allocation_resource_blocks=getattr(task, "pusch_allocation_blocks", None),
        legacy_slot_channel=request.legacy_slot_channel,
        channel_estimator=request.pusch_channel_estimator,
        srs_channel_estimator=request.srs_channel_estimator,
        mcs_index=request.mcs_index,
    ).points
    for session in sessions:
        collector.merge(session.device_runtime.telemetry.snapshot().counters)
    if points and points[-1].accepted.slots:
        collector.rng_final_offset = int(
            points[-1].accepted.slots[-1].rng_final_offset.item()
        )
    diagnostics = collector.finish()
    results: list[object] = []
    measured: list[float] = []
    for offset, point in zip(request.snr_offsets_db, points, strict=True):
        catalog_failed = bool(case.acceptance.failed(point))
        rate = (
            point.csi1_ber
            if task.metric == "CSI1 BER"
            else point.csi2_ber
            if task.metric == "CSI2 BER"
            else point.tber
        )
        catalog_acceptance = bool(getattr(task, "catalog_acceptance", False))
        if not catalog_acceptance:
            _validate_active_rate(rate, metric=task.metric, case_id=task.case_id)
        if task.metric == "TBER" or catalog_acceptance:
            trials, errors, numeric_rate = _tber_counters(
                task,
                aggregate_blocks=int(point.transport_blocks.item()),
                aggregate_errors=int(point.transport_block_errors.item()),
                per_user_blocks=getattr(point, "per_user_transport_blocks", ()),
                per_user_errors=getattr(point, "per_user_transport_block_errors", ()),
            )
        else:
            trials = int(point.transport_blocks.item())
            errors = round(float(rate.item()) * trials)
            numeric_rate = errors / trials if trials else 0.0
        results.append(
            _result(
                request,
                snr_offset_db=offset,
                trials=trials,
                errors=errors,
                rate=numeric_rate,
                started=started,
                diagnostics=diagnostics,
                accepted=(not catalog_failed if catalog_acceptance else None),
                details=_measurements(
                    snr_db=float(point.snr_db),
                    cber=float(point.cber.item()),
                    tber=(
                        numeric_rate
                        if task.metric == "TBER"
                        else float(point.tber.item())
                    ),
                    csi1_ber=float(point.csi1_ber.item()),
                    csi2_ber=float(point.csi2_ber.item()),
                    cfo_error_hz=float(point.cfo_error_hz.item()),
                    timing_error_microseconds=float(
                        point.timing_error_microseconds.item()
                    ),
                    sinr_measurement_db=float(point.sinr_measurement_db.item()),
                    post_eq_sinr_measurement_db=float(
                        point.post_eq_sinr_measurement_db.item()
                    ),
                    dmrs_evm_post_eq_sinr_db=float(
                        point.dmrs_evm_post_eq_sinr_db.item()
                    ),
                    data_evm_post_eq_sinr_db=float(
                        point.data_evm_post_eq_sinr_db.item()
                    ),
                    sinr_error_db=float(point.sinr_error_db.item()),
                    post_eq_sinr_error_db=float(point.post_eq_sinr_error_db.item()),
                    channel_estimation_nmse_db=float(
                        point.channel_estimation_nmse_db.item()
                    ),
                    code_blocks=int(point.code_blocks.item()),
                    code_block_errors=int(point.code_block_errors.item()),
                    transport_blocks=trials,
                    transport_block_errors=errors,
                ),
            )
        )
        measured.append(float(catalog_failed) if catalog_acceptance else numeric_rate)
    return _sweep_outcome(results, measured, diagnostics)


def run_pdsch_performance_point(
    resolved: object,
    policy: ExecutionPolicy,
    sweep: SweepSpec | None,
    capture: CaptureSpec,
) -> NumericalOutcome:
    del sweep, capture
    request = _request(resolved)
    task = request.task
    started = time.perf_counter()
    collector = _DiagnosticCollector(policy)
    case = pdsch_performance_case(task.case_id)
    points = case.run(
        frames=task.frames,
        snr_offsets_db=_catalog_snr_offsets(
            task.required_snr_db,
            case.row.required_snr_db,
            request.snr_offsets_db,
        ),
        policy=policy,
        telemetry_observer=collector.merge,
        regression_mode=True,
        srs_channel_estimator=request.srs_channel_estimator,
        mcs_index=request.mcs_index,
    ).points
    diagnostics = collector.finish()
    results = []
    for offset, point in zip(request.snr_offsets_db, points, strict=True):
        trials, errors, tber = _tber_counters(
            task,
            aggregate_blocks=int(point.transport_blocks),
            aggregate_errors=int(point.transport_block_errors),
            per_user_blocks=getattr(point, "per_user_transport_blocks", ()),
            per_user_errors=getattr(point, "per_user_transport_block_errors", ()),
        )
        results.append(
            _result(
                request,
                snr_offset_db=offset,
                trials=trials,
                errors=errors,
                rate=tber,
                started=started,
                diagnostics=diagnostics,
                details=_measurements(
                    cber=(
                        None
                        if getattr(point, "cber", None) is None
                        else float(point.cber)
                    ),
                    tber=tber,
                    snr_db=float(
                        getattr(
                            point,
                            "snr_db",
                            float(task.required_snr_db) + float(offset),
                        )
                    ),
                    code_blocks=int(getattr(point, "code_blocks", 0)),
                    code_block_errors=int(getattr(point, "code_block_errors", 0)),
                    transport_blocks=trials,
                    transport_block_errors=errors,
                ),
            )
        )
    return _sweep_outcome(
        results, [float(value.error_rate) for value in results], diagnostics
    )


def run_pucch_performance_point(
    resolved: object,
    policy: ExecutionPolicy,
    sweep: SweepSpec | None,
    capture: CaptureSpec,
) -> NumericalOutcome:
    del sweep, capture
    request = _request(resolved)
    task = request.task
    started = time.perf_counter()
    collector = _DiagnosticCollector(policy)
    from aerial_lls.pucch import resolve_performance_case
    from aerial_lls.pucch.performance import PucchPerformancePlan

    captured = []
    for offset in request.snr_offsets_db:
        config = resolve_performance_case(
            task.case_id,
            format_type=int(task.pucch_format),
            test_mode=int(task.pucch_mode),
            frames=task.frames,
            snr_offset_db=offset,
            version=request.version,
            legacy_slot_channel=request.legacy_slot_channel,
        )
        plan = PucchPerformancePlan(config, policy)
        try:
            value = plan.run(None)
            collector.merge(plan.telemetry.snapshot().counters)
            if plan._stream is not None:
                collector.rng_final_offset = int(plan._stream.offset.item())
            captured.append((offset, value))
        finally:
            plan.close()
    diagnostics = collector.finish()
    results = [
        _result(
            request,
            snr_offset_db=offset,
            trials=int(value.total),
            errors=int(value.errors),
            rate=float(value.error_rate),
            started=started,
            diagnostics=diagnostics,
            details=_measurements(
                timing_error_microseconds=(float(value.timing_rmse_seconds) * 1e6),
                sinr_error_db=float(value.sinr_rmse_db),
            ),
        )
        for offset, value in captured
    ]
    return _sweep_outcome(
        results, [float(value.error_rate) for value in results], diagnostics
    )


def run_prach_performance_point(
    resolved: object,
    policy: ExecutionPolicy,
    sweep: SweepSpec | None,
    capture: CaptureSpec,
) -> NumericalOutcome:
    del sweep, capture
    request = _request(resolved)
    task = request.task
    started = time.perf_counter()
    collector = _DiagnosticCollector(policy)
    from aerial_lls.prach import resolve_performance_case
    from aerial_lls.prach.performance import PrachPerformancePlan

    captured = []
    for offset in request.snr_offsets_db:
        config = resolve_performance_case(
            task.case_id,
            frames=task.frames,
            snr_offset_db=offset,
            false_detection=task.false_detection,
        )
        if task.prach_threshold is not None:
            config = replace(
                config,
                occasion=replace(
                    config.occasion,
                    force_threshold=float(task.prach_threshold),
                ),
            )
        plan = PrachPerformancePlan(config, policy)
        try:
            value = plan.run(None)
            collector.merge(plan.telemetry.snapshot().counters)
            if plan._noise_stream is not None:
                collector.rng_final_offset = int(plan._noise_stream.offset.item())
            captured.append((offset, value))
        finally:
            plan.close()
    diagnostics = collector.finish()
    results = []
    for offset, value in captured:
        errors = int(
            (value.false_count if task.false_detection else value.miss_count).item()
        )
        trials = int(value.total_count.item())
        rate = errors / trials
        results.append(
            _result(
                request,
                snr_offset_db=offset,
                trials=trials,
                errors=errors,
                rate=rate,
                started=started,
                diagnostics=diagnostics,
                details=_measurements(
                    pfd=float(value.false_count.item()) / trials,
                    pmd=float(value.miss_count.item()) / trials,
                ),
            )
        )
    return _sweep_outcome(
        results, [float(value.error_rate) for value in results], diagnostics
    )


def run_srs_performance_point(
    resolved: object,
    policy: ExecutionPolicy,
    sweep: SweepSpec | None,
    capture: CaptureSpec,
) -> NumericalOutcome:
    """Execute one SRS detection point through the shared result envelope."""

    del sweep, capture
    request = _request(resolved)
    task = request.task
    started = time.perf_counter()
    collector = _DiagnosticCollector(policy)
    from aerial_lls.srs.catalogs.performance import srs_performance_case

    points = (
        srs_performance_case(task.case_id)
        .run(
            frames=task.frames,
            snr_offsets_db=request.snr_offsets_db,
            channel_type=task.srs_channel or "AWGN",
            policy=policy,
        )
        .points
    )
    diagnostics = collector.finish()
    results = []
    for offset, point in zip(request.snr_offsets_db, points, strict=True):
        errors = int(not point.detected)
        results.append(
            _result(
                request,
                snr_offset_db=offset,
                trials=1,
                errors=errors,
                rate=float(errors),
                started=started,
                diagnostics=diagnostics,
                details=_measurements(
                    detected=bool(point.detected),
                    snr_error_db=float(point.snr_error_db),
                    timing_error_microseconds=float(point.timing_error_microseconds),
                    hest_error_db=float(point.hest_error_db),
                ),
            )
        )
    return _sweep_outcome(
        results, [float(value.error_rate) for value in results], diagnostics
    )


_MODULE = __name__
PERFORMANCE_ADAPTERS = {
    channel: CAMPAIGN_ADAPTERS.register(
        f"performance.{channel}",
        _MODULE,
        f"run_{channel}_performance_point",
    )
    for channel in ("pusch", "pdsch", "pucch", "prach", "srs")
}


def observe_performance_result(item, execution) -> object:
    """Block-3 projection for an accepted performance result."""

    if not execution.succeeded or execution.outcome is None:
        raise RuntimeError(
            f"numerical performance execution failed: "
            f"{execution.error_type}: {execution.error_message}"
        )
    result = execution.outcome.value
    if not isinstance(result, PerformanceSweepResult):
        raise TypeError("performance observer requires PerformanceSweepResult")
    accepted = tuple(item.acceptance.accepts(value) for value in result.measured_values)
    diagnostics = execution.outcome.diagnostics
    graph_qualified = True
    if item.execution_policy.require_graph:
        graph_qualified = bool(
            diagnostics is not None
            and diagnostics.graph_capture_count > 0
            and diagnostics.graph_replay_count > 0
        )
    return PerformanceReportRecord(
        stage=item.stage,
        channel=str(item.channel),
        case_id=int(result.points[0].task.case_id),
        result=result,
        accepted=accepted,
        graph_qualified=graph_qualified,
        message=(
            "required CUDA graph evidence has no capture or replay"
            if not graph_qualified
            else ""
        ),
    )


PERFORMANCE_OBSERVER = CampaignObserverRef(
    name="performance-result",
    kind=ObservationKind.PERFORMANCE,
    module=_MODULE,
    function="observe_performance_result",
)


def _validate_performance_task_alignment(
    tasks: tuple[object, ...],
    point_offsets: tuple[float, ...] | None,
    stages: tuple[str, ...] | None,
    execution_policies: tuple[ExecutionPolicy, ...] | None,
    dependencies: tuple[tuple[str, ...], ...] | None,
) -> None:
    """Validate one-to-one alignment of optional performance-task metadata in the existing priority order."""
    if point_offsets is not None and len(point_offsets) != len(tasks):
        raise ValueError("point_offsets must align one-for-one with tasks")
    if stages is not None and len(stages) != len(tasks):
        raise ValueError("stages must align one-for-one with tasks")
    if execution_policies is not None and len(execution_policies) != len(tasks):
        raise ValueError("execution_policies must align one-for-one with tasks")
    if dependencies is not None and len(dependencies) != len(tasks):
        raise ValueError("dependencies must align one-for-one with tasks")


def performance_campaign_plan(
    tasks: tuple[object, ...],
    *,
    execution_policy: ExecutionPolicy,
    execution_policies: tuple[ExecutionPolicy, ...] | None = None,
    observation: ObservationSpec,
    snr_offsets: Mapping[tuple[int, str, int], float] | None = None,
    point_offsets: tuple[float, ...] | None = None,
    stages: tuple[str, ...] | None = None,
    dependencies: tuple[tuple[str, ...], ...] | None = None,
    version: str = "38.104.v16.4",
    legacy_slot_channel: bool = False,
    pusch_channel_estimator: int | None = None,
    srs_channel_estimator: int | None = None,
    mcs_index: int | None = None,
    identity: str = "performance",
    failure_mode: FailureMode = FailureMode.COLLECT_ALL,
) -> CampaignPlan:
    """Resolve performance tasks into one immutable execution-unit plan.

    Args:
        tasks: Selected channel performance tasks.
        execution_policy: Default execution policy.
        execution_policies: Optional per-task policies.
        observation: Result-observation specification.
        snr_offsets: Optional offsets keyed by family, channel, and case.
        point_offsets: Optional per-task SNR offsets.
        stages: Optional per-task stage labels.
        dependencies: Optional per-task stage dependencies.
        version: Conformance specification version.
        legacy_slot_channel: Use the legacy slot-channel realization.
        pusch_channel_estimator: ``1`` for MMSE, ``2`` for RKHS, or ``4`` for DFT PUSCH
            estimation, applicable to non-Mode-7 PUSCH tasks.
        srs_channel_estimator: ``0`` for MMSE, ``1`` for RKHS, or ``2`` for DFT SRS
            estimation, applicable to Mode-7 mMIMO tasks.
        mcs_index: Optional table-2 MCS override for Group-2 mMIMO tasks.
        identity: Campaign identity label.
        failure_mode: Failure handling policy.

    Returns:
        The immutable campaign plan.

    Raises:
        ValueError: If a per-task override is not aligned with ``tasks``.

    Examples:
        ``performance_campaign_plan(tasks, execution_policy=policy,
        observation=observation, pusch_channel_estimator=2)``
    """

    offsets = dict(snr_offsets or {})
    _validate_performance_task_alignment(
        tasks=tasks,
        point_offsets=point_offsets,
        stages=stages,
        execution_policies=execution_policies,
        dependencies=dependencies,
    )
    grouped: list[
        tuple[object, str, ExecutionPolicy, tuple[str, ...], list[float]]
    ] = []
    group_index: dict[tuple[object, ...], int] = {}
    for index, task in enumerate(tasks):
        key = (int(task.family_id), str(task.channel), int(task.case_id))
        offset = float(
            point_offsets[index] if point_offsets is not None else offsets.get(key, 0.0)
        )
        stage = stages[index] if stages is not None else f"family-{task.family_id}"
        policy = (
            execution_policies[index]
            if execution_policies is not None
            else execution_policy
        )
        item_dependencies = dependencies[index] if dependencies is not None else ()
        group_key = (
            task,
            stage,
            policy,
            item_dependencies,
        )
        existing = group_index.get(group_key)
        if existing is None:
            group_index[group_key] = len(grouped)
            grouped.append((task, stage, policy, item_dependencies, [offset]))
        else:
            grouped[existing][4].append(offset)

    items = []
    for index, (task, stage, policy, item_dependencies, raw_points) in enumerate(
        grouped
    ):
        points = tuple(raw_points)
        state = (
            StateEvolution.LEGACY_SLOT_RESET
            if legacy_slot_channel
            else StateEvolution.CONTINUOUS
        )
        items.append(
            CampaignWorkItem(
                identity=(
                    f"{identity}:{task.family_id}:{task.channel}:"
                    f"{task.case_id}:" + ",".join(f"{value:+g}" for value in points)
                ),
                stage=stage,
                channel=str(task.channel),
                kind=CampaignKind.PERFORMANCE,
                resolved=PerformancePointRequest(
                    task=task,
                    snr_offsets_db=points,
                    version=version,
                    legacy_slot_channel=legacy_slot_channel,
                    pusch_channel_estimator=pusch_channel_estimator,
                    srs_channel_estimator=srs_channel_estimator,
                    mcs_index=mcs_index,
                ),
                execution_policy=policy,
                observation=observation,
                sweep=SweepSpec(
                    axis="snr-offset-db",
                    points=points,
                    frames=int(task.frames),
                    plan_lifetime="signature",
                    state_evolution=state,
                ),
                capture=CaptureSpec(
                    performance_counters=(str(task.metric),),
                    diagnostics=True,
                ),
                acceptance=AcceptanceSpec(
                    metric=(
                        "catalog verdict"
                        if bool(getattr(task, "catalog_acceptance", False))
                        else str(task.metric)
                    ),
                    threshold=(
                        0.0
                        if bool(getattr(task, "catalog_acceptance", False))
                        else float(task.target)
                    ),
                    strict=(
                        False
                        if bool(getattr(task, "catalog_acceptance", False))
                        else bool(task.strict_target)
                    ),
                ),
                dependencies=item_dependencies,
                affinity_key=f"{task.channel}:{task.case_id}",
                resource_class=(
                    "mmimo" if int(task.family_id) in (21, 22) else str(task.channel)
                ),
                presentation_index=index,
                adapter=PERFORMANCE_ADAPTERS[str(task.channel)],
                observers=(PERFORMANCE_OBSERVER,),
            )
        )
    return CampaignPlan(identity, tuple(items), failure_mode)


def run_performance_compatibility_campaign(
    tasks: tuple[object, ...],
    offsets_by_task: tuple[tuple[float, ...], ...],
    *,
    execution_policy: ExecutionPolicy,
    workers: int,
    version: str = "38.104.v16.4",
    legacy_slot_channel: bool = False,
    identity: str = "legacy-performance",
) -> tuple[CompatibilityPerformanceCase, ...]:
    """Run a legacy facade through the registered scheduler and observers.

    The facade remains responsible only for parsing and report-shape
    projection.  It cannot construct a worker pool or invoke channel numerics.
    """

    if len(tasks) != len(offsets_by_task):
        raise ValueError("performance tasks and SNR sweeps must align")
    flattened_tasks: list[object] = []
    flattened_offsets: list[float] = []
    stages: list[str] = []
    for index, (task, offsets) in enumerate(zip(tasks, offsets_by_task, strict=True)):
        if not offsets:
            raise ValueError("performance compatibility sweep must not be empty")
        for offset in offsets:
            flattened_tasks.append(task)
            flattened_offsets.append(float(offset))
            stages.append(f"compatibility-{index}")
    observation = ObservationSpec(
        kinds=(ObservationKind.PERFORMANCE,),
        host_materialize=True,
        queue_capacity=max(2, 2 * workers),
        destinations_managed_by_consumers=True,
    )
    plan = performance_campaign_plan(
        tuple(flattened_tasks),
        execution_policy=execution_policy,
        observation=observation,
        point_offsets=tuple(flattened_offsets),
        stages=tuple(stages),
        version=version,
        legacy_slot_channel=legacy_slot_channel,
        identity=identity,
    )
    from .campaign import CampaignScheduler

    outcome = CampaignScheduler(
        workers, native_threads=execution_policy.torch_threads
    ).run(plan)
    projected: list[CompatibilityPerformanceCase] = []
    for work in outcome.work:
        if work.status == "CANCELLED" or work.value is None:
            raise RuntimeError(
                f"performance work {work.identity} failed: {work.error or work.status}"
            )
        record = dict(work.observations).get("performance-result")
        if not isinstance(record, PerformanceReportRecord):
            raise RuntimeError(f"performance observation {work.identity} is missing")
        projected.append(
            CompatibilityPerformanceCase(
                task=record.result.points[0].task,
                points=record.result.points,
                accepted=record.verdicts,
                output=work.output,
                runtime_seconds=work.runtime_seconds,
            )
        )
    return tuple(projected)


__all__ = [
    "CompatibilityPerformanceCase",
    "PERFORMANCE_ADAPTERS",
    "PERFORMANCE_OBSERVER",
    "PerformanceReportRecord",
    "PerformancePointRequest",
    "PerformanceSweepResult",
    "observe_performance_result",
    "performance_campaign_plan",
    "run_performance_compatibility_campaign",
    "run_pdsch_performance_point",
    "run_prach_performance_point",
    "run_pucch_performance_point",
    "run_pusch_performance_point",
    "run_srs_performance_point",
]

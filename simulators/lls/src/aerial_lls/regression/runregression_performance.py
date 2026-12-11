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

"""Immutable ``runRegression`` performance campaign and report projection."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Mapping

from aerial_lls.pdsch.catalogs.performance import pdsch_performance_case
from aerial_lls.prach import performance_case_ids as prach_performance_case_ids
from aerial_lls.prach import resolve_performance_case as resolve_prach_case
from aerial_lls.pucch import performance_selection as pucch_performance_selection
from aerial_lls.pucch import resolve_performance_case as resolve_pucch_case
from aerial_lls.pusch import FULL_PERFORMANCE_CASES, performance_case_spec
from aerial_lls.pusch.catalogs.performance import pusch_performance_case
from aerial_lls.regression.applications.performance.run_perfsim import (
    PerformanceResult,
    PerformanceTask,
)
from aerial_lls.runtime import ExecutionPolicy, ObservationKind, ObservationSpec
from aerial_lls.srs import performance_case_ids as srs_performance_case_ids
from aerial_lls.srs import resolve_performance_case as resolve_srs_case

from .campaign import (
    CampaignOutcome,
    CampaignPlan,
    FailureMode,
    summarize_work_timing,
)
from .performance_campaign import (
    PerformanceReportRecord,
    performance_campaign_plan,
)
from .regression_profile import CaseSelection, CoverageProfile


@dataclass(frozen=True, slots=True)
class RunRegressionPerformancePlan:
    """Block-1 product plus the deterministic legacy report destinations."""

    campaign: CampaignPlan
    report_root: Path


def _selected_cases(
    selection: CaseSelection,
    available: tuple[int, ...],
    *,
    exclude_from_full: frozenset[int] = frozenset(),
) -> tuple[int, ...]:
    available_set = set(available)
    if isinstance(selection, str):
        if selection not in {"full", "compact", "selected"}:
            raise ValueError(f"unsupported performance selection {selection!r}")
        return tuple(value for value in available if value not in exclude_from_full)
    requested = (selection,) if isinstance(selection, int) else selection
    unknown = tuple(value for value in requested if value not in available_set)
    if unknown:
        raise ValueError(f"performance case {unknown[0]} is not available")
    requested_set = set(requested)
    return tuple(value for value in available if value in requested_set)


def _pusch_task(
    case_id: int,
    family_id: int,
    family: str,
    *,
    frames: int,
) -> PerformanceTask:
    case = pusch_performance_case(case_id)
    acceptance = case.acceptance
    return PerformanceTask(
        family_id=family_id,
        channel="pusch",
        case_id=case_id,
        family=family,
        metric=acceptance.metric,
        target=acceptance.maximum_error_rate,
        required_snr_db=case.spec.required_snr_db,
        trials_per_frame=1,
        frames=frames,
        pusch_mode=case.spec.mode,
        catalog_acceptance=True,
        strict_target=7701 <= case_id <= 7748,
    )


def _append_runregression_normal_pusch_tasks(profile, selected, family_id):
    """Append normal PUSCH tasks and advance the authored family index."""
    for mode, selection in profile.perf.pusch:
        available = tuple(
            (
                value
                for value in FULL_PERFORMANCE_CASES
                if performance_case_spec(value).mode == mode
            )
        )
        cases = _selected_cases(
            selection,
            available,
            exclude_from_full=frozenset({7992}) if mode == 0 else frozenset(),
        )
        stage = f"normal:pusch:mode-{mode}:batch-{family_id}"
        selected.extend(
            (
                (_pusch_task(case, family_id, f"mode {mode}", frames=1), stage)
                for case in cases
            )
        )
        family_id += 1
    return family_id


def _append_runregression_normal_pucch_tasks(profile, selected, family_id):
    """Append normal PUCCH tasks and advance the authored family index."""
    from aerial_lls.regression.applications.performance.testPerformance_pucch import (
        _allowed,
    )

    for fmt, mode, selection in profile.perf.pucch:
        available = tuple(pucch_performance_selection(fmt, mode))
        cases = _selected_cases(selection, available)
        stage = f"normal:pucch:format-{fmt}:mode-{mode}"
        for case_id in cases:
            config = resolve_pucch_case(case_id, format_type=fmt, test_mode=mode)
            selected.append(
                (
                    PerformanceTask(
                        family_id=family_id,
                        channel="pucch",
                        case_id=case_id,
                        family=f"format {fmt} mode {mode}",
                        metric="error rate",
                        target=float(_allowed(fmt, mode)),
                        required_snr_db=config.row.required_snr_db,
                        trials_per_frame=1,
                        frames=1,
                        pucch_format=fmt,
                        pucch_mode=mode,
                    ),
                    stage,
                )
            )
        family_id += 1
    return family_id


def _append_runregression_normal_prach_tasks(profile, selected, family_id):
    """Append normal PRACH tasks and advance the authored family index."""
    available = tuple(prach_performance_case_ids())
    for false_detection, selection in profile.perf.prach:
        cases = _selected_cases(selection, available)
        metric = "PFD" if false_detection else "PMD"
        target = 0.01 if false_detection else 0.001
        stage = f"normal:prach:{metric.lower()}"
        for case_id in cases:
            config = resolve_prach_case(case_id)
            selected.append(
                (
                    PerformanceTask(
                        family_id=family_id,
                        channel="prach",
                        case_id=case_id,
                        family="false-preamble detection"
                        if false_detection
                        else "missed-preamble detection",
                        metric=metric,
                        target=target,
                        required_snr_db=config.row.required_snr_db,
                        trials_per_frame=1,
                        frames=1,
                        false_detection=bool(false_detection),
                    ),
                    stage,
                )
            )
        family_id += 1
    return family_id


def _append_runregression_normal_srs_tasks(profile, selected, family_id):
    """Append normal SRS tasks and advance the authored family index."""
    available = tuple(srs_performance_case_ids())
    for channel_type, selection in profile.perf.srs:
        cases = _selected_cases(selection, available)
        stage = f"normal:srs:{channel_type.lower()}"
        for case_id in cases:
            config = resolve_srs_case(case_id)
            selected.append(
                (
                    PerformanceTask(
                        family_id=family_id,
                        channel="srs",
                        case_id=case_id,
                        family=f"{channel_type} detection",
                        metric="detection failure",
                        target=0.0,
                        required_snr_db=config.row.required_snr_db,
                        trials_per_frame=1,
                        frames=1,
                        srs_channel=channel_type,
                    ),
                    stage,
                )
            )
        family_id += 1
    return family_id


def _append_runregression_bler_tasks(profile, selected) -> None:
    """Append each authored PUSCH BLER curve point in its original order."""
    for curve_index, (case_id, mode, offsets) in enumerate(profile.perf.pusch_bler):
        for offset in offsets:
            selected.append(
                (
                    _pusch_task(
                        case_id, 300 + curve_index, f"mode {mode} BLER", frames=10
                    ),
                    float(offset),
                    f"bler:pusch:tc-{case_id}",
                    "bler",
                )
            )


def _append_runregression_mmimo_tasks(profile, channels, selected) -> None:
    """Append selected PUSCH and PDSCH mMIMO performance tasks."""
    if "pusch" in channels:
        for case_id in profile.perf.mmimo.pusch_cases:
            selected.append(
                (
                    _pusch_task(
                        case_id, 400, "mode 7 mMIMO", frames=profile.perf.mmimo.frames
                    ),
                    float(profile.perf.mmimo.snr_offset),
                    "mmimo:pusch",
                    "mmimo",
                )
            )
    if "pdsch" in channels:
        for case_id in profile.perf.mmimo.pdsch_cases:
            case = pdsch_performance_case(case_id)
            selected.append(
                (
                    PerformanceTask(
                        family_id=401,
                        channel="pdsch",
                        case_id=case_id,
                        family="mode 7 mMIMO",
                        metric="TBER",
                        target=case.maximum_tber,
                        required_snr_db=case.row.required_snr_db,
                        trials_per_frame=1,
                        frames=profile.perf.mmimo.frames,
                        strict_target=3701 <= case_id <= 3764,
                    ),
                    float(profile.perf.mmimo.snr_offset),
                    "mmimo:pdsch",
                    "mmimo",
                )
            )


def _normal_tasks(
    profile: CoverageProfile,
    channels: frozenset[str],
) -> tuple[tuple[PerformanceTask, str], ...]:
    selected: list[tuple[PerformanceTask, str]] = []
    family_id = 100
    if "pusch" in channels:
        family_id = _append_runregression_normal_pusch_tasks(
            profile, selected, family_id
        )
    if "pucch" in channels:
        family_id = _append_runregression_normal_pucch_tasks(
            profile, selected, family_id
        )
    if "prach" in channels:
        family_id = _append_runregression_normal_prach_tasks(
            profile, selected, family_id
        )
    if "srs" in channels:
        family_id = _append_runregression_normal_srs_tasks(profile, selected, family_id)
    return tuple(selected)


def build_runregression_performance_plan(
    profile: CoverageProfile,
    *,
    selected_channels: tuple[str, ...],
    performance_groups: tuple[str, ...],
    execution_policy: ExecutionPolicy,
    group_policies: Mapping[str, ExecutionPolicy] | None,
    report_root: Path,
    version: str = "38.104.v16.4",
    legacy_slot_channel: bool = True,
) -> RunRegressionPerformancePlan:
    """Resolve one channel's normal, BLER, and mMIMO campaign DAG."""

    if len(selected_channels) != 1:
        raise ValueError("runRegression performance plans require exactly one channel")

    channels = frozenset(selected_channels)
    selected: list[tuple[PerformanceTask, float, str, str]] = []
    if "normal" in performance_groups:
        selected.extend(
            (task, 0.0, stage, "normal")
            for task, stage in _normal_tasks(profile, channels)
        )
    if "bler" in performance_groups and "pusch" in channels:
        _append_runregression_bler_tasks(profile, selected)
    if "mmimo" in performance_groups:
        _append_runregression_mmimo_tasks(profile, channels, selected)
    if not selected:
        raise ValueError("runRegression performance selection is empty")

    policies = dict(group_policies or {})
    tasks = tuple(value[0] for value in selected)
    offsets = tuple(value[1] for value in selected)
    stages = tuple(value[2] for value in selected)
    groups = tuple(value[3] for value in selected)
    item_policies = tuple(policies.get(group, execution_policy) for group in groups)
    observation = ObservationSpec(
        kinds=(ObservationKind.PERFORMANCE,),
        output_root=report_root,
        host_materialize=True,
        queue_capacity=max(2, 2 * len(selected_channels)),
        destinations_managed_by_consumers=True,
    )
    campaign = performance_campaign_plan(
        tasks,
        execution_policy=execution_policy,
        execution_policies=item_policies,
        observation=observation,
        point_offsets=offsets,
        stages=stages,
        version=version,
        legacy_slot_channel=legacy_slot_channel,
        identity=(
            f"runregression-level-{profile.level}-performance-{selected_channels[0]}"
        ),
        failure_mode=FailureMode.FAIL_FAST_STAGE,
    )
    # A BLER calibration point is not an independently accepted testcase.  Its
    # low-SNR point is deliberately expected to fail the ordinary catalog
    # threshold so that the complete curve brackets TBER=0.30.  Keep scheduler
    # acceptance neutral here and apply the curve contract in Block 3 below.
    campaign = replace(
        campaign,
        items=tuple(
            replace(
                item,
                acceptance=replace(
                    item.acceptance,
                    bypass_reason="PUSCH BLER is accepted at curve level",
                ),
            )
            if item.stage.startswith("bler:")
            else item
            for item in campaign.items
        ),
    )
    return RunRegressionPerformancePlan(campaign, report_root)


def _record(work: object) -> PerformanceReportRecord:
    observations = dict(work.observations)
    record = observations.get("performance-result")
    if not isinstance(record, PerformanceReportRecord):
        raise RuntimeError(f"performance report projection missing for {work.identity}")
    return record


def _tber_crossing(
    results: tuple[PerformanceResult, ...], target: float = 0.30
) -> float | None:
    """Return the interpolated crossing for a valid monotonic BLER curve."""

    if len(results) < 2:
        return None
    offsets = tuple(float(value.snr_offset_db) for value in results)
    tbers = tuple(float(value.error_rate) for value in results)
    if any(not math.isfinite(value) for value in (*offsets, *tbers, target)):
        return None
    if any(right <= left for left, right in zip(offsets, offsets[1:])):
        return None
    if any(not 0.0 <= value <= 1.0 for value in tbers):
        return None
    if any(right > left + 1e-12 for left, right in zip(tbers, tbers[1:])):
        return None
    for index, (left, right) in enumerate(zip(tbers, tbers[1:])):
        if left >= target >= right:
            if left == right:
                return offsets[index]
            fraction = (left - target) / (left - right)
            return offsets[index] + fraction * (offsets[index + 1] - offsets[index])
    return None


def _record_curve_passed(record: PerformanceReportRecord) -> bool:
    return bool(
        record.graph_qualified and _tber_crossing(record.result.points) is not None
    )


def _stage_results(
    values: tuple[object, ...],
) -> tuple[tuple[PerformanceResult, bool], ...]:
    output: list[tuple[PerformanceResult, bool]] = []
    for work in values:
        if not work.observations:
            continue
        record = _record(work)
        verdicts = record.verdicts
        if work.stage.startswith("bler:"):
            verdicts = (_record_curve_passed(record),) * len(record.result.points)
        output.extend(zip(record.result.points, verdicts, strict=True))
    return tuple(output)


def _footer(values: tuple[object, ...], results, *, separator: str) -> list[str]:
    cases = tuple(dict.fromkeys(value.task.case_id for value, _accepted in results))
    failed_cases = {value.task.case_id for value, accepted in results if not accepted}
    missing = sum(not work.observations for work in values)
    total = len(cases) + missing
    failed = len(failed_cases) + missing
    timing = summarize_work_timing(values)
    elapsed = (
        timing.wall_seconds
        if timing.item_count
        else max((work.runtime_seconds for work in values), default=0.0)
    )
    return [
        separator,
        f"Total TC = {total}, PASS = {total - failed}, FAIL = {failed}",
        "",
        f"Elapsed time is {elapsed:.6f} seconds.",
        "",
    ]


def _pusch_lines(values: tuple[object, ...], results) -> list[str]:
    from aerial_lls.regression.applications.performance.testPerformance_pusch import (
        _HEADER,
        _SEPARATOR,
        _report_title,
    )

    first = results[0][0]
    lines = [_report_title(int(first.task.pusch_mode)), "", _HEADER, _SEPARATOR]
    for result, _accepted in results:
        details = result.details
        spec = performance_case_spec(result.task.case_id)
        transport_blocks = (
            result.trials
            if details.transport_blocks is None
            else int(details.transport_blocks)
        )
        transport_block_errors = (
            round(float(details.tber) * transport_blocks)
            if details.transport_block_errors is None
            else int(details.transport_block_errors)
        )
        lines.append(
            "%4d  % 4d   %12s  %15s  %4d   %4.1f     %4.1f   "
            "%4d   %4.1f  %5d  %5d  %4.3f  %4d  %4d   %4.3f   "
            "%4.3f   %4.3f %4d    %4.2f  %4.2f     %4.2f      %7.2f"
            % (
                result.task.case_id,
                result.task.frames,
                spec.frc,
                spec.channel,
                spec.receive_antennas,
                spec.required_snr_db,
                result.snr_offset_db,
                spec.cfo_hz,
                spec.delay_seconds * 1e6,
                int(details.code_blocks),
                int(details.code_block_errors),
                float(details.cber),
                transport_blocks,
                transport_block_errors,
                float(details.tber),
                float(details.csi1_ber),
                float(details.csi2_ber),
                int(round(float(details.cfo_error_hz))),
                float(details.timing_error_microseconds),
                float(details.sinr_error_db),
                float(details.post_eq_sinr_error_db),
                float(details.channel_estimation_nmse_db),
            )
        )
    lines.extend(_footer(values, results, separator=_SEPARATOR))
    return lines


def _pdsch_lines(values: tuple[object, ...], results) -> list[str]:
    separator = "-" * 119
    lines = [
        "Test mMIMO SRS/BFW/PDSCH performance:",
        "",
        "TC#    Nframe      FRC            Chan       rxAnt  SNR  SNRoffset  "
        "CFO   delay   nCB  errCB   CBer   nTB  errTB   TBer",
        separator,
    ]
    for result, _accepted in results:
        row = pdsch_performance_case(result.task.case_id).row
        details = result.details
        transport_blocks = (
            result.trials
            if details.transport_blocks is None
            else int(details.transport_blocks)
        )
        transport_block_errors = (
            round(float(details.tber) * transport_blocks)
            if details.transport_block_errors is None
            else int(details.transport_block_errors)
        )
        lines.append(
            "%4d  % 4d   %12s  %15s  %4d   %4.1f     %4.1f   "
            "%4d   %4.1f  %5d  %5d  %4.3f  %4d  %4d   %4.3f"
            % (
                result.task.case_id,
                result.task.frames,
                row.frc,
                row.channel,
                row.receive_antennas,
                row.required_snr_db,
                result.snr_offset_db,
                row.cfo_hz,
                row.delay_seconds * 1e6,
                int(details.code_blocks),
                int(details.code_block_errors),
                float(details.cber),
                transport_blocks,
                transport_block_errors,
                float(details.tber),
            )
        )
    lines.extend(_footer(values, results, separator=separator))
    return lines


def _pucch_lines(values: tuple[object, ...], results) -> list[str]:
    from aerial_lls.pucch import performance_cfg_row
    from aerial_lls.regression.applications.performance.testPerformance_pucch import (
        _HEADER,
        _SEP,
        _title,
    )

    first = results[0][0]
    fmt = int(first.task.pucch_format)
    mode = int(first.task.pucch_mode)
    lines = [_title(fmt, mode), "", _HEADER, _SEP]
    for result, _accepted in results:
        row = performance_cfg_row(result.task.case_id)
        details = result.details
        lines.append(
            "%4d  %4d   %4d   %4d   %15s  %4d    %4d   %5.1f     "
            "%4.1f   %4d   %4.1f   %5d   %4d   %6.4f  %4.2f  %4.2f"
            % (
                result.task.case_id,
                result.task.frames,
                row.numerology,
                row.grid_resource_blocks,
                row.channel_type,
                row.gnb_antennas,
                row.symbol_count,
                row.required_snr_db,
                result.snr_offset_db,
                int(row.cfo_hz),
                row.delay_seconds * 1e6,
                result.trials,
                result.errors,
                result.error_rate,
                float(details.timing_error_microseconds),
                float(details.sinr_error_db),
            )
        )
    lines.extend(_footer(values, results, separator=_SEP))
    return lines


def _prach_lines(values: tuple[object, ...], results) -> list[str]:
    from aerial_lls.prach import performance_cfg_row
    from aerial_lls.regression.applications.performance.testPerformance_prach import (
        _HEADER,
        _SEPARATOR,
    )

    first = results[0][0]
    false_detection = bool(first.task.false_detection)
    lines = [
        "Test PRACH false detection rate:"
        if false_detection
        else "Test PRACH miss detection rate:",
        "",
        _HEADER,
        _SEPARATOR,
    ]
    for result, _accepted in results:
        row = performance_cfg_row(result.task.case_id)
        details = result.details
        false_count = round(float(details.pfd) * result.trials)
        miss_count = round(float(details.pmd) * result.trials)
        lines.append(
            "%4d %4d %4d %4d %4d %4d %4d %4d  %4d %18s  %4d %3d  "
            "%5.1f   %4.1f      %4d  %4d  %4d"
            % (
                result.task.case_id,
                result.task.frames,
                row.numerology,
                row.configuration_index,
                row.root_sequence_index,
                row.zero_correlation_zone,
                row.preamble_index,
                row.gnb_antennas,
                row.grid_resource_blocks,
                row.channel_type,
                int(row.cfo_hz),
                row.noncoherent_accumulations,
                row.required_snr_db,
                result.snr_offset_db,
                result.trials,
                false_count,
                miss_count,
            )
        )
    lines.extend(_footer(values, results, separator=_SEPARATOR))
    return lines


def _srs_lines(values: tuple[object, ...], results) -> list[str]:
    lines = [
        "Test SRS detection:",
        "TC#  rnti  Nap nSym  Nrep sym0 cfgIdx seqId bwIdx cmbSz cmbOffset "
        "cs  SNR det snrErrDb toErrUs hestErrDb",
    ]
    for result, _accepted in results:
        config = resolve_srs_case(result.task.case_id)
        pdu = config.case.pdus[0]
        details = result.details
        lines.append(
            f"{result.task.case_id:4d} {pdu.rnti:4d} {pdu.antenna_ports:2d} "
            f"{pdu.symbols:2d} {pdu.repetitions:4d} {pdu.start_symbol:4d} "
            f"{pdu.configuration_index:4d} {pdu.sequence_id:4d} "
            f"{pdu.bandwidth_index:4d} {pdu.comb_size:4d} "
            f"{pdu.comb_offset:4d} {pdu.cyclic_shift:4d} "
            f"{config.row.required_snr_db:4.0f} "
            f"{int(bool(details.detected)):4d} "
            f"{float(details.snr_error_db):4.1f} "
            f"{float(details.timing_error_microseconds):5.2f} "
            f"{float(details.hest_error_db):5.1f}"
        )
    lines.extend(_footer(values, results, separator=""))
    return lines


def _legacy_stage_lines(values: tuple[object, ...]) -> list[str]:
    results = _stage_results(values)
    if not results:
        return [
            f"{values[0].stage}:",
            f"FAIL: {values[0].error or 'missing performance result'}",
            "",
        ]
    channel = results[0][0].task.channel
    return {
        "pusch": _pusch_lines,
        "pdsch": _pdsch_lines,
        "pucch": _pucch_lines,
        "prach": _prach_lines,
        "srs": _srs_lines,
    }[channel](values, results)


def _write_runregression_performance_reports(
    destinations, grouped, append_reports
) -> None:
    """Write or append each performance report with its original stage ordering."""
    for group, path in destinations.items():
        values = grouped[group]
        if not values:
            continue
        lines: list[str] = []
        stage_order = tuple(dict.fromkeys((work.stage for work in values)))
        for stage in stage_order:
            stage_values = tuple((work for work in values if work.stage == stage))
            lines.extend(_legacy_stage_lines(stage_values))
        payload = "\n".join(lines) + "\n"
        if append_reports:
            with path.open("a", encoding="utf-8") as stream:
                stream.write(payload)
        else:
            path.write_text(payload, encoding="utf-8")


def _append_runregression_performance_group_summary(
    values, group, summaries, channel, destinations
) -> None:
    """Summarize accepted points or BLER curves and wall timing for one channel group."""
    records = tuple((_record(value) for value in values if value.observations))
    point_count = sum((len(value.result.points) for value in records))
    missing = sum((not value.observations for value in values))
    if group == "bler":
        crossings = sum((_record_curve_passed(value) for value in records))
        total = len(records) + missing
        failed = total - crossings
        transport_blocks = sum(
            (point.trials for value in records for point in value.result.points)
        )
        result_details = f"bler curves={total} points={point_count} TBs={transport_blocks} crossings={crossings}/{total} fail={failed}"
    else:
        total = point_count + missing
        failed = (
            sum((not accepted for value in records for accepted in value.verdicts))
            + missing
        )
        result_details = f"{group} tests={total} pass={total - failed} fail={failed}"
    timing = summarize_work_timing(values)
    elapsed = (
        timing.wall_seconds
        if timing.item_count
        else max((value.runtime_seconds for value in values), default=0.0)
    )
    summaries.append(
        (
            channel,
            "PASS" if failed == 0 else "FAIL",
            elapsed,
            f"{result_details} report={destinations[group]} wall_items={timing.item_count} numerical_max={timing.max_item_numerical_seconds:.3f}s block3_tail={timing.observation_tail_seconds:.3f}s",
        )
    )


def project_runregression_performance(
    plan: RunRegressionPerformancePlan,
    outcome: CampaignOutcome,
    *,
    append_reports: bool = False,
) -> tuple[tuple[str, str, float, str], ...]:
    """Write deterministic reports from campaign observation receipts."""

    plan.report_root.mkdir(parents=True, exist_ok=True)
    destinations = {
        "normal": plan.report_root / "refPerf.txt",
        "bler": plan.report_root / "refPuschBler.txt",
        "mmimo": plan.report_root / "refMmimoPerf.txt",
    }
    grouped: dict[str, list[object]] = {name: [] for name in destinations}
    for work in outcome.work:
        group = work.stage.split(":", 1)[0]
        grouped[group].append(work)
    _write_runregression_performance_reports(destinations, grouped, append_reports)

    summaries: list[tuple[str, str, float, str]] = []
    seen: set[tuple[str, str]] = set()
    for work in outcome.work:
        group = work.stage.split(":", 1)[0]
        channel = work.channel or "performance"
        key = (group, channel)
        if key in seen:
            continue
        seen.add(key)
        values = tuple(
            item
            for item in outcome.work
            if item.stage.split(":", 1)[0] == group
            and (item.channel or "performance") == channel
        )
        _append_runregression_performance_group_summary(
            values=values,
            group=group,
            summaries=summaries,
            channel=channel,
            destinations=destinations,
        )
    return tuple(summaries)


__all__ = [
    "RunRegressionPerformancePlan",
    "build_runregression_performance_plan",
    "project_runregression_performance",
]

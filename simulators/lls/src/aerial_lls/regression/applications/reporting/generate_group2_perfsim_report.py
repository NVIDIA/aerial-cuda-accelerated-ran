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

"""Run a performance-group margin campaign and update its Markdown report.

Each SNR-dependent case is first run at its authored required SNR.  Two fixed
0.25 dB-adjacent points bracket the previously characterized margin.  The new
margin is linearly interpolated and compared with that regression reference.
When a stale reference no longer brackets the crossing, the grid extends in
0.25 dB steps until it finds adjacent pass/fail points or reaches the limit.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import aerial_lls.regression.applications.performance.run_perfsim as run_perfsim
from aerial_lls.regression import output as _command_output
from aerial_lls.regression.parallel_cases import (
    configure_gpu_ids,
    validate_workers,
)
from aerial_lls.runtime.numerical_policy import RuntimeConfig

_Tee = _command_output.FlushingTee

DEFAULT_MARGIN_SKIP_FAMILIES = frozenset({6, 7, 9, 10, 12, 15, 20})
SNR_INVARIANT_FAMILIES = frozenset({6, 9, 15, 20})
DEFAULT_FAMILY_FRAMES = {19: 959, 20: 951}
REFERENCE_MARGINS_DB: dict[tuple[int, str, int], float] = {
    (1, "pusch", 7004): 2.021,
    (1, "pusch", 7005): 2.404,
    (1, "pusch", 7006): 2.000,
    (1, "pusch", 7012): 1.800,
    (1, "pusch", 7013): 2.350,
    (2, "pusch", 7051): 1.575,
    (2, "pusch", 7052): 1.925,
    (3, "pusch", 7053): 1.741,
    (3, "pusch", 7054): 3.150,
    (4, "pusch", 7056): 1.646,
    (4, "pusch", 7059): 1.344,
    (8, "pucch", 6003): 1.422,
    (8, "pucch", 6004): 2.532,
    (11, "pucch", 6015): 2.146,
    (11, "pucch", 6016): 1.807,
    (13, "pucch", 6102): 2.988,
    (14, "pucch", 6108): 2.544,
    (16, "pucch", 6202): 1.000,
    (17, "pucch", 6212): 1.263,
    (18, "pucch", 6303): 1.317,
    (18, "pucch", 6304): 1.639,
    (18, "pucch", 6308): 1.430,
    (19, "prach", 5003): 1.011,
    (19, "prach", 5004): 0.730,
}
REFERENCE_MARGINS_DB.update(
    {(21, "pusch", case_id): 0.0 for case_id in run_perfsim.PUSCH_MODE7_NON40_CASES}
)
REFERENCE_MARGINS_DB.update(
    {(22, "pdsch", case_id): 0.0 for case_id in run_perfsim.PDSCH_MODE7_NON40_CASES}
)
_DOCUMENT_TITLE = "# Performance Simulation Report"


@dataclass(frozen=True, slots=True)
class Group2CaseReport:
    baseline: run_perfsim.PerformanceResult
    margin: str
    family_runtime_seconds: float
    margin_regressed: bool = False


def _key(
    result: run_perfsim.PerformanceResult,
) -> tuple[int, run_perfsim.Channel, int]:
    task = result.task
    return task.family_id, task.channel, task.case_id


def derive_margin_text(
    points: tuple[run_perfsim.PerformanceResult, ...],
    *,
    reference_margin_db: float,
) -> str:
    """Return an interpolated margin or the bound established by all points."""

    if len(points) < 3:
        raise ValueError("a performance margin requires at least three SNR points")
    ordered = tuple(sorted(points, key=lambda point: point.snr_offset_db))
    for lower, upper in zip(ordered, ordered[1:], strict=False):
        if not lower.passed and upper.passed:
            failed, passed = lower, upper
            boundary = run_perfsim._interpolate_boundary(failed, passed)
            margin = -boundary
            return f"{margin:+.3f} (delta {margin - reference_margin_db:+.3f})"
    if all(point.passed for point in ordered):
        return (
            f">{-ordered[0].snr_offset_db:+.3f} (reference {reference_margin_db:+.3f})"
        )
    if not any(point.passed for point in ordered):
        return (
            f"<{-ordered[-1].snr_offset_db:+.3f} (reference {reference_margin_db:+.3f})"
        )
    return "N/A (non-monotonic)"


def _next_margin_offset(
    points: tuple[run_perfsim.PerformanceResult, ...],
    *,
    step_db: float,
    limit_db: float,
) -> float | None:
    """Return the next 0.25 dB extension needed for an adjacent crossing."""

    ordered = tuple(sorted(points, key=lambda point: point.snr_offset_db))
    for lower, upper in zip(ordered, ordered[1:], strict=False):
        if (
            not lower.passed
            and upper.passed
            and math.isclose(
                upper.snr_offset_db - lower.snr_offset_db,
                step_db,
                rel_tol=0.0,
                abs_tol=1e-12,
            )
        ):
            return None
    failed = tuple(point.snr_offset_db for point in ordered if not point.passed)
    passed = tuple(point.snr_offset_db for point in ordered if point.passed)
    if not failed:
        candidate = ordered[0].snr_offset_db - step_db
    elif not passed:
        candidate = ordered[-1].snr_offset_db + step_db
    else:
        highest_failed = max(failed)
        higher_passed = tuple(offset for offset in passed if offset > highest_failed)
        if not higher_passed:
            return None
        candidate = highest_failed + step_db
    candidate = round(candidate / step_db) * step_db
    if abs(candidate) > limit_db + 1e-12:
        return None
    return candidate


def regression_offsets(
    reference_margin_db: float, step_db: float
) -> tuple[float, float]:
    """Return adjacent grid offsets bracketing a reference signed margin."""

    boundary = -reference_margin_db
    grid_position = boundary / step_db
    if math.isclose(grid_position, round(grid_position), rel_tol=0.0, abs_tol=1e-12):
        lower_steps = round(grid_position) - 1
    else:
        lower_steps = math.floor(grid_position)
    lower = lower_steps * step_db
    upper = lower + step_db
    if math.isclose(upper, 0.0, rel_tol=0.0, abs_tol=1e-12):
        # Required SNR is already the third point; keep both regression points
        # nonzero while retaining a 0.25 dB bracket around the reference.
        lower -= step_db
        upper -= step_db
    return lower, upper


def _format_table(reports: tuple[Group2CaseReport, ...]) -> str:
    lines = [
        "| Family ID | Test case | Family | Required SNR (dB) | Required error "
        "rate | Simulated error rate | SNR margin (dB) | Result | Frames | "
        "Backend | Captures/replays | Peak GPU (MiB) | RNG final offset | "
        "Family runtime (s) |",
        "|---:|---:|---|---:|---:|---:|---:|:---:|---:|:---:|---:|---:|---:|---:|",
    ]
    for report in reports:
        result = report.baseline
        task = result.task
        verdict = (
            "**FAIL (required SNR)**"
            if not result.passed
            else "**FAIL (margin bracket)**"
            if report.margin_regressed
            else "PASS"
        )
        diagnostics = result.diagnostics
        backend = "N/A" if diagnostics is None else diagnostics.backend
        graph_counts = (
            "N/A"
            if diagnostics is None
            else f"{diagnostics.graph_capture_count}/{diagnostics.graph_replay_count}"
        )
        peak_mib = (
            "N/A"
            if diagnostics is None
            else f"{diagnostics.peak_reserved_bytes / (1024 * 1024):.1f}"
        )
        rng_offset = (
            "N/A"
            if diagnostics is None or diagnostics.rng_final_offset is None
            else str(diagnostics.rng_final_offset)
        )
        lines.append(
            f"| {task.family_id} | {task.case_id} | "
            f"{task.channel.upper()} {task.family} | "
            f"{task.required_snr_db:g} | {task.target:g} | "
            f"{result.error_rate:.5g} | {report.margin} | "
            f"{verdict} | {task.frames} | {backend} | {graph_counts} | "
            f"{peak_mib} | {rng_offset} | "
            f"{report.family_runtime_seconds:.3f} |"
        )
    return "\n".join(lines)


def _generated_section(
    reports: tuple[Group2CaseReport, ...],
    *,
    output_log: Path,
    step_db: float,
    skipped_families: frozenset[int],
    test_group: int = 1,
) -> str:
    pass_count = sum(report.baseline.passed for report in reports)
    margin_regressions = sum(report.margin_regressed for report in reports)
    skipped = ", ".join(str(value) for value in sorted(skipped_families))
    invariant = ", ".join(str(value) for value in sorted(SNR_INVARIANT_FAMILIES))
    return (
        f"{_DOCUMENT_TITLE}\n\n"
        "## 1. Performance group\n\n"
        f"This report covers performance Group {test_group}.\n\n"
        f"## 2. Group {test_group} method\n\n"
        f"This table is generated by `run_perfsim --test-group {test_group} --campaign "
        "margin-regression`. Each "
        "SNR-dependent case is run at its authored required SNR and starts at "
        f"two fixed points separated by {step_db:g} dB around its reference "
        "margin. A stale bracket is extended on the same grid until adjacent "
        "pass/fail points are found. The new value and delta from the reference "
        "are then reported; `>` or `<` means the configured limit was reached. "
        f"The required-SNR run passed {pass_count}/{len(reports)} cases; "
        f"{margin_regressions} margin bracket regression(s) were detected.\n\n"
        f"Margin search was skipped for Families {skipped}. Families "
        f"{invariant} are also SNR-invariant because they contain no wanted "
        "signal. "
        "Runtime includes all points run for the family and is repeated for "
        "each family row.\n\n"
        f"Source log: `{output_log}`.\n\n"
        "## 3. Reproduce\n\n"
        "```bash\n"
        "cd simulators/lls\n"
        ".venv/bin/python -m aerial_lls.test.run_perfsim \\\n"
        f"  --test-group {test_group} --campaign margin-regression \\\n"
        "  --backend graph --require-graph --graph-warmup 1 \\\n"
        "  --workers 4 --gpu-ids least-loaded \\\n"
        f"  --output /tmp/perfsim/group{test_group}_margin_regression.log\n"
        "```\n\n"
        "## 4. Results\n\n"
        f"{_format_table(reports)}\n"
    )


def update_group2_doc(
    path: Path,
    reports: tuple[Group2CaseReport, ...],
    *,
    output_log: Path,
    step_db: float,
    skipped_families: frozenset[int],
    test_group: int = 1,
) -> None:
    generated = _generated_section(
        reports,
        output_log=output_log,
        step_db=step_db,
        skipped_families=skipped_families,
        test_group=test_group,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(generated, encoding="utf-8")


def _run_points(
    points: tuple[tuple[run_perfsim.PerformanceTask, float], ...],
    *,
    runtime: dict[str, object],
    workers: int,
    torch_threads: int,
    scheduler: object,
    identity: str,
    timing_outcomes: list[object] | None = None,
) -> tuple[run_perfsim.PerformanceResult, ...]:
    if not points:
        return ()
    tasks = tuple(task for task, _offset in points)
    offsets = tuple(offset for _task, offset in points)
    request = argparse.Namespace(
        workers=workers,
        fidelity=runtime["fidelity"],
        precision=runtime["precision"],
        noise_backend=runtime["noise_backend"],
        torch_threads=torch_threads,
        test_version=runtime["version"],
        legacy_slot_channel=runtime["legacy_slot_channel"],
        backend=runtime["backend"],
        graph_warmup=runtime["graph_warmup"],
        plan_cache_mib=runtime["plan_cache_mib"],
        require_graph=runtime["require_graph"],
        report_backend_decisions=runtime["report_backend_decisions"],
    )
    outcomes = run_perfsim._execute_performance_wave(
        tasks,
        request,
        device=str(runtime["device"]),
        offsets={},
        point_offsets=offsets,
        identity=identity,
        scheduler=scheduler,
    )
    if timing_outcomes is not None and isinstance(
        outcomes, run_perfsim.PerformanceWaveOutcome
    ):
        timing_outcomes.append(outcomes.campaign)
    return tuple(result for result, _output in outcomes)


def _resolve_performance_margin_plan(args):
    """Validate regression controls and resolve the selected performance-group tasks."""
    validate_workers(args.workers)
    if args.torch_threads < 1:
        raise ValueError("torch_threads must be positive")
    if not math.isclose(args.snr_step, 0.25, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("the performance regression grid is fixed at 0.25 dB")
    family_frames = {} if args.frames is not None else dict(DEFAULT_FAMILY_FRAMES)
    family_frames.update(run_perfsim._parse_family_frame_overrides(args.family_frames))
    test_group = int(getattr(args, "test_group", 1))
    channels = tuple(getattr(args, "channels", None) or ("pusch", "pucch", "prach"))
    plan = run_perfsim.build_plan(
        test_group=test_group,
        channels=channels,
        version=args.test_version,
        confidence=float(getattr(args, "confidence", 0.95)),
        relative_half_width=float(getattr(args, "relative_half_width", 0.2)),
        frame_plan=str(getattr(args, "frame_plan", "statistical")),
        frame_override=args.frames,
        family_frame_overrides=family_frames,
    )
    if args.family_id:
        selected_families = frozenset(args.family_id)
        plan = tuple((task for task in plan if task.family_id in selected_families))
    if args.case_id:
        selected_cases = frozenset(args.case_id)
        plan = tuple((task for task in plan if task.case_id in selected_cases))
    if not plan:
        raise ValueError(f"Group {test_group} filters selected no performance cases")
    return (plan, test_group)


def _print_performance_margin_plan(args, plan) -> None:
    """Print the dry-run task inventory and characterized margin regression points."""
    run_perfsim._print_plan(plan)
    print(
        "\nMargin regression points\nID Channel Case Reference margin  SNR offsets (dB)"
    )
    print("-" * 61)
    for task in plan:
        key = (task.family_id, task.channel, task.case_id)
        reference = REFERENCE_MARGINS_DB.get(key)
        if reference is None:
            continue
        (lower, upper) = regression_offsets(reference, args.snr_step)
        print(
            f"{task.family_id:2d} {task.channel:7s} {task.case_id:4d} "
            f"{reference:+16.3f}  0.00, {lower:+.2f}, {upper:+.2f}"
        )


def _initial_performance_margin_points(args, family_plan, family_id, skipped):
    """Select authored baseline and adjacent reference points for one family."""
    initial_points: list[tuple[run_perfsim.PerformanceTask, float]] = []
    for task in family_plan:
        initial_points.append((task, 0.0))
        margin_enabled = (
            not args.required_only
            and family_id not in skipped
            and (family_id not in SNR_INVARIANT_FAMILIES)
        )
        if not margin_enabled:
            continue
        key = (task.family_id, task.channel, task.case_id)
        try:
            reference_margin = REFERENCE_MARGINS_DB[key]
        except KeyError as error:
            raise ValueError(
                f"missing performance reference margin for family/channel/case {key}"
            ) from error
        initial_points.extend(
            (
                (task, offset)
                for offset in regression_offsets(reference_margin, args.snr_step)
            )
        )
    return initial_points


def _record_performance_margin_baselines(
    initial_results, points_by_key, baseline_by_key, family_plan
):
    """Record initial points, reject duplicate or missing baselines, and order the family results."""
    for result in initial_results:
        key = _key(result)
        points_by_key.setdefault(key, []).append(result)
        if math.isclose(result.snr_offset_db, 0.0, rel_tol=0.0, abs_tol=1e-12):
            if key in baseline_by_key:
                raise RuntimeError(
                    f"duplicate performance required-SNR result for {key}"
                )
            baseline_by_key[key] = result
    missing_baselines = tuple(
        (
            (task.family_id, task.channel, task.case_id)
            for task in family_plan
            if (task.family_id, task.channel, task.case_id) not in baseline_by_key
        )
    )
    if missing_baselines:
        raise RuntimeError(
            "performance family campaign did not return every required-SNR result"
        )
    family_baseline = tuple(
        (
            baseline_by_key[task.family_id, task.channel, task.case_id]
            for task in family_plan
        )
    )
    return family_baseline


def _extend_performance_margin_points(
    args,
    family_baseline,
    family_id,
    skipped,
    points_by_key,
    runtime,
    scheduler,
    test_group,
    timing_outcomes,
) -> None:
    """Extend each enabled margin on the existing fixed grid until no further points are required."""
    round_index = 0
    while True:
        extensions: list[tuple[run_perfsim.PerformanceTask, float]] = []
        for result in family_baseline:
            if (
                args.required_only
                or family_id in skipped
                or family_id in SNR_INVARIANT_FAMILIES
            ):
                continue
            next_offset = _next_margin_offset(
                tuple(points_by_key[_key(result)]),
                step_db=args.snr_step,
                limit_db=args.snr_margin_limit,
            )
            if next_offset is not None:
                extensions.append((result.task, next_offset))
        if not extensions:
            break
        round_index += 1
        for result in _run_points(
            tuple(extensions),
            runtime=runtime,
            workers=args.workers,
            torch_threads=args.torch_threads,
            scheduler=scheduler,
            identity=f"group{test_group}-family-{family_id}-margin-extension-{round_index}",
            timing_outcomes=timing_outcomes,
        ):
            points_by_key[_key(result)].append(result)


def _append_performance_margin_point_record(
    args, point, family_runtime_seconds, campaign_points
) -> None:
    """Append one point with its existing runtime, backend, graph, and RNG diagnostics."""
    diagnostics = point.diagnostics
    family_runtime = family_runtime_seconds[point.task.family_id]
    campaign_points.append(
        {
            "family_id": point.task.family_id,
            "channel": point.task.channel,
            "case_id": point.task.case_id,
            "snr_offset_db": point.snr_offset_db,
            "frames": point.task.frames,
            "trials": point.trials,
            "errors": point.errors,
            "error_rate": point.error_rate,
            "target": point.task.target,
            "passed": point.passed,
            "runtime_seconds": point.runtime_seconds,
            "family_runtime_seconds": family_runtime,
            "backend": args.backend if diagnostics is None else diagnostics.backend,
            "rng_final_offset": None
            if diagnostics is None
            else diagnostics.rng_final_offset,
            "peak_allocated_bytes": 0
            if diagnostics is None
            else diagnostics.peak_allocated_bytes,
            "peak_reserved_bytes": 0
            if diagnostics is None
            else diagnostics.peak_reserved_bytes,
            "graph_capture_count": 0
            if diagnostics is None
            else diagnostics.graph_capture_count,
            "graph_replay_count": 0
            if diagnostics is None
            else diagnostics.graph_replay_count,
            "graph_signature_count": 0
            if diagnostics is None
            else diagnostics.graph_signature_count,
            "telemetry_counters": {}
            if diagnostics is None
            else dict(diagnostics.telemetry_counters),
        }
    )


def _append_performance_case_margin_report(
    args, result, skipped, points_by_key, family_runtime_seconds, reports
) -> None:
    """Derive and report one case margin using the existing skip and regression policies."""
    family_id = result.task.family_id
    margin_enabled = (
        not args.required_only
        and family_id not in skipped
        and (family_id not in SNR_INVARIANT_FAMILIES)
    )
    if args.required_only:
        margin = "N/A (required-SNR-only run)"
    elif family_id in skipped:
        margin = "N/A (skipped)"
    elif family_id in SNR_INVARIANT_FAMILIES:
        margin = "N/A (SNR-invariant)"
    else:
        key = _key(result)
        margin = derive_margin_text(
            tuple(points_by_key[key]), reference_margin_db=REFERENCE_MARGINS_DB[key]
        )
    margin_regressed = margin_enabled and "(delta " not in margin
    family_runtime = family_runtime_seconds[family_id]
    reports.append(
        Group2CaseReport(
            baseline=result,
            margin=margin,
            family_runtime_seconds=family_runtime,
            margin_regressed=margin_regressed,
        )
    )
    rates = ", ".join(
        (
            f"{point.snr_offset_db:+.2f}dB={point.error_rate:.5g}"
            for point in points_by_key[_key(result)]
        )
    )
    print(
        f"{family_id:2d} {result.task.channel:7s} "
        f"{result.task.case_id:4d} {rates}; margin={margin}"
        f"{' MARGIN_REGRESSION' if margin_regressed else ''}",
        flush=True,
    )
    if result.diagnostics is not None:
        diag = result.diagnostics
        print(
            "  graph diagnostics: "
            f"backend={diag.backend} captures={diag.graph_capture_count} "
            f"replays={diag.graph_replay_count} "
            f"signatures={diag.graph_signature_count} "
            f"peak_reserved_mib="
            f"{diag.peak_reserved_bytes / (1024 * 1024):.1f} "
            f"rng_final_offset={diag.rng_final_offset}",
            flush=True,
        )


def _finalize_performance_margin_report(
    args,
    reports,
    skipped,
    test_group,
    campaign_elapsed,
    scheduler_wall_seconds,
    campaign_points,
) -> int:
    """Write requested artifacts, print the final table, and return the existing campaign verdict."""
    finalized = tuple(reports)
    if args.doc is not None:
        update_group2_doc(
            args.doc,
            finalized,
            output_log=args.output_log,
            step_db=args.snr_step,
            skipped_families=skipped,
            test_group=test_group,
        )
    if args.result_json is not None:
        args.result_json.parent.mkdir(parents=True, exist_ok=True)
        args.result_json.write_text(
            json.dumps(
                {
                    "schema": "lls.performance-margin-regression.v1",
                    "test_group": test_group,
                    "backend": args.backend,
                    "fidelity": args.fidelity,
                    "precision": args.precision,
                    "noise_backend": args.noise_backend,
                    "graph_warmup": args.graph_warmup,
                    "campaign_wall_seconds": campaign_elapsed,
                    "scheduler_wall_seconds": scheduler_wall_seconds,
                    "family_runtime_kind": "measured_sequential_family_wall",
                    "points": campaign_points,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"Wrote {args.result_json}")
    print(_format_table(finalized))
    if args.doc is not None:
        print(f"\nUpdated {args.doc}")
    return int(
        any(
            (
                not report.baseline.passed or report.margin_regressed
                for report in finalized
            )
        )
    )


def execute(args: argparse.Namespace) -> int:
    plan, test_group = _resolve_performance_margin_plan(args)
    if args.dry_run:
        _print_performance_margin_plan(args, plan)
        return 0

    gpu_ids = configure_gpu_ids(
        ""
        if args.device is not None
        and run_perfsim.torch.device(args.device).type != "cuda"
        else args.gpu_ids,
        workers=args.workers,
    )
    device = args.device or (f"cuda:{gpu_ids[0]}" if gpu_ids else "cuda:0")
    runtime: dict[str, object] = {
        "device": device,
        "fidelity": args.fidelity,
        "precision": args.precision,
        "noise_backend": args.noise_backend,
        "torch_threads": args.torch_threads,
        "version": args.test_version,
        "backend": args.backend,
        "graph_warmup": args.graph_warmup,
        "plan_cache_mib": args.plan_cache_mib,
        "require_graph": args.require_graph or args.backend == "graph",
        "report_backend_decisions": args.report_backend_decisions,
        # Margin regression characterizes the continuous channel model.
        "legacy_slot_channel": False,
    }
    skipped = frozenset(args.skip_margin_family)
    print(
        f"Running {len(plan)} Group {test_group} cases with {args.workers} worker(s) on "
        f"{device}; backend={args.backend}; SNR points = "
        f"{'required only' if args.required_only else f'required plus two {args.snr_step:g} dB steps'}."
    )

    reports: list[Group2CaseReport] = []
    campaign_points: list[dict[str, object]] = []
    family_ids = tuple(dict.fromkeys(task.family_id for task in plan))
    runtime_config = RuntimeConfig.create(
        device=device,
        fidelity=args.fidelity,
        precision=args.precision,
        noise_backend=args.noise_backend,
        torch_threads=args.torch_threads,
        workload="performance",
        backend=args.backend,
        graph_scope="stage",
        graph_warmup=args.graph_warmup,
        plan_cache_mib=args.plan_cache_mib,
        require_graph=args.require_graph or args.backend == "graph",
        report_backend_decisions=args.report_backend_decisions,
    )
    from aerial_lls.regression.campaign import CampaignScheduler

    campaign_started = time.perf_counter()
    timing_outcomes: list[object] = []
    points_by_key: dict[
        tuple[int, run_perfsim.Channel, int],
        list[run_perfsim.PerformanceResult],
    ] = {}
    baseline_by_key: dict[
        tuple[int, run_perfsim.Channel, int],
        run_perfsim.PerformanceResult,
    ] = {}
    family_runtime_seconds: dict[int, float] = {}
    with (
        runtime_config.activated(),
        CampaignScheduler(args.workers, native_threads=args.torch_threads) as scheduler,
    ):
        for family_id in family_ids:
            family_plan = tuple(task for task in plan if task.family_id == family_id)
            print(
                f"Family {family_id} margin campaign started: "
                f"{family_plan[0].channel} {family_plan[0].family} "
                f"({len(family_plan)} case(s)).",
                flush=True,
            )
            family_started = time.perf_counter()
            initial_points = _initial_performance_margin_points(
                args=args, family_plan=family_plan, family_id=family_id, skipped=skipped
            )
            initial_results = _run_points(
                tuple(initial_points),
                runtime=runtime,
                workers=args.workers,
                torch_threads=args.torch_threads,
                scheduler=scheduler,
                identity=f"group{test_group}-family-{family_id}-margin-initial",
                timing_outcomes=timing_outcomes,
            )
            family_baseline = _record_performance_margin_baselines(
                initial_results=initial_results,
                points_by_key=points_by_key,
                baseline_by_key=baseline_by_key,
                family_plan=family_plan,
            )
            _extend_performance_margin_points(
                args=args,
                family_baseline=family_baseline,
                family_id=family_id,
                skipped=skipped,
                points_by_key=points_by_key,
                runtime=runtime,
                scheduler=scheduler,
                test_group=test_group,
                timing_outcomes=timing_outcomes,
            )
            family_runtime_seconds[family_id] = time.perf_counter() - family_started
            print(
                f"Family {family_id} margin campaign complete: wall time = "
                f"{family_runtime_seconds[family_id]:.3f} seconds.",
                flush=True,
            )

    campaign_elapsed = time.perf_counter() - campaign_started
    baseline = tuple(
        baseline_by_key[(task.family_id, task.channel, task.case_id)] for task in plan
    )
    scheduler_wall_seconds = sum(
        float(outcome.elapsed_seconds) for outcome in timing_outcomes
    )
    for case_points in points_by_key.values():
        for point in case_points:
            _append_performance_margin_point_record(
                args=args,
                point=point,
                family_runtime_seconds=family_runtime_seconds,
                campaign_points=campaign_points,
            )
    for result in baseline:
        _append_performance_case_margin_report(
            args=args,
            result=result,
            skipped=skipped,
            points_by_key=points_by_key,
            family_runtime_seconds=family_runtime_seconds,
            reports=reports,
        )
    print(
        f"Sequential family campaign complete: elapsed = {campaign_elapsed:.3f} "
        "seconds.\n",
        flush=True,
    )
    print(
        "Scheduler campaign wall time across sequential waves = "
        f"{scheduler_wall_seconds:.3f} seconds.\n",
        flush=True,
    )

    return _finalize_performance_margin_report(
        args=args,
        reports=reports,
        skipped=skipped,
        test_group=test_group,
        campaign_elapsed=campaign_elapsed,
        scheduler_wall_seconds=scheduler_wall_seconds,
        campaign_points=campaign_points,
    )


__all__ = [
    "DEFAULT_MARGIN_SKIP_FAMILIES",
    "Group2CaseReport",
    "REFERENCE_MARGINS_DB",
    "SNR_INVARIANT_FAMILIES",
    "derive_margin_text",
    "execute",
    "regression_offsets",
    "update_group2_doc",
]

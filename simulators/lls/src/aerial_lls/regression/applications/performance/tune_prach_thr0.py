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

"""Tune PRACH detector ``thr0`` against paired 3GPP PMD and PFD targets."""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass

import torch

from aerial_lls.prach import (
    PrachPerformancePlan,
    derive_prach_config,
    performance_case_ids,
    resolve_performance_case,
)
from aerial_lls.regression import output as _command_output
from aerial_lls.regression.parallel_cases import (
    configure_gpu_ids,
    persistent_case_pool,
    run_case_calls,
    validate_workers,
    worker_device,
)
from aerial_lls.runtime import ExecutionPolicy

_Tee = _command_output.FlushingTee

PMD_TARGET = 0.001
PFD_TARGET = 0.01


@dataclass(frozen=True, slots=True)
class PrachThresholdCaseResult:
    case_id: int
    false_detection: bool
    frames: int
    total: int
    numerology: int
    l_ra: int
    antennas: int
    default_threshold: float
    thresholds: tuple[float, ...]
    errors: tuple[int, ...]
    runtime_seconds: float

    @property
    def rates(self) -> tuple[float, ...]:
        return tuple(error / self.total for error in self.errors)

    @property
    def group(self) -> tuple[int, int, int]:
        return self.numerology, self.l_ra, self.antennas


@dataclass(frozen=True, slots=True)
class PrachThresholdSelection:
    numerology: int
    l_ra: int
    antennas: int
    case_ids: tuple[int, ...]
    default_threshold: float
    selected_threshold: float
    worst_pmd: float
    worst_pfd: float
    target_utilization: float
    feasible: bool


def _default_threshold(numerology: int, l_ra: int, antennas: int) -> float:
    thresholds = {
        (1, 839): (10.0, 8.5, 6.0),
        (1, 139): (12.0, 9.5, 7.5),
        (0, 839): (10.0, 8.0, 6.0),
        (0, 139): (11.0, 8.5, 7.0),
    }
    low, middle, high = thresholds[(numerology, l_ra)]
    return low if antennas <= 2 else middle if antennas <= 5 else high


def _run_threshold_case(
    case_id: int,
    false_detection: bool,
    frames: int,
    thresholds: tuple[float, ...],
    runtime: dict[str, object],
) -> PrachThresholdCaseResult:
    device = worker_device(str(runtime["device"]))
    torch.set_num_threads(int(runtime["torch_threads"]))
    policy = ExecutionPolicy(
        device=device,
        fidelity=str(runtime["fidelity"]),  # type: ignore[arg-type]
        precision=str(runtime["precision"]),  # type: ignore[arg-type]
        noise_backend=str(runtime["noise_backend"]),  # type: ignore[arg-type]
        torch_threads=int(runtime["torch_threads"]),
    )
    config = resolve_performance_case(
        case_id, frames=frames, false_detection=false_detection
    )
    derived = derive_prach_config(config.occasion, config.carrier)
    started = time.perf_counter()
    plan = PrachPerformancePlan(config, policy, threshold_candidates=thresholds)
    try:
        result = plan.run(None)
        counts = (
            result.threshold_false_counts
            if false_detection
            else result.threshold_miss_counts
        )
        if counts is None:
            raise RuntimeError("threshold counters were not produced")
        errors = tuple(int(value) for value in counts.cpu().tolist())
        total = int(result.total_count.item())
    finally:
        plan.close()
    return PrachThresholdCaseResult(
        case_id=case_id,
        false_detection=false_detection,
        frames=frames,
        total=total,
        numerology=config.carrier.numerology,
        l_ra=derived.l_ra,
        antennas=config.carrier.gnb_antennas,
        default_threshold=_default_threshold(
            config.carrier.numerology, derived.l_ra, config.carrier.gnb_antennas
        ),
        thresholds=thresholds,
        errors=errors,
        runtime_seconds=time.perf_counter() - started,
    )


def _validate_prach_threshold_group(
    group: tuple[int, int, int], group_results: list[PrachThresholdCaseResult]
) -> tuple[
    list[PrachThresholdCaseResult],
    list[PrachThresholdCaseResult],
    tuple[float, ...],
    float,
]:
    """Require paired PMD/PFD results on one grid and return the group inputs."""
    missed_results = [result for result in group_results if not result.false_detection]
    false_results = [result for result in group_results if result.false_detection]
    if not missed_results or not false_results:
        raise ValueError(f"group {group} lacks paired PMD/PFD results")
    thresholds = missed_results[0].thresholds
    if any((result.thresholds != thresholds for result in group_results)):
        raise ValueError(f"group {group} used inconsistent threshold grids")
    default_threshold = missed_results[0].default_threshold
    return (missed_results, false_results, thresholds, default_threshold)


def _score_prach_threshold_candidates(
    missed_results: list[PrachThresholdCaseResult],
    false_results: list[PrachThresholdCaseResult],
    thresholds: tuple[float, ...],
    default_threshold: float,
) -> list[tuple[bool, float, float, float, float]]:
    """Score threshold feasibility, target utilization and deterministic tie breaks."""
    candidates: list[tuple[bool, float, float, float, float]] = []
    for index, threshold in enumerate(thresholds):
        worst_pmd = max((result.rates[index] for result in missed_results))
        worst_pfd = max((result.rates[index] for result in false_results))
        utilization = max(worst_pmd / PMD_TARGET, worst_pfd / PFD_TARGET)
        feasible = worst_pmd <= PMD_TARGET and worst_pfd <= PFD_TARGET
        candidates.append(
            (
                feasible,
                utilization,
                abs(threshold - default_threshold),
                -threshold,
                index,
            )
        )
    return candidates


def select_group_thresholds(
    results: tuple[PrachThresholdCaseResult, ...],
) -> tuple[PrachThresholdSelection, ...]:
    """Select the feasible threshold minimizing worst normalized target use."""

    grouped: dict[tuple[int, int, int], list[PrachThresholdCaseResult]] = {}
    for result in results:
        grouped.setdefault(result.group, []).append(result)
    selections: list[PrachThresholdSelection] = []
    for group in sorted(grouped):
        group_results = grouped[group]
        missed, false, thresholds, default = _validate_prach_threshold_group(
            group, group_results
        )
        candidates = _score_prach_threshold_candidates(
            missed_results=missed,
            false_results=false,
            thresholds=thresholds,
            default_threshold=default,
        )
        feasible_candidates = [item for item in candidates if item[0]]
        pool = feasible_candidates or candidates
        _feasible, utilization, _distance, _negative, selected_index = min(
            pool, key=lambda item: (item[1], item[2], item[3])
        )
        selected_index = int(selected_index)
        selected = thresholds[selected_index]
        worst_pmd = max(result.rates[selected_index] for result in missed)
        worst_pfd = max(result.rates[selected_index] for result in false)
        selections.append(
            PrachThresholdSelection(
                numerology=group[0],
                l_ra=group[1],
                antennas=group[2],
                case_ids=tuple(sorted({result.case_id for result in group_results})),
                default_threshold=default,
                selected_threshold=selected,
                worst_pmd=worst_pmd,
                worst_pfd=worst_pfd,
                target_utilization=utilization,
                feasible=worst_pmd <= PMD_TARGET and worst_pfd <= PFD_TARGET,
            )
        )
    return tuple(selections)


def select_case_thresholds(
    results: tuple[PrachThresholdCaseResult, ...],
) -> tuple[PrachThresholdSelection, ...]:
    """Select one balanced threshold independently for every test case."""

    selections: list[PrachThresholdSelection] = []
    for case_id in sorted({result.case_id for result in results}):
        case_results = tuple(result for result in results if result.case_id == case_id)
        if len(case_results) != 2:
            raise ValueError(f"case {case_id} lacks paired PMD/PFD results")
        selection = select_group_thresholds(case_results)[0]
        selections.append(selection)
    return tuple(selections)


def _threshold_grid(minimum: float, maximum: float, step: float) -> tuple[float, ...]:
    if not all(math.isfinite(value) for value in (minimum, maximum, step)):
        raise ValueError("threshold bounds and step must be finite")
    if minimum <= 0.0 or maximum < minimum or step <= 0.0:
        raise ValueError("require 0 < threshold-min <= threshold-max and step > 0")
    count = int(math.floor((maximum - minimum) / step + 1e-9)) + 1
    return tuple(round(minimum + index * step, 10) for index in range(count))


def _collect_prach_threshold_sweep_results(
    args: argparse.Namespace,
    cases: tuple[int, ...],
    thresholds: tuple[float, ...],
    runtime: dict[str, object],
    case_results: list[PrachThresholdCaseResult],
) -> None:
    """Collect paired PMD/PFD sweep results with their progress output."""
    for false_detection, frame_count, phase_label in (
        (False, args.miss_frames, "PMD"),
        (True, args.false_frames, "PFD"),
    ):
        phase_start_time = time.perf_counter()
        print(f"{phase_label} phase started.", flush=True)
        for first_case_index in range(0, len(cases), args.workers):
            case_batch = cases[first_case_index : first_case_index + args.workers]
            worker_calls = [
                (
                    __name__,
                    "_run_threshold_case",
                    (case_id, false_detection, frame_count, thresholds, runtime),
                    {},
                )
                for case_id in case_batch
            ]
            worker_outcomes = run_case_calls(
                worker_calls, args.workers, native_threads=args.torch_threads
            )
            for case_result, worker_output in worker_outcomes:
                if worker_output:
                    print(
                        worker_output, end="" if worker_output.endswith("\n") else "\n"
                    )
                case_results.append(case_result)
                print(
                    f"{phase_label} TC {case_result.case_id}: {case_result.total} trials, runtime={case_result.runtime_seconds:.3f}s",
                    flush=True,
                )
        print(
            f"{phase_label} phase complete in {time.perf_counter() - phase_start_time:.3f}s.\n",
            flush=True,
        )


def _execute(args: argparse.Namespace) -> int:
    validate_workers(args.workers)
    if args.miss_frames < 1 or args.false_frames < 1:
        raise ValueError("frame counts must be positive")
    thresholds = _threshold_grid(
        args.threshold_min, args.threshold_max, args.threshold_step
    )
    gpu_ids = configure_gpu_ids(args.gpu_ids, workers=args.workers)
    device = args.device or (f"cuda:{gpu_ids[0]}" if gpu_ids else "cuda:0")
    runtime: dict[str, object] = {
        "device": device,
        "fidelity": args.fidelity,
        "precision": args.precision,
        "noise_backend": args.noise_backend,
        "torch_threads": args.torch_threads,
    }
    cases = tuple(performance_case_ids())
    print(
        f"Tuning {len(cases)} PRACH cases on {device} with {args.workers} workers; "
        f"execution={args.fidelity}, precision={args.precision}, "
        f"noise={args.noise_backend}."
    )
    print(
        f"thr0 grid: {thresholds[0]:g}..{thresholds[-1]:g} in "
        f"{args.threshold_step:g} steps ({len(thresholds)} candidates)."
    )
    print(
        f"PMD: {args.miss_frames} frames, target {PMD_TARGET:g}; "
        f"PFD: {args.false_frames} frames, target {PFD_TARGET:g}.\n"
    )
    started = time.perf_counter()
    all_results: list[PrachThresholdCaseResult] = []
    with persistent_case_pool(args.workers, native_threads=args.torch_threads):
        _collect_prach_threshold_sweep_results(
            args=args,
            cases=cases,
            thresholds=thresholds,
            runtime=runtime,
            case_results=all_results,
        )

    case_selections = select_case_thresholds(tuple(all_results))
    print("TC   mu L_RA Nant default selected PMD         PFD         use   verdict")
    print("-" * 82)
    for item in case_selections:
        print(
            f"{item.case_ids[0]:4d} {item.numerology:2d} {item.l_ra:4d} "
            f"{item.antennas:4d} {item.default_threshold:7.1f} "
            f"{item.selected_threshold:8.1f} {item.worst_pmd:11.5g} "
            f"{item.worst_pfd:11.5g} {item.target_utilization:5.2f} "
            f"{'PASS' if item.feasible else 'NO FEASIBLE VALUE'}"
        )

    selections = select_group_thresholds(tuple(all_results))
    print("\nShared detector-table selections:")
    print(
        "mu L_RA Nant Cases       default selected worst PMD   "
        "worst PFD   use   verdict"
    )
    print("-" * 88)
    for item in selections:
        cases_text = "/".join(str(case) for case in item.case_ids)
        print(
            f"{item.numerology:2d} {item.l_ra:4d} {item.antennas:4d} "
            f"{cases_text:11s} {item.default_threshold:7.1f} "
            f"{item.selected_threshold:8.1f} {item.worst_pmd:11.5g} "
            f"{item.worst_pfd:11.5g} {item.target_utilization:5.2f} "
            f"{'PASS' if item.feasible else 'NO FEASIBLE VALUE'}"
        )
    print(
        "\nSelection minimizes the worst of PMD/0.001 and PFD/0.01 across "
        "both channel cases in each (mu, L_RA, antenna-count) group."
    )
    print(f"Elapsed time is {time.perf_counter() - started:.3f} seconds.")

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "settings": {
                "miss_frames": args.miss_frames,
                "false_frames": args.false_frames,
                "pmd_target": PMD_TARGET,
                "pfd_target": PFD_TARGET,
                "thresholds": thresholds,
                "execution": args.fidelity,
                "precision": args.precision,
                "noise_backend": args.noise_backend,
                "gpu_ids": gpu_ids,
            },
            "cases": [asdict(result) for result in all_results],
            "case_selections": [asdict(selection) for selection in case_selections],
            "selections": [asdict(selection) for selection in selections],
        }
        args.output_json.write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        print(f"Machine-readable results: {args.output_json}")
    return int(any(not selection.feasible for selection in case_selections))


def _main(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    try:
        return _execute(args)
    except ValueError as error:
        parser.error(str(error))
    return 2


__all__ = [
    "PrachThresholdCaseResult",
    "PrachThresholdSelection",
    "select_case_thresholds",
    "select_group_thresholds",
]

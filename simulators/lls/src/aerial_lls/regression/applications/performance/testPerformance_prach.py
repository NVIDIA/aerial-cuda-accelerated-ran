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

"""LLS PRACH performance CLI backed by GPU-native aerial_lls."""

from __future__ import annotations

import argparse
import time
from collections.abc import Iterable as _Iterable
from dataclasses import dataclass
from typing import Any as _Any

import numpy as np
import torch

from aerial_lls.prach import (
    performance_case_ids,
    performance_cfg_row,
)
from aerial_lls.prach.performance import run_prach_performance_sweep
from aerial_lls.regression.applications.gentv.testCompGenTV_prach import _Tee as _Tee
from aerial_lls.regression.applications.performance.testPerformance_pusch import (
    _parse_snr_offsets,
)
from aerial_lls.regression.parallel_cases import (
    resolve_cli_device,
    validate_workers,
    worker_device,
)
from aerial_lls.runtime import ExecutionPolicy

_SEPARATOR = "-" * 112
_HEADER = (
    "TC#  Nframe mu  cfg root zone  prmb Nant N_PRB     channelType     "
    "CFO N_nc   SNR  SNRoffset  total  false  miss"
)
_CASES = performance_case_ids()


@dataclass(frozen=True, slots=True)
class _PrachPerformancePoint:
    case_id: int
    offset: float
    total: int
    false_count: int
    miss_count: int

    @property
    def pfd(self) -> float:
        return self.false_count / self.total

    @property
    def pmd(self) -> float:
        return self.miss_count / self.total


@dataclass(frozen=True, slots=True)
class _PrachPerformanceOutcome:
    total: int
    failed: int
    points: dict[int, tuple[_PrachPerformancePoint, ...]]


def _append_prach_performance_case_selection_part(part: str, cases: list[int]) -> None:
    """Append one numeric case selection using the command's existing range rules."""
    if ":" in part:
        bounds = part.split(":")
        if len(bounds) not in (2, 3):
            raise ValueError("caseSet is not supported")
        start = int(bounds[0])
        step = 1 if len(bounds) == 2 else int(bounds[1])
        end = int(bounds[-1])
        if step == 0 or (end - start) * step < 0:
            raise ValueError("caseSet is not supported")
        cases.extend(range(start, end + (1 if step > 0 else -1), step))
    elif "-" in part:
        (start, end) = (int(item) for item in part.split("-", 1))
        if end < start:
            raise ValueError("caseSet is not supported")
        cases.extend(range(start, end + 1))
    else:
        cases.append(int(part))


def _parse_cases(value: object) -> list[int]:
    if isinstance(value, int):
        return [value]
    if isinstance(value, str):
        tokens = value.replace(",", " ").split()
    else:
        tokens = [str(item) for item in value]  # type: ignore[arg-type]
    if not tokens or (
        len(tokens) == 1 and tokens[0] in {"full", "compact", "selected"}
    ):
        return list(_CASES)
    cases: list[int] = []
    for token in tokens:
        for part in token.split(","):
            _append_prach_performance_case_selection_part(part, cases)
    return cases


def _validate_policy(arguments: dict[str, object]) -> None:
    fidelity = str(arguments["fidelity"])
    precision = str(arguments["precision"])
    noise = str(arguments["noise_backend"])
    if fidelity == "exact" and (precision != "fp64" or noise != "threefry"):
        raise ValueError("exact PRACH performance requires fp64 and Threefry noise")
    if fidelity == "fast" and (precision, noise) not in {
        ("fp32", "torch"),
        ("fp32", "threefry"),
        ("fp64", "threefry"),
    }:
        raise ValueError(
            "fast PRACH performance requires fp32 with Torch or Threefry, "
            "or fp64 with Threefry noise"
        )


def _run_prach_performance_case(
    case_id: int,
    arguments: dict[str, object],
) -> tuple[_PrachPerformancePoint, ...]:
    """Run all requested SNR offsets for one case in a stable worker."""

    arguments = dict(arguments)
    arguments["device"] = worker_device(str(arguments["device"]))
    _validate_policy(arguments)
    torch.set_num_threads(int(arguments["torch_threads"]))
    policy = ExecutionPolicy(
        device=str(arguments["device"]),
        fidelity=str(arguments["fidelity"]),  # type: ignore[arg-type]
        precision=str(arguments["precision"]),  # type: ignore[arg-type]
        noise_backend=str(arguments["noise_backend"]),  # type: ignore[arg-type]
        torch_threads=int(arguments["torch_threads"]),
    )
    row = performance_cfg_row(case_id)
    points: list[_PrachPerformancePoint] = []
    sweep = run_prach_performance_sweep(
        case_id,
        tuple(float(value) for value in arguments["snr_offsets"]),
        frames=int(arguments["frames"]),
        false_detection=bool(arguments["false_detection"]),
        policy=policy,
    )
    for accepted in sweep:
        offset = accepted.offset_db
        result = accepted.result
        point = _PrachPerformancePoint(
            case_id=case_id,
            offset=float(offset),
            total=int(result.total_count.item()),
            false_count=int(result.false_count.item()),
            miss_count=int(result.miss_count.item()),
        )
        points.append(point)
        print(
            "%4d %4d %4d %4d %4d %4d %4d %4d  %4d %18s  %4d %3d  "
            "%5.1f   %4.1f      %4d  %4d  %4d"
            % (
                case_id,
                int(arguments["frames"]),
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
                float(offset),
                point.total,
                point.false_count,
                point.miss_count,
            )
        )
    return tuple(points)


def _run_prach_performance_case_timed(
    case_id: int,
    arguments: dict[str, object],
) -> tuple[tuple[_PrachPerformancePoint, ...], float, float]:
    started = time.perf_counter()
    points = _run_prach_performance_case(case_id, arguments)
    return points, started, time.perf_counter()


def _collect_prach_performance_points(
    ordered_cases: list[int], results: _Iterable[_Any], frames: int
) -> dict[int, tuple[_PrachPerformancePoint, ...]]:
    """Project campaign points into the existing per-case metrics and print each report row."""
    points_by_case: dict[int, tuple[_PrachPerformancePoint, ...]] = {}
    for case, case_result in zip(ordered_cases, results, strict=True):
        row = performance_cfg_row(case)
        points = []
        for result in case_result.points:
            details = result.details
            point = _PrachPerformancePoint(
                case_id=case,
                offset=float(result.snr_offset_db),
                total=int(result.trials),
                false_count=round(float(details.pfd) * int(result.trials)),
                miss_count=round(float(details.pmd) * int(result.trials)),
            )
            points.append(point)
            print(
                "%4d %4d %4d %4d %4d %4d %4d %4d  %4d %18s  %4d %3d  %5.1f   %4.1f      %4d  %4d  %4d"
                % (
                    case,
                    frames,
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
                    point.total,
                    point.false_count,
                    point.miss_count,
                )
            )
        points_by_case[case] = tuple(points)
    return points_by_case


def _execute(
    cases: list[int],
    offsets: list[float],
    *,
    frames: int,
    false_detection: bool,
    workers: int,
    device: str,
    fidelity: str,
    precision: str,
    noise_backend: str,
    torch_threads: int,
    emit_summary: bool = True,
) -> _PrachPerformanceOutcome:
    validate_workers(workers)
    unsupported = sorted(set(cases) - set(_CASES))
    if unsupported:
        raise ValueError(
            "PRACH performance cases not configured: "
            + " ".join(str(case) for case in unsupported)
        )
    if frames < 1:
        raise ValueError("frames must be positive")
    arguments: dict[str, object] = {
        "frames": frames,
        "false_detection": false_detection,
        "snr_offsets": tuple(offsets),
        "device": device,
        "fidelity": fidelity,
        "precision": precision,
        "noise_backend": noise_backend,
        "torch_threads": torch_threads,
    }
    _validate_policy(arguments)
    started = time.perf_counter()
    if emit_summary:
        print(
            "Test PRACH false detection rate:"
            if false_detection
            else "Test PRACH miss detection rate:"
        )
        print(f"\n{_HEADER}")
        print(_SEPARATOR)
    requested = set(cases)
    ordered = [case for case in _CASES if case in requested]
    from aerial_lls.regression.applications.performance.run_perfsim import (
        PerformanceTask,
    )
    from aerial_lls.regression.performance_campaign import (
        run_performance_compatibility_campaign,
    )

    metric = "PFD" if false_detection else "PMD"
    target = 0.01 if false_detection else 0.001
    tasks = tuple(
        PerformanceTask(
            family_id=0,
            channel="prach",
            case_id=case,
            family="false-preamble detection"
            if false_detection
            else "missed-preamble detection",
            metric=metric,
            target=target,
            required_snr_db=performance_cfg_row(case).required_snr_db,
            trials_per_frame=1,
            frames=frames,
            false_detection=false_detection,
        )
        for case in ordered
    )
    policy = ExecutionPolicy(
        device=device,
        fidelity=fidelity,
        precision=precision,
        noise_backend=noise_backend,
        torch_threads=torch_threads,
    )
    results = run_performance_compatibility_campaign(
        tasks,
        tuple(tuple(float(value) for value in offsets) for _task in tasks),
        execution_policy=policy,
        workers=workers,
        identity=f"testPerformance-prach-{metric.lower()}",
    )
    points_by_case = _collect_prach_performance_points(ordered, results, frames)
    failed = sum(
        any(point.pfd > 0.01 or point.pmd > 0.001 for point in points)
        for points in points_by_case.values()
    )
    if emit_summary:
        print(_SEPARATOR)
        print(
            f"Total TC = {len(ordered)}, PASS = {len(ordered) - failed}, "
            f"FAIL = {failed}\n"
        )
        print(f"Elapsed time is {time.perf_counter() - started:.6f} seconds.\n")
    return _PrachPerformanceOutcome(len(ordered), failed, points_by_case)


def _validate_prach_performance_batch_configuration(
    batch_configuration: object | None,
) -> None:
    """Validate the existing PRACH batch-mode and configuration-save compatibility flags."""
    if batch_configuration is not None:
        mode = int(
            batch_configuration.get("batchsimMode", 0)
            if isinstance(batch_configuration, dict)
            else getattr(batch_configuration, "batchsimMode", 0)
        )
        cfg_mode = int(
            batch_configuration.get("cfgMode", 0)
            if isinstance(batch_configuration, dict)
            else getattr(batch_configuration, "cfgMode", 0)
        )
        if mode or cfg_mode:
            raise ValueError(
                "aerial_lls does not implement PRACH batch/config-save mode"
            )


def testPerformance_prach(
    caseSet: object = "full",
    SNRoffset: object = 0,
    Nframe: int = 1,
    falseDetectionTest: int = 0,
    batchsimCfg: object | None = None,
    relNum: int = 10000,
    *,
    workers: int = 1,
    snr_batch_size: object = "auto",
    snr_db_margin: float | None = None,
    _emit_summary: bool = True,
    _device: str = "cuda:0",
    _fidelity: str = "exact",
    _precision: str | None = None,
    _noise_backend: str = "auto",
    _torch_threads: int = 1,
):
    """Preserve LLS's programmatic PRACH performance contract."""

    _validate_prach_performance_batch_configuration(batchsimCfg)
    if relNum != 10000:
        raise ValueError("PRACH performance requires relNum=10000")
    if snr_batch_size not in {"auto", 1, 2, 4, "1", "2", "4"}:
        raise ValueError("snr_batch_size must be auto, 1, 2, or 4")
    if snr_db_margin is not None:
        raise ValueError("PRACH SNR margin reporting is not yet migrated")
    cases = _parse_cases(caseSet)
    offsets = (
        _parse_snr_offsets(SNRoffset)
        if isinstance(SNRoffset, str)
        else [float(SNRoffset)]
        if isinstance(SNRoffset, (int, float))
        else [float(value) for value in SNRoffset]  # type: ignore[union-attr]
    )
    precision = _precision or ("fp32" if _fidelity == "fast" else "fp64")
    noise = (
        ("torch" if _fidelity == "fast" else "threefry")
        if _noise_backend == "auto"
        else _noise_backend
    )
    outcome = _execute(
        cases,
        offsets,
        frames=int(Nframe),
        false_detection=bool(falseDetectionTest),
        workers=workers,
        device=worker_device(_device),
        fidelity=_fidelity,
        precision=precision,
        noise_backend=noise,
        torch_threads=_torch_threads,
        emit_summary=_emit_summary,
    )
    shape = (len(_CASES), len(offsets))
    pfd = np.zeros(shape, dtype=np.float64)
    pmd = np.zeros(shape, dtype=np.float64)
    row_indices = {case: index for index, case in enumerate(_CASES)}
    for case, points in outcome.points.items():
        pfd[row_indices[case], :] = [point.pfd for point in points]
        pmd[row_indices[case], :] = [point.pmd for point in points]
    return outcome.total, outcome.failed, pfd, pmd


def _main(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    try:
        device, gpu_ids = resolve_cli_device(
            args.device, args.gpu_ids, workers=args.workers
        )
        cases = _parse_cases(args.caseSet or "full")
        offsets = _parse_snr_offsets(args.snr_offset)
    except ValueError as error:
        parser.error(str(error))
    fidelity = args.fidelity or "exact"
    precision = args.precision or ("fp32" if fidelity == "fast" else "fp64")
    noise = args.noise_backend
    if noise == "auto":
        noise = "torch" if fidelity == "fast" else "threefry"
    if args.rel_num != 10000:
        parser.error("PRACH performance requires --rel-num 10000")
    if args.snr_db_margin is not None:
        parser.error("PRACH SNR margin reporting is not yet migrated")
    try:
        outcome = _execute(
            cases,
            offsets,
            frames=args.frames,
            false_detection=bool(args.false_detection),
            workers=args.workers,
            device=device,
            fidelity=fidelity,
            precision=precision,
            noise_backend=noise,
            torch_threads=args.torch_threads,
        )
    except ValueError as error:
        parser.error(str(error))
    return int(outcome.failed or outcome.total == 0)


__all__ = ["testPerformance_prach"]

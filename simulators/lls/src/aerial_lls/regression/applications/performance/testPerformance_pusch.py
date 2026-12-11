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

"""LLS PUSCH performance CLI."""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from aerial_lls.pusch import (
    FULL_ORDINARY_PERFORMANCE_CASES,
    FULL_PERFORMANCE_CASES,
    RUNNABLE_MMIMO_PERFORMANCE_CASES,
    performance_case_spec,
)
from aerial_lls.pusch.catalogs.performance import pusch_performance_case
from aerial_lls.regression.applications.gentv.testCompGenTV_pusch import (
    _positive_integer as _positive_integer,
)
from aerial_lls.regression.applications.gentv.testCompGenTV_pusch import _Tee as _Tee
from aerial_lls.regression.parallel_cases import (
    configure_gpu_ids as configure_gpu_ids,
)
from aerial_lls.regression.parallel_cases import (
    replay_output as replay_output,
)
from aerial_lls.regression.parallel_cases import (
    resolve_cli_device as resolve_cli_device,
)
from aerial_lls.regression.parallel_cases import (
    run_case_calls as run_case_calls,
)
from aerial_lls.regression.parallel_cases import (
    validate_workers,
    worker_device,
)
from aerial_lls.regression.performance_snr_margin import (
    margin_result,
    print_margin_report,
    resolve_margin_target,
    validate_margin_request,
)
from aerial_lls.runtime import ExecutionPolicy
from aerial_lls.sim import SimulationSession

if TYPE_CHECKING:
    from aerial_lls.regression.performance_campaign import CompatibilityPerformanceCase


_HEADER = (
    "TC#    Nframe      FRC            Chan       rxAnt  SNR  SNRoffset  "
    "CFO   delay   nCB  errCB   CBer   nTB  errTB   TBer Csi1Ber Csi2Ber "
    "cfoErr toErr sinrErr postSinrErr chEstNmseDb"
)
_SEPARATOR = "-" * 180


_CASES = {
    case_id: performance_case_spec(case_id)
    for case_id in (
        *FULL_ORDINARY_PERFORMANCE_CASES,
        *RUNNABLE_MMIMO_PERFORMANCE_CASES,
    )
}
_CATALOG_CASES = tuple(FULL_PERFORMANCE_CASES)


def _report_title(mode: int) -> str:
    return {
        0: "Test PUSCH data detection performance:",
        1: "Test PUSCH UCI detection performance:",
        2: "Test PUSCH transform precoding detection performance:",
        3: "Test PUSCH 1e-5 BLER detection performance:",
        7: "Test mMIMO SRS/BFW/PUSCH performance:",
        8: "Test PUSCH BLER with TDL/CDL channel model:",
        9: "Test PUSCH other performance:",
        10: "Test PUSCH UL measurement:",
        11: "Test PUSCH BLER with AWGN channel:",
        12: "Test PUSCH BLER with fading channel:",
    }.get(int(mode), "Test PUSCH other performance:")


def _append_pusch_performance_case_selector(part: str, cases: list[int]) -> None:
    """Append one numeric case selector using the command's existing range and error rules."""
    if ":" in part:
        values = part.split(":")
        if len(values) not in (2, 3):
            raise ValueError("caseSet is not supported")
        start = int(values[0])
        step = 1 if len(values) == 2 else int(values[1])
        end = int(values[-1])
        if step == 0 or (end - start) * step < 0:
            raise ValueError("caseSet is not supported")
        cases.extend(range(start, end + (1 if step > 0 else -1), step))
    elif "-" in part:
        (start, end) = part.split("-", 1)
        if not start.isdigit() or not end.isdigit() or int(end) < int(start):
            raise ValueError("caseSet is not supported")
        cases.extend(range(int(start), int(end) + 1))
    elif part.isdigit():
        cases.append(int(part))
    else:
        raise ValueError("caseSet is not supported")


def _parse_cases(tokens: list[str], mode: int) -> list[int]:
    if not tokens:
        tokens = ["selected"]
    if len(tokens) == 1 and tokens[0] in {"selected", "compact", "full"}:
        # LLS's symbolic mode-0 range is TC7001:TC7030.  TC7992 is also a
        # mode-0 case, but runRegression invokes it explicitly after the range.
        return [
            case
            for case, spec in _CASES.items()
            if spec.mode == int(mode) and not (int(mode) == 0 and case == 7992)
        ]
    cases = []
    for token in tokens:
        for part in token.split(","):
            _append_pusch_performance_case_selector(part, cases)
    return cases


def _parse_snr_offsets(value: str) -> list[float]:
    offsets: list[float] = []
    for token in str(value).replace(",", " ").split():
        if ":" not in token:
            offsets.append(float(token))
            continue
        parts = token.split(":")
        if len(parts) not in (2, 3):
            raise ValueError(f"invalid MATLAB SNR vector: {token}")
        start = float(parts[0])
        step = 1.0 if len(parts) == 2 else float(parts[1])
        end = float(parts[-1])
        if step == 0 or (end - start) * step < 0:
            raise ValueError(f"invalid MATLAB SNR vector: {token}")
        count = int((end - start) / step + 1e-12) + 1
        offsets.extend(start + step * index for index in range(count))
    if not offsets:
        raise ValueError("--snr-offset must contain at least one value")
    if not all(np.isfinite(offset) for offset in offsets):
        raise ValueError("--snr-offset must contain finite values")
    return offsets


def _case_metric(case_id: int) -> str:
    return pusch_performance_case(case_id).acceptance.metric


@dataclass(frozen=True, slots=True)
class _PerformancePoint:
    case_id: int
    offset: float
    snr_db: float
    cber: float
    tber: float
    csi1_ber: float
    csi2_ber: float
    cfo_error_hz: float
    timing_error_microseconds: float
    sinr_error_db: float
    post_eq_sinr_error_db: float
    channel_estimation_nmse_db: float


@dataclass(frozen=True, slots=True)
class _PerformanceOutcome:
    total: int
    failed: int
    points: dict[int, tuple[_PerformancePoint, ...]]


def _validate_run_arguments(args: argparse.Namespace) -> None:
    try:
        validate_workers(args.workers)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    if any(case not in _CASES for case in args.case_set):
        raise SystemExit(
            "aerial_lls PUSCH performance currently accepts "
            + ", ".join(f"TC{case}" for case in _CASES)
        )
    incompatible = [case for case in args.case_set if _CASES[case].mode != args.mode]
    if incompatible:
        raise SystemExit(
            f"--mode {args.mode} does not select "
            + ", ".join(f"TC{case}" for case in incompatible)
        )
    if args.rel_num != 10000:
        raise SystemExit("migrated closure requires --rel-num 10000")
    if args.fidelity == "exact":
        if args.precision != "fp64" or args.noise_backend != "threefry":
            raise SystemExit(
                "exact performance requires --precision fp64 --noise-backend threefry"
            )
    elif (args.precision, args.noise_backend) not in {
        ("fp32", "torch"),
        ("fp32", "threefry"),
        ("fp64", "threefry"),
    }:
        raise SystemExit(
            "fast performance requires --precision fp32 with "
            "--noise-backend torch or threefry, or --precision fp64 "
            "with --noise-backend threefry"
        )


def _point_failed(point: _PerformancePoint) -> bool:
    return pusch_performance_case(point.case_id).acceptance.failed(point)


def _run_pusch_performance_case(
    case_id: int,
    arguments: dict[str, object],
) -> tuple[_PerformancePoint, ...]:
    """Run every requested SNR point for one case in the same worker."""

    device = worker_device(str(arguments["device"]))
    torch_threads = int(arguments["torch_threads"])
    torch.set_num_threads(torch_threads)
    spec = _CASES[case_id]
    points = []
    policy = ExecutionPolicy(
        device=device,
        fidelity=str(arguments["fidelity"]),
        precision=str(arguments["precision"]),
        noise_backend=str(arguments["noise_backend"]),
        torch_threads=torch_threads,
    )
    catalog_result = pusch_performance_case(case_id).run(
        frames=int(arguments["frames"]),
        snr_offsets_db=tuple(float(value) for value in arguments["snr_offsets"]),
        policy=policy,
        session_factory=SimulationSession,
        legacy_slot_channel=bool(arguments.get("legacy_slot_channel", False)),
    )
    for api_point in catalog_result.points:
        offset = api_point.snr_offset_db
        result = api_point.accepted
        point = _PerformancePoint(
            case_id=case_id,
            offset=offset,
            snr_db=api_point.snr_db,
            cber=float(result.cber.item()),
            tber=float(result.tber.item()),
            csi1_ber=float(result.csi1_ber.item()),
            csi2_ber=float(result.csi2_ber.item()),
            cfo_error_hz=float(result.cfo_error_hz.item()),
            timing_error_microseconds=float(result.timing_error_microseconds.item()),
            sinr_error_db=float(result.sinr_error_db.item()),
            post_eq_sinr_error_db=float(result.post_eq_sinr_error_db.item()),
            channel_estimation_nmse_db=float(result.channel_estimation_nmse_db.item()),
        )
        points.append(point)
        values = (
            case_id,
            int(arguments["frames"]),
            spec.frc,
            spec.channel,
            spec.receive_antennas,
            spec.required_snr_db,
            offset,
            spec.cfo_hz,
            spec.delay_seconds * 1e6,
            int(result.code_blocks.item()),
            int(result.code_block_errors.item()),
            point.cber,
            int(result.transport_blocks.item()),
            int(result.transport_block_errors.item()),
            point.tber,
            point.csi1_ber,
            point.csi2_ber,
            int(round(point.cfo_error_hz)),
            point.timing_error_microseconds,
            point.sinr_error_db,
            point.post_eq_sinr_error_db,
            point.channel_estimation_nmse_db,
        )
        print(
            "%4d  % 4d   %12s  %15s  %4d   %4.1f     %4.1f   %4d   %4.1f  "
            "%5d  %5d  %4.3f  %4d  %4d   %4.3f   %4.3f   %4.3f %4d    "
            "%4.2f  %4.2f     %4.2f      %7.2f" % values
        )
    return tuple(points)


def _run_pusch_performance_case_timed(
    case_id: int,
    arguments: dict[str, object],
) -> tuple[tuple[_PerformancePoint, ...], float, float]:
    """Run one case and return worker-local timing for profile reporting."""

    started = time.perf_counter()
    points = _run_pusch_performance_case(case_id, arguments)
    return points, started, time.perf_counter()


def _performance_worker_arguments(args: argparse.Namespace) -> dict[str, object]:
    return {
        "frames": args.frames,
        "snr_offsets": tuple(args.snr_offsets),
        "device": args.device,
        "fidelity": args.fidelity,
        "precision": args.precision,
        "noise_backend": args.noise_backend,
        "torch_threads": args.torch_threads,
        "legacy_slot_channel": bool(getattr(args, "legacy_slot_channel", False)),
    }


def _project_and_print_pusch_case_points(
    case_id: int, case_result: CompatibilityPerformanceCase, args: argparse.Namespace
) -> list[_PerformancePoint]:
    """Convert and print the campaign points for one PUSCH performance case."""
    points = []
    spec = _CASES[case_id]
    for result in case_result.points:
        details = result.details
        point = _PerformancePoint(
            case_id=case_id,
            offset=float(result.snr_offset_db),
            snr_db=float(details.snr_db),
            cber=float(details.cber),
            tber=float(details.tber),
            csi1_ber=float(details.csi1_ber),
            csi2_ber=float(details.csi2_ber),
            cfo_error_hz=float(details.cfo_error_hz),
            timing_error_microseconds=float(details.timing_error_microseconds),
            sinr_error_db=float(details.sinr_error_db),
            post_eq_sinr_error_db=float(details.post_eq_sinr_error_db),
            channel_estimation_nmse_db=float(details.channel_estimation_nmse_db),
        )
        points.append(point)
        transport_blocks = (
            result.trials
            if details.transport_blocks is None
            else int(details.transport_blocks)
        )
        transport_block_errors = (
            round(point.tber * transport_blocks)
            if details.transport_block_errors is None
            else int(details.transport_block_errors)
        )
        print(
            "%4d  % 4d   %12s  %15s  %4d   %4.1f     %4.1f   "
            "%4d   %4.1f  %5d  %5d  %4.3f  %4d  %4d   %4.3f   "
            "%4.3f   %4.3f %4d    %4.2f  %4.2f     %4.2f      %7.2f"
            % (
                case_id,
                args.frames,
                spec.frc,
                spec.channel,
                spec.receive_antennas,
                spec.required_snr_db,
                point.offset,
                spec.cfo_hz,
                spec.delay_seconds * 1e6,
                int(details.code_blocks),
                int(details.code_block_errors),
                point.cber,
                transport_blocks,
                transport_block_errors,
                point.tber,
                point.csi1_ber,
                point.csi2_ber,
                int(round(point.cfo_error_hz)),
                point.timing_error_microseconds,
                point.sinr_error_db,
                point.post_eq_sinr_error_db,
                point.channel_estimation_nmse_db,
            )
        )
    return points


def _collect_pusch_case_rates_and_failures(
    args: argparse.Namespace,
    case_set: list[int],
    projected: tuple[CompatibilityPerformanceCase, ...],
    points_by_case: dict[int, tuple[_PerformancePoint, ...]],
    case_rates: dict[int, list[float]],
    failed_cases: set[int],
) -> None:
    """Collect report rates and retain catalog failures before margin classification."""
    for case_id, points in points_by_case.items():
        metric = pusch_performance_case(case_id).acceptance.metric
        rates = [
            point.csi1_ber
            if metric == "CSI1 BER"
            else point.csi2_ber
            if metric == "CSI2 BER"
            else point.tber
            for point in points
        ]
        case_rates[case_id] = rates
        accepted = projected[case_set.index(case_id)].accepted
        if args.margin_target is None and (not all(accepted)):
            failed_cases.add(case_id)


def _execute(
    args: argparse.Namespace,
    *,
    emit_header: bool = True,
    emit_footer: bool = True,
) -> _PerformanceOutcome:
    _validate_run_arguments(args)

    started = time.perf_counter()
    if emit_header:
        print(_report_title(args.mode))
        print(f"\n{_HEADER}")
        print(_SEPARATOR)
    failed_cases: set[int] = set()
    case_rates: dict[int, list[float]] = {}
    points_by_case: dict[int, tuple[_PerformancePoint, ...]] = {}
    requested = set(args.case_set)
    case_set = [case_id for case_id in _CASES if case_id in requested]
    from aerial_lls.regression.applications.performance.run_perfsim import (
        PerformanceTask,
    )
    from aerial_lls.regression.performance_campaign import (
        run_performance_compatibility_campaign,
    )

    tasks = tuple(
        PerformanceTask(
            family_id=0,
            channel="pusch",
            case_id=case_id,
            family=f"mode {args.mode}",
            metric=pusch_performance_case(case_id).acceptance.metric,
            target=pusch_performance_case(case_id).acceptance.maximum_error_rate,
            required_snr_db=_CASES[case_id].required_snr_db,
            trials_per_frame=1,
            frames=args.frames,
            pusch_mode=args.mode,
            catalog_acceptance=True,
        )
        for case_id in case_set
    )
    policy = ExecutionPolicy(
        device=args.device,
        fidelity=args.fidelity,
        precision=args.precision,
        noise_backend=args.noise_backend,
        torch_threads=args.torch_threads,
    )
    projected = run_performance_compatibility_campaign(
        tasks,
        tuple(tuple(args.snr_offsets) for _task in tasks),
        execution_policy=policy,
        workers=args.workers,
        legacy_slot_channel=bool(getattr(args, "legacy_slot_channel", False)),
        identity=f"testPerformance-pusch-mode-{args.mode}",
    )
    for case_id, case_result in zip(case_set, projected, strict=True):
        points = _project_and_print_pusch_case_points(case_id, case_result, args)
        points_by_case[case_id] = tuple(points)
    _collect_pusch_case_rates_and_failures(
        args=args,
        case_set=case_set,
        projected=projected,
        points_by_case=points_by_case,
        case_rates=case_rates,
        failed_cases=failed_cases,
    )
    margin_results = []
    if args.margin_target is not None:
        margin_results = [
            margin_result(
                case=case_id,
                metric=_case_metric(case_id),
                required_rate=args.margin_target,
                required_snr=performance_case_spec(case_id).required_snr_db,
                offsets=args.snr_offsets,
                rates=case_rates[case_id],
            )
            for case_id in case_set
        ]
        failed_cases = {
            result.case
            for result in margin_results
            if result.margin is None or result.margin < -1e-12
        }
    total = len(case_set)
    failed = len(failed_cases)
    if emit_footer:
        print(_SEPARATOR)
        print(f"Total TC = {total}, PASS = {total - failed}, FAIL = {failed}\n")
        print(f"Elapsed time is {time.perf_counter() - started:.6f} seconds.\n")
    if margin_results:
        print_margin_report(margin_results, args.mode)
    return _PerformanceOutcome(total, failed, points_by_case)


def _run(args: argparse.Namespace) -> int:
    outcome = _execute(args)
    return int(outcome.failed or outcome.total == 0)


def _batch_value(batch: object | None, name: str, default: object) -> object:
    if batch is None:
        return default
    if isinstance(batch, dict):
        return batch.get(name, default)
    return getattr(batch, name, default)


def _programmatic_offsets(value: object) -> list[float]:
    if isinstance(value, (int, float, np.integer, np.floating)):
        numeric = float(value)
        if not np.isfinite(numeric):
            raise ValueError("SNRoffset must contain finite values")
        return [numeric]
    if isinstance(value, str):
        return _parse_snr_offsets(value)
    try:
        values = [float(item) for item in value]
    except (TypeError, ValueError) as error:
        raise ValueError("SNRoffset must contain numeric values") from error
    if not values:
        raise ValueError("SNRoffset must contain at least one value")
    if not all(np.isfinite(value) for value in values):
        raise ValueError("SNRoffset must contain finite values")
    return values


def _programmatic_cases(case_set: object, mode: int) -> list[int]:
    if isinstance(case_set, int):
        return [case_set]
    if isinstance(case_set, str):
        return _parse_cases(case_set.replace(",", " ").split(), mode)
    try:
        return [int(value) for value in case_set]
    except (TypeError, ValueError) as error:
        raise ValueError("caseSet/puschTestMode is not supported") from error


def _project_pusch_performance_outcome_arrays(
    outcome: _PerformanceOutcome, offsets: list[float]
) -> tuple[
    tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    np.ndarray,
    np.ndarray,
]:
    """Project PUSCH case points into the catalog-indexed compatibility arrays."""
    shape = (len(_CATALOG_CASES), len(offsets))
    cber = np.zeros(shape, dtype=np.float64)
    tber = np.zeros(shape, dtype=np.float64)
    csi1 = np.zeros(shape, dtype=np.float64)
    csi2 = np.zeros(shape, dtype=np.float64)
    cfo = np.zeros(shape, dtype=np.float64)
    timing = np.zeros(shape, dtype=np.float64)
    snrs = np.zeros(shape, dtype=np.float64)
    row_indices = {case_id: index for (index, case_id) in enumerate(_CATALOG_CASES)}
    for case_id, points in outcome.points.items():
        row = row_indices[case_id]
        cber[row, :] = [point.cber for point in points]
        tber[row, :] = [point.tber for point in points]
        csi1[row, :] = [point.csi1_ber for point in points]
        csi2[row, :] = [point.csi2_ber for point in points]
        cfo[row, :] = [point.cfo_error_hz for point in points]
        timing[row, :] = [point.timing_error_microseconds for point in points]
        snrs[row, :] = [point.snr_db for point in points]
    result = (outcome.total, outcome.failed, cber, tber, cfo, timing, snrs)
    return (result, csi1, csi2)


def testPerformance_pusch(
    caseSet: object = "full",
    SNRoffset: object = 0,
    Nframe: int = 1,
    puschTestMode: int = 0,
    batchsimCfg: object | None = None,
    relNum: int = 10000,
    *,
    workers: int = 1,
    snr_db_margin: float | None = None,
    snr_margin_tber: float | None = None,
    _emit_header: bool = True,
    _emit_footer: bool = True,
    _return_margin_rates: bool = False,
    _device: str = "cuda:0",
    _fidelity: str = "exact",
    _precision: str | None = None,
    _noise_backend: str = "auto",
    _torch_threads: int = 1,
    _legacy_slot_channel: bool = False,
):
    """LLS programmatic PUSCH performance entry point."""

    batch_mode = int(_batch_value(batchsimCfg, "batchsimMode", 0))
    cfg_mode = int(_batch_value(batchsimCfg, "cfgMode", 0))
    test_version = str(_batch_value(batchsimCfg, "test_version", "38.104.v16.4"))
    if batch_mode != 0 or cfg_mode != 0:
        raise ValueError(
            "aerial_lls does not yet implement PUSCH batch/configuration-save mode"
        )
    if test_version != "38.104.v16.4":
        raise ValueError(f"unsupported PUSCH test_version {test_version!r}")
    mode = int(puschTestMode)
    cases = _programmatic_cases(caseSet, mode)
    offsets = _programmatic_offsets(SNRoffset)
    try:
        margin_target = resolve_margin_target(snr_db_margin, snr_margin_tber)
        margin_target = validate_margin_request(margin_target, offsets)
    except ValueError as error:
        raise ValueError(str(error)) from error
    args = argparse.Namespace(
        case_set=cases,
        mode=mode,
        frames=int(Nframe),
        snr_offsets=offsets,
        margin_target=margin_target,
        rel_num=int(relNum),
        workers=workers,
        device=worker_device(_device),
        fidelity=_fidelity,
        precision=(
            _precision
            if _precision is not None
            else ("fp32" if _fidelity == "fast" else "fp64")
        ),
        noise_backend=(
            ("torch" if _fidelity == "fast" else "threefry")
            if _noise_backend == "auto"
            else _noise_backend
        ),
        torch_threads=_torch_threads,
        legacy_slot_channel=bool(_legacy_slot_channel),
    )
    try:
        outcome = _execute(
            args,
            emit_header=_emit_header,
            emit_footer=_emit_footer,
        )
    except SystemExit as error:
        raise ValueError(str(error)) from error
    result, csi1, csi2 = _project_pusch_performance_outcome_arrays(outcome, offsets)
    return (*result, csi1, csi2) if _return_margin_rates else result


__all__ = ["testPerformance_pusch"]

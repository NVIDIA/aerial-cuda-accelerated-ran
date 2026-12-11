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

"""LLS GPU PUCCH performance CLI."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from aerial_lls.pucch import performance_case_ids as performance_case_ids
from aerial_lls.pucch import performance_cfg_row, performance_selection
from aerial_lls.pucch.performance import run_pucch_performance_sweep
from aerial_lls.regression.applications.gentv.testCompGenTV_pucch import _Tee as _Tee
from aerial_lls.regression.parallel_cases import (
    resolve_cli_device as resolve_cli_device,
)
from aerial_lls.regression.parallel_cases import (
    validate_workers,
    worker_device,
)
from aerial_lls.runtime import ExecutionPolicy

_HEADER = "TC#  Nframe    mu    PRB         Chan        rxAnt   nSym   SNR   SNRoffset   CFO  delay  total  error    Perr  taErr snrErr"
_SEP = "-" * 124


@dataclass(frozen=True, slots=True)
class _PucchPerformancePoint:
    total: int
    errors: int
    error_rate: float
    timing_rmse_seconds: float
    sinr_rmse_db: float


def _title(fmt, mode):
    descriptions = {
        1: "ACK false detection",
        2: "NACK to ACK detection",
        3: "ACK missed detection rate",
        6: "ACK false detection with UCI multiplexing",
        7: "NACK to ACK detection with UCI multiplexing",
        8: "ACK missed detection rate with UCI multiplexing",
        4: "UCI BLER",
    }
    return f"Test PUCCH format-{fmt} {descriptions[mode]}:"


def _allowed(fmt, mode):
    return (
        0.1
        if fmt in (2, 3)
        else 0.001
        if mode in (2, 7)
        else 0.02
        if fmt == 0 and mode in (3, 8)
        else 0.01
    )


def _parse_cases(case_set, fmt, mode, version="38.104.v16.4"):
    available = performance_selection(fmt, mode, version)
    if isinstance(case_set, str):
        tokens = case_set.replace(",", " ").split()
    elif isinstance(case_set, (int, np.integer)):
        tokens = [str(int(case_set))]
    else:
        tokens = [str(value) for value in case_set]
    if not tokens or tokens[0] in ("full", "compact", "selected"):
        return list(available)
    values = []
    for token in tokens:
        if "-" in token:
            a, b = map(int, token.split("-", 1))
            values.extend(range(a, b + 1))
        else:
            values.append(int(token))
    unsupported = sorted(set(values) - set(available))
    if unsupported:
        raise ValueError(
            "PUCCH performance cases not configured for format/mode: "
            + " ".join(map(str, unsupported))
        )
    return [case for case in available if case in set(values)]


def _run_point(case, arguments):
    arguments = dict(arguments)
    arguments["device"] = worker_device(arguments["device"])
    policy = ExecutionPolicy(
        device=arguments["device"],
        fidelity=arguments["fidelity"],
        precision=arguments["precision"],
        noise_backend=arguments["noise_backend"],
        torch_threads=arguments["torch_threads"],
    )
    accepted = run_pucch_performance_sweep(
        case,
        (float(arguments["offset"]),),
        format_type=arguments["format"],
        test_mode=arguments["mode"],
        frames=arguments["frames"],
        version=arguments["version"],
        policy=policy,
        legacy_slot_channel=bool(arguments.get("legacy_slot_channel", False)),
    )[0]
    config = accepted.config
    result = accepted.result
    row = config.row
    print(
        "%4d  %4d   %4d   %4d   %15s  %4d    %4d   %5.1f     %4.1f   %4d   %4.1f   %5d   %4d   %6.4f  %4.2f  %4.2f"
        % (
            case,
            arguments["frames"],
            row.numerology,
            row.grid_resource_blocks,
            row.channel_type,
            row.gnb_antennas,
            row.symbol_count,
            row.required_snr_db,
            arguments["offset"],
            int(row.cfo_hz),
            row.delay_seconds * 1e6,
            result.total,
            result.errors,
            result.error_rate,
            result.timing_rmse_seconds * 1e6,
            result.sinr_rmse_db,
        )
    )
    return result


def _execute(
    cases,
    offsets,
    *,
    frames,
    fmt,
    mode,
    workers,
    device,
    fidelity,
    precision,
    noise_backend,
    torch_threads,
    legacy_slot_channel=False,
    version="38.104.v16.4",
    emit=True,
):
    validate_workers(workers)
    started = time.perf_counter()
    if emit:
        print(_title(fmt, mode))
        print("\n" + _HEADER)
        print(_SEP)
    from aerial_lls.regression.applications.performance.run_perfsim import (
        PerformanceTask,
    )
    from aerial_lls.regression.performance_campaign import (
        run_performance_compatibility_campaign,
    )

    tasks = tuple(
        PerformanceTask(
            family_id=0,
            channel="pucch",
            case_id=int(case),
            family=f"format {fmt} mode {mode}",
            metric="error rate",
            target=float(_allowed(fmt, mode)),
            required_snr_db=performance_cfg_row(int(case), version).required_snr_db,
            trials_per_frame=1,
            frames=int(frames),
            pucch_format=int(fmt),
            pucch_mode=int(mode),
        )
        for case in cases
    )
    policy = ExecutionPolicy(
        device=device,
        fidelity=fidelity,
        precision=precision,
        noise_backend=noise_backend,
        torch_threads=torch_threads,
    )
    projected = run_performance_compatibility_campaign(
        tasks,
        tuple(tuple(float(value) for value in offsets) for _task in tasks),
        execution_policy=policy,
        workers=workers,
        version=version,
        legacy_slot_channel=bool(legacy_slot_channel),
        identity=f"testPerformance-pucch-{fmt}-{mode}",
    )
    points = {case: [] for case in cases}
    for case, case_result in zip(cases, projected, strict=True):
        row = performance_cfg_row(int(case), version)
        for result in case_result.points:
            details = result.details
            point = _PucchPerformancePoint(
                total=int(result.trials),
                errors=int(result.errors),
                error_rate=float(result.error_rate),
                timing_rmse_seconds=float(details.timing_error_microseconds) * 1e-6,
                sinr_rmse_db=float(details.sinr_error_db),
            )
            points[case].append(point)
            print(
                "%4d  %4d   %4d   %4d   %15s  %4d    %4d   %5.1f     %4.1f   %4d   %4.1f   %5d   %4d   %6.4f  %4.2f  %4.2f"
                % (
                    case,
                    frames,
                    row.numerology,
                    row.grid_resource_blocks,
                    row.channel_type,
                    row.gnb_antennas,
                    row.symbol_count,
                    row.required_snr_db,
                    result.snr_offset_db,
                    int(row.cfo_hz),
                    row.delay_seconds * 1e6,
                    point.total,
                    point.errors,
                    point.error_rate,
                    point.timing_rmse_seconds * 1e6,
                    point.sinr_rmse_db,
                )
            )
    failed = sum(
        any(
            point.error_rate > _allowed(fmt, mode)
            or (mode not in (1, 6) and np.isnan(point.timing_rmse_seconds))
            for point in values
        )
        for values in points.values()
    )
    if emit:
        print(_SEP)
        print(
            f"Total TC = {len(cases)}, PASS = {len(cases) - failed}, FAIL = {failed}\n"
        )
        print(f"Elapsed time is {time.perf_counter() - started:.6f} seconds.\n")
    return len(cases), failed, points


def testPerformance_pucch(
    caseSet="full",
    SNRoffset=0,
    Nframe=1,
    pucchFormat=1,
    pucchTestMode=2,
    batchsimCfg=None,
    relNum=10000,
    *,
    workers=1,
    snr_db_margin=None,
    _emit_summary=True,
    _return_diagnostics=False,
    _device="cuda:0",
    _fidelity="fast",
    _precision="fp32",
    _noise_backend="torch",
    _torch_threads=1,
    _legacy_slot_channel=False,
):
    del relNum, snr_db_margin, _return_diagnostics
    version = (
        getattr(batchsimCfg, "test_version", "38.104.v16.4")
        if batchsimCfg is not None
        else "38.104.v16.4"
    )
    cases = _parse_cases(
        case_set=caseSet, fmt=pucchFormat, mode=pucchTestMode, version=version
    )
    offsets = (
        list(SNRoffset)
        if isinstance(SNRoffset, (list, tuple, np.ndarray))
        else [SNRoffset]
    )
    return _execute(
        cases,
        offsets,
        frames=Nframe,
        fmt=pucchFormat,
        mode=pucchTestMode,
        workers=workers,
        device=_device,
        fidelity=_fidelity,
        precision=_precision,
        noise_backend=_noise_backend,
        torch_threads=_torch_threads,
        legacy_slot_channel=_legacy_slot_channel,
        version=version,
        emit=_emit_summary,
    )


def _offsets(value):
    value = value.strip().strip("[]")
    return [float(x) for x in value.replace(",", " ").split()]


__all__ = ["testPerformance_pucch"]

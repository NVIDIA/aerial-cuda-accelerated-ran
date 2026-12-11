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

"""Complete high-level translation of ``testPerformance_pdsch.m``."""

from __future__ import annotations

import csv
import os
import sys
import time
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from aerial_lls.interop.matlab.structure import struct
from aerial_lls.interop.matlab.yaml_io import WriteYaml
from aerial_lls.pdsch.performance import (
    build_performance_system,
    configure_performance_cdl,
    performance_rows,
    performance_srs_pdu,
    system_for_snr_offset,
)
from aerial_lls.pdsch.performance import (
    run_pdsch_performance_sweep as run_pdsch_performance_sweep,
)
from aerial_lls.regression import output as _command_output
from aerial_lls.regression.parallel_cases import (
    resolve_cli_device as resolve_cli_device,
)
from aerial_lls.regression.parallel_cases import (
    worker_device,
)
from aerial_lls.regression.performance_snr_margin import resolve_margin_target
from aerial_lls.runtime.numerical_policy import (
    RuntimeConfig,
)
from aerial_lls.runtime.numerical_policy import (
    add_runtime_arguments as add_runtime_arguments,
)
from aerial_lls.runtime.numerical_policy import (
    runtime_config_from_namespace as runtime_config_from_namespace,
)

_Tee = _command_output.Tee


def add_console_output_argument(parser):
    parser.add_argument("--output", type=Path)
    return parser


@contextmanager
def console_output_log(path):
    if path is None:
        yield
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        with (
            redirect_stdout(_Tee(sys.stdout, handle)),
            redirect_stderr(_Tee(sys.stderr, handle)),
        ):
            yield


@dataclass(frozen=True)
class SnrMarginResult:
    case: int
    required_tber: float
    required_snr: float
    measured_tber: float
    interpolated_snr: float | None
    margin: float | None


def _validate_snr_margin_request(target, pdsch_mode, batch_mode, offsets):
    if target is None:
        return None
    if isinstance(target, bool):
        raise ValueError("SNR-margin TBER must be a number between 0 and 1")
    target = float(target)
    if not np.isfinite(target) or not 0.0 < target < 1.0:
        raise ValueError("SNR-margin TBER must be a number between 0 and 1")
    if int(pdsch_mode) == 99:
        raise ValueError(
            "SNR-margin reporting is unavailable in PDSCH configuration-save mode"
        )
    if int(batch_mode) != 0:
        raise ValueError(
            "SNR-margin reporting is unavailable in batch configuration mode"
        )
    numeric_offsets = np.asarray(offsets, dtype=np.float64)
    if not np.all(np.isfinite(numeric_offsets)):
        raise ValueError("SNR-margin reporting requires finite SNR offsets")
    if np.any(np.isclose(numeric_offsets, 1000.0, rtol=0.0, atol=1e-12)):
        raise ValueError(
            "SNR-margin reporting cannot include the TV-generation offset 1000"
        )
    if np.unique(numeric_offsets).size < 2:
        raise ValueError(
            "SNR-margin reporting requires at least two distinct SNR offsets"
        )
    zero_count = np.count_nonzero(
        np.isclose(numeric_offsets, 0.0, rtol=0.0, atol=1e-12)
    )
    if zero_count != 1:
        raise ValueError("SNR-margin reporting requires exactly one zero SNR offset")
    return target


def _isotonic_nonincreasing(values):
    blocks = []
    for index, value in enumerate(np.asarray(values, dtype=np.float64)):
        blocks.append([index, index + 1, float(value), 1])
        while len(blocks) >= 2 and blocks[-2][2] < blocks[-1][2]:
            right = blocks.pop()
            left = blocks.pop()
            weight = left[3] + right[3]
            mean = (left[2] * left[3] + right[2] * right[3]) / weight
            blocks.append([left[0], right[1], mean, weight])
    fitted = np.empty(len(values), dtype=np.float64)
    for start, stop, mean, _weight in blocks:
        fitted[start:stop] = mean
    return fitted


def _interpolate_target_snr(snrs, tbers, target):
    order = np.argsort(snrs)
    x = np.asarray(snrs, dtype=np.float64)[order]
    y = np.asarray(tbers, dtype=np.float64)[order]
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]
    if x.size < 2 or np.unique(x).size < 2:
        return None
    unique_x, inverse = np.unique(x, return_inverse=True)
    if unique_x.size != x.size:
        sums = np.zeros(unique_x.size, dtype=np.float64)
        counts = np.zeros(unique_x.size, dtype=np.int64)
        np.add.at(sums, inverse, y)
        np.add.at(counts, inverse, 1)
        x, y = unique_x, sums / counts
    y = _isotonic_nonincreasing(y)
    at_target = np.flatnonzero(np.isclose(y, target, rtol=0.0, atol=1e-12))
    if at_target.size:
        return float(x[int(at_target[0])])
    below = np.flatnonzero(y < target)
    if below.size == 0 or below[0] == 0:
        return None
    right = int(below[0])
    left = right - 1
    if not y[left] > target:
        return None
    fraction = (target - y[left]) / (y[right] - y[left])
    return float(x[left] + fraction * (x[right] - x[left]))


def _snr_margin_results(rows, selected_cases, offsets, tber, snrs, target):
    zero_index = int(np.flatnonzero(np.isclose(offsets, 0.0, rtol=0.0, atol=1e-12))[0])
    selected = set(selected_cases)
    results = []
    for row_index, row in enumerate(rows):
        case = int(row[0])
        if case not in selected:
            continue
        required_snr = float(row[4])
        interpolated = _interpolate_target_snr(snrs[row_index], tber[row_index], target)
        results.append(
            SnrMarginResult(
                case=case,
                required_tber=target,
                required_snr=required_snr,
                measured_tber=float(tber[row_index, zero_index]),
                interpolated_snr=interpolated,
                margin=None if interpolated is None else required_snr - interpolated,
            )
        )
    return tuple(results)


def _snr_margin_failure_count(results):
    return sum(result.margin is None or result.margin < -1e-12 for result in results)


def _print_snr_margin_report(results, mode=0) -> None:
    print(f"PDSCH mode-{int(mode)} SNR margin report:")
    print(
        "TC    Required TBER  Required SNR (dB)  Measured TBER @ Required SNR  "
        "Interpolated SNR @ Required TBER (dB)  SNR Margin (dB)"
    )
    print(
        "----  -------------  -----------------  ----------------------------  "
        "-------------------------------------  ---------------"
    )
    for result in results:
        interpolated = (
            "N/A"
            if result.interpolated_snr is None
            else f"{result.interpolated_snr:.3f}"
        )
        margin = "N/A" if result.margin is None else f"{result.margin:+.3f}"
        print(
            f"{result.case:4d}  {result.required_tber:13.3f}  "
            f"{result.required_snr:17.3f}  {result.measured_tber:28.3f}  "
            f"{interpolated:>37}  {margin:>15}"
        )
    print(
        "Positive SNR margin means the target TBER is reached below the required SNR."
    )
    print(
        "Interpolation uses a monotonic fit; N/A means the SNR sweep did not "
        "bracket the target.\n"
    )


def _cases(caseSet, mode, batch):
    if isinstance(caseSet, str):
        if caseSet not in {"compact", "full", "selected"}:
            raise ValueError("caseSet is not supported")
        selected = (
            {3001} if mode == 0 else set(range(3701, 3765)) if mode == 7 else set()
        )
    elif isinstance(caseSet, int):
        selected = {caseSet}
    else:
        selected = {int(case) for case in caseSet}
    configured = getattr(batch, "caseSet", None)
    return selected if not configured else selected & set(map(int, configured))


def _pdsch_tber_failed(row, values) -> bool:
    case = int(row[0])
    measured = np.asarray(values)
    if 3701 <= case <= 3764:
        return bool(np.any(measured >= 0.5))
    return bool(np.any(measured > 0.5))


def _cdl(channel, customized):
    return configure_performance_cdl(channel, customized)


def _srs_pdu(prototype, ue, users):
    return performance_srs_pdu(prototype, ue, users)


def buildSysParForPerformancePdsch(row, offset=0, Nframe=1, mode=0, relNum=10000):
    return build_performance_system(
        row=row, offset=offset, frames=Nframe, mode=mode, rel_num=relNum
    )


def _report_title(mode):
    return {
        0: "Test PDSCH data detection performance:",
        7: "Test mMIMO SRS/BFW/PDSCH performance:",
        99: "Save test configuration:",
    }.get(int(mode), "Test PUSCH other performance:")


def _print_performance_header(mode) -> None:
    print(_report_title(mode))
    print(
        "\nTC#    Nframe      FRC            Chan       rxAnt  SNR  SNRoffset  "
        "CFO   delay   nCB  errCB   CBer   nTB  errTB   TBer"
    )
    print(
        "-----------------------------------------------------------------------------------------------------------------------"
    )


def _print_performance_footer(total, failed, elapsed) -> None:
    print(
        "\n-----------------------------------------------------------------------------------------------------------------------"
    )
    print(f"Total TC = {total}, PASS = {total - failed}, FAIL = {failed}\n")
    print(f"Elapsed time is {elapsed:.6f} seconds.\n")


def _run_pdsch_performance_compatibility_campaign(
    pdschTestMode, Nframe, _worker_runtime, selected_cases, workers, offsets
):
    """Build case tasks and execute the shared PDSCH performance campaign with the selected parent runtime."""
    from aerial_lls.pdsch.catalogs.performance import pdsch_performance_case
    from aerial_lls.regression.applications.performance.run_perfsim import (
        PerformanceTask,
    )
    from aerial_lls.regression.performance_campaign import (
        run_performance_compatibility_campaign,
    )
    from aerial_lls.runtime import ExecutionPolicy

    worker_runtime = _resolve_worker_runtime(_worker_runtime)
    tasks = []
    for case in selected_cases:
        catalog = pdsch_performance_case(case)
        tasks.append(
            PerformanceTask(
                family_id=0,
                channel="pdsch",
                case_id=case,
                family=f"mode {pdschTestMode}",
                metric="TBER",
                target=catalog.maximum_tber,
                required_snr_db=catalog.row.required_snr_db,
                trials_per_frame=1,
                frames=Nframe,
                strict_target=3701 <= case <= 3764,
            )
        )
    policy = ExecutionPolicy(
        device=str(worker_runtime["device"]),
        fidelity=str(worker_runtime["fidelity"]),
        precision=str(worker_runtime["precision"]),
        noise_backend=str(worker_runtime["noise_backend"]),
        torch_threads=int(worker_runtime["torch_threads"]),
        optimization_backend=str(worker_runtime.get("backend", "auto")),
        graph_scope=str(worker_runtime.get("graph_scope", "stage")),
        graph_warmup=int(worker_runtime.get("graph_warmup", 3)),
        plan_cache_mib=int(worker_runtime.get("plan_cache_mib", 1024)),
        require_graph=bool(worker_runtime.get("require_graph", False)),
        report_backend_decisions=bool(
            worker_runtime.get("report_backend_decisions", False)
        ),
    )
    projected = run_performance_compatibility_campaign(
        tuple(tasks),
        tuple((tuple((float(value) for value in offsets)) for _task in tasks)),
        execution_policy=policy,
        workers=workers,
        identity=f"testPerformance-pdsch-mode-{pdschTestMode}",
    )
    return projected


def _project_pdsch_performance_campaign_rows(
    Nframe, rows, selected_cases, projected, cber, tber, snrs
):
    """Populate the existing metric arrays and print each performance point in catalog order."""
    row_indices = {int(row[0]): index for (index, row) in enumerate(rows)}
    failed_cases = set()
    for case, case_result in zip(selected_cases, projected, strict=True):
        row_index = row_indices[case]
        row = rows[row_index]
        for offset_index, result in enumerate(case_result.points):
            details = result.details
            cber[row_index, offset_index] = float(details.cber)
            tber[row_index, offset_index] = float(result.error_rate)
            snrs[row_index, offset_index] = float(details.snr_db)
            print(
                "%4d  % 4d   %12s  %15s  %4d   %4.1f     %4.1f   %4d   %4.1f  %5d  %5d  %4.3f  %4d  %4d   %4.3f"
                % (
                    case,
                    Nframe,
                    str(row[1]),
                    str(row[2]),
                    int(row[3]),
                    float(row[4]),
                    result.snr_offset_db,
                    int(row[5]),
                    float(row[6]) * 1000000.0,
                    int(details.code_blocks),
                    int(details.code_block_errors),
                    cber[row_index, offset_index],
                    int(result.trials),
                    int(result.errors),
                    tber[row_index, offset_index],
                )
            )
        if not all(case_result.accepted):
            failed_cases.add(case)
    return failed_cases


def _write_pdsch_batch_scenarios(
    Nframe, batch, sys, case, mode, offset, offsets, info, row, generated
):
    """Write per-seed batch configurations and preserve freeze, HARQ, TV and sweep-description settings."""
    for seed in batch.seed_list:
        configured = deepcopy(sys)
        configured.SimCtrl.seed = seed
        configured.SimCtrl.batchsim.save_results = 1
        configured.SimCtrl.batchsim.save_results_short = 1
        folder = (
            Path(batch.ws_folder_name)
            / f"scenario_TC{case}___seed_{seed}___SNR_{configured.Chan[0].SNR:2.2f}"
        )
        folder.mkdir(parents=True, exist_ok=True)
        if mode == 2:
            configured.SimCtrl.enable_freeze_tx_and_channel = 1
        elif mode == 3:
            configured.SimCtrl.enable_freeze_tx = 1
        configured.SimCtrl.enable_snapshot_gNB_UE_into_SimCtrl = 1
        configured.SimCtrl.genTV.enable_logging_tx_Xtf = 1
        configured.SimCtrl.genTV.enable_logging_carrier_and_channel_info = 1
        if int(getattr(batch, "cfgMode", 0)) != 2:
            configured.SimCtrl.puschHARQ.EnableAutoHARQ = 0
            configured.SimCtrl.puschHARQ.MaxTransmissions = 1
        if configured.Chan[0].SNR == 1000 or int(getattr(batch, "cfgMode", 0)) == 2:
            configured.SimCtrl.N_frame = 1
            configured.SimCtrl.N_slot_run = 0
            configured.SimCtrl.genTV.enable = 1
            configured.SimCtrl.genTV.tvDirName = str(folder)
            configured.SimCtrl.genTV.FAPI = 1
            configured.SimCtrl.genTV.TVname = "TV"
            configured.SimCtrl.genTV.slotIdx = 0
        if float(offset) == 1000:
            sweep = [
                float(row[4]) + float(item) for item in offsets if float(item) < 1000
            ]
            info.append(
                f"TV_subfolder_name={folder.name}, SNR_range=[{','.join((f'{x:2.2f}' for x in sweep))}], N_slots={Nframe * 10 * 2**configured.carrier.mu};\n"
            )
        WriteYaml(folder / "cfg_template.yaml", configured)
        generated += 1
    return generated


def _export_pdsch_performance_rows(batch, rows, selected):
    """Export the selected authored CSV rows and preserve the legacy seven-NaN return contract."""
    target = getattr(batch, "export_fileName", None)
    if not target:
        raise ValueError("Please specify the exporting path")
    with Path(target).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("TC", "FRC", "Chan", "rxAnt", "SNR", "CFO", "delay"))
        writer.writerows((r for r in rows if int(r[0]) in selected))
    nan = np.nan
    return (nan, nan, nan, nan, nan, nan, nan)


def _write_selected_pdsch_performance_configs(
    Nframe, pdschTestMode, relNum, rows, selected, offsets, mode, batch, info, generated
):
    """Generate selected case and SNR configurations while retaining catalog, offset, and seed order."""
    for row_index, row in enumerate(rows):
        case = int(row[0])
        if case not in selected:
            continue
        system_template = buildSysParForPerformancePdsch(
            row=row, offset=0, Nframe=Nframe, mode=pdschTestMode, relNum=relNum
        )
        for offset_index, offset in enumerate(offsets):
            sys = _system_for_snr_offset(system_template, row, offset)
            if pdschTestMode == 99:
                WriteYaml(f"cfg-{case}.yaml", sys)
                continue
            if mode:
                generated = _write_pdsch_batch_scenarios(
                    Nframe=Nframe,
                    batch=batch,
                    sys=sys,
                    case=case,
                    mode=mode,
                    offset=offset,
                    offsets=offsets,
                    info=info,
                    row=row,
                    generated=generated,
                )
                continue
    return generated


def testPerformance_pdsch(
    caseSet="full",
    SNRoffset=0,
    Nframe=1,
    pdschTestMode=0,
    batchsimCfg=None,
    relNum=10000,
    *,
    workers=1,
    snr_db_margin=None,
    snr_margin_tber=None,
    _emit_header=True,
    _emit_footer=True,
    _worker_runtime=None,
):
    started = time.perf_counter()
    if pdschTestMode not in {0, 7, 99}:
        raise ValueError("pdschTestMode is not supported")
    if not isinstance(workers, int) or isinstance(workers, bool) or workers < 1:
        raise ValueError("workers must be a positive integer")
    batch = (
        batchsimCfg if batchsimCfg is not None else struct(batchsimMode=0, cfgMode=0)
    )
    rows = tuple((row.as_sequence() for row in performance_rows()))
    selected = _cases(caseSet, pdschTestMode, batch)
    if getattr(batch, "export_cfg", 0):
        return _export_pdsch_performance_rows(batch, rows, selected)
    offsets = (
        list(SNRoffset)
        if isinstance(SNRoffset, (list, tuple, np.ndarray))
        else [SNRoffset]
    )
    shape = (len(rows), len(offsets))
    snrs = np.zeros(shape)
    cber = np.zeros(shape)
    tber = np.zeros(shape)
    cfoerr = np.zeros(shape)
    toerr = np.zeros(shape)
    generated = 0
    mode = int(getattr(batch, "batchsimMode", 0))
    info = []
    snr_margin_tber = _validate_snr_margin_request(
        target=resolve_margin_target(snr_db_margin, snr_margin_tber),
        pdsch_mode=pdschTestMode,
        batch_mode=mode,
        offsets=offsets,
    )
    if _emit_header:
        _print_performance_header(pdschTestMode)
    selected_cases = [int(row[0]) for row in rows if int(row[0]) in selected]
    if mode == 0 and pdschTestMode < 99:
        projected = _run_pdsch_performance_compatibility_campaign(
            pdschTestMode=pdschTestMode,
            Nframe=Nframe,
            _worker_runtime=_worker_runtime,
            selected_cases=selected_cases,
            workers=workers,
            offsets=offsets,
        )
        failed_cases = _project_pdsch_performance_campaign_rows(
            Nframe=Nframe,
            rows=rows,
            selected_cases=selected_cases,
            projected=projected,
            cber=cber,
            tber=tber,
            snrs=snrs,
        )
        total = len(selected_cases)
        failed = len(failed_cases)
        margin_results = None
        if snr_margin_tber is not None:
            margin_results = _snr_margin_results(
                rows=rows,
                selected_cases=selected_cases,
                offsets=offsets,
                tber=tber,
                snrs=snrs,
                target=snr_margin_tber,
            )
            failed = _snr_margin_failure_count(margin_results)
        if _emit_footer:
            _print_performance_footer(total, failed, time.perf_counter() - started)
        if margin_results is not None:
            _print_snr_margin_report(margin_results, pdschTestMode)
        return (total, failed, cber, tber, cfoerr, toerr, snrs)
    if workers > 1:
        raise ValueError(
            "workers > 1 is unavailable in PDSCH configuration-generation mode"
        )
    generated = _write_selected_pdsch_performance_configs(
        Nframe=Nframe,
        pdschTestMode=pdschTestMode,
        relNum=relNum,
        rows=rows,
        selected=selected,
        offsets=offsets,
        mode=mode,
        batch=batch,
        info=info,
        generated=generated,
    )
    if mode in {2, 3}:
        (Path(batch.ws_folder_name) / "info_for_cuPHY_unit_test.txt").write_text(
            "".join(info), encoding="utf-8"
        )
    print(f"Total number of subcenarios generated: {generated}")
    print(f"Elapsed time is {time.perf_counter() - started:.6f} seconds.\n")
    return (0, 0, cber, tber, cfoerr, toerr, snrs)


def _resolve_worker_runtime(arguments=None):
    """Capture the parent policy before the pool initializer resets defaults."""

    if arguments is not None:
        return dict(arguments)
    from aerial_lls.runtime.numerical_policy import active_runtime_config

    active = active_runtime_config()
    if active is not None:
        return {
            "device": str(active.device),
            "fidelity": active.fidelity,
            "precision": active.precision,
            "noise_backend": active.noise_backend,
            "torch_threads": active.torch_threads,
            "backend": active.backend,
            "graph_scope": active.graph_scope,
            "graph_warmup": active.graph_warmup,
            "plan_cache_mib": active.plan_cache_mib,
            "require_graph": active.require_graph,
            "report_backend_decisions": active.report_backend_decisions,
        }
    return {
        "device": "cuda:0",
        "fidelity": "exact",
        "precision": "fp64",
        "noise_backend": "threefry",
        "torch_threads": int(os.environ.get("OMP_NUM_THREADS", "1")),
    }


def _run_pdsch_performance_case(
    case,
    snr_offsets,
    nframe,
    test_mode,
    rel_num,
    worker_runtime=None,
):
    """Run one complete SNR sweep in a persistent case-affine worker."""

    runtime = _resolve_worker_runtime(worker_runtime)
    policy = RuntimeConfig.create(
        device=worker_device(str(runtime["device"])),
        fidelity=str(runtime["fidelity"]),
        precision=str(runtime["precision"]),
        noise_backend=str(runtime["noise_backend"]),
        torch_threads=int(runtime["torch_threads"]),
        workload="performance",
    )
    with policy.activated():
        return testPerformance_pdsch(
            case,
            list(snr_offsets),
            nframe,
            test_mode,
            relNum=rel_num,
            workers=1,
            _emit_header=False,
            _emit_footer=False,
        )


def _system_for_snr_offset(template, row, offset):
    """Clone one initialized PDSCH case and update only channel SNR."""

    return system_for_snr_offset(template, row, offset)


def _append_pdsch_performance_case_selector(token: str, cases: list[int]) -> None:
    """Append one numeric case selector using the command's existing range and error rules."""
    if ":" in token:
        parts = token.split(":")
        if len(parts) not in {2, 3}:
            raise ValueError(f"invalid MATLAB case vector: {token}")
        try:
            start = int(parts[0])
            step = 1 if len(parts) == 2 else int(parts[1])
            end = int(parts[-1])
        except ValueError as error:
            raise ValueError(f"invalid MATLAB case vector: {token}") from error
        if step == 0 or (end - start) * step < 0:
            raise ValueError(f"invalid MATLAB case vector: {token}")
        stop = end + (1 if step > 0 else -1)
        cases.extend(range(start, stop, step))
    elif "-" in token:
        (start, end) = (int(item) for item in token.split("-", 1))
        if end < start:
            raise ValueError(f"invalid descending case range: {token}")
        cases.extend(range(start, end + 1))
    else:
        cases.append(int(token))


def _parse_case_set(value):
    if isinstance(value, (list, tuple)):
        value = " ".join(str(item) for item in value)
    value = str(value).strip()
    if value in {"compact", "full", "selected"}:
        return value

    cases = []
    for token in value.replace(",", " ").split():
        _append_pdsch_performance_case_selector(token, cases)
    if not cases:
        raise ValueError("caseSet must contain at least one case")
    return cases[0] if len(cases) == 1 else cases


def _parse_snr_offsets(value):
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    if isinstance(value, (list, tuple)):
        value = " ".join(str(item) for item in value)
    offsets = []
    for token in str(value).replace(",", " ").split():
        if ":" not in token:
            offsets.append(float(token))
            continue
        parts = token.split(":")
        if len(parts) not in {2, 3}:
            raise ValueError(f"invalid MATLAB SNR vector: {token}")
        try:
            start = float(parts[0])
            step = 1.0 if len(parts) == 2 else float(parts[1])
            end = float(parts[-1])
        except ValueError as error:
            raise ValueError(f"invalid MATLAB SNR vector: {token}") from error
        if (
            not all(np.isfinite(item) for item in (start, step, end))
            or step == 0
            or (end - start) * step < 0
        ):
            raise ValueError(f"invalid MATLAB SNR vector: {token}")
        count = int(np.floor((end - start) / step + 1e-12)) + 1
        offsets.extend(start + step * index for index in range(count))
    if not offsets:
        raise ValueError("--snr-offset must contain at least one value")
    return offsets[0] if len(offsets) == 1 else offsets


__all__ = ["testPerformance_pdsch", "buildSysParForPerformancePdsch"]

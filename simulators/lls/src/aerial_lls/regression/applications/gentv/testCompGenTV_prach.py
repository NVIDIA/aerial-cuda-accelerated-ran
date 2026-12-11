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

"""LLS PRACH Level-1 GenTV entry point."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from aerial_lls.compliance import check_prach
from aerial_lls.prach import (
    DISABLED_CASES,
    PrachCaseResult,
    gentv_case_ids,
    resolve_gentv_case,
)
from aerial_lls.prach.catalogs.gentv import (
    PrachGentvExecution,
    emit_prach_gentv,
    prach_detection_passed,
    prach_gentv_case,
)
from aerial_lls.regression import output as _command_output
from aerial_lls.regression.gentv import (
    GentvObserverRole,
    aggregate_gentv_counts,
    artifact_metrics,
    catalog_projection_adapter,
    compliance_metrics,
    detection_metrics,
    emit_projected_artifacts,
    execute_gentv_case,
    gentv_compliance_projection,
    gentv_disposition_projection,
    lifecycle_observer,
)
from aerial_lls.regression.gentv_runner import GentvCampaignRunner
from aerial_lls.regression.parallel_cases import (
    add_gpu_cli_arguments as add_gpu_cli_arguments,
)
from aerial_lls.regression.parallel_cases import (
    configure_gpu_cli_arguments as configure_gpu_cli_arguments,
)
from aerial_lls.regression.parallel_cases import (
    validate_workers,
    worker_device,
)
from aerial_lls.runtime import ExecutionPolicy

_Tee = _command_output.Tee

_TABLE_SEPARATOR = "-" * 95
_CAMPAIGN_RUNNER = GentvCampaignRunner()


def _mode_flags(mode: str) -> tuple[int, int]:
    if mode == "genTV":
        return 1, 0
    if mode == "testCompliance":
        return 0, 1
    if mode == "both":
        return 1, 1
    raise ValueError("compTvMode is not supported")


def _case_set_string(case_set: object) -> str:
    if isinstance(case_set, (str, int)):
        return str(case_set)
    return " ".join(str(int(case)) for case in case_set)  # type: ignore[arg-type]


def _print_header(gen_tv: int, test_compliance: int, case_set: object) -> None:
    print(
        f"PRACH: genTV = {gen_tv}, testCompliance = {test_compliance}, "
        f"caseSet = {_case_set_string(case_set)}"
    )
    print(
        "TC  duplex mu cfgIdx resSet rootIdx  corrZone prmbIdx   Nant  "
        "N_nc  delay  SNR   CFO  PASS  det"
    )
    print(_TABLE_SEPARATOR)


def _print_summary(
    compliance_count: int,
    error_count: int,
    tv_count: int,
    detection_errors: int,
) -> None:
    print(_TABLE_SEPARATOR)
    print(
        f"Total Compliance TC = {compliance_count}, "
        f"PASS = {compliance_count - error_count}, FAIL = {error_count}, "
        f"Total TV generated = {tv_count}, num of detErr = {detection_errors} \n"
    )


def _print_result_row(case_id: int, test_pass: int, detected: int) -> None:
    row = resolve_gentv_case(case_id).source_row
    assert row is not None
    values = row.as_sequence()
    integers = [int(value) for value in values[:10]]
    print(
        f"{integers[0]:4d} {integers[1]:4d} {integers[2]:3d} "
        f"{integers[3]:4d} {integers[4]:5d} {integers[5]:9d} "
        f"{integers[6]:8d} {integers[7]:8d} {integers[8]:6d}  "
        f"{integers[9]:4d}  {1e6 * float(values[10]):6.1f} "
        f"{int(values[11]):4d}  {int(values[12]):4d} "
        f"{int(test_pass):4d} {int(detected):4d}"
    )


def _emit_artifacts(result: PrachCaseResult, output_root: Path) -> None:
    case = prach_gentv_case(result.config.case_id)
    emit_prach_gentv(
        PrachGentvExecution(case, result, prach_detection_passed(result)),
        output_root,
    )


def _detection_passed(result: PrachCaseResult) -> bool:
    return prach_detection_passed(result)


def _validate_run_arguments(args: argparse.Namespace) -> None:
    validate_workers(args.workers)
    configured = set(gentv_case_ids())
    unsupported = sorted(set(args.caseSet) - configured)
    if unsupported:
        raise SystemExit(
            "PRACH cases not configured: " + " ".join(map(str, unsupported))
        )
    if len(args.subset) != 2 or int(args.subset[1]) == 0:
        raise SystemExit("PRACH GenTV requires --subset REMAINDER NONZERO_MODULUS")
    if args.rel_num != 10000:
        raise SystemExit("PRACH GenTV requires --rel-num 10000")
    _gen_tv, test_compliance = _mode_flags(args.mode)
    if args.precision != "fp64":
        raise SystemExit("PRACH GenTV requires --precision fp64")
    if args.noise_backend != "threefry":
        raise SystemExit("PRACH GenTV requires Threefry noise")
    if args.compliance_backend not in {"none", "matlab"}:
        raise SystemExit("compliance backend must be 'none' or 'matlab'")


def _run_case(case_id: int, args: argparse.Namespace) -> tuple[int, int, int, int]:
    config = resolve_gentv_case(case_id)
    policy = ExecutionPolicy(
        device=args.device,
        fidelity=args.fidelity,
        precision=args.precision,
        noise_backend=args.noise_backend,
        torch_threads=args.torch_threads,
    )
    torch.set_num_threads(args.torch_threads)
    case_contract = prach_gentv_case(case_id)
    accepted_case = execute_gentv_case(case_contract, run_arguments={"policy": policy})
    result = accepted_case.accepted
    if not isinstance(result, PrachCaseResult):
        raise TypeError("PRACH session returned an invalid accepted result")
    generate_tv, test_compliance = _mode_flags(args.mode)
    observers = []
    if generate_tv:
        observers.append(
            lifecycle_observer(
                "artifacts",
                GentvObserverRole.ARTIFACT,
                emit_projected_artifacts,
                project_metrics=lambda _value: artifact_metrics(tv=1),
            )
        )
    test_pass = 1
    if test_compliance and args.compliance_backend == "matlab":
        observers.append(
            lifecycle_observer(
                "compliance",
                GentvObserverRole.COMPLIANCE,
                lambda value: check_prach(config, gentv_compliance_projection(value)),
                project_metrics=lambda value: compliance_metrics(bool(value.passed)),
            )
        )
    observers.append(
        lifecycle_observer(
            "detection",
            GentvObserverRole.DISPOSITION,
            lambda value: bool(gentv_disposition_projection(value)),
            project_metrics=detection_metrics,
        )
    )
    outcome = accepted_case.complete(
        tuple(observers),
        host_snapshot_factory=catalog_projection_adapter(
            case_contract,
            args.output_root,
            include_artifacts=bool(generate_tv),
            compliance_projector=(
                (lambda _execution, accepted: accepted)
                if test_compliance and args.compliance_backend == "matlab"
                else None
            ),
            disposition_projector=lambda _execution, accepted: bool(
                _detection_passed(accepted)
            ),
            summary_projector=lambda _execution, accepted: (
                bool(_detection_passed(accepted)),
            ),
        ),
    )
    if any(value.name == "compliance" for value in outcome.observations):
        compliance = outcome.observation("compliance")
        test_pass = int(compliance.passed)
        if not compliance.passed:
            print(
                "PRACH compliance mismatch: "
                f"sum_abs={compliance.sum_abs_error:.6g}, "
                f"max_abs={compliance.max_abs_error:.6g}, "
                f"rms_abs={compliance.rms_abs_error:.6g}, "
                f"rel_rms={compliance.relative_rms_error:.6g}, "
                f"tolerance={compliance.tolerance:.6g}, "
                f"shape={compliance.shape}"
            )
    detected = int(outcome.observation("detection"))
    _print_result_row(case_id, test_pass, detected)
    return outcome.metrics.standard_counts()


def _worker_arguments(args: argparse.Namespace) -> dict[str, object]:
    return {
        "caseSet": [],
        "mode": args.mode,
        "subset": [0, 1],
        "rel_num": args.rel_num,
        "workers": 1,
        "compliance_backend": args.compliance_backend,
        "device": args.device,
        "fidelity": args.fidelity,
        "precision": args.precision,
        "noise_backend": args.noise_backend,
        "torch_threads": args.torch_threads,
        "output_root": args.output_root,
    }


def _run_prach_tv_case(
    case_id: int, arguments: dict[str, object]
) -> tuple[int, int, int, int]:
    args = argparse.Namespace(**arguments)
    args.caseSet = [int(case_id)]
    args.device = worker_device(str(args.device))
    _validate_run_arguments(args)
    return _run_case(case_id, args)


def _execute(
    args: argparse.Namespace, *, emit_report: bool = True
) -> tuple[int, int, int, int]:
    _validate_run_arguments(args)
    selected = _CAMPAIGN_RUNNER.select_numeric_cases(
        gentv_case_ids(),
        tuple(map(int, args.caseSet)),
        tuple(map(int, args.subset)),
    )
    started = time.perf_counter()
    if emit_report:
        gen_tv, test_compliance = _mode_flags(args.mode)
        _print_header(
            gen_tv,
            test_compliance,
            getattr(args, "caseSetLabel", args.caseSet),
        )
    dispatch = _CAMPAIGN_RUNNER.dispatch_numeric_cases(
        selected,
        workers=args.workers,
        native_threads=args.torch_threads,
        local_runner=lambda case_id: _run_case(case_id, args),
        worker_module="aerial_lls.regression.applications.gentv.testCompGenTV_prach",
        worker_function="_run_prach_tv_case",
        worker_arguments=_worker_arguments(args),
    )
    aggregate = aggregate_gentv_counts(
        tuple(tuple(map(int, outcome)) for outcome in dispatch.case_results)
    )
    if emit_report:
        _print_summary(*aggregate)
        print(f"Elapsed time is {time.perf_counter() - started:.6f} seconds.")
    return aggregate  # type: ignore[return-value]


def _append_prach_case_selection_part(part: str, cases: list[int]) -> None:
    """Append one numeric PRACH selector, preserving range grammar and order."""
    if ":" in part:
        values = part.split(":")
        if len(values) not in (2, 3):
            raise ValueError("caseSet is not supported...")
        start = int(values[0])
        step = 1 if len(values) == 2 else int(values[1])
        end = int(values[-1])
        if step == 0 or (end - start) * step < 0:
            raise ValueError("caseSet is not supported...")
        cases.extend(range(start, end + (1 if step > 0 else -1), step))
    elif "-" in part:
        (start, end) = (int(value) for value in part.split("-", 1))
        if end < start:
            raise ValueError("caseSet is not supported...")
        cases.extend(range(start, end + 1))
    else:
        cases.append(int(part))


def _parse_case_selection(tokens: list[str]) -> list[int]:
    if not tokens:
        tokens = ["full"]
    if len(tokens) == 1 and tokens[0] in {"compact", "full", "selected"}:
        cases = list(gentv_case_ids())
        if tokens[0] == "selected":
            cases = [case for case in cases if case not in DISABLED_CASES]
        return cases
    cases: list[int] = []
    for token in tokens:
        for part in token.split(","):
            _append_prach_case_selection_part(part, cases)
    if not cases or len(cases) != len(set(cases)):
        raise ValueError("case specification must contain unique IDs")
    return cases


def _programmatic_case_selection(case_set: object) -> tuple[list[int], str]:
    if isinstance(case_set, int):
        return [case_set], str(case_set)
    if isinstance(case_set, str):
        tokens = case_set.replace(",", " ").split()
        return _parse_case_selection(tokens), case_set
    values = [int(value) for value in case_set]  # type: ignore[union-attr]
    return _parse_case_selection([str(value) for value in values]), " ".join(
        str(value) for value in values
    )


def _positive_integer(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def testCompGenTV_prach(
    caseSet: object = "full",
    compTvMode: str = "both",
    subSetMod: object = (0, 1),
    relNum: int = 10000,
    selectorContext: object | None = None,
    *,
    workers: int = 1,
    _emit_summary: bool = True,
    complianceBackend: str = "none",
    _device: str = "cuda:0",
    _fidelity: str = "exact",
    _precision: str = "fp64",
    _noise_backend: str = "threefry",
    _torch_threads: int = 1,
    _output_root: str | Path | None = None,
) -> tuple[int, int, int, int]:
    """Preserve LLS's programmatic PRACH call shape."""

    del selectorContext
    cases, label = _programmatic_case_selection(caseSet)
    args = argparse.Namespace(
        caseSet=cases,
        caseSetLabel=label,
        mode=compTvMode,
        subset=[int(value) for value in subSetMod],
        rel_num=int(relNum),
        workers=workers,
        compliance_backend=complianceBackend,
        device=worker_device(_device),
        fidelity=_fidelity,
        precision=_precision,
        noise_backend=_noise_backend,
        torch_threads=int(_torch_threads),
        output_root=Path.cwd() if _output_root is None else Path(_output_root),
    )
    try:
        return _execute(args, emit_report=_emit_summary)
    except SystemExit as error:
        raise ValueError(str(error)) from error


__all__ = ["testCompGenTV_prach"]

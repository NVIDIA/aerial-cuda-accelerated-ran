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

"""LLS PUCCH Level-1 GenTV/compliance CLI."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch as torch

from aerial_lls.compliance import check_pucch
from aerial_lls.pucch import gentv_case_ids, resolve_gentv_case
from aerial_lls.pucch.catalogs.gentv import pucch_gentv_case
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

_SEP = "-" * 89


def _flags(mode):
    return {"genTV": (1, 0), "testCompliance": (0, 1), "both": (1, 1)}[mode]


def _header(g, c, label) -> None:
    print(f"PUCCH: genTV = {g}, testCompliance = {c}, caseSet = {label}")
    print("TC#   format  Com  Det")
    print(_SEP)


def _summary(n, e, t, d) -> None:
    print(_SEP)
    print(
        f"Total Compliance TC = {n}, det-PASS = {n - d}, det-FAIL = {d}, com-PASS = {n - e}, com-FAIL = {e}, Total TV generated = {t}\n"
    )


def _row(case, passed, detected) -> None:
    cfg = resolve_gentv_case(case)
    formats = {p.format_type for p in cfg.pdus}
    value = "mixed" if len(formats) > 1 else f"{cfg.pdus[0].format_type:4d}"
    print(f"{case:4d} {value:>6}   {passed:2d} {detected:4d}")


def _run_case(case, args):
    config = resolve_gentv_case(case)
    policy = ExecutionPolicy(
        device=args.device,
        fidelity=args.fidelity,
        precision=args.precision,
        noise_backend=args.noise_backend,
        torch_threads=args.torch_threads,
    )
    generate, compliance = _flags(args.mode)
    case_contract = pucch_gentv_case(case)
    accepted_case = execute_gentv_case(case_contract, run_arguments={"policy": policy})
    _unused_result = accepted_case.accepted
    observers = []
    if generate:
        observers.append(
            lifecycle_observer(
                "artifacts",
                GentvObserverRole.ARTIFACT,
                emit_projected_artifacts,
                project_metrics=lambda _value: artifact_metrics(tv=1),
            )
        )
    passed = 1
    if compliance and args.compliance_backend == "matlab":
        observers.append(
            lifecycle_observer(
                "compliance",
                GentvObserverRole.COMPLIANCE,
                lambda value: check_pucch(config, gentv_compliance_projection(value)),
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
            include_artifacts=bool(generate),
            compliance_projector=(lambda _execution, accepted: accepted)
            if compliance and args.compliance_backend == "matlab"
            else None,
            disposition_projector=lambda _execution, accepted: bool(
                accepted.passed or config.force_receive_zero
            ),
            summary_projector=lambda _execution, accepted: (bool(accepted.passed),),
        ),
    )
    if any(value.name == "compliance" for value in outcome.observations):
        check = outcome.observation("compliance")
        passed = int(check.passed)
        if not check.passed:
            print(
                f"PUCCH compliance mismatch: data_sum_abs={check.data_sum_abs_error:.6g}, dmrs_sum_abs={check.dmrs_sum_abs_error:.6g}, max_abs={check.max_abs_error:.6g}"
            )
    detected = int(outcome.observation("detection"))
    _row(case, passed, detected)
    return outcome.metrics.standard_counts()


def _worker(case, arguments):
    args = argparse.Namespace(**arguments)
    args.device = worker_device(args.device)
    return _run_case(case, args)


def _execute(args, emit_report=True):
    validate_workers(args.workers)
    configured = set(gentv_case_ids())
    unsupported = sorted(set(args.caseSet) - configured)
    if unsupported:
        raise ValueError(
            "PUCCH cases not configured: " + " ".join(map(str, unsupported))
        )
    if args.precision != "fp64" or args.noise_backend != "threefry":
        raise ValueError("PUCCH GenTV/compliance requires fp64 and Threefry")
    runner = GentvCampaignRunner()
    selected = runner.select_numeric_cases(
        gentv_case_ids(), tuple(args.caseSet), tuple(args.subset)
    )
    started = time.perf_counter()
    g, c = _flags(args.mode)
    if emit_report:
        _header(g, c, args.label)
    arguments = {
        name: getattr(args, name)
        for name in (
            "mode",
            "compliance_backend",
            "device",
            "fidelity",
            "precision",
            "noise_backend",
            "torch_threads",
            "output_root",
        )
    }
    dispatch = runner.dispatch_numeric_cases(
        selected,
        workers=args.workers,
        native_threads=args.torch_threads,
        local_runner=lambda case: _run_case(case, args),
        worker_module=__name__,
        worker_function="_worker",
        worker_arguments=arguments,
    )
    totals = aggregate_gentv_counts(
        tuple(tuple(map(int, result)) for result in dispatch.case_results)
    )
    if emit_report:
        _summary(*totals)
        print(f"Elapsed time is {time.perf_counter() - started:.6f} seconds.")
    return totals


def _parse(tokens):
    if (
        not tokens
        or tokens == ["full"]
        or tokens == ["compact"]
        or tokens == ["selected"]
    ):
        return list(gentv_case_ids())
    output = []
    for token in tokens:
        for part in token.split(","):
            if "-" in part:
                a, b = map(int, part.split("-", 1))
                output.extend(range(a, b + 1))
            else:
                output.append(int(part))
    return output


def testCompGenTV_pucch(
    caseSet="full",
    compTvMode="both",
    subSetMod=(0, 1),
    relNum=10000,
    selectorContext=None,
    *,
    workers=1,
    _emit_summary=True,
    complianceBackend="none",
    _device="cuda:0",
    _fidelity="exact",
    _precision="fp64",
    _noise_backend="threefry",
    _torch_threads=1,
    _output_root=None,
):
    del relNum, selectorContext
    cases = _parse(
        [caseSet]
        if isinstance(caseSet, str)
        else [str(x) for x in ([caseSet] if isinstance(caseSet, int) else caseSet)]
    )
    args = argparse.Namespace(
        caseSet=cases,
        label=str(caseSet),
        mode=compTvMode,
        subset=tuple(map(int, subSetMod)),
        workers=workers,
        compliance_backend=complianceBackend,
        device=_device,
        fidelity=_fidelity,
        precision=_precision,
        noise_backend=_noise_backend,
        torch_threads=_torch_threads,
        output_root=Path.cwd() if _output_root is None else Path(_output_root),
    )
    return _execute(args, _emit_summary)


__all__ = ["testCompGenTV_pucch"]

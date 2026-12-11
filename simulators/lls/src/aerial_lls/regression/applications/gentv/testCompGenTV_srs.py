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

"""LLS SRS Level-1 GenTV/compliance CLI."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch as torch

from aerial_lls.compliance import check_srs
from aerial_lls.regression.applications.gentv.testCompGenTV_pucch import _Tee as _Tee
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
from aerial_lls.regression.gentv_runner import (
    GentvCampaignRunner,
    GentvObservationSubmission,
)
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
from aerial_lls.runtime import ExecutionPolicy, ObservationKind, ObservationSpec
from aerial_lls.srs import gentv_case_ids, resolve_gentv_case
from aerial_lls.srs.catalogs.gentv import srs_gentv_case
from aerial_lls.srs.gentv_registry import (
    DFT_GENTV_CASE_IDS,
    dft_gentv_case_config,
    registered_gentv_case_ids,
)

_SEP = "-" * 162


def _flags(mode):
    return {"genTV": (1, 0), "testCompliance": (0, 1), "both": (1, 1)}[mode]


def _header(g, c, label) -> None:
    print(f"SRS: genTV = {g}, testCompliance = {c}, caseSet = {label}")
    print(
        "TC#  rnti  Nap nSym  Nrep sym0 cfgIdx seqId bwIdx cmbSz cmbOffset cs  fPos fShift frqH grpH resType Tsrs  Toffset idxSlot PASS det  SNR snrErrDb toErrUs hestErrDb"
    )
    print(_SEP)


def _summary(n, e, t, d) -> None:
    print(_SEP)
    print(
        f"Total Compliance TC = {n}, det-PASS = {n - d}, det-FAIL = {d}, com-PASS = {n - e}, com-FAIL = {e}, Total TV generated = {t}\n"
    )


def _row(case, passed, result):
    c = result.config
    p = c.pdus[0]
    d = result.detections[0]
    snr = float(d.wideband_snr_db)
    timing = abs(float(d.timing_offset_us))
    det = int(result.passed or c.force_receive_zero)
    print(
        f"{case:4d} {p.rnti:4d} {p.antenna_ports:2d} {p.symbols:2d} {p.repetitions:4d} {p.start_symbol:4d} {p.configuration_index:4d} {p.sequence_id:4d} {p.bandwidth_index:4d} {p.comb_size:4d} {p.comb_offset:4d} {p.cyclic_shift:4d} {p.frequency_position:4d} {p.frequency_shift:4d} {p.frequency_hopping:4d} {p.group_or_sequence_hopping:4d} {p.resource_type:4d} {p.periodicity:4d} {p.offset:4d} {c.slot_index:4d} {passed:4d} {det:4d} {c.channels[0].snr_db:4.1f} {abs(snr - c.channels[0].snr_db):4.1f} {timing:5.2f} {0.0:5.2f}"
    )
    return det


def _prepare_case(case, args):
    config = (
        dft_gentv_case_config(case)
        if case in DFT_GENTV_CASE_IDS
        else resolve_gentv_case(case)
    )
    policy = ExecutionPolicy(
        device=args.device,
        fidelity=args.fidelity,
        precision=args.precision,
        noise_backend=args.noise_backend,
        torch_threads=args.torch_threads,
    )
    generate, compliance = _flags(args.mode)
    case_contract = srs_gentv_case(case)
    accepted_case = execute_gentv_case(
        case_contract,
        run_arguments={"policy": policy, "include_artifact_projection": bool(generate)},
    )
    result = accepted_case.accepted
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
                lambda value: check_srs(config, gentv_compliance_projection(value)),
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
    snapshot_factory = catalog_projection_adapter(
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
    )
    submission = GentvObservationSubmission(
        accepted_case, tuple(observers), snapshot_factory
    )
    return config, result, passed, submission


def _finish_case(case, prepared, outcome):
    config, result, passed, _submission = prepared
    if any(value.name == "compliance" for value in outcome.observations):
        check = outcome.observation("compliance")
        passed = int(check.passed)
        if not check.passed:
            print(
                f"SRS compliance mismatch: sum_abs={check.sum_abs_error:.6g}, max_abs={check.max_abs_error:.6g}"
            )
    _row(case, passed, result)
    return outcome.metrics.standard_counts()


def _run_case(case, args):
    prepared = _prepare_case(case, args)
    submission = prepared[3]
    outcome = submission.accepted_case.complete(
        submission.observers,
        host_snapshot_factory=submission.host_snapshot_factory,
    )
    return _finish_case(case, prepared, outcome)


def _worker(case, arguments):
    args = argparse.Namespace(**arguments)
    args.device = worker_device(args.device)
    return _run_case(case, args)


def _execute(args, emit_report=True):
    validate_workers(args.workers)
    configured = set(registered_gentv_case_ids(include_disabled=True))
    unsupported = sorted(set(args.caseSet) - configured)
    if unsupported:
        raise ValueError("SRS cases not configured: " + " ".join(map(str, unsupported)))
    if args.precision != "fp64" or args.noise_backend != "threefry":
        raise ValueError("SRS GenTV/compliance requires fp64 and Threefry")
    runner = GentvCampaignRunner()
    selected = runner.select_numeric_cases(
        registered_gentv_case_ids(include_disabled=True),
        tuple(args.caseSet),
        tuple(args.subset),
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
    if args.workers == 1 and len(selected) > 1:
        prepared = []

        def submissions():
            for case in selected:
                value = _prepare_case(case, args)
                prepared.append(value)
                yield value[3]

        kinds = [ObservationKind.PERFORMANCE]
        if g:
            kinds.append(ObservationKind.TEST_VECTOR)
        if c and args.compliance_backend == "matlab":
            kinds.append(ObservationKind.COMPLIANCE)
        outcomes = runner.observe_cases(
            submissions(),
            observation=ObservationSpec(
                kinds=tuple(kinds),
                host_materialize=True,
                destinations_managed_by_consumers=True,
            ),
        )
        case_results = tuple(
            _finish_case(case, value, outcome)
            for case, value, outcome in zip(selected, prepared, outcomes, strict=True)
        )
    else:
        dispatch = runner.dispatch_numeric_cases(
            selected,
            workers=args.workers,
            native_threads=args.torch_threads,
            local_runner=lambda case: _run_case(case, args),
            worker_module=__name__,
            worker_function="_worker",
            worker_arguments=arguments,
        )
        case_results = dispatch.case_results
    totals = aggregate_gentv_counts(
        tuple(tuple(map(int, result)) for result in case_results)
    )
    if emit_report:
        _summary(*totals)
        print(f"Elapsed time is {time.perf_counter() - started:.6f} seconds.")
    return totals


def _parse(tokens):
    if not tokens or tokens == ["full"] or tokens == ["compact"]:
        return list(registered_gentv_case_ids())
    if tokens == ["selected"]:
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


def testCompGenTV_srs(
    caseSet="full",
    compTvMode="both",
    subSetMod=(0, 1),
    relNum=10000,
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
    del relNum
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


__all__ = ["testCompGenTV_srs"]

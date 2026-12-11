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

"""LLS PDCCH Level-1 GenTV/compliance entry point."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from aerial_lls.artifacts.simulation import (
    emit_captured_artifacts,
    request_artifact_inventory,
)
from aerial_lls.compliance.pdcch import check_pdcch
from aerial_lls.pdcch import (
    compliance_bypassed,
    config_case_ids,
    config_row,
    detection_bypassed,
)
from aerial_lls.pdcch import (
    config_manifest as config_manifest,
)
from aerial_lls.pdcch.catalogs import PDCCH_TEST_FAMILY
from aerial_lls.regression import output as _command_output
from aerial_lls.regression.gentv import (
    GentvObserverRole,
    WorkflowGentvExecutionSource,
    artifact_metrics,
    compliance_metrics,
    detection_metrics,
    emit_projected_artifacts,
    execute_gentv_source,
    gentv_compliance_projection,
    gentv_disposition_projection,
    lifecycle_observer,
    workflow_projection_adapter,
)
from aerial_lls.regression.gentv_runner import (
    GentvCampaignRunner,
    _append_channel_case_selector,
    _normalize_channel_case_selection,
    _parse_channel_case_tokens,
)
from aerial_lls.regression.parallel_cases import (
    add_gpu_cli_arguments as add_gpu_cli_arguments,
)
from aerial_lls.regression.parallel_cases import (
    configure_gpu_cli_arguments as configure_gpu_cli_arguments,
)
from aerial_lls.regression.parallel_cases import (
    downlink_ue_rx_enabled,
    selector_context,
    validate_workers,
    worker_device,
)
from aerial_lls.regression.parallel_cases import (
    replay_output as replay_output,
)
from aerial_lls.regression.parallel_cases import (
    run_case_calls as run_case_calls,
)
from aerial_lls.runtime import ExecutionPolicy, ResolvedGentvConfiguration
from aerial_lls.sim import (
    DownlinkCaseWorkflow,
    PdcchWorkflowDriver,
    SimulationSession,
    downlink_slot_index,
    downlink_ue_count,
    resolve_downlink_slot,
)

_Tee = _command_output.Tee

_SEPARATOR = "-" * 132


def _mode_flags(mode: str) -> tuple[int, int]:
    if mode == "genTV":
        return 1, 0
    if mode == "testCompliance":
        return 0, 1
    if mode == "both":
        return 1, 1
    raise ValueError("compTvMode is not supported")


def _append_pdcch_case_selector(part: str, cases: list[int]) -> None:
    """Append one numeric case selector using the command's existing range and error rules."""
    _append_channel_case_selector(part, cases)


def _parse_case_selection(tokens: list[str]) -> list[int]:
    return _parse_channel_case_tokens(
        tokens, lambda: config_case_ids(), _append_pdcch_case_selector
    )


def _selection(case_set: object) -> tuple[list[int], str]:
    return _normalize_channel_case_selection(case_set, _parse_case_selection)


def _print_header(gen_tv: int, compliance: int, label: object) -> None:
    print(f"PDCCH: genTV = {gen_tv}, testCompliance = {compliance}, caseSet = {label}")
    print(
        "TC# slotIdx nBWP BWP0 sym0 Nsym crstIdx intl nBndl nIntl "
        "nShift nDCI isCSS  rnti scrbId scrbRnti aggrL dbQam dbDmrs "
        "Npaylod PASS Det"
    )
    print(_SEPARATOR)


def _print_row(case_id: int, passed: bool, detected: bool) -> None:
    row = config_row(case_id)
    values = row.as_sequence()
    aggregation = "M" if row.numDlDci > 1 else str(row.AggregationLevel)
    print(
        f"{values[0]:4d} {values[1]:4d}   {values[2]:4d} {values[3]:4d} "
        f"{values[4]:4d} {values[5]:4d} {values[6]:4d}   {values[7]:4d} "
        f"{values[8]:4d}  {values[9]:4d}  {values[10]:4d}  {values[11]:4d}  "
        f"{values[12]:4d}  {values[13]:5d}  {values[14]:4d}   "
        f"{values[15]:4d}    {aggregation:>4s}   {values[17]:4d}   "
        f"{values[18]:4d}  {values[19]:4d}  {int(passed):4d} "
        f"{int(detected):4d}"
    )


def _validate(args: argparse.Namespace) -> None:
    validate_workers(args.workers)
    unknown = sorted(set(args.caseSet) - set(config_case_ids()))
    if unknown:
        raise SystemExit("PDCCH cases not configured: " + " ".join(map(str, unknown)))
    if len(args.subset) != 2 or int(args.subset[1]) == 0:
        raise SystemExit("PDCCH GenTV requires --subset REMAINDER NONZERO_MODULUS")
    if args.rel_num != 10000:
        raise SystemExit("PDCCH GenTV requires --rel-num 10000")
    if args.fidelity == "exact" and args.precision != "fp64":
        raise SystemExit("exact PDCCH execution requires --precision fp64")
    if args.compliance_backend not in {"none", "matlab"}:
        raise SystemExit("compliance backend must be 'none' or 'matlab'")


def _run_case(case_id: int, args: argparse.Namespace) -> tuple[int, int, int, int]:
    generate_tv, compliance = _mode_flags(args.mode)
    enable_ue_rx = downlink_ue_rx_enabled(
        generate_tv=bool(generate_tv),
        case_set=args.selector_context,
    )
    resolved_case = PDCCH_TEST_FAMILY.resolve(case_id)
    manifest = resolved_case.value
    policy = ExecutionPolicy(
        device=args.device,
        fidelity=args.fidelity,
        precision=args.precision,
        noise_backend=args.noise_backend,
        torch_threads=args.torch_threads,
    )
    torch.set_num_threads(args.torch_threads)
    workflow = DownlinkCaseWorkflow(
        channel="pdcch",
        case_id=case_id,
        numerology=int(manifest["configuration"]["carrier"]["mu"]),
        ue_count=downlink_ue_count(manifest["configuration"]),
        capture_artifacts=bool(generate_tv),
        enable_ue_rx=enable_ue_rx,
        slot_index=downlink_slot_index(manifest["configuration"]),
    )
    with SimulationSession(
        policy,
        ue_count=workflow.ue_count,
        channel_drivers=(PdcchWorkflowDriver(),),
    ) as session:
        slot = resolve_downlink_slot(workflow, topology=session.topology)
        accepted_case = execute_gentv_source(
            WorkflowGentvExecutionSource(
                case_id,
                lambda: session.run_dl_slot(slot).allocations[0].accepted,
            )
        )
        result = accepted_case.accepted
        observers = []
        document = manifest["configuration"]
        if generate_tv:
            document["SimCtrl"]["enableUeRx"] = 1
            observers.append(
                lifecycle_observer(
                    "artifacts",
                    GentvObserverRole.ARTIFACT,
                    emit_projected_artifacts,
                    project_metrics=lambda _value: artifact_metrics(tv=1),
                )
            )
        passed = bool(result.passed)
        if (
            compliance
            and args.compliance_backend == "matlab"
            and not compliance_bypassed(case_id)
        ):
            observers.append(
                lifecycle_observer(
                    "compliance",
                    GentvObserverRole.COMPLIANCE,
                    lambda value: check_pdcch(gentv_compliance_projection(value)),
                    project_metrics=lambda value: compliance_metrics(
                        bool(value.passed)
                    ),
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
        materialization = ResolvedGentvConfiguration(
            resolved_case.value, resolved_case.provenance
        )
        inventory = request_artifact_inventory(
            "pdcch",
            case_id,
            tuple(accepted_case.execution.artifacts),
            configuration_path=None,
        )
        outcome = accepted_case.complete(
            tuple(observers),
            host_snapshot_factory=workflow_projection_adapter(
                case_id=case_id,
                resolved=materialization,
                inventory=inventory,
                include_artifacts=bool(generate_tv),
                renderer=lambda execution, _accepted: (
                    emit_captured_artifacts(execution),
                ),
                compliance_projector=(
                    (lambda _execution, accepted: accepted)
                    if compliance
                    and args.compliance_backend == "matlab"
                    and not compliance_bypassed(case_id)
                    else None
                ),
                disposition_projector=lambda _execution, accepted: bool(
                    accepted.detected or detection_bypassed(case_id)
                ),
                summary_projector=lambda _execution, accepted: (
                    bool(accepted.passed),
                    bool(accepted.detected),
                ),
            ),
        )
        if any(value.name == "compliance" for value in outcome.observations):
            checked = outcome.observation("compliance")
            passed = checked.passed
            if not passed:
                print(
                    "PDCCH compliance mismatch: "
                    f"sum_abs={checked.sum_abs_error:.6g}, "
                    f"max_abs={checked.max_abs_error:.6g}, "
                    f"rel_rms={checked.relative_rms_error:.6g}"
                )
        detected = bool(outcome.observation("detection"))
        _print_row(case_id, passed, detected)
        return outcome.metrics.standard_counts()


def _worker_case(case_id: int, values: dict[str, object]) -> tuple[int, int, int, int]:
    args = argparse.Namespace(**values)
    args.caseSet = [case_id]
    args.device = worker_device(str(args.device))
    _validate(args)
    return _run_case(case_id, args)


def _execute(
    args: argparse.Namespace, *, emit_report: bool = True
) -> tuple[int, int, int, int]:
    _validate(args)
    return GentvCampaignRunner().execute_numeric_campaign(
        args,
        available=config_case_ids(),
        worker_module=__name__,
        run_case=_run_case,
        header=lambda: _print_header(*_mode_flags(args.mode), args.caseSetLabel),
        separator=_SEPARATOR,
        emit_report=emit_report,
    )


def testCompGenTV_pdcch(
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
    cases, label = _selection(caseSet)
    args = argparse.Namespace(
        caseSet=cases,
        caseSetLabel=label,
        mode=compTvMode,
        subset=list(map(int, subSetMod)),
        rel_num=int(relNum),
        workers=workers,
        compliance_backend=complianceBackend,
        device=worker_device(_device),
        fidelity=_fidelity,
        precision=_precision,
        noise_backend=_noise_backend,
        torch_threads=int(_torch_threads),
        output_root=Path.cwd() if _output_root is None else Path(_output_root),
        selector_context=selector_context(caseSet, selectorContext),
    )
    return _execute(args, emit_report=_emit_summary)


__all__ = ["testCompGenTV_pdcch"]

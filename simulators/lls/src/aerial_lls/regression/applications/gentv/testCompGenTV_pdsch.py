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

"""LLS PDSCH Level-1 GenTV/compliance entry point."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from aerial_lls.artifacts.simulation import (
    emit_captured_artifacts,
    request_artifact_inventory,
)
from aerial_lls.case_policy import AcceptancePolicy
from aerial_lls.compliance.pdsch import check_pdsch, compliance_bypassed
from aerial_lls.pdsch import (
    config_case_ids,
    config_row,
    resolve_case,
    selected_case_ids,
)
from aerial_lls.pdsch import (
    config_manifest as config_manifest,
)
from aerial_lls.pdsch.catalogs import PDSCH_TEST_FAMILY
from aerial_lls.regression import output as _command_output
from aerial_lls.regression.gentv import (
    GentvObserverRole,
    WorkflowGentvExecutionSource,
    aggregate_gentv_counts,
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
from aerial_lls.regression.gentv_runner import GentvCampaignRunner
from aerial_lls.regression.parallel_cases import (
    add_gpu_cli_arguments as add_gpu_cli_arguments,
)
from aerial_lls.regression.parallel_cases import (
    configure_gpu_cli_arguments as configure_gpu_cli_arguments,
)
from aerial_lls.regression.parallel_cases import (
    replay_output as replay_output,
)
from aerial_lls.regression.parallel_cases import (
    run_case_calls as run_case_calls,
)
from aerial_lls.regression.parallel_cases import (
    selector_context,
    validate_workers,
    worker_device,
)
from aerial_lls.runtime import ExecutionPolicy, ResolvedGentvConfiguration
from aerial_lls.runtime.gentv_timing import gentv_timed_phase
from aerial_lls.sim import (
    DownlinkCaseWorkflow,
    PdschWorkflowDriver,
    SimulationSession,
    downlink_slot_index,
    downlink_ue_count,
    resolve_downlink_slot,
)

_Tee = _command_output.Tee

_SEPARATOR = "-" * 150
_HEADER = (
    "TC#   mcsTable  mcs  nl  rb0  Nrb  sym0   Nsym  SCID  BWP0   nBWP   "
    "RNTI  rvIdx dataScId dmrs0 maxLen addPos dmrsScId nCdm port0 nAnt "
    "slotIdx Pass det"
)


def _mode_flags(mode: str) -> tuple[int, int]:
    if mode == "genTV":
        return 1, 0
    if mode == "testCompliance":
        return 0, 1
    if mode == "both":
        return 1, 1
    raise ValueError("compTvMode is not supported...")


def _append_pdsch_case_selection_part(part: str, cases: list[int]) -> None:
    """Append one PDSCH case part using the existing inclusive range syntax."""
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
    if len(tokens) == 1 and tokens[0] in {"full", "compact"}:
        return list(config_case_ids())
    if len(tokens) == 1 and tokens[0] == "selected":
        return list(selected_case_ids())
    cases: list[int] = []
    for token in tokens:
        for part in token.split(","):
            _append_pdsch_case_selection_part(part, cases)
    if not cases or len(cases) != len(set(cases)):
        raise ValueError("case specification must contain unique IDs")
    return cases


def _programmatic_case_selection(case_set: object) -> tuple[list[int], str]:
    if isinstance(case_set, int):
        return [case_set], str(case_set)
    if isinstance(case_set, str):
        return _parse_case_selection(case_set.replace(",", " ").split()), case_set
    values = [int(value) for value in case_set]  # type: ignore[union-attr]
    return _parse_case_selection([str(value) for value in values]), " ".join(
        str(value) for value in values
    )


def _print_header(gen_tv: int, test_compliance: int, label: object) -> None:
    print(
        f"PDSCH: genTV = {gen_tv}, testCompliance = {test_compliance}, "
        f"caseSet = {label}"
    )
    print(_HEADER)
    print(_SEPARATOR)


def _print_row(case_id: int, passed: int, detected: int) -> None:
    row = config_row(case_id)
    values = (*row.as_sequence(), int(passed), int(detected))
    widths = (
        4,
        11,
        5,
        4,
        5,
        5,
        6,
        7,
        6,
        6,
        7,
        7,
        7,
        9,
        6,
        7,
        7,
        9,
        5,
        6,
        5,
        8,
        5,
        4,
    )
    print(
        "".join(
            f"{value:{width}d}" for value, width in zip(values, widths, strict=True)
        )
    )


def _validate_arguments(args: argparse.Namespace) -> None:
    validate_workers(args.workers)
    unknown = sorted(set(args.caseSet) - set(config_case_ids()))
    if unknown:
        raise SystemExit("PDSCH cases not configured: " + " ".join(map(str, unknown)))
    if len(args.subset) != 2 or int(args.subset[1]) == 0:
        raise SystemExit("PDSCH GenTV requires --subset REMAINDER NONZERO_MODULUS")
    if args.rel_num != 10000:
        raise SystemExit("PDSCH GenTV requires --rel-num 10000")
    if args.fidelity == "exact" and args.precision != "fp64":
        raise SystemExit("exact PDSCH execution requires --precision fp64")
    if args.compliance_backend not in {"none", "matlab"}:
        raise SystemExit("compliance backend must be 'none' or 'matlab'")


def _detection_passed(policy: AcceptancePolicy, result: object) -> bool:
    """Apply LLS's authored PDSCH detection-bypass contract."""

    simulator_result = result.simulator_result
    pdsch = simulator_result.SysPar.pdsch
    bypass_mu_mimo = bool(pdsch and int(pdsch[-1].idxUeg) + 1 < len(pdsch))
    if not policy.allow_multi_user_detection_bypass:
        bypass_mu_mimo = False
    return bool(result.detected or policy.detection_bypass or bypass_mu_mimo)


def _run_case(case_id: int, args: argparse.Namespace) -> tuple[int, int, int, int]:
    generate_tv, test_compliance = _mode_flags(args.mode)
    # Keep UE receive processing for the full/compact selectors while
    # suppressing UE TV artifacts.
    generate_ue_tv = False
    enable_ue_rx = args.selector_context in {"full", "compact"}
    if 3363 <= case_id <= 3370:
        enable_ue_rx = False
    with gentv_timed_phase(case_id, "configuration_resolution"):
        resolved_case = PDSCH_TEST_FAMILY.resolve(case_id)
        manifest = resolved_case.value
        acceptance = resolve_case(case_id).acceptance
    policy = ExecutionPolicy(
        device=args.device,
        fidelity=args.fidelity,
        precision=args.precision,
        noise_backend=args.noise_backend,
        torch_threads=args.torch_threads,
    )
    torch.set_num_threads(args.torch_threads)
    workflow = DownlinkCaseWorkflow(
        channel="pdsch",
        case_id=case_id,
        numerology=int(manifest["configuration"]["carrier"]["mu"]),
        ue_count=downlink_ue_count(manifest["configuration"]),
        capture_artifacts=bool(generate_tv),
        enable_ue_rx=enable_ue_rx,
        generate_ue_tv=generate_ue_tv,
        slot_index=downlink_slot_index(manifest["configuration"]),
    )
    with SimulationSession(
        policy,
        ue_count=workflow.ue_count,
        channel_drivers=(PdschWorkflowDriver(),),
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
        if generate_tv:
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
            test_compliance
            and args.compliance_backend == "matlab"
            and not compliance_bypassed(acceptance, result)
        ):
            observers.append(
                lifecycle_observer(
                    "compliance",
                    GentvObserverRole.COMPLIANCE,
                    lambda value: check_pdsch(gentv_compliance_projection(value)),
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
            "pdsch",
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
                    if test_compliance
                    and args.compliance_backend == "matlab"
                    and not compliance_bypassed(acceptance, result)
                    else None
                ),
                disposition_projector=lambda _execution, accepted: _detection_passed(
                    acceptance, accepted
                ),
                summary_projector=lambda _execution, accepted: (
                    bool(accepted.passed),
                    _detection_passed(acceptance, accepted),
                ),
            ),
        )
        if any(value.name == "compliance" for value in outcome.observations):
            compliance = outcome.observation("compliance")
            passed = bool(compliance.passed)
            if not passed:
                print(
                    "PDSCH compliance mismatch: "
                    f"sum_abs={compliance.sum_abs_error:.6g}, "
                    f"max_abs={compliance.max_abs_error:.6g}, "
                    f"rms_abs={compliance.rms_abs_error:.6g}, "
                    f"rel_rms={compliance.relative_rms_error:.6g}, "
                    f"tolerance={compliance.tolerance:.6g}, "
                    f"shape={compliance.shape}"
                )
        detected = bool(outcome.observation("detection"))
        _print_row(case_id, int(passed), int(detected))
        return outcome.metrics.standard_counts()


def _worker_arguments(args: argparse.Namespace) -> dict[str, object]:
    return {
        "caseSet": [],
        "caseSetLabel": "",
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
        "selector_context": args.selector_context,
    }


def _run_pdsch_tv_case(
    case_id: int, arguments: dict[str, object]
) -> tuple[int, int, int, int]:
    args = argparse.Namespace(**arguments)
    args.caseSet = [int(case_id)]
    args.device = worker_device(str(args.device))
    _validate_arguments(args)
    return _run_case(case_id, args)


def _execute(
    args: argparse.Namespace, *, emit_report: bool = True
) -> tuple[int, int, int, int]:
    _validate_arguments(args)
    runner = GentvCampaignRunner()
    selected = runner.select_numeric_cases(
        config_case_ids(), tuple(args.caseSet), tuple(args.subset)
    )
    started = time.perf_counter()
    if emit_report:
        flags = _mode_flags(args.mode)
        _print_header(*flags, getattr(args, "caseSetLabel", args.caseSet))
    dispatch = runner.dispatch_numeric_cases(
        selected,
        workers=args.workers,
        native_threads=args.torch_threads,
        local_runner=lambda case_id: _run_case(case_id, args),
        worker_module="aerial_lls.regression.applications.gentv.testCompGenTV_pdsch",
        worker_function="_run_pdsch_tv_case",
        worker_arguments=_worker_arguments(args),
    )
    result = aggregate_gentv_counts(
        tuple(tuple(map(int, outcome)) for outcome in dispatch.case_results)
    )
    if emit_report:
        print(_SEPARATOR)
        print(
            f"Total Compliance TC = {result[0]}, "
            f"PASS = {result[0] - result[1]}, FAIL = {result[1]}, "
            f"Total TV generated = {result[2]}"
        )
        print("")
        print(f"Elapsed time is {time.perf_counter() - started:.6f} seconds.")
    return result  # type: ignore[return-value]


def _positive_integer(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def testCompGenTV_pdsch(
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
    """Preserve LLS's programmatic PDSCH call shape."""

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
        selector_context=selector_context(caseSet, selectorContext),
    )
    try:
        return _execute(args, emit_report=_emit_summary)
    except SystemExit as error:
        raise ValueError(str(error)) from error


__all__ = ["testCompGenTV_pdsch"]

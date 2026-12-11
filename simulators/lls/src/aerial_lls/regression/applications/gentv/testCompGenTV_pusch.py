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

"""aerial_lls PUSCH GenTV CLI with LLS case selection."""

from __future__ import annotations

import argparse
import time
from copy import deepcopy
from pathlib import Path
from typing import Any as _Any

import torch

from aerial_lls.artifacts import (
    write_pusch_config_yaml as write_pusch_config_yaml,
)
from aerial_lls.artifacts import (
    write_pusch_fapi_core as write_pusch_fapi_core,
)
from aerial_lls.artifacts import (
    write_pusch_fapi_core_multi as write_pusch_fapi_core_multi,
)
from aerial_lls.artifacts import (
    write_pusch_gnb_core as write_pusch_gnb_core,
)
from aerial_lls.artifacts import (
    write_pusch_gnb_core_multi as write_pusch_gnb_core_multi,
)
from aerial_lls.artifacts import (
    write_pusch_ue_cuphy as write_pusch_ue_cuphy,
)
from aerial_lls.artifacts import (
    write_pusch_ue_cuphy_multi as write_pusch_ue_cuphy_multi,
)
from aerial_lls.compliance import check_pusch as check_pusch
from aerial_lls.compliance import check_pusch_multi as check_pusch_multi
from aerial_lls.pusch import (
    PuschCaseConfig,
)
from aerial_lls.pusch import (
    PuschWorkflowSpec as PuschWorkflowSpec,
)
from aerial_lls.pusch.catalogs import gentv as _pusch_gentv
from aerial_lls.pusch.catalogs.gentv import (
    pusch_gentv_case,
)
from aerial_lls.pusch.config_catalog import DISABLED_CASES
from aerial_lls.pusch.gentv_catalog import (
    gentv_manifest,
)
from aerial_lls.pusch.gentv_registry import registered_gentv_case_ids
from aerial_lls.regression import output as _command_output
from aerial_lls.regression.gentv import (
    GentvCaseMetrics,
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
    run_case_calls,
    validate_workers,
    worker_device,
)
from aerial_lls.runtime import ExecutionPolicy
from aerial_lls.sim import SimulationSession

_HARQ_SCHEDULE_OVERRIDES = _pusch_gentv.HARQ_SCHEDULE_OVERRIDES
_Tee = _command_output.Tee

_TABLE_SEPARATOR = "-" * 150
_TABLE_HEADER = (
    "TC#   mcsTable  mcs  nl  rb0 Nrb  sym0   Nsym  SCID  BWP0   nBWP   "
    "RNTI  rvIdx dataScId dmrs0 maxLen addPos dmrsScId nCdm port0  nAnt "
    "slotIdx Pass det"
)


def _harq_transmission_configs(
    case_id: int,
    manifest: dict[str, object],
    redundancy_versions: tuple[int, ...],
) -> tuple[PuschCaseConfig, ...] | None:
    """Resolve LLS's per-retransmission adaptive PUSCH overrides."""

    overrides = pusch_gentv_case(case_id).policy.adaptive_overrides
    if not overrides:
        return None
    configs: list[PuschCaseConfig] = []
    for rv, override in zip(redundancy_versions, overrides, strict=True):
        value = deepcopy(manifest)
        configuration = value["configuration"]
        if not isinstance(configuration, dict):
            raise TypeError("PUSCH manifest configuration must be mutable")
        pusch = configuration["pusch"]
        if not isinstance(pusch, dict):
            raise TypeError("PUSCH manifest PDU must be mutable")
        pusch["rvIndex"] = rv
        if override is not None:
            mcs, qam, rb_size, target_code_rate, tb_size = override
            pusch.update(
                {
                    "mcsIndex": mcs,
                    "qamModOrder": qam,
                    "rbSize": rb_size,
                    "targetCodeRate": target_code_rate,
                    "TBSize": tb_size,
                }
            )
        configs.append(PuschCaseConfig.from_semantic_manifest(value))
    return tuple(configs)


def _manifest(case_id: int = 7201) -> dict[str, object]:
    return gentv_manifest(case_id)


def _case_configs(
    manifest: dict[str, object],
) -> tuple[PuschCaseConfig, ...]:
    """Resolve every LLS PDU in a frozen semantic manifest."""

    configuration = manifest["configuration"]
    if not isinstance(configuration, dict):
        raise TypeError("PUSCH manifest configuration must be mutable")
    pusch_all = configuration.get("pusch_all")
    if not isinstance(pusch_all, list) or len(pusch_all) <= 1:
        return (PuschCaseConfig.from_semantic_manifest(manifest),)
    configs: list[PuschCaseConfig] = []
    channel_all = configuration.get("channel_all", [])
    if not isinstance(channel_all, list):
        raise TypeError("PUSCH manifest channel list must be a list")
    if len(channel_all) not in {0, 1, len(pusch_all)}:
        raise ValueError("PUSCH channel count must be one or match the PDU count")
    for index, pusch in enumerate(pusch_all):
        if not isinstance(pusch, dict):
            raise TypeError("PUSCH manifest PDU list must contain mappings")
        value = deepcopy(manifest)
        resolved = value["configuration"]
        assert isinstance(resolved, dict)
        resolved["pusch"] = deepcopy(pusch)
        if channel_all:
            resolved["channel"] = deepcopy(
                channel_all[0] if len(channel_all) == 1 else channel_all[index]
            )
        configs.append(PuschCaseConfig.from_semantic_manifest(value))
    return tuple(configs)


def _print_header(gen_tv: int, test_compliance: int, case_set: object) -> None:
    if isinstance(case_set, str):
        cases = case_set
    elif isinstance(case_set, int):
        cases = str(case_set)
    else:
        cases = " ".join(str(case) for case in case_set)
    print(
        f"PUSCH: genTV = {gen_tv}, testCompliance = {test_compliance}, "
        f"caseSet = {cases}"
    )
    print(_TABLE_HEADER)
    print(_TABLE_SEPARATOR)


def _format_tc7201_row(*, pass_flag: int, detected: int) -> str:
    # This is the pinned LLS CFG row. Keep the field order and widths aligned
    # with LLS's testCompGenTV_pusch report contract.
    values = (
        7201,
        1,
        1,
        1,
        0,
        273,
        0,
        14,
        0,
        0,
        273,
        0,
        0,
        0,
        2,
        1,
        0,
        0,
        2,
        0,
        4,
        0,
        pass_flag,
        detected,
    )
    widths = (
        4,
        8,
        6,
        4,
        5,
        5,
        6,
        6,
        7,
        6,
        7,
        7,
        5,
        7,
        7,
        7,
        9,
        7,
        7,
        6,
        6,
        6,
        5,
        4,
    )
    fields = zip(values, widths, strict=True)
    return "".join(f"{value:{width}d}" for value, width in fields)


def _format_case_row(
    manifest: dict[str, object], *, pass_flag: int, detected: int
) -> str:
    configuration = manifest["configuration"]
    assert isinstance(configuration, dict)
    row = configuration["case_table_row"]
    assert isinstance(row, dict)
    values = (
        row["caseNum"],
        row["mcsTable"],
        row["mcs"],
        row["nl"],
        row["rb0"],
        row["Nrb"],
        row["sym0"],
        row["Nsym"],
        row["SCID"],
        row["BWP0"],
        row["nBWP"],
        row["RNTI"],
        row["rvIdx"],
        row["dataScId"],
        row["dmrs0"],
        row["maxLen"],
        row["addPos"],
        row["dmrsScId"],
        row["nCdm"],
        row["port0"],
        row["nAnt"],
        row["slotIdx"],
        pass_flag,
        detected,
    )
    widths = (
        4,
        8,
        6,
        4,
        5,
        5,
        6,
        6,
        7,
        6,
        7,
        7,
        5,
        7,
        7,
        7,
        9,
        7,
        7,
        6,
        6,
        6,
        5,
        4,
    )
    return "".join(
        f"{int(value):{width}d}" for value, width in zip(values, widths, strict=True)
    )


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


def _mode_flags(mode: str) -> tuple[int, int]:
    if mode == "genTV":
        return 1, 0
    if mode == "testCompliance":
        return 0, 1
    if mode == "both":
        return 1, 1
    raise ValueError("mode is not supported")


def _validate_run_arguments(args: argparse.Namespace) -> None:
    try:
        validate_workers(args.workers)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    unsupported = sorted(set(args.caseSet) - set(registered_gentv_case_ids()))
    if unsupported:
        raise SystemExit(
            "PUSCH cases not registered: " + " ".join(map(str, unsupported))
        )
    if len(args.subset) != 2 or int(args.subset[1]) == 0:
        raise SystemExit("PUSCH GenTV requires --subset REMAINDER NONZERO_MODULUS")
    if args.rel_num != 10000:
        raise SystemExit("PUSCH GenTV requires --rel-num 10000")
    _gen_tv, test_compliance = _mode_flags(args.mode)
    if args.precision != "fp64":
        raise SystemExit("PUSCH GenTV/compliance requires --precision fp64")
    if args.noise_backend != "threefry":
        raise SystemExit("PUSCH GenTV/compliance requires Threefry noise")
    if args.compliance_backend not in {"none", "matlab"}:
        raise SystemExit("compliance backend must be 'none' or 'matlab'")
    if args.compliance_backend != "none" and not test_compliance:
        raise SystemExit(
            "a compliance backend requires --mode testCompliance or --mode both"
        )


def _select_pusch_serial_summary_result(kind: str, accepted: _Any) -> _Any:
    """Select the legacy summary result for the accepted catalog workflow."""
    multi_result = accepted if kind == "multi_ue" else None
    multi_harq_result = accepted if kind == "multi_ue_harq" else None
    multi_persistent_result = accepted if kind == "persistent" else None
    harq_result = accepted if kind == "harq" else None
    if multi_persistent_result is not None:
        multi_result = multi_persistent_result.slots[-1]
        result = multi_result.users[0]
    elif multi_harq_result is not None:
        multi_result = multi_harq_result.slots[-1]
        result = multi_result.users[0]
    elif harq_result is not None:
        result = harq_result.slots[-1]
    elif multi_result is not None:
        result = multi_result.users[0]
    else:
        result = accepted
    return result


def _run_serial(
    args: argparse.Namespace,
    *,
    emit_report: bool = True,
) -> tuple[int, int, int, int]:
    gen_tv, test_compliance = _mode_flags(args.mode)
    started = time.perf_counter()
    torch.set_num_threads(args.torch_threads)
    if emit_report:
        _print_header(
            gen_tv,
            test_compliance,
            getattr(args, "caseSetLabel", args.caseSet),
        )
    policy = ExecutionPolicy(
        device=args.device,
        fidelity=args.fidelity,
        precision=args.precision,
    )
    totals = GentvCaseMetrics()
    for case_id in args.caseSet:
        catalog_case = pusch_gentv_case(case_id)
        manifest = catalog_case.manifest
        configs = catalog_case.configs
        _unused_config = configs[0]
        accepted_case = execute_gentv_case(
            catalog_case,
            run_arguments={
                "policy": policy,
                "session_factory": SimulationSession,
            },
        )
        catalog_execution = accepted_case.execution
        accepted = catalog_execution.accepted
        kind = catalog_case.workflow.kind
        _unused_result = _select_pusch_serial_summary_result(kind, accepted)
        detected = int(catalog_execution.detected)
        pass_flag = detected
        observers = []
        if gen_tv:
            observers.append(
                lifecycle_observer(
                    "artifacts",
                    GentvObserverRole.ARTIFACT,
                    emit_projected_artifacts,
                    project_metrics=lambda _value: artifact_metrics(tv=1),
                )
            )
        if (
            test_compliance
            and args.compliance_backend == "matlab"
            and not catalog_case.policy.compliance_bypass
        ):
            observers.append(
                lifecycle_observer(
                    "compliance",
                    GentvObserverRole.COMPLIANCE,
                    lambda value: catalog_case.check_compliance(
                        gentv_compliance_projection(value)
                    ),
                    project_metrics=lambda value: compliance_metrics(
                        bool(value is not None and value.passed)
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
        outcome = accepted_case.complete(
            tuple(observers),
            host_snapshot_factory=catalog_projection_adapter(
                catalog_case,
                args.output_root,
                include_artifacts=bool(gen_tv),
                compliance_projector=(
                    (lambda execution, _accepted: execution)
                    if test_compliance
                    and args.compliance_backend == "matlab"
                    and not catalog_case.policy.compliance_bypass
                    else None
                ),
                disposition_projector=lambda execution, _accepted: bool(
                    execution.detected
                ),
                summary_projector=lambda execution, _accepted: (
                    bool(execution.detected),
                    kind,
                ),
            ),
        )
        totals = totals.combine(outcome.metrics)
        if any(value.name == "compliance" for value in outcome.observations):
            compliance = outcome.observation("compliance")
            assert compliance is not None
            pass_flag = int(compliance.passed)
            if not compliance.passed:
                print(
                    f"PUSCH {case_id} compliance mismatch: "
                    f"sum_abs={compliance.sum_abs_error:.6g}, "
                    f"max_abs={compliance.max_abs_error:.6g}, "
                    f"rms_abs={compliance.rms_abs_error:.6g}, "
                    f"rel_rms={compliance.relative_rms_error:.6g}, "
                    f"tolerance={compliance.tolerance:.6g}, "
                    f"shape={compliance.shape}"
                )
        print(_format_case_row(manifest, pass_flag=pass_flag, detected=detected))

    if emit_report:
        _print_summary(*totals.standard_counts())
        print(f"Elapsed time is {time.perf_counter() - started:.6f} seconds.")
    return totals.standard_counts()


def _exit_status(
    args: argparse.Namespace,
    outcome: tuple[int, int, int, int],
) -> int:
    compliance_count, error_count, _tv_count, _detection_errors = outcome
    return int(
        error_count != 0
        or (args.compliance_backend != "none" and compliance_count == 0)
    )


def _worker_arguments(args: argparse.Namespace) -> dict[str, object]:
    """Return the serializable CLI state required by one spawned case worker."""

    return {
        "caseSet": [],
        "mode": args.mode,
        "subset": list(args.subset),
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


def _run_pusch_tv_case(
    case_id: int,
    arguments: dict[str, object],
) -> tuple[int, int, int, int]:
    """Run one independent case inside a spawned worker process."""

    worker_args = argparse.Namespace(**arguments)
    worker_args.caseSet = [int(case_id)]
    worker_args.device = worker_device(str(worker_args.device))
    _validate_run_arguments(worker_args)
    return _run_serial(worker_args, emit_report=False)


def _execute(
    args: argparse.Namespace,
    *,
    emit_report: bool = True,
) -> tuple[int, int, int, int]:
    _validate_run_arguments(args)
    runner = GentvCampaignRunner()
    selected = runner.select_numeric_cases(
        registered_gentv_case_ids(), tuple(args.caseSet), tuple(args.subset)
    )
    execution_args = argparse.Namespace(**vars(args))
    execution_args.caseSet = selected
    execution_args.subset = [0, 1]
    started = time.perf_counter()
    gen_tv, test_compliance = _mode_flags(args.mode)
    if emit_report:
        _print_header(
            gen_tv, test_compliance, getattr(args, "caseSetLabel", args.caseSet)
        )
    arguments = _worker_arguments(execution_args)
    compatibility_dispatcher = (
        (
            lambda calls, workers: run_case_calls(
                calls, workers, native_threads=execution_args.torch_threads
            )
        )
        if run_case_calls.__module__ != "aerial_lls.regression.parallel_cases"
        else None
    )
    dispatch = runner.dispatch_numeric_cases(
        selected,
        workers=execution_args.workers,
        native_threads=execution_args.torch_threads,
        local_runner=lambda case_id: _run_pusch_tv_case(case_id, arguments),
        worker_module="aerial_lls.regression.applications.gentv.testCompGenTV_pusch",
        worker_function="_run_pusch_tv_case",
        worker_arguments=arguments,
        case_call_dispatcher=compatibility_dispatcher,
        detection_is_failure=False,
    )
    aggregate = aggregate_gentv_counts(
        tuple(tuple(map(int, outcome)) for outcome in dispatch.case_results)
    )
    if emit_report:
        _print_summary(*aggregate)
        print(f"Elapsed time is {time.perf_counter() - started:.6f} seconds.")
    return aggregate


def _run(args: argparse.Namespace) -> int:
    return _exit_status(args, _execute(args))


def _positive_integer(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _append_pusch_case_selection_part(part: str, cases: list[int]) -> None:
    """Append one numeric case selection using the command's existing range rules."""
    if ":" in part:
        values = part.split(":")
        if len(values) not in (2, 3):
            raise ValueError("caseSet is not supported...")
        start = int(values[0])
        step = 1 if len(values) == 2 else int(values[1])
        end = int(values[-1])
        if step == 0 or (end - start) * step < 0:
            raise ValueError("caseSet is not supported...")
        stop = end + (1 if step > 0 else -1)
        cases.extend(range(start, stop, step))
    elif "-" in part:
        (start, end) = part.split("-", 1)
        if not (start.isdigit() and end.isdigit()) or int(end) < int(start):
            raise ValueError("caseSet is not supported...")
        cases.extend(range(int(start), int(end) + 1))
    elif part.isdigit():
        cases.append(int(part))
    else:
        raise ValueError("caseSet is not supported...")


def _parse_case_selection(tokens: list[str]) -> list[int]:
    if not tokens:
        tokens = ["selected"]
    if len(tokens) == 1 and tokens[0] in {"selected", "compact", "full"}:
        all_cases = registered_gentv_case_ids()
        if tokens[0] in {"compact", "full"}:
            return list(all_cases)
        disabled = frozenset(DISABLED_CASES)
        return [
            case_id
            for case_id in all_cases
            if 7201 <= case_id < 8000 and case_id not in disabled
        ]
    cases: list[int] = []
    for token in tokens:
        for part in token.split(","):
            _append_pusch_case_selection_part(part, cases)
    if not cases:
        raise ValueError("caseSet must contain at least one case")
    return cases


def _programmatic_case_selection(case_set: object) -> tuple[list[int], str]:
    if isinstance(case_set, int):
        return [case_set], str(case_set)
    if isinstance(case_set, str):
        tokens = case_set.replace(",", " ").split()
        return _parse_case_selection(tokens), case_set
    try:
        values = [int(value) for value in case_set]
    except (TypeError, ValueError) as error:
        raise ValueError("caseSet is not supported...") from error
    return _parse_case_selection([str(value) for value in values]), " ".join(
        str(value) for value in values
    )


def testCompGenTV_pusch(
    caseSet: object = "full",
    compTvMode: str = "both",
    subSetMod: object = (0, 1),
    relNum: int = 10000,
    *,
    enableGnbRx: bool = True,
    workers: int = 1,
    complianceBackend: str = "none",
    _emit_summary: bool = True,
    _device: str = "cuda:0",
    _fidelity: str = "exact",
    _precision: str = "fp64",
    _noise_backend: str = "threefry",
    _torch_threads: int = 1,
    _output_root: str | Path | None = None,
) -> tuple[int, int, int, int]:
    """LLS programmatic PUSCH GenTV/compliance entry point."""

    cases, label = _programmatic_case_selection(caseSet)
    subset = [int(value) for value in subSetMod]
    if not enableGnbRx:
        raise ValueError("aerial_lls PUSCH currently requires enableGnbRx=True")
    arguments = argparse.Namespace(
        caseSet=cases,
        caseSetLabel=label,
        mode=compTvMode,
        subset=subset,
        rel_num=int(relNum),
        workers=workers,
        compliance_backend=complianceBackend,
        device=worker_device(_device),
        fidelity=_fidelity,
        precision=_precision,
        noise_backend=_noise_backend,
        torch_threads=int(_torch_threads),
        output_root=(Path.cwd() if _output_root is None else Path(_output_root)),
    )
    try:
        return _execute(arguments, emit_report=_emit_summary)
    except SystemExit as error:
        raise ValueError(str(error)) from error


__all__ = ["testCompGenTV_pusch"]

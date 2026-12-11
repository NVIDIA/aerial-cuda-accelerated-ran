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

"""LLS DLMIX configuration and GenTV entry point."""

from __future__ import annotations

import time
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import torch

from aerial_lls.artifacts.config_yaml import write_config_document
from aerial_lls.artifacts.simulation import (
    emit_captured_artifacts,
    request_artifact_inventory,
)
from aerial_lls.catalogs.mixed_downlink import (
    DlMixTableRow,
    compact_dlmix_case_ids,
    compact_dlmix_fapi_only_case_ids,
    configured_dlmix_case_ids,
    executable_dlmix_tv_case_ids,
    full_dlmix_case_ids,
    full_dlmix_fapi_only_case_ids,
    resolve_dlmix_case,
    write_dlmix_configs,
)
from aerial_lls.catalogs.patterns import (
    configured_pattern_tv_case_ids,
    select_executable_perf_patterns,
)
from aerial_lls.regression import output as _command_output
from aerial_lls.regression.gentv import (
    GentvObserverRole,
    WorkflowGentvExecutionSource,
    aggregate_mixed_gentv_counts,
    artifact_metrics,
    detection_metrics,
    emit_projected_artifacts,
    execute_gentv_source,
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
from aerial_lls.runtime import ExecutionPolicy, derived_configuration
from aerial_lls.runtime.gentv_timing import gentv_timed_phase
from aerial_lls.sim import (
    DlMixSlotDriver,
    DownlinkCaseWorkflow,
    SimulationSession,
    downlink_allocation_specs,
    downlink_slot_index,
    downlink_ue_count,
    resolve_downlink_slot,
)
from aerial_lls.sim.configuration.syspar_yaml_view import syspar_yaml_view

_Tee = _command_output.Tee

_SEPARATOR = "-" * 48
_NEGATIVE_CASES = frozenset({480, 481, 482})


def _case_tokens(case_set: object) -> list[str]:
    if isinstance(case_set, (str, int)):
        return [str(case_set)]
    return [str(value) for value in case_set]  # type: ignore[union-attr]


def _append_dlmix_case_selector(item: str, selected: list[int]) -> None:
    """Append one numeric case selector using the command's existing range and error rules."""
    if ":" in item:
        values = item.split(":")
        if len(values) not in {2, 3}:
            raise ValueError("DLMIX caseSet is not supported")
        start = int(values[0])
        step = 1 if len(values) == 2 else int(values[1])
        stop = int(values[-1])
        if step == 0 or (stop - start) * step < 0:
            raise ValueError("DLMIX caseSet is not supported")
        selected.extend(range(start, stop + (1 if step > 0 else -1), step))
    elif "-" in item:
        (start, stop) = (int(value) for value in item.split("-", 1))
        if stop < start:
            raise ValueError("DLMIX caseSet is not supported")
        selected.extend(range(start, stop + 1))
    else:
        selected.append(int(item))


def _parse_numeric_tokens(tokens: list[str]) -> tuple[int, ...]:
    selected: list[int] = []
    for token in tokens:
        for item in token.replace(",", " ").split():
            _append_dlmix_case_selector(item, selected)
    if not selected or len(selected) != len(set(selected)):
        raise ValueError("DLMIX selection must contain unique case IDs")
    return tuple(selected)


def _selected_cases(
    case_set: object,
    *,
    config_only: bool,
    perf_pattern: object | None,
) -> tuple[int, ...]:
    tokens = _case_tokens(case_set)
    normalized = tuple(token.strip().lower() for token in tokens)
    if perf_pattern is not None:
        pattern_id = select_executable_perf_patterns((perf_pattern,))[0]
        available = configured_pattern_tv_case_ids(pattern_id, "DLMIX")
    elif normalized == ("compact",):
        available = compact_dlmix_case_ids()
    elif normalized == ("full",):
        available = full_dlmix_case_ids()
    elif config_only:
        available = configured_dlmix_case_ids()
    else:
        available = executable_dlmix_tv_case_ids()
    if not tokens or normalized in {("full",), ("compact",)}:
        return available
    if any(value in {"full", "compact"} for value in normalized):
        raise ValueError("symbolic DLMIX selectors cannot be combined")
    selected = _parse_numeric_tokens(tokens)
    available_set = set(available)
    configured_set = set(configured_dlmix_case_ids())
    # Preserve MATLAB's numeric-vector behavior: gaps that have no CFG row are
    # ignored, while configured rows outside the authorized scope fail closed.
    unsupported = tuple(
        case_id
        for case_id in selected
        if case_id in configured_set and case_id not in available_set
    )
    if unsupported:
        if config_only:
            scope = "configuration catalog"
        elif perf_pattern is not None:
            scope = f"PERF pattern {perf_pattern} DLMIX catalog"
        else:
            scope = "direct executable TV catalog [100, 500)"
        raise ValueError(f"DLMIX case {unsupported[0]} is outside the {scope}")
    return tuple(case_id for case_id in selected if case_id in available_set)


def _print_header(case_set: object) -> None:
    print(f"DLMIX: genTV = 1, testCompliance = 0, caseSet = {case_set}")
    print("\nTC#   slotIdx   cell    ssb  pdcch  pdsch  csirs")
    print(_SEPARATOR)


def _print_row(row: DlMixTableRow) -> None:
    print(
        f"{row.case_id:3d}     {row.slot_index:2d}      {row.cell_config:2d}"
        f"      {len(row.ssb_configs):2d}     {len(row.pdcch_configs):2d}"
        f"     {len(row.pdsch_configs):2d}    {len(row.csirs_configs):2d} "
    )


def _print_summary(cuphy: int, fapi: int, detection_errors: int) -> None:
    print(_SEPARATOR)
    print(
        f"Total cuPHY TV generated = {cuphy}, "
        f"total FAPI TV generated = {fapi}, "
        f"det-FAIL = {detection_errors}, \n"
    )


def _artifact_emission(
    case_id: int,
    selector_context_value: str,
    default_cuphy: bool,
    default_fapi: bool,
) -> tuple[bool, bool]:
    """Apply MATLAB's selector-dependent DLMIX artifact policy."""

    if selector_context_value == "compact":
        return case_id not in compact_dlmix_fapi_only_case_ids(), True
    if selector_context_value == "full":
        return case_id not in full_dlmix_fapi_only_case_ids(), True
    return bool(default_cuphy), bool(default_fapi)


def _run_case(
    case_id: int,
    *,
    output_root: Path,
    execution_scope: str,
    rel_num: int,
    vary_prb_num: int,
    device: str,
    fidelity: str,
    precision: str,
    noise_backend: str,
    torch_threads: int,
    generate_ue_tv: bool | None,
    enable_ue_rx: bool | None,
    generate_yaml: bool | None,
    resolved_selector_context: str,
) -> tuple[int, int, int, int, int]:
    policy = ExecutionPolicy(
        device=worker_device(device),
        fidelity=fidelity,
        precision=precision,
        noise_backend=noise_backend,
        torch_threads=torch_threads,
    )
    torch.set_num_threads(torch_threads)
    with gentv_timed_phase(case_id, "configuration_resolution"):
        resolved = resolve_dlmix_case(
            case_id, rel_num=rel_num, vary_prb_num=vary_prb_num
        )
        if resolved_selector_context in {"compact", "full"}:
            configuration = deepcopy(resolved.system)
            emit_cuphy, emit_fapi = _artifact_emission(
                case_id=case_id,
                selector_context_value=resolved_selector_context,
                default_cuphy=bool(configuration.SimCtrl.genTV.cuPHY),
                default_fapi=bool(configuration.SimCtrl.genTV.FAPI),
            )
            configuration.SimCtrl.genTV.cuPHY = int(emit_cuphy)
            configuration.SimCtrl.genTV.FAPI = int(emit_fapi)
            resolution = derived_configuration(
                resolved.resolution,
                configuration,
                resolver="lls.regression.testCompGenTV_dlmix.selector_policy",
            )
            resolved = replace(resolved, resolution=resolution)
    yaml_configuration = syspar_yaml_view(resolved.system) if generate_yaml else None
    if yaml_configuration is not None:
        yaml_configuration.SimCtrl.genTV.genYamlCfg = 1
    workflow = DownlinkCaseWorkflow(
        channel="dlmix",
        case_id=case_id,
        numerology=int(resolved.system.carrier.mu),
        ue_count=downlink_ue_count(resolved.system),
        capture_artifacts=True,
        execution_scope=execution_scope,  # type: ignore[arg-type]
        generate_ue_tv=generate_ue_tv,
        enable_ue_rx=enable_ue_rx,
        generate_yaml=generate_yaml,
        selector_context=resolved_selector_context,  # type: ignore[arg-type]
        rel_num=rel_num,
        vary_prb_num=vary_prb_num,
        slot_index=downlink_slot_index(resolved.system),
        allocation_specs=downlink_allocation_specs(resolved.system),
        project_allocation_results=False,
        resolved_case=resolved,
    )
    with SimulationSession(
        policy,
        ue_count=workflow.ue_count,
        channel_drivers=(DlMixSlotDriver(resolved_case=resolved),),
    ) as session:
        slot = resolve_downlink_slot(workflow, topology=session.topology)
        accepted_case = execute_gentv_source(
            WorkflowGentvExecutionSource(
                case_id,
                lambda: session.run_dl_slot(slot).allocations[0].accepted,
            )
        )
        result = accepted_case.accepted
        configuration = result.simulator_result.SysPar
        cuphy_count = int(bool(configuration.SimCtrl.genTV.cuPHY))
        fapi_count = int(bool(configuration.SimCtrl.genTV.FAPI))
        observers = [
            lifecycle_observer(
                "artifacts",
                GentvObserverRole.ARTIFACT,
                emit_projected_artifacts,
                project_metrics=lambda _value: artifact_metrics(
                    cuphy=cuphy_count,
                    fapi=fapi_count,
                ),
            )
        ]
        yaml_name = (
            f"Cfg_{case_id:04d}.yaml"
            if case_id < 1000
            else f"Cfg_DLMIX_{case_id:04d}.yaml"
        )
        yaml_path = output_root / yaml_name
        pdsch_detection_observable = all(
            int(pdu.nrOfLayers) <= int(configuration.carrier.Nant_UE)
            for pdu in configuration.pdsch
        )
        observers.append(
            lifecycle_observer(
                "detection",
                GentvObserverRole.DISPOSITION,
                lambda value: bool(gentv_disposition_projection(value)),
                project_metrics=detection_metrics,
            )
        )
        materialization = resolved.resolution
        inventory = request_artifact_inventory(
            "dlmix",
            case_id,
            tuple(accepted_case.execution.artifacts),
            configuration_path=yaml_path if generate_yaml else None,
        )
        outcome = accepted_case.complete(
            tuple(observers),
            host_snapshot_factory=workflow_projection_adapter(
                case_id=case_id,
                resolved=materialization,
                inventory=inventory,
                include_artifacts=True,
                renderer=lambda execution, _accepted: (
                    write_config_document(yaml_path, yaml_configuration)
                    if generate_yaml
                    else None,
                    emit_captured_artifacts(execution),
                ),
                disposition_projector=lambda _execution, accepted: bool(
                    accepted.detected
                    or case_id in _NEGATIVE_CASES
                    or not pdsch_detection_observable
                ),
                summary_projector=lambda _execution, accepted: (
                    bool(accepted.detected),
                    cuphy_count,
                    fapi_count,
                ),
            ),
        )
        _print_row(resolved.row)
        return (
            outcome.metrics.compliance_checks,
            outcome.metrics.compliance_failures,
            outcome.metrics.artifact_count("cuphy"),
            outcome.metrics.artifact_count("fapi"),
            outcome.metrics.detection_failures,
        )


def _run_worker(case_id: int, arguments: dict[str, object]):
    return _run_case(case_id, **arguments)  # type: ignore[arg-type]


def testCompGenTV_dlmix(
    caseSet="full",
    compTvMode="genTV",
    subSetMod=(0, 1),
    relNum=10000,
    VARY_PRB_NUM=-1,
    selectorContext=None,
    *,
    workers=1,
    output_root: Path | str | None = None,
    _device="cuda:0",
    _fidelity="exact",
    _precision="fp64",
    _noise_backend="threefry",
    _torch_threads=1,
    _perf_pattern: object | None = None,
    _generate_ue_tv: bool | None = None,
    _enable_ue_rx: bool | None = None,
    _generate_yaml: bool | None = None,
    _emit_summary=True,
):
    """Programmatic compatibility surface with runtime pattern selection."""

    started = time.perf_counter()
    validate_workers(int(workers))
    mode = str(compTvMode)
    if mode == "testCompliance":
        raise RuntimeError("DLMIX waveform compliance is out of contract")
    if mode not in {"both", "genTV", "genCfg"}:
        raise ValueError("DLMIX mode must be genTV, genCfg, or testCompliance")
    if mode == "both":
        if _emit_summary:
            print("only support 'genTV' ")
        mode = "genTV"
    resolved_selector_context = selector_context(caseSet, selectorContext)
    cases = _selected_cases(
        caseSet,
        config_only=mode == "genCfg",
        perf_pattern=_perf_pattern,
    )
    modulus, remainder = int(subSetMod[1]), int(subSetMod[0])
    if modulus == 0:
        raise ValueError("DLMIX subset modulus must be nonzero")
    cases = tuple(case_id for case_id in cases if case_id % modulus == remainder)
    root = Path.cwd() if output_root is None else Path(output_root)
    if mode == "genCfg":
        paths = write_dlmix_configs(cases, root)
        return len(cases), 0, 0, 0, tuple(paths)
    if _emit_summary:
        _print_header(caseSet)
    # The direct and PERF-pattern DLMIX selections contain no BFW
    # dependency roots.  Resolving every case here duplicated the same work
    # later performed by its worker and serialized most launch preparation.
    # Each selected case is now resolved exactly once inside its worker.
    execution_scope = (
        f"pattern-{_perf_pattern}" if _perf_pattern is not None else "direct"
    )
    if _perf_pattern is None and resolved_selector_context == "compact":
        execution_scope = "compact"
    elif _perf_pattern is None and resolved_selector_context == "full":
        execution_scope = "full"
    arguments = {
        "output_root": root,
        "execution_scope": execution_scope,
        "rel_num": int(relNum),
        "vary_prb_num": int(VARY_PRB_NUM),
        "device": str(_device),
        "fidelity": str(_fidelity),
        "precision": str(_precision),
        "noise_backend": str(_noise_backend),
        "torch_threads": int(_torch_threads),
        "generate_ue_tv": _generate_ue_tv,
        "enable_ue_rx": _enable_ue_rx,
        "generate_yaml": _generate_yaml,
        "resolved_selector_context": resolved_selector_context,
    }
    dispatch = GentvCampaignRunner().dispatch_numeric_cases(
        cases,
        workers=int(workers),
        native_threads=int(_torch_threads),
        local_runner=lambda case_id: _run_case(case_id, **arguments),
        worker_module=__name__,
        worker_function="_run_worker",
        worker_arguments=arguments,
        detection_is_failure=False,
    )
    totals = aggregate_mixed_gentv_counts(
        tuple(tuple(map(int, result)) for result in dispatch.case_results)
    )
    if _emit_summary:
        _print_summary(totals[2], totals[3], totals[4])
        print(f"Elapsed time is {time.perf_counter() - started:.6f} seconds.")
    return totals


__all__ = ["testCompGenTV_dlmix"]

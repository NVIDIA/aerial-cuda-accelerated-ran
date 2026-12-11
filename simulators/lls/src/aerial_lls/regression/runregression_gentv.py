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

"""Immutable single-mode, single-channel plans for ``runRegression``."""

from __future__ import annotations

import importlib
from dataclasses import dataclass, replace
from pathlib import Path

from aerial_lls.runtime import ExecutionPolicy, ObservationKind, ObservationSpec

from .campaign import (
    AcceptanceSpec,
    CampaignKind,
    CampaignPlan,
    CampaignWorkItem,
    CaptureSpec,
    FailureMode,
    summarize_work_timing,
)
from .gentv_campaign import (
    GENTV_ADAPTERS,
    GentvCaseRequest,
    GentvCompletion,
    gentv_completion,
    gentv_observers,
)
from .regression_profile import CaseSelection, CoverageProfile


@dataclass(frozen=True, slots=True)
class GentvStageSummary:
    channel: str
    mode: str
    status: str
    elapsed_seconds: float
    details: str


@dataclass(frozen=True, slots=True)
class RunRegressionGentvPlan:
    campaign: CampaignPlan
    requested_channels: tuple[str, ...]
    requested_modes: tuple[str, ...]


def _tokens(selection: CaseSelection) -> list[str]:
    if isinstance(selection, tuple):
        return [str(value) for value in selection]
    return [str(selection)]


def _item(
    *,
    identity: str,
    stage: str,
    channel: str,
    case_id: int,
    module: str,
    function: str,
    arguments: dict[str, object],
    policy: ExecutionPolicy,
    destination: Path,
    mode: str,
    index: int,
    dependencies: tuple[str, ...] = (),
    kwargs: bool = False,
    detection_is_failure: bool = True,
) -> CampaignWorkItem[object]:
    clean = dict(arguments)
    capture_mode_argument = "mode" if "mode" in clean else None
    if capture_mode_argument is not None:
        authored_mode = str(clean.pop(capture_mode_argument))
        if authored_mode != mode:
            raise ValueError(
                f"GenTV request mode {authored_mode!r} does not match "
                f"capture policy {mode!r}"
            )
    output_argument = "output_root" if "output_root" in clean else None
    if output_argument is not None:
        clean.pop(output_argument)
    policy_bindings = []
    for argument_name in (
        "device",
        "fidelity",
        "precision",
        "noise_backend",
        "torch_threads",
        "_device",
        "_fidelity",
        "_precision",
        "_noise_backend",
        "_torch_threads",
    ):
        if argument_name not in clean:
            continue
        clean.pop(argument_name)
        policy_bindings.append((argument_name, argument_name.lstrip("_")))
    observation_kinds = [ObservationKind.LOG]
    if mode in {"genTV", "both"}:
        observation_kinds.append(ObservationKind.TEST_VECTOR)
    if mode in {"testCompliance", "both"}:
        observation_kinds.append(ObservationKind.COMPLIANCE)
    request = GentvCaseRequest(
        module=module,
        function=function,
        args=(case_id,),
        kwargs=tuple(clean.items()) if kwargs else (),
        mapping_argument=None if kwargs else tuple(clean.items()),
        relative_output_argument=output_argument,
        execution_policy_bindings=tuple(policy_bindings),
        capture_mode_argument=capture_mode_argument,
    )
    return CampaignWorkItem(
        identity=identity,
        stage=stage,
        channel=channel,
        kind=(
            CampaignKind.COMPLIANCE if mode == "testCompliance" else CampaignKind.GENTV
        ),
        resolved=request,
        execution_policy=policy,
        observation=ObservationSpec(
            kinds=tuple(observation_kinds),
            output_root=destination,
            host_materialize=True,
            queue_capacity=8,
            destinations_managed_by_consumers=True,
        ),
        sweep=None,
        capture=CaptureSpec(
            artifact_requests=mode in {"genTV", "both"},
            waveform_for_compliance=mode in {"testCompliance", "both"},
        ),
        acceptance=AcceptanceSpec(
            metric=None if not detection_is_failure else "detection failure",
            threshold=None if not detection_is_failure else 0.0,
            detection_is_failure=detection_is_failure,
            bypass_reason=(
                "channel policy treats detection as diagnostic"
                if not detection_is_failure
                else None
            ),
        ),
        dependencies=dependencies,
        affinity_key=f"{channel}:{case_id}",
        resource_class=channel,
        presentation_index=index,
        adapter=GENTV_ADAPTERS[channel],
        observers=gentv_observers(mode),
    )


def _append_runregression_standalone_items(
    profile, selected_channels, compliance_backend, common, add_channel, workdir
) -> None:
    """Resolve standalone channel selections into ordered campaign work items."""
    for channel in selected_channels:
        if channel in {"runsim", "bfw", "ulmix", "dlmix"}:
            continue
        selection = profile.tv[channel]
        if channel == "pusch":
            from aerial_lls.regression.applications.gentv.testCompGenTV_pusch import (
                _parse_case_selection,
            )

            cases = tuple(_parse_case_selection(_tokens(selection)))
            arguments = {
                "caseSet": [],
                "subset": [0, 1],
                "rel_num": 10000,
                "workers": 1,
                "compliance_backend": compliance_backend,
                **common,
            }
            add_channel(
                channel,
                cases,
                "aerial_lls.regression.applications.gentv.testCompGenTV_pusch",
                "_run_pusch_tv_case",
                arguments,
                detection_is_failure=False,
            )
        elif channel == "prach":
            from aerial_lls.regression.applications.gentv.testCompGenTV_prach import (
                _programmatic_case_selection,
            )

            cases = tuple(_programmatic_case_selection(selection)[0])
            arguments = {
                "caseSet": [],
                "subset": [0, 1],
                "rel_num": 10000,
                "workers": 1,
                "compliance_backend": compliance_backend,
                **common,
            }
            add_channel(
                channel,
                cases,
                "aerial_lls.regression.applications.gentv.testCompGenTV_prach",
                "_run_prach_tv_case",
                arguments,
            )
        elif channel in {"ssb", "pdcch", "pdsch", "csirs"}:
            module = importlib.import_module(
                f"aerial_lls.regression.applications.gentv.testCompGenTV_{channel}"
            )
            selection_function = getattr(
                module,
                "_programmatic_case_selection",
                getattr(module, "_selection", None),
            )
            if selection_function is None:
                raise RuntimeError(f"{module.__name__} has no case-selection adapter")
            (cases, label) = selection_function(selection)
            arguments = {
                "caseSet": [],
                "caseSetLabel": label,
                "subset": [0, 1],
                "rel_num": 10000,
                "workers": 1,
                "compliance_backend": compliance_backend,
                "selector_context": selection
                if isinstance(selection, str) and selection in {"full", "compact"}
                else "numeric",
                "full_or_compact": isinstance(selection, str)
                and selection in {"full", "compact"},
                **common,
            }
            add_channel(
                channel,
                tuple(cases),
                module.__name__,
                "_run_pdsch_tv_case" if channel == "pdsch" else "_worker_case",
                arguments,
                # Standalone-DL artifact declarations already carry their
                # canonical ``GPU_test_input/`` prefix.  Block 3 binds the
                # campaign root exactly once.
                destination=workdir,
            )
        elif channel in {"pucch", "srs"}:
            module = importlib.import_module(
                f"aerial_lls.regression.applications.gentv.testCompGenTV_{channel}"
            )
            cases = tuple(module._parse(_tokens(selection)))
            arguments = {"compliance_backend": compliance_backend, **common}
            add_channel(channel, cases, module.__name__, "_worker", arguments)


def _append_runregression_runsim_items(profile, policy, workdir, items) -> None:
    """Append authored RunSim generator items in their presentation order."""
    from .runsim_campaign import build_runsim_campaign_plan

    runsim = build_runsim_campaign_plan(
        profile.level, execution_policy=policy, output_root=workdir
    )
    base_index = len(items)
    items.extend(
        (
            replace(value, presentation_index=base_index + index)
            for (index, value) in enumerate(runsim.presentation_order)
        )
    )


def _append_runregression_ulmix_items(profile, policy, items, workdir) -> None:
    """Resolve mixed-uplink cases and append their campaign work items."""
    from aerial_lls.catalogs.mixed_uplink import (
        compact_ulmix_case_ids,
        configured_ulmix_case_ids,
        full_ulmix_case_ids,
        pattern_103_ulmix_tv_case_ids,
        pattern_107_ulmix_tv_case_ids,
    )

    selection = profile.tv["ulmix"]
    available = set(configured_ulmix_case_ids())
    cases = (
        tuple(full_ulmix_case_ids())
        if selection == "full"
        else tuple(compact_ulmix_case_ids())
        if selection == "compact"
        else tuple(
            (
                int(value)
                for value in (
                    selection if isinstance(selection, tuple) else (selection,)
                )
                if int(value) in available
            )
        )
    )
    pattern_103 = set(pattern_103_ulmix_tv_case_ids())
    pattern_107 = set(pattern_107_ulmix_tv_case_ids())
    pattern = pattern_103 | pattern_107
    for case_id in cases:
        arguments = _runregression_ulmix_case_arguments(
            policy=policy,
            selection=selection,
            case_id=case_id,
            pattern_103=pattern_103,
            pattern_107=pattern_107,
            pattern=pattern,
        )
        identity = f"ulmix:{case_id}"
        items.append(
            _item(
                identity=identity,
                stage="ulmix",
                channel="ulmix",
                case_id=case_id,
                module="aerial_lls.regression.applications.gentv.testCompGenTV_ulmix",
                function="testCompGenTV_ulmix",
                arguments=arguments,
                policy=policy,
                destination=workdir,
                mode="genTV",
                index=len(items),
                kwargs=True,
                detection_is_failure=False,
            )
        )


def _append_runregression_dlmix_items(profile, policy, items, workdir) -> None:
    """Resolve mixed-downlink execution scopes and append campaign work items."""
    from aerial_lls.catalogs.mixed_downlink import (
        compact_dlmix_case_ids,
        executable_dlmix_tv_case_ids,
        full_dlmix_case_ids,
        pattern_103_dlmix_tv_case_ids,
        pattern_107_dlmix_tv_case_ids,
    )

    selection = profile.tv["dlmix"]
    direct = set(executable_dlmix_tv_case_ids())
    pattern_103 = set(pattern_103_dlmix_tv_case_ids())
    pattern_107 = set(pattern_107_dlmix_tv_case_ids())
    pattern = pattern_103 | pattern_107
    available = direct | pattern
    cases = (
        tuple(full_dlmix_case_ids())
        if selection == "full"
        else tuple(compact_dlmix_case_ids())
        if selection == "compact"
        else tuple(
            (
                int(value)
                for value in (
                    selection if isinstance(selection, tuple) else (selection,)
                )
                if int(value) in available
            )
        )
    )
    for case_id in cases:
        arguments = _runregression_dlmix_case_arguments(
            policy=policy,
            selection=selection,
            case_id=case_id,
            pattern_103=pattern_103,
            pattern_107=pattern_107,
        )
        items.append(
            _item(
                identity=f"dlmix:{case_id}",
                stage="dlmix",
                channel="dlmix",
                case_id=case_id,
                module="aerial_lls.regression.applications.gentv.testCompGenTV_dlmix",
                function="_run_worker",
                arguments=arguments,
                policy=policy,
                destination=workdir,
                mode="genTV",
                index=len(items),
                detection_is_failure=False,
            )
        )


def _append_runregression_bfw_items(
    profile, dependency_tv_dir, policy, items, workdir
) -> None:
    """Append missing source, load-only, and requested beamforming work items."""
    from aerial_lls.bfw import (
        dependency_tv_ids,
        gentv_case_ids,
        load_only_tv_ids,
        resolve_gentv_case,
    )

    selection = profile.tv["bfw"]
    cases = (
        tuple(gentv_case_ids())
        if isinstance(selection, str) and selection in {"full", "compact"}
        else tuple(selection if isinstance(selection, tuple) else (selection,))
    )
    source_ids = _missing_runregression_bfw_sources(
        dependency_tv_dir=dependency_tv_dir,
        cases=cases,
        dependency_tv_ids=dependency_tv_ids,
        resolve_gentv_case=resolve_gentv_case,
        workdir=workdir,
    )
    dependency_identity: dict[int, str] = {}
    for source_id in source_ids:
        identity = f"bfw-source:{source_id}"
        dependency_identity[source_id] = identity
        arguments = {
            "mode": "genTV",
            "device": policy.device,
            "fidelity": policy.fidelity,
            "precision": policy.precision,
            "noise_backend": policy.noise_backend,
            "torch_threads": policy.torch_threads,
            "output_root": Path("."),
            "dependency_tv_dir": None,
        }
        items.append(
            _item(
                identity=identity,
                stage="bfw-dependency",
                channel="srs" if 8000 <= source_id < 9000 else "ulmix",
                case_id=source_id,
                module="aerial_lls.regression.applications.gentv.testCompGenTV_bfw",
                function="_dependency_worker",
                arguments=arguments,
                policy=policy,
                destination=workdir,
                mode="genTV",
                index=len(items),
                detection_is_failure=False,
            )
        )
    load_only = tuple(
        dict.fromkeys(
            (
                value
                for case_id in cases
                for value in load_only_tv_ids(resolve_gentv_case(case_id))
            )
        )
    )
    bfw_arguments = {
        "mode": "genTV",
        "device": policy.device,
        "fidelity": policy.fidelity,
        "precision": policy.precision,
        "noise_backend": policy.noise_backend,
        "torch_threads": policy.torch_threads,
        "output_root": Path("."),
        "dependency_tv_dir": dependency_tv_dir or workdir,
    }
    for case_id in load_only:
        sources = dependency_tv_ids(resolve_gentv_case(case_id))
        dependencies = (
            ()
            if dependency_tv_dir is not None
            else tuple(
                (
                    dependency_identity[source]
                    for source in sources
                    if source in dependency_identity
                )
            )
        )
        items.append(
            _item(
                identity=f"bfw:{case_id}",
                stage="bfw-dependency",
                channel="bfw",
                case_id=case_id,
                module="aerial_lls.regression.applications.gentv.testCompGenTV_bfw",
                function="_worker",
                arguments=bfw_arguments,
                policy=policy,
                destination=workdir,
                mode="genTV",
                index=len(items),
                dependencies=dependencies,
                detection_is_failure=False,
            )
        )
    for case_id in cases:
        config = resolve_gentv_case(case_id)
        sources = dependency_tv_ids(config)
        dependencies = (
            ()
            if dependency_tv_dir is not None
            else tuple(
                (
                    dependency_identity[source]
                    for source in sources
                    if source in dependency_identity
                )
            )
        ) + tuple((f"bfw:{value}" for value in load_only_tv_ids(config)))
        items.append(
            _item(
                identity=f"bfw:{case_id}",
                stage="bfw",
                channel="bfw",
                case_id=case_id,
                module="aerial_lls.regression.applications.gentv.testCompGenTV_bfw",
                function="_worker",
                arguments=bfw_arguments,
                policy=policy,
                destination=workdir,
                mode="genTV",
                index=len(items),
                dependencies=dependencies,
                detection_is_failure=False,
            )
        )


def _runregression_ulmix_case_arguments(
    policy, selection, case_id, pattern_103, pattern_107, pattern
):
    """Build the existing mixed-uplink request keywords for one case."""
    arguments = {
        "compTvMode": "genTV",
        "subSetMod": (0, 1),
        "relNum": 10000,
        "workers": 1,
        "output_root": Path("."),
        "_device": policy.device,
        "_fidelity": policy.fidelity,
        "_precision": policy.precision,
        "_noise_backend": policy.noise_backend,
        "_torch_threads": policy.torch_threads,
        "_perf_pattern": None
        if selection == "compact"
        else 103
        if case_id in pattern_103
        else 107
        if case_id in pattern_107
        else None,
        "_profile_cases": selection != "compact" and case_id not in pattern,
        "_post_update_carrier_ports_for_high": selection != "compact"
        and case_id not in pattern,
        **(
            {"_selector_context": selection} if selection in {"compact", "full"} else {}
        ),
        "_campaign_worker": True,
        "_emit_summary": False,
    }
    return arguments


def _runregression_dlmix_case_arguments(
    policy, selection, case_id, pattern_103, pattern_107
):
    """Build the existing mixed-downlink request keywords for one case."""
    arguments = {
        "output_root": Path("."),
        "execution_scope": "compact"
        if selection == "compact"
        else "full"
        if selection == "full"
        else "pattern-103"
        if case_id in pattern_103
        else "pattern-107"
        if case_id in pattern_107
        else "direct",
        "rel_num": 10000,
        "vary_prb_num": -1,
        "device": policy.device,
        "fidelity": policy.fidelity,
        "precision": policy.precision,
        "noise_backend": policy.noise_backend,
        "torch_threads": policy.torch_threads,
        "generate_ue_tv": False,
        "enable_ue_rx": False,
        "generate_yaml": False,
        "resolved_selector_context": selection
        if selection in {"full", "compact"}
        else "numeric",
    }
    return arguments


def _missing_runregression_bfw_sources(
    dependency_tv_dir, cases, dependency_tv_ids, resolve_gentv_case, workdir
):
    """Select ordered beamforming dependencies whose required source artifacts are absent."""
    source_ids = (
        ()
        if dependency_tv_dir is not None
        else tuple(
            dict.fromkeys(
                (
                    source
                    for case_id in cases
                    for source in dependency_tv_ids(resolve_gentv_case(case_id))
                    if not any(
                        (workdir / "GPU_test_input").glob(
                            f"{('TVnr_ULMIX_' if source > 21000 else 'TVnr_')}{source:04d}_gNB_FAPI_s*.h5"
                        )
                    )
                )
            )
        )
    )
    return source_ids


def build_runregression_gentv_plan(
    profile: CoverageProfile,
    *,
    selected_channels: tuple[str, ...],
    selected_modes: tuple[str, ...],
    policy: ExecutionPolicy,
    workdir: Path,
    dependency_tv_dir: Path | None,
) -> RunRegressionGentvPlan:
    """Resolve one mode/channel execution unit into a dependency graph."""

    if len(selected_channels) != 1:
        raise ValueError(
            "runRegression GenTV/compliance plans require exactly one channel"
        )
    if len(selected_modes) != 1 or selected_modes[0] not in {
        "gentv",
        "compliance",
    }:
        raise ValueError(
            "runRegression GenTV/compliance plans require exactly one mode"
        )

    run_gentv = "gentv" in selected_modes
    run_compliance = "compliance" in selected_modes
    items: list[CampaignWorkItem[object]] = []

    def add_channel(
        channel: str,
        cases: tuple[int, ...],
        module: str,
        function: str,
        arguments: dict[str, object],
        *,
        destination: Path = workdir,
        kwargs: bool = False,
        detection_is_failure: bool = True,
    ) -> None:
        mode = "genTV" if run_gentv else "testCompliance"
        arguments = {**arguments, "mode": mode}
        for case_id in cases:
            identity = f"{channel}:{case_id}"
            items.append(
                _item(
                    identity=identity,
                    stage=channel,
                    channel=channel,
                    case_id=case_id,
                    module=module,
                    function=function,
                    arguments=arguments,
                    policy=policy,
                    destination=destination,
                    mode=mode,
                    index=len(items),
                    dependencies=(),
                    kwargs=kwargs,
                    detection_is_failure=detection_is_failure,
                )
            )

    common = {
        "device": policy.device,
        "fidelity": policy.fidelity,
        "precision": policy.precision,
        "noise_backend": policy.noise_backend,
        "torch_threads": policy.torch_threads,
        "output_root": workdir,
    }
    compliance_backend = "matlab" if run_compliance else "none"

    if run_gentv and "runsim" in selected_channels:
        _append_runregression_runsim_items(
            profile=profile, policy=policy, workdir=workdir, items=items
        )

    _append_runregression_standalone_items(
        profile=profile,
        selected_channels=selected_channels,
        compliance_backend=compliance_backend,
        common=common,
        add_channel=add_channel,
        workdir=workdir,
    )

    if run_gentv and "ulmix" in selected_channels:
        _append_runregression_ulmix_items(
            profile=profile, policy=policy, items=items, workdir=workdir
        )

    if run_gentv and "dlmix" in selected_channels:
        _append_runregression_dlmix_items(
            profile=profile, policy=policy, items=items, workdir=workdir
        )

    if run_gentv and "bfw" in selected_channels:
        _append_runregression_bfw_items(
            profile=profile,
            dependency_tv_dir=dependency_tv_dir,
            policy=policy,
            items=items,
            workdir=workdir,
        )

    if not items:
        raise ValueError("GenTV/compliance campaign selection is empty")
    return RunRegressionGentvPlan(
        CampaignPlan(
            f"runregression-level-{profile.level}-{selected_modes[0]}-"
            f"{selected_channels[0]}",
            tuple(items),
            FailureMode.FAIL_FAST_CAMPAIGN,
        ),
        selected_channels,
        selected_modes,
    )


def _print_runregression_work_output(visible) -> None:
    """Print accepted worker output with its existing newline policy."""
    for value in visible:
        if value.output:
            print(value.output, end="" if value.output.endswith("\n") else "\n")


def _append_runregression_runsim_summary(
    visible, wall_span, summaries, channel, failure_details, failure_scope
) -> None:
    """Summarize RunSim generator failures, observations, and wall timing."""
    from .runsim_campaign import runsim_completion

    completions = tuple(
        (
            runsim_completion(value.observations)
            for value in visible
            if value.observations
        )
    )
    failures = sum((value.status != "PASS" for value in visible))
    errors = sum((value.errors for value in completions))
    (elapsed, timing_details) = wall_span(visible)
    summaries.append(
        GentvStageSummary(
            channel=channel,
            mode="gentv",
            status="FAIL" if failures or errors else "PASS",
            elapsed_seconds=elapsed,
            details=f"generators={len(visible)} failures={max(failures, errors)} {timing_details}"
            + (
                f" errors=[{failure_details(failure_scope)}]"
                if failure_details(failure_scope)
                else ""
            ),
        )
    )


def _runregression_completion_metrics(visible):
    """Combine available GenTV receipts in their original work order."""
    completions = tuple(
        (
            gentv_completion(value.observations)
            for value in visible
            if value.observations
        )
    )
    metrics = None
    for completion in completions:
        if not isinstance(completion, GentvCompletion):
            continue
        metrics = (
            completion.metrics
            if metrics is None
            else metrics.combine(completion.metrics)
        )
    return metrics


def _append_runregression_missing_metric_summaries(
    plan,
    failure_details,
    failure_scope,
    visible,
    failed_execution,
    timing_details,
    summaries,
    channel,
    elapsed,
) -> None:
    """Report execution failures when no completed GenTV metrics are available."""
    errors = failure_details(failure_scope)
    details = (
        f"cases={len(visible)} execution_failures={failed_execution} {timing_details}"
        + (f" errors=[{errors}]" if errors else "")
    )
    for mode in plan.requested_modes:
        summaries.append(
            GentvStageSummary(
                channel=channel,
                mode=mode,
                status="FAIL",
                elapsed_seconds=elapsed,
                details=details,
            )
        )


def _runregression_mode_summary(
    mode,
    failed_execution,
    channel,
    detection_failure_channels,
    metrics,
    timing_details,
    errors,
    elapsed,
) -> None:
    """Report one channel and mode using its existing detection and compliance policy."""
    if mode == "gentv":
        failures = failed_execution
        if channel in detection_failure_channels:
            failures += metrics.detection_failures
        details = f"tvs={metrics.artifact_count('tv')} cuPHY={metrics.artifact_count('cuphy')} FAPI={metrics.artifact_count('fapi')} det_errors={metrics.detection_failures} {timing_details}"
    else:
        failures = metrics.compliance_failures + failed_execution
        if channel in detection_failure_channels:
            failures += metrics.detection_failures
        details = f"checks={metrics.compliance_checks} failures={metrics.compliance_failures} det_errors={metrics.detection_failures} {timing_details}"
    if errors:
        details += f" errors=[{errors}]"
    return GentvStageSummary(
        channel=channel,
        mode=mode,
        status="FAIL" if failures else "PASS",
        elapsed_seconds=elapsed,
        details=details,
    )


def _append_runregression_channel_summaries(
    plan,
    work_values,
    channel,
    wall_span,
    summaries,
    failure_details,
    compliance_channels,
    detection_failure_channels,
) -> None:
    """Project one requested channel while retaining its dependency failure scope."""
    visible = tuple((value for value in work_values if value.stage == channel))
    if not visible:
        return
    failure_scope = visible
    if channel == "bfw":
        # BFW load-only/source dependencies deliberately live in a
        # separate stage.  Prefer their originating failure over the
        # downstream fail-fast cancellations in the channel summary.
        failure_scope += tuple(
            (value for value in work_values if value.stage == "bfw-dependency")
        )
    _print_runregression_work_output(visible)
    if channel == "runsim":
        _append_runregression_runsim_summary(
            visible=visible,
            wall_span=wall_span,
            summaries=summaries,
            channel=channel,
            failure_details=failure_details,
            failure_scope=failure_scope,
        )
        return
    metrics = _runregression_completion_metrics(visible)
    failed_execution = sum((value.status != "PASS" for value in visible))
    (elapsed, timing_details) = wall_span(visible)
    if metrics is None:
        _append_runregression_missing_metric_summaries(
            plan=plan,
            failure_details=failure_details,
            failure_scope=failure_scope,
            visible=visible,
            failed_execution=failed_execution,
            timing_details=timing_details,
            summaries=summaries,
            channel=channel,
            elapsed=elapsed,
        )
        return
    for mode in plan.requested_modes:
        if mode == "compliance" and channel not in compliance_channels:
            continue
        errors = failure_details(failure_scope)
        summaries.append(
            _runregression_mode_summary(
                mode,
                failed_execution,
                channel,
                detection_failure_channels,
                metrics,
                timing_details,
                errors,
                elapsed,
            )
        )


def project_runregression_gentv(
    plan: RunRegressionGentvPlan,
    outcome: object,
) -> tuple[GentvStageSummary, ...]:
    """Project deterministic rows and separate GenTV/compliance summaries."""

    summaries: list[GentvStageSummary] = []
    compliance_channels = frozenset(
        {
            "ssb",
            "pdcch",
            "pdsch",
            "csirs",
            "prach",
            "pucch",
            "pusch",
            "srs",
        }
    )
    detection_failure_channels = frozenset(
        {
            "ssb",
            "pdcch",
            "pdsch",
            "csirs",
            "prach",
            "pucch",
            "srs",
        }
    )
    work_values = tuple(outcome.work)

    def wall_span(values: tuple[object, ...]) -> tuple[float, str]:
        span = summarize_work_timing(values)
        if span.item_count:
            return span.wall_seconds, (
                f"wall_items={span.item_count} "
                f"numerical_max={span.max_item_numerical_seconds:.3f}s "
                f"block3_tail={span.observation_tail_seconds:.3f}s"
            )
        elapsed = max(
            (float(getattr(value, "runtime_seconds", 0.0)) for value in values),
            default=0.0,
        )
        return elapsed, "timing=fallback-max-item"

    def failure_details(values: tuple[object, ...]) -> str:
        errors = tuple(
            sorted(
                (
                    f"{value.identity}: {value.error}"
                    for value in values
                    if value.status != "PASS" and value.error
                ),
                key=lambda value: "fail-fast policy" in value,
            )
        )
        return "; ".join(errors[:3])

    for channel in plan.requested_channels:
        _append_runregression_channel_summaries(
            plan=plan,
            work_values=work_values,
            channel=channel,
            wall_span=wall_span,
            summaries=summaries,
            failure_details=failure_details,
            compliance_channels=compliance_channels,
            detection_failure_channels=detection_failure_channels,
        )
    mode_order = {value: index for index, value in enumerate(plan.requested_modes)}
    channel_order = {
        value: index for index, value in enumerate(plan.requested_channels)
    }
    return tuple(
        sorted(
            summaries,
            key=lambda value: (
                mode_order.get(value.mode, len(mode_order)),
                channel_order.get(value.channel, len(channel_order)),
            ),
        )
    )


__all__ = [
    "GentvStageSummary",
    "RunRegressionGentvPlan",
    "build_runregression_gentv_plan",
    "project_runregression_gentv",
]

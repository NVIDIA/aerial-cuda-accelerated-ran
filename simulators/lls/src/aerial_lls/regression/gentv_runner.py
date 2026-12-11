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

"""Common GenTV/compliance family contracts and deterministic campaign runner."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from time import perf_counter
from typing import (
    Any,
    Callable,
    Generic,
    Iterable,
    Mapping,
    Protocol,
    TypeVar,
    runtime_checkable,
)

from aerial_lls.runtime import (
    ArtifactInventory,
    CapturedArtifact,
    ExecutionPolicy,
    FilesystemArtifactSink,
    ObservationKind,
)
from aerial_lls.runtime.gentv import (
    GentvAcceptedCase,
    GentvCaseOutcome,
    GentvLifecycleObserver,
    GentvObservationPipeline,
    aggregate_gentv_counts,
)
from aerial_lls.runtime.test_configuration import ObservationSpec, ResolvedTestCase

from .parallel_cases import replay_output, run_case_calls, validate_workers
from .testcases import TestFamilySpec

RowT = TypeVar("RowT")
ConfigT = TypeVar("ConfigT")
ExecutionT = TypeVar("ExecutionT")
AcceptedT = TypeVar("AcceptedT")
ResultT = TypeVar("ResultT")


def _append_channel_case_selector(part: str, cases: list[int]) -> None:
    """Append one numeric case selector using the existing range and error rules."""
    if ":" in part:
        values = part.split(":")
        if len(values) not in (2, 3):
            raise ValueError("caseSet is not supported")
        start = int(values[0])
        step = 1 if len(values) == 2 else int(values[1])
        stop = int(values[-1])
        if step == 0 or (stop - start) * step < 0:
            raise ValueError("caseSet is not supported")
        cases.extend(range(start, stop + (1 if step > 0 else -1), step))
    elif "-" in part:
        (start, stop) = map(int, part.split("-", 1))
        if stop < start:
            raise ValueError("caseSet is not supported")
        cases.extend(range(start, stop + 1))
    else:
        cases.append(int(part))


def _parse_channel_case_tokens(
    tokens: list[str],
    available_case_ids: Callable[[], Iterable[int]],
    append_selector: Callable[[str, list[int]], None],
) -> list[int]:
    if (
        not tokens
        or tokens == ["full"]
        or tokens == ["compact"]
        or tokens == ["selected"]
    ):
        return list(available_case_ids())
    cases: list[int] = []
    for token in tokens:
        for part in token.split(","):
            part = part.strip()
            if not part:
                continue
            append_selector(part, cases)
    if not cases or len(cases) != len(set(cases)):
        raise ValueError("case specification must contain unique IDs")
    return cases


def _normalize_channel_case_selection(
    case_set: object, parse_cases: Callable[[list[str]], list[int]]
) -> tuple[list[int], str]:
    if isinstance(case_set, int):
        return [case_set], str(case_set)
    if isinstance(case_set, str):
        return parse_cases(case_set.replace(",", " ").split()), case_set
    values = [int(value) for value in case_set]  # type: ignore[union-attr]
    return parse_cases([str(value) for value in values]), " ".join(map(str, values))


class GentvCampaignMode(StrEnum):
    GENTV = "genTV"
    COMPLIANCE = "testCompliance"
    BOTH = "both"

    @property
    def generate_tv(self) -> bool:
        return self in (GentvCampaignMode.GENTV, GentvCampaignMode.BOTH)

    @property
    def test_compliance(self) -> bool:
        return self in (GentvCampaignMode.COMPLIANCE, GentvCampaignMode.BOTH)


@runtime_checkable
class GentvArtifactRecipe(Protocol[ConfigT, ExecutionT, AcceptedT]):
    """Declare, snapshot, and render a TV without numerical re-entry."""

    def declare(
        self,
        resolved: ResolvedTestCase[ConfigT],
        accepted_summary: object,
        output_root: Path,
    ) -> ArtifactInventory: ...

    def snapshot(
        self,
        resolved: ResolvedTestCase[ConfigT],
        execution: ExecutionT,
        accepted: AcceptedT,
    ) -> object: ...

    def render(
        self,
        snapshot: object,
        inventory: ArtifactInventory,
    ) -> tuple[CapturedArtifact, ...]: ...


@runtime_checkable
class CompliancePolicy(Protocol[ConfigT, AcceptedT]):
    """Judgment-only policy; it cannot select or resolve a testcase."""

    def evaluate(
        self,
        resolved: ResolvedTestCase[ConfigT],
        accepted: AcceptedT,
    ) -> object: ...


@dataclass(frozen=True, slots=True)
class GentvFamilySpec(Generic[RowT, ConfigT, ExecutionT, AcceptedT]):
    """Lifecycle composition for one GenTV/compliance family."""

    base: TestFamilySpec[RowT, ConfigT]
    executor: Callable[[ResolvedTestCase[ConfigT]], ExecutionT]
    accepted: Callable[[ExecutionT], AcceptedT]
    artifacts: GentvArtifactRecipe[ConfigT, ExecutionT, AcceptedT] | None = None
    compliance: CompliancePolicy[ConfigT, AcceptedT] | None = None


@dataclass(frozen=True, slots=True)
class GentvResolvedExecution(Generic[ConfigT, ExecutionT, AcceptedT]):
    """Identity proof passed unchanged to every post-acceptance consumer."""

    resolved: ResolvedTestCase[ConfigT]
    execution: ExecutionT
    accepted: AcceptedT
    artifacts: tuple[CapturedArtifact, ...] = ()
    compliance: object | None = None


@dataclass(frozen=True, slots=True)
class GentvDispatchOutcome(Generic[ResultT]):
    """Ordered worker results plus captured output replayed by the caller."""

    selected_case_ids: tuple[int, ...]
    case_results: tuple[ResultT, ...]


@dataclass(frozen=True, slots=True)
class GentvObservationSubmission(Generic[ExecutionT]):
    """One lazy-campaign product ready to cross from Block 2 to Block 3."""

    accepted_case: GentvAcceptedCase[ExecutionT]
    observers: tuple[GentvLifecycleObserver, ...]
    host_snapshot_factory: Callable[[object], object]


def _prepare_gentv_observation_request(
    worker_arguments: Mapping[str, object], workers: int
) -> tuple[dict[str, object], str | None, str | None, str, ObservationSpec]:
    """Normalize artifact destinations, capture mode, and observation settings."""
    arguments = dict(worker_arguments)
    destination_root = Path(arguments.get("output_root", Path.cwd()))
    output_argument = "output_root" if "output_root" in arguments else None
    if output_argument is not None:
        arguments.pop(output_argument)
    capture_mode_argument = "mode" if "mode" in arguments else None
    mode = str(arguments.pop("mode", "genTV"))
    kinds = [ObservationKind.LOG]
    if mode in {"genTV", "both"}:
        kinds.append(ObservationKind.TEST_VECTOR)
    if mode in {"testCompliance", "both"}:
        kinds.append(ObservationKind.COMPLIANCE)
    observation = ObservationSpec(
        kinds=tuple(kinds),
        output_root=destination_root,
        host_materialize=True,
        queue_capacity=max(2, 2 * workers),
        destinations_managed_by_consumers=True,
    )
    return (arguments, output_argument, capture_mode_argument, mode, observation)


def _replay_gentv_campaign_outcome(
    selected_case_ids: tuple[int, ...],
    outcome: Any,
    gentv_completion: Callable[[tuple[tuple[str, object], ...]], Any],
) -> GentvDispatchOutcome[Any]:
    """Replay worker output and project completed campaign counts in order."""
    results: list[tuple[int, ...]] = []
    for work in outcome.work:
        replay_output(work.output)
        if work.status != "PASS":
            raise RuntimeError(
                f"GenTV work {work.identity} failed: {work.error or work.status}"
            )
        completion = gentv_completion(work.observations)
        metrics = completion.metrics
        value = (
            metrics.mixed_counts()
            if any(
                (
                    name in {"cuphy", "fapi"}
                    for (name, _count) in metrics.artifact_counts
                )
            )
            else metrics.standard_counts()
        )
        results.append(value)
    return GentvDispatchOutcome(selected_case_ids, tuple(results))


def _build_gentv_compatibility_case_calls(
    selected_case_ids: tuple[int, ...],
    worker_module: str,
    worker_function: str,
    worker_arguments_as_kwargs: bool,
    worker_arguments: Mapping[str, object],
) -> list[tuple[str, str, tuple[object, ...], dict[str, object]]]:
    """Build compatibility worker calls without changing argument-copy order."""
    calls = [
        (
            worker_module,
            worker_function,
            (case_id,)
            if worker_arguments_as_kwargs
            else (case_id, dict(worker_arguments)),
            dict(worker_arguments) if worker_arguments_as_kwargs else {},
        )
        for case_id in selected_case_ids
    ]
    return calls


class GentvCampaignRunner:
    """One selection, dispatch, execution, and ordered-consumer authority."""

    @staticmethod
    def select_numeric_cases(
        available: tuple[int, ...],
        requested: tuple[int, ...],
        subset: tuple[int, int] = (0, 1),
    ) -> tuple[int, ...]:
        remainder, modulus = map(int, subset)
        if modulus == 0:
            raise ValueError("case subset modulus cannot be zero")
        configured = set(available)
        unsupported = tuple(sorted(set(requested) - configured))
        if unsupported:
            raise ValueError(f"test cases are not configured: {unsupported}")
        selected = set(requested)
        return tuple(
            case_id
            for case_id in available
            if case_id in selected and case_id % modulus == remainder
        )

    def execute_case(
        self,
        family: GentvFamilySpec[RowT, ConfigT, ExecutionT, AcceptedT],
        authored_key: str | int,
        *,
        mode: GentvCampaignMode | str,
        output_root: Path,
        accepted_summary: Callable[[AcceptedT], object] = lambda _value: None,
        sink: FilesystemArtifactSink | None = None,
    ) -> GentvResolvedExecution[ConfigT, ExecutionT, AcceptedT]:
        """Resolve and numerically execute once; mode only selects consumers."""

        selected_mode = GentvCampaignMode(mode)
        resolved = family.base.resolve(authored_key)
        execution = family.executor(resolved)
        accepted = family.accepted(execution)
        artifacts: tuple[CapturedArtifact, ...] = ()
        if selected_mode.generate_tv:
            if family.artifacts is None:
                raise ValueError("GenTV mode requires an artifact recipe")
            inventory = family.artifacts.declare(
                resolved, accepted_summary(accepted), output_root
            )
            snapshot = family.artifacts.snapshot(resolved, execution, accepted)
            artifacts = family.artifacts.render(snapshot, inventory)
            inventory.validate(artifacts)
            if sink is not None:
                from aerial_lls.runtime import GentvArtifactProjection

                sink.emit(
                    GentvArtifactProjection(resolved.provenance, inventory, artifacts)
                )
        compliance = None
        if selected_mode.test_compliance:
            if family.compliance is None:
                raise ValueError("compliance mode requires a compliance policy")
            compliance = family.compliance.evaluate(resolved, accepted)
        return GentvResolvedExecution(
            resolved=resolved,
            execution=execution,
            accepted=accepted,
            artifacts=artifacts,
            compliance=compliance,
        )

    def dispatch_numeric_cases(
        self,
        selected_case_ids: tuple[int, ...],
        *,
        workers: int,
        native_threads: int,
        local_runner: Callable[[int], ResultT],
        worker_module: str,
        worker_function: str,
        worker_arguments: Mapping[str, object],
        chunksize: int = 1,
        case_call_dispatcher: Callable[..., object] | None = None,
        force_dispatch: bool = False,
        worker_arguments_as_kwargs: bool = False,
        detection_is_failure: bool = True,
    ) -> GentvDispatchOutcome[ResultT]:
        """Centralize deterministic one-/multi-worker dispatch and replay."""
        validate_workers(workers)
        # An explicitly injected dispatcher is a compatibility/testing seam.
        # Production requests resolve into the common immutable campaign.
        if case_call_dispatcher is None:
            from aerial_lls.regression.campaign import (
                AcceptanceSpec,
                CampaignKind,
                CampaignPlan,
                CampaignScheduler,
                CampaignWorkItem,
                CaptureSpec,
                FailureMode,
            )
            from aerial_lls.regression.gentv_campaign import (
                GENTV_ADAPTERS,
                GentvCaseRequest,
                gentv_completion,
                gentv_observers,
            )

            (arguments, output_argument, capture_mode_argument, mode, observation) = (
                _prepare_gentv_observation_request(worker_arguments, workers)
            )

            def policy_value(name: str, default: object) -> object:
                return arguments.get(name, arguments.get(f"_{name}", default))

            policy = ExecutionPolicy(
                device=str(policy_value("device", "cuda:0")),
                fidelity=str(policy_value("fidelity", "exact")),
                precision=str(policy_value("precision", "fp64")),
                noise_backend=str(policy_value("noise_backend", "threefry")),
                torch_threads=int(policy_value("torch_threads", native_threads)),
            )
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
                if argument_name not in arguments:
                    continue
                arguments.pop(argument_name)
                policy_bindings.append((argument_name, argument_name.lstrip("_")))
            items = tuple(
                (
                    CampaignWorkItem(
                        identity=f"gentv:{worker_module}:{case_id}",
                        stage=worker_module.rsplit(".", 1)[-1],
                        channel=worker_module.rsplit("_", 1)[-1],
                        kind=CampaignKind.COMPLIANCE
                        if mode == "testCompliance"
                        else CampaignKind.GENTV,
                        resolved=GentvCaseRequest(
                            module=worker_module,
                            function=worker_function,
                            args=(case_id,),
                            kwargs=tuple(arguments.items())
                            if worker_arguments_as_kwargs
                            else (),
                            mapping_argument=None
                            if worker_arguments_as_kwargs
                            else tuple(arguments.items()),
                            relative_output_argument=output_argument,
                            execution_policy_bindings=tuple(policy_bindings),
                            capture_mode_argument=capture_mode_argument,
                        ),
                        execution_policy=policy,
                        observation=observation,
                        sweep=None,
                        capture=CaptureSpec(
                            artifact_requests=mode in {"genTV", "both"},
                            waveform_for_compliance=mode in {"testCompliance", "both"},
                        ),
                        acceptance=AcceptanceSpec(
                            metric="detection failure"
                            if detection_is_failure
                            else None,
                            threshold=0.0 if detection_is_failure else None,
                            detection_is_failure=detection_is_failure,
                            bypass_reason=None
                            if detection_is_failure
                            else "compatibility command treats detection as diagnostic",
                        ),
                        dependencies=(),
                        affinity_key=f"{worker_module}:{case_id}",
                        resource_class="mmimo"
                        if int(case_id) in range(9000, 10000)
                        else worker_module.rsplit("_", 1)[-1],
                        presentation_index=index,
                        adapter=GENTV_ADAPTERS[worker_module.rsplit("_", 1)[-1]],
                        observers=gentv_observers(mode),
                    )
                    for (index, case_id) in enumerate(selected_case_ids)
                )
            )
            campaign = CampaignPlan(
                f"gentv:{worker_module}", items, FailureMode.COLLECT_ALL
            )
            outcome = CampaignScheduler(workers, native_threads=native_threads).run(
                campaign
            )
            return _replay_gentv_campaign_outcome(
                selected_case_ids, outcome, gentv_completion
            )
        results: list[ResultT] = []
        if force_dispatch or (workers > 1 and len(selected_case_ids) > 1):
            calls = _build_gentv_compatibility_case_calls(
                selected_case_ids=selected_case_ids,
                worker_module=worker_module,
                worker_function=worker_function,
                worker_arguments_as_kwargs=worker_arguments_as_kwargs,
                worker_arguments=worker_arguments,
            )
            dispatcher = case_call_dispatcher or run_case_calls
            if case_call_dispatcher is None:
                outcomes = dispatcher(
                    calls, workers, native_threads=native_threads, chunksize=chunksize
                )
            else:
                outcomes = dispatcher(calls, workers)
            for result, output in outcomes:
                replay_output(output)
                results.append(result)
        else:
            results.extend((local_runner(case_id) for case_id in selected_case_ids))
        return GentvDispatchOutcome(selected_case_ids, tuple(results))

    def execute_numeric_campaign(
        self,
        args: Any,
        *,
        available: tuple[int, ...],
        worker_module: str,
        run_case: Callable[[int, Any], tuple[int, int, int, int]],
        header: Callable[[], None],
        separator: str,
        emit_report: bool = True,
    ) -> tuple[int, int, int, int]:
        """Select, dispatch and report a numeric family using its own case callback."""
        cases = self.select_numeric_cases(
            available, tuple(args.caseSet), tuple(args.subset)
        )
        started = perf_counter()
        if emit_report:
            header()
        values = vars(args).copy()
        values.update(caseSet=[], caseSetLabel="", subset=[0, 1], workers=1)
        dispatch = self.dispatch_numeric_cases(
            cases,
            workers=args.workers,
            native_threads=args.torch_threads,
            local_runner=lambda case: run_case(case, args),
            worker_module=worker_module,
            worker_function="_worker_case",
            worker_arguments=values,
        )
        result = aggregate_gentv_counts(
            tuple(tuple(map(int, outcome)) for outcome in dispatch.case_results)
        )
        if emit_report:
            print(separator)
            print(
                f"Total Compliance TC = {result[0]}, "
                f"PASS = {result[0] - result[1]}, FAIL = {result[1]}, "
                f"Total TV generated = {result[2]}\n"
            )
            print(f"Elapsed time is {perf_counter() - started:.6f} seconds.")
        return result  # type: ignore[return-value]

    def observe_cases(
        self,
        submissions: Iterable[GentvObservationSubmission[ExecutionT]],
        *,
        observation: ObservationSpec,
        telemetry=None,
    ) -> tuple[GentvCaseOutcome[ExecutionT], ...]:
        """Own one Block-3 pipeline and defer acknowledgements to campaign end.

        ``submissions`` may be a generator that performs the next numerical
        case before yielding.  Each accepted result is stabilized and queued;
        observer work for earlier cases then overlaps later production.
        """

        receipts = []
        with GentvObservationPipeline(observation, telemetry=telemetry) as pipeline:
            for submission in submissions:
                receipts.append(
                    pipeline.submit(
                        submission.accepted_case,
                        submission.observers,
                        host_snapshot_factory=(submission.host_snapshot_factory),
                    )
                )
            return tuple(receipt.result() for receipt in receipts)


__all__ = [
    "CompliancePolicy",
    "GentvArtifactRecipe",
    "GentvCampaignMode",
    "GentvCampaignRunner",
    "GentvDispatchOutcome",
    "GentvFamilySpec",
    "GentvObservationSubmission",
    "GentvResolvedExecution",
]

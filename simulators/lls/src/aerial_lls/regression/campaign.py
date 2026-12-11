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

"""Immutable campaign contracts and the common regression scheduler.

The command layer resolves every supported regression workflow into these
contracts.  Numerical adapters run in persistent GPU workers; accepted host
results then cross one campaign-owned observation pipeline before ordered
report projection.
"""

from __future__ import annotations

import importlib
import io
import multiprocessing
import time
import traceback
from collections.abc import Callable, Iterable
from collections.abc import Mapping as Mapping
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Generic, Protocol, TypeVar, runtime_checkable

from aerial_lls.runtime import (
    AcceptedResultPipeline,
    CallableObservationConsumer,
    ExecutionPolicy,
    ObservationKind,
    ObservationSpec,
    host_snapshot_graph,
)

from .parallel_cases import (
    iter_indexed_case_calls,
    persistent_case_pool,
    validate_workers,
    worker_device,
)

ResolvedT = TypeVar("ResolvedT")


class CampaignKind(StrEnum):
    GENTV = "gentv"
    COMPLIANCE = "compliance"
    PERFORMANCE = "performance"
    GENERATOR = "generator"


class StateEvolution(StrEnum):
    CONTINUOUS = "continuous"
    LEGACY_SLOT_RESET = "legacy-slot-reset"


class FailureMode(StrEnum):
    FAIL_FAST_CAMPAIGN = "fail-fast-campaign"
    FAIL_FAST_STAGE = "fail-fast-stage"
    COLLECT_ALL = "collect-all"


@dataclass(frozen=True, slots=True)
class SweepSpec:
    axis: str
    points: tuple[float, ...]
    frames: int
    plan_lifetime: str
    state_evolution: StateEvolution

    def __post_init__(self) -> None:
        if not self.axis or not self.points:
            raise ValueError("campaign sweep requires an axis and points")
        if self.frames < 1:
            raise ValueError("campaign sweep frames must be positive")
        if not self.plan_lifetime:
            raise ValueError("campaign sweep plan lifetime must not be empty")


@dataclass(frozen=True, slots=True)
class CaptureSpec:
    artifact_requests: bool = False
    waveform_for_compliance: bool = False
    performance_counters: tuple[str, ...] = ()
    diagnostics: bool = False

    def __post_init__(self) -> None:
        if len(self.performance_counters) != len(set(self.performance_counters)):
            raise ValueError("capture counters must be unique")


@dataclass(frozen=True, slots=True)
class AcceptanceSpec:
    metric: str | None = None
    threshold: float | None = None
    strict: bool = False
    detection_is_failure: bool = True
    bypass_reason: str | None = None

    def __post_init__(self) -> None:
        if (self.metric is None) != (self.threshold is None):
            raise ValueError("acceptance metric and threshold must be paired")
        if self.bypass_reason is not None and not self.bypass_reason:
            raise ValueError("acceptance bypass reason must not be empty")

    def accepts(self, measured: float | None) -> bool:
        if self.bypass_reason is not None:
            return True
        if self.threshold is None:
            return True
        if measured is None:
            raise ValueError(f"acceptance metric {self.metric!r} has no measured value")
        return measured < self.threshold if self.strict else measured <= self.threshold


@dataclass(frozen=True, slots=True)
class CampaignAdapterRef:
    """Pickle-stable reference to a registered Block-2 numerical adapter."""

    name: str
    module: str
    function: str

    def __post_init__(self) -> None:
        if not self.name or not self.module or not self.function:
            raise ValueError("campaign adapter reference fields must not be empty")


@dataclass(frozen=True, slots=True)
class CampaignObserverRef:
    """Pickle-stable reference to one Block-3 consumer projection."""

    name: str
    kind: ObservationKind
    module: str
    function: str

    def __post_init__(self) -> None:
        if not self.name or not self.module or not self.function:
            raise ValueError("campaign observer reference fields must not be empty")


@dataclass(frozen=True, slots=True)
class CampaignRngStart:
    """Explicit MATLAB-compatible RNG state at a campaign transaction boundary."""

    seed: int = 0
    generator: str = "twister"
    offset: int = 0

    def __post_init__(self) -> None:
        if self.generator not in {"twister", "threefry"}:
            raise ValueError("campaign RNG generator must be twister or threefry")
        if self.offset < 0:
            raise ValueError("campaign RNG offset must be non-negative")


@dataclass(frozen=True, slots=True)
class GeneratorRequest:
    """A configuration/fixture producer represented inside the campaign DAG.

    The enclosing work item declares whether the producer is CPU-only or a
    composite GPU workload; the request itself owns only immutable call and
    compatibility-RNG inputs.
    """

    module: str
    function: str
    args: tuple[object, ...] = ()
    kwargs: tuple[tuple[str, object], ...] = ()
    rng_start: CampaignRngStart | None = None

    def __post_init__(self) -> None:
        if not self.module or not self.function:
            raise ValueError("generator request requires module and function")
        names = tuple(name for name, _value in self.kwargs)
        if len(names) != len(set(names)):
            raise ValueError("generator keyword names must be unique")
        object.__setattr__(
            self,
            "args",
            tuple(host_snapshot_graph(value) for value in self.args),
        )
        object.__setattr__(
            self,
            "kwargs",
            tuple((name, host_snapshot_graph(value)) for name, value in self.kwargs),
        )


@dataclass(frozen=True, slots=True)
class CampaignWorkItem(Generic[ResolvedT]):
    identity: str
    stage: str
    channel: str | None
    kind: CampaignKind
    resolved: ResolvedT
    execution_policy: ExecutionPolicy
    observation: ObservationSpec
    sweep: SweepSpec | None
    capture: CaptureSpec
    acceptance: AcceptanceSpec
    dependencies: tuple[str, ...]
    affinity_key: str
    resource_class: str
    presentation_index: int
    adapter: CampaignAdapterRef
    observers: tuple[CampaignObserverRef, ...] = ()

    def __post_init__(self) -> None:
        if not self.identity or not self.stage:
            raise ValueError("campaign work identity and stage must not be empty")
        if not self.affinity_key or not self.resource_class:
            raise ValueError("campaign affinity/resource class must not be empty")
        if self.presentation_index < 0:
            raise ValueError("campaign presentation index must be non-negative")
        if len(self.dependencies) != len(set(self.dependencies)):
            raise ValueError("campaign dependencies must be unique")
        if self.identity in self.dependencies:
            raise ValueError("campaign work cannot depend on itself")
        observer_names = tuple(value.name for value in self.observers)
        if len(observer_names) != len(set(observer_names)):
            raise ValueError("campaign observer names must be unique per item")
        unavailable = tuple(
            value.name
            for value in self.observers
            if value.kind not in self.observation.kinds
        )
        if unavailable:
            raise ValueError(
                f"observer {unavailable[0]!r} is not selected by ObservationSpec"
            )


@dataclass(frozen=True, slots=True)
class CampaignPlan:
    identity: str
    items: tuple[CampaignWorkItem[object], ...]
    failure_mode: FailureMode = FailureMode.FAIL_FAST_CAMPAIGN

    def __post_init__(self) -> None:
        if not self.identity or not self.items:
            raise ValueError("campaign plan requires identity and work items")
        identities = tuple(value.identity for value in self.items)
        if len(identities) != len(set(identities)):
            raise ValueError("campaign work identities must be unique")
        indexes = tuple(value.presentation_index for value in self.items)
        if len(indexes) != len(set(indexes)):
            raise ValueError("campaign presentation indexes must be unique")
        known = set(identities)
        for item in self.items:
            unknown = tuple(value for value in item.dependencies if value not in known)
            if unknown:
                raise ValueError(
                    f"campaign work {item.identity!r} has unknown dependency "
                    f"{unknown[0]!r}"
                )
        self._validate_acyclic()

    def _validate_acyclic(self) -> None:
        dependencies = {value.identity: set(value.dependencies) for value in self.items}
        remaining = set(dependencies)
        while remaining:
            ready = {
                identity
                for identity in remaining
                if not (dependencies[identity] & remaining)
            }
            if not ready:
                raise ValueError("campaign dependency graph contains a cycle")
            remaining.difference_update(ready)

    @property
    def presentation_order(self) -> tuple[CampaignWorkItem[object], ...]:
        return tuple(sorted(self.items, key=lambda value: value.presentation_index))


@dataclass(frozen=True, slots=True)
class NumericalOutcome:
    """Channel-neutral value returned by a registered numerical adapter."""

    value: object
    measured_value: float | None = None
    diagnostics: object | None = None


@dataclass(frozen=True, slots=True)
class _PrecompletedObservation:
    """Picklable outcome from a worker-local logical Block-3 observer."""

    value: object | None = None
    error_type: str | None = None
    error_message: str | None = None
    traceback_text: str | None = None

    @property
    def succeeded(self) -> bool:
        return self.error_type is None


class _PrecompletedObserverError(RuntimeError):
    """Re-publish a worker-local observer failure through the parent receipt."""


@dataclass(frozen=True, slots=True)
class CampaignExecution:
    identity: str
    outcome: NumericalOutcome | None
    runtime_seconds: float
    error_type: str | None = None
    error_message: str | None = None
    traceback_text: str | None = None
    started_at_seconds: float = 0.0
    completed_at_seconds: float = 0.0
    precompleted_observations: tuple[tuple[str, _PrecompletedObservation], ...] = ()

    @property
    def succeeded(self) -> bool:
        return self.error_type is None


@dataclass(frozen=True, slots=True)
class WorkOutcome:
    identity: str
    stage: str
    channel: str | None
    status: str
    value: object | None
    observations: tuple[tuple[str, object], ...]
    runtime_seconds: float
    diagnostics: object | None = None
    error: str | None = None
    output: str = ""
    timing: "WorkTiming | None" = None


@dataclass(frozen=True, slots=True)
class WorkTiming:
    """Scheduler-owned timestamps relative to the campaign start."""

    submitted_at_seconds: float
    execution_started_at_seconds: float
    execution_completed_at_seconds: float
    result_received_at_seconds: float
    observation_completed_at_seconds: float

    def __post_init__(self) -> None:
        values = (
            self.submitted_at_seconds,
            self.execution_started_at_seconds,
            self.execution_completed_at_seconds,
            self.result_received_at_seconds,
            self.observation_completed_at_seconds,
        )
        if any(value < 0.0 for value in values):
            raise ValueError("campaign timing offsets must be non-negative")
        if self.execution_started_at_seconds < self.submitted_at_seconds:
            raise ValueError("campaign execution cannot start before submission")
        if self.execution_completed_at_seconds < self.execution_started_at_seconds:
            raise ValueError("campaign execution cannot finish before it starts")
        if self.result_received_at_seconds < self.execution_completed_at_seconds:
            raise ValueError("campaign result cannot arrive before execution finishes")
        if self.observation_completed_at_seconds < self.result_received_at_seconds:
            raise ValueError("campaign observation cannot finish before execution")

    @property
    def queue_seconds(self) -> float:
        return self.execution_started_at_seconds - self.submitted_at_seconds

    @property
    def numerical_seconds(self) -> float:
        return self.execution_completed_at_seconds - self.execution_started_at_seconds

    @property
    def observation_seconds(self) -> float:
        return self.observation_completed_at_seconds - self.result_received_at_seconds

    @property
    def transport_seconds(self) -> float:
        return self.result_received_at_seconds - self.execution_completed_at_seconds

    @property
    def wall_seconds(self) -> float:
        return self.observation_completed_at_seconds - self.execution_started_at_seconds


@dataclass(frozen=True, slots=True)
class TimingSpan:
    """One non-additive end-to-end span over campaign work items."""

    item_count: int
    wall_seconds: float
    queue_seconds: float
    numerical_window_seconds: float
    observation_tail_seconds: float
    max_item_numerical_seconds: float


def summarize_work_timing(values: Iterable[WorkOutcome]) -> TimingSpan:
    """Summarize actual scheduler spans without summing concurrent work."""

    selected = tuple(
        value for value in values if getattr(value, "timing", None) is not None
    )
    if not selected:
        return TimingSpan(
            item_count=0,
            wall_seconds=0.0,
            queue_seconds=0.0,
            numerical_window_seconds=0.0,
            observation_tail_seconds=0.0,
            max_item_numerical_seconds=0.0,
        )
    timings = tuple(value.timing for value in selected)
    assert all(timing is not None for timing in timings)
    submitted = min(timing.submitted_at_seconds for timing in timings)
    started = min(timing.execution_started_at_seconds for timing in timings)
    numerical_completed = max(
        timing.execution_completed_at_seconds for timing in timings
    )
    completed = max(timing.observation_completed_at_seconds for timing in timings)
    return TimingSpan(
        item_count=len(selected),
        wall_seconds=completed - started,
        queue_seconds=max(0.0, started - submitted),
        numerical_window_seconds=numerical_completed - started,
        observation_tail_seconds=max(0.0, completed - numerical_completed),
        max_item_numerical_seconds=max(value.runtime_seconds for value in selected),
    )


@dataclass(frozen=True, slots=True)
class CampaignOutcome:
    plan_identity: str
    work: tuple[WorkOutcome, ...]
    elapsed_seconds: float

    @property
    def passed(self) -> bool:
        return all(value.status not in {"FAIL", "CANCELLED"} for value in self.work)

    def by_identity(self, identity: str) -> WorkOutcome:
        matches = tuple(value for value in self.work if value.identity == identity)
        if len(matches) != 1:
            raise KeyError(f"campaign outcome {identity!r} is not present exactly once")
        return matches[0]


@runtime_checkable
class CampaignExecutionAdapter(Protocol):
    def __call__(
        self,
        resolved: object,
        execution_policy: ExecutionPolicy,
        sweep: SweepSpec | None,
        capture: CaptureSpec,
    ) -> NumericalOutcome: ...


class CampaignAdapterRegistry:
    """Registration-only selection for heterogeneous numerical adapters."""

    def __init__(self) -> None:
        self._references: dict[str, CampaignAdapterRef] = {}

    def register(self, name: str, module: str, function: str) -> CampaignAdapterRef:
        reference = CampaignAdapterRef(name, module, function)
        existing = self._references.get(name)
        if existing is not None and existing != reference:
            raise ValueError(f"campaign adapter {name!r} is already registered")
        self._references[name] = reference
        return reference

    def reference(self, name: str) -> CampaignAdapterRef:
        try:
            return self._references[name]
        except KeyError as error:
            raise KeyError(f"campaign adapter {name!r} is not registered") from error

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._references))


CAMPAIGN_ADAPTERS = CampaignAdapterRegistry()


def _resolve_callable(module: str, function: str) -> Callable[..., object]:
    callback = getattr(importlib.import_module(module), function)
    if not callable(callback):
        raise TypeError(f"{module}.{function} is not callable")
    return callback


def execute_generator_item(
    resolved: object,
    execution_policy: ExecutionPolicy,
    sweep: SweepSpec | None,
    capture: CaptureSpec,
) -> NumericalOutcome:
    """Execute a declared CPU generator without numerical policy ownership."""

    del execution_policy, sweep, capture
    if not isinstance(resolved, GeneratorRequest):
        raise TypeError("generator adapter requires GeneratorRequest")
    callback = _resolve_callable(resolved.module, resolved.function)
    value = callback(*resolved.args, **dict(resolved.kwargs))
    return NumericalOutcome(value)


GENERATOR_ADAPTER = CAMPAIGN_ADAPTERS.register(
    "generator.call", __name__, "execute_generator_item"
)


def observe_campaign_value(
    item: CampaignWorkItem[object], execution: CampaignExecution
) -> object:
    """Return one accepted value from the common Block-3 boundary."""

    del item
    if not execution.succeeded or execution.outcome is None:
        raise RuntimeError(
            f"campaign execution failed: {execution.error_type}: "
            f"{execution.error_message}"
        )
    return execution.outcome.value


VALUE_OBSERVER = CampaignObserverRef(
    name="campaign-value",
    kind=ObservationKind.LOG,
    module=__name__,
    function="observe_campaign_value",
)


def _execute_campaign_item(
    item: CampaignWorkItem[object],
) -> CampaignExecution:
    """Picklable Block-2 worker entry point with typed failure containment."""

    started = time.perf_counter()
    try:
        adapter = _resolve_callable(item.adapter.module, item.adapter.function)
        assigned_policy = replace(
            item.execution_policy,
            device=worker_device(item.execution_policy.device),
        )
        # A work item is the campaign transaction boundary.  Independent
        # items must not inherit donor-compatible global RNG state from an
        # unrelated case that happened to run earlier on the same persistent
        # worker.  Stateful frames, slots, and SNR points remain grouped
        # inside the item and therefore retain their declared evolution.
        from aerial_lls.interop.matlab.payload import reset_matlab_global_rng

        rng_start = (
            item.resolved.rng_start
            if isinstance(item.resolved, GeneratorRequest)
            else None
        )
        selected_rng = rng_start or CampaignRngStart()
        stream = reset_matlab_global_rng(
            selected_rng.seed, generator=selected_rng.generator
        )
        stream.offset = selected_rng.offset
        runtime_available = True
        if item.resource_class != "cpu":
            import torch

            runtime_available = not (
                torch.device(assigned_policy.device).type == "cuda"
                and not torch.cuda.is_available()
            )
        if item.resource_class == "cpu" or not runtime_available:
            outcome = adapter(item.resolved, assigned_policy, item.sweep, item.capture)
        else:
            from aerial_lls.runtime.numerical_policy import RuntimeConfig

            runtime = RuntimeConfig.create(
                device=assigned_policy.device,
                fidelity=assigned_policy.fidelity,
                precision=assigned_policy.precision,
                noise_backend=assigned_policy.noise_backend,
                torch_threads=assigned_policy.torch_threads,
                require_available=False,
                backend=assigned_policy.optimization_backend,
                graph_scope=assigned_policy.graph_scope,
                graph_warmup=assigned_policy.graph_warmup,
                plan_cache_mib=assigned_policy.plan_cache_mib,
                require_graph=assigned_policy.require_graph,
                report_backend_decisions=(assigned_policy.report_backend_decisions),
            )
            with runtime.activated():
                outcome = adapter(
                    item.resolved, assigned_policy, item.sweep, item.capture
                )
        if not isinstance(outcome, NumericalOutcome):
            raise TypeError(
                f"campaign adapter {item.adapter.name!r} returned "
                f"{type(outcome).__name__}, expected NumericalOutcome"
            )
        completed_at = time.perf_counter()
        execution = CampaignExecution(
            item.identity,
            outcome,
            completed_at - started,
            started_at_seconds=started,
            completed_at_seconds=completed_at,
        )
        if item.kind != CampaignKind.COMPLIANCE:
            return execution

        # Compliance is logically Block 3, but its MATLAB oracle is
        # process-local.  Complete the registered observers after numerical
        # acceptance in the same persistent case worker so independent cases
        # retain bounded worker-level parallelism and avoid transferring a
        # second full waveform to another process.
        observations: list[tuple[str, _PrecompletedObservation]] = []
        for reference in item.observers:
            try:
                value = _consume_observation(item, reference, execution)
            except BaseException as error:
                observations.append(
                    (
                        reference.name,
                        _PrecompletedObservation(
                            error_type=type(error).__name__,
                            error_message=str(error),
                            traceback_text=traceback.format_exc(),
                        ),
                    )
                )
            else:
                observations.append(
                    (
                        reference.name,
                        _PrecompletedObservation(value=value),
                    )
                )
        observed_at = time.perf_counter()
        return replace(
            execution,
            outcome=NumericalOutcome(
                None,
                outcome.measured_value,
                None,
            ),
            runtime_seconds=observed_at - started,
            completed_at_seconds=observed_at,
            precompleted_observations=tuple(observations),
        )
    except BaseException as error:
        completed_at = time.perf_counter()
        return CampaignExecution(
            identity=item.identity,
            outcome=None,
            runtime_seconds=completed_at - started,
            error_type=type(error).__name__,
            error_message=str(error),
            traceback_text=traceback.format_exc(),
            started_at_seconds=started,
            completed_at_seconds=completed_at,
        )


def _execute_cpu_campaign_item(
    item: CampaignWorkItem[object],
) -> tuple[CampaignExecution, str]:
    """Execute a CPU node in the scheduler-owned generator process."""

    stdout = io.StringIO()
    stderr = io.StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        execution = _execute_campaign_item(item)
    return execution, stdout.getvalue() + stderr.getvalue()


def _consume_observation(
    item: CampaignWorkItem[object],
    reference: CampaignObserverRef,
    execution: CampaignExecution,
) -> object:
    callback = _resolve_callable(reference.module, reference.function)
    return callback(item, execution)


class CampaignScheduler:
    """One dependency, process/GPU, observation, and cancellation owner."""

    def __init__(
        self,
        workers: int,
        *,
        native_threads: int = 1,
        progress: Callable[[str, CampaignWorkItem[object]], None] | None = None,
    ) -> None:
        validate_workers(workers)
        if native_threads < 1:
            raise ValueError("campaign native_threads must be positive")
        self.workers = workers
        self.native_threads = native_threads
        self.progress = progress
        self._pool_scope = None
        self._cpu_executor: ProcessPoolExecutor | None = None
        self._entered = False

    def __enter__(self) -> CampaignScheduler:
        if self._entered:
            raise RuntimeError("campaign scheduler is already entered")
        self._pool_scope = persistent_case_pool(
            self.workers, native_threads=self.native_threads
        )
        self._pool_scope.__enter__()
        self._entered = True
        return self

    def __exit__(self, *args: object) -> None:
        assert self._pool_scope is not None
        try:
            if self._cpu_executor is not None:
                self._cpu_executor.shutdown(wait=True)
            self._pool_scope.__exit__(*args)
        finally:
            self._cpu_executor = None
            self._pool_scope = None
            self._entered = False

    def recycle_workers(self) -> None:
        """Start fresh worker processes at an explicit campaign boundary.

        A scheduler may execute several channel plans within one mode so those
        plans can reuse immutable worker resources.  Different modes are
        independent campaigns, however, and must not inherit CUDA graph
        private pools, allocator state, or generator-process state from the
        preceding mode.
        """

        if not self._entered or self._pool_scope is None:
            raise RuntimeError("campaign scheduler is not entered")
        if self._cpu_executor is not None:
            self._cpu_executor.shutdown(wait=True)
            self._cpu_executor = None
        previous_scope = self._pool_scope
        self._pool_scope = None
        previous_scope.__exit__(None, None, None)
        replacement_scope = persistent_case_pool(
            self.workers, native_threads=self.native_threads
        )
        try:
            replacement_scope.__enter__()
        except BaseException:
            self._entered = False
            raise
        self._pool_scope = replacement_scope

    def _submit_cpu(
        self, items: tuple[CampaignWorkItem[object], ...]
    ) -> tuple[tuple[CampaignWorkItem[object], object], ...]:
        if not items:
            return ()
        if self.workers == 1:
            return tuple((item, _execute_cpu_campaign_item(item)) for item in items)
        if self._cpu_executor is None:
            # Generator nodes are serialized to protect legacy authoring code
            # that writes shared catalogs, but run concurrently with the GPU
            # queue.  The campaign scheduler owns both process lifetimes.
            self._cpu_executor = ProcessPoolExecutor(
                max_workers=1,
                mp_context=multiprocessing.get_context("spawn"),
            )
        return tuple(
            (item, self._cpu_executor.submit(_execute_cpu_campaign_item, item))
            for item in items
        )

    def run(self, plan: CampaignPlan) -> CampaignOutcome:
        if not self._entered:
            with self:
                return self.run(plan)
        started = time.perf_counter()
        by_identity = {value.identity: value for value in plan.items}
        pending = set(by_identity)
        completed: dict[str, CampaignExecution] = {}
        captured_output: dict[str, str] = {}
        receipts = {}
        submitted_at: dict[str, float] = {}
        result_received_at: dict[str, float] = {}
        observation_completed_at: dict[str, float] = {}
        observation_accepted: dict[str, bool] = {}
        cancelled: dict[str, str] = {}
        observation = _campaign_observation_spec(plan, self)

        with AcceptedResultPipeline(observation, ()) as pipeline:

            def release_observed_payload(identity: str) -> None:
                """Drop large GenTV tensors once every Block-3 role acknowledged them."""

                return _release_campaign_observed_payload(
                    identity, by_identity, completed
                )

            while pending:
                ordered_ready = _next_campaign_ready_wave(
                    pending=pending,
                    by_identity=by_identity,
                    completed=completed,
                    observation_accepted=observation_accepted,
                    cancelled=cancelled,
                )
                if ordered_ready is None:
                    break
                for item in ordered_ready:
                    submitted_at[item.identity] = time.perf_counter()
                cpu_ready = tuple(
                    item for item in ordered_ready if item.resource_class == "cpu"
                )
                numerical_ready = tuple(
                    item for item in ordered_ready if item.resource_class != "cpu"
                )
                cpu_submissions = self._submit_cpu(cpu_ready)
                calls = tuple(
                    (
                        __name__,
                        "_execute_campaign_item",
                        (item,),
                        {},
                    )
                    for item in numerical_ready
                )
                _mark_campaign_wave_started(self, ordered_ready, pending)
                wave_failed = False

                def accept_execution(
                    item: CampaignWorkItem[object],
                    execution: CampaignExecution,
                    output: str,
                ) -> bool:
                    precompleted = _record_campaign_execution(
                        execution=execution,
                        item=item,
                        output=output,
                        completed=completed,
                        result_received_at=result_received_at,
                        captured_output=captured_output,
                    )

                    def consume_or_reuse(
                        _accepted: object,
                        *,
                        selected_item: CampaignWorkItem[object],
                        selected_reference: CampaignObserverRef,
                        selected_execution: CampaignExecution,
                    ) -> object:
                        return _consume_or_reuse_campaign_observation(
                            selected_reference=selected_reference,
                            selected_item=selected_item,
                            selected_execution=selected_execution,
                            precompleted=precompleted,
                        )

                    consumers = tuple(
                        CallableObservationConsumer(
                            reference.name,
                            reference.kind,
                            lambda accepted, selected_item=item, selected_reference=reference, selected_execution=execution: (
                                consume_or_reuse(
                                    accepted,
                                    selected_item=selected_item,
                                    selected_reference=selected_reference,
                                    selected_execution=selected_execution,
                                )
                            ),
                        )
                        for reference in item.observers
                    )
                    receipt = pipeline.submit_host_snapshot(
                        (execution, output),
                        identity=item.identity,
                        consumers=consumers,
                    )
                    receipts[item.identity] = receipt

                    # A Level-1 wave contains thousands of tensor-bearing
                    # GenTV projections.  The observation receipt is the
                    # lifetime boundary: after artifact/compliance consumers
                    # acknowledge it, retain only scalar acceptance state.
                    # Otherwise torch multiprocessing keeps one shared-memory
                    # mapping per completed case until the entire wave ends.
                    def observation_done(
                        _future: object,
                        identity: str = item.identity,
                    ) -> None:
                        observation_completed_at.setdefault(
                            identity, time.perf_counter()
                        )
                        release_observed_payload(identity)

                    receipt.add_done_callback(observation_done)
                    return _finish_campaign_execution_acceptance(execution, item, self)

                wave_failed = _accept_campaign_wave_results(
                    self=self,
                    calls=calls,
                    numerical_ready=numerical_ready,
                    accept_execution=accept_execution,
                    cpu_submissions=cpu_submissions,
                    wave_failed=wave_failed,
                )
                # Observation is part of the work-item transaction, not a
                # best-effort epilogue.  Resolve the whole wave before making
                # dependency or fail-fast decisions so artifact/compliance
                # failures have exactly the same scheduling semantics as a
                # numerical failure.
                wave_identities = tuple(item.identity for item in ordered_ready)
                wave_failed = _resolve_campaign_wave_observations(
                    wave_identities=wave_identities,
                    receipts=receipts,
                    observation_completed_at=observation_completed_at,
                    release_observed_payload=release_observed_payload,
                    observation_accepted=observation_accepted,
                    wave_failed=wave_failed,
                )
                _cancel_campaign_fail_fast_items(
                    plan=plan,
                    wave_failed=wave_failed,
                    pending=pending,
                    cancelled=cancelled,
                    completed=completed,
                    by_identity=by_identity,
                    observation_accepted=observation_accepted,
                )

            def work_timing(identity: str, execution: CampaignExecution) -> WorkTiming:
                submitted = submitted_at[identity]
                execution_started = max(submitted, execution.started_at_seconds)
                execution_completed = max(
                    execution_started, execution.completed_at_seconds
                )
                result_received = max(execution_completed, result_received_at[identity])
                observation_completed = max(
                    result_received, observation_completed_at[identity]
                )
                return WorkTiming(
                    submitted_at_seconds=submitted - started,
                    execution_started_at_seconds=execution_started - started,
                    execution_completed_at_seconds=execution_completed - started,
                    result_received_at_seconds=result_received - started,
                    observation_completed_at_seconds=observation_completed - started,
                )

            work: list[WorkOutcome] = []
            for item in plan.presentation_order:
                _append_campaign_work_outcome(
                    item=item,
                    cancelled=cancelled,
                    work=work,
                    completed=completed,
                    receipts=receipts,
                    captured_output=captured_output,
                    work_timing=work_timing,
                )
        return CampaignOutcome(
            plan.identity, tuple(work), time.perf_counter() - started
        )


def _campaign_dependency_readiness(
    pending, by_identity, completed, observation_accepted
):
    """Resolve ready and blocked items using the existing dependency acceptance checks."""
    ready = tuple(
        (
            by_identity[identity]
            for identity in pending
            if all(
                (
                    dependency in completed
                    and completed[dependency].succeeded
                    and observation_accepted.get(dependency, False)
                    and by_identity[dependency].acceptance.accepts(
                        completed[dependency].outcome.measured_value
                        if completed[dependency].outcome is not None
                        else None
                    )
                    for dependency in by_identity[identity].dependencies
                )
            )
        )
    )
    blocked = tuple(
        (
            by_identity[identity]
            for identity in pending
            if any(
                (
                    dependency in completed
                    and (
                        not completed[dependency].succeeded
                        or not observation_accepted.get(dependency, False)
                        or (
                            not by_identity[dependency].acceptance.accepts(
                                completed[dependency].outcome.measured_value
                                if completed[dependency].outcome is not None
                                else None
                            )
                        )
                    )
                    for dependency in by_identity[identity].dependencies
                )
            )
        )
    )
    return (ready, blocked)


def _resolve_campaign_wave_observations(
    wave_identities,
    receipts,
    observation_completed_at,
    release_observed_payload,
    observation_accepted,
    wave_failed,
):
    """Wait for every wave receipt, release acknowledged payloads, and record acceptance."""
    for identity in wave_identities:
        receipt = receipts[identity].result()
        observation_completed_at.setdefault(identity, time.perf_counter())
        # Future callbacks run after waiters are notified.  Repeat
        # the idempotent release here so dependency evaluation and
        # final projection never race payload compaction.
        release_observed_payload(identity)
        observation_accepted[identity] = receipt.succeeded and all(
            (
                bool(getattr(value, "campaign_passed", True))
                for (_name, value) in receipt.values
            )
        )
        wave_failed = wave_failed or not observation_accepted[identity]
    return wave_failed


def _cancel_campaign_fail_fast_items(
    plan, wave_failed, pending, cancelled, completed, by_identity, observation_accepted
) -> None:
    """Apply the authored campaign or stage fail-fast policy to remaining items."""
    if wave_failed and plan.failure_mode == FailureMode.FAIL_FAST_CAMPAIGN:
        for identity in tuple(pending):
            cancelled[identity] = "campaign fail-fast policy"
            pending.remove(identity)
    elif wave_failed and plan.failure_mode == FailureMode.FAIL_FAST_STAGE:
        failed_stages = {
            by_identity[identity].stage
            for identity in completed
            if not completed[identity].succeeded
            or not observation_accepted.get(identity, False)
            or (
                not by_identity[identity].acceptance.accepts(
                    completed[identity].outcome.measured_value
                    if completed[identity].outcome is not None
                    else None
                )
            )
        }
        for identity in tuple(pending):
            if by_identity[identity].stage in failed_stages:
                cancelled[identity] = "stage fail-fast policy"
                pending.remove(identity)


def _append_campaign_work_outcome(
    item, cancelled, work, completed, receipts, captured_output, work_timing
) -> None:
    """Append one cancelled, failed, or accepted item in presentation order."""
    if item.identity in cancelled:
        work.append(
            WorkOutcome(
                identity=item.identity,
                stage=item.stage,
                channel=item.channel,
                status="CANCELLED",
                value=None,
                observations=(),
                runtime_seconds=0.0,
                error=cancelled[item.identity],
            )
        )
        return
    execution = completed[item.identity]
    receipt = receipts[item.identity].result()
    if not execution.succeeded:
        status = "FAIL"
        value = diagnostics = None
        error = f"{execution.error_type}: {execution.error_message}"
    else:
        assert execution.outcome is not None
        accepted = item.acceptance.accepts(execution.outcome.measured_value)
        observed = all(
            (
                bool(getattr(value, "campaign_passed", True))
                for (_name, value) in receipt.values
            )
        )
        status = "PASS" if accepted and receipt.succeeded and observed else "FAIL"
        value = execution.outcome.value
        diagnostics = execution.outcome.diagnostics
        error = None
        if receipt.succeeded and (not observed):
            error = "; ".join(
                (
                    str(getattr(value, "message", "observation failed"))
                    for (_name, value) in receipt.values
                    if not bool(getattr(value, "campaign_passed", True))
                )
            )
    if receipt.failures:
        error = "; ".join(
            (
                f"{failure.consumer}: {failure.error_type}: {failure.message}"
                for failure in receipt.failures
            )
        )
    work.append(
        WorkOutcome(
            identity=item.identity,
            stage=item.stage,
            channel=item.channel,
            status=status,
            value=value,
            observations=receipt.values,
            runtime_seconds=execution.runtime_seconds,
            diagnostics=diagnostics,
            error=error,
            output=captured_output[item.identity],
            timing=work_timing(item.identity, execution),
        )
    )


def _release_campaign_observed_payload(identity, by_identity, completed) -> None:
    """Drop acknowledged GenTV payloads while retaining their scalar acceptance state."""
    item = by_identity[identity]
    if item.kind not in {CampaignKind.GENTV, CampaignKind.COMPLIANCE}:
        return
    execution = completed.get(identity)
    if execution is None or execution.outcome is None:
        return
    outcome = execution.outcome
    if outcome.value is None and outcome.diagnostics is None:
        return
    completed[identity] = replace(
        execution, outcome=NumericalOutcome(None, outcome.measured_value, None)
    )


def _consume_or_reuse_campaign_observation(
    selected_reference, selected_item, selected_execution, precompleted
):
    """Reuse a worker-completed observation or execute its selected consumer."""
    completed_observation = precompleted.get(selected_reference.name)
    if completed_observation is not None:
        if not completed_observation.succeeded:
            raise _PrecompletedObserverError(
                f"{completed_observation.error_type}: {completed_observation.error_message}"
            )
        return completed_observation.value
    return _consume_observation(selected_item, selected_reference, selected_execution)


def _accept_campaign_wave_results(
    self, calls, numerical_ready, accept_execution, cpu_submissions, wave_failed
):
    """Accept numerical completions immediately and then collect submitted CPU work."""
    for index, (execution, output) in iter_indexed_case_calls(
        calls, self.workers, native_threads=self.native_threads
    ):
        item = numerical_ready[index]
        # ``iter_indexed_case_calls`` yields in completion order.
        # Submit observations immediately so TV encoding, MATLAB,
        # and report work overlap later GPU completions.
        wave_failed = not accept_execution(item, execution, output) or wave_failed
    for item, submitted in cpu_submissions:
        if self.workers == 1:
            (execution, output) = submitted
        else:
            (execution, output) = submitted.result()
        wave_failed = not accept_execution(item, execution, output) or wave_failed
    return wave_failed


def _campaign_observation_spec(plan, self):
    """Combine the campaign observation kinds and bounded queue capacity."""
    kinds = tuple(
        dict.fromkeys((kind for item in plan.items for kind in item.observation.kinds))
    )
    queue_capacity = max(
        (item.observation.queue_capacity for item in plan.items),
        default=max(2, 2 * self.workers),
    )
    observation = ObservationSpec(
        kinds=kinds,
        host_materialize=True,
        queue_capacity=queue_capacity,
        destinations_managed_by_consumers=True,
    )
    return observation


def _mark_campaign_wave_started(self, ordered_ready, pending) -> None:
    """Remove queued wave items from pending and emit their original start events."""
    for item in ordered_ready:
        pending.remove(item.identity)
        if self.progress is not None:
            self.progress("started", item)


def _finish_campaign_execution_acceptance(execution, item, self):
    """Evaluate numerical acceptance and emit the original completion-progress event."""
    accepted = (
        execution.succeeded
        and execution.outcome is not None
        and item.acceptance.accepts(execution.outcome.measured_value)
    )
    if self.progress is not None:
        self.progress("completed", item)
    return accepted


def _next_campaign_ready_wave(
    pending, by_identity, completed, observation_accepted, cancelled
):
    """Cancel failed dependencies and select the next ordered ready wave, or finish."""
    (ready, blocked) = _campaign_dependency_readiness(
        pending=pending,
        by_identity=by_identity,
        completed=completed,
        observation_accepted=observation_accepted,
    )
    for item in blocked:
        pending.remove(item.identity)
        cancelled[item.identity] = "dependency failed"
    if not ready:
        if pending:
            raise RuntimeError("campaign scheduler has pending work but no ready item")
        return
    ordered_ready = tuple(
        sorted(
            ready,
            key=lambda value: (
                value.resource_class,
                value.affinity_key,
                value.presentation_index,
            ),
        )
    )
    return ordered_ready


def _record_campaign_execution(
    execution, item, output, completed, result_received_at, captured_output
):
    """Validate the worker identity and retain completion, receipt time, and captured output."""
    "Queue Block-3 work as soon as one executor is free."
    if execution.identity != item.identity:
        raise RuntimeError("campaign worker returned wrong identity")
    completed[item.identity] = execution
    result_received_at[item.identity] = time.perf_counter()
    captured_output[item.identity] = output
    precompleted = dict(execution.precompleted_observations)
    return precompleted


def campaign_plan(
    identity: str,
    items: Iterable[CampaignWorkItem[object]],
    *,
    failure_mode: FailureMode = FailureMode.FAIL_FAST_CAMPAIGN,
) -> CampaignPlan:
    """Freeze an iterable at the Block-1 boundary."""

    return CampaignPlan(identity, tuple(items), failure_mode)


__all__ = [
    "AcceptanceSpec",
    "CAMPAIGN_ADAPTERS",
    "CampaignAdapterRef",
    "CampaignAdapterRegistry",
    "CampaignExecution",
    "CampaignExecutionAdapter",
    "CampaignKind",
    "CampaignObserverRef",
    "CampaignOutcome",
    "CampaignPlan",
    "CampaignRngStart",
    "CampaignScheduler",
    "CampaignWorkItem",
    "CaptureSpec",
    "FailureMode",
    "GENERATOR_ADAPTER",
    "GeneratorRequest",
    "NumericalOutcome",
    "StateEvolution",
    "SweepSpec",
    "WorkOutcome",
    "WorkTiming",
    "TimingSpan",
    "summarize_work_timing",
    "VALUE_OBSERVER",
    "campaign_plan",
    "execute_generator_item",
    "observe_campaign_value",
]

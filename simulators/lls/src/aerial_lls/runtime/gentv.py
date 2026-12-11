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

"""Common public GenTV execution, observation, and disposition lifecycle.

Catalogs and typed slot workflows are two ways of producing the same thing:
one committed execution with one accepted numerical result.  This module owns
that common boundary and the ordered post-acceptance lifecycle.  Channel code
continues to own numerical processing, artifact formats, compliance algorithms,
and legacy report formatting.
"""

from __future__ import annotations

from concurrent.futures import Future
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import (
    Any,
    Callable,
    Generic,
    Iterator,
    Mapping,
    Protocol,
    TypeVar,
    runtime_checkable,
)

from .artifact_request import capture_artifact_requests
from .gentv_materialization import (
    ArtifactInventory,
    FilesystemArtifactSink,
    GentvHostProjection,
    GentvMaterializationCase,
    ResolvedGentvConfiguration,
    materialize_host_projection,
    materialize_workflow_host_projection,
)
from .gentv_timing import gentv_timed_phase
from .numerical_trace import NumericalTracePack
from .observation_pipeline import (
    AcceptedResultPipeline,
    CallableObservationConsumer,
    ObservationReceipt,
)
from .observer import (
    AcceptedResultObserver,
    CallableAcceptedResultObserver,
    PostAcceptanceObservation,
    materialize_accepted_observation,
    observe_accepted_result,
    observe_host_snapshot,
)
from .test_configuration import ObservationKind, ObservationSpec

ExecutionT = TypeVar("ExecutionT")
_DEFER_OBSERVATION: ContextVar[list[GentvHostProjection] | None] = ContextVar(
    "lls_defer_gentv_observation", default=None
)


@dataclass(frozen=True, slots=True)
class DeferredComplianceResult:
    """Provisional worker-local value; the campaign computes the verdict."""

    passed: bool = True


@contextmanager
def defer_gentv_observation() -> Iterator[list[GentvHostProjection]]:
    """Transfer Block-3 work to the outer campaign-owned pipeline."""

    projections: list[GentvHostProjection] = []
    token = _DEFER_OBSERVATION.set(projections)
    try:
        yield projections
    finally:
        _DEFER_OBSERVATION.reset(token)


@runtime_checkable
class GentvCatalogCaseContract(Protocol[ExecutionT]):
    """Catalog-owned numerical case and artifact emitter."""

    case_id: int

    def run(self, **arguments: Any) -> ExecutionT: ...

    def emit_tv(self, execution: ExecutionT, output_root: Path | str) -> object: ...


@runtime_checkable
class GentvExecutionSource(Protocol[ExecutionT]):
    """Universal producer used by catalog cases and typed workflows alike."""

    case_id: int

    def execute(self) -> ExecutionT: ...


@dataclass(frozen=True, slots=True)
class CatalogGentvExecutionSource[ExecutionT]:
    """Adapt a catalog case to the universal execution-source contract."""

    case: GentvCatalogCaseContract[ExecutionT]
    run_arguments: Mapping[str, object]

    @property
    def case_id(self) -> int:
        return int(self.case.case_id)

    def execute(self) -> ExecutionT:
        return self.case.run(**dict(self.run_arguments))


@dataclass(frozen=True, slots=True)
class WorkflowGentvExecutionSource[ExecutionT]:
    """Adapt a typed slot workflow callback without fabricating a catalog."""

    case_id: int
    execute_workflow: Callable[[], ExecutionT]

    def execute(self) -> ExecutionT:
        return self.execute_workflow()


@dataclass(frozen=True, slots=True)
class GentvWorkflowExecution:
    """Committed accepted result plus optional workflow provenance/context."""

    accepted: object
    workflow_execution: object


class GentvObserverRole(StrEnum):
    """Ordered roles allowed after numerical acceptance."""

    ARTIFACT = "artifact"
    COMPLIANCE = "compliance"
    DISPOSITION = "disposition"
    DIAGNOSTIC = "diagnostic"


@dataclass(frozen=True, slots=True)
class GentvCaseMetrics:
    """Immutable channel-neutral contribution to a GenTV campaign summary."""

    compliance_checks: int = 0
    compliance_failures: int = 0
    artifact_counts: tuple[tuple[str, int], ...] = ()
    detection_failures: int = 0

    def __post_init__(self) -> None:
        values = (
            self.compliance_checks,
            self.compliance_failures,
            self.detection_failures,
            *(count for _name, count in self.artifact_counts),
        )
        if any(int(value) < 0 for value in values):
            raise ValueError("GenTV summary counts must be non-negative")
        names = tuple(name for name, _count in self.artifact_counts)
        if len(names) != len(set(names)):
            raise ValueError("GenTV artifact count names must be unique")
        if self.compliance_failures > self.compliance_checks:
            raise ValueError("GenTV compliance failures exceed checks")

    def artifact_count(self, name: str = "tv") -> int:
        return next(
            (
                int(count)
                for candidate, count in self.artifact_counts
                if candidate == name
            ),
            0,
        )

    def combine(self, other: GentvCaseMetrics) -> GentvCaseMetrics:
        names = tuple(
            dict.fromkeys(
                name
                for metrics in (self, other)
                for name, _count in metrics.artifact_counts
            )
        )
        return GentvCaseMetrics(
            compliance_checks=self.compliance_checks + other.compliance_checks,
            compliance_failures=(self.compliance_failures + other.compliance_failures),
            artifact_counts=tuple(
                (name, self.artifact_count(name) + other.artifact_count(name))
                for name in names
            ),
            detection_failures=(self.detection_failures + other.detection_failures),
        )

    def standard_counts(self, artifact_name: str = "tv") -> tuple[int, int, int, int]:
        """Return the legacy four counters at the outermost CLI boundary."""

        return (
            self.compliance_checks,
            self.compliance_failures,
            self.artifact_count(artifact_name),
            self.detection_failures,
        )

    @classmethod
    def from_standard_counts(
        cls,
        counts: tuple[int, int, int, int],
        *,
        artifact_name: str = "tv",
    ) -> GentvCaseMetrics:
        checks, failures, artifacts, detection_failures = map(int, counts)
        return cls(
            compliance_checks=checks,
            compliance_failures=failures,
            artifact_counts=((artifact_name, artifacts),),
            detection_failures=detection_failures,
        )

    def mixed_counts(
        self, artifact_names: tuple[str, str] = ("cuphy", "fapi")
    ) -> tuple[int, int, int, int, int]:
        return (
            self.compliance_checks,
            self.compliance_failures,
            self.artifact_count(artifact_names[0]),
            self.artifact_count(artifact_names[1]),
            self.detection_failures,
        )

    @classmethod
    def from_mixed_counts(
        cls,
        counts: tuple[int, int, int, int, int],
        *,
        artifact_names: tuple[str, str] = ("cuphy", "fapi"),
    ) -> GentvCaseMetrics:
        checks, failures, first, second, detection_failures = map(int, counts)
        return cls(
            compliance_checks=checks,
            compliance_failures=failures,
            artifact_counts=(
                (artifact_names[0], first),
                (artifact_names[1], second),
            ),
            detection_failures=detection_failures,
        )


MetricProjector = Callable[[object], GentvCaseMetrics]


@dataclass(frozen=True, slots=True)
class GentvLifecycleObserver:
    """A named observer plus its typed campaign-metric projection."""

    role: GentvObserverRole
    observer: AcceptedResultObserver
    project_metrics: MetricProjector = lambda _value: GentvCaseMetrics()

    @property
    def name(self) -> str:
        return self.observer.name


@runtime_checkable
class GentvCaseContract(Protocol[ExecutionT]):
    """Complete accepted-case lifecycle exposed to every public GenTV path."""

    case_id: int
    execution: ExecutionT

    @property
    def accepted(self) -> object: ...

    def complete(
        self,
        observers: tuple[GentvLifecycleObserver, ...],
        *,
        host_snapshot_factory=None,
    ) -> GentvCaseOutcome[ExecutionT]: ...


@dataclass(frozen=True, slots=True)
class GentvAcceptedCase[ExecutionT]:
    """One execution committed through the universal GenTV source boundary."""

    source: GentvExecutionSource[ExecutionT]
    execution: ExecutionT
    trace_pack: NumericalTracePack | None = None

    @property
    def case_id(self) -> int:
        return int(self.source.case_id)

    @property
    def accepted(self) -> object:
        try:
            return getattr(self.execution, "accepted")
        except AttributeError as error:
            raise TypeError(
                "GenTV execution must expose one accepted numerical result"
            ) from error

    def _complete_deferred_observers(
        self,
        observers: tuple[GentvLifecycleObserver, ...],
        projection: GentvHostProjection,
    ) -> GentvCaseOutcome[ExecutionT]:
        """Project deferred observer roles and combine their provisional GenTV metrics."""
        observations: list[GentvObservationResult] = []
        metrics = GentvCaseMetrics()
        for observer in observers:
            if observer.role == GentvObserverRole.ARTIFACT:
                observed = projection.artifacts
            elif observer.role == GentvObserverRole.COMPLIANCE:
                observed = DeferredComplianceResult()
            elif observer.role == GentvObserverRole.DISPOSITION:
                observed = projection.disposition
            else:
                observed = projection.summary
            observations.append(
                GentvObservationResult(observer.name, observer.role, observed)
            )
            metrics = metrics.combine(observer.project_metrics(observed))
        return GentvCaseOutcome(self, tuple(observations), metrics)

    def complete(
        self,
        observers: tuple[GentvLifecycleObserver, ...],
        *,
        host_snapshot_factory=None,
    ) -> GentvCaseOutcome[ExecutionT]:
        """Run every public lifecycle through the bounded Block-3 pipeline."""

        deferred = _DEFER_OBSERVATION.get()
        if deferred is not None:
            if host_snapshot_factory is None:
                raise TypeError("deferred GenTV observation requires a host projection")
            projection = materialize_accepted_observation(
                self._observation(), host_snapshot_factory
            ).host_snapshot
            if not isinstance(projection, GentvHostProjection):
                raise TypeError(
                    "deferred GenTV materialization returned an invalid projection"
                )
            deferred.append(projection)
            return self._complete_deferred_observers(observers, projection)

        lifetime_owner = (
            self.execution
            if getattr(self.execution, "completion", None) is not None
            else self.accepted
        )
        if (
            getattr(lifetime_owner, "completion", None) is None
            or getattr(lifetime_owner, "storage", None) is None
            or host_snapshot_factory is None
        ):
            # Explicit compatibility boundary for third-party executions that
            # predate the completion/storage contract.  Production aerial_lls
            # adapters carry both fields and therefore use the pipeline below.
            values = observe_accepted_result(
                self._observation(),
                tuple(value.observer for value in observers),
                host_snapshot_factory=host_snapshot_factory,
            )
            metrics = GentvCaseMetrics()
            observations = []
            for observer, value in zip(observers, values, strict=True):
                metrics = metrics.combine(observer.project_metrics(value))
                observations.append(
                    GentvObservationResult(observer.name, observer.role, value)
                )
            return GentvCaseOutcome(self, tuple(observations), metrics)
        kinds = tuple(dict.fromkeys(_ROLE_TO_KIND[value.role] for value in observers))
        spec = ObservationSpec(
            kinds=kinds,
            host_materialize=True,
            destinations_managed_by_consumers=True,
        )
        with GentvObservationPipeline(spec) as pipeline:
            return pipeline.submit(
                self,
                observers,
                host_snapshot_factory=host_snapshot_factory,
            ).result()

    def _observation(self) -> PostAcceptanceObservation:
        return PostAcceptanceObservation(
            case_id=self.case_id,
            execution=self.execution,
            accepted=self.accepted,
        )


_ROLE_TO_KIND = {
    GentvObserverRole.ARTIFACT: ObservationKind.TEST_VECTOR,
    GentvObserverRole.COMPLIANCE: ObservationKind.COMPLIANCE,
    GentvObserverRole.DISPOSITION: ObservationKind.PERFORMANCE,
    GentvObserverRole.DIAGNOSTIC: ObservationKind.LOG,
}


@dataclass(frozen=True, slots=True)
class GentvOutcomeReceipt(Generic[ExecutionT]):
    """Future-like acknowledgement for one independently observed case."""

    accepted_case: GentvAcceptedCase[ExecutionT]
    observers: tuple[GentvLifecycleObserver, ...]
    receipt: Future[ObservationReceipt]

    def done(self) -> bool:
        return self.receipt.done()

    def result(self, timeout: float | None = None) -> GentvCaseOutcome[ExecutionT]:
        resolved = self.receipt.result(timeout=timeout)
        if resolved.failures:
            failures = "; ".join(
                f"{failure.consumer}: {failure.error_type}: {failure.message}"
                for failure in resolved.failures
            )
            raise RuntimeError("GenTV observation failed: " + failures)
        by_name = dict(resolved.values)
        observations: list[GentvObservationResult] = []
        metrics = GentvCaseMetrics()
        for observer in self.observers:
            value = by_name[observer.name]
            observations.append(
                GentvObservationResult(observer.name, observer.role, value)
            )
            metrics = metrics.combine(observer.project_metrics(value))
        return GentvCaseOutcome(self.accepted_case, tuple(observations), metrics)


class GentvObservationPipeline:
    """Persistent Block-3 owner for TV, compliance, and report consumers."""

    def __init__(
        self,
        spec: ObservationSpec,
        *,
        telemetry=None,
        role_workers=None,
    ) -> None:
        if not spec.host_materialize:
            raise ValueError(
                "GenTV lifecycle observers require an owned host projection"
            )
        self.spec = spec
        self._telemetry = telemetry
        self._role_workers = role_workers
        self._pipeline: AcceptedResultPipeline | None = None

    def submit[ValueT](
        self,
        accepted_case: GentvAcceptedCase[ValueT],
        observers: tuple[GentvLifecycleObserver, ...],
        *,
        host_snapshot_factory,
    ) -> GentvOutcomeReceipt[ValueT]:
        selected = tuple(
            observer
            for observer in observers
            if _ROLE_TO_KIND[observer.role] in self.spec.kinds
        )
        if self._pipeline is None:
            self._pipeline = AcceptedResultPipeline(
                self.spec,
                (),
                telemetry=self._telemetry,
                role_workers=self._role_workers,
            )
        accepted = accepted_case.accepted
        lifetime_owner = (
            accepted_case.execution
            if getattr(accepted_case.execution, "completion", None) is not None
            else accepted
        )
        completion = getattr(lifetime_owner, "completion", None)
        storage = getattr(lifetime_owner, "storage", None)
        if completion is None or storage is None:
            raise TypeError(
                "asynchronous GenTV observation requires typed completion and storage"
            )
        receipt = self._pipeline.submit(
            accepted_case.execution,
            completion=completion,
            storage=storage,
            identity=accepted_case.case_id,
            host_snapshot_factory=lambda _execution: (
                materialize_accepted_observation(
                    accepted_case._observation(), host_snapshot_factory
                ).host_snapshot
            ),
            consumers=tuple(
                CallableObservationConsumer(
                    observer.name,
                    _ROLE_TO_KIND[observer.role],
                    lambda observation, selected_observer=observer: (
                        observe_host_snapshot(
                            int(observation.identity),
                            observation.host_snapshot,
                            (selected_observer.observer,),
                        )[0]
                    ),
                )
                for observer in selected
            ),
        )
        return GentvOutcomeReceipt(accepted_case, selected, receipt)

    def flush(self) -> None:
        if self._pipeline is not None:
            self._pipeline.flush()

    def close(self) -> None:
        if self._pipeline is not None:
            self._pipeline.close()

    def __enter__(self) -> GentvObservationPipeline:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


@dataclass(frozen=True, slots=True)
class GentvObservationResult:
    name: str
    role: GentvObserverRole
    value: object


@dataclass(frozen=True, slots=True)
class GentvCaseOutcome[ExecutionT]:
    """Accepted execution, observer results, and immutable disposition counts."""

    accepted_case: GentvAcceptedCase[ExecutionT]
    observations: tuple[GentvObservationResult, ...]
    metrics: GentvCaseMetrics

    @property
    def case_id(self) -> int:
        return self.accepted_case.case_id

    @property
    def accepted(self) -> object:
        return self.accepted_case.accepted

    def observation(self, name: str) -> object:
        matches = tuple(
            value.value for value in self.observations if value.name == name
        )
        if len(matches) != 1:
            raise KeyError(f"GenTV observation {name!r} is not present exactly once")
        return matches[0]


@dataclass(frozen=True, slots=True)
class GentvCampaignOutcome:
    """Ordered immutable aggregation used by public result summaries."""

    case_metrics: tuple[GentvCaseMetrics, ...]

    @classmethod
    def from_cases(
        cls, cases: tuple[GentvCaseOutcome[Any], ...]
    ) -> GentvCampaignOutcome:
        return cls(tuple(case.metrics for case in cases))

    @classmethod
    def from_standard_counts(
        cls,
        counts: tuple[tuple[int, int, int, int], ...],
        *,
        artifact_name: str = "tv",
    ) -> GentvCampaignOutcome:
        return cls(
            tuple(
                GentvCaseMetrics.from_standard_counts(
                    value, artifact_name=artifact_name
                )
                for value in counts
            )
        )

    @property
    def metrics(self) -> GentvCaseMetrics:
        total = GentvCaseMetrics()
        for metrics in self.case_metrics:
            total = total.combine(metrics)
        return total


def lifecycle_observer(
    name: str,
    role: GentvObserverRole,
    callback: Callable[[PostAcceptanceObservation], object],
    *,
    project_metrics: MetricProjector | None = None,
) -> GentvLifecycleObserver:
    """Build a lifecycle observer without exposing runtime adapter details."""

    return GentvLifecycleObserver(
        role=role,
        observer=CallableAcceptedResultObserver(name, callback),
        project_metrics=project_metrics or (lambda _value: GentvCaseMetrics()),
    )


def catalog_projection_adapter(
    case: GentvMaterializationCase[ExecutionT],
    output_root: Path | str,
    *,
    include_artifacts: bool,
    compliance_projector: Callable[[object, object], object] | None = None,
    disposition_projector: Callable[[object, object], object] | None = None,
    summary_projector: Callable[[object, object], object] | None = None,
):
    """Bind one catalog case to explicitly declared host capabilities."""

    return lambda observation: materialize_host_projection(
        case,
        observation,
        output_root,
        include_artifacts=include_artifacts,
        compliance_projector=compliance_projector,
        disposition_projector=disposition_projector,
        summary_projector=summary_projector,
    )


def workflow_projection_adapter(
    *,
    case_id: int,
    resolved: ResolvedGentvConfiguration[object],
    inventory: ArtifactInventory,
    include_artifacts: bool,
    renderer: Callable[[object, object], object],
    deferred_renderer: tuple[str, str] | None = None,
    deferred_output_root: Path | str = Path("."),
    compliance_projector: Callable[[object, object], object] | None = None,
    disposition_projector: Callable[[object, object], object] | None = None,
    summary_projector: Callable[[object, object], object] | None = None,
):
    """Bind a typed workflow to explicitly declared host capabilities."""

    return lambda observation: materialize_workflow_host_projection(
        observation,
        case_id=case_id,
        resolved=resolved,
        inventory=inventory,
        include_artifacts=include_artifacts,
        renderer=renderer,
        deferred_renderer=deferred_renderer,
        deferred_output_root=deferred_output_root,
        compliance_projector=compliance_projector,
        disposition_projector=disposition_projector,
        summary_projector=summary_projector,
    )


def gentv_host_projection(
    observation: PostAcceptanceObservation,
) -> GentvHostProjection:
    projection = observation.host_snapshot
    if not isinstance(projection, GentvHostProjection):
        raise TypeError("GenTV observer requires an immutable host projection")
    return projection


def gentv_compliance_projection(
    observation: PostAcceptanceObservation,
) -> object:
    """Return the declared immutable compliance input."""

    value = gentv_host_projection(observation).compliance
    if value is None:
        raise ValueError("GenTV host projection has no compliance capability")
    return value


def gentv_disposition_projection(
    observation: PostAcceptanceObservation,
) -> object:
    """Return the declared immutable disposition value."""

    value = gentv_host_projection(observation).disposition
    if value is None:
        raise ValueError("GenTV host projection has no disposition capability")
    return value


def gentv_summary_projection(
    observation: PostAcceptanceObservation,
) -> object:
    """Return the declared immutable reporting summary."""

    value = gentv_host_projection(observation).summary
    if value is None:
        raise ValueError("GenTV host projection has no summary capability")
    return value


def emit_projected_artifacts(
    observation: PostAcceptanceObservation,
) -> tuple[Path, ...]:
    projection = gentv_host_projection(observation).artifacts
    if projection is None:
        raise ValueError("GenTV host projection has no artifact payload")
    return FilesystemArtifactSink().emit(projection)


def artifact_metrics(**counts: int) -> GentvCaseMetrics:
    return GentvCaseMetrics(
        artifact_counts=tuple((name, int(value)) for name, value in counts.items())
    )


def compliance_metrics(passed: bool) -> GentvCaseMetrics:
    return GentvCaseMetrics(
        compliance_checks=1,
        compliance_failures=int(not passed),
    )


def detection_metrics(passed: bool) -> GentvCaseMetrics:
    return GentvCaseMetrics(detection_failures=int(not passed))


def aggregate_gentv_counts(
    outcomes: tuple[tuple[int, int, int, int], ...],
) -> tuple[int, int, int, int]:
    """Aggregate ordered case dispositions for a public campaign summary."""

    campaign = GentvCampaignOutcome.from_standard_counts(outcomes)
    return campaign.metrics.standard_counts()


def aggregate_mixed_gentv_counts(
    outcomes: tuple[tuple[int, int, int, int, int], ...],
) -> tuple[int, int, int, int, int]:
    """Aggregate the legacy cuPHY/FAPI five-counter campaign disposition."""

    campaign = GentvCampaignOutcome(
        tuple(GentvCaseMetrics.from_mixed_counts(value) for value in outcomes)
    )
    return campaign.metrics.mixed_counts()


def execute_gentv_source[ExecutionT](
    source: GentvExecutionSource[ExecutionT],
) -> GentvAcceptedCase[ExecutionT]:
    """Execute one catalog or workflow source and validate numerical acceptance."""

    if not isinstance(source, GentvExecutionSource):
        raise TypeError("public GenTV execution requires a typed execution source")
    with capture_artifact_requests() as requests:
        with gentv_timed_phase(int(source.case_id), "numerical_execution"):
            execution = source.execute()
    with gentv_timed_phase(int(source.case_id), "trace_pack_creation"):
        trace_pack = NumericalTracePack.from_execution(
            int(source.case_id), execution, deferred_artifacts=tuple(requests)
        )
    accepted = GentvAcceptedCase(source, execution, trace_pack)
    accepted.accepted
    return accepted


def execute_gentv_case[ExecutionT](
    case: GentvCatalogCaseContract[ExecutionT],
    *,
    run_arguments: Mapping[str, object] | None = None,
) -> GentvAcceptedCase[ExecutionT]:
    """Adapt and execute exactly one catalog ``run`` method."""

    if not isinstance(case, GentvCatalogCaseContract):
        raise TypeError("public GenTV execution requires a catalog case contract")
    return execute_gentv_source(
        CatalogGentvExecutionSource(case, dict(run_arguments or {}))
    )


__all__ = [
    "CatalogGentvExecutionSource",
    "DeferredComplianceResult",
    "GentvAcceptedCase",
    "GentvCampaignOutcome",
    "GentvCatalogCaseContract",
    "GentvCaseContract",
    "GentvCaseMetrics",
    "GentvCaseOutcome",
    "GentvExecutionSource",
    "GentvLifecycleObserver",
    "GentvObservationPipeline",
    "GentvObservationResult",
    "GentvObserverRole",
    "GentvOutcomeReceipt",
    "GentvWorkflowExecution",
    "WorkflowGentvExecutionSource",
    "aggregate_gentv_counts",
    "aggregate_mixed_gentv_counts",
    "artifact_metrics",
    "catalog_projection_adapter",
    "compliance_metrics",
    "detection_metrics",
    "defer_gentv_observation",
    "execute_gentv_case",
    "execute_gentv_source",
    "emit_projected_artifacts",
    "gentv_compliance_projection",
    "gentv_disposition_projection",
    "gentv_host_projection",
    "gentv_summary_projection",
    "lifecycle_observer",
    "workflow_projection_adapter",
]

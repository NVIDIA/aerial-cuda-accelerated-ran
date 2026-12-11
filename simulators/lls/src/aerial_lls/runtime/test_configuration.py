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

"""Workload-neutral authored and resolved test-configuration contracts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Callable, Generic, Protocol, TypeVar, runtime_checkable

from .gentv_materialization import (
    ConfigurationOverride,
    ConfigurationProvenance,
    ConfigurationResolutionStep,
    canonical_configuration_signature,
)
from .policy import ExecutionPolicy

RowT = TypeVar("RowT")
ConfigT = TypeVar("ConfigT")
WorkloadT = TypeVar("WorkloadT")
ScenarioT = TypeVar("ScenarioT")
ApplicationT = TypeVar("ApplicationT")
RunT = TypeVar("RunT")
ResolvedT = TypeVar("ResolvedT")


class TestCaseState(StrEnum):
    """Selection state retained from an authored reference-model catalog."""

    ACCEPTED = "accepted"
    BLOCKED = "blocked"
    DISABLED = "disabled"


class AuthoredSourceKind(StrEnum):
    """Allowed source shapes at the test-configuration boundary."""

    COMPACT_ROW = "compact-row"
    DOCUMENT = "document"


class Block1SourceKind(StrEnum):
    """Production ingestion path retained as resolution provenance."""

    TYPED = "typed"
    YAML = "yaml"
    PREDEFINED = "predefined"


@dataclass(frozen=True, slots=True)
class TestCaseIdentity:
    """Stable identity of a semantic PHY case, independent of workload."""

    family: str
    authored_key: str
    legacy_case_id: int | None
    authored_source: str
    authored_digest: str
    status: TestCaseState = TestCaseState.ACCEPTED

    def __post_init__(self) -> None:
        if not all(
            (
                self.family,
                self.authored_key,
                self.authored_source,
                self.authored_digest,
            )
        ):
            raise ValueError("test-case identity fields cannot be empty")
        if self.legacy_case_id is not None and self.legacy_case_id < 0:
            raise ValueError("legacy test-case ID must be nonnegative")

    @classmethod
    def numeric(
        cls,
        family: str,
        case_id: int,
        *,
        authored_source: str,
        authored_digest: str,
        status: TestCaseState = TestCaseState.ACCEPTED,
    ) -> TestCaseIdentity:
        return cls(
            family=family,
            authored_key=str(int(case_id)),
            legacy_case_id=int(case_id),
            authored_source=authored_source,
            authored_digest=authored_digest,
            status=status,
        )


@dataclass(frozen=True, slots=True)
class NamedResolutionRule:
    """One named, ordered default/mapping/override/derivation rule."""

    name: str
    kind: str
    source: str
    version: int = 1

    def __post_init__(self) -> None:
        if not self.name or not self.kind or not self.source:
            raise ValueError("resolution rules require name, kind, and source")
        if self.version < 1:
            raise ValueError("resolution-rule version must be positive")


@dataclass(frozen=True, slots=True)
class AuthoredTestCase(Generic[RowT]):
    """Compact authored row or document before runtime PHY resolution."""

    identity: TestCaseIdentity
    row: RowT
    ordered_overrides: tuple[ConfigurationOverride, ...] = ()
    source_kind: AuthoredSourceKind = AuthoredSourceKind.COMPACT_ROW
    schema: str = "lls.authored-test-case.v1"

    def __post_init__(self) -> None:
        _validate_authored_source(self.row, self.source_kind)

    @property
    def authored_signature(self) -> str:
        return canonical_configuration_signature(self.row)

    def resolve(
        self,
        value: ConfigT,
        *,
        resolver: str,
        rules: tuple[NamedResolutionRule, ...],
        resolver_version: int = 1,
    ) -> ResolvedTestCase[ConfigT]:
        """Freeze a resolved configuration and its complete ordered trace."""

        if not rules:
            raise ValueError("test-case resolution requires named ordered rules")
        input_signature = self.authored_signature
        resolved_signature = canonical_configuration_signature(value)
        sequence: list[ConfigurationResolutionStep] = []
        # Intermediate values are intentionally not persisted.  The named rule
        # trace records source order, while signatures anchor the authored and
        # final semantic states without turning expanded output into a catalog.
        for index, rule in enumerate(rules):
            output_signature = (
                resolved_signature if index == len(rules) - 1 else input_signature
            )
            sequence.append(
                ConfigurationResolutionStep(
                    resolver=f"{resolver}:{rule.kind}:{rule.name}",
                    resolver_version=rule.version,
                    input_signature=input_signature,
                    output_signature=output_signature,
                )
            )
            input_signature = output_signature
        provenance = ConfigurationProvenance(
            family=self.identity.family,
            case_id=self.identity.legacy_case_id or 0,
            authored_source=self.identity.authored_source,
            authored_identity=(
                f"{self.identity.authored_digest}:{self.identity.authored_key}"
            ),
            authored_signature=self.authored_signature,
            resolver=sequence[-1].resolver,
            resolver_version=sequence[-1].resolver_version,
            ordered_overrides=self.ordered_overrides,
            resolution_sequence=tuple(sequence),
            resolved_signature=resolved_signature,
        )
        return ResolvedTestCase(self.identity, value, provenance)


@dataclass(frozen=True, slots=True)
class ResolvedTestCase(Generic[ConfigT]):
    """One immutable semantic PHY configuration shared by all workloads."""

    identity: TestCaseIdentity
    value: ConfigT
    provenance: ConfigurationProvenance
    schema: str = "lls.resolved-test-case.v1"

    def __post_init__(self) -> None:
        if self.provenance.family != self.identity.family:
            raise ValueError("resolved configuration family does not match identity")
        expected_case = self.identity.legacy_case_id or 0
        if self.provenance.case_id != expected_case:
            raise ValueError("resolved configuration case does not match identity")
        signature = canonical_configuration_signature(self.value)
        if signature != self.provenance.resolved_signature:
            raise ValueError("resolved configuration fingerprint is inconsistent")

    @property
    def fingerprint(self) -> str:
        return self.provenance.resolved_signature


@runtime_checkable
class TestCaseResolver(Protocol[RowT, ConfigT]):
    """Channel-owned runtime resolver from a compact source to typed config."""

    def resolve(
        self, authored: AuthoredTestCase[RowT]
    ) -> ResolvedTestCase[ConfigT]: ...


@dataclass(frozen=True, slots=True)
class PerformanceExecutionPoint(Generic[ConfigT]):
    """Immutable workload overlay referring to one resolved semantic case."""

    phy_case: ResolvedTestCase[ConfigT]
    workload_key: str
    overlays: tuple[ConfigurationOverride, ...] = ()

    def __post_init__(self) -> None:
        if not self.workload_key:
            raise ValueError("performance workload key cannot be empty")


@dataclass(frozen=True, slots=True)
class GentvSpec:
    """Artifact/compliance controls attached after semantic resolution."""

    emit_artifacts: bool = True
    evaluate_compliance: bool = False


@dataclass(frozen=True, slots=True)
class PerformanceSpec:
    """Sweep/report controls attached after semantic resolution."""

    sweep_axis: str
    points: tuple[float, ...]
    frames: int = 1

    def __post_init__(self) -> None:
        if not self.sweep_axis or not self.points or self.frames < 1:
            raise ValueError("performance specification is incomplete")


class ObservationKind(StrEnum):
    TEST_VECTOR = "test-vector"
    COMPLIANCE = "compliance"
    PERFORMANCE = "performance"
    LOG = "log"


@dataclass(frozen=True, slots=True)
class ObservationSpec:
    """Immutable Block-3 selection and destination policy."""

    kinds: tuple[ObservationKind, ...] = ()
    tensor_names: tuple[str, ...] = ()
    output_root: Path | None = None
    log_path: Path | None = None
    host_materialize: bool = True
    queue_capacity: int = 4
    destinations_managed_by_consumers: bool = False

    def __post_init__(self) -> None:
        if len(self.kinds) != len(set(self.kinds)):
            raise ValueError("observation kinds must be unique")
        if len(self.tensor_names) != len(set(self.tensor_names)):
            raise ValueError("observation tensor selections must be unique")
        if self.queue_capacity < 1:
            raise ValueError("observation queue capacity must be positive")
        if (
            not self.destinations_managed_by_consumers
            and ObservationKind.TEST_VECTOR in self.kinds
            and self.output_root is None
        ):
            raise ValueError("test-vector observation requires an output root")
        if (
            not self.destinations_managed_by_consumers
            and ObservationKind.LOG in self.kinds
            and self.log_path is None
        ):
            raise ValueError("log observation requires a log path")


@dataclass(frozen=True, slots=True)
class TestConfiguration(Generic[ScenarioT, ApplicationT]):
    """Complete typed Block-1 input, independent of its source syntax."""

    scenario: ScenarioT
    application: ApplicationT
    schema: str = "lls.test-configuration.v1"


@dataclass(frozen=True, slots=True)
class WorkflowPolicy:
    """Execution and observation policy carried by every Block-1 path."""

    execution: ExecutionPolicy
    observation: ObservationSpec = ObservationSpec()
    schema: str = "lls.workflow-policy.v1"


@dataclass(frozen=True, slots=True)
class TestCaseSelectionCommand:
    """Predefined-case selection plus its ordered compatibility overrides."""

    family: str
    case_ids: tuple[int, ...]
    overrides: tuple[ConfigurationOverride, ...] = ()

    def __post_init__(self) -> None:
        if not self.family or not self.case_ids:
            raise ValueError("predefined selection requires a family and cases")
        if any(type(value) is not int or value < 0 for value in self.case_ids):
            raise ValueError("predefined case IDs must be non-negative integers")
        if len(self.case_ids) != len(set(self.case_ids)):
            raise ValueError("predefined case IDs must be unique")


@dataclass(frozen=True, slots=True)
class TypedResolveRequest(Generic[ScenarioT, ApplicationT]):
    test: TestConfiguration[ScenarioT, ApplicationT]
    policy: WorkflowPolicy


@dataclass(frozen=True, slots=True)
class YamlResolveRequest:
    """A strict YAML document containing test configuration and policy."""

    path: Path


@dataclass(frozen=True, slots=True)
class PredefinedResolveRequest:
    selection: TestCaseSelectionCommand
    policy: WorkflowPolicy


@dataclass(frozen=True, slots=True)
class ResolvedRunSpec(Generic[RunT]):
    """One immutable run point within a resolved workload."""

    run_id: str
    value: RunT
    repetition: int = 0
    snr_db: float | None = None

    def __post_init__(self) -> None:
        if not self.run_id or self.repetition < 0:
            raise ValueError("resolved run identity/repetition is invalid")


@dataclass(frozen=True, slots=True)
class Block1Provenance:
    """Source identity and ordered overrides retained after convergence."""

    source_kind: Block1SourceKind
    source_identity: str
    ordered_overrides: tuple[ConfigurationOverride, ...] = ()

    def __post_init__(self) -> None:
        if not self.source_identity:
            raise ValueError("Block-1 source identity must not be empty")


@dataclass(frozen=True, slots=True)
class ResolvedWorkload(Generic[ScenarioT, ApplicationT, RunT, ResolvedT]):
    """Pure, device-free Block-1 product consumed by Block 2."""

    configuration: TestConfiguration[ScenarioT, ApplicationT]
    runs: tuple[ResolvedRunSpec[RunT], ...]
    resolved: ResolvedT
    fingerprint: str
    schema: str = "lls.resolved-workload.v1"
    provenance: Block1Provenance = Block1Provenance(
        Block1SourceKind.TYPED, "typed-object"
    )

    def __post_init__(self) -> None:
        if not self.runs or not self.fingerprint:
            raise ValueError("resolved workload requires runs and a fingerprint")
        identities = tuple(value.run_id for value in self.runs)
        if len(identities) != len(set(identities)):
            raise ValueError("resolved run IDs must be unique")


@dataclass(frozen=True, slots=True)
class ResolveResult(Generic[ScenarioT, ApplicationT, RunT, ResolvedT]):
    """Convenience envelope whose fields follow the two diagram branches."""

    workload: ResolvedWorkload[ScenarioT, ApplicationT, RunT, ResolvedT]
    execution_policy: ExecutionPolicy
    observation: ObservationSpec


class Block1Resolver(Generic[ScenarioT, ApplicationT, RunT, ResolvedT]):
    """One common resolver behind typed, YAML, and predefined ingestion.

    The predefined producer is the only callback allowed to return a
    SysPar-style compatibility value.  Its deserializer immediately converts
    that value into the same ``TestConfiguration`` used by the other paths.
    """

    def __init__(
        self,
        *,
        workload_resolver: Callable[
            [TestConfiguration[ScenarioT, ApplicationT]],
            ResolvedWorkload[ScenarioT, ApplicationT, RunT, ResolvedT],
        ],
        yaml_deserializer: Callable[
            [Path], tuple[TestConfiguration[ScenarioT, ApplicationT], WorkflowPolicy]
        ]
        | None = None,
        predefined_producer: Callable[
            [TestCaseSelectionCommand, WorkflowPolicy], object
        ]
        | None = None,
        predefined_deserializer: Callable[
            [object, WorkflowPolicy],
            tuple[TestConfiguration[ScenarioT, ApplicationT], WorkflowPolicy],
        ]
        | None = None,
    ) -> None:
        self._workload_resolver = workload_resolver
        self._yaml_deserializer = yaml_deserializer
        self._predefined_producer = predefined_producer
        self._predefined_deserializer = predefined_deserializer

    def resolve(
        self,
        request: TypedResolveRequest[ScenarioT, ApplicationT]
        | YamlResolveRequest
        | PredefinedResolveRequest,
    ) -> ResolveResult[ScenarioT, ApplicationT, RunT, ResolvedT]:
        if isinstance(request, TypedResolveRequest):
            test, policy = request.test, request.policy
            provenance = Block1Provenance(
                Block1SourceKind.TYPED,
                canonical_configuration_signature(test),
            )
        elif isinstance(request, YamlResolveRequest):
            if self._yaml_deserializer is None:
                raise TypeError("this resolver has no YAML deserializer")
            test, policy = self._yaml_deserializer(request.path)
            provenance = Block1Provenance(Block1SourceKind.YAML, str(request.path))
        elif isinstance(request, PredefinedResolveRequest):
            if (
                self._predefined_producer is None
                or self._predefined_deserializer is None
            ):
                raise TypeError("this resolver has no predefined-case producer")
            compatibility = self._predefined_producer(request.selection, request.policy)
            test, policy = self._predefined_deserializer(compatibility, request.policy)
            selection = request.selection
            provenance = Block1Provenance(
                Block1SourceKind.PREDEFINED,
                f"{selection.family}:"
                + ",".join(str(value) for value in selection.case_ids),
                selection.overrides,
            )
        else:
            raise TypeError("unsupported Block-1 resolve request")
        workload = replace(self._workload_resolver(test), provenance=provenance)
        return ResolveResult(
            workload=workload,
            execution_policy=policy.execution,
            observation=policy.observation,
        )


@dataclass(frozen=True, slots=True)
class TestWorkloadCase(Generic[ConfigT, WorkloadT]):
    """One workload policy referring to one immutable semantic PHY case."""

    test_id: str
    phy_case: ResolvedTestCase[ConfigT]
    workload: WorkloadT

    def __post_init__(self) -> None:
        if not self.test_id:
            raise ValueError("workload test ID cannot be empty")


def explain_case(resolved: ResolvedTestCase[object]) -> tuple[dict[str, object], ...]:
    """Return a stable, human-readable resolution trace for inspection tools."""

    steps = resolved.provenance.resolution_sequence
    return tuple(
        {
            "index": index,
            "rule": step.resolver,
            "version": step.resolver_version,
            "input_signature": step.input_signature,
            "output_signature": step.output_signature,
        }
        for index, step in enumerate(steps, start=1)
    )


def _validate_authored_source(value: object, kind: AuthoredSourceKind) -> None:
    if kind == AuthoredSourceKind.DOCUMENT:
        if not isinstance(value, Mapping):
            raise TypeError("document-authored cases require a mapping")
        return
    if not (is_dataclass(value) and not isinstance(value, type)):
        raise TypeError("compact authored cases require a typed dataclass row")
    names = {field.name.lower() for field in fields(value)}
    forbidden = {
        "system",
        "syspar",
        "resolved_configuration",
        "expanded_configuration",
        "final_configuration",
    }
    unexpected = names & forbidden
    if unexpected:
        raise ValueError(
            "persisted expanded configurations are not valid catalog rows: "
            + ", ".join(sorted(unexpected))
        )


__all__ = [
    "AuthoredSourceKind",
    "AuthoredTestCase",
    "Block1Resolver",
    "Block1Provenance",
    "Block1SourceKind",
    "GentvSpec",
    "NamedResolutionRule",
    "PerformanceExecutionPoint",
    "PerformanceSpec",
    "ObservationKind",
    "ObservationSpec",
    "PredefinedResolveRequest",
    "ResolvedTestCase",
    "ResolvedRunSpec",
    "ResolvedWorkload",
    "ResolveResult",
    "TestCaseIdentity",
    "TestCaseResolver",
    "TestCaseState",
    "TestCaseSelectionCommand",
    "TestConfiguration",
    "TestWorkloadCase",
    "TypedResolveRequest",
    "WorkflowPolicy",
    "YamlResolveRequest",
    "explain_case",
]

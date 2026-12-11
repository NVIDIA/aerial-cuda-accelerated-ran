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

"""Typed, channel-neutral GenTV resolution and materialization contracts."""

from __future__ import annotations

import hashlib
import importlib
import json
import pickle
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum, StrEnum
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Generic, Protocol, TypeVar, runtime_checkable

import numpy as np
import torch

from .artifact_value import (
    CapturedArtifact,
    capture_h5_artifacts,
    emit_captured_h5,
)
from .gentv_timing import gentv_timed_phase

ConfigT = TypeVar("ConfigT")
ExecutionT = TypeVar("ExecutionT")


class FrozenHostMapping(dict[object, object]):
    """Immutable concrete mapping retaining JSON and field compatibility."""

    __slots__ = ()

    def __init__(self, values: Mapping[object, object]) -> None:
        dict.__init__(self, values)

    def __getattr__(self, name: str) -> object:
        try:
            return self[name]
        except KeyError as error:
            raise AttributeError(name) from error

    def __setattr__(self, name: str, value: object) -> None:
        raise TypeError("host snapshot mappings are immutable")

    def _immutable(self, *args: object, **kwargs: object) -> None:
        del args, kwargs
        raise TypeError("host snapshot mappings are immutable")

    __setitem__ = _immutable
    __delitem__ = _immutable
    clear = _immutable
    pop = _immutable
    popitem = _immutable
    setdefault = _immutable
    update = _immutable
    __ior__ = _immutable

    def __reduce_ex__(self, protocol: int) -> tuple[object, tuple[object, ...]]:
        """Rebuild through the constructor instead of pickle ``SETITEMS``.

        The default reducer for a ``dict`` subclass restores entries through
        ``__setitem__``. That is correctly forbidden after construction, so
        worker-process results need an explicit constructor reduction to stay
        both serializable and immutable.
        """

        del protocol
        return type(self), (dict(self),)

    def __deepcopy__(self, memo: dict[int, object]) -> dict[object, object]:
        """Give writer-local transforms a mutable copy without exposing state."""

        identity = id(self)
        cached = memo.get(identity)
        if isinstance(cached, dict):
            return cached
        result: dict[object, object] = {}
        memo[identity] = result
        for key, value in self.items():
            result[deepcopy(key, memo)] = deepcopy(value, memo)
        return result


@dataclass(frozen=True, slots=True)
class ConfigurationOverride:
    """One ordered authored override applied by a configuration resolver."""

    path: str
    value: object
    source: str

    def __post_init__(self) -> None:
        if not self.path or not self.source:
            raise ValueError("configuration overrides require path and source")


@dataclass(frozen=True, slots=True)
class ConfigurationResolutionStep:
    """One immutable edge in an authored-to-native resolution sequence."""

    resolver: str
    resolver_version: int
    input_signature: str
    output_signature: str

    def __post_init__(self) -> None:
        if not self.resolver or not self.input_signature or not self.output_signature:
            raise ValueError("configuration resolution step is incomplete")
        if self.resolver_version < 1:
            raise ValueError("configuration resolver version must be positive")


@dataclass(frozen=True, slots=True)
class AuthoredGentvConfiguration(Generic[ConfigT]):
    """Immutable authored input before channel-local resolution."""

    family: str
    case_id: int
    value: ConfigT
    authored_source: str
    authored_identity: str
    ordered_overrides: tuple[ConfigurationOverride, ...] = ()
    schema: str = "lls.authored-gentv-configuration.v1"

    def __post_init__(self) -> None:
        if not self.family or not self.authored_source or not self.authored_identity:
            raise ValueError("authored configuration identity cannot be empty")
        if self.case_id < 0:
            raise ValueError("authored configuration case must be nonnegative")

    def resolve(
        self,
        value: ExecutionT,
        *,
        resolver: str,
        resolver_version: int = 1,
    ) -> ResolvedGentvConfiguration[ExecutionT]:
        """Record one deterministic authored-to-resolved transition."""

        authored_signature = canonical_configuration_signature(self.value)
        resolved_signature = canonical_configuration_signature(value)
        return ResolvedGentvConfiguration(
            value,
            ConfigurationProvenance(
                family=self.family,
                case_id=self.case_id,
                authored_source=self.authored_source,
                authored_identity=self.authored_identity,
                authored_signature=authored_signature,
                resolver=resolver,
                resolver_version=int(resolver_version),
                ordered_overrides=self.ordered_overrides,
                resolution_sequence=(
                    ConfigurationResolutionStep(
                        resolver=resolver,
                        resolver_version=int(resolver_version),
                        input_signature=authored_signature,
                        output_signature=resolved_signature,
                    ),
                ),
                resolved_signature=resolved_signature,
            ),
        )


@dataclass(frozen=True, slots=True)
class ConfigurationProvenance:
    """Canonical identity of an authored-to-resolved configuration."""

    family: str
    case_id: int
    authored_source: str
    authored_identity: str
    authored_signature: str
    resolver: str
    resolver_version: int
    ordered_overrides: tuple[ConfigurationOverride, ...]
    resolution_sequence: tuple[ConfigurationResolutionStep, ...]
    resolved_signature: str
    schema: str = "lls.configuration-provenance.v1"

    def __post_init__(self) -> None:
        if not all(
            (
                self.family,
                self.authored_source,
                self.authored_identity,
                self.authored_signature,
                self.resolver,
                self.resolved_signature,
            )
        ):
            raise ValueError("configuration provenance identities cannot be empty")
        if self.case_id < 0 or self.resolver_version < 1:
            raise ValueError("configuration provenance version/case is invalid")
        if not self.resolution_sequence:
            raise ValueError("configuration resolution sequence cannot be empty")
        final = self.resolution_sequence[-1]
        if (
            final.resolver != self.resolver
            or final.resolver_version != self.resolver_version
            or final.output_signature != self.resolved_signature
        ):
            raise ValueError("configuration resolution sequence is inconsistent")


@dataclass(frozen=True, slots=True)
class ResolvedGentvConfiguration(Generic[ConfigT]):
    """Typed resolved configuration paired with immutable provenance."""

    value: ConfigT
    provenance: ConfigurationProvenance


class ArtifactKind(StrEnum):
    CONFIGURATION = "configuration-yaml"
    UE_CUPHY = "ue-cuphy"
    GNB_CUPHY = "gnb-cuphy"
    FAPI = "fapi"


@dataclass(frozen=True, slots=True)
class ArtifactDeclaration:
    """One required artifact path and its channel-neutral semantic role."""

    kind: ArtifactKind
    path: Path
    media_type: str | None = None

    def __post_init__(self) -> None:
        media_type = self.media_type
        if media_type is None:
            media_type = (
                "application/yaml; charset=utf-8"
                if self.kind == ArtifactKind.CONFIGURATION
                else "application/x-hdf5"
            )
            object.__setattr__(self, "media_type", media_type)
        if not media_type:
            raise ValueError("artifact declaration media type cannot be empty")


@dataclass(frozen=True, slots=True)
class ArtifactOmission:
    """An intentional absence in a family artifact contract."""

    kind: ArtifactKind
    reason: str

    def __post_init__(self) -> None:
        if not self.reason:
            raise ValueError("artifact omission requires a reason")


@dataclass(frozen=True, slots=True)
class ArtifactInventory:
    """Fail-closed artifact names/cardinality for one resolved case."""

    family: str
    case_id: int
    declarations: tuple[ArtifactDeclaration, ...]
    omissions: tuple[ArtifactOmission, ...] = ()
    schema: str = "lls.gentv-artifact-inventory.v1"

    def __post_init__(self) -> None:
        paths = tuple(item.path for item in self.declarations)
        if len(paths) != len(set(paths)):
            raise ValueError("artifact inventory paths must be unique")
        declared_kinds = {item.kind for item in self.declarations}
        omitted_kinds = {item.kind for item in self.omissions}
        if len(omitted_kinds) != len(self.omissions):
            raise ValueError("artifact omission kinds must be unique")
        if declared_kinds & omitted_kinds:
            raise ValueError("an artifact kind cannot be declared and omitted")
        uncovered = set(ArtifactKind) - declared_kinds - omitted_kinds
        if uncovered:
            names = tuple(sorted(item.value for item in uncovered))
            raise ValueError(f"artifact inventory has undeclared kinds {names}")
        if not self.family or self.case_id < 0:
            raise ValueError("artifact inventory identity is invalid")

    def validate(self, artifacts: tuple[CapturedArtifact, ...]) -> None:
        expected = tuple(item.path for item in self.declarations)
        actual = tuple(item.path for item in artifacts)
        if len(actual) != len(set(actual)):
            raise ValueError("materialization emitted duplicate artifact paths")
        if actual != expected:
            missing = tuple(str(path) for path in expected if path not in actual)
            unexpected = tuple(str(path) for path in actual if path not in expected)
            raise ValueError(
                f"artifact inventory mismatch: missing={missing}, "
                f"unexpected={unexpected}, "
                f"expected_order={tuple(map(str, expected))}, "
                f"actual_order={tuple(map(str, actual))}"
            )
        media_mismatches = tuple(
            (
                str(declaration.path),
                declaration.media_type,
                artifact.media_type,
            )
            for declaration, artifact in zip(self.declarations, artifacts, strict=True)
            if declaration.media_type != artifact.media_type
        )
        if media_mismatches:
            raise ValueError(f"artifact inventory media mismatch: {media_mismatches}")


@dataclass(frozen=True, slots=True)
class GentvArtifactProjection:
    """Immutable serialized artifact payloads ready for terminal sinks."""

    provenance: ConfigurationProvenance
    inventory: ArtifactInventory
    artifacts: tuple[CapturedArtifact, ...]
    schema: str = "lls.gentv-artifact-projection.v1"

    def __post_init__(self) -> None:
        self.inventory.validate(self.artifacts)


@dataclass(frozen=True, slots=True)
class DeferredGentvArtifactProjection:
    """CPU-owned artifact request consumed by the bounded writer pipeline.

    ``payload`` is an opaque in-band pickle rather than a live tensor graph.
    PyTorch's multiprocessing reducer otherwise creates one shared-memory
    object per tensor while returning the projection from a spawned GPU
    worker.  Large ULMIX results contain enough independent tensor storages to
    exhaust that transport even when the byte capacity of ``/dev/shm`` is
    ample.  Serializing once in Block 2 keeps the process boundary bounded to
    one ordinary byte payload; Block 3 restores the original typed graph
    before invoking the artifact writer.
    """

    provenance: ConfigurationProvenance
    inventory: ArtifactInventory
    renderer_module: str
    renderer_function: str
    output_root: Path
    payload: bytes
    schema: str = "lls.deferred-gentv-artifact-projection.v1"

    def __post_init__(self) -> None:
        if not self.renderer_module or not self.renderer_function:
            raise ValueError("deferred artifact renderer must be named")


@dataclass(frozen=True, slots=True)
class GentvHostProjection:
    """Small immutable capabilities exposed after numerical acceptance.

    A projection deliberately has no generic ``execution`` or ``accepted``
    escape hatch.  Channels must declare exactly which post-processing values
    they need, and GenTV-only execution therefore retains serialized bytes and
    scalar disposition/summary data rather than a second numerical graph.
    """

    case_id: int
    artifacts: GentvArtifactProjection | DeferredGentvArtifactProjection | None = None
    compliance: object | None = None
    disposition: object | None = None
    summary: object | None = None
    family: str | None = None
    schema: str = "lls.gentv-host-projection.v2"


CapabilityProjector = Callable[[object, object], object]


@runtime_checkable
class GentvMaterializationCase(Protocol[ExecutionT]):
    case_id: int

    @property
    def resolved_configuration(self) -> ResolvedGentvConfiguration[object]: ...

    def artifact_inventory(self, output_root: Path | str) -> ArtifactInventory: ...

    def emit_tv(self, execution: ExecutionT, output_root: Path | str) -> object: ...


@dataclass(frozen=True, slots=True)
class WorkflowGentvMaterializationCase(Generic[ExecutionT]):
    """Adapt an accepted slot workflow to the same materialization contract."""

    case_id: int
    resolved_configuration: ResolvedGentvConfiguration[object]
    inventory: ArtifactInventory
    renderer: Callable[[ExecutionT, object], object]

    def artifact_inventory(self, output_root: Path | str) -> ArtifactInventory:
        del output_root
        return self.inventory

    def emit_tv(self, execution: ExecutionT, output_root: Path | str) -> object:
        del output_root
        accepted = getattr(execution, "accepted", None)
        if accepted is None:
            raise TypeError("workflow execution has no accepted result")
        return self.renderer(execution, accepted)


class FilesystemArtifactSink:
    """The only generic GenTV sink allowed to mutate the filesystem."""

    def emit(self, projection: GentvArtifactProjection) -> tuple[Path, ...]:
        return emit_captured_h5(projection.artifacts)


def canonical_configuration_signature(value: object) -> str:
    """Hash a deterministic plain projection of a resolved configuration."""

    payload = json.dumps(
        _signature_value(value), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def resolved_configuration(
    *,
    family: str,
    case_id: int,
    value: ConfigT,
    authored_source: str,
    authored_identity: str,
    resolver: str,
    resolver_version: int = 1,
    ordered_overrides: tuple[ConfigurationOverride, ...] = (),
) -> ResolvedGentvConfiguration[ConfigT]:
    authored = AuthoredGentvConfiguration(
        family=family,
        case_id=int(case_id),
        value=value,
        authored_source=authored_source,
        authored_identity=authored_identity,
        ordered_overrides=tuple(ordered_overrides),
    )
    return authored.resolve(
        value,
        resolver=resolver,
        resolver_version=resolver_version,
    )


def derived_configuration(
    parent: ResolvedGentvConfiguration[object],
    value: ConfigT,
    *,
    resolver: str,
    resolver_version: int = 1,
) -> ResolvedGentvConfiguration[ConfigT]:
    """Resolve a native typed view while retaining authored ancestry."""

    provenance = parent.provenance
    resolved_signature = canonical_configuration_signature(value)
    step = ConfigurationResolutionStep(
        resolver=resolver,
        resolver_version=int(resolver_version),
        input_signature=provenance.resolved_signature,
        output_signature=resolved_signature,
    )
    return ResolvedGentvConfiguration(
        value,
        ConfigurationProvenance(
            family=provenance.family,
            case_id=provenance.case_id,
            authored_source=provenance.authored_source,
            authored_identity=provenance.authored_identity,
            authored_signature=provenance.authored_signature,
            resolver=resolver,
            resolver_version=int(resolver_version),
            ordered_overrides=provenance.ordered_overrides,
            resolution_sequence=(*provenance.resolution_sequence, step),
            resolved_signature=resolved_signature,
        ),
    )


def materialize_case_projection(
    case: GentvMaterializationCase[ExecutionT],
    execution: ExecutionT,
    output_root: Path | str,
) -> GentvArtifactProjection:
    """Render once into immutable memory and validate before any file write."""

    resolved = case.resolved_configuration
    inventory = case.artifact_inventory(output_root)
    with capture_h5_artifacts() as captured:
        case.emit_tv(execution, output_root)
    return GentvArtifactProjection(
        provenance=resolved.provenance,
        inventory=inventory,
        artifacts=_coalesce_captured_artifacts(tuple(captured)),
    )


def materialize_host_projection(
    case: GentvMaterializationCase[ExecutionT],
    observation: object,
    output_root: Path | str,
    *,
    include_artifacts: bool,
    compliance_projector: CapabilityProjector | None = None,
    disposition_projector: CapabilityProjector | None = None,
    summary_projector: CapabilityProjector | None = None,
) -> GentvHostProjection:
    """Create only the declared immutable catalog observer capabilities."""

    execution = getattr(observation, "execution", None)
    accepted = getattr(observation, "accepted", None)
    if execution is None or accepted is None:
        raise TypeError("GenTV materialization requires a committed observation")
    artifacts = None
    if include_artifacts:
        with gentv_timed_phase(int(case.case_id), "artifact_render"):
            resolved = case.resolved_configuration
            inventory = case.artifact_inventory(output_root)
            with capture_h5_artifacts() as captured:
                case.emit_tv(execution, output_root)
            artifacts = GentvArtifactProjection(
                resolved.provenance,
                inventory,
                _coalesce_captured_artifacts(tuple(captured)),
            )
    with gentv_timed_phase(int(case.case_id), "capability_projection"):
        compliance = _project_capability(compliance_projector, execution, accepted)
        disposition = _project_capability(disposition_projector, execution, accepted)
        summary = _project_capability(summary_projector, execution, accepted)
    resolved = getattr(case, "resolved_configuration", None)
    provenance = getattr(resolved, "provenance", None)
    return GentvHostProjection(
        case_id=int(case.case_id),
        artifacts=artifacts,
        compliance=compliance,
        disposition=disposition,
        summary=summary,
        family=getattr(provenance, "family", None),
    )


def materialize_workflow_host_projection(
    observation: object,
    *,
    case_id: int,
    resolved: ResolvedGentvConfiguration[object],
    inventory: ArtifactInventory,
    include_artifacts: bool,
    renderer: Callable[[object, object], object],
    deferred_renderer: tuple[str, str] | None = None,
    deferred_output_root: Path | str = Path("."),
    compliance_projector: CapabilityProjector | None = None,
    disposition_projector: CapabilityProjector | None = None,
    summary_projector: CapabilityProjector | None = None,
) -> GentvHostProjection:
    """Materialize only declared typed-workflow observer capabilities."""

    case = WorkflowGentvMaterializationCase(
        case_id=int(case_id),
        resolved_configuration=resolved,
        inventory=inventory,
        renderer=renderer,
    )
    execution = getattr(observation, "execution", None)
    accepted = getattr(observation, "accepted", None)
    if execution is None or accepted is None:
        raise TypeError("GenTV materialization requires a committed observation")

    # A slot execution also owns its prepared workflow, runtime lease, trace
    # bindings, and plan state.  Those objects are intentionally outside the
    # observer capability and can contain very large cyclic graphs.  The
    # default path renders its already-frozen requests into immutable bytes.
    # High-volume mixed-slot workflows instead snapshot the accepted value to
    # CPU here and let the bounded Block-3 writer pool perform the rendering.
    # Both paths preserve the typed accepted shape required by legacy writers.
    artifacts = None
    if include_artifacts and deferred_renderer is not None:
        with gentv_timed_phase(int(case_id), "artifact_snapshot"):
            snapshot = host_snapshot_graph(accepted)
            artifacts = DeferredGentvArtifactProjection(
                provenance=resolved.provenance,
                inventory=inventory,
                renderer_module=deferred_renderer[0],
                renderer_function=deferred_renderer[1],
                output_root=Path(deferred_output_root),
                payload=pickle.dumps(snapshot, protocol=pickle.HIGHEST_PROTOCOL),
            )
    elif include_artifacts:
        with gentv_timed_phase(int(case_id), "artifact_render"):
            with capture_h5_artifacts() as captured:
                case.emit_tv(execution, Path("."))
            artifacts = GentvArtifactProjection(
                resolved.provenance,
                inventory,
                _coalesce_captured_artifacts(tuple(captured)),
            )
    with gentv_timed_phase(int(case_id), "capability_projection"):
        compliance = _project_capability(compliance_projector, execution, accepted)
        disposition = _project_capability(disposition_projector, execution, accepted)
        summary = _project_capability(summary_projector, execution, accepted)
    return GentvHostProjection(
        case_id=int(case_id),
        artifacts=artifacts,
        compliance=compliance,
        disposition=disposition,
        summary=summary,
        family=resolved.provenance.family,
    )


def _project_capability(
    projector: CapabilityProjector | None,
    execution: object,
    accepted: object,
) -> object | None:
    """Freeze one declared capability without retaining its live source."""

    if projector is None:
        return None
    return host_snapshot_graph(projector(execution, accepted))


def _coalesce_captured_artifacts(
    artifacts: tuple[CapturedArtifact, ...],
) -> tuple[CapturedArtifact, ...]:
    """Collapse legacy repeated destinations to one deterministic final image.

    Historical channel writers sometimes authored the same path more than
    once and relied on filesystem truncation, so the last payload won while
    the path retained its first position in the output sequence.  Preserve
    that result before enforcing the one-write artifact inventory.
    """

    by_path: dict[Path, CapturedArtifact] = {}
    media_types: dict[Path, str] = {}
    for artifact in artifacts:
        previous_media_type = media_types.get(artifact.path)
        if (
            previous_media_type is not None
            and previous_media_type != artifact.media_type
        ):
            raise ValueError(
                f"repeated artifact path changes media type: {artifact.path}"
            )
        media_types[artifact.path] = artifact.media_type
        by_path[artifact.path] = artifact
    return tuple(by_path.values())


def render_deferred_artifact_projection(
    deferred: DeferredGentvArtifactProjection,
) -> GentvArtifactProjection:
    """Render one CPU snapshot inside the bounded Block-3 writer pool."""

    module = importlib.import_module(deferred.renderer_module)
    renderer = getattr(module, deferred.renderer_function)
    with gentv_timed_phase(deferred.inventory.case_id, "artifact_render"):
        with capture_h5_artifacts() as captured:
            renderer(deferred.output_root, pickle.loads(deferred.payload))
    return GentvArtifactProjection(
        deferred.provenance,
        deferred.inventory,
        _coalesce_captured_artifacts(tuple(captured)),
    )


def declared_artifact_inventory(
    family: str,
    case_id: int,
    paths: tuple[Path, ...],
    *,
    omissions: tuple[ArtifactOmission, ...] = (),
) -> ArtifactInventory:
    """Build a strict inventory from a typed workflow's authored path plan."""

    declarations = []
    for path in paths:
        name = path.name
        if name.endswith(".yaml"):
            kind = ArtifactKind.CONFIGURATION
        elif "_UE_CUPHY_" in name:
            kind = ArtifactKind.UE_CUPHY
        elif "_gNB_CUPHY_" in name:
            kind = ArtifactKind.GNB_CUPHY
        elif "_gNB_FAPI_" in name:
            kind = ArtifactKind.FAPI
        else:
            raise ValueError(f"cannot classify GenTV artifact path {path}")
        declarations.append(ArtifactDeclaration(kind, path))
    covered = {item.kind for item in declarations} | {item.kind for item in omissions}
    completed = tuple(omissions) + tuple(
        ArtifactOmission(
            kind,
            "the accepted authored path plan declares no artifact of this kind",
        )
        for kind in ArtifactKind
        if kind not in covered
    )
    return ArtifactInventory(
        family=family,
        case_id=int(case_id),
        declarations=tuple(declarations),
        omissions=completed,
    )


def _clone_host_snapshot_container(
    item: object,
    identity: int,
    memo: dict[int, object],
    clone: Callable[[object], object],
) -> object:
    """Clone container, record, or fallback values using the original recursive callback and memo."""
    if isinstance(item, tuple):
        result = tuple((clone(value) for value in item))
        memo[identity] = result
        return result
    if isinstance(item, list):
        result = tuple((clone(value) for value in item))
        memo[identity] = result
        return result
    if isinstance(item, Mapping):
        result = dict.__new__(FrozenHostMapping)
        memo[identity] = result
        for key, current in item.items():
            dict.__setitem__(result, clone(key), clone(current))
        return result
    if isinstance(item, (set, frozenset)):
        result = frozenset((clone(value) for value in item))
        memo[identity] = result
        return result
    if isinstance(item, SimpleNamespace):
        result = SimpleNamespace()
        memo[identity] = result
        for name, current in vars(item).items():
            setattr(result, name, clone(current))
        return result
    if is_dataclass(item) and (not isinstance(item, type)):
        return _clone_host_snapshot_dataclass(
            item=item, identity=identity, memo=memo, clone=clone
        )
    attributes = getattr(item, "__dict__", None)
    if isinstance(attributes, Mapping):
        result = object.__new__(type(item))
        memo[identity] = result
        for name, current in attributes.items():
            object.__setattr__(result, name, clone(current))
        return result
    result = deepcopy(item)
    memo[identity] = result
    return result


def _clone_host_snapshot_dataclass(
    item: object,
    identity: int,
    memo: dict[int, object],
    clone: Callable[[object], object],
) -> object:
    """Clone declared fields and extra attributes after publishing the dataclass in the shared memo."""
    result = object.__new__(type(item))
    memo[identity] = result
    for field in fields(item):
        object.__setattr__(result, field.name, clone(getattr(item, field.name)))
    attributes = getattr(item, "__dict__", None)
    if isinstance(attributes, Mapping):
        field_names = {field.name for field in fields(item)}
        for name, current in attributes.items():
            if name not in field_names:
                object.__setattr__(result, name, clone(current))
    return result


def host_snapshot_graph(value: ConfigT) -> ConfigT:
    """Clone a result graph to CPU while preserving its public typed shape."""

    memo: dict[int, object] = {}

    def clone(item: object) -> object:
        identity = id(item)
        if identity in memo:
            return memo[identity]
        # Enum members are immutable singleton values.  In particular,
        # string-backed members expose a ``__dict__`` but cannot be rebuilt
        # with ``object.__new__``; preserving the member also preserves the
        # public typed shape of the committed host projection.
        if isinstance(item, Enum):
            return item
        if isinstance(item, torch.Tensor):
            result = item.detach().cpu().clone()
            memo[identity] = result
            return result
        if isinstance(item, np.ndarray):
            result = np.frombuffer(
                np.ascontiguousarray(item).tobytes(), dtype=item.dtype
            ).reshape(item.shape)
            memo[identity] = result
            return result
        return _clone_host_snapshot_container(
            item=item, identity=identity, memo=memo, clone=clone
        )

    return clone(value)  # type: ignore[return-value]


def _signature_value(value: object) -> object:
    if isinstance(value, torch.Tensor):
        return {
            "dtype": str(value.dtype),
            "shape": tuple(value.shape),
            "value": _signature_value(value.detach().cpu().tolist()),
        }
    if isinstance(value, np.ndarray):
        return {
            "dtype": str(value.dtype),
            "shape": value.shape,
            "value": _signature_value(value.tolist()),
        }
    if isinstance(value, Mapping):
        return {
            str(key): _signature_value(item)
            for key, item in value.items()
            if str(key) != "matlabRngStream"
        }
    if isinstance(value, (tuple, list)):
        return [_signature_value(item) for item in value]
    if is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _signature_value(getattr(value, field.name))
            for field in fields(value)
            if field.name
            not in {
                "configuration_provenance",
                "provenance",
                "resolution",
                "artifact_reference_requested",
            }
        }
    if isinstance(value, complex):
        return {"real": value.real, "imag": value.imag}
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


__all__ = [
    "ArtifactDeclaration",
    "ArtifactInventory",
    "ArtifactKind",
    "ArtifactOmission",
    "AuthoredGentvConfiguration",
    "ConfigurationOverride",
    "ConfigurationProvenance",
    "ConfigurationResolutionStep",
    "FilesystemArtifactSink",
    "FrozenHostMapping",
    "DeferredGentvArtifactProjection",
    "GentvArtifactProjection",
    "GentvHostProjection",
    "GentvMaterializationCase",
    "ResolvedGentvConfiguration",
    "WorkflowGentvMaterializationCase",
    "canonical_configuration_signature",
    "declared_artifact_inventory",
    "derived_configuration",
    "host_snapshot_graph",
    "materialize_case_projection",
    "materialize_host_projection",
    "materialize_workflow_host_projection",
    "resolved_configuration",
    "render_deferred_artifact_projection",
]

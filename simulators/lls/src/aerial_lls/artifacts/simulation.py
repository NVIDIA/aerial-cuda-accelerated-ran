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

"""Programmatic PUSCH artifact emission at an explicit host boundary."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Iterable,
    Protocol,
    TypeVar,
    runtime_checkable,
)

from aerial_lls.artifacts.pusch_cuphy import write_pusch_ue_cuphy
from aerial_lls.artifacts.pusch_fapi import write_pusch_fapi_core
from aerial_lls.artifacts.pusch_gnb import write_pusch_gnb_core
from aerial_lls.artifacts.serialization.hdf5_write_nv import (
    CapturedH5Artifact,
    capture_h5_artifacts,
    emit_captured_h5,
)
from aerial_lls.runtime import (
    ArtifactDeclaration,
    ArtifactInventory,
    ArtifactKind,
    ArtifactOmission,
    DeferredArtifactRequest,
)
from aerial_lls.runtime.observer import (
    AcceptedResultObserver,
    CallableAcceptedResultObserver,
    PostAcceptanceObservation,
    observe_accepted_result,
)

if TYPE_CHECKING:
    from aerial_lls.sim.result import PuschResult, RunResult


ResultT = TypeVar("ResultT")
EmissionT = TypeVar("EmissionT")
ArtifactRenderer = Callable[..., object]
_ARTIFACT_RENDERERS: dict[str, ArtifactRenderer] = {}


def register_artifact_renderer(kind: str, renderer: ArtifactRenderer) -> None:
    if not kind:
        raise ValueError("artifact renderer kind must not be empty")
    previous = _ARTIFACT_RENDERERS.get(kind)
    if previous is not None and previous is not renderer:
        raise ValueError(f"artifact renderer {kind!r} is already registered")
    _ARTIFACT_RENDERERS[kind] = renderer


@dataclass(frozen=True, slots=True)
class ArtifactBinding:
    name: str
    producer: str
    consumer: str
    axes: tuple[str, ...]
    comparison_policy: str
    legacy_name: str | None = None
    schema: str = "lls.artifact-binding.v1"

    def __post_init__(self) -> None:
        if not all((self.name, self.producer, self.consumer, self.comparison_policy)):
            raise ValueError("artifact binding identities must not be empty")


@dataclass(frozen=True, slots=True)
class TracePolicy:
    bindings: tuple[ArtifactBinding, ...] = ()
    retain_for_retry: bool = False
    schema: str = "lls.trace-policy.v1"


@dataclass(frozen=True, slots=True)
class ImmutableTraceView:
    """Immutable identity/value list retained only after numerical commit."""

    result_generation: int
    values: tuple[tuple[ArtifactBinding, object], ...]
    schema: str = "lls.immutable-trace-view.v1"

    def __post_init__(self) -> None:
        if self.result_generation < 0:
            raise ValueError("trace result generation must be nonnegative")
        names = tuple(binding.name for binding, _value in self.values)
        if len(names) != len(set(names)):
            raise ValueError("trace bindings must be unique")


@dataclass(frozen=True, slots=True)
class ArtifactEmissionResult:
    sink: str
    succeeded: bool
    value: object | None = None
    error: str | None = None
    schema: str = "lls.artifact-emission-result.v1"

    def __post_init__(self) -> None:
        if not self.sink:
            raise ValueError("artifact emission result requires a sink identity")
        if self.succeeded == (self.error is not None):
            raise ValueError("artifact emission success/error state is inconsistent")


@runtime_checkable
class ArtifactSink(Protocol[ResultT, EmissionT]):
    """Explicit host-side observer of an accepted numerical result."""

    def emit(self, result: ResultT) -> EmissionT: ...


@dataclass(frozen=True, slots=True)
class CallableArtifactSink[ResultT, EmissionT]:
    """Adapt an existing artifact writer without coupling it to a plan."""

    writer: Callable[[ResultT], EmissionT]

    def emit(self, result: ResultT) -> EmissionT:
        return self.writer(result)


def emit_to_sinks[ResultT](
    result: ResultT,
    sinks: tuple[ArtifactSink[ResultT, object], ...],
) -> tuple[object, ...]:
    """Materialize artifacts only after numerical execution has returned."""

    return tuple(sink.emit(result) for sink in sinks)


def emit_to_sinks_observed[ResultT](
    result: ResultT,
    sinks: tuple[ArtifactSink[ResultT, object], ...],
) -> tuple[ArtifactEmissionResult, ...]:
    """Record observer failures without altering an already committed result."""

    outcomes = []
    for sink in sinks:
        identity = f"{type(sink).__module__}.{type(sink).__qualname__}"
        try:
            value = sink.emit(result)
        except Exception as error:  # observer status, never numerical rollback
            outcomes.append(
                ArtifactEmissionResult(
                    identity, False, error=f"{type(error).__name__}: {error}"
                )
            )
        else:
            outcomes.append(ArtifactEmissionResult(identity, True, value=value))
    return tuple(outcomes)


def emit_artifact_sequence(
    artifacts: Iterable[CapturedH5Artifact | DeferredArtifactRequest],
) -> tuple[Path, ...]:
    """Render and persist one post-numerical sequence of artifact requests."""

    return emit_captured_h5(render_artifact_sequence(artifacts))


def render_artifact_sequence(
    artifacts: Iterable[CapturedH5Artifact | DeferredArtifactRequest],
) -> tuple[CapturedH5Artifact, ...]:
    """Render deferred requests into immutable bytes without filesystem mutation."""

    artifacts = tuple(artifacts)
    if any(
        not isinstance(value, (CapturedH5Artifact, DeferredArtifactRequest))
        for value in artifacts
    ):
        raise TypeError("artifact sequence contains an unsupported request")
    captured: list[CapturedH5Artifact] = []
    for request in artifacts:
        if isinstance(request, CapturedH5Artifact):
            captured.append(request)
            continue
        try:
            renderer = _ARTIFACT_RENDERERS[request.kind]
        except KeyError as _unused_error:
            import importlib

            module = request.kind.partition(".")[0]
            try:
                importlib.import_module(f"aerial_lls.artifacts.{module}")
                renderer = _ARTIFACT_RENDERERS[request.kind]
            except (ImportError, KeyError) as load_error:
                raise RuntimeError(
                    f"no artifact renderer is registered for {request.kind!r}"
                ) from load_error
        with capture_h5_artifacts() as rendered:
            renderer(
                *request.arguments,
                **dict(request.keyword_arguments),
            )
        captured.extend(rendered)
    return tuple(captured)


def emit_captured_artifacts(result: object) -> tuple[Path, ...]:
    """Persist H5 images captured by a composite compatibility adapter."""

    artifacts = getattr(result, "artifacts", None)
    if artifacts is None:
        raise TypeError("result does not expose captured H5 artifacts")
    return emit_artifact_sequence(artifacts)


def _runsim_fapi_declarations(
    snapshot: Any,
    output_root: Path | None,
) -> list[ArtifactDeclaration]:
    """Resolve RUNSIM FAPI naming and place optional YAML before its HDF5."""

    declarations = []
    gen_tv = snapshot.gen_tv
    name = str(gen_tv.TVname)
    name = (
        name.replace("_cuphy_", "_fapi_")
        if "TV_cuphy_" in name
        else f"{name}_{snapshot.node}_FAPI_s{snapshot.slot_index}"
    )
    path = Path(gen_tv.tvDirName) / f"{name}.h5"
    if getattr(gen_tv, "FAPIyaml", 0):
        yaml_path = path.with_suffix(".yaml")
        if output_root is not None and not yaml_path.is_absolute():
            yaml_path = Path(output_root) / yaml_path
        declarations.append(
            ArtifactDeclaration(
                ArtifactKind.CONFIGURATION,
                yaml_path,
            )
        )
    if output_root is not None and not path.is_absolute():
        path = Path(output_root) / path
    declarations.append(ArtifactDeclaration(ArtifactKind.FAPI, path))
    return declarations


def _artifact_request_declarations(
    request: CapturedH5Artifact | DeferredArtifactRequest,
    output_root: Path | None,
) -> list[ArtifactDeclaration]:
    """Resolve one request's paths, retaining auxiliary YAML before its HDF5."""

    if isinstance(request, CapturedH5Artifact):
        path = request.path
        kind = _artifact_kind_from_path(path)
    elif request.kind == "pdsch.ue":
        snapshot = request.arguments[0]
        path = Path(snapshot.tvDirName) / f"{snapshot.TVname}.h5"
        kind = ArtifactKind.UE_CUPHY
    elif request.kind == "runsim.fapi":
        return _runsim_fapi_declarations(request.arguments[0], output_root)
    elif request.kind.startswith("runsim."):
        path = Path(request.arguments[0])
        if request.kind.endswith("_ue"):
            kind = ArtifactKind.UE_CUPHY
        elif request.kind.endswith("_gnb"):
            kind = ArtifactKind.GNB_CUPHY
        else:
            kind = _artifact_kind_from_path(path)
    else:
        if len(request.arguments) < 2:
            raise ValueError(f"artifact request {request.kind!r} has no path identity")
        path = Path(request.arguments[0]) / f"{request.arguments[1]}.h5"
        kind = (
            ArtifactKind.UE_CUPHY
            if request.kind.endswith(".ue")
            else ArtifactKind.GNB_CUPHY
        )
    if output_root is not None and not path.is_absolute():
        path = Path(output_root) / path
    return [ArtifactDeclaration(kind, path)]


def _deduplicate_artifact_declarations(
    declarations: list[ArtifactDeclaration],
) -> list[ArtifactDeclaration]:
    """Preserve path order while rejecting conflicting semantic kinds."""

    unique_declarations: dict[Path, ArtifactDeclaration] = {}
    for declaration in declarations:
        previous = unique_declarations.get(declaration.path)
        if previous is not None and previous.kind != declaration.kind:
            raise ValueError(
                f"repeated artifact path changes semantic kind: {declaration.path}"
            )
        unique_declarations[declaration.path] = declaration
    return list(unique_declarations.values())


def request_artifact_inventory(
    family: str,
    case_id: int,
    requests: tuple[CapturedH5Artifact | DeferredArtifactRequest, ...],
    *,
    configuration_path: Path | None = None,
    output_root: Path | None = None,
    omissions: tuple[ArtifactOmission, ...] = (),
) -> ArtifactInventory:
    """Resolve the path plan carried by typed deferred artifact requests."""

    declarations = []
    if configuration_path is not None:
        declarations.append(
            ArtifactDeclaration(ArtifactKind.CONFIGURATION, configuration_path)
        )
    for request in requests:
        declarations.extend(_artifact_request_declarations(request, output_root))
    declarations = _deduplicate_artifact_declarations(declarations)
    covered = {item.kind for item in declarations} | {item.kind for item in omissions}
    completed_omissions = tuple(omissions) + tuple(
        ArtifactOmission(
            kind,
            "the accepted deferred artifact plan declares no artifact of this kind",
        )
        for kind in ArtifactKind
        if kind not in covered
    )
    return ArtifactInventory(
        family=family,
        case_id=int(case_id),
        declarations=tuple(declarations),
        omissions=completed_omissions,
    )


def _artifact_kind_from_path(path: Path) -> ArtifactKind:
    name = path.name
    if "_UE_CUPHY_" in name:
        return ArtifactKind.UE_CUPHY
    if "_gNB_FAPI_" in name or "_fapi_" in name:
        return ArtifactKind.FAPI
    if "_gNB_CUPHY_" in name:
        return ArtifactKind.GNB_CUPHY
    if "TV_cuphy_" in name:
        return ArtifactKind.GNB_CUPHY
    raise ValueError(f"cannot classify deferred artifact path {path}")


@dataclass(frozen=True, slots=True)
class PuschArtifacts:
    """Paths emitted for one LLS PUSCH TV."""

    ue_cuphy: Path
    gnb_cuphy: Path
    gnb_fapi: Path


def _pusch_view(result: PuschResult | RunResult) -> PuschResult:
    from aerial_lls.sim.result import PuschResult

    if isinstance(result, PuschResult):
        return result
    view = result.pusch
    if view is None:
        raise ValueError("the run result does not contain PUSCH")
    return view


def emit_pusch(
    result: PuschResult | RunResult,
    output_root: Path | str,
) -> PuschArtifacts:
    """Emit the accepted PUSCH UE, gNB, and FAPI H5 artifacts."""

    view = _pusch_view(result)
    output = Path(output_root) / "GPU_test_input"
    workflow = view._workflow
    config = view._config
    return PuschArtifacts(
        ue_cuphy=write_pusch_ue_cuphy(
            destination=output / "TVnr_7201_PUSCH_UE_CUPHY_s0p0.h5",
            config=config,
            payload=workflow.payload,
            result=workflow.transmit,
        ),
        gnb_cuphy=write_pusch_gnb_core(
            output / "TVnr_7201_PUSCH_gNB_CUPHY_s0p0.h5", config, workflow
        ),
        gnb_fapi=write_pusch_fapi_core(
            output / "TVnr_7201_gNB_FAPI_s0.h5", config, workflow
        ),
    )


__all__ = [
    "ArtifactBinding",
    "ArtifactEmissionResult",
    "ArtifactSink",
    "AcceptedResultObserver",
    "CallableAcceptedResultObserver",
    "CallableArtifactSink",
    "CapturedH5Artifact",
    "ImmutableTraceView",
    "PuschArtifacts",
    "PostAcceptanceObservation",
    "TracePolicy",
    "emit_pusch",
    "emit_artifact_sequence",
    "render_artifact_sequence",
    "request_artifact_inventory",
    "emit_captured_artifacts",
    "emit_to_sinks",
    "emit_to_sinks_observed",
    "observe_accepted_result",
    "register_artifact_renderer",
]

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

"""Registered GenTV/compliance execution and common Block-3 completion."""

from __future__ import annotations

import importlib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable as _Callable

from aerial_lls.runtime import (
    DeferredGentvArtifactProjection,
    ExecutionPolicy,
    FilesystemArtifactSink,
    GentvArtifactProjection,
    GentvHostProjection,
    ObservationKind,
    defer_gentv_observation,
    host_snapshot_graph,
    render_deferred_artifact_projection,
)
from aerial_lls.runtime.gentv import GentvCaseMetrics
from aerial_lls.runtime.gentv_materialization import (
    ArtifactDeclaration as _ArtifactDeclaration,
)
from aerial_lls.runtime.gentv_materialization import (
    ArtifactKind,
)

from .campaign import (
    CAMPAIGN_ADAPTERS,
    CampaignExecution,
    CampaignObserverRef,
    CampaignWorkItem,
    CaptureSpec,
    NumericalOutcome,
    SweepSpec,
)


@dataclass(frozen=True, slots=True)
class GentvCaseRequest:
    """Pickle-stable call into a channel-owned, single-case numerical facade."""

    module: str
    function: str
    args: tuple[object, ...]
    kwargs: tuple[tuple[str, object], ...] = ()
    mapping_argument: tuple[tuple[str, object], ...] | None = None
    relative_output_argument: str | None = None
    execution_policy_bindings: tuple[tuple[str, str], ...] = ()
    capture_mode_argument: str | None = None

    def __post_init__(self) -> None:
        if not self.module or not self.function:
            raise ValueError("GenTV case request requires a callable")
        names = tuple(name for name, _value in self.kwargs)
        if len(names) != len(set(names)):
            raise ValueError("GenTV case request keyword names must be unique")
        binding_names = tuple(name for name, _field in self.execution_policy_bindings)
        if len(binding_names) != len(set(binding_names)):
            raise ValueError("GenTV execution-policy bindings must be unique")
        if self.capture_mode_argument == "":
            raise ValueError("GenTV capture-mode argument must not be empty")
        # ``frozen=True`` is shallow. Freeze nested compatibility arguments as
        # well so a spawned Block-2 worker cannot observe later command-layer
        # mutation through a list or dictionary retained by the request.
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
        if self.mapping_argument is not None:
            object.__setattr__(
                self,
                "mapping_argument",
                tuple(
                    (name, host_snapshot_graph(value))
                    for name, value in self.mapping_argument
                ),
            )


@dataclass(frozen=True, slots=True)
class GentvNumericalResult:
    """Fully host-materialized result returned by Block 2."""

    projection: GentvHostProjection


@dataclass(frozen=True, slots=True)
class GentvCompatibilityResult:
    """Typed envelope for an injected pre-lifecycle compatibility callback."""

    metrics: GentvCaseMetrics


@dataclass(frozen=True, slots=True)
class GentvCompletion:
    """Artifact/compliance/disposition result produced by Block 3."""

    metrics: GentvCaseMetrics
    artifact_paths: tuple[str, ...]
    compliance: object | None
    accepted: bool
    message: str = ""

    @property
    def campaign_passed(self) -> bool:
        return self.accepted


@dataclass(frozen=True, slots=True)
class GentvArtifactCompletion:
    artifact_paths: tuple[str, ...]
    artifact_counts: tuple[tuple[str, int], ...]

    @property
    def campaign_passed(self) -> bool:
        return True


@dataclass(frozen=True, slots=True)
class GentvComplianceCompletion:
    checks: int
    failures: int
    result: object | None
    message: str = ""

    @property
    def campaign_passed(self) -> bool:
        return self.failures == 0


@dataclass(frozen=True, slots=True)
class GentvDispositionCompletion:
    detection_failures: int
    accepted: bool
    message: str = ""

    @property
    def campaign_passed(self) -> bool:
        return self.accepted


def _prepare_gentv_case_call_arguments(
    resolved: GentvCaseRequest, execution_policy: ExecutionPolicy, capture: CaptureSpec
) -> tuple[tuple[object, ...], dict[str, object]]:
    """Bind output, execution-policy and capture roles to one GenTV callback call."""
    positional = resolved.args
    kwargs = dict(resolved.kwargs)
    mapping = (
        None if resolved.mapping_argument is None else dict(resolved.mapping_argument)
    )
    if resolved.relative_output_argument is not None:
        if mapping is not None:
            mapping[resolved.relative_output_argument] = Path(".")
        else:
            kwargs[resolved.relative_output_argument] = Path(".")
    target = mapping if mapping is not None else kwargs
    for argument_name, policy_field in resolved.execution_policy_bindings:
        target[argument_name] = getattr(execution_policy, policy_field)
    if resolved.capture_mode_argument is not None:
        if not (capture.artifact_requests or capture.waveform_for_compliance):
            raise ValueError(
                "GenTV compatibility mode requires an artifact or compliance capture role"
            )
        target[resolved.capture_mode_argument] = (
            "both"
            if capture.artifact_requests and capture.waveform_for_compliance
            else "genTV"
            if capture.artifact_requests
            else "testCompliance"
        )
    if resolved.mapping_argument is not None:
        positional += (mapping,)
    return (positional, kwargs)


def execute_gentv_campaign_case(
    resolved: object,
    execution_policy: ExecutionPolicy,
    sweep: SweepSpec | None,
    capture: CaptureSpec,
) -> NumericalOutcome:
    """Run exactly once and transfer all observation work to the campaign."""

    del sweep
    if not isinstance(resolved, GentvCaseRequest):
        raise TypeError("GenTV campaign adapter requires GentvCaseRequest")
    callback = getattr(importlib.import_module(resolved.module), resolved.function)
    positional, kwargs = _prepare_gentv_case_call_arguments(
        resolved, execution_policy, capture
    )
    with defer_gentv_observation() as projections:
        raw = callback(*positional, **kwargs)
    if not projections and isinstance(raw, tuple) and len(raw) in (4, 5):
        metrics = (
            GentvCaseMetrics.from_standard_counts(raw)
            if len(raw) == 4
            else GentvCaseMetrics.from_mixed_counts(raw)
        )
        return NumericalOutcome(
            GentvCompatibilityResult(metrics),
            float(metrics.detection_failures),
        )
    if len(projections) != 1:
        raise RuntimeError(
            f"GenTV callable {resolved.module}.{resolved.function} produced "
            f"{len(projections)} accepted results, expected exactly one"
        )
    projection = projections[0]
    value = GentvNumericalResult(projection)
    disposition = projection.disposition
    measured = 0.0 if disposition is None or bool(disposition) else 1.0
    return NumericalOutcome(value, measured)


GENTV_ADAPTER = CAMPAIGN_ADAPTERS.register(
    "gentv.case", __name__, "execute_gentv_campaign_case"
)
GENTV_ADAPTERS = {
    channel: CAMPAIGN_ADAPTERS.register(
        f"gentv.{channel}", __name__, "execute_gentv_campaign_case"
    )
    for channel in (
        "pusch",
        "prach",
        "ssb",
        "pdcch",
        "pdsch",
        "csirs",
        "pucch",
        "srs",
        "ulmix",
        "dlmix",
        "bfw",
    )
}


def _compliance(projection: GentvHostProjection) -> object | None:
    value = projection.compliance
    if value is None:
        return None
    family = str(projection.family or "").lower().replace("-", "")
    case_id = int(projection.case_id)
    if family == "pusch":
        from aerial_lls.pusch.catalogs.gentv import pusch_gentv_case

        return pusch_gentv_case(case_id).check_compliance(value)
    if family == "pucch":
        from aerial_lls.compliance import check_pucch
        from aerial_lls.pucch import resolve_gentv_case

        return check_pucch(resolve_gentv_case(case_id), value)
    if family == "prach":
        from aerial_lls.compliance import check_prach
        from aerial_lls.prach import resolve_gentv_case

        return check_prach(resolve_gentv_case(case_id), value)
    if family == "srs":
        from aerial_lls.compliance import check_srs
        from aerial_lls.srs import resolve_gentv_case

        return check_srs(resolve_gentv_case(case_id), value)
    if family == "ssb":
        from aerial_lls.compliance import check_ssb

        return check_ssb(value)
    if family == "pdcch":
        from aerial_lls.compliance.pdcch import check_pdcch

        return check_pdcch(value)
    if family == "csirs":
        from aerial_lls.compliance.csirs import check_csirs

        return check_csirs(value)
    if family == "pdsch":
        from aerial_lls.compliance import check_pdsch

        return check_pdsch(value)
    raise ValueError(f"no compliance observer is registered for {family!r}")


def _value(execution: CampaignExecution) -> object:
    if not execution.succeeded or execution.outcome is None:
        raise RuntimeError(
            f"GenTV numerical execution failed: {execution.error_type}: "
            f"{execution.error_message}"
        )
    return execution.outcome.value


def _projection(execution: CampaignExecution) -> GentvHostProjection:
    value = _value(execution)
    if not isinstance(value, GentvNumericalResult):
        raise TypeError("GenTV observer requires GentvNumericalResult")
    return value.projection


def _summarize_gentv_artifact_kinds(
    projection: GentvHostProjection, declarations: tuple[_ArtifactDeclaration, ...]
) -> tuple[tuple[str, int], ...]:
    """Report existing TV counts and mixed-channel cuPHY/FAPI presence flags."""
    if str(projection.family).lower() in {"ulmix", "dlmix"}:
        artifact_counts = (
            (
                "cuphy",
                int(
                    any(
                        (
                            value.kind
                            in {ArtifactKind.UE_CUPHY, ArtifactKind.GNB_CUPHY}
                            for value in declarations
                        )
                    )
                ),
            ),
            (
                "fapi",
                int(any((value.kind == ArtifactKind.FAPI for value in declarations))),
            ),
        )
    else:
        artifact_counts = (("tv", 1),)
    return artifact_counts


def _relocate_gentv_artifact_projection(
    source: GentvArtifactProjection,
    root: str | Path,
    canonical_relative_path: _Callable[[Path, ArtifactKind], Path],
) -> tuple[GentvArtifactProjection, tuple[_ArtifactDeclaration, ...]]:
    """Bind captured payloads and declarations to their normalized destination paths."""
    declaration_kinds = {
        value.path: value.kind for value in source.inventory.declarations
    }
    declarations = tuple(
        (
            replace(
                value, path=Path(root) / canonical_relative_path(value.path, value.kind)
            )
            for value in source.inventory.declarations
        )
    )
    inventory = replace(source.inventory, declarations=declarations)
    artifacts = tuple(
        (
            replace(
                value,
                path=Path(root)
                / canonical_relative_path(value.path, declaration_kinds[value.path]),
            )
            for value in source.artifacts
        )
    )
    relocated = GentvArtifactProjection(source.provenance, inventory, artifacts)
    return (relocated, declarations)


def complete_gentv_artifacts(
    item: CampaignWorkItem[object], execution: CampaignExecution
) -> GentvArtifactCompletion:
    """Block-3 TV consumer: bind destinations and emit captured artifacts."""

    raw = _value(execution)
    if isinstance(raw, GentvCompatibilityResult):
        return GentvArtifactCompletion((), raw.metrics.artifact_counts)
    projection = _projection(execution)
    paths: tuple[str, ...] = ()
    artifact_counts: tuple[tuple[str, int], ...] = ()
    if projection.artifacts is not None:
        root = item.observation.output_root
        if root is None:
            raise ValueError("GenTV observation requires an output root")
        source = projection.artifacts
        if isinstance(source, DeferredGentvArtifactProjection):
            source = render_deferred_artifact_projection(source)
        for artifact in source.artifacts:
            if artifact.path.is_absolute():
                raise ValueError("Block 2 returned an absolute artifact destination")

        def canonical_relative_path(path: Path, kind: ArtifactKind) -> Path:
            # A few typed workflow renderers retain the historical
            # filename-only configuration declaration while all accepted TV
            # configurations live in GPU_test_input. Normalize that ABI here,
            # before the destination is bound, and keep numerical code path
            # free of filesystem policy.
            if kind == ArtifactKind.CONFIGURATION and path.parent == Path("."):
                return Path("GPU_test_input") / path
            return path

        relocated, declarations = _relocate_gentv_artifact_projection(
            source, root, canonical_relative_path
        )
        emitted = FilesystemArtifactSink().emit(relocated)
        paths = tuple(str(path) for path in emitted)
        artifact_counts = _summarize_gentv_artifact_kinds(projection, declarations)
    return GentvArtifactCompletion(paths, artifact_counts)


def complete_gentv_compliance(
    item: CampaignWorkItem[object], execution: CampaignExecution
) -> GentvComplianceCompletion:
    """Block-3 compliance consumer, including MATLAB-backed policies."""

    del item
    raw = _value(execution)
    if isinstance(raw, GentvCompatibilityResult):
        return GentvComplianceCompletion(
            checks=raw.metrics.compliance_checks,
            failures=raw.metrics.compliance_failures,
            result=None,
            message="compatibility compliance failed"
            if raw.metrics.compliance_failures
            else "",
        )
    projection = _projection(execution)
    checked = _compliance(projection)
    compliance_checks = int(checked is not None)
    compliance_failures = int(
        checked is not None and not bool(getattr(checked, "passed", False))
    )
    message = (
        f"{projection.family} TC{projection.case_id} compliance failed"
        if compliance_failures
        else ""
    )
    return GentvComplianceCompletion(
        checks=compliance_checks,
        failures=compliance_failures,
        result=checked,
        message=message,
    )


def complete_gentv_disposition(
    item: CampaignWorkItem[object], execution: CampaignExecution
) -> GentvDispositionCompletion:
    """Block-3 numerical-disposition consumer with resolved failure policy."""

    raw = _value(execution)
    projection = None
    if isinstance(raw, GentvCompatibilityResult):
        detection_failures = raw.metrics.detection_failures
    else:
        projection = _projection(execution)
        detection_failures = int(
            projection.disposition is not None and not bool(projection.disposition)
        )
    accepted = (
        detection_failures == 0
        or not item.acceptance.detection_is_failure
        or item.acceptance.bypass_reason is not None
    )
    message = (
        (
            "compatibility detection failed"
            if projection is None
            else f"{projection.family} TC{projection.case_id} detection failed"
        )
        if detection_failures
        else ""
    )
    return GentvDispositionCompletion(detection_failures, accepted, message)


def gentv_completion(
    observations: tuple[tuple[str, object], ...],
) -> GentvCompletion:
    """Combine role-specific receipts for compatibility report projections."""

    values = dict(observations)
    artifact = values.get("gentv-artifact")
    compliance = values.get("gentv-compliance")
    disposition = values.get("gentv-disposition")
    artifact_paths: tuple[str, ...] = ()
    artifact_counts: tuple[tuple[str, int], ...] = ()
    if isinstance(artifact, GentvArtifactCompletion):
        artifact_paths = artifact.artifact_paths
        artifact_counts = artifact.artifact_counts
    compliance_checks = compliance_failures = 0
    checked = None
    messages: list[str] = []
    if isinstance(compliance, GentvComplianceCompletion):
        compliance_checks = compliance.checks
        compliance_failures = compliance.failures
        checked = compliance.result
        if compliance.message:
            messages.append(compliance.message)
    detection_failures = 0
    disposition_accepted = True
    if isinstance(disposition, GentvDispositionCompletion):
        detection_failures = disposition.detection_failures
        disposition_accepted = disposition.accepted
        if disposition.message:
            messages.append(disposition.message)
    metrics = GentvCaseMetrics(
        compliance_checks=compliance_checks,
        compliance_failures=compliance_failures,
        artifact_counts=artifact_counts,
        detection_failures=detection_failures,
    )
    return GentvCompletion(
        metrics=metrics,
        artifact_paths=artifact_paths,
        compliance=checked,
        accepted=compliance_failures == 0 and disposition_accepted,
        message="; ".join(messages),
    )


GENTV_ARTIFACT_OBSERVER = CampaignObserverRef(
    name="gentv-artifact",
    kind=ObservationKind.TEST_VECTOR,
    module=__name__,
    function="complete_gentv_artifacts",
)
GENTV_COMPLIANCE_OBSERVER = CampaignObserverRef(
    name="gentv-compliance",
    kind=ObservationKind.COMPLIANCE,
    module=__name__,
    function="complete_gentv_compliance",
)
GENTV_DISPOSITION_OBSERVER = CampaignObserverRef(
    name="gentv-disposition",
    kind=ObservationKind.LOG,
    module=__name__,
    function="complete_gentv_disposition",
)
# Compatibility name retained for external imports. New plans select the
# role-specific observer tuple through ``gentv_observers``.
GENTV_OBSERVER = GENTV_DISPOSITION_OBSERVER


def gentv_observers(mode: str) -> tuple[CampaignObserverRef, ...]:
    selected = [GENTV_DISPOSITION_OBSERVER]
    if mode in {"genTV", "both"}:
        selected.append(GENTV_ARTIFACT_OBSERVER)
    if mode in {"testCompliance", "both"}:
        selected.append(GENTV_COMPLIANCE_OBSERVER)
    return tuple(selected)


__all__ = [
    "GENTV_ADAPTER",
    "GENTV_ADAPTERS",
    "GENTV_ARTIFACT_OBSERVER",
    "GENTV_COMPLIANCE_OBSERVER",
    "GENTV_DISPOSITION_OBSERVER",
    "GENTV_OBSERVER",
    "GentvArtifactCompletion",
    "GentvCaseRequest",
    "GentvComplianceCompletion",
    "GentvCompatibilityResult",
    "GentvCompletion",
    "GentvDispositionCompletion",
    "GentvNumericalResult",
    "complete_gentv_artifacts",
    "complete_gentv_compliance",
    "complete_gentv_disposition",
    "execute_gentv_campaign_case",
    "gentv_completion",
    "gentv_observers",
]

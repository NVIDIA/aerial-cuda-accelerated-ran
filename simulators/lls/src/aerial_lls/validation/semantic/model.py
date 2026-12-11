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

"""Stable semantic trace identities and JSON manifests for validation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal, Mapping

import torch

from aerial_lls.runtime import RuntimeTelemetry

type ComparisonKind = Literal["exact", "allclose"]


@dataclass(frozen=True, slots=True)
class ComparisonPolicy:
    kind: ComparisonKind = "exact"
    rtol: float = 0.0
    atol: float = 0.0
    equal_nan: bool = True
    require_same_device: bool = False

    def __post_init__(self) -> None:
        if self.kind not in ("exact", "allclose"):
            raise ValueError(f"unsupported comparison kind: {self.kind!r}")
        if self.rtol < 0 or self.atol < 0:
            raise ValueError("comparison tolerances must be non-negative")
        if self.kind == "exact" and (self.rtol != 0 or self.atol != 0):
            raise ValueError("exact comparison cannot carry non-zero tolerances")

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "rtol": self.rtol,
            "atol": self.atol,
            "equal_nan": self.equal_nan,
            "require_same_device": self.require_same_device,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> ComparisonPolicy:
        return cls(
            kind=str(value.get("kind", "exact")),  # type: ignore[arg-type]
            rtol=float(value.get("rtol", 0.0)),
            atol=float(value.get("atol", 0.0)),
            equal_nan=bool(value.get("equal_nan", True)),
            require_same_device=bool(value.get("require_same_device", False)),
        )


@dataclass(frozen=True, slots=True)
class TracePointId:
    namespace: str
    name: str
    version: int = 1

    def __post_init__(self) -> None:
        if not self.namespace or not self.name:
            raise ValueError("trace-point namespace and name must not be empty")
        if ":" in self.namespace or ":" in self.name:
            raise ValueError("trace-point namespace and name must not contain ':'")
        if self.version < 1:
            raise ValueError("trace-point version must be positive")

    @property
    def value(self) -> str:
        return f"{self.namespace}:{self.name}:v{self.version}"

    @classmethod
    def parse(cls, value: str) -> TracePointId:
        try:
            namespace, name, version = value.rsplit(":", 2)
            if not version.startswith("v"):
                raise ValueError
            return cls(namespace, name, int(version[1:]))
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid trace-point identity: {value!r}") from error


@dataclass(frozen=True, slots=True)
class TracePoint:
    identity: TracePointId
    axes: tuple[str, ...]
    producer: str
    consumers: tuple[str, ...]
    provenance: str
    policy: ComparisonPolicy = field(default_factory=ComparisonPolicy)

    def __post_init__(self) -> None:
        if len(set(self.axes)) != len(self.axes):
            raise ValueError("trace-point axes must be unique")
        if any(not axis for axis in self.axes):
            raise ValueError("trace-point axes must not be empty")
        if not self.producer or not self.provenance:
            raise ValueError("trace-point producer and provenance are required")

    def to_dict(self) -> dict[str, object]:
        return {
            "identity": self.identity.value,
            "axes": list(self.axes),
            "producer": self.producer,
            "consumers": list(self.consumers),
            "provenance": self.provenance,
            "comparison": self.policy.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> TracePoint:
        return cls(
            identity=TracePointId.parse(str(value["identity"])),
            axes=tuple(str(axis) for axis in value.get("axes", [])),  # type: ignore[arg-type]
            producer=str(value["producer"]),
            consumers=tuple(str(item) for item in value.get("consumers", [])),  # type: ignore[arg-type]
            provenance=str(value["provenance"]),
            policy=ComparisonPolicy.from_dict(value.get("comparison", {})),  # type: ignore[arg-type]
        )


@dataclass(frozen=True, slots=True)
class TensorDescriptor:
    point: TracePoint
    shape: tuple[int, ...]
    dtype: str
    device: str
    content_sha256: str

    def __post_init__(self) -> None:
        if len(self.shape) != len(self.point.axes):
            raise ValueError(
                f"trace point {self.point.identity.value} has {len(self.point.axes)} axes "
                f"but tensor shape has {len(self.shape)} dimensions"
            )
        if any(size < 0 for size in self.shape):
            raise ValueError("tensor descriptor dimensions must be non-negative")
        if len(self.content_sha256) != 64:
            raise ValueError("content_sha256 must be a SHA-256 hex digest")

    def to_dict(self) -> dict[str, object]:
        return {
            **self.point.to_dict(),
            "shape": list(self.shape),
            "dtype": self.dtype,
            "device": self.device,
            "content_sha256": self.content_sha256,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> TensorDescriptor:
        return cls(
            point=TracePoint.from_dict(value),
            shape=tuple(int(size) for size in value.get("shape", [])),  # type: ignore[arg-type]
            dtype=str(value["dtype"]),
            device=str(value["device"]),
            content_sha256=str(value["content_sha256"]),
        )


@dataclass(frozen=True, slots=True)
class SemanticManifest:
    case_identity: str
    source_revision: str
    configuration: Mapping[str, object]
    tensors: tuple[TensorDescriptor, ...]
    metadata: Mapping[str, object] = field(default_factory=dict)
    schema: str = "lls.semantic_manifest.v1"

    def __post_init__(self) -> None:
        if not self.case_identity or not self.source_revision:
            raise ValueError("case identity and source revision are required")
        identities = [tensor.point.identity.value for tensor in self.tensors]
        if len(identities) != len(set(identities)):
            raise ValueError(
                "semantic manifest contains duplicate trace-point identities"
            )
        json.dumps(self.to_dict(), sort_keys=True, allow_nan=False)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "case_identity": self.case_identity,
            "source_revision": self.source_revision,
            "configuration": dict(self.configuration),
            "tensors": [tensor.to_dict() for tensor in self.tensors],
            "metadata": dict(self.metadata),
        }

    @property
    def canonical_json(self) -> str:
        return json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False
        )

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_json.encode("utf-8")).hexdigest()

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> SemanticManifest:
        schema = str(value.get("schema", ""))
        if schema != "lls.semantic_manifest.v1":
            raise ValueError(f"unsupported semantic manifest schema: {schema!r}")
        return cls(
            case_identity=str(value["case_identity"]),
            source_revision=str(value["source_revision"]),
            configuration=MappingProxyType(dict(value.get("configuration", {}))),  # type: ignore[arg-type]
            tensors=tuple(
                TensorDescriptor.from_dict(item)
                for item in value.get("tensors", [])  # type: ignore[union-attr]
            ),
            metadata=MappingProxyType(dict(value.get("metadata", {}))),  # type: ignore[arg-type]
            schema=schema,
        )


@dataclass(frozen=True, slots=True)
class CapturedTensor:
    descriptor: TensorDescriptor
    snapshot: torch.Tensor


class SemanticTrace:
    """Validation-only tensor snapshots ordered by stable trace-point identity."""

    def __init__(
        self,
        case_identity: str,
        source_revision: str,
        *,
        configuration: Mapping[str, object] | None = None,
        metadata: Mapping[str, object] | None = None,
        telemetry: RuntimeTelemetry | None = None,
    ) -> None:
        self.case_identity = case_identity
        self.source_revision = source_revision
        self.configuration = dict(configuration or {})
        self.metadata = dict(metadata or {})
        self.telemetry = telemetry or RuntimeTelemetry()
        self._records: dict[str, CapturedTensor] = {}

    @property
    def records(self) -> tuple[CapturedTensor, ...]:
        return tuple(self._records.values())

    def capture(self, point: TracePoint, tensor: torch.Tensor) -> CapturedTensor:
        identity = point.identity.value
        if identity in self._records:
            raise KeyError(f"trace point already captured: {identity}")
        if len(point.axes) != tensor.ndim:
            raise ValueError(
                f"trace point {identity} has {len(point.axes)} axes but tensor has {tensor.ndim} dimensions"
            )
        if tensor.is_cuda:
            self.telemetry.increment("device_to_host_transfer_count")
            self.telemetry.increment("trace_synchronization_count")
        snapshot = tensor.detach().to(device="cpu").contiguous().clone()
        payload = snapshot.reshape(-1).view(torch.uint8).numpy().tobytes()
        descriptor = TensorDescriptor(
            point=point,
            shape=tuple(snapshot.shape),
            dtype=str(snapshot.dtype),
            device=str(tensor.device),
            content_sha256=hashlib.sha256(payload).hexdigest(),
        )
        record = CapturedTensor(descriptor=descriptor, snapshot=snapshot)
        self._records[identity] = record
        self.telemetry.increment("semantic_trace_capture_count")
        return record

    def get(self, identity: TracePointId | str) -> CapturedTensor:
        key = identity.value if isinstance(identity, TracePointId) else identity
        try:
            return self._records[key]
        except KeyError as error:
            raise KeyError(f"unknown semantic trace point: {key}") from error

    def manifest(self) -> SemanticManifest:
        return SemanticManifest(
            case_identity=self.case_identity,
            source_revision=self.source_revision,
            configuration=MappingProxyType(dict(self.configuration)),
            tensors=tuple(record.descriptor for record in self.records),
            metadata=MappingProxyType(dict(self.metadata)),
        )

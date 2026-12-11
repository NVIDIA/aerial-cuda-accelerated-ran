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

"""Explicit device, dtype, stream, and execution ownership."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from threading import get_ident
from typing import Literal

import torch

from .device_backend import DeviceBackendCapabilities, resolve_execution_device
from .telemetry import RuntimeTelemetry

type Fidelity = Literal["exact", "fast"]
type Precision = Literal["fp32", "fp64"]
type ExecutionMode = Literal["eager", "compiled", "cuda_graph", "graph", "auto"]
type NoiseBackend = Literal["auto", "threefry", "torch"]
type HostNumericalCompatibility = Literal["auto", "forbid", "registered"] | str
type OptimizationBackend = Literal["original", "prepared", "graph", "auto"]
type GraphScope = Literal["stage", "slot"]


def _validate_execution_policy_modes(policy: ExecutionPolicy, backend: str) -> None:
    """Validate execution, numerical and optimization mode compatibility in the existing order."""
    if policy.fidelity not in ("exact", "fast"):
        raise ValueError(f"unsupported fidelity: {policy.fidelity!r}")
    if policy.precision not in ("fp32", "fp64"):
        raise ValueError(f"unsupported precision: {policy.precision!r}")
    if policy.mode not in ("eager", "compiled", "cuda_graph", "graph", "auto"):
        raise ValueError(f"unsupported execution mode: {policy.mode!r}")
    if policy.mode in ("graph", "cuda_graph") and backend not in ("graph", "auto"):
        raise ValueError("graph execution mode requires graph backend")
    if backend == "graph" and policy.mode not in ("graph", "cuda_graph"):
        raise ValueError("graph backend requires graph execution mode")
    if policy.noise_backend not in ("auto", "threefry", "torch"):
        raise ValueError(f"unsupported noise backend: {policy.noise_backend!r}")
    if backend not in ("original", "prepared", "graph", "auto"):
        raise ValueError(f"unsupported optimization backend: {backend!r}")
    if policy.graph_scope not in ("stage", "slot"):
        raise ValueError(f"unsupported graph scope: {policy.graph_scope!r}")


@dataclass(frozen=True, slots=True)
class ExecutionPolicy:
    """Immutable policy used as part of every prepared-plan fingerprint."""

    device: str = "cpu"
    fidelity: Fidelity = "exact"
    precision: Precision = "fp64"
    mode: ExecutionMode = "auto"
    noise_backend: NoiseBackend = "auto"
    torch_threads: int = 1
    host_numerical_compatibility: HostNumericalCompatibility = "auto"
    optimization_backend: OptimizationBackend = "auto"
    graph_scope: GraphScope = "stage"
    graph_warmup: int = 3
    plan_cache_mib: int = 1024
    require_graph: bool = False
    report_backend_decisions: bool = False

    def __post_init__(self) -> None:
        if self.optimization_backend == "auto":
            from .numerical_policy import active_optimization_backend

            backend = active_optimization_backend()
            object.__setattr__(self, "optimization_backend", backend)
        else:
            backend = self.optimization_backend
        if self.mode == "auto":
            if backend == "graph":
                object.__setattr__(self, "mode", "graph")
            elif backend in ("original", "prepared"):
                object.__setattr__(self, "mode", "eager")
        # Policy construction is declarative; DeviceContext performs the
        # availability check when execution resources are actually created.
        device = resolve_execution_device(self.device, require_available=False)
        _validate_execution_policy_modes(self, backend)
        if self.graph_warmup < 0:
            raise ValueError("graph warmup must be non-negative")
        if self.plan_cache_mib < 1:
            raise ValueError("plan cache size must be positive")
        if self.require_graph and backend not in ("graph", "auto"):
            raise ValueError("require_graph requires graph or auto backend")
        if self.mode in ("cuda_graph", "graph") and device.type != "cuda":
            raise ValueError("CUDA-graph execution requires a CUDA device")
        if self.torch_threads < 1:
            raise ValueError("torch_threads must be positive")
        if not self.host_numerical_compatibility:
            raise ValueError("host numerical compatibility name must not be empty")
        compatibility = self.host_numerical_compatibility
        if compatibility == "auto":
            compatibility = (
                "forbid"
                if self.fidelity == "fast" and self.precision == "fp32"
                else "registered"
            )
            object.__setattr__(self, "host_numerical_compatibility", compatibility)
        if (
            self.fidelity == "fast"
            and self.precision == "fp32"
            and compatibility != "forbid"
        ):
            raise ValueError("fast execution forbids host numerical compatibility")
        object.__setattr__(self, "device", str(device))

    @property
    def backend_capabilities(self) -> DeviceBackendCapabilities:
        """Facilities available on the selected execution device."""

        return DeviceBackendCapabilities.for_device(self.device)

    @property
    def real_dtype(self) -> torch.dtype:
        return torch.float64 if self.precision == "fp64" else torch.float32

    @property
    def complex_dtype(self) -> torch.dtype:
        return torch.complex128 if self.precision == "fp64" else torch.complex64

    @property
    def resolved_noise_backend(self) -> Literal["threefry", "torch"]:
        if self.noise_backend == "auto":
            return "torch" if self.fidelity == "fast" else "threefry"
        return self.noise_backend

    @property
    def uses_eager_plan(self) -> bool:
        """Whether channel plans may use authoritative eager execution."""

        return self.mode in ("eager", "auto")

    @property
    def fingerprint(self) -> tuple[object, ...]:
        return (
            self.device,
            self.fidelity,
            self.precision,
            self.mode,
            self.noise_backend,
            self.torch_threads,
            self.host_numerical_compatibility,
            self.optimization_backend,
            self.graph_scope,
            self.graph_warmup,
            self.plan_cache_mib,
            self.require_graph,
            self.report_backend_decisions,
        )


@dataclass(slots=True)
class DeviceContext:
    """Own one explicit device and, on CUDA, an optional private stream."""

    policy: ExecutionPolicy
    device: torch.device
    stream: torch.cuda.Stream | None
    owns_stream: bool
    owner_thread_id: int
    resources: object | None = None

    @classmethod
    def create(
        cls,
        policy: ExecutionPolicy,
        *,
        stream: torch.cuda.Stream | None = None,
        create_stream: bool = True,
    ) -> DeviceContext:
        device = torch.device(policy.device)
        if device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError(
                    f"CUDA device {device} was requested but CUDA is unavailable"
                )
            count = torch.cuda.device_count()
            index = (
                torch.cuda.current_device() if device.index is None else device.index
            )
            if index < 0 or index >= count:
                raise ValueError(f"CUDA device index {index} is outside 0..{count - 1}")
            device = torch.device("cuda", index)
            if stream is not None and torch.device(stream.device) != device:
                raise ValueError(
                    "the supplied stream belongs to a different CUDA device"
                )
            if stream is None and create_stream:
                stream = torch.cuda.Stream(device=device)
                owns_stream = True
            else:
                owns_stream = False
        else:
            if stream is not None:
                raise ValueError("a CUDA stream cannot be bound to a CPU context")
            owns_stream = False
        return cls(
            policy=policy,
            device=device,
            stream=stream,
            owns_stream=owns_stream,
            owner_thread_id=get_ident(),
            resources=None,
        )

    def require_owner(self) -> None:
        if get_ident() != self.owner_thread_id:
            raise RuntimeError("device context used from a non-owner thread")

    def activate(self):
        """Return a context manager for this context's explicit stream."""

        self.require_owner()
        if self.stream is None:
            return nullcontext()
        return torch.cuda.stream(self.stream)

    def synchronize(self, telemetry: RuntimeTelemetry | None = None) -> None:
        """Synchronize only at an explicit, telemetry-visible boundary."""

        self.require_owner()
        if self.device.type == "cuda":
            if self.stream is None:
                torch.cuda.synchronize(self.device)
            else:
                self.stream.synchronize()
            if telemetry is not None:
                telemetry.increment("explicit_synchronization_count")

    def reset(self) -> None:
        """Release references owned by the context without an implicit sync."""

        self.require_owner()
        self.stream = None
        self.owns_stream = False

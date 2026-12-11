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

"""Explicit device, dtype, and thread policy for LLS tensor kernels."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from threading import RLock
from typing import Any, Literal, Protocol

import torch

from .device_backend import resolve_execution_device

ExecutionLane = Literal["parity", "performance"]
FidelityMode = Literal["exact", "fast"]
NoiseBackend = Literal["auto", "threefry", "torch"]
Precision = Literal["fp32", "fp64"]
RuntimeWorkload = Literal["gentv", "compliance", "performance"]
OptimizationBackend = Literal["original", "prepared", "graph", "auto"]
OptimizationGraphScope = Literal["stage", "slot"]

_OPTIMIZED_FP64_DEFAULTS = frozenset({"quantization", "srs-reference"})
_ACTIVE_RUNTIME: ContextVar["RuntimeConfig | None"] = ContextVar(
    "lls_active_runtime", default=None
)
_THREAD_POLICY_LOCK = RLock()

_FIDELITY_TO_LANE: dict[FidelityMode, ExecutionLane] = {
    "exact": "parity",
    "fast": "performance",
}
_LANE_TO_FIDELITY: dict[ExecutionLane, FidelityMode] = {
    lane: fidelity for fidelity, lane in _FIDELITY_TO_LANE.items()
}


class _ArgumentParser(Protocol):
    def add_argument(self, *args: Any, **kwargs: Any) -> Any: ...


@dataclass(frozen=True)
class DTypePolicy:
    """Dtypes used by one execution lane.

    Parity intentionally starts at double precision on both CPU and CUDA.
    Reduced precision is selected explicitly through the performance lane and
    may later be overridden by an individual, validated kernel.
    """

    real: torch.dtype
    complex: torch.dtype
    integer: torch.dtype = torch.int64
    boolean: torch.dtype = torch.bool

    @classmethod
    def for_lane(cls, lane: ExecutionLane = "parity") -> "DTypePolicy":
        if lane == "parity":
            return cls(real=torch.float64, complex=torch.complex128)
        if lane == "performance":
            return cls(real=torch.float32, complex=torch.complex64)
        raise ValueError(f"unsupported execution lane: {lane!r}")

    @classmethod
    def for_fidelity(cls, fidelity: FidelityMode = "exact") -> "DTypePolicy":
        return cls.for_lane(_FIDELITY_TO_LANE[fidelity])

    @classmethod
    def for_precision(cls, precision: Precision) -> "DTypePolicy":
        if precision == "fp64":
            return cls(real=torch.float64, complex=torch.complex128)
        if precision == "fp32":
            return cls(real=torch.float32, complex=torch.complex64)
        raise ValueError(f"unsupported precision: {precision!r}")


def resolve_device(
    device: torch.device | str | None = None,
    *,
    require_available: bool = True,
) -> torch.device:
    """Resolve an explicit device without silently selecting a GPU.

    The default is CPU for deterministic baseline behavior. A caller argument
    or scoped runtime policy takes priority.
    """

    active = _ACTIVE_RUNTIME.get()
    selected = (
        device
        if device is not None
        else str(active.device)
        if active is not None
        else "cpu"
    )
    return resolve_execution_device(selected, require_available=require_available)


def _resolve_runtime_fidelity(lane, fidelity):
    """Resolve fidelity defaults and validate the requested execution lane."""
    if fidelity is None and lane is None:
        fidelity = active_fidelity_mode()
    elif fidelity is None:
        fidelity = _LANE_TO_FIDELITY[lane]
    elif fidelity not in _FIDELITY_TO_LANE:
        raise ValueError(f"unsupported fidelity mode: {fidelity!r}")
    if lane is not None and _FIDELITY_TO_LANE[fidelity] != lane:
        raise ValueError(
            f"fidelity {fidelity!r} conflicts with execution lane {lane!r}"
        )
    return fidelity


def _resolve_runtime_precision(fidelity, workload, precision):
    """Resolve configured or workload-default precision and validate explicit precision."""
    if precision is None:
        precision = configured_precision()
    if precision is None:
        precision = default_precision(fidelity, workload=workload)
    elif precision not in ("fp32", "fp64"):
        raise ValueError(f"unsupported precision: {precision!r}")
    return precision


def _resolve_runtime_noise_backend(workload, fidelity, noise_backend):
    """Resolve configured or workload-default noise backend and validate explicit noise choices."""
    if noise_backend is None:
        noise_backend = configured_noise_backend()
    elif noise_backend not in ("auto", "threefry", "torch"):
        raise ValueError(f"unsupported noise backend: {noise_backend!r}")
    if noise_backend == "auto" and workload is not None:
        noise_backend = default_noise_backend(fidelity, workload=workload)
    return noise_backend


def _validate_runtime_graph_settings(
    backend: str,
    graph_scope: str,
    graph_warmup: int,
    plan_cache_mib: int,
    require_graph: bool,
) -> None:
    """Validate resolved optimization backend, graph scope, warmup, cache capacity and graph requirements."""
    if backend not in ("original", "prepared", "graph", "auto"):
        raise ValueError(f"unsupported optimization backend: {backend!r}")
    if graph_scope not in ("stage", "slot"):
        raise ValueError(f"unsupported graph scope: {graph_scope!r}")
    if graph_warmup < 0:
        raise ValueError("graph warmup must be non-negative")
    if plan_cache_mib < 1:
        raise ValueError("plan cache size must be positive")
    if require_graph and backend not in ("graph", "auto"):
        raise ValueError("require_graph requires graph or auto backend")


@dataclass(frozen=True)
class RuntimeConfig:
    """Common execution contract shared by migrated numerical entry points."""

    device: torch.device
    fidelity: FidelityMode
    precision: Precision
    dtypes: DTypePolicy
    torch_threads: int
    noise_backend: NoiseBackend
    backend: OptimizationBackend = "auto"
    graph_scope: OptimizationGraphScope = "stage"
    graph_warmup: int = 3
    plan_cache_mib: int = 1024
    require_graph: bool = False
    report_backend_decisions: bool = False

    @property
    def lane(self) -> ExecutionLane:
        """Legacy internal name retained while adapters migrate to fidelity."""

        return _FIDELITY_TO_LANE[self.fidelity]

    @classmethod
    def create(
        cls,
        *,
        device: torch.device | str | None = None,
        fidelity: FidelityMode | None = None,
        lane: ExecutionLane | None = None,
        precision: Precision | None = None,
        torch_threads: int = 1,
        noise_backend: NoiseBackend | None = None,
        workload: RuntimeWorkload | None = None,
        require_available: bool = True,
        backend: OptimizationBackend | None = None,
        graph_scope: OptimizationGraphScope | None = None,
        graph_warmup: int | None = None,
        plan_cache_mib: int | None = None,
        require_graph: bool | None = None,
        report_backend_decisions: bool | None = None,
    ) -> "RuntimeConfig":
        if isinstance(torch_threads, bool) or int(torch_threads) < 1:
            raise ValueError("torch_threads must be a positive integer")
        fidelity = _resolve_runtime_fidelity(lane, fidelity)
        precision = _resolve_runtime_precision(fidelity, workload, precision)
        noise_backend = _resolve_runtime_noise_backend(
            workload, fidelity, noise_backend
        )
        active = active_runtime_config()
        backend = backend or (active.backend if active is not None else "auto")
        graph_scope = graph_scope or (
            active.graph_scope if active is not None else "stage"
        )
        graph_warmup = (
            active.graph_warmup
            if graph_warmup is None and active is not None
            else 3
            if graph_warmup is None
            else int(graph_warmup)
        )
        plan_cache_mib = (
            active.plan_cache_mib
            if plan_cache_mib is None and active is not None
            else 1024
            if plan_cache_mib is None
            else int(plan_cache_mib)
        )
        require_graph = (
            active.require_graph
            if require_graph is None and active is not None
            else bool(require_graph)
        )
        report_backend_decisions = (
            active.report_backend_decisions
            if report_backend_decisions is None and active is not None
            else bool(report_backend_decisions)
        )
        _validate_runtime_graph_settings(
            backend=backend,
            graph_scope=graph_scope,
            graph_warmup=graph_warmup,
            plan_cache_mib=plan_cache_mib,
            require_graph=require_graph,
        )
        return cls(
            device=resolve_device(device, require_available=require_available),
            fidelity=fidelity,
            precision=precision,
            dtypes=DTypePolicy.for_precision(precision),
            torch_threads=int(torch_threads),
            noise_backend=noise_backend,
            backend=backend,
            graph_scope=graph_scope,
            graph_warmup=graph_warmup,
            plan_cache_mib=plan_cache_mib,
            require_graph=require_graph,
            report_backend_decisions=report_backend_decisions,
        )

    def apply_threads(self) -> None:
        torch.set_num_threads(self.torch_threads)

    @contextmanager
    def activated(self):
        """Publish a scoped policy and restore thread/context state exactly."""

        from .channel_graph_cache import channel_graph_cache_scope

        with _THREAD_POLICY_LOCK:
            previous_threads = torch.get_num_threads()
            token = _ACTIVE_RUNTIME.set(self)
            try:
                if previous_threads != self.torch_threads:
                    torch.set_num_threads(self.torch_threads)
                with channel_graph_cache_scope():
                    yield self
            finally:
                if torch.get_num_threads() != previous_threads:
                    torch.set_num_threads(previous_threads)
                _ACTIVE_RUNTIME.reset(token)

    def activate(self):
        """Return the scoped activation context; callers must use ``with``."""

        return self.activated()


def active_runtime_config() -> RuntimeConfig | None:
    """Return the immutable policy bound to the current execution context."""

    return _ACTIVE_RUNTIME.get()


def active_optimization_backend() -> OptimizationBackend:
    active = active_runtime_config()
    return "auto" if active is None else active.backend


def active_graph_warmup() -> int:
    active = active_runtime_config()
    return 3 if active is None else active.graph_warmup


def active_plan_cache_bytes() -> int:
    active = active_runtime_config()
    mib = 1024 if active is None else active.plan_cache_mib
    return int(mib) * 1024 * 1024


def active_require_graph() -> bool:
    active = active_runtime_config()
    return False if active is None else active.require_graph


def active_report_backend_decisions() -> bool:
    active = active_runtime_config()
    return False if active is None else active.report_backend_decisions


def as_tensor(
    value: Any,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    copy: bool = False,
) -> torch.Tensor:
    """Create or move a tensor at a named preparation boundary."""

    target = resolve_device(device)
    if isinstance(value, torch.Tensor):
        result = value.to(device=target, dtype=dtype, copy=copy)
    else:
        result = torch.as_tensor(value, device=target, dtype=dtype)
        if copy:
            result = result.clone()
    return result


def _positive_integer(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise ValueError("must be a positive integer")
    return parsed


def add_runtime_arguments(parser: _ArgumentParser) -> _ArgumentParser:
    """Add the common aerial_lls execution/device/thread CLI contract to a parser."""

    parser.add_argument(
        "--device",
        default=None,
        help=("Torch execution device: auto, cpu, cuda, or cuda:1 (default: auto)"),
    )
    parser.add_argument(
        "--backend",
        choices=("original", "prepared", "graph", "auto"),
        default="auto",
        help="numerical implementation backend (default: auto)",
    )
    parser.add_argument("--graph-scope", choices=("stage", "slot"), default="stage")
    parser.add_argument("--graph-warmup", type=int, default=3, metavar="N")
    parser.add_argument(
        "--plan-cache-mib", type=_positive_integer, default=1024, metavar="N"
    )
    parser.add_argument("--require-graph", action="store_true")
    parser.add_argument("--report-backend-decisions", action="store_true")
    parser.add_argument(
        "--execution",
        dest="fidelity",
        choices=("exact", "fast"),
        default=None,
        help=(
            "exact MATLAB-compatible boundaries or device-resident fast mode "
            "(default: exact)"
        ),
    )
    parser.add_argument(
        "--precision",
        choices=("fp32", "fp64"),
        default=None,
        help=(
            "tensor precision independent of fidelity (default is workload-aware: "
            "fast performance uses fp32; exact and "
            "GenTV/compliance use fp64)"
        ),
    )
    parser.add_argument(
        "--noise-backend",
        choices=("auto", "threefry", "torch"),
        default=None,
        help=(
            "noise generator: auto uses Threefry for GenTV/compliance and "
            "Torch for fast performance simulation (default: auto)"
        ),
    )
    parser.add_argument(
        "--torch-threads",
        type=_positive_integer,
        default=1,
        metavar="N",
        help="Torch CPU threads per process (default: 1)",
    )
    return parser


def runtime_config_from_namespace(
    namespace: Any,
    *,
    workload: RuntimeWorkload | None = None,
) -> RuntimeConfig:
    return RuntimeConfig.create(
        device=namespace.device,
        fidelity=getattr(namespace, "fidelity", None),
        precision=getattr(namespace, "precision", None),
        torch_threads=namespace.torch_threads,
        noise_backend=getattr(namespace, "noise_backend", None),
        workload=workload,
        backend=getattr(namespace, "backend", None),
        graph_scope=getattr(namespace, "graph_scope", None),
        graph_warmup=getattr(namespace, "graph_warmup", None),
        plan_cache_mib=getattr(namespace, "plan_cache_mib", None),
        require_graph=getattr(namespace, "require_graph", None),
        report_backend_decisions=getattr(namespace, "report_backend_decisions", None),
    )


def default_precision(
    fidelity: FidelityMode,
    *,
    workload: RuntimeWorkload | None,
) -> Precision:
    """Return the workload-aware precision when no override was requested."""

    if fidelity == "fast" and workload == "performance":
        return "fp32"
    return "fp64"


def default_noise_backend(
    fidelity: FidelityMode,
    *,
    workload: RuntimeWorkload,
) -> Literal["threefry", "torch"]:
    """Resolve ``auto`` for a known top-level workload."""

    if fidelity == "fast" and workload == "performance":
        return "torch"
    return "threefry"


def active_dtype_policy() -> DTypePolicy:
    precision = configured_precision()
    if precision is not None:
        return DTypePolicy.for_precision(precision)
    return DTypePolicy.for_fidelity(active_fidelity_mode())


def configured_precision() -> Precision | None:
    """Return the precision published by the scoped runtime, if any."""

    active = _ACTIVE_RUNTIME.get()
    if active is not None:
        return active.precision
    return None


def fast_parity_option(name: str) -> bool:
    """Return whether a reference boundary is active in fast mode.

    Optimized FP64 defaults to the two boundaries that recovered parity in the
    Level-2 pilot.
    """

    normalized = name.strip().lower()
    return (
        active_fidelity_mode() == "fast"
        and configured_precision() == "fp64"
        and normalized in _OPTIMIZED_FP64_DEFAULTS
    )


def active_fidelity_mode() -> FidelityMode:
    """Return the active exact/fast execution policy."""

    active = _ACTIVE_RUNTIME.get()
    if active is not None:
        return active.fidelity
    return "exact"


def configured_noise_backend() -> NoiseBackend:
    """Return the selected backend before automatic stage resolution."""

    active = _ACTIVE_RUNTIME.get()
    if active is not None:
        return active.noise_backend
    return "auto"


def active_noise_backend(*, for_tv: bool | None = None) -> Literal["threefry", "torch"]:
    """Resolve the effective noise backend for one simulation stage.

    Exact mode remains MATLAB-stream compatible.  In fast mode, the automatic
    policy preserves Threefry for deterministic TV generation but uses the
    lower-overhead Torch generator for statistical performance simulations.
    An explicit CLI/environment selection always takes priority.
    """

    backend = configured_noise_backend()
    if backend != "auto":
        return backend
    if active_fidelity_mode() == "exact" or for_tv:
        return "threefry"
    return "torch"


def active_execution_lane() -> ExecutionLane:
    """Return the legacy adapter lane corresponding to active fidelity."""

    return _FIDELITY_TO_LANE[active_fidelity_mode()]

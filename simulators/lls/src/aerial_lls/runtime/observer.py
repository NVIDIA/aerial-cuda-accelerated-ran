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

"""Channel-neutral post-commit observation contracts."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Callable, Iterator, Protocol, runtime_checkable

import numpy as np
import torch

from .gentv_timing import gentv_timed_phase

HostSnapshotFactory = Callable[["PostAcceptanceObservation"], object]
_OBSERVER_DEPTH: ContextVar[int] = ContextVar(
    "lls_post_acceptance_observer_depth", default=0
)


class ObserverNumericalReentryError(RuntimeError):
    """Raised when post-commit observation re-enters numerical execution."""


class ObserverCommittedStateMutationError(RuntimeError):
    """Raised when an observer mutates an accepted trace binding."""


@contextmanager
def post_acceptance_observer_scope() -> Iterator[None]:
    """Mark a callback as post-commit observation, not numerical execution."""

    token = _OBSERVER_DEPTH.set(_OBSERVER_DEPTH.get() + 1)
    try:
        yield
    finally:
        _OBSERVER_DEPTH.reset(token)


def require_numerical_execution_scope(operation: str) -> None:
    """Reject supported numerical entry points reached from an observer."""

    if _OBSERVER_DEPTH.get():
        raise ObserverNumericalReentryError(
            f"post-commit observer cannot enter numerical operation {operation!r}"
        )


def _walk_committed_observer_children(
    value: object, path: str, walk: Callable[[object, str], None]
) -> None:
    """Traverse committed observer children through the owning inventory walker."""
    if isinstance(value, Mapping):
        for name, item in sorted(value.items(), key=lambda item: str(item[0])):
            walk(item, f"{path}[{name!r}]")
        return
    if isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            walk(item, f"{path}[{index}]")
        return
    fields = getattr(value, "__dataclass_fields__", None)
    if isinstance(fields, Mapping):
        for name in fields:
            walk(getattr(value, name), f"{path}.{name}")
        return
    attributes = getattr(value, "__dict__", None)
    if isinstance(attributes, Mapping):
        for name, item in sorted(attributes.items()):
            if not str(name).startswith("_"):
                walk(item, f"{path}.{name}")


def _committed_tensor_state(
    observation: PostAcceptanceObservation,
) -> tuple[tuple[object, ...], ...]:
    """Inventory every tensor reachable from committed observer roots."""

    values: list[tuple[object, ...]] = []
    visited: set[int] = set()

    def walk(value: object, path: str) -> None:
        identity = id(value)
        if identity in visited:
            return
        visited.add(identity)
        version = getattr(value, "_version", None)
        if version is not None and not isinstance(value, torch.Tensor):
            values.append(("version", path, identity, int(version)))
        if isinstance(value, torch.Tensor):
            values.append(
                (
                    "tensor",
                    path,
                    identity,
                    int(value._version),
                    tuple(value.shape),
                    str(value.dtype),
                    str(value.device),
                )
            )
            return
        if isinstance(value, np.ndarray):
            values.append(
                (
                    "ndarray",
                    path,
                    identity,
                    tuple(value.shape),
                    str(value.dtype),
                    bool(value.flags.writeable),
                )
            )
            return
        _walk_committed_observer_children(value, path, walk)

    walk(observation.execution, "execution")
    walk(observation.accepted, "accepted")
    walk(observation.host_snapshot, "host_snapshot")
    execution = observation.execution
    bindings = getattr(execution, "trace_bindings", None)
    if not isinstance(bindings, Mapping):
        bindings = getattr(
            getattr(execution, "workflow_execution", None),
            "trace_bindings",
            None,
        )
    if isinstance(bindings, Mapping):
        walk(bindings, "execution.trace_bindings")
    return tuple(sorted(values))


def _require_unchanged_trace_state(
    observation: PostAcceptanceObservation,
    expected: tuple[tuple[object, ...], ...],
) -> None:
    if _committed_tensor_state(observation) != expected:
        raise ObserverCommittedStateMutationError(
            "post-commit observer mutated accepted trace or tensor state"
        )


def _projection_guard_state(
    observation: PostAcceptanceObservation,
) -> tuple[tuple[object, ...], ...]:
    """Inventory authoritative version roots around trusted projection.

    Snapshot-only observers never receive the live numerical graph.  Walking
    that entire graph twice merely to guard the trusted materializer was very
    expensive for PDSCH-sized results.  The transaction/trace owners publish
    explicit version roots; guard those recursively and include any direct
    root version.  The full recursive audit remains mandatory below whenever
    callbacks are intentionally given live state.
    """

    roots: dict[str, object] = {}
    for name, value in (
        ("execution", observation.execution),
        ("accepted", observation.accepted),
    ):
        if value is None:
            continue
        if getattr(value, "_version", None) is not None:
            roots[name] = value
        bindings = getattr(value, "trace_bindings", None)
        if isinstance(bindings, Mapping):
            roots[f"{name}.trace_bindings"] = bindings
        workflow = getattr(value, "workflow_execution", None)
        bindings = getattr(workflow, "trace_bindings", None)
        if isinstance(bindings, Mapping):
            roots[f"{name}.workflow_execution.trace_bindings"] = bindings
        state_versions = getattr(value, "state_versions", None)
        if state_versions is not None:
            roots[f"{name}.state_versions"] = state_versions
    if not roots:
        return ()
    return _committed_tensor_state(
        PostAcceptanceObservation(
            case_id=observation.case_id,
            execution=roots,
            accepted=None,
        )
    )


def _require_unchanged_projection_guard(
    observation: PostAcceptanceObservation,
    expected: tuple[tuple[object, ...], ...],
) -> None:
    if _projection_guard_state(observation) != expected:
        raise ObserverCommittedStateMutationError(
            "GenTV capability materialization mutated committed trace state"
        )


@dataclass(frozen=True, slots=True)
class PostAcceptanceObservation:
    """Immutable value exposed after a numerical transaction commits."""

    case_id: int | None
    execution: object | None
    accepted: object | None
    host_snapshot: object | None = None


@runtime_checkable
class AcceptedResultObserver(Protocol):
    """Post-commit observer that cannot enter a numerical plan boundary."""

    name: str

    def observe(self, value: PostAcceptanceObservation) -> object: ...


@dataclass(frozen=True, slots=True)
class CallableAcceptedResultObserver:
    name: str
    callback: Callable[[PostAcceptanceObservation], object]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("accepted-result observer name must not be empty")

    def observe(self, value: PostAcceptanceObservation) -> object:
        return self.callback(value)


def observe_accepted_result(
    value: PostAcceptanceObservation,
    observers: tuple[AcceptedResultObserver, ...],
    *,
    host_snapshot_factory: HostSnapshotFactory | None = None,
) -> tuple[object, ...]:
    """Run ordered post-commit observers with at most one host projection."""

    names = tuple(observer.name for observer in observers)
    if len(names) != len(set(names)):
        raise ValueError("accepted-result observer names must be unique")
    observation = value
    with post_acceptance_observer_scope():
        if host_snapshot_factory is not None:
            with gentv_timed_phase(value.case_id, "observer_inventory_before"):
                committed_trace_state = _projection_guard_state(value)
            with gentv_timed_phase(value.case_id, "materialization"):
                snapshot = host_snapshot_factory(value)
            observation = PostAcceptanceObservation(
                case_id=value.case_id,
                execution=None,
                accepted=None,
                host_snapshot=snapshot,
            )
            with gentv_timed_phase(value.case_id, "observer_live_validation"):
                _require_unchanged_projection_guard(value, committed_trace_state)
            snapshot_state = _committed_tensor_state(observation)
        else:
            with gentv_timed_phase(value.case_id, "observer_inventory_before"):
                committed_trace_state = _committed_tensor_state(value)
            snapshot_state = ()
        with gentv_timed_phase(value.case_id, "observer_callbacks"):
            results = [observer.observe(observation) for observer in observers]
        # Snapshot-only observers cannot reach the live execution.  Validate
        # their small immutable capability graph once after the ordered
        # sequence instead of recursively walking both large graphs after
        # every callback.  A no-snapshot observer still receives live state,
        # so validate that state once after the sequence.
        with gentv_timed_phase(value.case_id, "observer_final_validation"):
            if host_snapshot_factory is None:
                _require_unchanged_trace_state(value, committed_trace_state)
            elif snapshot_state:
                _require_unchanged_trace_state(observation, snapshot_state)
        return tuple(results)


def materialize_accepted_observation(
    value: PostAcceptanceObservation,
    host_snapshot_factory: HostSnapshotFactory,
) -> PostAcceptanceObservation:
    """Project one accepted result without exposing its live numerical graph."""

    with post_acceptance_observer_scope():
        with gentv_timed_phase(value.case_id, "observer_inventory_before"):
            committed_trace_state = _projection_guard_state(value)
        with gentv_timed_phase(value.case_id, "materialization"):
            snapshot = host_snapshot_factory(value)
        with gentv_timed_phase(value.case_id, "observer_live_validation"):
            _require_unchanged_projection_guard(value, committed_trace_state)
    return PostAcceptanceObservation(
        case_id=value.case_id,
        execution=None,
        accepted=None,
        host_snapshot=snapshot,
    )


def observe_host_snapshot(
    case_id: int | None,
    host_snapshot: object,
    observers: tuple[AcceptedResultObserver, ...],
) -> tuple[object, ...]:
    """Observe an immutable projection without exposing committed live state."""

    return observe_accepted_result(
        PostAcceptanceObservation(
            case_id=case_id,
            execution=None,
            accepted=None,
            host_snapshot=host_snapshot,
        ),
        observers,
    )


__all__ = [
    "AcceptedResultObserver",
    "CallableAcceptedResultObserver",
    "HostSnapshotFactory",
    "ObserverCommittedStateMutationError",
    "ObserverNumericalReentryError",
    "PostAcceptanceObservation",
    "materialize_accepted_observation",
    "observe_accepted_result",
    "observe_host_snapshot",
    "post_acceptance_observer_scope",
    "require_numerical_execution_scope",
]

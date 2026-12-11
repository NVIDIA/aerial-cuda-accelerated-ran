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

"""Plan-owned, fail-closed CUDA graph cache for channel numerical leaves."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TypeVar

import torch

from .cuda_graph import CudaGraphRunner, TensorTree
from .numerical_policy import (
    active_graph_warmup,
    active_optimization_backend,
)
from .telemetry import RuntimeTelemetry, TelemetrySnapshot

OutputT = TypeVar("OutputT")
_ACTIVE_CACHE: ContextVar[dict[tuple[int, object], object] | None] = ContextVar(
    "lls_channel_graph_cache", default=None
)
_ACTIVE_TELEMETRY: ContextVar[RuntimeTelemetry | None] = ContextVar(
    "lls_channel_graph_telemetry", default=None
)


@contextmanager
def channel_graph_cache_scope() -> Iterator[None]:
    """Bound prepared constants and graph executables to one runtime scope."""

    if _ACTIVE_CACHE.get() is not None:
        if _ACTIVE_TELEMETRY.get() is not None:
            yield
            return
        telemetry_token = _ACTIVE_TELEMETRY.set(RuntimeTelemetry())
        try:
            yield
        finally:
            _ACTIVE_TELEMETRY.reset(telemetry_token)
        return
    token = _ACTIVE_CACHE.set({})
    telemetry_token = _ACTIVE_TELEMETRY.set(RuntimeTelemetry())
    try:
        yield
    finally:
        cache = _ACTIVE_CACHE.get() or {}
        for value in cache.values():
            if isinstance(value, CudaGraphRunner):
                value.reset()
        _ACTIVE_TELEMETRY.reset(telemetry_token)
        _ACTIVE_CACHE.reset(token)


@contextmanager
def bind_channel_graph_cache(
    cache: dict[tuple[int, object], object],
    telemetry: RuntimeTelemetry | None = None,
) -> Iterator[None]:
    """Bind a cache owned by one prepared plan, including nested runtimes."""

    token = _ACTIVE_CACHE.set(cache)
    telemetry_token = _ACTIVE_TELEMETRY.set(telemetry)
    try:
        yield
    finally:
        _ACTIVE_TELEMETRY.reset(telemetry_token)
        _ACTIVE_CACHE.reset(token)


def reset_channel_graph_cache(
    cache: dict[tuple[int, object], object],
) -> None:
    for value in cache.values():
        if isinstance(value, CudaGraphRunner):
            value.reset()
    cache.clear()


def reset_active_channel_graph_cache() -> None:
    """Release the cache owned by the current outer runtime scope.

    Long regression campaigns intentionally keep one numerical policy active
    across independent channel stages.  Direct parent-process workflows such
    as RUNSIM therefore need an explicit channel-boundary teardown; otherwise
    their graph executables and private pools remain live until the whole mode
    exits, reducing the memory available to later worker processes.
    """

    cache = _ACTIVE_CACHE.get()
    if cache is not None:
        reset_channel_graph_cache(cache)


def active_channel_graph_telemetry_snapshot() -> TelemetrySnapshot | None:
    """Snapshot graph evidence owned by the active numerical policy scope."""

    telemetry = _ACTIVE_TELEMETRY.get()
    return None if telemetry is None else telemetry.snapshot()


def prepared_channel_value(
    owner: object,
    key: object,
    factory: Callable[[], OutputT],
) -> OutputT:
    """Return a runtime-scoped constant without mutating artifact objects."""

    cache = _cache()
    compound = (id(owner), ("prepared", key))
    value = cache.get(compound)
    if value is None:
        value = factory()
        cache[compound] = value
    return value  # type: ignore[return-value]


def execute_channel_graph(
    owner: object,
    key: tuple[object, ...],
    function: Callable[[TensorTree], OutputT],
    inputs: TensorTree,
    *,
    accepted_auto: bool,
    stable_inputs: bool = False,
    minimum_warmup: int = 0,
) -> OutputT:
    """Execute one fixed channel leaf on the caller's explicit stream.

    Args:
        owner: Plan-owned object bounding the graph lifetime to one case.
        key: Structural graph-cache key unique within ``owner``.
        function: Channel computation to execute or capture.
        inputs: Tensor inputs for the computation.
        accepted_auto: Whether automatic graph selection is permitted.
        stable_inputs: Whether input storage remains stable across replays.
        minimum_warmup: Minimum warm-up executions before capture, in
            addition to the active backend's configured warm-up requirement.

    Returns:
        The channel computation output.

    Raises:
        RuntimeError: If a forced graph is requested with non-CUDA inputs.

    Examples:
        ``execute_channel_graph(plan, ("srs", 1), fn, samples,
        accepted_auto=True, minimum_warmup=1)``
    """

    backend = active_optimization_backend()
    if backend in ("original", "prepared") or (backend == "auto" and not accepted_auto):
        return function(inputs)
    tensors = _flatten_tensors(inputs)
    if not tensors or any(not value.is_cuda for value in tensors):
        if backend == "graph":
            raise RuntimeError("forced channel graph requires CUDA tensor inputs")
        return function(inputs)
    cache = _cache()
    compound = (id(owner), ("graph", key))
    runner = cache.get(compound)
    if runner is None:
        device = tensors[0].device
        runner = CudaGraphRunner(
            function,
            telemetry=_ACTIVE_TELEMETRY.get(),
            warmup=max(active_graph_warmup(), minimum_warmup),
            allow_fallback=False,
            stream=torch.cuda.current_stream(device),
            stable_inputs=stable_inputs,
        )
        cache[compound] = runner
    return runner(inputs)


def reset_channel_graphs(owner: object) -> None:
    cache = _ACTIVE_CACHE.get()
    if cache is None:
        return
    owner_id = id(owner)
    for key in tuple(cache):
        if key[0] != owner_id:
            continue
        value = cache.pop(key)
        if isinstance(value, CudaGraphRunner):
            value.reset()


def _cache() -> dict[tuple[int, object], object]:
    cache = _ACTIVE_CACHE.get()
    if cache is None:
        cache = {}
        _ACTIVE_CACHE.set(cache)
    return cache


def _flatten_tensors(tree: TensorTree) -> tuple[torch.Tensor, ...]:
    if isinstance(tree, torch.Tensor):
        return (tree,)
    if isinstance(tree, dict):
        return tuple(
            tensor for value in tree.values() for tensor in _flatten_tensors(value)
        )
    if isinstance(tree, (list, tuple)):
        return tuple(tensor for value in tree for tensor in _flatten_tensors(value))
    raise TypeError(f"unsupported channel graph input {type(tree).__name__}")


__all__ = [
    "active_channel_graph_telemetry_snapshot",
    "channel_graph_cache_scope",
    "bind_channel_graph_cache",
    "execute_channel_graph",
    "prepared_channel_value",
    "reset_active_channel_graph_cache",
    "reset_channel_graph_cache",
    "reset_channel_graphs",
]

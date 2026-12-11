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

"""Deterministic CUDA stream/event resources derived from dependency levels."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from threading import Lock, get_ident

import torch

from .telemetry import RuntimeTelemetry


@dataclass(frozen=True, slots=True)
class StreamAssignment:
    node_id: str
    role: str


class ExecutionStreamPool:
    def __init__(self, device: torch.device, roles: Sequence[str]) -> None:
        if device.type != "cuda":
            raise ValueError("execution streams require a CUDA device")
        if len(set(roles)) != len(roles) or any(not role for role in roles):
            raise ValueError("execution stream roles must be unique and non-empty")
        self.device = device
        self._streams = {role: torch.cuda.Stream(device=device) for role in roles}

    @property
    def roles(self) -> tuple[str, ...]:
        return tuple(self._streams)

    def stream(self, role: str) -> torch.cuda.Stream:
        try:
            return self._streams[role]
        except KeyError as error:
            raise KeyError(f"unknown execution stream role {role!r}") from error

    def close(self) -> None:
        self._streams.clear()


class CompletionEventPool:
    """Reusable, bounded CUDA completion events owned by one device runtime."""

    def __init__(self, device: torch.device, *, max_events: int = 64) -> None:
        if device.type != "cuda":
            raise ValueError("completion events require a CUDA device")
        if max_events < 1:
            raise ValueError("max_events must be positive")
        self.device = device
        self.max_events = int(max_events)
        self._available: list[torch.cuda.Event] = []
        self._leased: set[torch.cuda.Event] = set()
        self._retired: list[torch.cuda.Event] = []
        self._lock = Lock()
        self._closed = False

    def acquire(self) -> torch.cuda.Event:
        with self._lock:
            if self._closed:
                raise RuntimeError("completion event pool is closed")
            pending: list[torch.cuda.Event] = []
            for retired in self._retired:
                if retired.query():
                    self._available.append(retired)
                else:
                    pending.append(retired)
            self._retired = pending
            if self._available:
                event = self._available.pop()
            elif len(self._leased) + len(self._retired) < self.max_events:
                event = torch.cuda.Event()
            elif self._retired:
                # Boundedness wins over allocation growth.  This wait happens
                # only after every event generation has been abandoned by its
                # result owner, never on the ordinary run path.
                event = self._retired.pop(0)
                event.synchronize()
            else:
                raise RuntimeError("completion event pool is exhausted")
            self._leased.add(event)
            return event

    def release(self, event: torch.cuda.Event) -> None:
        with self._lock:
            if self._closed:
                return
            if event not in self._leased:
                raise ValueError("completion event is not leased by this pool")
            self._leased.remove(event)
            self._available.append(event)

    def retire(self, event: torch.cuda.Event) -> None:
        """Abandon a generation and recycle it only after it completes."""

        with self._lock:
            if self._closed:
                return
            if event not in self._leased:
                raise ValueError("completion event is not leased by this pool")
            self._leased.remove(event)
            self._retired.append(event)

    def close(self) -> None:
        with self._lock:
            # Runtime teardown is an explicit completion boundary.  Do not
            # destroy/reuse event handles while their recorded work is live.
            for event in (*self._leased, *self._retired):
                event.synchronize()
            self._available.clear()
            self._leased.clear()
            self._retired.clear()
            self._closed = True


class MultiStreamExecutor:
    """Execute dependency levels concurrently on CUDA or serially on CPU."""

    def __init__(
        self,
        device: torch.device,
        levels: Sequence[Sequence[StreamAssignment]],
        *,
        owner_stream: torch.cuda.Stream | None = None,
        event_pool: CompletionEventPool | None = None,
        telemetry: RuntimeTelemetry | None = None,
    ) -> None:
        roles = tuple(dict.fromkeys(item.role for level in levels for item in level))
        self.levels = tuple(tuple(level) for level in levels)
        self.telemetry = telemetry or RuntimeTelemetry()
        self.device = torch.device(device)
        self.pool = (
            ExecutionStreamPool(self.device, roles)
            if self.device.type == "cuda"
            else None
        )
        if (
            owner_stream is not None
            and torch.device(owner_stream.device) != self.device
        ):
            raise ValueError("owner stream belongs to a different device")
        self._owns_owner_stream = owner_stream is None and self.device.type == "cuda"
        self.owner_stream = (
            owner_stream
            if owner_stream is not None
            else torch.cuda.Stream(device=self.device)
            if self.device.type == "cuda"
            else None
        )
        self._owner_thread_id = get_ident()
        if event_pool is not None and event_pool.device != self.device:
            raise ValueError("completion event pool belongs to a different device")
        self._owns_event_pool = event_pool is None and self.device.type == "cuda"
        self.events = (
            event_pool
            if event_pool is not None
            else CompletionEventPool(self.device)
            if self.device.type == "cuda"
            else None
        )

    def _execute_cpu_dependency_levels(
        self, operations: Mapping[str, Callable[[], object]], output: dict[str, object]
    ) -> dict[str, object]:
        """Execute CPU dependency levels in order and retain their existing counters."""
        for level in self.levels:
            for assignment in level:
                if assignment.node_id not in operations:
                    raise ValueError(
                        f"missing multi-stream operation {assignment.node_id!r}"
                    )
                output[assignment.node_id] = operations[assignment.node_id]()
            self.telemetry.increment("multistream_dependency_level_count")
        self.telemetry.increment("multistream_cpu_serial_execution_count")
        self.telemetry.increment("multistream_execution_count")
        return output

    def execute(
        self, operations: Mapping[str, Callable[[], object]]
    ) -> dict[str, object]:
        if get_ident() != self._owner_thread_id:
            raise RuntimeError("multi-stream executor used from a non-owner thread")
        output: dict[str, object] = {}
        if self.device.type != "cuda":
            return self._execute_cpu_dependency_levels(operations, output)
        assert self.owner_stream is not None
        assert self.pool is not None
        assert self.events is not None
        current = self.owner_stream
        for level in self.levels:
            events: list[torch.cuda.Event] = []
            try:
                for assignment in level:
                    if assignment.node_id not in operations:
                        raise ValueError(
                            f"missing multi-stream operation {assignment.node_id!r}"
                        )
                    stream = self.pool.stream(assignment.role)
                    stream.wait_stream(current)
                    with torch.cuda.stream(stream):
                        output[assignment.node_id] = operations[assignment.node_id]()
                        event = self.events.acquire()
                        event.record(stream)
                        events.append(event)
                for event in events:
                    current.wait_event(event)
            finally:
                # ``wait_event`` captures the event generation recorded above;
                # the handle may be returned to the bounded pool without a host
                # synchronization and re-recorded by a later execution.
                for event in events:
                    self.events.release(event)
            self.telemetry.increment("multistream_dependency_level_count")
        self.telemetry.increment("multistream_execution_count")
        return output

    def close(self) -> None:
        if get_ident() != self._owner_thread_id:
            raise RuntimeError("multi-stream executor closed from a non-owner thread")
        if self.owner_stream is not None:
            self.owner_stream.synchronize()
        if self.pool is not None:
            self.pool.close()
        if self._owns_event_pool and self.events is not None:
            self.events.close()
        if self._owns_owner_stream:
            self.owner_stream = None  # type: ignore[assignment]


__all__ = [
    "CompletionEventPool",
    "ExecutionStreamPool",
    "MultiStreamExecutor",
    "StreamAssignment",
]

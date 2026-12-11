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

"""One bounded worker-scoped inventory for device-resident resources."""

from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from threading import RLock
from typing import Callable, Iterator

import torch

from .telemetry import RuntimeTelemetry

_WORKER_REUSABLE_KINDS = frozenset(
    {
        "cuda-graph",
        "device-constant",
        "device-index",
        "device-plan",
        "device-reference",
        "device-table",
        "preparation-stream",
    }
)
_WORKER_REUSABLE_MAX_ENTRIES = 8192
_WORKER_REUSABLE_DEFAULT_MAX_BYTES = 1024 * 1024 * 1024
_PERSISTENT_WORKER_REUSE_ENABLED = False


def _resource_children(item: object) -> Iterator[object]:
    """Enumerate resource children in accounting order without owning traversal."""
    if isinstance(item, dict):
        yield from item.values()
        return
    if isinstance(item, (tuple, list, set, frozenset)):
        yield from item
        return
    fields = getattr(item, "__dataclass_fields__", None)
    if isinstance(fields, dict):
        for name in fields:
            yield getattr(item, name)
        return
    attributes = getattr(item, "__dict__", None)
    if isinstance(attributes, dict):
        yield from attributes.values()


def resource_bytes(value: object) -> int:
    """Count unique tensor storage reachable from a resource value."""

    visited: set[int] = set()
    storages: set[tuple[str, int]] = set()

    def visit(item: object) -> int:
        identity = id(item)
        if identity in visited:
            return 0
        visited.add(identity)
        if isinstance(item, torch.Tensor):
            storage = item.untyped_storage()
            pointer = (str(item.device), int(storage.data_ptr()))
            if pointer in storages:
                return 0
            storages.add(pointer)
            return int(storage.nbytes())
        return sum(visit(child) for child in _resource_children(item))

    return visit(value)


@dataclass(frozen=True, slots=True)
class RuntimeResourceRecord:
    key: str
    kind: str
    family: str
    byte_count: int
    estimated_peak_bytes: int
    use_count: int
    pin_count: int
    owned: bool


@dataclass(slots=True)
class _RuntimeResourceEntry:
    value: object
    kind: str
    family: str
    byte_count: int
    estimated_peak_bytes: int
    use_count: int
    pin_count: int
    owned: bool
    on_evict: Callable[[object], None] | None
    retire_when_unpinned: bool = False


@dataclass(frozen=True, slots=True)
class _WorkerReusableEntry:
    """One reusable value retained across case sessions in a GPU worker."""

    value: object
    byte_count: int


_WORKER_REUSABLE_RESOURCES: OrderedDict[tuple[str, str], _WorkerReusableEntry] = (
    OrderedDict()
)
_WORKER_REUSABLE_RESOURCE_BYTES: dict[str, int] = {}
_WORKER_REUSABLE_RESOURCE_LIMITS: dict[str, int] = {}
_WORKER_REUSABLE_LOCK = RLock()


def enable_persistent_worker_resource_reuse() -> None:
    """Retain immutable resources across sessions in this serial worker.

    This is intentionally enabled only by the spawned regression-worker
    initializer. General callers may execute sessions concurrently, which is
    incompatible with sharing CUDA graph runners that own static buffers.
    """

    global _PERSISTENT_WORKER_REUSE_ENABLED
    _PERSISTENT_WORKER_REUSE_ENABLED = True


def _worker_reusable_resource(
    device: torch.device,
    key: str,
    builder: Callable[[], object],
    max_bytes: int | None,
) -> tuple[object, int, bool]:
    """Resolve one reusable value from the current process/GPU cache.

    Regression executors are persistent processes but intentionally create a
    fresh ``SimulationSession`` for every independent case. Immutable lookup
    tables and exclusive worker-local graph executors therefore belong to the
    process/GPU worker, while mutable channel plans and committed state remain
    owned by their individual sessions. Process-pool workers execute one case
    at a time, matching the exclusivity required by graph static buffers.
    """

    device_key = str(device)
    cache_key = (device_key, key)
    with _WORKER_REUSABLE_LOCK:
        proposed_limit = (
            _WORKER_REUSABLE_DEFAULT_MAX_BYTES if max_bytes is None else int(max_bytes)
        )
        limit = max(
            proposed_limit,
            _WORKER_REUSABLE_RESOURCE_LIMITS.get(device_key, 0),
        )
        _WORKER_REUSABLE_RESOURCE_LIMITS[device_key] = limit
        cached = _WORKER_REUSABLE_RESOURCES.get(cache_key)
        if cached is not None:
            _WORKER_REUSABLE_RESOURCES.move_to_end(cache_key)
            return cached.value, cached.byte_count, True

        value = builder()
        measured = resource_bytes(value)
        if measured <= limit:
            resident = _WORKER_REUSABLE_RESOURCE_BYTES.get(device_key, 0)
            while _WORKER_REUSABLE_RESOURCES and (
                len(_WORKER_REUSABLE_RESOURCES) >= _WORKER_REUSABLE_MAX_ENTRIES
                or resident + measured > limit
            ):
                over_device_budget = resident + measured > limit
                oldest_key = next(iter(_WORKER_REUSABLE_RESOURCES))
                if over_device_budget:
                    oldest_key = next(
                        (
                            candidate
                            for candidate in _WORKER_REUSABLE_RESOURCES
                            if candidate[0] == device_key
                        ),
                        oldest_key,
                    )
                oldest = _WORKER_REUSABLE_RESOURCES.pop(oldest_key)
                oldest_device, _name = oldest_key
                prior = _WORKER_REUSABLE_RESOURCE_BYTES.get(oldest_device, 0)
                _WORKER_REUSABLE_RESOURCE_BYTES[oldest_device] = max(
                    0, prior - oldest.byte_count
                )
                if oldest_device == device_key:
                    resident = max(0, resident - oldest.byte_count)
            _WORKER_REUSABLE_RESOURCES[cache_key] = _WorkerReusableEntry(
                value, measured
            )
            _WORKER_REUSABLE_RESOURCE_BYTES[device_key] = resident + measured
        return value, measured, False


class RuntimeResourceRegistry:
    """Bounded LRU registry and complete inventory for one GPU worker."""

    def __init__(
        self,
        device: torch.device,
        telemetry: RuntimeTelemetry,
        *,
        max_bytes: int | None = None,
        reuse_worker_resources: bool | None = None,
    ) -> None:
        if max_bytes is not None and int(max_bytes) < 1:
            raise ValueError("runtime resource budget must be positive")
        self.device = device
        self.telemetry = telemetry
        self.max_bytes = None if max_bytes is None else int(max_bytes)
        self.reuse_worker_resources = (
            _PERSISTENT_WORKER_REUSE_ENABLED
            if reuse_worker_resources is None
            else bool(reuse_worker_resources)
        )
        self._entries: OrderedDict[str, _RuntimeResourceEntry] = OrderedDict()
        self._lock = RLock()
        self._sealed = False
        self._seal_pins: set[str] | None = None

    @contextmanager
    def _preserve_for_seal(self) -> Iterator[None]:
        """Keep discovered resources resident throughout seal admission."""
        with self._lock:
            if self._seal_pins is not None:
                raise RuntimeError("seal admission is already active")
            self._seal_pins = set(self._entries)
            for entry in self._entries.values():
                entry.pin_count += 1
            try:
                self._retire_for(0)
                yield
            finally:
                for key in self._seal_pins:
                    self._entries[key].pin_count -= 1
                self._seal_pins = None

    @property
    def sealed(self) -> bool:
        with self._lock:
            return self._sealed

    @property
    def total_bytes(self) -> int:
        with self._lock:
            return sum(value.byte_count for value in self._entries.values())

    @property
    def records(self) -> tuple[RuntimeResourceRecord, ...]:
        with self._lock:
            return tuple(
                RuntimeResourceRecord(
                    key=key,
                    kind=value.kind,
                    family=value.family,
                    byte_count=value.byte_count,
                    estimated_peak_bytes=value.estimated_peak_bytes,
                    use_count=value.use_count,
                    pin_count=value.pin_count,
                    owned=value.owned,
                )
                for key, value in self._entries.items()
            )

    def _retire_for(self, required_bytes: int, *, protect: str | None = None) -> None:
        if self.max_bytes is None:
            return
        while self.total_bytes + required_bytes > self.max_bytes:
            selected = next(
                (
                    key
                    for key, entry in self._entries.items()
                    if not self._sealed
                    and key != protect
                    and entry.owned
                    and entry.pin_count == 0
                ),
                None,
            )
            if selected is None:
                self.telemetry.increment("resource_admission_rejection_count")
                raise MemoryError(
                    "runtime resource admission exceeds the worker budget; "
                    f"requested={required_bytes} resident={self.total_bytes} "
                    f"budget={self.max_bytes}"
                )
            self._evict_locked(selected, reason="budget")

    def admit(self, estimated_peak_bytes: int, *, family: str) -> None:
        estimate = int(estimated_peak_bytes)
        if estimate < 0:
            raise ValueError("resource peak estimate must be non-negative")
        with self._lock:
            if self._sealed:
                raise RuntimeError("sealed runtime rejected resource admission")
            self._retire_for(estimate)
            self.telemetry.increment("resource_admission_count")
            self.telemetry.increment(
                f"resource_admission_count.{family or 'unclassified'}"
            )

    def observe(
        self,
        key: str,
        value: object,
        *,
        kind: str,
        family: str,
        byte_count: int | None = None,
        estimated_peak_bytes: int = 0,
    ) -> None:
        """Inventory a resource whose lifecycle remains with another owner."""

        self._register(
            key,
            value,
            kind=kind,
            family=family,
            byte_count=byte_count,
            estimated_peak_bytes=estimated_peak_bytes,
            owned=False,
            on_evict=None,
        )

    def own[ValueT](
        self,
        key: str,
        value: ValueT,
        *,
        kind: str,
        family: str,
        byte_count: int | None = None,
        estimated_peak_bytes: int = 0,
        on_evict: Callable[[ValueT], None] | None = None,
    ) -> ValueT:
        """Register an externally cached value under registry eviction."""

        self._register(
            key,
            value,
            kind=kind,
            family=family,
            byte_count=byte_count,
            estimated_peak_bytes=estimated_peak_bytes,
            owned=True,
            on_evict=on_evict,  # type: ignore[arg-type]
        )
        return value

    def _register(
        self,
        key: str,
        value: object,
        *,
        kind: str,
        family: str,
        byte_count: int | None,
        estimated_peak_bytes: int,
        owned: bool,
        on_evict: Callable[[object], None] | None,
    ) -> None:
        if not key or not kind or not family:
            raise ValueError("resource key, kind, and family must not be empty")
        measured = resource_bytes(value) if byte_count is None else int(byte_count)
        if measured < 0 or estimated_peak_bytes < 0:
            raise ValueError("resource byte costs must be non-negative")
        with self._lock:
            existing = self._entries.get(key)
            if existing is None and self._sealed:
                raise RuntimeError(f"sealed runtime rejected unknown resource {key!r}")
            prior = existing.byte_count if existing is not None else 0
            growth = max(0, measured - prior)
            self._retire_for(growth, protect=key)
            if existing is not None and existing.value is not value:
                raise ValueError(f"runtime resource key {key!r} changed identity")
            if existing is None:
                seal_pin = self._seal_pins is not None
                if self._seal_pins is not None:
                    self._seal_pins.add(key)
                self._entries[key] = _RuntimeResourceEntry(
                    value=value,
                    kind=kind,
                    family=family,
                    byte_count=measured,
                    estimated_peak_bytes=int(estimated_peak_bytes),
                    use_count=0,
                    pin_count=int(seal_pin),
                    owned=owned,
                    on_evict=on_evict,
                )
                self.telemetry.increment("resource_registration_count")
            else:
                existing.byte_count = measured
                existing.estimated_peak_bytes = int(estimated_peak_bytes)
                existing.use_count += 1
                self._entries.move_to_end(key)
            self.telemetry.increment("registered_resource_bytes", growth)

    def get_or_create[ValueT](
        self,
        key: str,
        builder: Callable[[], ValueT],
        *,
        kind: str,
        family: str,
        estimated_peak_bytes: int = 0,
        on_evict: Callable[[ValueT], None] | None = None,
    ) -> ValueT:
        with self._lock:
            existing = self._entries.get(key)
            if existing is not None:
                existing.use_count += 1
                self._entries.move_to_end(key)
                self.telemetry.increment("resource_cache_hit_count")
                return existing.value  # type: ignore[return-value]
            if self._sealed:
                raise RuntimeError(f"sealed runtime rejected unknown resource {key!r}")
            self._retire_for(int(estimated_peak_bytes))
            if self.reuse_worker_resources and kind in _WORKER_REUSABLE_KINDS:
                value, measured, reused = _worker_reusable_resource(
                    device=self.device,
                    key=key,
                    builder=builder,
                    max_bytes=self.max_bytes,
                )
                self._register(
                    key,
                    value,
                    kind=kind,
                    family=family,
                    byte_count=measured,
                    estimated_peak_bytes=estimated_peak_bytes,
                    owned=False,
                    on_evict=None,
                )
                self.telemetry.increment(
                    "resource_cache_hit_count"
                    if reused
                    else "resource_cache_miss_count"
                )
                self.telemetry.increment(
                    "worker_resource_cache_hit_count"
                    if reused
                    else "worker_resource_cache_miss_count"
                )
                return value  # type: ignore[return-value]
            self.telemetry.increment("resource_cache_miss_count")
            value = builder()
            self._register(
                key,
                value,
                kind=kind,
                family=family,
                byte_count=None,
                estimated_peak_bytes=estimated_peak_bytes,
                owned=True,
                on_evict=on_evict,  # type: ignore[arg-type]
            )
            return value

    def update(self, key: str, *, byte_count: int | None = None) -> None:
        with self._lock:
            try:
                entry = self._entries[key]
            except KeyError as error:
                raise KeyError(f"unknown runtime resource {key!r}") from error
            self._register(
                key,
                entry.value,
                kind=entry.kind,
                family=entry.family,
                byte_count=byte_count,
                estimated_peak_bytes=entry.estimated_peak_bytes,
                owned=entry.owned,
                on_evict=entry.on_evict,
            )

    @contextmanager
    def pin(self, key: str) -> Iterator[object]:
        value = self.acquire(key)
        try:
            yield value
        finally:
            self.release(key)

    def acquire(self, key: str) -> object:
        """Pin one admitted resource for the duration of active execution."""

        with self._lock:
            try:
                entry = self._entries[key]
            except KeyError as error:
                raise KeyError(f"unknown runtime resource {key!r}") from error
            entry.pin_count += 1
            entry.use_count += 1
            self._entries.move_to_end(key)
            return entry.value

    def release(self, key: str) -> None:
        """Release one active execution pin."""

        with self._lock:
            try:
                entry = self._entries[key]
            except KeyError as error:
                raise KeyError(f"unknown runtime resource {key!r}") from error
            if entry.pin_count < 1:
                raise RuntimeError(f"runtime resource {key!r} has no active pin")
            entry.pin_count -= 1
            if entry.pin_count == 0 and entry.retire_when_unpinned:
                self._evict_locked(key, reason="retired")

    def _retire_when_unpinned(
        self,
        key: str,
        *,
        on_retire: Callable[[object], None],
    ) -> bool:
        """Retire an owned resource when its last active caller releases it."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return False
            entry.on_evict = on_retire
            if entry.pin_count:
                entry.retire_when_unpinned = True
            else:
                self._evict_locked(key, reason="retired")
            return True

    def remove(self, key: str, *, close: bool = False) -> bool:
        with self._lock:
            entry = self._entries.pop(key, None)
            if entry is None:
                return False
            if entry.pin_count:
                self._entries[key] = entry
                raise RuntimeError("cannot remove a pinned runtime resource")
            if close and entry.on_evict is not None:
                entry.on_evict(entry.value)
            return True

    def _evict_locked(self, key: str, *, reason: str) -> None:
        entry = self._entries.pop(key)
        if entry.on_evict is not None:
            entry.on_evict(entry.value)
        self.telemetry.increment("resource_eviction_count")
        self.telemetry.increment(f"resource_eviction_count.{reason}")

    def seal(self) -> None:
        with self._lock:
            self._sealed = True
            self.telemetry.increment("resource_registry_seal_count")

    def unseal(self) -> None:
        """Leave the critical phase after an explicit session reset."""

        with self._lock:
            self._sealed = False
            self.telemetry.increment("resource_registry_unseal_count")

    def close(self) -> None:
        with self._lock:
            pinned = tuple(
                key for key, value in self._entries.items() if value.pin_count
            )
            if pinned:
                raise RuntimeError(
                    "runtime resource registry closed with pinned entries: "
                    + ", ".join(pinned)
                )
            for key in tuple(self._entries):
                entry = self._entries.pop(key)
                if entry.owned and entry.on_evict is not None:
                    entry.on_evict(entry.value)
            self._sealed = False


_ACTIVE_RESOURCES: ContextVar[RuntimeResourceRegistry | None] = ContextVar(
    "lls_runtime_resources", default=None
)


@contextmanager
def bind_runtime_resources(
    resources: RuntimeResourceRegistry | None,
) -> Iterator[None]:
    token = _ACTIVE_RESOURCES.set(resources)
    try:
        yield
    finally:
        _ACTIVE_RESOURCES.reset(token)


def active_runtime_resources() -> RuntimeResourceRegistry | None:
    return _ACTIVE_RESOURCES.get()


__all__ = [
    "RuntimeResourceRecord",
    "RuntimeResourceRegistry",
    "active_runtime_resources",
    "bind_runtime_resources",
    "enable_persistent_worker_resource_reuse",
    "resource_bytes",
]

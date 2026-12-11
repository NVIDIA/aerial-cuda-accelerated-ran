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

"""Bounded, explicitly resettable runtime and compile caches."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Hashable
from typing import Any

import torch

from .telemetry import RuntimeTelemetry


class BoundedCache[K: Hashable, V]:
    def __init__(
        self,
        max_entries: int,
        *,
        telemetry: RuntimeTelemetry | None = None,
        on_evict: Callable[[V], None] | None = None,
    ) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be positive")
        self._max_entries = int(max_entries)
        self._telemetry = telemetry
        self._on_evict = on_evict
        self._items: OrderedDict[K, V] = OrderedDict()

    def __len__(self) -> int:
        return len(self._items)

    @property
    def keys(self) -> tuple[K, ...]:
        return tuple(self._items)

    @property
    def values(self) -> tuple[V, ...]:
        return tuple(self._items.values())

    def get_or_create(self, key: K, factory: Callable[[], V]) -> V:
        if key in self._items:
            value = self._items.pop(key)
            self._items[key] = value
            if self._telemetry is not None:
                self._telemetry.increment("cache_hit_count")
            return value
        if self._telemetry is not None:
            self._telemetry.increment("cache_miss_count")
        value = factory()
        self._items[key] = value
        if len(self._items) > self._max_entries:
            _, evicted = self._items.popitem(last=False)
            if self._on_evict is not None:
                self._on_evict(evicted)
            if self._telemetry is not None:
                self._telemetry.increment("cache_eviction_count")
        return value

    def reset(self) -> None:
        if self._on_evict is not None:
            for value in self._items.values():
                self._on_evict(value)
        self._items.clear()
        if self._telemetry is not None:
            self._telemetry.increment("cache_reset_count")

    def discard(self, key: K) -> bool:
        """Remove one exact entry and run its normal eviction lifecycle."""

        try:
            value = self._items.pop(key)
        except KeyError:
            return False
        if self._on_evict is not None:
            self._on_evict(value)
        if self._telemetry is not None:
            self._telemetry.increment("cache_invalidation_count")
        return True

    def pop_oldest(self) -> bool:
        """Evict the least-recently-used entry through the normal lifecycle."""

        if not self._items:
            return False
        _, value = self._items.popitem(last=False)
        if self._on_evict is not None:
            self._on_evict(value)
        if self._telemetry is not None:
            self._telemetry.increment("cache_eviction_count")
        return True


class CompiledCallableCache[K: Hashable]:
    """Bounded compile cache with explicit compiler injection and telemetry."""

    def __init__(
        self,
        max_entries: int,
        *,
        telemetry: RuntimeTelemetry,
        compiler: Callable[[Callable[..., Any]], Callable[..., Any]] = torch.compile,
    ) -> None:
        self._telemetry = telemetry
        self._compiler = compiler
        self._compiled_once = False
        self._cache: BoundedCache[K, Callable[..., Any]] = BoundedCache(
            max_entries, telemetry=telemetry
        )

    def resolve(self, key: K, function: Callable[..., Any]) -> Callable[..., Any]:
        def compile_function() -> Callable[..., Any]:
            if self._compiled_once:
                self._telemetry.increment("recompile_count")
            self._compiled_once = True
            self._telemetry.increment("compile_count")
            with self._telemetry.measure("compile_seconds"):
                return self._compiler(function)

        return self._cache.get_or_create(key, compile_function)

    def reset(self) -> None:
        self._cache.reset()
        self._compiled_once = False

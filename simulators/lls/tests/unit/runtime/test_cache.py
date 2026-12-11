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

"""Bounded cache, compile telemetry, and reset isolation."""

from __future__ import annotations

from collections.abc import Callable

from aerial_lls.runtime import BoundedCache, CompiledCallableCache, RuntimeTelemetry


def test_bounded_cache_is_lru_and_evicts_explicitly() -> None:
    telemetry = RuntimeTelemetry()
    evicted: list[str] = []
    cache: BoundedCache[str, str] = BoundedCache(
        2, telemetry=telemetry, on_evict=evicted.append
    )
    assert cache.get_or_create("a", lambda: "A") == "A"
    assert cache.get_or_create("b", lambda: "B") == "B"
    assert cache.get_or_create("a", lambda: "unused") == "A"
    assert cache.get_or_create("c", lambda: "C") == "C"
    assert cache.keys == ("a", "c")
    assert evicted == ["B"]
    snapshot = telemetry.snapshot().counters
    assert snapshot["cache_hit_count"] == 1
    assert snapshot["cache_miss_count"] == 3
    assert snapshot["cache_eviction_count"] == 1
    cache.reset()
    assert len(cache) == 0
    assert evicted == ["B", "A", "C"]


def test_compile_cache_keys_recompiles_and_resets() -> None:
    telemetry = RuntimeTelemetry()
    compiled: list[Callable[..., object]] = []

    def compiler(function: Callable[..., object]) -> Callable[..., object]:
        compiled.append(function)
        return function

    cache: CompiledCallableCache[str] = CompiledCallableCache(
        2, telemetry=telemetry, compiler=compiler
    )

    def identity(value: int) -> int:
        return value

    assert cache.resolve("shape-1", identity)(3) == 3
    assert cache.resolve("shape-1", identity)(4) == 4
    assert cache.resolve("shape-2", identity)(5) == 5
    assert len(compiled) == 2
    counters = telemetry.snapshot().counters
    assert counters["compile_count"] == 2
    assert counters["recompile_count"] == 1
    cache.reset()
    assert cache.resolve("shape-1", identity)(6) == 6
    assert len(compiled) == 3


def test_bounded_cache_can_evict_oldest_for_a_memory_budget() -> None:
    evicted: list[str] = []
    cache: BoundedCache[str, str] = BoundedCache(3, on_evict=evicted.append)
    cache.get_or_create("a", lambda: "A")
    cache.get_or_create("b", lambda: "B")
    cache.get_or_create("c", lambda: "C")
    assert cache.pop_oldest()
    assert cache.keys == ("b", "c")
    assert evicted == ["A"]

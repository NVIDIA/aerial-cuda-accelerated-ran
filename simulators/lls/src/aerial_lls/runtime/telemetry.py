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

"""Runtime counters and timing accumulation without hidden synchronization."""

from __future__ import annotations

import math
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Lock
from time import perf_counter
from types import MappingProxyType
from typing import Iterator, Mapping

import torch


@dataclass(frozen=True, slots=True)
class DeviceTimingToken:
    """Opaque CUDA-event pair created only for an explicit timing run."""

    name: str
    start: torch.cuda.Event
    device: torch.device


@dataclass(frozen=True, slots=True)
class TelemetrySnapshot:
    counters: Mapping[str, int]
    timings_seconds: Mapping[str, float]
    samples_seconds: Mapping[str, tuple[float, ...]]

    def to_dict(
        self,
    ) -> dict[
        str,
        dict[str, int] | dict[str, float] | dict[str, tuple[float, ...]],
    ]:
        return {
            "counters": dict(self.counters),
            "timings_seconds": dict(self.timings_seconds),
            "samples_seconds": dict(self.samples_seconds),
        }

    def percentiles(self, name: str) -> Mapping[str, float]:
        """Return deterministic nearest-rank p50/p95/p99 latency statistics."""

        values = tuple(sorted(self.samples_seconds.get(name, ())))
        if not values:
            return MappingProxyType({})

        def percentile(value: float) -> float:
            index = max(0, min(len(values) - 1, math.ceil(value * len(values)) - 1))
            return values[index]

        return MappingProxyType(
            {
                "p50": percentile(0.50),
                "p95": percentile(0.95),
                "p99": percentile(0.99),
            }
        )


class RuntimeTelemetry:
    """Thread-safe host-side telemetry updated only at explicit boundaries."""

    def __init__(self, *, device_timing: bool = False) -> None:
        self._counters: defaultdict[str, int] = defaultdict(int)
        self._timings: defaultdict[str, float] = defaultdict(float)
        self._samples: defaultdict[str, list[float]] = defaultdict(list)
        self._lock = Lock()
        self._device_timing = bool(device_timing)

    @property
    def device_timing(self) -> bool:
        return self._device_timing

    def increment(self, name: str, amount: int = 1) -> None:
        if not name:
            raise ValueError("telemetry counter name must not be empty")
        with self._lock:
            self._counters[name] += int(amount)

    def add_time(self, name: str, seconds: float) -> None:
        if not name:
            raise ValueError("telemetry timing name must not be empty")
        if seconds < 0:
            raise ValueError("telemetry duration must be non-negative")
        with self._lock:
            self._timings[name] += float(seconds)

    def add_sample(self, name: str, seconds: float) -> None:
        """Record one explicitly bounded latency sample without synchronizing."""

        if not name:
            raise ValueError("telemetry sample name must not be empty")
        if seconds < 0:
            raise ValueError("telemetry sample duration must be non-negative")
        with self._lock:
            self._samples[name].append(float(seconds))

    @contextmanager
    def sample(self, name: str) -> Iterator[None]:
        start = perf_counter()
        try:
            yield
        finally:
            self.add_sample(name, perf_counter() - start)

    @contextmanager
    def measure(self, name: str) -> Iterator[None]:
        start = perf_counter()
        try:
            yield
        finally:
            self.add_time(name, perf_counter() - start)

    def begin_device_timing(
        self, name: str, device: torch.device
    ) -> DeviceTimingToken | None:
        """Record a CUDA start event when explicit stage timing is enabled.

        Ordinary execution pays no synchronization cost. A baseline or
        benchmark opts in by constructing ``RuntimeTelemetry(device_timing=True)``.
        """

        if not self._device_timing or device.type != "cuda":
            return None
        start = torch.cuda.Event(enable_timing=True)
        start.record()
        return DeviceTimingToken(name=name, start=start, device=device)

    def end_device_timing(self, token: DeviceTimingToken | None) -> None:
        """Finish one opted-in CUDA measurement at an explicit boundary."""

        if token is None:
            return
        end = torch.cuda.Event(enable_timing=True)
        end.record()
        end.synchronize()
        self.add_time(token.name, token.start.elapsed_time(end) / 1000.0)
        self.increment("device_timing_synchronization_count")

    def snapshot(self) -> TelemetrySnapshot:
        with self._lock:
            counters = MappingProxyType(dict(sorted(self._counters.items())))
            timings = MappingProxyType(dict(sorted(self._timings.items())))
            samples = MappingProxyType(
                {name: tuple(values) for name, values in sorted(self._samples.items())}
            )
        return TelemetrySnapshot(
            counters=counters,
            timings_seconds=timings,
            samples_seconds=samples,
        )

    def reset(self) -> None:
        with self._lock:
            self._counters.clear()
            self._timings.clear()
            self._samples.clear()

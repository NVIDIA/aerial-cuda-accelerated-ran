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

"""Immutable serial-equivalent Phase-3 sweep plans."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Generic, Protocol, TypeVar

import torch

from .batch import BatchLane, BatchLayout, BatchSpec

ResultT = TypeVar("ResultT")
PointT = TypeVar("PointT")


@dataclass(frozen=True, slots=True)
class SweepResult(Generic[ResultT]):
    layout: BatchLayout
    values: tuple[ResultT, ...]

    def lane(self, serial_index: int) -> tuple[BatchLane, ResultT]:
        return self.layout.lanes[serial_index], self.values[serial_index]


@dataclass(frozen=True, slots=True)
class SweepPlan(Generic[ResultT]):
    specification: BatchSpec
    execute_lane: Callable[[BatchLane], ResultT]

    @property
    def layout(self) -> BatchLayout:
        return BatchLayout.expand(self.specification)

    def run_serial(self) -> SweepResult[ResultT]:
        layout = self.layout
        return SweepResult(
            layout, tuple(self.execute_lane(lane) for lane in layout.lanes)
        )

    def run(self) -> SweepResult[ResultT]:
        """Run in accepted serial order; optimized executors may override later."""

        return self.run_serial()


class PerformanceSweepStrategy(str, Enum):
    """Numerical ownership selected explicitly by a performance family."""

    DIRECT_PLAN = "direct-plan"
    SESSION = "session"
    NATIVE_DOWNLINK = "native-downlink"
    NATIVE_RUNSIM = "native-runsim"


@dataclass(frozen=True, slots=True)
class PerformanceSweepContract:
    """Lifecycle declaration required before a performance sweep executes."""

    strategy: PerformanceSweepStrategy
    plan_lifetime: str
    mutable_state_reset: str
    rng_lifetime: str
    entity_binding: str
    telemetry: str
    result_projection: str

    def __post_init__(self) -> None:
        if self.plan_lifetime not in {"point", "signature"}:
            raise ValueError("performance plan lifetime must be point or signature")
        if self.rng_lifetime not in {"point", "signature", "sweep"}:
            raise ValueError(
                "performance RNG lifetime must be point, signature, or sweep"
            )
        for name in (
            "mutable_state_reset",
            "entity_binding",
            "telemetry",
            "result_projection",
        ):
            if not getattr(self, name):
                raise ValueError(f"performance {name} declaration is required")


@dataclass(frozen=True, slots=True)
class PerformanceSweepPoint(Generic[PointT]):
    identity: str
    signature: str
    value: PointT

    def __post_init__(self) -> None:
        if not self.identity or not self.signature:
            raise ValueError("performance point identity and signature are required")


class PerformancePointExecutor(Protocol[PointT, ResultT]):
    def prepare(self) -> None: ...
    def run(self, point: PointT) -> ResultT: ...
    def reset(self, point: PointT) -> None: ...
    def close(self) -> None: ...


@dataclass(slots=True)
class CallablePerformancePointExecutor(Generic[PointT, ResultT]):
    execute: Callable[[PointT], ResultT]
    reset_state: Callable[[PointT], None] = lambda _point: None
    close_state: Callable[[], None] = lambda: None
    prepare_state: Callable[[], None] = lambda: None

    def prepare(self) -> None:
        self.prepare_state()

    def run(self, point: PointT) -> ResultT:
        return self.execute(point)

    def reset(self, point: PointT) -> None:
        self.reset_state(point)

    def close(self) -> None:
        self.close_state()


@dataclass(frozen=True, slots=True)
class PerformanceSweepRunner(Generic[PointT, ResultT]):
    """Serial-order runner with explicit signature-bound reconstruction."""

    contract: PerformanceSweepContract

    def run(
        self,
        points: tuple[PerformanceSweepPoint[PointT], ...],
        executor_factory: Callable[
            [PerformanceSweepPoint[PointT]],
            PerformancePointExecutor[PointT, ResultT],
        ],
    ) -> tuple[ResultT, ...]:
        identities = tuple(point.identity for point in points)
        if len(identities) != len(set(identities)):
            raise ValueError("performance sweep point identities must be unique")
        results: list[ResultT] = []
        executor: PerformancePointExecutor[PointT, ResultT] | None = None
        executors: dict[str, PerformancePointExecutor[PointT, ResultT]] = {}
        try:
            for point in points:
                if self.contract.plan_lifetime == "signature":
                    executor = executors.get(point.signature)
                    if executor is None:
                        executor = executor_factory(point)
                        executor.prepare()
                        executors[point.signature] = executor
                    else:
                        executor.reset(point.value)
                else:
                    if executor is not None:
                        executor.close()
                    executor = executor_factory(point)
                    executor.prepare()
                results.append(executor.run(point.value))
        finally:
            if self.contract.plan_lifetime == "signature":
                for value in executors.values():
                    value.close()
            elif executor is not None:
                executor.close()
        return tuple(results)


class DeviceCounterAccumulator:
    """Fixed-address performance counters copied to the host only on demand."""

    def __init__(self, names: tuple[str, ...], *, device: torch.device | str) -> None:
        if (
            not names
            or len(names) != len(set(names))
            or any(not name for name in names)
        ):
            raise ValueError("device performance counters require unique names")
        target = torch.device(device)
        self._values = {
            name: torch.zeros((), dtype=torch.int64, device=target) for name in names
        }
        self._pointers = {
            name: value.data_ptr() for name, value in self._values.items()
        }

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._values)

    def tensor(self, name: str) -> torch.Tensor:
        return self._values[name]

    def add(self, values: dict[str, torch.Tensor | int]) -> None:
        if tuple(values) != self.names:
            raise ValueError("device performance counter layout changed")
        for name, value in values.items():
            self._values[name].add_(
                torch.as_tensor(
                    value, dtype=torch.int64, device=self._values[name].device
                )
            )
        self.validate_pointers()

    def reset(self) -> None:
        for value in self._values.values():
            value.zero_()
        self.validate_pointers()

    def host_snapshot(self) -> dict[str, int]:
        self.validate_pointers()
        return {name: int(value.item()) for name, value in self._values.items()}

    def validate_pointers(self) -> None:
        if any(
            self._values[name].data_ptr() != pointer
            for name, pointer in self._pointers.items()
        ):
            raise RuntimeError("device performance counter pointer changed")


__all__ = [
    "CallablePerformancePointExecutor",
    "DeviceCounterAccumulator",
    "PerformancePointExecutor",
    "PerformanceSweepContract",
    "PerformanceSweepPoint",
    "PerformanceSweepRunner",
    "PerformanceSweepStrategy",
    "SweepPlan",
    "SweepResult",
]

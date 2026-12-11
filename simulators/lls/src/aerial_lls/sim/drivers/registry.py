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

"""Driver and Scenario-contribution registries outside orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
from typing import Callable, Protocol

from .contracts import SessionChannelDriver

CompositeDriverFactory = Callable[[], SessionChannelDriver]


def _ulmix_driver() -> SessionChannelDriver:
    from .uplink import UlMixWorkflowDriver

    return UlMixWorkflowDriver()


def _dlmix_driver() -> SessionChannelDriver:
    from aerial_lls.sim.slots.downlink import DlMixSlotDriver

    return DlMixSlotDriver()


_COMPOSITE_DRIVER_FACTORIES: dict[str, CompositeDriverFactory] = {
    "ulmix": _ulmix_driver,
    "dlmix": _dlmix_driver,
}


def register_composite_driver(
    channel: str, factory: CompositeDriverFactory, *, replace: bool = False
) -> None:
    selected = str(channel).lower()
    if not selected:
        raise ValueError("composite driver name must not be empty")
    if selected in _COMPOSITE_DRIVER_FACTORIES and not replace:
        raise ValueError(f"composite driver {selected!r} is already registered")
    _COMPOSITE_DRIVER_FACTORIES[selected] = factory


def create_composite_driver(channel: str) -> SessionChannelDriver:
    """Create a built-in composite driver by its stable registration name."""

    selected = str(channel).lower()
    try:
        factory = _COMPOSITE_DRIVER_FACTORIES[selected]
    except KeyError as error:
        raise KeyError(f"no registered composite driver {selected!r}") from error
    driver = factory()
    if not isinstance(driver, SessionChannelDriver):
        raise TypeError("composite driver factory returned an invalid driver")
    return driver


@dataclass(frozen=True, slots=True)
class ScenarioContributionRequest:
    """Source-independent input presented to registered Scenario resolvers."""

    workload: object
    scenario: object
    workflow_bindings: tuple[tuple[object, object], ...]
    slot_groups: tuple[tuple[int, tuple[object, ...]], ...]


class ScenarioContributionResolver(Protocol):
    """Resolve and execute one registered Scenario contribution family."""

    name: str
    priority: int

    def matches(self, request: ScenarioContributionRequest) -> bool: ...

    def execute(
        self, request: ScenarioContributionRequest, policy: object
    ) -> object: ...


@dataclass(frozen=True, slots=True)
class CallableScenarioContributionResolver:
    name: str
    matcher: Callable[[ScenarioContributionRequest], bool]
    executor: Callable[[ScenarioContributionRequest, object], object]
    priority: int = 0

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Scenario contribution resolver name must not be empty")

    def matches(self, request: ScenarioContributionRequest) -> bool:
        return bool(self.matcher(request))

    def execute(self, request: ScenarioContributionRequest, policy: object) -> object:
        return self.executor(request, policy)


class ScenarioContributionRegistry:
    """Ordered registration-only dispatch for Scenario contribution families."""

    def __init__(self) -> None:
        self._resolvers: dict[str, ScenarioContributionResolver] = {}
        self._lock = RLock()

    def register(
        self,
        resolver: ScenarioContributionResolver,
        *,
        replace: bool = False,
    ) -> None:
        if not resolver.name:
            raise ValueError("Scenario contribution resolver name must not be empty")
        with self._lock:
            if resolver.name in self._resolvers and not replace:
                raise ValueError(
                    f"Scenario resolver {resolver.name!r} is already registered"
                )
            self._resolvers[resolver.name] = resolver

    def unregister(self, name: str) -> None:
        with self._lock:
            try:
                del self._resolvers[name]
            except KeyError as error:
                raise KeyError(f"unknown Scenario resolver {name!r}") from error

    @property
    def resolvers(self) -> tuple[ScenarioContributionResolver, ...]:
        with self._lock:
            return tuple(
                sorted(
                    self._resolvers.values(),
                    key=lambda value: (-int(value.priority), value.name),
                )
            )

    def resolve(
        self, request: ScenarioContributionRequest
    ) -> ScenarioContributionResolver:
        matches = tuple(
            resolver for resolver in self.resolvers if resolver.matches(request)
        )
        if not matches:
            raise KeyError("no Scenario contribution resolver accepted the request")
        highest = matches[0].priority
        peers = tuple(value for value in matches if value.priority == highest)
        if len(peers) != 1:
            raise ValueError(
                "ambiguous Scenario contribution resolvers: "
                + ", ".join(value.name for value in peers)
            )
        return peers[0]


__all__ = [
    "CallableScenarioContributionResolver",
    "ScenarioContributionRegistry",
    "ScenarioContributionRequest",
    "ScenarioContributionResolver",
    "create_composite_driver",
    "register_composite_driver",
]

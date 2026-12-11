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

"""Typed child-contribution boundary for the aggregate RUNSIM schedule."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Protocol

from aerial_lls.runtime import RunSimOwnerComponents
from aerial_lls.sim.runsim.configuration import ResolvedRunSimConfiguration

RunSimDirection = Literal["ul", "dl"]


@dataclass(frozen=True, slots=True)
class RunSimSlotContributionRequest:
    """One direction-specific child request resolved by the parent schedule."""

    allocation: Any
    slot_system: Any
    slot_index: int
    multi_slot: bool


@dataclass(slots=True)
class RunSimExecutionContext:
    """Persistent state shared by child plans within one RUNSIM transaction."""

    configuration: ResolvedRunSimConfiguration
    runtime_state: Any
    owners: RunSimOwnerComponents
    system: Any
    control: Any
    users: list[Any]
    gnb: Any
    uplink_channels: list[Any]
    downlink_channels: list[Any]
    interferers: list[Any]


class RunSimChildContribution(Protocol):
    """Persistent child plan invoked by the aggregate schedule."""

    direction: RunSimDirection

    def execute(
        self,
        request: RunSimSlotContributionRequest,
        context: RunSimExecutionContext,
    ) -> None: ...


@dataclass(frozen=True, slots=True)
class RunSimContributionRegistry:
    """Fail-closed direction-to-child-plan registry."""

    children: tuple[RunSimChildContribution, ...]

    def __post_init__(self) -> None:
        directions = tuple(child.direction for child in self.children)
        if directions != ("ul", "dl"):
            raise ValueError(
                "RUNSIM child registry requires exactly ordered UL and DL contributors"
            )

    def execute(
        self,
        direction: RunSimDirection,
        request: RunSimSlotContributionRequest,
        context: RunSimExecutionContext,
    ) -> None:
        for child in self.children:
            if child.direction == direction:
                child.execute(request, context)
                return
        raise ValueError(f"RUNSIM has no child contributor for {direction!r}")


def default_runsim_contributions() -> RunSimContributionRegistry:
    """Create the reviewed persistent UL/DL child-plan inventory."""

    from aerial_lls.sim.runsim.downlink_contribution import (
        RunSimDownlinkContribution,
    )
    from aerial_lls.sim.runsim.uplink_contribution import RunSimUplinkContribution

    return RunSimContributionRegistry(
        (RunSimUplinkContribution(), RunSimDownlinkContribution())
    )


__all__ = [
    "RunSimChildContribution",
    "RunSimContributionRegistry",
    "RunSimDirection",
    "RunSimExecutionContext",
    "RunSimSlotContributionRequest",
    "default_runsim_contributions",
]

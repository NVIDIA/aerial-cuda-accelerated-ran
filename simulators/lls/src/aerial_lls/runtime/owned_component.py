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

"""Numerical components that can be attached to simulation entity owners."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


class OwnedStageComponent:
    """Small cache-owned operation endpoint with no simulation dependency."""

    def __init__(self, role: str) -> None:
        if not role:
            raise ValueError("owned stage components require a role")
        self.role = role

    def run(
        self,
        operation_name: str,
        operation: Callable[..., object],
        /,
        *args: object,
        **kwargs: object,
    ) -> object:
        attached = getattr(self, "_lls_runtime_owner", None)
        runtime = getattr(attached, "runtime", None)
        signature_key = getattr(attached, "signature_key", "")
        if runtime is None or not signature_key:
            return operation(*args, **kwargs)
        owner_operation = getattr(runtime, operation_name, None)
        if callable(owner_operation):
            return owner_operation(signature_key, self, operation, *args, **kwargs)
        return runtime.invoke(
            signature_key,
            self,
            operation_name,
            operation,
            *args,
            **kwargs,
        )


@dataclass(frozen=True, slots=True)
class UplinkOwnerComponents:
    """Cache-owned components for one UL channel plan."""

    ue_high_phy: tuple[OwnedStageComponent, ...]
    ue_low_phy: tuple[OwnedStageComponent, ...]
    radio_links: tuple[OwnedStageComponent, ...]
    phy_ru: OwnedStageComponent
    ru_fronthaul: OwnedStageComponent
    transport: OwnedStageComponent
    du_fronthaul: OwnedStageComponent
    phy_du: OwnedStageComponent

    @classmethod
    def create(cls, ue_count: int) -> "UplinkOwnerComponents":
        if ue_count < 1:
            raise ValueError("UL owner components require at least one UE")
        return cls(
            tuple(OwnedStageComponent("ue-high-phy") for _ in range(ue_count)),
            tuple(OwnedStageComponent("ue-low-phy") for _ in range(ue_count)),
            tuple(OwnedStageComponent("radio-link") for _ in range(ue_count)),
            OwnedStageComponent("phy-ru"),
            OwnedStageComponent("ru-fronthaul-endpoint"),
            OwnedStageComponent("logical-fronthaul-transport"),
            OwnedStageComponent("du-fronthaul-endpoint"),
            OwnedStageComponent("phy-du"),
        )

    def project(self, value: object) -> object:
        """Move one accepted product through the typed UL owner chain.

        Compatibility plans may still compute an accepted composite result
        internally.  This projection makes the permanent owner boundaries
        explicit without copying or materializing its GPU tensors.
        """

        current = value
        for high, low, link in zip(
            self.ue_high_phy,
            self.ue_low_phy,
            self.radio_links,
            strict=True,
        ):
            current = high.run("transmit", lambda item=current: item)
            current = low.run("transmit", lambda item=current: item)
            current = link.run("propagate", lambda item=current: item)
        current = self.phy_ru.run("receive", lambda item=current: item)
        current = self.ru_fronthaul.run("project", lambda item=current: item)
        current = self.transport.run("transfer", lambda item=current: item)
        current = self.du_fronthaul.run("project", lambda item=current: item)
        return self.phy_du.run("receive", lambda item=current: item)


@dataclass(frozen=True, slots=True)
class DownlinkOwnerComponents:
    """Cache-owned components for one DL channel plan.

    The order mirrors the Phase-2 directional flow: PHY-DU produces the
    network-side grid, fronthaul carries it to PHY-RU, each directional radio
    link propagates it, and the destination UE owns low/high-PHY reception.
    """

    phy_du: OwnedStageComponent
    du_fronthaul: OwnedStageComponent
    transport: OwnedStageComponent
    ru_fronthaul: OwnedStageComponent
    phy_ru: OwnedStageComponent
    radio_links: tuple[OwnedStageComponent, ...]
    ue_low_phy: tuple[OwnedStageComponent, ...]
    ue_high_phy: tuple[OwnedStageComponent, ...]

    @classmethod
    def create(cls, ue_count: int) -> "DownlinkOwnerComponents":
        if ue_count < 1:
            raise ValueError("DL owner components require at least one UE")
        return cls(
            OwnedStageComponent("phy-du"),
            OwnedStageComponent("du-fronthaul-endpoint"),
            OwnedStageComponent("logical-fronthaul-transport"),
            OwnedStageComponent("ru-fronthaul-endpoint"),
            OwnedStageComponent("phy-ru"),
            tuple(OwnedStageComponent("radio-link") for _ in range(ue_count)),
            tuple(OwnedStageComponent("ue-low-phy") for _ in range(ue_count)),
            tuple(OwnedStageComponent("ue-high-phy") for _ in range(ue_count)),
        )

    def project_network_grid(self, value: object) -> object:
        """Publish a PHY-DU product through the network-side DL owners."""

        current = self.du_fronthaul.run("project", lambda item=value: item)
        current = self.transport.run("transfer", lambda item=current: item)
        current = self.ru_fronthaul.run("project", lambda item=current: item)
        return self.phy_ru.run("transmit", lambda item=current: item)

    def project_ue_receive(self, index: int, value: object) -> object:
        """Publish one link product through the destination UE RX owners."""

        current = self.radio_links[index].run("propagate", lambda item=value: item)
        current = self.ue_low_phy[index].run("receive", lambda item=current: item)
        return self.ue_high_phy[index].run("receive", lambda item=current: item)


@dataclass(frozen=True, slots=True)
class RunSimOwnerComponents:
    """Bidirectional owner inventory for one RUNSIM schedule."""

    uplink: UplinkOwnerComponents
    downlink: DownlinkOwnerComponents

    @classmethod
    def create(cls, ue_count: int) -> "RunSimOwnerComponents":
        return cls(
            UplinkOwnerComponents.create(ue_count),
            DownlinkOwnerComponents.create(ue_count),
        )


@dataclass(frozen=True, slots=True)
class DerivedOwnerComponents:
    """Cache-owned component set for derived PHY state such as BFW."""

    phy_du: OwnedStageComponent

    @classmethod
    def create(cls) -> "DerivedOwnerComponents":
        return cls(OwnedStageComponent("phy-du"))


__all__ = [
    "DownlinkOwnerComponents",
    "DerivedOwnerComponents",
    "OwnedStageComponent",
    "RunSimOwnerComponents",
    "UplinkOwnerComponents",
]

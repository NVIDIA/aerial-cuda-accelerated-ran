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

"""Session-owned runtime entity bindings.

The public objects in :mod:`aerial_lls.sim.entities` are immutable authoring
specifications. These objects are the corresponding internal owners. Prepared
component lifetimes remain controlled by the session plan cache, while each
entity owns the port through which its component is reached.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

from aerial_lls.sim.control.fapi import DuMacRuntime, UeMacRuntime
from aerial_lls.sim.session.components import (
    DuFronthaulEndpointRuntime,
    LogicalFronthaulTransportRuntime,
    OwnedComponentRuntime,
    PhyDuRuntime,
    PhyRuRuntime,
    RadioLinkRuntime,
    RuFronthaulEndpointRuntime,
    RuntimeComponentBinding,
    UeHighPhyRuntime,
    UeLowPhyRuntime,
)

if TYPE_CHECKING:
    from aerial_lls.sim.session import SimulationTopology
    from aerial_lls.sim.topology import FronthaulSplitProfile, ResolvedScenario


@dataclass(frozen=True, slots=True)
class CellContext:
    id: str
    gnb_id: str
    du_id: str
    radio_unit_ids: tuple[str, ...]
    fronthaul_association_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class GnbEntity:
    id: str
    du_ids: tuple[str, ...]


@dataclass(slots=True)
class DuEntity:
    id: str
    gnb_id: str
    cell_ids: tuple[str, ...]
    radio_unit_ids: tuple[str, ...]
    mac: DuMacRuntime = field(default_factory=DuMacRuntime)
    phy_du: PhyDuRuntime = field(default_factory=PhyDuRuntime)
    fronthaul: DuFronthaulEndpointRuntime = field(
        default_factory=DuFronthaulEndpointRuntime
    )


@dataclass(slots=True)
class RadioUnitEntity:
    id: str
    cell_ids: tuple[str, ...]
    fronthaul: RuFronthaulEndpointRuntime = field(
        default_factory=RuFronthaulEndpointRuntime
    )
    phy_ru: PhyRuRuntime = field(default_factory=PhyRuRuntime)


@dataclass(slots=True)
class UeEntity:
    id: str
    serving_cell_ids: tuple[str, ...]
    radio_link_ids: tuple[str, ...]
    mac: UeMacRuntime = field(init=False)
    high_phy: UeHighPhyRuntime = field(default_factory=UeHighPhyRuntime)
    low_phy: UeLowPhyRuntime = field(default_factory=UeLowPhyRuntime)

    def __post_init__(self) -> None:
        self.mac = UeMacRuntime(self.id)


@dataclass(slots=True)
class RadioLinkEntity:
    id: str
    ue_id: str
    cell_id: str
    radio_unit_id: str
    direction: str = "ul"
    pipeline: RadioLinkRuntime = field(default_factory=RadioLinkRuntime)


@dataclass(slots=True)
class FronthaulAssociationRuntime:
    id: str
    du_id: str
    radio_unit_id: str
    cell_id: str = "cell-0"
    split_profile: FronthaulSplitProfile | None = None
    transport: LogicalFronthaulTransportRuntime = field(
        default_factory=LogicalFronthaulTransportRuntime
    )


type _EntityStatePublication = tuple[
    tuple[tuple[DuEntity, object, object | None, tuple[object, ...]], ...],
    tuple[tuple[UeEntity, object, object | None], ...],
    tuple[tuple[OwnedComponentRuntime, dict[str, object]], ...],
]


@dataclass(frozen=True, slots=True)
class EntityRuntimeStateSnapshot:
    """Immutable value projection of all committed entity-owned state."""

    du_macs: tuple[tuple[str, object, object | None, tuple[object, ...]], ...]
    ue_macs: tuple[tuple[str, object, object | None], ...]
    component_states: tuple[tuple[str, str, tuple[tuple[str, object], ...]], ...]
    schema: str = "lls.entity-runtime-state-snapshot.v1"


@dataclass(slots=True)
class SimulationEntities:
    """Validated entity registry owned by one :class:`SimulationSession`."""

    gnbs: tuple[GnbEntity, ...]
    dus: tuple[DuEntity, ...]
    cells: tuple[CellContext, ...]
    radio_units: tuple[RadioUnitEntity, ...]
    ues: tuple[UeEntity, ...]
    radio_links: tuple[RadioLinkEntity, ...]
    fronthaul_associations: tuple[FronthaulAssociationRuntime, ...]

    def __post_init__(self) -> None:
        for name in (
            "gnbs",
            "dus",
            "cells",
            "radio_units",
            "ues",
            "radio_links",
            "fronthaul_associations",
        ):
            values = tuple(getattr(self, name))
            identities = tuple(value.id for value in values)
            if len(identities) != len(set(identities)):
                raise ValueError(f"runtime {name} require unique IDs")
            setattr(self, name, values)

    @classmethod
    def from_topology(
        cls, topology: "SimulationTopology | ResolvedScenario"
    ) -> "SimulationEntities":
        from aerial_lls.sim.topology import ResolvedScenario

        if isinstance(topology, ResolvedScenario):
            associations = tuple(
                FronthaulAssociationRuntime(
                    id=value.id,
                    du_id=value.du_id,
                    radio_unit_id=value.radio_unit_id,
                    cell_id=value.cell_id,
                    split_profile=value.profile,
                )
                for value in topology.fronthaul_associations
            )
            links = tuple(
                RadioLinkEntity(
                    id=value.id,
                    ue_id=value.ue_id,
                    cell_id=value.cell_id,
                    radio_unit_id=value.radio_unit_id,
                    direction=value.direction,
                )
                for value in topology.radio_links
            )
            return cls(
                gnbs=tuple(
                    GnbEntity(value.id, value.du_ids) for value in topology.gnbs
                ),
                dus=tuple(
                    DuEntity(
                        id=value.id,
                        gnb_id=value.gnb_id,
                        cell_ids=value.cell_ids,
                        radio_unit_ids=tuple(
                            dict.fromkeys(
                                item.radio_unit_id
                                for item in topology.fronthaul_associations
                                if item.du_id == value.id
                            )
                        ),
                    )
                    for value in topology.dus
                ),
                cells=tuple(
                    CellContext(
                        id=value.id,
                        gnb_id=value.gnb_id,
                        du_id=value.du_id,
                        radio_unit_ids=tuple(
                            dict.fromkeys(
                                item.radio_unit_id
                                for item in topology.fronthaul_associations
                                if item.cell_id == value.id
                            )
                        ),
                        fronthaul_association_ids=value.fronthaul_association_ids,
                    )
                    for value in topology.cells
                ),
                radio_units=tuple(
                    RadioUnitEntity(value.id, value.cell_ids)
                    for value in topology.radio_units
                ),
                ues=tuple(
                    UeEntity(
                        value.id,
                        value.serving_cell_ids,
                        value.radio_link_ids,
                    )
                    for value in topology.ues
                ),
                radio_links=links,
                fronthaul_associations=associations,
            )
        links = tuple(
            RadioLinkEntity(
                id=value.link_id,
                ue_id=value.ue_id,
                cell_id=value.cell_id,
                radio_unit_id=value.radio_unit_id,
            )
            for value in topology.radio_links
        )
        return cls(
            gnbs=(GnbEntity(topology.gnb_id, (topology.du_id,)),),
            dus=(
                DuEntity(
                    id=topology.du_id,
                    gnb_id=topology.gnb_id,
                    cell_ids=(topology.cell_id,),
                    radio_unit_ids=(topology.radio_unit_id,),
                ),
            ),
            cells=(
                CellContext(
                    id=topology.cell_id,
                    gnb_id=topology.gnb_id,
                    du_id=topology.du_id,
                    radio_unit_ids=(topology.radio_unit_id,),
                ),
            ),
            radio_units=(RadioUnitEntity(topology.radio_unit_id, (topology.cell_id,)),),
            ues=tuple(
                UeEntity(
                    ue_id,
                    tuple(
                        relation.cell_id
                        for relation in topology.serving_relations
                        if relation.ue_id == ue_id
                    ),
                    tuple(value.id for value in links if value.ue_id == ue_id),
                )
                for ue_id in topology.ue_ids
            ),
            radio_links=links,
            fronthaul_associations=(
                FronthaulAssociationRuntime(
                    id=f"fh-{topology.du_id}-{topology.radio_unit_id}",
                    du_id=topology.du_id,
                    radio_unit_id=topology.radio_unit_id,
                    cell_id=topology.cell_id,
                ),
            ),
        )

    def gnb(self, gnb_id: str) -> GnbEntity:
        return self._by_id(self.gnbs, gnb_id)

    def du(self, du_id: str) -> DuEntity:
        return self._by_id(self.dus, du_id)

    def cell(self, cell_id: str) -> CellContext:
        return self._by_id(self.cells, cell_id)

    def radio_unit(self, radio_unit_id: str) -> RadioUnitEntity:
        return self._by_id(self.radio_units, radio_unit_id)

    def ue(self, ue_id: str) -> UeEntity:
        return self._by_id(self.ues, ue_id)

    def radio_link(self, link_id: str) -> RadioLinkEntity:
        return self._by_id(self.radio_links, link_id)

    def fronthaul_association(self, association_id: str) -> FronthaulAssociationRuntime:
        return self._by_id(self.fronthaul_associations, association_id)

    def bind_components(self, bindings: tuple[RuntimeComponentBinding, ...]) -> None:
        """Bind a channel driver's prepared graph through typed entity owners."""

        for binding in bindings:
            owner = self._component_owner(binding.owner.kind, binding.owner.entity_id)
            owner.bind(binding.signature_key, binding.component)

    def _component_owner(self, kind: str, entity_id: str) -> OwnedComponentRuntime:
        if kind == "ue-high-phy":
            return self.ue(entity_id).high_phy
        if kind == "ue-low-phy":
            return self.ue(entity_id).low_phy
        if kind == "radio-link":
            return self.radio_link(entity_id).pipeline
        if kind == "phy-ru":
            return self.radio_unit(entity_id).phy_ru
        if kind == "ru-fronthaul-endpoint":
            return self.radio_unit(entity_id).fronthaul
        if kind == "logical-fronthaul-transport":
            return self.fronthaul_association(entity_id).transport
        if kind == "du-fronthaul-endpoint":
            return self.du(entity_id).fronthaul
        if kind == "phy-du":
            return self.du(entity_id).phy_du
        raise ValueError(f"unknown runtime component owner {kind!r}")

    def snapshot_committed_state(self) -> EntityRuntimeStateSnapshot:
        components: list[tuple[str, str, tuple[tuple[str, object], ...]]] = []
        for du in self.dus:
            components.extend(
                (
                    ("phy-du", du.id, du.phy_du.snapshot_state()),
                    ("du-fronthaul-endpoint", du.id, du.fronthaul.snapshot_state()),
                )
            )
        for radio_unit in self.radio_units:
            components.extend(
                (
                    (
                        "ru-fronthaul-endpoint",
                        radio_unit.id,
                        radio_unit.fronthaul.snapshot_state(),
                    ),
                    ("phy-ru", radio_unit.id, radio_unit.phy_ru.snapshot_state()),
                )
            )
        for ue in self.ues:
            components.extend(
                (
                    ("ue-high-phy", ue.id, ue.high_phy.snapshot_state()),
                    ("ue-low-phy", ue.id, ue.low_phy.snapshot_state()),
                )
            )
        for link in self.radio_links:
            components.append(("radio-link", link.id, link.pipeline.snapshot_state()))
        for association in self.fronthaul_associations:
            components.append(
                (
                    "logical-fronthaul-transport",
                    association.id,
                    association.transport.snapshot_state(),
                )
            )
        return EntityRuntimeStateSnapshot(
            du_macs=tuple(
                (du.id, du.mac.state, du.mac.last_control, du.mac.last_indications)
                for du in self.dus
            ),
            ue_macs=tuple((ue.id, ue.mac.state, ue.mac.last_grant) for ue in self.ues),
            component_states=tuple(components),
        )

    def publish_committed_state(
        self,
        snapshot: EntityRuntimeStateSnapshot,
        *,
        validate: bool = True,
    ) -> None:
        self._publish_prepared_state(
            self._prepare_state_publication(snapshot, validate=validate)
        )

    def _prepare_state_publication(
        self,
        snapshot: EntityRuntimeStateSnapshot,
        *,
        validate: bool = True,
    ) -> _EntityStatePublication:
        if not isinstance(snapshot, EntityRuntimeStateSnapshot):
            raise TypeError("entity state publication requires a typed snapshot")
        du_targets = tuple(
            (self.du(identity), state, control, indications)
            for identity, state, control, indications in snapshot.du_macs
        )
        ue_targets = tuple(
            (self.ue(identity), state, grant)
            for identity, state, grant in snapshot.ue_macs
        )
        component_targets = tuple(
            (self._component_owner(kind, identity), dict(values))
            for kind, identity, values in snapshot.component_states
        )
        if validate:
            if len(du_targets) != len(self.dus) or len(ue_targets) != len(self.ues):
                raise ValueError("entity state snapshot does not cover the topology")
        return du_targets, ue_targets, component_targets

    def _publish_prepared_state(self, publication: _EntityStatePublication) -> None:
        du_targets, ue_targets, component_targets = publication
        for du, state, control, indications in du_targets:
            du.mac.state = state
            du.mac.last_control = control
            du.mac.last_indications = indications
        for ue, state, grant in ue_targets:
            ue.mac.state = state
            ue.mac.last_grant = grant
        for owner, values in component_targets:
            owner._publish_prepared_state(values)

    @staticmethod
    def _by_id(values: tuple[object, ...], identity: str):
        try:
            return next(value for value in values if value.id == identity)
        except StopIteration as error:
            raise KeyError(identity) from error

    def clear_component_bindings(self) -> None:
        for du in self.dus:
            du.phy_du.clear()
            du.fronthaul.clear()
        for radio_unit in self.radio_units:
            radio_unit.fronthaul.clear()
            radio_unit.phy_ru.clear()
        for ue in self.ues:
            ue.high_phy.clear()
            ue.low_phy.clear()
        for link in self.radio_links:
            link.pipeline.clear()
        for association in self.fronthaul_associations:
            association.transport.clear()

    def set_component_operation_hook(self, hook: Callable[[str], None] | None) -> None:
        for owner in self._component_owners():
            owner.set_operation_hook(hook)

    def _component_owners(self) -> tuple[OwnedComponentRuntime, ...]:
        return (
            *(owner for du in self.dus for owner in (du.phy_du, du.fronthaul)),
            *(
                owner
                for radio_unit in self.radio_units
                for owner in (radio_unit.fronthaul, radio_unit.phy_ru)
            ),
            *(owner for ue in self.ues for owner in (ue.high_phy, ue.low_phy)),
            *(link.pipeline for link in self.radio_links),
            *(association.transport for association in self.fronthaul_associations),
        )

    def clear_component_state(self) -> None:
        for du in self.dus:
            du.phy_du.clear_state()
            du.fronthaul.clear_state()
        for radio_unit in self.radio_units:
            radio_unit.fronthaul.clear_state()
            radio_unit.phy_ru.clear_state()
        for ue in self.ues:
            ue.high_phy.clear_state()
            ue.low_phy.clear_state()
        for link in self.radio_links:
            link.pipeline.clear_state()
        for association in self.fronthaul_associations:
            association.transport.clear_state()


__all__ = [
    "CellContext",
    "DuEntity",
    "EntityRuntimeStateSnapshot",
    "FronthaulAssociationRuntime",
    "GnbEntity",
    "RadioLinkEntity",
    "RadioUnitEntity",
    "SimulationEntities",
    "UeEntity",
]

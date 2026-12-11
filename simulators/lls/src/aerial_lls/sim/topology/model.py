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

"""Phase-2 static topology authoring and pure resolution.

The legacy :class:`aerial_lls.sim.Scenario` remains the accepted simple API and
serialized v1/v2 schema.  This module adds the wider immutable topology model
without changing numerical channel behavior.  Resolution validates references,
derives ownership/routing, and remains separate from executable capability
selection.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any, Literal, Mapping

import yaml

from aerial_lls.runtime import EntityIds
from aerial_lls.sim.errors import CapabilityError, ScenarioSchemaError
from aerial_lls.sim.topology.config import Carrier, Grid

from .entities import (
    AwgnRadioLink,
    CdlRadioLink,
    RadioLink,
    TdlRadioLink,
)
from .provenance import ResolutionEvent, ResolutionTrace

SCENARIO_SPEC_SCHEMA = "lls.scenario-spec.v1"
type Direction = Literal["ul", "dl", "control"]

_CHANNEL_DIRECTIONS: Mapping[str, Direction] = {
    "pusch": "ul",
    "pucch": "ul",
    "prach": "ul",
    "srs": "ul",
    "pdsch": "dl",
    "pdcch": "dl",
    "ssb": "dl",
    "csirs": "dl",
    "bfw": "control",
}


def _identifier(value: object, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a nonempty string")
    return value


def _unique(values: tuple[object, ...], *, name: str) -> None:
    identities = tuple(getattr(value, "id") for value in values)
    if len(identities) != len(set(identities)):
        raise ValueError(f"{name} require unique IDs")


def _strict_mapping(value: object, *, name: str, allowed: set[str]) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ScenarioSchemaError(f"{name} must be a mapping")
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ScenarioSchemaError(f"unknown {name} fields: {', '.join(unknown)}")
    return value


def _field_names(value: type[object]) -> set[str]:
    return {item.name for item in fields(value)}


@dataclass(frozen=True, slots=True)
class GnbSpec:
    id: str
    du_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _identifier(self.id, "gNB id")
        values = tuple(self.du_ids)
        if not values or len(values) != len(set(values)):
            raise ValueError("gNB requires unique DU IDs")
        for value in values:
            _identifier(value, "gNB DU id")
        object.__setattr__(self, "du_ids", values)


@dataclass(frozen=True, slots=True)
class DuSpec:
    id: str
    gnb_id: str
    cell_ids: tuple[str, ...]
    timing_domain_id: str = "td-0"

    def __post_init__(self) -> None:
        _identifier(self.id, "DU id")
        _identifier(self.gnb_id, "DU gNB id")
        _identifier(self.timing_domain_id, "DU timing-domain id")
        values = tuple(self.cell_ids)
        if not values or len(values) != len(set(values)):
            raise ValueError("DU requires unique cell IDs")
        for value in values:
            _identifier(value, "DU cell id")
        object.__setattr__(self, "cell_ids", values)


@dataclass(frozen=True, slots=True)
class CellSpec:
    id: str
    du_id: str
    carrier: Carrier
    grid: Grid

    def __post_init__(self) -> None:
        _identifier(self.id, "cell id")
        _identifier(self.du_id, "cell DU id")
        if not isinstance(self.carrier, Carrier) or not isinstance(self.grid, Grid):
            raise TypeError("cell carrier and grid must use aerial_lls.sim types")


@dataclass(frozen=True, slots=True)
class RadioUnitSpec:
    id: str
    antennas: int
    cell_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _identifier(self.id, "radio-unit id")
        if type(self.antennas) is not int or self.antennas < 1:
            raise ValueError("radio-unit antennas must be positive")
        values = tuple(self.cell_ids)
        if not values or len(values) != len(set(values)):
            raise ValueError("radio unit requires unique cell IDs")
        object.__setattr__(self, "cell_ids", values)


@dataclass(frozen=True, slots=True)
class UeSpec:
    id: str
    antennas: int

    def __post_init__(self) -> None:
        _identifier(self.id, "UE id")
        if type(self.antennas) is not int or self.antennas < 1:
            raise ValueError("UE antennas must be positive")


@dataclass(frozen=True, slots=True)
class ServingRelationSpec:
    ue_id: str
    cell_id: str
    role: Literal["primary", "secondary", "candidate"] = "primary"
    scheduling_enabled: bool = True
    valid_from_slot: int = 0
    valid_until_slot: int | None = None

    def __post_init__(self) -> None:
        _identifier(self.ue_id, "serving-relation UE id")
        _identifier(self.cell_id, "serving-relation cell id")
        if self.role not in ("primary", "secondary", "candidate"):
            raise ValueError("serving-relation role is invalid")
        if type(self.valid_from_slot) is not int or self.valid_from_slot < 0:
            raise ValueError("serving-relation start slot must be nonnegative")
        if self.valid_until_slot is not None and (
            type(self.valid_until_slot) is not int
            or self.valid_until_slot <= self.valid_from_slot
        ):
            raise ValueError("serving-relation end slot must follow its start")


@dataclass(frozen=True, slots=True)
class FronthaulSplitProfile:
    profile_id: str = "logical_fd_du_port"
    version: int = 1
    dl_precoding_owner: Literal["phy_du", "phy_ru"] = "phy_du"
    dl_bfw_owner: Literal["phy_du", "phy_ru"] = "phy_du"
    ul_bfw_owner: Literal["phy_du", "phy_ru"] = "phy_du"
    dl_port_expansion_owner: Literal["phy_du", "phy_ru"] = "phy_du"
    ul_port_reduction_owner: Literal["phy_du", "phy_ru"] = "phy_du"
    dl_ofdm_owner: Literal["phy_du", "phy_ru"] = "phy_ru"
    ul_ofdm_owner: Literal["phy_du", "phy_ru"] = "phy_ru"
    transfer_domain: Literal["frequency", "time"] = "frequency"
    dl_plane_kind: Literal["layer", "du_port", "ru_port"] = "du_port"
    ul_plane_kind: Literal["layer", "du_port", "ru_port"] = "ru_port"
    compression_owner_dl: Literal["none", "du_fh_endpoint"] = "none"
    compression_owner_ul: Literal["none", "ru_fh_endpoint"] = "none"

    def __post_init__(self) -> None:
        _identifier(self.profile_id, "fronthaul profile id")
        if type(self.version) is not int or self.version < 1:
            raise ValueError("fronthaul profile version must be positive")

    @property
    def name(self) -> str:
        """Compatibility spelling for pre-v2 topology readers."""

        return self.profile_id

    def require_supported(self) -> None:
        """Fail closed unless the current logical FD endpoint path can run it."""

        supported = FronthaulSplitProfile()
        if self != supported:
            raise CapabilityError(
                "current execution supports only fronthaul profile "
                f"{supported.profile_id!r} v{supported.version}; received "
                f"{self.profile_id!r} v{self.version} with different placement"
            )


@dataclass(frozen=True, slots=True)
class FronthaulAssociationSpec:
    id: str
    du_id: str
    radio_unit_id: str
    cell_id: str
    profile: FronthaulSplitProfile = FronthaulSplitProfile()

    def __post_init__(self) -> None:
        _identifier(self.id, "fronthaul-association id")
        _identifier(self.du_id, "fronthaul-association DU id")
        _identifier(self.radio_unit_id, "fronthaul-association RU id")
        _identifier(self.cell_id, "fronthaul-association cell id")
        if not isinstance(self.profile, FronthaulSplitProfile):
            raise TypeError("fronthaul association requires a split profile")


@dataclass(frozen=True, slots=True)
class DirectionalRadioLinkSpec:
    id: str
    direction: Literal["ul", "dl"]
    radio_unit_id: str
    ue_id: str
    cell_id: str
    channel_model: RadioLink | None = None
    shared_realization_id: str | None = None

    def __post_init__(self) -> None:
        _identifier(self.id, "radio-link id")
        if self.direction not in ("ul", "dl"):
            raise ValueError("radio-link direction must be 'ul' or 'dl'")
        _identifier(self.radio_unit_id, "radio-link RU id")
        _identifier(self.ue_id, "radio-link UE id")
        _identifier(self.cell_id, "radio-link cell id")
        if self.shared_realization_id is not None:
            _identifier(self.shared_realization_id, "shared realization id")
        model = self.channel_model
        if model is not None and (
            model.radio_unit_id,
            model.ue_id,
            model.cell_id,
        ) != (self.radio_unit_id, self.ue_id, self.cell_id):
            raise ValueError("radio-link model endpoints do not match the link")


@dataclass(frozen=True, slots=True)
class ChannelAllocationSpec:
    id: str
    channel: str
    direction: Direction
    cell_id: str
    ue_ids: tuple[str, ...] = ()
    radio_unit_id: str | None = None
    slot_offset: int = 0

    def __post_init__(self) -> None:
        _identifier(self.id, "allocation id")
        _identifier(self.channel, "allocation channel")
        if self.direction not in ("ul", "dl", "control"):
            raise ValueError("allocation direction is invalid")
        expected = _CHANNEL_DIRECTIONS.get(self.channel)
        if expected is not None and expected != self.direction:
            raise ValueError(
                f"{self.channel} requires direction {expected!r}, "
                f"not {self.direction!r}"
            )
        _identifier(self.cell_id, "allocation cell id")
        values = tuple(self.ue_ids)
        if len(values) != len(set(values)):
            raise ValueError("allocation requires unique UE IDs")
        for value in values:
            _identifier(value, "allocation UE id")
        if self.radio_unit_id is not None:
            _identifier(self.radio_unit_id, "allocation RU id")
        if type(self.slot_offset) is not int or self.slot_offset < 0:
            raise ValueError("allocation slot offset must be nonnegative")
        object.__setattr__(self, "ue_ids", values)


@dataclass(frozen=True, slots=True)
class ScenarioSpec:
    """Serializable Phase-2 static topology and allocation intent."""

    gnbs: tuple[GnbSpec, ...]
    dus: tuple[DuSpec, ...]
    cells: tuple[CellSpec, ...]
    radio_units: tuple[RadioUnitSpec, ...]
    ues: tuple[UeSpec, ...]
    serving_relations: tuple[ServingRelationSpec, ...]
    radio_links: tuple[DirectionalRadioLinkSpec, ...]
    fronthaul_associations: tuple[FronthaulAssociationSpec, ...]
    allocations: tuple[ChannelAllocationSpec, ...] = ()
    schema: str = SCENARIO_SPEC_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != SCENARIO_SPEC_SCHEMA:
            raise ValueError(f"scenario spec schema must be {SCENARIO_SPEC_SCHEMA!r}")
        for name in (
            "gnbs",
            "dus",
            "cells",
            "radio_units",
            "ues",
            "serving_relations",
            "radio_links",
            "fronthaul_associations",
            "allocations",
        ):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        expected_types = {
            "gnbs": GnbSpec,
            "dus": DuSpec,
            "cells": CellSpec,
            "radio_units": RadioUnitSpec,
            "ues": UeSpec,
            "serving_relations": ServingRelationSpec,
            "radio_links": DirectionalRadioLinkSpec,
            "fronthaul_associations": FronthaulAssociationSpec,
            "allocations": ChannelAllocationSpec,
        }
        for name, expected_type in expected_types.items():
            if any(
                not isinstance(value, expected_type) for value in getattr(self, name)
            ):
                raise TypeError(f"{name} must contain {expected_type.__name__} objects")
        for name in (
            "gnbs",
            "dus",
            "cells",
            "radio_units",
            "ues",
            "radio_links",
            "fronthaul_associations",
            "allocations",
        ):
            _unique(getattr(self, name), name=name.replace("_", " "))
        if not self.gnbs or not self.dus or not self.cells:
            raise ValueError("scenario spec requires at least one gNB, DU, and cell")

    @classmethod
    def from_scenario(cls, scenario: object) -> ScenarioSpec:
        """Project the legacy simple API into the target topology schema."""

        channel_cells, channel_ues = _legacy_scenario_endpoint_ids(scenario)
        if scenario.gnb is None:
            cell_ids = channel_cells or ("cell-0",)
            cells = tuple(
                CellSpec(
                    id=value, du_id="du-0", carrier=scenario.carrier, grid=scenario.grid
                )
                for value in cell_ids
            )
            gnbs = (GnbSpec("gnb-0", ("du-0",)),)
            dus = (DuSpec("du-0", "gnb-0", cell_ids),)
            ues = tuple(UeSpec(value, 1) for value in (channel_ues or ("ue-0",)))
            radio_units = (RadioUnitSpec("ru-0", scenario.grid.n_ant, cell_ids),)
            legacy_links: tuple[RadioLink, ...] = ()
        else:
            if scenario.du is None:
                raise ValueError("legacy scenario topology requires a DU")
            gnbs = (GnbSpec(scenario.gnb.id, (scenario.du.id,)),)
            dus = (
                DuSpec(
                    scenario.du.id,
                    scenario.du.gnb_id,
                    scenario.du.cell_ids,
                ),
            )
            cells = tuple(
                CellSpec(
                    id=value.id,
                    du_id=scenario.du.id,
                    carrier=scenario.carrier,
                    grid=scenario.grid,
                )
                for value in scenario.gnb.cells
            )
            ues = tuple(UeSpec(value.id, value.antennas) for value in scenario.ues)
            radio_units = tuple(
                RadioUnitSpec(value.id, value.antennas, value.cell_ids)
                for value in scenario.radio_units
            )
            legacy_links = tuple(scenario.radio_links)
        relations = _legacy_scenario_serving_relations(scenario)
        links = _legacy_scenario_directional_links(legacy_links, radio_units, relations)
        du_by_cell = {cell.id: cell.du_id for cell in cells}
        associations = tuple(
            FronthaulAssociationSpec(
                id=f"fh-{du_by_cell[cell_id]}-{unit.id}-{cell_id}",
                du_id=du_by_cell[cell_id],
                radio_unit_id=unit.id,
                cell_id=cell_id,
            )
            for unit in radio_units
            for cell_id in unit.cell_ids
        )
        allocations = tuple(
            ChannelAllocationSpec(
                id=value.allocation_id or f"{value.channel}-{index}",
                channel=value.channel,
                direction=value.direction,
                cell_id=value.cell_id,
                ue_ids=(value.ue_id,),
                radio_unit_id=value.radio_unit_id,
                slot_offset=value.slot_offset,
            )
            for index, value in enumerate(scenario.channels)
        )
        return cls(
            gnbs=gnbs,
            dus=dus,
            cells=cells,
            radio_units=radio_units,
            ues=ues,
            serving_relations=relations,
            radio_links=tuple(links),
            fronthaul_associations=associations,
            allocations=allocations,
        )

    def to_yaml(self, path: Path | str) -> Path:
        destination = Path(path)
        destination.write_text(
            yaml.safe_dump(_scenario_spec_document(self), sort_keys=False),
            encoding="utf-8",
        )
        return destination

    @classmethod
    def from_yaml(cls, path: Path | str) -> ScenarioSpec:
        source = Path(path)
        try:
            return _parse_scenario_spec(
                yaml.safe_load(source.read_text(encoding="utf-8"))
            )
        except ScenarioSchemaError:
            raise
        except (KeyError, TypeError, ValueError) as error:
            raise ScenarioSchemaError(str(error)) from error


@dataclass(frozen=True, slots=True)
class ResolvedGnb:
    id: str
    du_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ResolvedDu:
    id: str
    gnb_id: str
    cell_ids: tuple[str, ...]
    timing_domain_id: str


@dataclass(frozen=True, slots=True)
class ResolvedCell:
    id: str
    du_id: str
    gnb_id: str
    carrier: Carrier
    grid: Grid
    fronthaul_association_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ResolvedRadioUnit:
    id: str
    antennas: int
    cell_ids: tuple[str, ...]
    fronthaul_association_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ResolvedUe:
    id: str
    antennas: int
    serving_cell_ids: tuple[str, ...]
    radio_link_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ResolvedServingRelation:
    ue_id: str
    cell_id: str
    du_id: str
    gnb_id: str
    role: str
    scheduling_enabled: bool
    valid_from_slot: int = 0
    valid_until_slot: int | None = None


@dataclass(frozen=True, slots=True)
class DefaultedScenarioIntent:
    """Scenario authoring after explicit reference-default application."""

    spec: ScenarioSpec


@dataclass(frozen=True, slots=True)
class ValidatedScenarioIntent:
    """Locally valid scenario intent ready for cross-object binding."""

    defaulted: DefaultedScenarioIntent


@dataclass(frozen=True, slots=True)
class ScenarioResolutionSequence:
    """Typed immutable record of the topology resolution sequence."""

    authored: ScenarioSpec
    defaulted: DefaultedScenarioIntent
    validated: ValidatedScenarioIntent
    resolved: "ResolvedScenario"


@dataclass(frozen=True, slots=True)
class ResolvedRadioLink:
    id: str
    direction: Literal["ul", "dl"]
    radio_unit_id: str
    ue_id: str
    cell_id: str
    du_id: str
    gnb_id: str
    channel_model: RadioLink | None
    shared_realization_id: str | None


@dataclass(frozen=True, slots=True)
class ResolvedFronthaulAssociation:
    id: str
    du_id: str
    radio_unit_id: str
    cell_id: str
    profile: FronthaulSplitProfile


@dataclass(frozen=True, slots=True)
class ResolvedRoute:
    ue_id: str
    cell_id: str
    direction: Literal["ul", "dl"]
    gnb_id: str
    du_id: str
    radio_unit_id: str
    radio_link_id: str
    fronthaul_association_id: str


@dataclass(frozen=True, slots=True)
class ResolvedAllocation:
    id: str
    channel: str
    direction: Direction
    cell_id: str
    du_id: str
    gnb_id: str
    ue_ids: tuple[str, ...]
    radio_unit_id: str
    radio_link_ids: tuple[str, ...]
    fronthaul_association_id: str
    slot_offset: int


@dataclass(frozen=True, slots=True)
class SlotSignature:
    topology_sha256: str
    timing_domain_id: str
    slot_offset: int
    allocation_ids: tuple[str, ...]
    channels: tuple[str, ...]
    schema: str = "lls.slot-signature.v1"


@dataclass(frozen=True, slots=True)
class ExecutionCapabilityProfile:
    name: str
    max_gnbs: int | None = None
    max_dus: int | None = None
    max_cells: int | None = None
    max_radio_units: int | None = None
    max_fronthaul_associations: int | None = None
    supported_channels: frozenset[str] = frozenset()
    require_indexed_ue_ids: bool = False

    def __post_init__(self) -> None:
        _identifier(self.name, "capability profile name")
        for field_name in (
            "max_gnbs",
            "max_dus",
            "max_cells",
            "max_radio_units",
            "max_fronthaul_associations",
        ):
            value = getattr(self, field_name)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"{field_name} must be positive or None")


PHASE1_EXECUTION_CAPABILITY = ExecutionCapabilityProfile(
    name="phase1-single-du-ru",
    max_gnbs=1,
    max_dus=1,
    max_cells=1,
    max_radio_units=1,
    max_fronthaul_associations=1,
    supported_channels=frozenset(
        {
            "pusch",
            "pucch",
            "prach",
            "srs",
            "bfw",
            "pdsch",
            "pdcch",
            "ssb",
            "csirs",
            "dlmix",
            "ulmix",
            "runsim",
        }
    ),
    require_indexed_ue_ids=True,
)


@dataclass(frozen=True, slots=True)
class ResolvedScenario:
    gnbs: tuple[ResolvedGnb, ...]
    dus: tuple[ResolvedDu, ...]
    cells: tuple[ResolvedCell, ...]
    radio_units: tuple[ResolvedRadioUnit, ...]
    ues: tuple[ResolvedUe, ...]
    serving_relations: tuple[ResolvedServingRelation, ...]
    radio_links: tuple[ResolvedRadioLink, ...]
    fronthaul_associations: tuple[ResolvedFronthaulAssociation, ...]
    routes: tuple[ResolvedRoute, ...]
    allocations: tuple[ResolvedAllocation, ...]
    slot_signatures: tuple[SlotSignature, ...]
    topology_sha256: str
    provenance: ResolutionTrace = ResolutionTrace()
    schema: str = "lls.resolved-scenario.v1"

    @property
    def ue_ids(self) -> tuple[str, ...]:
        return tuple(value.id for value in self.ues)

    def entities_for_ue_index(
        self, ue_index: int, *, direction: Literal["ul", "dl"] = "ul"
    ) -> EntityIds:
        if ue_index < 0 or ue_index >= len(self.ues):
            raise ValueError(f"UE index {ue_index} is outside the session topology")
        ue = self.ues[ue_index]
        relations = tuple(
            value
            for value in self.serving_relations
            if value.ue_id == ue.id and value.scheduling_enabled
        )
        primary = tuple(value for value in relations if value.role == "primary")
        selected = primary or relations
        if len(selected) != 1:
            raise CapabilityError(
                f"UE {ue.id!r} requires one unambiguous active serving relation; "
                f"found {len(selected)}"
            )
        relation = selected[0]
        routes = tuple(
            value
            for value in self.routes
            if value.ue_id == ue.id
            and value.cell_id == relation.cell_id
            and value.direction == direction
        )
        if len(routes) != 1:
            raise CapabilityError(
                f"UE {ue.id!r} cell {relation.cell_id!r} requires one "
                f"{direction.upper()} route; found {len(routes)}"
            )
        route = routes[0]
        return EntityIds(
            gnb_id=relation.gnb_id,
            du_id=relation.du_id,
            cell_id=relation.cell_id,
            radio_unit_id=route.radio_unit_id,
            ue_id=ue.id,
            radio_link_id=route.radio_link_id,
            fronthaul_association_id=route.fronthaul_association_id,
        )

    def route(
        self,
        ue_id: str,
        cell_id: str,
        direction: Literal["ul", "dl"],
        *,
        radio_unit_id: str | None = None,
    ) -> ResolvedRoute:
        values = tuple(
            value
            for value in self.routes
            if value.ue_id == ue_id
            and value.cell_id == cell_id
            and value.direction == direction
            and (radio_unit_id is None or value.radio_unit_id == radio_unit_id)
        )
        if len(values) != 1:
            raise CapabilityError(
                f"route selection for UE {ue_id!r}, cell {cell_id!r}, "
                f"direction {direction!r} matched {len(values)} routes"
            )
        return values[0]

    def require_execution_capability(
        self,
        profile: ExecutionCapabilityProfile = PHASE1_EXECUTION_CAPABILITY,
        *,
        channel: str | None = None,
    ) -> None:
        counts = {
            "gNBs": (len(self.gnbs), profile.max_gnbs),
            "DUs": (len(self.dus), profile.max_dus),
            "cells": (len(self.cells), profile.max_cells),
            "radio units": (len(self.radio_units), profile.max_radio_units),
            "fronthaul associations": (
                len(self.fronthaul_associations),
                profile.max_fronthaul_associations,
            ),
        }
        exceeded = tuple(
            f"{name}={actual} (maximum {maximum})"
            for name, (actual, maximum) in counts.items()
            if maximum is not None and actual > maximum
        )
        if exceeded:
            raise CapabilityError(
                f"execution profile {profile.name!r} does not support "
                + ", ".join(exceeded)
            )
        for association in self.fronthaul_associations:
            association.profile.require_supported()
        if profile.require_indexed_ue_ids:
            expected_ue_ids = tuple(f"ue-{index}" for index in range(len(self.ues)))
            if self.ue_ids != expected_ue_ids:
                raise CapabilityError(
                    f"execution profile {profile.name!r} requires legacy indexed "
                    f"UE IDs {expected_ue_ids!r}; got {self.ue_ids!r}"
                )
        channels = {value.channel for value in self.allocations}
        if channel is not None:
            channels.add(channel)
        unsupported = sorted(channels - set(profile.supported_channels))
        if unsupported:
            raise CapabilityError(
                f"execution profile {profile.name!r} does not support channels: "
                + ", ".join(unsupported)
            )

    def require_route_execution_capability(
        self,
        entities: tuple[EntityIds, ...],
        *,
        channel: str,
        profile: ExecutionCapabilityProfile = PHASE1_EXECUTION_CAPABILITY,
    ) -> None:
        """Validate one scheduled route without flattening the full topology.

        Phase-2 sessions may contain many sites. An individual eager channel
        execution is currently restricted to one gNB/DU/cell/RU/association,
        but unrelated configured owners must not prevent that scoped route
        from executing.
        """

        if not entities:
            raise CapabilityError("channel execution requires scheduled entities")
        unsupported = {channel} - set(profile.supported_channels)
        if unsupported:
            raise CapabilityError(
                f"execution profile {profile.name!r} does not support channel "
                f"{channel!r}"
            )
        dimensions = {
            "gNBs": {value.gnb_id for value in entities},
            "DUs": {value.du_id for value in entities},
            "cells": {value.cell_id for value in entities},
            "radio units": {value.radio_unit_id for value in entities},
            "fronthaul associations": {
                value.fronthaul_association_id for value in entities
            },
        }
        limits = {
            "gNBs": profile.max_gnbs,
            "DUs": profile.max_dus,
            "cells": profile.max_cells,
            "radio units": profile.max_radio_units,
            "fronthaul associations": profile.max_fronthaul_associations,
        }
        exceeded = tuple(
            f"{name}={len(values)} (maximum {limits[name]})"
            for name, values in dimensions.items()
            if limits[name] is not None and len(values) > int(limits[name])
        )
        if exceeded:
            raise CapabilityError(
                "one scheduled route exceeds the current eager capability: "
                + ", ".join(exceeded)
            )
        association_ids = dimensions["fronthaul associations"]
        for association in self.fronthaul_associations:
            if association.id in association_ids:
                association.profile.require_supported()


def _validate_topology_entity_ownership(spec, dus, gnbs, cells) -> None:
    """Validate ordered gNB, DU, cell and radio-unit membership references."""
    declared_du_memberships = tuple(
        (value for gnb in spec.gnbs for value in gnb.du_ids)
    )
    if len(declared_du_memberships) != len(set(declared_du_memberships)):
        raise ValueError("each DU must belong to exactly one gNB")
    declared_du_ids = set(declared_du_memberships)
    if declared_du_ids != set(dus):
        raise ValueError("gNB DU membership must describe every configured DU exactly")
    for du in spec.dus:
        if du.gnb_id not in gnbs or du.id not in gnbs[du.gnb_id].du_ids:
            raise ValueError(f"DU {du.id!r} has inconsistent gNB ownership")
    declared_cell_memberships = tuple(
        (value for du in spec.dus for value in du.cell_ids)
    )
    if len(declared_cell_memberships) != len(set(declared_cell_memberships)):
        raise ValueError("each cell must belong to exactly one DU")
    declared_cell_ids = set(declared_cell_memberships)
    if declared_cell_ids != set(cells):
        raise ValueError(
            "DU cell membership must describe every configured cell exactly"
        )
    for cell in spec.cells:
        if cell.du_id not in dus or cell.id not in dus[cell.du_id].cell_ids:
            raise ValueError(f"cell {cell.id!r} has inconsistent DU ownership")
    for unit in spec.radio_units:
        unknown = set(unit.cell_ids) - set(cells)
        if unknown:
            raise ValueError(
                f"radio unit {unit.id!r} refers to unknown cells: "
                + ", ".join(sorted(unknown))
            )


def _resolve_topology_serving_relations(spec, ues, cells, dus):
    """Resolve unique UE/cell serving relations and retain their original allocation lookup keys."""
    relation_keys: set[tuple[str, str]] = set()
    resolved_relations: list[ResolvedServingRelation] = []
    for relation in spec.serving_relations:
        if relation.ue_id not in ues or relation.cell_id not in cells:
            raise ValueError("serving relation refers to an unknown UE or cell")
        key = (relation.ue_id, relation.cell_id)
        if key in relation_keys:
            raise ValueError("serving relations require unique UE/cell pairs")
        relation_keys.add(key)
        cell = cells[relation.cell_id]
        du = dus[cell.du_id]
        resolved_relations.append(
            ResolvedServingRelation(
                ue_id=relation.ue_id,
                cell_id=relation.cell_id,
                du_id=du.id,
                gnb_id=du.gnb_id,
                role=relation.role,
                scheduling_enabled=relation.scheduling_enabled,
                valid_from_slot=relation.valid_from_slot,
                valid_until_slot=relation.valid_until_slot,
            )
        )
    return (relation_keys, resolved_relations)


def _resolve_topology_fronthaul_associations(spec, dus, radio_units, cells):
    """Resolve unique fronthaul endpoints after validating ownership and radio-unit cells."""
    association_keys: set[tuple[str, str, str]] = set()
    resolved_associations: list[ResolvedFronthaulAssociation] = []
    for association in spec.fronthaul_associations:
        if (
            association.du_id not in dus
            or association.radio_unit_id not in radio_units
            or association.cell_id not in cells
        ):
            raise ValueError("fronthaul association refers to an unknown endpoint")
        cell = cells[association.cell_id]
        unit = radio_units[association.radio_unit_id]
        if cell.du_id != association.du_id or association.cell_id not in unit.cell_ids:
            raise ValueError("fronthaul association does not match cell ownership")
        key = (association.du_id, association.radio_unit_id, association.cell_id)
        if key in association_keys:
            raise ValueError("fronthaul endpoint/cell binding must be unique")
        association_keys.add(key)
        resolved_associations.append(
            ResolvedFronthaulAssociation(
                id=association.id,
                du_id=association.du_id,
                radio_unit_id=association.radio_unit_id,
                cell_id=association.cell_id,
                profile=association.profile,
            )
        )
    return resolved_associations


def _resolve_topology_radio_links(spec, ues, cells, radio_units, dus):
    """Resolve unique directional radio links with their existing DU and gNB ownership."""
    link_keys: set[tuple[str, str, str, str]] = set()
    resolved_links: list[ResolvedRadioLink] = []
    for link in spec.radio_links:
        if (
            link.ue_id not in ues
            or link.cell_id not in cells
            or link.radio_unit_id not in radio_units
        ):
            raise ValueError("radio link refers to an unknown endpoint")
        if link.cell_id not in radio_units[link.radio_unit_id].cell_ids:
            raise ValueError("radio link RU does not expose the selected cell")
        cell = cells[link.cell_id]
        key = (link.direction, link.ue_id, link.cell_id, link.radio_unit_id)
        if key in link_keys:
            raise ValueError("directional UE/cell/RU radio-link binding must be unique")
        link_keys.add(key)
        resolved_links.append(
            ResolvedRadioLink(
                id=link.id,
                direction=link.direction,
                radio_unit_id=link.radio_unit_id,
                ue_id=link.ue_id,
                cell_id=link.cell_id,
                du_id=cell.du_id,
                gnb_id=dus[cell.du_id].gnb_id,
                channel_model=link.channel_model,
                shared_realization_id=link.shared_realization_id,
            )
        )
    return resolved_links


def _resolve_topology_routes(resolved_links, resolved_associations):
    """Resolve one required fronthaul association for every directional radio link."""
    resolved_routes: list[ResolvedRoute] = []
    for link in resolved_links:
        associations = tuple(
            (
                value
                for value in resolved_associations
                if value.du_id == link.du_id
                and value.radio_unit_id == link.radio_unit_id
                and (value.cell_id == link.cell_id)
            )
        )
        if len(associations) != 1:
            raise ValueError(
                f"radio link {link.id!r} requires one fronthaul association"
            )
        resolved_routes.append(
            ResolvedRoute(
                ue_id=link.ue_id,
                cell_id=link.cell_id,
                direction=link.direction,
                gnb_id=link.gnb_id,
                du_id=link.du_id,
                radio_unit_id=link.radio_unit_id,
                radio_link_id=link.id,
                fronthaul_association_id=associations[0].id,
            )
        )
    return resolved_routes


def _topology_slot_signatures(resolved_dus, resolved_allocations, topology_sha256):
    """Group resolved allocations by timing domain and slot while preserving stable signature ordering."""
    allocation_groups: dict[tuple[str, int], list[ResolvedAllocation]] = {}
    timing_by_du = {value.id: value.timing_domain_id for value in resolved_dus}
    for allocation in resolved_allocations:
        allocation_groups.setdefault(
            (timing_by_du[allocation.du_id], allocation.slot_offset), []
        ).append(allocation)
    slot_signatures = tuple(
        (
            SlotSignature(
                topology_sha256=topology_sha256,
                timing_domain_id=timing_domain_id,
                slot_offset=slot_offset,
                allocation_ids=tuple((value.id for value in values)),
                channels=tuple((value.channel for value in values)),
            )
            for (timing_domain_id, slot_offset), values in sorted(
                allocation_groups.items()
            )
        )
    )
    return slot_signatures


def _resolve_topology_allocation(
    allocation, cells, ues, relation_keys, resolved_links, resolved_associations, dus
) -> ResolvedAllocation:
    """Resolve one allocation and validate its serving relations, radio-unit route and fronthaul binding."""
    if allocation.cell_id not in cells:
        raise ValueError(f"allocation {allocation.id!r} refers to an unknown cell")
    if any((value not in ues for value in allocation.ue_ids)):
        raise ValueError(f"allocation {allocation.id!r} refers to an unknown UE")
    for ue_id in allocation.ue_ids:
        if (ue_id, allocation.cell_id) not in relation_keys:
            raise ValueError(
                f"allocation {allocation.id!r} has no UE/cell serving relation"
            )
    candidates, radio_unit_id = _allocation_radio_unit_candidates(
        allocation, resolved_links, resolved_associations
    )
    link_by_ue = {value.ue_id: value.id for value in candidates}
    if any((value not in link_by_ue for value in allocation.ue_ids)):
        raise ValueError(
            f"allocation {allocation.id!r} is missing a directional radio link"
        )
    cell = cells[allocation.cell_id]
    association = tuple(
        (
            value
            for value in resolved_associations
            if value.du_id == cell.du_id
            and value.radio_unit_id == radio_unit_id
            and (value.cell_id == cell.id)
        )
    )
    if len(association) != 1:
        raise ValueError(
            f"allocation {allocation.id!r} requires one fronthaul association"
        )
    return ResolvedAllocation(
        id=allocation.id,
        channel=allocation.channel,
        direction=allocation.direction,
        cell_id=allocation.cell_id,
        du_id=cell.du_id,
        gnb_id=dus[cell.du_id].gnb_id,
        ue_ids=allocation.ue_ids,
        radio_unit_id=radio_unit_id,
        radio_link_ids=tuple((link_by_ue[value] for value in allocation.ue_ids)),
        fronthaul_association_id=association[0].id,
        slot_offset=allocation.slot_offset,
    )


def _allocation_radio_unit_candidates(
    allocation, resolved_links, resolved_associations
):
    """Select the existing unambiguous radio unit and directional links for one allocation."""
    direction = "ul" if allocation.direction == "control" else allocation.direction
    candidates = tuple(
        (
            value
            for value in resolved_links
            if value.direction == direction
            and value.cell_id == allocation.cell_id
            and (value.ue_id in allocation.ue_ids)
            and (
                allocation.radio_unit_id is None
                or value.radio_unit_id == allocation.radio_unit_id
            )
        )
    )
    candidate_ru_ids = (
        {value.radio_unit_id for value in candidates}
        if allocation.ue_ids
        else {
            value.radio_unit_id
            for value in resolved_associations
            if value.cell_id == allocation.cell_id
            and (
                allocation.radio_unit_id is None
                or value.radio_unit_id == allocation.radio_unit_id
            )
        }
    )
    if allocation.radio_unit_id is not None:
        candidate_ru_ids.add(allocation.radio_unit_id)
    if len(candidate_ru_ids) != 1:
        raise ValueError(
            f"allocation {allocation.id!r} requires an explicit unambiguous radio unit; found {len(candidate_ru_ids)} candidates"
        )
    radio_unit_id = next(iter(candidate_ru_ids))
    return (candidates, radio_unit_id)


def _legacy_scenario_endpoint_ids(scenario):
    """Validate the legacy Scenario interface and preserve referenced cell and UE identifier order."""
    required = (
        "carrier",
        "grid",
        "channels",
        "gnb",
        "du",
        "ues",
        "radio_units",
        "radio_links",
    )
    if any((not hasattr(scenario, name) for name in required)):
        raise TypeError("from_scenario requires an aerial_lls.sim.Scenario")
    channel_cells = tuple(dict.fromkeys((value.cell_id for value in scenario.channels)))
    channel_ues = tuple(dict.fromkeys((value.ue_id for value in scenario.channels)))
    return (channel_cells, channel_ues)


def _legacy_scenario_serving_relations(scenario):
    """Project unique legacy UE/cell channel pairs into serving relations in authored order."""
    relations = tuple(
        (
            ServingRelationSpec(ue_id, cell_id)
            for ue_id, cell_id in dict.fromkeys(
                ((value.ue_id, value.cell_id) for value in scenario.channels)
            )
        )
    )
    return relations


def _legacy_scenario_directional_links(legacy_links, radio_units, relations):
    """Project authored or default legacy radio links into ordered UL and DL link specifications."""
    links: list[DirectionalRadioLinkSpec] = []
    if legacy_links:
        for value in legacy_links:
            for direction in ("ul", "dl"):
                links.append(
                    DirectionalRadioLinkSpec(
                        id=f"{value.id}-{direction}",
                        direction=direction,
                        radio_unit_id=value.radio_unit_id,
                        ue_id=value.ue_id,
                        cell_id=value.cell_id,
                        channel_model=value,
                        shared_realization_id=value.id,
                    )
                )
    else:
        default_ru = radio_units[0].id
        for relation in relations:
            for direction in ("ul", "dl"):
                links.append(
                    DirectionalRadioLinkSpec(
                        id=f"link-{relation.ue_id}-{relation.cell_id}-{default_ru}-{direction}",
                        direction=direction,
                        radio_unit_id=default_ru,
                        ue_id=relation.ue_id,
                        cell_id=relation.cell_id,
                    )
                )
    return links


def _topology_field_children(value: object, path: str, *, resolved: bool = False):
    """Enumerate ordered field paths; None identifies a scalar provenance leaf."""
    if is_dataclass(value) and (not isinstance(value, type)):
        return (
            (getattr(value, item.name), f"{path}.{item.name}")
            for item in fields(value)
            if not (resolved and item.name in ("provenance", "schema"))
        )
    if isinstance(value, (tuple, list)):
        return ((item, f"{path}[{index}]") for index, item in enumerate(value))
    if isinstance(value, Mapping):
        return ((item, f"{path}.{key}") for key, item in sorted(value.items()))
    return None


def _empty_topology_collection_rule(value: object) -> str | None:
    """Classify explicit empty collections without treating dataclass fields as items."""
    if is_dataclass(value) and not isinstance(value, type):
        return None
    if isinstance(value, Mapping) and not value:
        return "resolve-empty-mapping"
    if isinstance(value, (tuple, list)) and not value:
        return "resolve-empty-collection"
    return None


def _parse_topology_directional_links(sequence):
    """Parse directional radio links and their optional channel model through the existing strict schema."""
    links = []
    model_types = {"awgn": AwgnRadioLink, "tdl": TdlRadioLink, "cdl": CdlRadioLink}
    for value in sequence("radio_links"):
        entry = _strict_mapping(
            value, name="radio link", allowed=_field_names(DirectionalRadioLinkSpec)
        )
        model_data = entry.get("channel_model")
        model = None
        if model_data is not None:
            if not isinstance(model_data, dict):
                raise ScenarioSchemaError("radio-link channel_model must be a mapping")
            try:
                model_type = model_types[model_data.get("model")]
            except KeyError as error:
                raise ScenarioSchemaError(
                    "unsupported radio-link channel model"
                ) from error
            model = model_type(
                **_strict_mapping(
                    model_data, name="channel model", allowed=_field_names(model_type)
                )
            )
        links.append(
            DirectionalRadioLinkSpec(
                id=entry["id"],
                direction=entry["direction"],
                radio_unit_id=entry["radio_unit_id"],
                ue_id=entry["ue_id"],
                cell_id=entry["cell_id"],
                channel_model=model,
                shared_realization_id=entry.get("shared_realization_id"),
            )
        )
    return links


def _parse_topology_fronthaul_associations(sequence):
    """Parse fronthaul associations and preserve legacy profile-alias defaulting order."""
    associations = []
    for value in sequence("fronthaul_associations"):
        entry = _strict_mapping(
            value,
            name="fronthaul association",
            allowed=_field_names(FronthaulAssociationSpec),
        )
        profile_entry = dict(
            _strict_mapping(
                entry.get("profile", {}),
                name="fronthaul profile",
                allowed=_field_names(FronthaulSplitProfile)
                | {
                    "name",
                    "transfer_representation",
                    "ofdm_placement",
                    "beamforming_placement",
                },
            )
        )
        if "name" in profile_entry:
            profile_entry.setdefault("profile_id", profile_entry.pop("name"))
        if "transfer_representation" in profile_entry:
            representation = profile_entry.pop("transfer_representation")
            profile_entry.setdefault(
                "transfer_domain",
                {"frequency_domain": "frequency", "time_domain": "time"}.get(
                    representation, representation
                ),
            )
        if "ofdm_placement" in profile_entry:
            placement = profile_entry.pop("ofdm_placement")
            profile_entry.setdefault("dl_ofdm_owner", placement)
            profile_entry.setdefault("ul_ofdm_owner", placement)
        if "beamforming_placement" in profile_entry:
            placement = profile_entry.pop("beamforming_placement")
            for field_name in (
                "dl_precoding_owner",
                "dl_bfw_owner",
                "ul_bfw_owner",
                "dl_port_expansion_owner",
                "ul_port_reduction_owner",
            ):
                profile_entry.setdefault(field_name, placement)
        profile = FronthaulSplitProfile(**profile_entry)
        associations.append(
            FronthaulAssociationSpec(
                id=entry["id"],
                du_id=entry["du_id"],
                radio_unit_id=entry["radio_unit_id"],
                cell_id=entry["cell_id"],
                profile=profile,
            )
        )
    return associations


def _resolve_topology_endpoint_memberships(
    spec, dus, resolved_associations, resolved_relations, resolved_links
):
    """Create typed cell, RU and UE entities with the original association and serving-link memberships."""
    resolved_cells = tuple(
        (
            ResolvedCell(
                id=value.id,
                du_id=value.du_id,
                gnb_id=dus[value.du_id].gnb_id,
                carrier=value.carrier,
                grid=value.grid,
                fronthaul_association_ids=tuple(
                    (
                        item.id
                        for item in resolved_associations
                        if item.cell_id == value.id
                    )
                ),
            )
            for value in spec.cells
        )
    )
    resolved_units = tuple(
        (
            ResolvedRadioUnit(
                id=value.id,
                antennas=value.antennas,
                cell_ids=value.cell_ids,
                fronthaul_association_ids=tuple(
                    (
                        item.id
                        for item in resolved_associations
                        if item.radio_unit_id == value.id
                    )
                ),
            )
            for value in spec.radio_units
        )
    )
    resolved_ues = tuple(
        (
            ResolvedUe(
                id=value.id,
                antennas=value.antennas,
                serving_cell_ids=tuple(
                    (
                        item.cell_id
                        for item in resolved_relations
                        if item.ue_id == value.id
                    )
                ),
                radio_link_ids=tuple(
                    (item.id for item in resolved_links if item.ue_id == value.id)
                ),
            )
            for value in spec.ues
        )
    )
    return (resolved_cells, resolved_units, resolved_ues)


def _resolve_scenario_values(spec: ScenarioSpec) -> ResolvedScenario:
    """Resolve a structurally valid static topology without flattening it."""

    if not isinstance(spec, ScenarioSpec):
        raise TypeError("resolve_scenario requires a ScenarioSpec")
    gnbs = {value.id: value for value in spec.gnbs}
    dus = {value.id: value for value in spec.dus}
    cells = {value.id: value for value in spec.cells}
    radio_units = {value.id: value for value in spec.radio_units}
    ues = {value.id: value for value in spec.ues}

    _validate_topology_entity_ownership(spec=spec, dus=dus, gnbs=gnbs, cells=cells)

    relation_keys, resolved_relations = _resolve_topology_serving_relations(
        spec=spec, ues=ues, cells=cells, dus=dus
    )

    resolved_associations = _resolve_topology_fronthaul_associations(
        spec=spec, dus=dus, radio_units=radio_units, cells=cells
    )

    resolved_links = _resolve_topology_radio_links(
        spec=spec, ues=ues, cells=cells, radio_units=radio_units, dus=dus
    )

    topology_sha256 = hashlib.sha256(
        json.dumps(_canonical(spec), sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    resolved_routes = _resolve_topology_routes(resolved_links, resolved_associations)
    resolved_allocations: list[ResolvedAllocation] = []
    for allocation in spec.allocations:
        resolved_allocations.append(
            _resolve_topology_allocation(
                allocation=allocation,
                cells=cells,
                ues=ues,
                relation_keys=relation_keys,
                resolved_links=resolved_links,
                resolved_associations=resolved_associations,
                dus=dus,
            )
        )

    resolved_gnbs = tuple(ResolvedGnb(value.id, value.du_ids) for value in spec.gnbs)
    resolved_dus = tuple(
        ResolvedDu(
            id=value.id,
            gnb_id=value.gnb_id,
            cell_ids=value.cell_ids,
            timing_domain_id=value.timing_domain_id,
        )
        for value in spec.dus
    )
    resolved_cells, resolved_units, resolved_ues = (
        _resolve_topology_endpoint_memberships(
            spec=spec,
            dus=dus,
            resolved_associations=resolved_associations,
            resolved_relations=resolved_relations,
            resolved_links=resolved_links,
        )
    )
    slot_signatures = _topology_slot_signatures(
        resolved_dus, resolved_allocations, topology_sha256
    )
    resolved = ResolvedScenario(
        gnbs=resolved_gnbs,
        dus=resolved_dus,
        cells=resolved_cells,
        radio_units=resolved_units,
        ues=resolved_ues,
        serving_relations=tuple(resolved_relations),
        radio_links=tuple(resolved_links),
        fronthaul_associations=tuple(resolved_associations),
        routes=tuple(resolved_routes),
        allocations=tuple(resolved_allocations),
        slot_signatures=slot_signatures,
        topology_sha256=topology_sha256,
    )
    return ResolvedScenario(
        gnbs=resolved.gnbs,
        dus=resolved.dus,
        cells=resolved.cells,
        radio_units=resolved.radio_units,
        ues=resolved.ues,
        serving_relations=resolved.serving_relations,
        radio_links=resolved.radio_links,
        fronthaul_associations=resolved.fronthaul_associations,
        routes=resolved.routes,
        allocations=resolved.allocations,
        slot_signatures=resolved.slot_signatures,
        topology_sha256=resolved.topology_sha256,
        provenance=_resolution_trace(spec, resolved),
    )


def resolve_scenario_sequence(spec: ScenarioSpec) -> ScenarioResolutionSequence:
    """Resolve topology through explicit immutable author/default/bind phases."""

    if not isinstance(spec, ScenarioSpec):
        raise TypeError("resolve_scenario requires a ScenarioSpec")
    # ScenarioSpec constructors apply and validate all local defaults. Keeping
    # this as a distinct phase makes later default-version changes explicit
    # without allowing the binding resolver to mutate authored intent.
    defaulted = DefaultedScenarioIntent(spec)
    validated = ValidatedScenarioIntent(defaulted)
    resolved = _resolve_scenario_values(validated.defaulted.spec)
    return ScenarioResolutionSequence(
        authored=spec, defaulted=defaulted, validated=validated, resolved=resolved
    )


def resolve_scenario(spec: ScenarioSpec) -> ResolvedScenario:
    """Return the final product of the typed topology-resolution sequence."""

    return resolve_scenario_sequence(spec).resolved


def _resolution_trace(
    spec: ScenarioSpec, resolved: ResolvedScenario
) -> ResolutionTrace:
    """Build field-level authored/derived provenance for a resolved topology."""

    events: list[ResolutionEvent] = []

    def record_authored(value: object, path: str) -> None:
        children = _topology_field_children(value, path)
        if children is None:
            events.append(
                ResolutionEvent(path, "authored", "scenario-spec", source=spec.schema)
            )
            return
        for item, child_path in children:
            record_authored(item, child_path)
        if _empty_topology_collection_rule(value) is not None:
            events.append(ResolutionEvent(path, "authored", "scenario-spec"))

    def record_resolved(value: object, path: str) -> None:
        children = _topology_field_children(value, path, resolved=True)
        if children is None:
            events.append(
                ResolutionEvent(
                    path=path,
                    origin="derived",
                    rule="resolve-scenario",
                    inputs=("spec",),
                )
            )
            return
        for item, child_path in children:
            record_resolved(item, child_path)
        rule = _empty_topology_collection_rule(value)
        if rule is not None:
            events.append(ResolutionEvent(path, "derived", rule, ("spec",)))

    record_authored(spec, "spec")
    record_resolved(resolved, "resolved")
    return ResolutionTrace(tuple(events))


def _canonical(value: object) -> object:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return {"float": value.hex()}
    if is_dataclass(value) and not isinstance(value, type):
        return {
            item.name: _canonical(getattr(value, item.name)) for item in fields(value)
        }
    if isinstance(value, (tuple, list)):
        return [_canonical(item) for item in value]
    if isinstance(value, Mapping):
        return {str(key): _canonical(item) for key, item in sorted(value.items())}
    raise TypeError(f"unsupported topology-signature value: {type(value).__name__}")


def _scenario_spec_document(spec: ScenarioSpec) -> dict[str, object]:
    def model_document(value: RadioLink | None) -> dict[str, object] | None:
        return None if value is None else asdict(value)

    return {
        "schema": spec.schema,
        "gnbs": [asdict(value) for value in spec.gnbs],
        "dus": [asdict(value) for value in spec.dus],
        "cells": [asdict(value) for value in spec.cells],
        "radio_units": [asdict(value) for value in spec.radio_units],
        "ues": [asdict(value) for value in spec.ues],
        "serving_relations": [asdict(value) for value in spec.serving_relations],
        "radio_links": [
            {
                "id": value.id,
                "direction": value.direction,
                "radio_unit_id": value.radio_unit_id,
                "ue_id": value.ue_id,
                "cell_id": value.cell_id,
                "channel_model": model_document(value.channel_model),
                "shared_realization_id": value.shared_realization_id,
            }
            for value in spec.radio_links
        ],
        "fronthaul_associations": [
            asdict(value) for value in spec.fronthaul_associations
        ],
        "allocations": [asdict(value) for value in spec.allocations],
    }


def _parse_scenario_spec(document: object) -> ScenarioSpec:
    root = _strict_mapping(
        document,
        name="scenario spec",
        allowed={
            "schema",
            "gnbs",
            "dus",
            "cells",
            "radio_units",
            "ues",
            "serving_relations",
            "radio_links",
            "fronthaul_associations",
            "allocations",
        },
    )
    if root.get("schema") != SCENARIO_SPEC_SCHEMA:
        raise ScenarioSchemaError(
            f"scenario spec schema must be {SCENARIO_SPEC_SCHEMA!r}"
        )

    def sequence(name: str) -> list[object]:
        value = root.get(name, [])
        if not isinstance(value, list):
            raise ScenarioSchemaError(f"{name} must be a list")
        return value

    gnbs = tuple(
        GnbSpec(**_strict_mapping(value, name="gNB", allowed=_field_names(GnbSpec)))
        for value in sequence("gnbs")
    )
    dus = tuple(
        DuSpec(**_strict_mapping(value, name="DU", allowed=_field_names(DuSpec)))
        for value in sequence("dus")
    )
    parsed_cells = []
    for value in sequence("cells"):
        entry = _strict_mapping(value, name="cell", allowed=_field_names(CellSpec))
        parsed_cells.append(
            CellSpec(
                id=entry["id"],
                du_id=entry["du_id"],
                carrier=Carrier(
                    **_strict_mapping(
                        entry["carrier"], name="carrier", allowed=_field_names(Carrier)
                    )
                ),
                grid=Grid(
                    **_strict_mapping(
                        entry["grid"], name="grid", allowed=_field_names(Grid)
                    )
                ),
            )
        )
    radio_units = tuple(
        RadioUnitSpec(
            **_strict_mapping(
                value, name="radio unit", allowed=_field_names(RadioUnitSpec)
            )
        )
        for value in sequence("radio_units")
    )
    ues = tuple(
        UeSpec(**_strict_mapping(value, name="UE", allowed=_field_names(UeSpec)))
        for value in sequence("ues")
    )
    relations = tuple(
        ServingRelationSpec(
            **_strict_mapping(
                value,
                name="serving relation",
                allowed=_field_names(ServingRelationSpec),
            )
        )
        for value in sequence("serving_relations")
    )
    links = _parse_topology_directional_links(sequence)
    associations = _parse_topology_fronthaul_associations(sequence)
    allocations = tuple(
        ChannelAllocationSpec(
            **_strict_mapping(
                value, name="allocation", allowed=_field_names(ChannelAllocationSpec)
            )
        )
        for value in sequence("allocations")
    )
    return ScenarioSpec(
        gnbs=gnbs,
        dus=dus,
        cells=tuple(parsed_cells),
        radio_units=radio_units,
        ues=ues,
        serving_relations=relations,
        radio_links=tuple(links),
        fronthaul_associations=tuple(associations),
        allocations=allocations,
    )


__all__ = [
    "ChannelAllocationSpec",
    "DirectionalRadioLinkSpec",
    "DefaultedScenarioIntent",
    "DuSpec",
    "ExecutionCapabilityProfile",
    "FronthaulAssociationSpec",
    "FronthaulSplitProfile",
    "GnbSpec",
    "PHASE1_EXECUTION_CAPABILITY",
    "RadioUnitSpec",
    "ResolvedAllocation",
    "ResolvedCell",
    "ResolvedDu",
    "ResolvedFronthaulAssociation",
    "ResolvedGnb",
    "ResolvedRadioLink",
    "ResolvedRoute",
    "ResolvedRadioUnit",
    "ResolvedScenario",
    "ResolvedServingRelation",
    "ResolvedUe",
    "ResolutionEvent",
    "ResolutionTrace",
    "SCENARIO_SPEC_SCHEMA",
    "ScenarioSpec",
    "ScenarioResolutionSequence",
    "ServingRelationSpec",
    "SlotSignature",
    "UeSpec",
    "ValidatedScenarioIntent",
    "CellSpec",
    "resolve_scenario",
    "resolve_scenario_sequence",
]

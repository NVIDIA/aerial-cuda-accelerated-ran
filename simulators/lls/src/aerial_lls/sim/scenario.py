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

"""Versioned scenario authoring and dispatch."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import yaml

from .errors import (
    ScenarioSchemaError,
    UnsupportedChannelError,
    UnsupportedConfigurationError,
)
from .result import RunResult
from .topology.channels import (
    Bfw,
    Csirs,
    Pdcch,
    Pdsch,
    PhysicalAllocation,
    Prach,
    Pucch,
    Pusch,
    Srs,
    Ssb,
)
from .topology.config import Carrier, Grid
from .topology.entities import (
    AwgnRadioLink,
    CdlRadioLink,
    Cell,
    Du,
    Gnb,
    RadioLink,
    RadioUnit,
    TdlRadioLink,
    Ue,
)

LEGACY_SCENARIO_SCHEMA = "lls.scenario.v1"
SCENARIO_SCHEMA = "lls.scenario.v2"


def _field_names(value: type[object]) -> set[str]:
    return {item.name for item in fields(value)}


def _strict_mapping(
    value: object,
    *,
    name: str,
    allowed: set[str],
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ScenarioSchemaError(f"{name} must be a mapping")
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ScenarioSchemaError(f"unknown {name} fields: {', '.join(unknown)}")
    return value


def _validate_scenario_case_identities(scenario) -> None:
    """Validate mixed-case identities and their existing mutual-exclusion rule."""
    if scenario.ulmix_case_id is not None and (
        type(scenario.ulmix_case_id) is not int or scenario.ulmix_case_id < 1
    ):
        raise ValueError("ulmix_case_id must be a positive integer or None")
    if scenario.dlmix_case_id is not None and (
        type(scenario.dlmix_case_id) is not int or scenario.dlmix_case_id < 1
    ):
        raise ValueError("dlmix_case_id must be a positive integer or None")
    if scenario.ulmix_case_id is not None and scenario.dlmix_case_id is not None:
        raise ValueError("ULMIX and DLMIX case identities are mutually exclusive")


def _normalize_scenario_channels(scenario):
    """Normalize physical allocations after their original nonempty and supported-type checks."""
    channel_tuple = tuple(scenario.channels)
    if not channel_tuple:
        raise UnsupportedChannelError("a scenario requires at least one channel")
    if any(
        (
            not isinstance(
                channel, (Pusch, Prach, Pucch, Srs, Ssb, Pdcch, Pdsch, Csirs, Bfw)
            )
            for channel in channel_tuple
        )
    ):
        raise UnsupportedChannelError(
            "scenario contains an unsupported physical-channel allocation"
        )
    object.__setattr__(scenario, "channels", channel_tuple)
    return channel_tuple


def _normalize_scenario_entity_sequences(scenario):
    """Normalize UE, RU and radio-link sequences and preserve the existing entity-type validation order."""
    ues = tuple(scenario.ues)
    radio_units = tuple(scenario.radio_units)
    links = tuple(scenario.radio_links)
    if scenario.gnb is not None and (not isinstance(scenario.gnb, Gnb)):
        raise TypeError("gnb must be a Gnb")
    if scenario.du is not None and (not isinstance(scenario.du, Du)):
        raise TypeError("du must be a Du")
    if any((not isinstance(ue, Ue) for ue in ues)):
        raise TypeError("ues must contain Ue objects")
    if any((not isinstance(unit, RadioUnit) for unit in radio_units)):
        raise TypeError("radio_units must contain RadioUnit objects")
    if scenario.gnb is None and (
        scenario.du is not None or ues or radio_units or links
    ):
        raise ValueError("scenario entities require a gNB")
    return (ues, radio_units, links)


def _validate_scenario_entity_bindings(
    scenario, ues, radio_units, channel_tuple, links
) -> None:
    """Validate ownership and endpoint bindings for an explicitly authored legacy scenario."""
    if scenario.gnb is not None:
        ue_ids = {ue.id for ue in ues}
        cell_ids = {cell.id for cell in scenario.gnb.cells}
        radio_unit_ids = {unit.id for unit in radio_units}
        _validate_scenario_du_scope(scenario, cell_ids, radio_unit_ids)
        _validate_scenario_allocation_scopes(
            channel_tuple=channel_tuple,
            radio_units=radio_units,
            ue_ids=ue_ids,
            cell_ids=cell_ids,
            radio_unit_ids=radio_unit_ids,
        )
        _validate_scenario_radio_link_endpoints(
            links=links,
            radio_units=radio_units,
            ue_ids=ue_ids,
            cell_ids=cell_ids,
            radio_unit_ids=radio_unit_ids,
        )
        _validate_scenario_directional_allocation_links(channel_tuple, links)


def _validate_scenario_du_scope(scenario, cell_ids, radio_unit_ids) -> None:
    """Validate DU gNB, cell and radio-unit scope against the configured legacy entities."""
    if scenario.du is not None:
        if scenario.du.gnb_id != scenario.gnb.id:
            raise ValueError("DU refers to an unknown gNB")
        if set(scenario.du.cell_ids) != cell_ids:
            raise ValueError("DU must own exactly the configured gNB cells")
        if set(scenario.du.radio_unit_ids) != radio_unit_ids:
            raise ValueError(
                "DU radio-unit scope must match the configured radio units"
            )


def _validate_scenario_allocation_scopes(
    channel_tuple, radio_units, ue_ids, cell_ids, radio_unit_ids
) -> None:
    """Validate allocation endpoint references and radio-unit cell membership."""
    if any((channel.ue_id not in ue_ids for channel in channel_tuple)):
        raise ValueError("allocation refers to an unknown UE")
    if any((channel.cell_id not in cell_ids for channel in channel_tuple)):
        raise ValueError("allocation refers to an unknown cell")
    if any(
        (
            channel.radio_unit_id is not None
            and channel.radio_unit_id not in radio_unit_ids
            for channel in channel_tuple
        )
    ):
        raise ValueError("allocation refers to an unknown radio unit")
    if any(
        (
            any((cell_id not in cell_ids for cell_id in unit.cell_ids))
            for unit in radio_units
        )
    ):
        raise ValueError("radio unit refers to an unknown cell")


def _validate_scenario_radio_link_endpoints(
    links, radio_units, ue_ids, cell_ids, radio_unit_ids
) -> None:
    """Validate radio-link endpoints, unique link identities and unique endpoint relationships."""
    if any(
        (link.ue_id not in ue_ids or link.cell_id not in cell_ids for link in links)
    ):
        raise ValueError("radio link refers to an unknown UE or cell")
    if radio_units and any(
        (link.radio_unit_id not in radio_unit_ids for link in links)
    ):
        raise ValueError("radio link refers to an unknown radio unit")
    link_ids = [link.id for link in links]
    endpoints = [(link.ue_id, link.cell_id, link.radio_unit_id) for link in links]
    if len(link_ids) != len(set(link_ids)):
        raise ValueError("radio links require unique IDs")
    if len(endpoints) != len(set(endpoints)):
        raise ValueError("a UE-cell-radio-unit relationship owns exactly one link")


def _validate_scenario_directional_allocation_links(channel_tuple, links) -> None:
    """Preserve explicit-RU link validation while leaving omitted-RU scheduling selection deferred."""
    for channel in channel_tuple:
        if not links:
            continue
        matches = tuple(
            (
                link
                for link in links
                if link.ue_id == channel.ue_id
                and link.cell_id == channel.cell_id
                and (
                    channel.radio_unit_id is None
                    or link.radio_unit_id == channel.radio_unit_id
                )
            )
        )
        # An explicit RU is part of the authored directional binding
        # and must resolve immediately.  An omitted RU deliberately
        # leaves selection to the slot resolver, which can report an
        # ambiguous multi-RU scheduling domain with its typed error.
        if channel.radio_unit_id is not None and len(matches) != 1:
            raise ValueError(
                "allocation requires one unambiguous directional UE/cell/radio-unit link"
            )


def _scenario_from_downlink_catalog_case(scenario_type, selected, case_id) -> Scenario:
    """Resolve the existing standalone downlink catalog acceptance rules and construct its scenario."""
    disabled_case_ids: set[int] = set()
    if selected == "ssb":
        from aerial_lls.ssb import config_case_ids
    elif selected == "pdcch":
        from aerial_lls.pdcch import config_case_ids
    elif selected == "pdsch":
        from aerial_lls.pdsch import config_case_ids
        from aerial_lls.pdsch.config_catalog import DISABLED_CASES

        disabled_case_ids = set(DISABLED_CASES)
    else:
        from aerial_lls.csirs import config_case_ids
    if int(case_id) not in set(config_case_ids()):
        raise UnsupportedConfigurationError(
            f"{selected.upper()} case {case_id} is not in catalog"
        )
    if int(case_id) in disabled_case_ids:
        raise UnsupportedConfigurationError(
            f"{selected.upper()} case {case_id} is not supported"
        )
    channel_type = {"ssb": Ssb, "pdcch": Pdcch, "pdsch": Pdsch, "csirs": Csirs}[
        selected
    ]
    return scenario_type(
        carrier=Carrier(), grid=Grid(), channels=(channel_type(case_id=int(case_id)),)
    )


def _scenario_from_dlmix_catalog_case(scenario_type, case_id) -> Scenario:
    """Resolve the existing DLMIX catalog and construct its ordered physical allocations."""
    from aerial_lls.catalogs.mixed_downlink.config import resolve_dlmix_case

    from .drivers.downlink import downlink_allocation_specs

    try:
        resolved = resolve_dlmix_case(int(case_id))
    except ValueError as error:
        raise UnsupportedConfigurationError(
            f"DLMIX case {case_id} is not supported"
        ) from error
    configuration = resolved.system
    channel_types = {"ssb": Ssb, "pdcch": Pdcch, "pdsch": Pdsch, "csirs": Csirs}
    channels = []
    for spec in downlink_allocation_specs(configuration):
        if spec.channel == "bfw":
            channels.append(Bfw(case_id=int(case_id), allocation_id=spec.allocation_id))
            continue
        channel_type = channel_types[spec.channel]
        channels.append(
            channel_type(case_id=int(case_id), allocation_id=spec.allocation_id)
        )
    return scenario_type(
        carrier=Carrier(mu=int(configuration.carrier.mu)),
        grid=Grid(),
        channels=tuple(channels),
        dlmix_case_id=int(case_id),
    )


def _parse_scenario_channels(root, schema):
    """Parse ordered physical allocations with the existing legacy-schema and PRB-range rules."""
    channel_data = root.get("channels")
    if not isinstance(channel_data, list) or not channel_data:
        raise ScenarioSchemaError("channels must contain at least one entry")
    channels: list[PhysicalAllocation] = []
    for raw_entry in channel_data:
        if not isinstance(raw_entry, dict):
            raise ScenarioSchemaError("channel entry must be a mapping")
        channel_name = raw_entry.get("_channel")
        channel_type = {
            "pusch": Pusch,
            "prach": Prach,
            "pucch": Pucch,
            "srs": Srs,
            "ssb": Ssb,
            "pdcch": Pdcch,
            "pdsch": Pdsch,
            "csirs": Csirs,
            "bfw": Bfw,
        }.get(channel_name)
        if channel_type is None:
            raise UnsupportedChannelError(
                f"channel {channel_name!r} has not completed its API gate"
            )
        if schema == LEGACY_SCENARIO_SCHEMA and channel_name != "pusch":
            raise UnsupportedChannelError("legacy scenario schema supports only PUSCH")
        entry = _strict_mapping(
            raw_entry,
            name=channel_name.upper(),
            allowed={"_channel", *_field_names(channel_type)},
        )
        entry = dict(entry)
        entry.pop("_channel", None)
        if channel_type in (Pusch, Pucch):
            prb_data = _strict_mapping(
                entry.get("prb"),
                name=f"{channel_name.upper()} prb",
                allowed={"start", "stop", "step"},
            )
            if "start" not in prb_data or "stop" not in prb_data:
                raise ScenarioSchemaError(
                    f"{channel_name.upper()} prb requires start and stop"
                )
            entry["prb"] = range(
                prb_data["start"], prb_data["stop"], prb_data.get("step", 1)
            )
        channels.append(channel_type(**entry))
    return channels


def _parse_scenario_entities(root):
    """Parse optional gNB, DU, UE, radio-unit and link entities within the original caller-owned error boundary."""
    gnb = None
    du = None
    ues = ()
    radio_units = ()
    links = ()
    if root.get("entities") is not None:
        entities = _strict_mapping(
            root["entities"],
            name="entities",
            allowed={"gnb", "du", "ues", "radio_units", "radio_links"},
        )
        gnb_data = _strict_mapping(
            entities.get("gnb"), name="gNB", allowed={"id", "antennas", "cells"}
        )
        cell_values = gnb_data.get("cells")
        if not isinstance(cell_values, list) or not cell_values:
            raise ScenarioSchemaError("gNB cells must be a nonempty list")
        cells = tuple(
            (
                Cell(**_strict_mapping(value, name="cell", allowed=_field_names(Cell)))
                for value in cell_values
            )
        )
        gnb = Gnb(id=gnb_data["id"], antennas=gnb_data["antennas"], cells=cells)
        if entities.get("du") is not None:
            du = Du(
                **_strict_mapping(entities["du"], name="DU", allowed=_field_names(Du))
            )
        ue_values = entities.get("ues", [])
        if not isinstance(ue_values, list):
            raise ScenarioSchemaError("ues must be a list")
        ues = tuple(
            (
                Ue(**_strict_mapping(value, name="UE", allowed=_field_names(Ue)))
                for value in ue_values
            )
        )
        radio_unit_values = entities.get("radio_units", [])
        if not isinstance(radio_unit_values, list):
            raise ScenarioSchemaError("radio_units must be a list")
        radio_units = tuple(
            (
                RadioUnit(
                    **_strict_mapping(
                        value, name="radio unit", allowed=_field_names(RadioUnit)
                    )
                )
                for value in radio_unit_values
            )
        )
        links = _parse_scenario_entity_radio_links(entities)
    return (gnb, du, ues, radio_units, links)


def _scenario_from_pusch_catalog_case(case_id) -> Scenario:
    """Resolve the existing PUSCH catalog acceptance and unsupported-case error contract."""
    from aerial_lls.pusch.catalogs.gentv import pusch_gentv_case

    try:
        case = pusch_gentv_case(case_id)
    except ValueError as error:
        raise UnsupportedConfigurationError(
            f"PUSCH case {case_id} is not supported"
        ) from error
    if case.status.state != "accepted":
        raise UnsupportedConfigurationError(f"PUSCH case {case_id} is not supported")
    return case.scenario


def _scenario_from_prach_catalog_case(case_id) -> Scenario:
    """Resolve the existing PRACH catalog acceptance and unsupported-case error contract."""
    from aerial_lls.prach import resolve_gentv_case

    from .topology.mapping import scenario_from_prach_config

    try:
        config = resolve_gentv_case(case_id)
    except ValueError as error:
        raise UnsupportedConfigurationError(
            f"PRACH case {case_id} is not supported"
        ) from error
    if config.disabled:
        raise UnsupportedConfigurationError(f"PRACH case {case_id} is not supported")
    return scenario_from_prach_config(config)


def _parse_scenario_entity_radio_links(entities):
    """Parse the entity radio-link sequence with the existing model-tag, field and type checks."""
    link_values = entities.get("radio_links", [])
    if not isinstance(link_values, list):
        raise ScenarioSchemaError("radio_links must be a list")
    link_types = {"awgn": AwgnRadioLink, "tdl": TdlRadioLink, "cdl": CdlRadioLink}
    parsed_links = []
    for value in link_values:
        if not isinstance(value, dict):
            raise ScenarioSchemaError("radio link must be a mapping")
        model = value.get("model")
        try:
            link_type = link_types[model]
        except KeyError as error:
            raise ScenarioSchemaError(
                f"unsupported radio-link model {model!r}"
            ) from error
        parsed_links.append(
            link_type(
                **_strict_mapping(
                    value, name="radio link", allowed=_field_names(link_type)
                )
            )
        )
    links = tuple(parsed_links)
    return links


@dataclass(frozen=True, slots=True)
class Scenario:
    """Authored carrier, grid, and ordered physical-channel allocations."""

    carrier: Carrier
    channels: Sequence[PhysicalAllocation]
    grid: Grid = Grid()
    gnb: Gnb | None = None
    ues: Sequence[Ue] = ()
    radio_units: Sequence[RadioUnit] = ()
    radio_links: Sequence[RadioLink] = ()
    du: Du | None = None
    ulmix_case_id: int | None = None
    dlmix_case_id: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.carrier, Carrier):
            raise TypeError("carrier must be a Carrier")
        if not isinstance(self.grid, Grid):
            raise TypeError("grid must be a Grid")
        _validate_scenario_case_identities(self)
        channel_tuple = _normalize_scenario_channels(self)
        ues, radio_units, links = _normalize_scenario_entity_sequences(self)
        _validate_scenario_entity_bindings(
            scenario=self,
            ues=ues,
            radio_units=radio_units,
            channel_tuple=channel_tuple,
            links=links,
        )
        object.__setattr__(self, "ues", ues)
        object.__setattr__(self, "radio_units", radio_units)
        object.__setattr__(self, "radio_links", links)

    def run(
        self,
        *,
        device: torch.device | str = "cuda:0",
        fidelity: str = "exact",
        precision: str = "fp64",
        noise_backend: str = "threefry",
        workflows: Mapping[object, object] | None = None,
    ) -> RunResult:
        """Execute typed single, mixed, or multi-slot physical allocations.

        Standalone catalog scenarios resolve their workflows automatically.
        Custom mixed slots must bind every allocation to one shared accepted
        workflow through ``workflows``; independent channel execution is never
        presented as physical mixed-slot composition.
        """

        from .session.scenario_execution import run_scenario

        return run_scenario(
            self,
            device=device,
            fidelity=fidelity,
            precision=precision,
            noise_backend=noise_backend,
            workflows=workflows,
        )

    @classmethod
    def from_case(cls, channel: str, case_id: int) -> Scenario:
        """Build one accepted predefined scenario without direction branching.

        Args:
            channel: Registered standalone or mixed scenario family. Matching is
                case-insensitive.
            case_id: Catalog case identifier for the selected family.

        Returns:
            The typed scenario corresponding to ``channel`` and ``case_id``.

        Raises:
            UnsupportedConfigurationError: If ``channel`` is not registered or
                the selected catalog does not support ``case_id``.

        Examples:
            >>> scenario = Scenario.from_case("PDSCH", 3201)
            >>> tuple(item.channel for item in scenario.channels)
            ('pdsch',)
        """

        selected = str(channel).lower()
        if selected == "pusch":
            return _scenario_from_pusch_catalog_case(case_id)
        if selected == "prach":
            return _scenario_from_prach_catalog_case(case_id)
        if selected == "pucch":
            from aerial_lls.pucch import resolve_gentv_case

            from .topology.mapping import scenario_from_pucch_config

            try:
                config = resolve_gentv_case(case_id)
            except ValueError as error:
                raise UnsupportedConfigurationError(
                    f"PUCCH case {case_id} is not supported"
                ) from error
            return scenario_from_pucch_config(config)
        if selected == "srs":
            from aerial_lls.srs import gentv_case_ids, resolve_gentv_case

            from .topology.mapping import scenario_from_srs_config

            if int(case_id) not in set(gentv_case_ids()):
                raise UnsupportedConfigurationError(
                    f"SRS case {case_id} is not supported"
                )
            return scenario_from_srs_config(resolve_gentv_case(case_id))
        if selected in {"ssb", "pdcch", "pdsch", "csirs"}:
            return _scenario_from_downlink_catalog_case(cls, selected, case_id)
        if selected == "bfw":
            from aerial_lls.bfw import gentv_case_ids

            if int(case_id) not in set(gentv_case_ids()):
                raise UnsupportedConfigurationError(
                    f"BFW case {case_id} is not in catalog"
                )
            return cls(
                carrier=Carrier(),
                channels=(Bfw(case_id=case_id),),
                grid=Grid(),
            )
        if selected == "ulmix":
            from aerial_lls.catalogs.mixed_uplink import build_ulmix_case_config

            from .topology.mapping import scenario_from_ulmix_config

            try:
                config = build_ulmix_case_config(case_id)
            except ValueError as error:
                raise UnsupportedConfigurationError(
                    f"ULMIX case {case_id} is not supported"
                ) from error
            return scenario_from_ulmix_config(config)
        if selected == "dlmix":
            return _scenario_from_dlmix_catalog_case(cls, case_id)
        raise UnsupportedConfigurationError(
            f"predefined Scenario family {channel!r} is not registered"
        )

    @classmethod
    def from_ulmix_case(cls, case_id: int) -> Scenario:
        """Build the public typed scenario for one accepted ULMIX case."""

        return cls.from_case("ulmix", case_id)

    @classmethod
    def from_downlink_case(cls, channel: str, case_id: int) -> Scenario:
        """Build one typed standalone downlink catalog scenario."""

        selected = str(channel).lower()
        if selected not in {"ssb", "pdcch", "pdsch", "csirs"}:
            raise UnsupportedChannelError(
                f"channel {channel!r} is not a standalone downlink channel"
            )
        return cls.from_case(selected, case_id)

    @classmethod
    def from_dlmix_case(cls, case_id: int) -> Scenario:
        """Build the visible typed allocations for one accepted DLMIX case."""

        return cls.from_case("dlmix", case_id)

    def to_spec(self):
        """Project this legacy/simple scenario into the Phase-2 topology schema."""

        from .topology import ScenarioSpec

        return ScenarioSpec.from_scenario(self)

    def to_yaml(self, path: Path | str) -> Path:
        """Write the strict versioned scenario schema."""

        channels = []
        for allocation in self.channels:
            channel = asdict(allocation)
            if isinstance(allocation, (Pusch, Pucch)):
                channel["prb"] = {
                    "start": allocation.prb.start,
                    "stop": allocation.prb.stop,
                    "step": allocation.prb.step,
                }
            channels.append({"_channel": allocation.channel, **channel})
        document = {
            "schema": SCENARIO_SCHEMA,
            "carrier": asdict(self.carrier),
            "grid": asdict(self.grid),
            "channels": channels,
        }
        if self.ulmix_case_id is not None:
            document["ulmix_case_id"] = self.ulmix_case_id
        if self.dlmix_case_id is not None:
            document["dlmix_case_id"] = self.dlmix_case_id
        if self.gnb is not None:
            document["entities"] = {
                "gnb": asdict(self.gnb),
                **({"du": asdict(self.du)} if self.du is not None else {}),
                "ues": [asdict(ue) for ue in self.ues],
                "radio_units": [asdict(unit) for unit in self.radio_units],
                "radio_links": [asdict(link) for link in self.radio_links],
            }
        destination = Path(path)
        destination.write_text(
            yaml.safe_dump(document, default_flow_style=False, sort_keys=False),
            encoding="utf-8",
        )
        return destination

    @classmethod
    def from_yaml(cls, path: Path | str) -> Scenario:
        """Load a scenario, rejecting unknown versions, fields, and channels."""

        source = Path(path)
        document = yaml.safe_load(source.read_text(encoding="utf-8"))
        root = _strict_mapping(
            document,
            name="scenario",
            allowed={
                "schema",
                "carrier",
                "grid",
                "channels",
                "entities",
                "ulmix_case_id",
                "dlmix_case_id",
            },
        )
        schema = root.get("schema")
        if schema not in {SCENARIO_SCHEMA, LEGACY_SCENARIO_SCHEMA}:
            raise ScenarioSchemaError(
                f"schema must be {SCENARIO_SCHEMA!r} or "
                f"{LEGACY_SCENARIO_SCHEMA!r}, got {schema!r}"
            )
        carrier_data = _strict_mapping(
            root.get("carrier", {}),
            name="carrier",
            allowed=_field_names(Carrier),
        )
        grid_data = _strict_mapping(
            root.get("grid", {}),
            name="grid",
            allowed=_field_names(Grid),
        )
        channels = _parse_scenario_channels(root, schema)
        try:
            gnb, du, ues, radio_units, links = _parse_scenario_entities(root)
            return cls(
                carrier=Carrier(**carrier_data),
                grid=Grid(**grid_data),
                channels=tuple(channels),
                gnb=gnb,
                du=du,
                ues=ues,
                radio_units=radio_units,
                radio_links=links,
                ulmix_case_id=root.get("ulmix_case_id"),
                dlmix_case_id=root.get("dlmix_case_id"),
            )
        except (TypeError, ValueError) as error:
            raise ScenarioSchemaError(str(error)) from error


__all__ = ["LEGACY_SCENARIO_SCHEMA", "SCENARIO_SCHEMA", "Scenario"]

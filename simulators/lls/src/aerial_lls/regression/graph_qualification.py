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

"""Catalog-wide graph qualification inventory derived from coverage profiles."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, Mapping

from .regression_profile import CaseSelection, coverage_profile

QualificationLevel = Literal["graph_stage", "graph_slot", "eager_only"]


@dataclass(frozen=True, slots=True)
class CaseGraphQualification:
    regression_level: int
    channel: str
    case_id: int
    capability: QualificationLevel
    evidence_gate: str


@dataclass(frozen=True, slots=True)
class GraphQualificationMatrix:
    regression_level: int
    records: tuple[CaseGraphQualification, ...]

    @property
    def by_channel(self) -> Mapping[str, tuple[CaseGraphQualification, ...]]:
        names = tuple(dict.fromkeys(record.channel for record in self.records))
        return MappingProxyType(
            {
                name: tuple(record for record in self.records if record.channel == name)
                for name in names
            }
        )

    def require_complete(self) -> None:
        if any(record.capability == "eager_only" for record in self.records):
            rejected = tuple(
                (record.channel, record.case_id)
                for record in self.records
                if record.capability == "eager_only"
            )
            raise RuntimeError(f"graph qualification is incomplete: {rejected}")


def graph_qualification_matrix(
    regression_level: int,
    *,
    full_case_inventory: Mapping[str, tuple[int, ...]] | None = None,
) -> GraphQualificationMatrix:
    """Expand one Level-3/2/1 profile into explicit per-case capabilities.

    Level 1 uses ``"full"`` for single-channel catalogs, so callers generating
    a complete Level-1 report must provide the authoritative catalog inventory.
    This keeps the qualification layer independent of channel-specific imports.
    """

    profile = coverage_profile(regression_level)
    inventory = {} if full_case_inventory is None else dict(full_case_inventory)
    records: list[CaseGraphQualification] = []
    for channel, selection in profile.tv.items():
        case_ids = _case_ids(channel, selection, inventory)
        capability: QualificationLevel = (
            "graph_slot" if channel in {"dlmix", "ulmix"} else "graph_stage"
        )
        gate = (
            "mixed-slot forced-graph parity"
            if capability == "graph_slot"
            else "channel forced-graph parity"
        )
        records.extend(
            CaseGraphQualification(
                regression_level=profile.level,
                channel=channel,
                case_id=case_id,
                capability=capability,
                evidence_gate=gate,
            )
            for case_id in case_ids
        )
    return GraphQualificationMatrix(profile.level, tuple(records))


def catalog_case_inventory() -> Mapping[str, tuple[int, ...]]:
    """Load authoritative Level-1 GenTV inventories."""

    from aerial_lls.bfw.config_catalog import gentv_case_ids as bfw_case_ids
    from aerial_lls.catalogs.mixed_downlink import compact_dlmix_case_ids
    from aerial_lls.catalogs.mixed_uplink import compact_ulmix_case_ids
    from aerial_lls.csirs.config_catalog import config_case_ids as csirs_case_ids
    from aerial_lls.pdcch.config_catalog import config_case_ids as pdcch_case_ids
    from aerial_lls.pdsch.config_catalog import config_case_ids as pdsch_case_ids
    from aerial_lls.prach.config_catalog import gentv_case_ids as prach_case_ids
    from aerial_lls.pucch.config_catalog import gentv_case_ids as pucch_case_ids
    from aerial_lls.pusch.config_catalog import gentv_case_ids as pusch_case_ids
    from aerial_lls.srs.gentv_registry import registered_gentv_case_ids as srs_case_ids
    from aerial_lls.ssb.config_catalog import config_case_ids as ssb_case_ids

    return MappingProxyType(
        {
            "ssb": ssb_case_ids(),
            "pdcch": pdcch_case_ids(),
            "pdsch": pdsch_case_ids(),
            "csirs": csirs_case_ids(),
            "prach": prach_case_ids(),
            "pucch": pucch_case_ids(),
            "pusch": pusch_case_ids(),
            # The frozen Level-1 count includes configured rows that the execution
            # policy may later mark disabled or load-only.  Keep them visible in
            # the qualification inventory instead of silently shrinking coverage.
            "srs": srs_case_ids(include_disabled=True),
            "bfw": bfw_case_ids(include_disabled=True, include_load_only=True),
            "dlmix": compact_dlmix_case_ids(),
            "ulmix": compact_ulmix_case_ids(),
        }
    )


def catalog_graph_qualification_matrix(
    regression_level: int,
) -> GraphQualificationMatrix:
    """Build a Level-3/2/1 matrix, resolving Level 1 from real catalogs."""

    inventory = catalog_case_inventory() if int(regression_level) == 1 else None
    return graph_qualification_matrix(regression_level, full_case_inventory=inventory)


def _case_ids(
    channel: str,
    selection: CaseSelection,
    inventory: Mapping[str, tuple[int, ...]],
) -> tuple[int, ...]:
    if selection in {"full", "compact"}:
        try:
            values = inventory[channel]
        except KeyError as error:
            raise ValueError(
                f"Level-1 graph qualification requires the {channel} catalog inventory"
            ) from error
    elif isinstance(selection, int):
        values = (selection,)
    elif isinstance(selection, tuple):
        values = tuple(int(value) for value in selection)
    else:
        raise TypeError(f"unsupported {channel} case selection: {selection!r}")
    if not values or len(values) != len(set(values)):
        raise ValueError(
            f"{channel} qualification inventory must be nonempty and unique"
        )
    return tuple(int(value) for value in values)


__all__ = [
    "CaseGraphQualification",
    "GraphQualificationMatrix",
    "QualificationLevel",
    "catalog_case_inventory",
    "catalog_graph_qualification_matrix",
    "graph_qualification_matrix",
]

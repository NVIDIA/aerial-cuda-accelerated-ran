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

"""Immutable authored and direction-neutral resolved slot contracts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Mapping, Sequence

import torch

from aerial_lls.sim.errors import UnsupportedConfigurationError
from aerial_lls.sim.topology.channels import Prach, Pucch, Pusch, Srs, UlAllocation


@dataclass(frozen=True, slots=True)
class AllocationId:
    value: str

    def __post_init__(self) -> None:
        if not isinstance(self.value, str) or not self.value:
            raise ValueError("allocation ID must be a nonempty string")

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True, slots=True)
class ResourceFootprint:
    """Scheduling footprint without inventing unresolved PRACH dimensions."""

    domain: Literal["regular_grid", "prach_occasion"]
    slot_offset: int
    start_symbol: int | None = None
    symbol_count: int | None = None
    prb_start: int | None = None
    prb_count: int | None = None

    def __post_init__(self) -> None:
        if self.slot_offset < 0:
            raise ValueError("resource slot offset must be nonnegative")
        pairs = (
            (self.start_symbol, self.symbol_count, "symbol"),
            (self.prb_start, self.prb_count, "PRB"),
        )
        for start, count, name in pairs:
            if (start is None) != (count is None):
                raise ValueError(f"{name} start/count must be supplied together")
            if start is not None and (start < 0 or count is None or count < 1):
                raise ValueError(f"{name} footprint is invalid")

    def overlaps(self, other: "ResourceFootprint") -> bool:
        if self.domain != other.domain or self.slot_offset != other.slot_offset:
            return False
        if None in (
            self.start_symbol,
            self.symbol_count,
            self.prb_start,
            self.prb_count,
            other.start_symbol,
            other.symbol_count,
            other.prb_start,
            other.prb_count,
        ):
            return False
        assert self.start_symbol is not None and self.symbol_count is not None
        assert self.prb_start is not None and self.prb_count is not None
        assert other.start_symbol is not None and other.symbol_count is not None
        assert other.prb_start is not None and other.prb_count is not None
        symbol_overlap = (
            self.start_symbol < other.start_symbol + other.symbol_count
            and other.start_symbol < self.start_symbol + self.symbol_count
        )
        prb_overlap = (
            self.prb_start < other.prb_start + other.prb_count
            and other.prb_start < self.prb_start + self.prb_count
        )
        return symbol_overlap and prb_overlap


@dataclass(frozen=True, slots=True)
class SlotSpec:
    allocations: Sequence[UlAllocation]
    slot_index: int = 0

    def __post_init__(self) -> None:
        allocations = tuple(self.allocations)
        if not allocations:
            raise ValueError("a slot requires at least one allocation")
        if self.slot_index < 0:
            raise ValueError("slot index must be nonnegative")
        object.__setattr__(self, "allocations", allocations)


@dataclass(frozen=True, slots=True)
class ScheduledAllocation:
    allocation_id: AllocationId
    channel: str
    ue_id: str
    cell_id: str
    radio_unit_id: str
    radio_link_id: str
    footprint: ResourceFootprint
    workflow: object
    payload: torch.Tensor | None = None
    related_ue_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ResolvedAllocationDependency:
    producer_id: str
    consumer_id: str
    kind: str
    external_producer: bool = False

    def __post_init__(self) -> None:
        if not self.producer_id or not self.consumer_id or not self.kind:
            raise ValueError("slot dependency identities must not be empty")


@dataclass(frozen=True, slots=True)
class ResolvedSlot:
    """A slot bound to stable entity identities and channel workflows."""

    slot_index: int
    numerology: int
    allocations: tuple[ScheduledAllocation, ...]
    dependencies: tuple[ResolvedAllocationDependency, ...] = ()

    def __post_init__(self) -> None:
        if self.slot_index < 0 or self.numerology < 0:
            raise ValueError("resolved slot indices must be nonnegative")
        if not self.allocations:
            raise ValueError("a resolved slot requires at least one allocation")
        ids = [str(value.allocation_id) for value in self.allocations]
        if len(ids) != len(set(ids)):
            raise ValueError("resolved slot allocation IDs must be unique")
        known = set(ids)
        for edge in self.dependencies:
            if edge.consumer_id not in known:
                raise ValueError("slot dependency consumer is not an allocation")
            if not edge.external_producer and edge.producer_id not in known:
                raise ValueError("slot dependency producer is not an allocation")

    @classmethod
    def single(
        cls,
        *,
        allocation_id: str,
        channel: str,
        workflow: object,
        numerology: int,
        ue_id: str = "ue-0",
        cell_id: str = "cell-0",
        radio_unit_id: str = "ru-0",
        radio_link_id: str = "link-ue-0-cell-0-ru-0",
        payload: torch.Tensor | None = None,
        slot_index: int = 0,
        footprint: ResourceFootprint | None = None,
    ) -> "ResolvedSlot":
        return cls(
            slot_index=slot_index,
            numerology=numerology,
            allocations=(
                ScheduledAllocation(
                    allocation_id=AllocationId(allocation_id),
                    channel=channel,
                    ue_id=ue_id,
                    cell_id=cell_id,
                    radio_unit_id=radio_unit_id,
                    radio_link_id=radio_link_id,
                    footprint=footprint
                    or ResourceFootprint(
                        "prach_occasion" if channel == "prach" else "regular_grid",
                        0,
                    ),
                    workflow=workflow,
                    payload=payload,
                ),
            ),
        )


def _footprint(allocation: UlAllocation) -> ResourceFootprint:
    if isinstance(allocation, (Pusch, Pucch)):
        return ResourceFootprint(
            domain="regular_grid",
            slot_offset=allocation.slot_offset,
            start_symbol=allocation.start_symbol_index,
            symbol_count=allocation.n_symbols,
            prb_start=allocation.prb.start,
            prb_count=len(allocation.prb),
        )
    if isinstance(allocation, Prach):
        # Exact PRACH time/frequency extent depends on the resolved format.
        # Preserve the occasion domain and defer collision decisions until the
        # complete ULMIX resolver supplies those derived dimensions.
        return ResourceFootprint(
            domain="prach_occasion",
            slot_offset=allocation.slot_offset,
        )
    if isinstance(allocation, Srs):
        from aerial_lls.srs.tables import bandwidth_resource_blocks

        return ResourceFootprint(
            domain="regular_grid",
            slot_offset=allocation.slot_offset,
            start_symbol=allocation.start_symbol_index,
            symbol_count=allocation.n_symbols,
            prb_start=allocation.frequency_shift,
            prb_count=bandwidth_resource_blocks(
                allocation.configuration_index, allocation.bandwidth_index
            ),
        )
    raise TypeError("unsupported UL allocation")


def _validate_same_ue_allocation_overlaps(
    scheduled_allocations: list[ScheduledAllocation],
) -> None:
    """Reject overlapping footprints for scheduled allocations sharing a UE and cell."""
    for left_index, left in enumerate(scheduled_allocations):
        for right in scheduled_allocations[left_index + 1 :]:
            if (
                left.ue_id == right.ue_id
                and left.cell_id == right.cell_id
                and left.footprint.overlaps(right.footprint)
            ):
                raise UnsupportedConfigurationError(
                    f"same-UE regular-grid allocations overlap: {left.allocation_id} and {right.allocation_id}"
                )


def resolve_ul_slot(
    scenario: object,
    *,
    workflows: Mapping[str, object],
    slot: SlotSpec | None = None,
) -> ResolvedSlot:
    """Bind authored allocations to unique links and resolved workflows."""

    required = ("channels", "radio_links", "radio_units")
    if any(not hasattr(scenario, name) for name in required):
        raise TypeError("scenario must be a Scenario")
    authored = slot or SlotSpec(scenario.channels)
    links = {}
    for link in scenario.radio_links:
        endpoint = (link.ue_id, link.cell_id)
        if endpoint in links:
            raise UnsupportedConfigurationError(
                "a UE-cell allocation cannot select between multiple radio "
                "units; make the authored endpoint unambiguous"
            )
        links[endpoint] = link
    radio_units = {unit.id: unit for unit in scenario.radio_units}
    scheduled = []
    for index, allocation in enumerate(authored.allocations):
        allocation_id = allocation.allocation_id or f"{allocation.channel}-{index}"
        try:
            workflow = workflows[allocation_id]
        except KeyError as error:
            raise UnsupportedConfigurationError(
                f"allocation {allocation_id!r} has no resolved workflow"
            ) from error
        try:
            link = links[(allocation.ue_id, allocation.cell_id)]
        except KeyError as error:
            raise UnsupportedConfigurationError(
                f"allocation {allocation_id!r} has no UE-cell radio link"
            ) from error
        if radio_units and link.radio_unit_id not in radio_units:
            raise UnsupportedConfigurationError(
                f"radio link {link.id!r} refers to an unknown radio unit"
            )
        scheduled.append(
            ScheduledAllocation(
                allocation_id=AllocationId(allocation_id),
                channel=allocation.channel,
                ue_id=allocation.ue_id,
                cell_id=allocation.cell_id,
                radio_unit_id=link.radio_unit_id,
                radio_link_id=link.id,
                footprint=_footprint(allocation),
                workflow=workflow,
            )
        )
    _validate_same_ue_allocation_overlaps(scheduled)
    return ResolvedSlot(
        slot_index=authored.slot_index,
        numerology=scenario.carrier.mu,
        allocations=tuple(scheduled),
    )


__all__ = [
    "AllocationId",
    "ResolvedSlot",
    "ResourceFootprint",
    "ScheduledAllocation",
    "ResolvedAllocationDependency",
    "SlotSpec",
    "resolve_ul_slot",
]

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

"""Original resource allocations and partner references retained for HARQ."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .transmission import HarqTransmissionId

if TYPE_CHECKING:
    from ..state import ScheduleState


@dataclass(frozen=True)
class HarqAllocationRef:
    """Identify an allocation within a TB's original frequency-ordered layout."""

    transmission: HarqTransmissionId
    allocation_index: int


@dataclass(frozen=True)
class OriginalHarqAllocation:
    """Frozen PRB count and the process allocations originally sharing it."""

    prb_length: int
    partners: tuple[HarqAllocationRef, ...]


@dataclass(frozen=True)
class HarqAllocationHistory:
    """Original frequency-ordered allocations belonging to one TB generation."""

    identity: HarqTransmissionId
    allocations: tuple[OriginalHarqAllocation, ...]


class HarqAllocationHistoryStore:
    """Own original resource records and reject reuse of an unreleased process."""

    def __init__(self) -> None:
        """Create an empty store of original allocation records."""
        self._records: dict[tuple[int, int], HarqAllocationHistory] = {}

    def get(self, identity: HarqTransmissionId) -> HarqAllocationHistory | None:
        """Return a matching record, rejecting a different active TB generation."""
        record = self._records.get((identity.ue_id, identity.process_id))
        if record is not None and record.identity != identity:
            raise ValueError(
                f"UE {identity.ue_id} process {identity.process_id} has HARQ allocation "
                "history for a different TB generation"
            )
        return record

    def validate(self, *records: HarqAllocationHistory) -> None:
        """Check a complete batch without changing the retained resource records."""
        self._updates(records)

    def record(self, *records: HarqAllocationHistory) -> None:
        """Validate the whole batch, then retain new records under identity-derived keys."""
        self._records.update(self._updates(records))

    def release(self, identity: HarqTransmissionId) -> None:
        """Remove a matching generation; a missing record needs no cleanup."""
        if self.get(identity) is not None:
            del self._records[identity.ue_id, identity.process_id]

    def _updates(
        self, records: tuple[HarqAllocationHistory, ...]
    ) -> dict[tuple[int, int], HarqAllocationHistory]:
        """Derive new keys while preserving each active TB's original resources."""
        updates = {}
        for record in records:
            identity = record.identity
            key = identity.ue_id, identity.process_id
            original = updates.get(key)
            if original is None:
                original = self.get(identity)
            if original is None:
                updates[key] = record
                continue
            if original.identity != identity:
                raise ValueError("one batch cannot contain different generations of a HARQ process")
            if tuple(a.prb_length for a in record.allocations) != tuple(
                a.prb_length for a in original.allocations
            ):
                raise ValueError("HARQ retransmissions must preserve original allocation widths")
        return updates


def allocation_history_records(
    schedule: ScheduleState,
    identities: dict[tuple[int, int], HarqTransmissionId],
) -> tuple[HarqAllocationHistory, ...]:
    """Read physical resource layouts and partner references from a completed schedule.

    Args:
        schedule: Completed cell/spatial-position/allocation schedule with physical
            PRB starts and widths on the cell/allocation axes.
        identities: TB identities keyed by global UE and process ID.

    Returns:
        tuple[HarqAllocationHistory, ...]: Records in first-scheduled TB order,
        with each TB's allocations in ascending physical PRB order.

    Raises:
        ValueError: Physical PRB ranges are absent, an allocation width is not
            positive, or one UE occupies an allocation more than once.
    """
    if schedule.prb_start is None or schedule.prb_length is None:
        raise ValueError("HARQ allocation history requires physical PRB ranges")
    entries: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for cell, position, allocation in (schedule.served_ues >= 0).nonzero().tolist():
        ue = int(schedule.served_ues[cell, position, allocation])
        process = int(schedule.served_processes[cell, position, allocation])
        entries.setdefault((ue, process), []).append((cell, allocation))

    starts = schedule.prb_start
    allocation_members: dict[tuple[int, int], list[HarqAllocationRef]] = {}
    for key, locations in entries.items():
        locations.sort(key=lambda loc: int(starts[loc[0], loc[1]]))
        for index, location in enumerate(locations):
            allocation_members.setdefault(location, []).append(
                HarqAllocationRef(identities[key], index)
            )

    return tuple(
        _transmission_allocation_history(schedule, identities[key], locations, allocation_members)
        for key, locations in entries.items()
    )


def _transmission_allocation_history(
    schedule: ScheduleState,
    identity: HarqTransmissionId,
    locations: list[tuple[int, int]],
    allocation_members: dict[tuple[int, int], list[HarqAllocationRef]],
) -> HarqAllocationHistory:
    """Capture one TB's validated widths and original allocation partners."""
    assert schedule.prb_length is not None
    allocations = []
    for index, (cell, allocation) in enumerate(locations):
        width = int(schedule.prb_length[cell, allocation])
        if width < 1:
            raise ValueError("an original HARQ allocation must contain physical PRBs")
        members = allocation_members[cell, allocation]
        if len({ref.transmission.ue_id for ref in members}) != len(members):
            raise ValueError("a UE cannot occupy an allocation more than once")
        own = HarqAllocationRef(identity, index)
        allocations.append(
            OriginalHarqAllocation(width, tuple(ref for ref in members if ref != own))
        )
    return HarqAllocationHistory(identity, tuple(allocations))

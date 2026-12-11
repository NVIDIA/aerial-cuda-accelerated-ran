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

"""Restore original HARQ allocations before new-data frequency allocation."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from ...harq.history import HarqAllocationRef
from ...harq.mac import current_retry_due_slot
from ...harq.transmission import transmission_identity
from .frequency import nominal_overlaps
from .groups import AllocationGroup, AllocationMember, FrequencyLayout

if TYPE_CHECKING:
    import torch

    from ...harq.history import HarqAllocationHistory
    from ...state import HarqState
    from .limits import LayerLimits


@dataclass(frozen=True)
class HarqCandidate:
    """A due process's original resources and rank read from shared HARQ state."""

    queue_index: int
    due_count: int
    transmission: HarqAllocationHistory
    rank: int


def order_harq_processes(ue_ids: torch.Tensor, harq: HarqState) -> tuple[HarqCandidate, ...]:
    """Keep each UE's offered retries together, prioritizing older waiting UEs.

    UEs follow their oldest offered retry date, descending offered-process count,
    then TDS order. Within each UE, processes follow their own retry date,
    descending original allocation count, then ascending process ID.

    Args:
        ue_ids: Global UE IDs in retained TDS order, shaped ``(UE,)``.
        harq: Shared process state and original allocation history, read only.

    Returns:
        Grouped process candidates retaining their original TDS row indices.

    Raises:
        ValueError: A due process is duplicated, lacks matching allocation history,
            or has no valid current retry date.
    """
    candidates = []
    due_dates = {}
    oldest_dates = {}
    for row, ue in enumerate(ue_ids.tolist()):
        due = [process for process in harq.due_processes[ue].tolist() if process >= 0]
        if len(due) != len(set(due)):
            raise ValueError(f"UE {ue} has duplicate due HARQ process IDs")
        for process in sorted(due):
            transmission = (
                None
                if harq.allocation_history is None
                else harq.allocation_history.get(transmission_identity(harq, ue, process))
            )
            if transmission is None:
                raise ValueError(
                    f"UE {ue} process {process} has no original HARQ allocation history"
                )
            date = current_retry_due_slot(harq, ue, process)
            if date is None:
                raise ValueError(f"UE {ue} process {process} has no retry due date")
            due_dates[ue, process] = date
            oldest_dates[ue] = min(oldest_dates.get(ue, date), date)
            candidates.append(
                HarqCandidate(row, len(due), transmission, int(harq.rank[ue, process]))
            )

    def retry_priority(candidate: HarqCandidate) -> tuple[int, int, int, int, int, int]:
        identity = candidate.transmission.identity
        return (
            oldest_dates[identity.ue_id],
            -candidate.due_count,
            candidate.queue_index,
            due_dates[identity.ue_id, identity.process_id],
            -len(candidate.transmission.allocations),
            identity.process_id,
        )

    return tuple(sorted(candidates, key=retry_priority))


def restore_harq_allocations(
    candidates: tuple[HarqCandidate, ...],
    *,
    max_rbs_scheduled: int,
    allocation_size_rbs: int,
    layer_limits: LayerLimits,
) -> FrequencyLayout:
    """Restore complete processes while keeping each UE's PRBs contiguous.

    Only original partner allocations can share PRBs. Among feasible placements,
    prefer the one reusing the most PRBs, then the lowest frequency. Processes
    that cannot fit within the bandwidth and spatial limits are returned as
    deferred without changing their HARQ state or original rank.
    """
    groups: list[AllocationGroup] = []
    restored: dict[HarqAllocationRef, int] = {}
    scheduled = set()
    deferred = []
    for candidate in candidates:
        transmission = candidate.transmission
        if transmission.identity in scheduled or transmission.identity in deferred:
            raise ValueError("a HARQ transmission must appear only once in the process queue")
        placement = (
            _choose_placement(
                transmission, candidate.rank, groups, restored, max_rbs_scheduled, layer_limits
            )
            if layer_limits.allows([candidate.rank])
            else None
        )
        if placement is None:
            deferred.append(transmission.identity)
            continue
        start, targets = placement
        for index, (original, matched) in enumerate(
            zip(transmission.allocations, targets, strict=True)
        ):
            member = AllocationMember(
                transmission.identity.ue_id,
                candidate.queue_index,
                transmission.identity.process_id,
                candidate.rank,
                0.0,
                harq=transmission.identity,
                original_allocation_index=index,
            )
            target = len(groups) if matched is None else matched
            if matched is None:
                groups.append(
                    AllocationGroup(
                        start,
                        original.prb_length,
                        (member,),
                        nominal_overlaps(
                            start,
                            original.prb_length,
                            allocation_size_rbs=allocation_size_rbs,
                            max_rbs_scheduled=max_rbs_scheduled,
                        ),
                    )
                )
            else:
                group = groups[target]
                groups[target] = replace(group, members=(*group.members, member))
            restored[HarqAllocationRef(transmission.identity, index)] = target
            start += original.prb_length
        scheduled.add(transmission.identity)
    return FrequencyLayout(tuple(groups), max_rbs_scheduled, tuple(deferred))


def _placement_starts(
    transmission: HarqAllocationHistory,
    groups: list[AllocationGroup],
    restored: dict[HarqAllocationRef, int],
    end: int,
) -> tuple[set[int], int]:
    """Validate original widths and derive partner-aligned starts and total width."""
    starts = {end}
    width = 0
    for allocation in transmission.allocations:
        if allocation.prb_length < 1:
            raise ValueError("original HARQ allocation widths must be positive")
        for partner in allocation.partners:
            if partner in restored:
                starts.add(groups[restored[partner]].prb_start - width)
        width += allocation.prb_length
    if not transmission.allocations:
        raise ValueError("a HARQ transmission requires original allocations")
    return starts, width


def _contiguous_placement(
    start: int, width: int, ue_groups: list[AllocationGroup], max_rbs_scheduled: int
) -> bool:
    """Check band containment and adjacency to this UE's existing allocations."""
    if start < 0 or start + width > max_rbs_scheduled:
        return False
    return not ue_groups or (
        start + width == ue_groups[0].prb_start
        or start == ue_groups[-1].prb_start + ue_groups[-1].prb_length
    )


def _choose_placement(
    transmission: HarqAllocationHistory,
    rank: int,
    groups: list[AllocationGroup],
    restored: dict[HarqAllocationRef, int],
    max_rbs_scheduled: int,
    layer_limits: LayerLimits,
) -> tuple[int, tuple[int | None, ...]] | None:
    """Find a contiguous placement using original partners or the unallocated tail."""
    end = groups[-1].prb_start + groups[-1].prb_length if groups else 0
    starts, width = _placement_starts(transmission, groups, restored, end)
    ue_groups = [
        group
        for group in groups
        if any(member.ue_id == transmission.identity.ue_id for member in group.members)
    ]
    placements = []
    for start in sorted(starts):
        if not _contiguous_placement(start, width, ue_groups, max_rbs_scheduled):
            continue
        targets = _matching_allocations(transmission, start, end, groups, restored)
        if targets is not None and all(
            layer_limits.allows([*(member.rank for member in groups[target].members), rank])
            for target in targets
            if target is not None
        ):
            reused = _placement_reused_prbs(transmission, targets)
            placements.append((-reused, start, targets))
    if not placements:
        return None
    _, start, targets = min(placements, key=lambda placement: placement[:2])
    return start, targets


def _placement_reused_prbs(
    transmission: HarqAllocationHistory, targets: tuple[int | None, ...]
) -> int:
    """Count physical PRBs shared with an original partner for placement priority."""
    return sum(
        allocation.prb_length
        for allocation, target in zip(transmission.allocations, targets, strict=True)
        if target is not None
    )


def _matching_allocations(
    transmission: HarqAllocationHistory,
    start: int,
    end: int,
    groups: list[AllocationGroup],
    restored: dict[HarqAllocationRef, int],
) -> tuple[int | None, ...] | None:
    """Match original allocations exactly; unmatched allocations must extend the tail."""
    targets = []
    for allocation in transmission.allocations:
        matches = {restored[partner] for partner in allocation.partners if partner in restored}
        target = next(
            (
                index
                for index in sorted(matches)
                if groups[index].prb_start == start
                and groups[index].prb_length == allocation.prb_length
                and all(
                    member.ue_id != transmission.identity.ue_id for member in groups[index].members
                )
            ),
            None,
        )
        if target is None:
            if start != end:
                return None
            end += allocation.prb_length
        targets.append(target)
        start += allocation.prb_length
    return tuple(targets)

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

"""Observe finite-file scheduling without modifying resource or HARQ decisions."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING

from ..harq.mac import current_retry_due_slot, pending_processes
from ..harq.transmission import HarqTransmissionId, transmission_identity
from ..traffic.payload import FilePayloadState

if TYPE_CHECKING:
    import torch

    from ..state import LinkState
    from ..traffic.progress import SchedulingProgress, SchedulingSnapshot
    from ..traffic.service_types import QueueWaitReason
    from .metadata import SchedulerDecisionHistory
    from .model import PriorityResult


def summarize_file_scheduling(
    snapshot: SchedulingSnapshot,
    history: SchedulerDecisionHistory,
    serving_cell: torch.Tensor,
    *,
    downlink_slots: torch.Tensor,
    allocation_size_rbs: int,
    max_rbs_scheduled: int,
) -> SchedulingSnapshot:
    """Derive service counts once from completed scheduler decisions.

    Args:
        snapshot: Detached queue, reception and explicit decision observations.
        history: Completed CPU scheduler history with global UE indices.
        serving_cell: Global serving-cell IDs, shaped ``(UE,)``.
        downlink_slots: Boolean wall-clock slot mask, shaped ``(slot,)``.
        allocation_size_rbs: Physical PRBs per nominal scheduler allocation.
        max_rbs_scheduled: Physical PRBs available to each cell in a DL slot.

    Returns:
        Immutable snapshot with UE selection/service counts and cell PRB
        occupancy, including idle DL opportunities. No history tensors are retained.
        MU users and multiple allocations of one TB do not multiply slot counts.
    """
    slots = downlink_slots.detach().cpu().nonzero().flatten()
    scheduled = history.process_id >= 0
    counts = {
        "eligible_dl_slots": history.eligible[:, slots].sum(dim=1).tolist(),
        "selected_dl_slots": (history.queue_position[:, slots] >= 0).sum(dim=1).tolist(),
        "new_data_slots": (
            (scheduled & ~history.is_retransmission).any(dim=1)[:, slots].sum(dim=1).tolist()
        ),
        "retry_slots": (
            (scheduled & history.is_retransmission).any(dim=1)[:, slots].sum(dim=1).tolist()
        ),
    }
    mapping = serving_cell.detach().cpu()
    cells = tuple(
        replace(
            cell,
            dl_slots=slots.numel(),
            available_prb_slots=slots.numel() * max_rbs_scheduled,
            occupied_prb_slots=_occupied_prb_slots(
                history,
                scheduled,
                (mapping == cell.cell_id).nonzero().flatten(),
                slots,
                allocation_size_rbs,
            ),
        )
        for cell in snapshot.cells
    )
    return replace(
        snapshot,
        ues=tuple(
            replace(ue, **{name: values[ue.ue_id] for name, values in counts.items()})
            for ue in snapshot.ues
        ),
        cells=cells,
    )


def _occupied_prb_slots(
    history: SchedulerDecisionHistory,
    scheduled: torch.Tensor,
    ues: torch.Tensor,
    slots: torch.Tensor,
    allocation_size: int,
) -> int:
    used = scheduled[ues]
    if history.prb_start is None:
        return int(used[:, :, slots].any(dim=0).sum()) * allocation_size
    assert history.prb_length is not None
    starts, lengths = history.prb_start[ues], history.prb_length[ues]
    occupied = 0
    for slot in slots.tolist():
        rows, allocations = used[:, :, slot].nonzero(as_tuple=True)
        ranges = zip(
            starts[rows, allocations, slot].tolist(),
            lengths[rows, allocations, slot].tolist(),
            strict=True,
        )
        previous_end = 0
        for start, length in sorted(ranges):
            end = start + length
            occupied += max(0, end - max(start, previous_end))
            previous_end = max(previous_end, end)
    return occupied


def prepare_file_scheduling[PolicyStateT](
    link: LinkState,
    cells: Sequence[PriorityResult[PolicyStateT] | None],
    serving_cell: torch.Tensor,
    *,
    progress: SchedulingProgress,
    slot: int,
    transmissions: tuple[tuple[int, int, int, bool], ...],
) -> Callable[[], None]:
    """Prepare service observations without publishing an uncommitted schedule.

    Args:
        link: Scheduled link with unchanged pre-commit file queues and HARQ state.
        cells: Final policy results by serving cell, including deferral reasons.
        serving_cell: Global UE-to-cell mapping, shaped (UE,).
        progress: Live reporting owner, unchanged until the returned commit runs.
        slot: Zero-based DL wall-clock slot.
        transmissions: Final (UE, process, payload bits, is_new) tuples, one per TB.

    Returns:
        Callable[[], None]: Publish captured pre-commit observations once, after
            the scheduler workspace commits successfully. Discard on failure.
    """
    owner = link.traffic.payload_state
    if owner is None:
        return lambda: None
    mapping = tuple(int(cell) for cell in serving_cell.tolist())
    queued = [owner.queued_bits(ue) for ue in range(len(mapping))]
    updates = [partial(progress.assign_cells, mapping)]
    updates.extend(
        _prepare_ue_observations(link, cells, mapping, queued, transmissions, progress, slot)
    )
    updates.extend(_prepare_cell_observations(cells, mapping, queued, progress))

    def commit() -> None:
        for update in updates:
            update()

    return commit


def _prepare_ue_observations[PolicyStateT](
    link: LinkState,
    cells: Sequence[PriorityResult[PolicyStateT] | None],
    mapping: tuple[int, ...],
    queued: list[int],
    transmissions: tuple[tuple[int, int, int, bool], ...],
    progress: SchedulingProgress,
    slot: int,
) -> list[Callable[[], None]]:
    owner = link.traffic.payload_state
    assert owner is not None
    new_ues = {ue for ue, _, _, is_new in transmissions if is_new}
    scheduled = {(ue, process) for ue, process, _, _ in transmissions}
    eligible = [_eligible_ues(result) for result in cells]
    selected = [set() if result is None else set(result.queue_order) for result in cells]
    updates = []
    for ue, cell in enumerate(mapping):
        if not queued[ue] and not owner.in_flight_bits(ue):
            continue
        result = cells[cell]
        reason = _queued_wait_reason(
            link,
            result,
            ue,
            queued=queued[ue] > 0,
            new_data=ue in new_ues,
            eligible=ue in eligible[cell],
            selected=ue in selected[cell],
        )
        updates.append(
            partial(
                progress.observe_ue,
                slot=slot,
                ue=ue,
                cell=cell,
                wait_reason=reason,
            )
        )
        updates.extend(_prepare_retry_observations(link, result, ue, scheduled, progress, slot))
    return updates


def _eligible_ues[PolicyStateT](result: PriorityResult[PolicyStateT] | None) -> set[int]:
    if result is None or result.eligible_ue_info is None:
        return set()
    return set(result.eligible_ue_info.ue_ids.tolist())


def _prepare_retry_observations[PolicyStateT](
    link: LinkState,
    result: PriorityResult[PolicyStateT] | None,
    ue: int,
    scheduled: set[tuple[int, int]],
    progress: SchedulingProgress,
    slot: int,
) -> list[Callable[[], None]]:
    updates = []
    offered = set(link.harq.due_processes[ue].tolist())
    for process in pending_processes(link.harq, ue, slot):
        identity = transmission_identity(link.harq, ue, process)
        reason = None
        if (ue, process) not in scheduled:
            reason = result.harq_deferrals.get(identity) if result is not None else None
            if reason is None:
                reason = "offered_retry_limit" if process not in offered else "not_scheduled"
        due_slot = current_retry_due_slot(link.harq, ue, process)
        assert due_slot is not None
        updates.append(
            partial(
                progress.observe_retry,
                identity,
                slot=slot,
                due_slot=due_slot,
                reason=reason,
            )
        )
    return updates


def _prepare_cell_observations[PolicyStateT](
    cells: Sequence[PriorityResult[PolicyStateT] | None],
    mapping: tuple[int, ...],
    queued: list[int],
    progress: SchedulingProgress,
) -> list[Callable[[], None]]:
    cell_queued = [0] * len(cells)
    for cell, bits in zip(mapping, queued, strict=True):
        cell_queued[cell] += bits
    return [
        partial(
            progress.observe_cell,
            cell=cell,
            queued_bits=cell_queued[cell],
        )
        for cell in range(len(cells))
    ]


def finish_file_scheduling(link: LinkState, *, slot: int) -> None:
    """Read post-reception retry dates without transferring combining tensors.

    Args:
        link: Link after HARQ reception and payload resolution.
        slot: Zero-based DL wall-clock slot that has just completed.

    Returns:
        None. Closes the reporting opportunity and records current retry dates.
    """
    owner = link.traffic.payload_state
    if owner is None:
        return
    harq = link.harq
    occupied = harq.process_occupied.detach().cpu().nonzero().tolist()
    attempts = harq.num_attempts.detach().cpu()
    dates = harq.retransmission_slots.detach().cpu()
    initial = harq.initial_slot.detach().cpu()
    pending = []
    for ue, process in occupied:
        attempt = int(attempts[ue, process])
        due = int(dates[ue, process, attempt - 1]) if attempt > 0 else -1
        pending.append(
            (HarqTransmissionId(ue, process, int(initial[ue, process])), None if due < 0 else due)
        )
    assert isinstance(owner, FilePayloadState)
    owner.scheduling.finish_slot(slot, tuple(pending))


def _queued_wait_reason[PolicyStateT](
    link: LinkState,
    result: PriorityResult[PolicyStateT] | None,
    ue: int,
    *,
    queued: bool,
    new_data: bool,
    eligible: bool,
    selected: bool,
) -> QueueWaitReason | None:
    """Distinguish observed scheduling exclusions without inferring radio conditions."""
    if not queued or new_data:
        return None
    if not eligible:
        return "not_eligible"
    if not selected:
        return "candidate_limit"
    if result is not None and ue in result.unserved_reasons:
        return result.unserved_reasons[ue]
    if int(link.harq.new_process[ue]) < 0:
        return "harq_process_unavailable"
    return "no_accepted_allocation"

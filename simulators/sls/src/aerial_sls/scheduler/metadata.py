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

"""Compact per-slot scheduler decision metadata."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from ..memory import check_host_allocation
from ..shared._transmission_state import _encode_transmission_state
from ..shared._validation import require_int_at_least

if TYPE_CHECKING:
    from ..state import LinkState
    from .model import PriorityResult

__all__ = ["SchedulerDecisionHistory"]

_UNUSED_ALLOCATION_VALUES = {
    "spatial_position": -1,
    "process_id": -1,
    "is_retransmission": False,
    "rank": 0,
    "mcs": -1,
    "tbs": 0,
    "prb_start": -1,
    "prb_length": 0,
}


@dataclass
class SchedulerDecisionHistory:
    """UE-indexed inputs, queue positions, and completed allocations for each slot.

    `eligible`, `priority`, `harq_pending`, and `buffer_bits` describe all
    eligible UEs before trimming; `queue_position` records the selected queue.
    Transmission candidates describe prepared retries and available new data;
    allocation fields describe completed frequency-domain allocations.
    UE IDs are global, while allocation indices are local to each cell.
    All UE rows share the same allocation-axis capacity, including unused
    positions. Dynamic allocation capacity grows when a completed schedule needs
    more positions than reserved, up to the slot-local allocation bound.
    Dynamic allocations retain their absolute PRB extents and original group
    positions; one group can span several fixed scheduler PRBGs.

    Unused entries have field-specific values: process IDs and MCS use ``-1``;
    rank and TBS use zero.

    Attributes:
        max_allocations: Optional positive allocation-capacity bound for growth.
            ``None`` keeps the supplied tensors at their existing width. A bound
            must cover that width and requires both PRB-extent tensors.
    """

    eligible: torch.Tensor
    priority: torch.Tensor
    queue_position: torch.Tensor
    harq_pending: torch.Tensor
    buffer_bits: torch.Tensor
    spatial_position: torch.Tensor
    process_id: torch.Tensor
    is_retransmission: torch.Tensor
    rank: torch.Tensor
    mcs: torch.Tensor
    tbs: torch.Tensor
    prb_start: torch.Tensor | None = None
    prb_length: torch.Tensor | None = None
    max_allocations: int | None = field(default=None, compare=False)
    transmission_state: torch.Tensor | None = None
    """CPU int8 ``(UE, slot)``; see ``results.SchedulerStats.transmission_state``."""

    def __post_init__(self) -> None:
        """Require a usable bound and physical extents when growth is enabled."""
        if self.max_allocations is None:
            return
        require_int_at_least("max_allocations", self.max_allocations, 1)
        if self.max_allocations < self.process_id.shape[1]:
            raise ValueError("max_allocations must cover the existing history capacity")
        if self.prb_start is None or self.prb_length is None:
            raise ValueError("growable history requires both prb_start and prb_length")

    @classmethod
    def allocate(
        cls,
        num_ues: int,
        num_transport_blocks: int,
        num_allocations: int,
        num_slots: int,
        *,
        record_prb_extents: bool = False,
    ) -> SchedulerDecisionHistory:
        """Allocate CPU histories, starting dynamic allocation axes at one entry.

        Args:
            num_ues: Number of globally indexed UEs.
            num_transport_blocks: Number of entries on the transport-block axis.
            num_allocations: Fixed scheduler PRBG count, or the maximum number of
                history allocation positions when ``record_prb_extents`` is enabled.
            num_slots: Number of wall-clock slots retained.
            record_prb_extents: Record physical extents and grow the allocation
                axis as completed schedules require additional group positions.

        Returns:
            CPU histories initialized with values for missing or unused entries.

        Raises:
            ValueError: ``record_prb_extents`` is enabled and ``num_allocations``
                is not a positive, non-boolean integer.
        """
        allocation_capacity = 1 if record_prb_extents else num_allocations
        ue_shape = (num_ues, num_slots)
        allocation_shape = (num_ues, allocation_capacity, num_slots)
        tb_shape = (
            num_ues,
            num_transport_blocks,
            allocation_capacity,
            num_slots,
        )
        return cls(
            eligible=torch.zeros(ue_shape, dtype=torch.bool, device="cpu"),
            priority=torch.full(ue_shape, torch.nan, dtype=torch.float32, device="cpu"),
            queue_position=torch.full(ue_shape, -1, dtype=torch.int32, device="cpu"),
            harq_pending=torch.zeros(ue_shape, dtype=torch.bool, device="cpu"),
            buffer_bits=torch.zeros(ue_shape, dtype=torch.float32, device="cpu"),
            spatial_position=torch.full(
                allocation_shape,
                _UNUSED_ALLOCATION_VALUES["spatial_position"],
                dtype=torch.int32,
                device="cpu",
            ),
            process_id=torch.full(
                allocation_shape,
                _UNUSED_ALLOCATION_VALUES["process_id"],
                dtype=torch.int32,
                device="cpu",
            ),
            is_retransmission=torch.full(
                allocation_shape,
                _UNUSED_ALLOCATION_VALUES["is_retransmission"],
                dtype=torch.bool,
                device="cpu",
            ),
            rank=torch.full(
                tb_shape, _UNUSED_ALLOCATION_VALUES["rank"], dtype=torch.int16, device="cpu"
            ),
            mcs=torch.full(
                tb_shape, _UNUSED_ALLOCATION_VALUES["mcs"], dtype=torch.int16, device="cpu"
            ),
            tbs=torch.full(
                tb_shape, _UNUSED_ALLOCATION_VALUES["tbs"], dtype=torch.float32, device="cpu"
            ),
            prb_start=(
                torch.full(
                    allocation_shape,
                    _UNUSED_ALLOCATION_VALUES["prb_start"],
                    dtype=torch.int32,
                    device="cpu",
                )
                if record_prb_extents
                else None
            ),
            prb_length=(
                torch.full(
                    allocation_shape,
                    _UNUSED_ALLOCATION_VALUES["prb_length"],
                    dtype=torch.int32,
                    device="cpu",
                )
                if record_prb_extents
                else None
            ),
            max_allocations=num_allocations if record_prb_extents else None,
            transmission_state=torch.full(ue_shape, -1, dtype=torch.int8, device="cpu"),
        )

    def _ensure_allocation_capacity(self, required: int, *, slot: int) -> None:
        """Grow allocation histories while preserving indices and values for unused entries."""
        current = self.process_id.shape[1]
        if required <= current:
            return
        if self.max_allocations is None or required > self.max_allocations:
            raise ValueError("completed schedule exceeds scheduler history capacity")
        preferred_positions = min(
            self.max_allocations, max(1 << (required - 1).bit_length(), 2 * current)
        )
        current_bytes = sum(
            getattr(self, name).numel() * getattr(self, name).element_size()
            for name in _UNUSED_ALLOCATION_VALUES
        )
        for allocation_capacity in (preferred_positions, required):
            try:
                check_host_allocation(
                    current_bytes * allocation_capacity // current,
                    context=(
                        f"scheduler decision history at slot {slot} (zero-based), "
                        f"capacity {current} -> {allocation_capacity} "
                        f"(required positions: {required})"
                    ),
                )
            except MemoryError:
                if allocation_capacity == required:
                    raise
            else:
                break
        replacements = {}
        for name, unused_value in _UNUSED_ALLOCATION_VALUES.items():
            previous = getattr(self, name)
            shape = (*previous.shape[:-2], allocation_capacity, previous.shape[-1])
            expanded = torch.full(shape, unused_value, dtype=previous.dtype, device=previous.device)
            expanded[..., :current, :].copy_(previous)
            replacements[name] = expanded
        for name, expanded in replacements.items():
            setattr(self, name, expanded)

    def record_slot[PolicyStateT](
        self,
        slot: int,
        cells: Sequence[PriorityResult[PolicyStateT] | None],
        link: LinkState,
    ) -> None:
        """Record UE selection and completed allocations for one wall-clock slot.

        Mutates the history in place while preserving the completed schedule's
        original allocation indices. Growth retains earlier records and fills new
        positions with the values for unused entries. A rejected growth request
        leaves the prior history unchanged.

        Args:
            slot: Zero-based wall-clock slot index within the retained history.
            cells: Per-cell priority results containing global UE identifiers;
                ``None`` entries skip that cell's UE-selection metadata.
            link: Link state containing the completed schedule and due HARQ
                processes. Completed allocations are recorded for all cells.

        Raises:
            MemoryError: Available host RAM cannot hold the required replacement
                tensors with headroom, even without reserving spare capacity.
            ValueError: The completed schedule exceeds the allocation-capacity
                bound, requires growth when growth is disabled, or prepares more
                than 63 retries for one UE.
        """
        completed_schedule = link.schedule
        served_ues = completed_schedule.served_ues.detach().cpu()
        cell_ids, positions, allocations = (served_ues >= 0).nonzero(as_tuple=True)
        if allocations.numel():
            self._ensure_allocation_capacity(int(allocations.max()) + 1, slot=slot)

        history_device = self.priority.device
        for result in cells:
            if result is None:
                continue

            eligible_ue_info = (
                result.eligible_ue_info if result.eligible_ue_info is not None else result
            )
            eligible_ue_ids = eligible_ue_info.ue_ids.detach().to(
                device=history_device, dtype=torch.long
            )

            self.eligible[eligible_ue_ids, slot] = True
            self.priority[eligible_ue_ids, slot] = eligible_ue_info.priorities.detach().to(
                device=history_device, dtype=torch.float32
            )
            self.harq_pending[eligible_ue_ids, slot] = eligible_ue_info.is_harq.detach().to(
                device=history_device, dtype=torch.bool
            )
            assert eligible_ue_info.buffer_bits is not None
            self.buffer_bits[eligible_ue_ids, slot] = eligible_ue_info.buffer_bits.detach().to(
                device=history_device, dtype=torch.float32
            )

            selected_queue = torch.tensor(
                result.queue_order, dtype=torch.long, device=history_device
            )
            self.queue_position[selected_queue, slot] = torch.arange(
                selected_queue.numel(), dtype=torch.int32, device=history_device
            )

        if self.transmission_state is not None:
            due = (link.harq.due_processes.detach() >= 0).sum(dim=1).to(device=history_device)
            new = (link.harq.new_process.detach() >= 0).to(device=history_device) & (
                self.buffer_bits[:, slot] > 0
            )
            self.transmission_state[:, slot] = _encode_transmission_state(due, new)

        if not allocations.numel():
            return

        scheduled_ue_ids = served_ues[cell_ids, positions, allocations].long()
        if self.prb_start is not None:
            assert completed_schedule.prb_start is not None
            assert completed_schedule.prb_length is not None
            assert self.prb_length is not None
            self.prb_start[scheduled_ue_ids, allocations, slot] = (
                completed_schedule.prb_start.detach().cpu()[cell_ids, allocations].to(torch.int32)
            )
            self.prb_length[scheduled_ue_ids, allocations, slot] = (
                completed_schedule.prb_length.detach().cpu()[cell_ids, allocations].to(torch.int32)
            )
        served_processes = completed_schedule.served_processes.detach().cpu()
        scheduled_processes = served_processes[cell_ids, positions, allocations]
        self.process_id[scheduled_ue_ids, allocations, slot] = scheduled_processes.to(torch.int32)

        due_processes = link.harq.due_processes.detach().cpu()[scheduled_ue_ids]
        self.is_retransmission[scheduled_ue_ids, allocations, slot] = (
            scheduled_processes[:, None] == due_processes
        ).any(dim=1)

        rank = completed_schedule.rank.detach().cpu()
        mcs = completed_schedule.mcs.detach().cpu()
        tbs = completed_schedule.tbs.detach().cpu()
        total_rank = rank.sum(dim=1)
        first_layer = total_rank.cumsum(dim=1) - total_rank
        self.spatial_position[scheduled_ue_ids, allocations, slot] = first_layer[
            cell_ids, positions, allocations
        ].to(torch.int32)
        self.rank[scheduled_ue_ids, :, allocations, slot] = rank[
            cell_ids, :, positions, allocations
        ].to(torch.int16)
        self.mcs[scheduled_ue_ids, :, allocations, slot] = mcs[
            cell_ids, :, positions, allocations
        ].to(torch.int16)
        self.tbs[scheduled_ue_ids, :, allocations, slot] = tbs[
            cell_ids, :, positions, allocations
        ].to(torch.float32)

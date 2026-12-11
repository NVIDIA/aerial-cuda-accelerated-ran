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

"""Canonical per-drop simulation state."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch

from .feedback.state import FeedbackState
from .harq.history import HarqAllocationHistoryStore
from .harq.transmission import HarqTransmissionId
from .shared._validation import require_int_at_least
from .sim_params import SimParams
from .traffic.factory import create_file_state
from .traffic.payload import FilePayloadState, PayloadSchedulingWorkspace
from .traffic.queue import FileQueues

if TYPE_CHECKING:
    from .channel.model import ChannelDrop
    from .harq.outcome import HarqOutcome
    from .traffic.payload import PayloadSelection

__all__ = [
    "EMPTY_SLOT",
    "FrequencyInstance",
    "HarqState",
    "LinkState",
    "ScheduleState",
    "SimulationState",
    "TrafficState",
    "init_link_state",
    "init_sim_state",
    "occupied",
]

#: Sentinel for an unfilled scheduling slot in the dense ``served_ues`` /
#: ``served_proc`` / ``harq_ues`` arrays. Those are dense ``(C, mu, n_alloc)``
#: tensors whose middle (``mu``) axis — the co-scheduled MU-MIMO layer — is
#: *shared* with ``rnk`` / ``mcs`` / ``bf_ue`` / ``tbs``. An allocation may fill
#: fewer than ``mu`` layers, so the unused trailing slots hold ``EMPTY_SLOT``
#: instead of a (0-based) id. The slot's *position* is the layer index; its
#: *value* is which UE / HARQ process occupies it.
EMPTY_SLOT: int = -1

#: Floor for the proportional-fair denominator, and the value it initializes to.
#: A UE served nothing would otherwise divide a metric by zero; the floor bounds
#: the starved case rather than describing a rate any UE achieved.
PF_AVERAGE_FLOOR: float = 1e-3


def occupied(slots: torch.Tensor) -> torch.Tensor:
    """Boolean mask of filled scheduling slots (those not holding ``EMPTY_SLOT``)."""
    return slots != EMPTY_SLOT


@dataclass
class TrafficState:
    """Traffic queues and scheduler-facing views for one link direction.

    Args:
        active_mask: Boolean ``(UE,)`` tensor of active UEs; payload-tracked
            traffic remains active while queued or in-flight data exists.
        file_size_remaining: Real ``(UE,)`` demand tensor in bits; NFB packet
            queues are authoritative when present, and update this view.
        arrival_slot: Integer ``(UE,)`` legacy activity-start slots, one-based
            for NFB traffic, zero for full buffer and -1 when inactive.
            Empty in temporary scheduler workspaces.
        file_queues: Packet queue owner, a temporary payload assignment workspace
            during scheduling, or ``None`` for full-buffer traffic.
    """

    active_mask: torch.Tensor
    """UEs currently holding data, shaped ``(U,)``."""
    file_size_remaining: torch.Tensor
    """Unscheduled payload view in bits for each UE, shaped ``(U,)``."""
    arrival_slot: torch.Tensor
    """Legacy activity-start slots, shaped ``(U,)``; packet records retain original times."""
    file_queues: FilePayloadState | PayloadSchedulingWorkspace | FileQueues | None = None
    """Packet queue owner or temporary scheduling workspace; absent for full buffer."""

    @property
    def payload_state(self) -> FilePayloadState | PayloadSchedulingWorkspace | None:
        """Return payload accounting for the live or staged traffic view.

        Returns:
            The borrowed lifecycle owner or its temporary scheduling workspace;
            ``None`` for full-buffer and legacy queue-only paths.
        """
        return (
            self.file_queues
            if isinstance(self.file_queues, (FilePayloadState, PayloadSchedulingWorkspace))
            else None
        )

    def commit_payload(self, transmission: HarqTransmissionId, selection: PayloadSelection) -> None:
        """Associate finalized payload and refresh the scheduler demand view.

        Args:
            transmission: Canonical identity of the finalized transport block.
            selection: Exact FIFO packet ranges carried by that block.

        Raises:
            RuntimeError: This link does not track transport-block payload.
            ValueError: The identity or selection conflicts with queued payload.
            IndexError: The selected UE is outside the link.
        """
        if self.payload_state is None:
            raise RuntimeError("this link has no packet payload lifecycle")
        self.payload_state.commit(transmission, selection)
        self._refresh_payload_view(transmission.ue_id)

    def prepare_payload_outcomes(self, outcomes: tuple[HarqOutcome, ...]) -> Callable[[], None]:
        """Prepare packet accounting and traffic-view updates for one receive batch.

        Args:
            outcomes: Immutable HARQ outcomes for distinct processes in one slot.

        Returns:
            Callable[[], None]: Commit function updating the payload owner and
            affected UEs' demand and activity tensors. Call it once, immediately
            after preparation, without intervening traffic changes.

        Raises:
            RuntimeError: This link does not track transport-block payload.
            TypeError: Reception was requested on a temporary scheduler workspace.
            KeyError: An outcome refers to an uncommitted transport block.
            ValueError: The batch repeats a process, spans slots, changes a
                committed payload size, or conflicts with a terminal outcome.
        """
        owner = self.payload_state
        if owner is None:
            raise RuntimeError("this link has no packet payload lifecycle")
        if isinstance(owner, PayloadSchedulingWorkspace):
            raise TypeError("HARQ outcomes require the live payload owner")
        commit_payload = owner.prepare_outcomes(outcomes)
        ues = tuple(dict.fromkeys(outcome.transmission.ue_id for outcome in outcomes))

        def commit() -> None:
            commit_payload()
            for ue in ues:
                self._refresh_payload_view(ue)

        return commit

    def _refresh_payload_view(self, ue: int) -> None:
        owner = self.payload_state
        assert owner is not None
        queued = owner.queued_bits(ue)
        self.file_size_remaining[ue] = queued
        active = queued > 0 or owner.in_flight_bits(ue) > 0
        self.active_mask[ue] = active
        if not active and not isinstance(owner, PayloadSchedulingWorkspace):
            self.arrival_slot[ue] = EMPTY_SLOT

    def consume_bits(self, ue: int, capacity_bits: float) -> int:
        """Remove newly scheduled payload and refresh aggregate demand.

        Args:
            ue: Zero-based global UE identifier.
            capacity_bits: Finite nonnegative integer-valued capacity in bits.

        Returns:
            Integer payload bits consumed from FIFO demand, capped at the queued
            total. Consumption does not declare delivery or completion.

        Raises:
            RuntimeError: This link has no initialized packet queues or
                requires a TB identity for payload commit.
            ValueError: Capacity is nonfinite, negative or fractional.
            IndexError: The UE is outside the link.
        """
        if self.payload_state is not None:
            raise RuntimeError("tracked payload must be committed with a TB identity")
        if (
            isinstance(ue, bool)
            or not isinstance(ue, int)
            or not 0 <= ue < self.active_mask.numel()
        ):
            raise IndexError("UE identifier is outside the link")
        if (
            isinstance(capacity_bits, bool)
            or not math.isfinite(capacity_bits)
            or capacity_bits < 0
            or int(capacity_bits) != capacity_bits
        ):
            raise ValueError("capacity_bits must be finite, nonnegative and integer-valued")
        if self.file_queues is None:
            raise RuntimeError("NFB traffic requires initialized packet queues")
        queues = self.file_queues
        assert isinstance(queues, FileQueues)
        consumed = queues.consume(ue, int(capacity_bits))
        self.file_size_remaining[ue] = self.file_queues.queued_bits(ue)
        return consumed


@dataclass
class HarqState:
    """Hybrid automatic repeat request (HARQ) process state for one link."""

    process_occupied: torch.Tensor
    """Occupied HARQ processes, shaped ``(U, P)``."""
    allocation_mask: torch.Tensor
    """Allocation ownership by UE and process, shaped ``(U, P, A)``."""
    num_attempts: torch.Tensor
    """Transmission attempts for each UE process, shaped ``(U, P)``."""
    retransmission_slots: torch.Tensor
    """Zero-based retry slots, shaped ``(U, P, max_retx)``; ``EMPTY_SLOT`` is unassigned.

    Retry dates and ``initial_slot`` use the engine's zero-based slot index.
    For dynamic HARQ, entry ``num_attempts - 1`` is the next retry's due date
    after a NACK and remains unchanged while that retry is deferred.
    When the retry is sent, this entry records its actual transmission slot;
    later entries are provisional and are recomputed from that slot.
    """
    initial_slot: torch.Tensor
    """First zero-based slot, shaped ``(U, P)``; uninitialized entries are ``EMPTY_SLOT``."""
    rank: torch.Tensor
    """Rank retained by each UE process, shaped ``(U, P)``."""
    mcs: torch.Tensor
    """Standard MCS retained by each UE process, shaped ``(U, P)``; idle is -1."""
    coded_tbs: torch.Tensor
    """Transport-block bits including padding, before FEC coding, shaped ``(U, P)``."""
    payload_bits: torch.Tensor
    """Useful payload bits delivered on ACK, shaped ``(U, P)``."""
    sinr_buffer: torch.Tensor
    """Accumulated SINR samples used for combining, indexed by UE and process."""
    sinr_rows: torch.Tensor
    """Valid row count in each process's ``sinr_buffer``, shaped ``(U, P)``."""
    sinr_cols: torch.Tensor
    """Valid column count in each process's ``sinr_buffer``, shaped ``(U, P)``."""
    ack_nack: torch.Tensor
    """Per-codeword receive decisions, shaped ``(U, max_tb_rank, A)``."""
    due_processes: torch.Tensor
    """Processes due for scheduling by UE, padded with ``EMPTY_SLOT``."""
    new_process: torch.Tensor
    """Candidate free process for each UE, or ``EMPTY_SLOT``, shaped ``(U,)``."""
    scheduling_prepared: bool = False
    """Whether HARQ inputs have been prepared for the current scheduling pass."""
    allocation_history: HarqAllocationHistoryStore | None = None
    """Owner of original resource layouts, when allocation history is enabled."""

    @property
    def retransmission_mask(self) -> torch.Tensor:
        """Allocations with an occupied retransmission process, shaped ``(U, A)``."""
        return self.allocation_mask.any(dim=1)

    def process_for_allocation(self, ue: int, allocation: int) -> int | None:
        """Return the active process for one UE allocation, if any."""
        processes = self.allocation_mask[ue, :, allocation].nonzero(as_tuple=True)[0]
        return None if processes.numel() == 0 else int(processes[0])

    def first_free_process(self, ue: int) -> int | None:
        """Return the first free process for a UE, if one is available."""
        processes = (self.process_occupied[ue] == 0).nonzero(as_tuple=True)[0]
        return None if processes.numel() == 0 else int(processes[0])

    def reserve_process(self, ue: int) -> int | None:
        """Reserve and return the first free process for a UE."""
        process = self.first_free_process(ue)
        if process is not None:
            self.process_occupied[ue, process] = True
        return process

    def release_process(self, ue: int, process: int) -> None:
        """Release a process and clear all state owned by it.

        Args:
            ue: Zero-based global UE index.
            process: Zero-based HARQ process index within the UE.

        Returns:
            None. Clears process-owned tensors and releases its allocation history.

        Raises:
            ValueError: Retained allocation history belongs to a different TB generation.
        """
        if self.allocation_history is not None:
            self.allocation_history.release(
                HarqTransmissionId(ue, process, int(self.initial_slot[ue, process]))
            )
        self._clear_processes((ue, process))

    def release_processes(self, processes: list[tuple[int, int]]) -> None:
        """Release completed processes with batched tensor resets when history is absent.

        Args:
            processes: Ordered pairs of zero-based global UE and HARQ process
                indices; duplicate pairs are allowed and an empty list is a no-op.

        Returns:
            None. Clears only process-owned state, preserving tensor shapes,
            dtypes and devices; allocation history is released in input order.

        Raises:
            ValueError: Retained allocation history belongs to a different TB generation.
        """
        if not processes:
            return
        if self.allocation_history is not None:
            for ue, process in processes:
                self.release_process(ue, process)
            return
        indices = torch.tensor(processes, dtype=torch.long, device=self.process_occupied.device)
        ue_indices, process_indices = indices.unbind(1)
        self._clear_processes((ue_indices, process_indices))

    def _clear_processes(
        self, indices: tuple[int, int] | tuple[torch.Tensor, torch.Tensor]
    ) -> None:
        """Clear process-owned tensors using scalar or paired batch indices."""
        for tensor, empty in (
            (self.process_occupied, False),
            (self.allocation_mask, False),
            (self.num_attempts, 0),
            (self.retransmission_slots, EMPTY_SLOT),
            (self.initial_slot, EMPTY_SLOT),
            (self.rank, 0),
            (self.mcs, EMPTY_SLOT),
            (self.coded_tbs, 0),
            (self.payload_bits, 0),
            (self.sinr_buffer, 0),
            (self.sinr_rows, 0),
            (self.sinr_cols, 0),
        ):
            index = tuple(
                value.to(tensor.device) if isinstance(value, torch.Tensor) else value
                for value in indices
            )
            tensor[index] = empty

    def rank_by_allocation(self) -> torch.Tensor:
        """Return stored retransmission ranks as a ``(U, A)`` tensor."""
        ranks = self.rank.unsqueeze(-1) * self.allocation_mask
        return ranks.amax(dim=1)


@dataclass
class ScheduleState:
    """Completed transmissions indexed by cell, spatial position and allocation.

    With ``prb_start`` and ``prb_length``, the allocation axis indexes dynamic
    contiguous ranges; otherwise it indexes the uniform nominal grid.
    """

    served_ues: torch.Tensor
    """UE identifiers by cell, MU layer, and allocation, shaped ``(C, mu, A)``."""
    served_processes: torch.Tensor
    """HARQ process identifiers aligned with ``served_ues``."""
    rank: torch.Tensor
    """Scheduled rank by cell, TB, MU layer, and allocation."""
    mcs: torch.Tensor
    """Standard MCS aligned with ``rank``; unused entries are -1."""
    tbs: torch.Tensor
    """Scheduled transport-block sizes in bits aligned with ``rank``."""
    prb_start: torch.Tensor | None = None
    """Absolute starting PRB by cell and dynamic allocation, when present."""
    prb_length: torch.Tensor | None = None
    """Physical PRB count aligned with ``prb_start``."""
    frequency_instances: list[list[FrequencyInstance]] | None = None
    """Frequency intervals and precoders for each cell's dynamic allocations."""
    payload_bits: torch.Tensor | None = None
    """Unpadded payload bits aligned with ``tbs``, when recorded."""

    def clear_cell(self, cell: int) -> None:
        """Clear one cell's schedule in place."""
        self.served_ues[cell].fill_(EMPTY_SLOT)
        self.served_processes[cell].fill_(EMPTY_SLOT)
        self.rank[cell].zero_()
        self.mcs[cell].fill_(EMPTY_SLOT)
        self.tbs[cell].zero_()
        if self.prb_start is not None:
            assert self.prb_length is not None
            assert self.frequency_instances is not None
            self.prb_start[cell].fill_(EMPTY_SLOT)
            self.prb_length[cell].zero_()
            self.frequency_instances[cell].clear()
        if self.payload_bits is not None:
            self.payload_bits[cell].zero_()


@dataclass(frozen=True)
class FrequencyInstance:
    """One frequency interval's precoder within a completed allocation.

    PRB coordinates are absolute within the scheduled band. Columns follow
    scheduled UE order; PRB rows follow increasing frequency.
    Published precoders and their views are read-only to consumers; the frozen
    record does not prevent in-place tensor mutation or shared storage.

    Args:
        allocation: Index of the parent allocation in the completed cell schedule.
        prb_start: Zero-based first physical PRB of this frequency interval.
        prb_length: Number of physical PRBs in the interval.
        precoder: Complex ``(BS port, layer)`` matrix shared across the interval,
            or ``(prb_length, BS port, layer)`` matrices with one per PRB.

    Raises:
        ValueError: PRB bounds or precoder dimensions violate this contract.
    """

    allocation: int
    prb_start: int
    prb_length: int
    precoder: torch.Tensor

    def __post_init__(self) -> None:
        """Validate interval bounds and the shared or PRB-resolved shape."""
        require_int_at_least("prb_start", self.prb_start, 0)
        require_int_at_least("prb_length", self.prb_length, 1)
        if self.precoder.ndim not in (2, 3):
            raise ValueError("precoder must be a shared 2-D or PRB-resolved 3-D tensor")
        if self.precoder.ndim == 3 and self.precoder.shape[0] != self.prb_length:
            raise ValueError("PRB-resolved precoder length must equal prb_length")


@dataclass
class LinkState:
    """Canonical mutable state for one radio direction."""

    direction: Literal["dl", "ul"]
    """Radio direction owned by this state."""
    traffic: TrafficState
    """Mutable offered-load state."""
    harq: HarqState
    """Mutable HARQ process state."""
    olla_offsets: torch.Tensor
    """Linear OLLA multipliers, shaped ``(U, max_bs_rank)`` for DL or ``(U, mu)`` for UL."""
    schedule: ScheduleState
    """Dense schedule produced for the current slot."""
    tx_precoder: torch.Tensor
    """Direction-specific transmit precoder tensor."""
    pf_average_tbs: torch.Tensor
    """Proportional-fair delivered-TBS average for each UE, shaped ``(U,)``."""
    pf_delivered_window: torch.Tensor | None = None
    """``(U, pf_window_slots)`` delivered TBS per UE per slot, indexed by
    ``slot % pf_window_slots``, or `None` until a windowed policy allocates
    it. Greedy advances ``pf_average_tbs`` at schedule time and leaves this
    unset, so only a run that has a window pays for one."""
    pf_window_last_slot: int = -1
    """Last slot written into the ring, so a gap in downlink slots clears the
    positions it skipped instead of leaving them a wrap stale."""


@dataclass
class SimulationState:
    """State shared by every direction in one channel drop."""

    serving_cell: torch.Tensor
    """Zero-based serving-cell identifier for each UE, shaped ``(U,)``."""
    feedback: FeedbackState
    """Latest reports and occasions for all configured feedback processes."""
    downlink: LinkState | None
    """Downlink state, or ``None`` when downlink is disabled."""
    uplink: LinkState | None
    """Uplink state, or ``None`` when uplink is disabled."""


def _allocation_capacity(p: SimParams, direction: Literal["dl", "ul"]) -> int:
    """Bound slot-local allocation storage independently of retained history.

    Args:
        p: Derived simulation parameters.
        direction: Payload direction whose allocation state is being sized.

    Returns:
        Maximum number of allocation groups retained in one slot.
    """
    if direction == "dl" and p.scheduler.algorithm == "baseline":
        return p.scheduler.max_total_ues if p.harq.mode == "off" else p.max_rbs_scheduled
    return p.num_prbgs


def _create_harq_state(p: SimParams, direction: Literal["dl", "ul"]) -> HarqState:
    """Allocate the common HARQ process layout for one link direction."""
    users = p.num_ues
    processes = p.harq.max_harq_processes
    allocations = _allocation_capacity(p, direction)
    retransmissions = p.harq.max_harq_retransmission
    rows = p.max_rbs_scheduled * 12 if direction == "dl" else p.sched_alloc_size * 12
    columns = p.max_ue_rank * (retransmissions + 1)
    return HarqState(
        process_occupied=torch.zeros(users, processes, dtype=torch.bool, device=p.runtime.device),
        allocation_mask=torch.zeros(
            users, processes, allocations, dtype=torch.bool, device=p.runtime.device
        ),
        num_attempts=torch.zeros(users, processes, dtype=torch.long, device=p.runtime.device),
        retransmission_slots=torch.full(
            (users, processes, retransmissions),
            EMPTY_SLOT,
            dtype=torch.long,
            device=p.runtime.device,
        ),
        initial_slot=torch.full(
            (users, processes), EMPTY_SLOT, dtype=torch.long, device=p.runtime.device
        ),
        rank=torch.zeros(users, processes, dtype=torch.long, device=p.runtime.device),
        mcs=torch.full((users, processes), EMPTY_SLOT, dtype=torch.long, device=p.runtime.device),
        coded_tbs=torch.zeros(
            users, processes, dtype=p.runtime.real_dtype, device=p.runtime.device
        ),
        payload_bits=torch.zeros(
            users, processes, dtype=p.runtime.real_dtype, device=p.runtime.device
        ),
        sinr_buffer=torch.zeros(
            users, processes, rows, columns, dtype=p.runtime.real_dtype, device=p.runtime.device
        ),
        sinr_rows=torch.zeros(users, processes, dtype=torch.long, device=p.runtime.device),
        sinr_cols=torch.zeros(users, processes, dtype=torch.long, device=p.runtime.device),
        ack_nack=torch.zeros(
            users, p.max_tb_rank, allocations, dtype=torch.bool, device=p.runtime.device
        ),
        due_processes=torch.full(
            (users, p.harq.max_harq_proc_per_slot),
            EMPTY_SLOT,
            dtype=torch.long,
            device=p.runtime.device,
        ),
        new_process=torch.full((users,), EMPTY_SLOT, dtype=torch.long, device=p.runtime.device),
        allocation_history=(
            HarqAllocationHistoryStore()
            if direction == "dl" and p.scheduler.algorithm == "baseline" and p.harq.mode != "off"
            else None
        ),
    )


def init_link_state(p: SimParams, direction: Literal["dl", "ul"]) -> LinkState:
    """Allocate traffic, HARQ, and scheduling state for one link direction.

    Args:
        p: Derived simulation parameters defining UE and cell counts, antenna
            dimensions, scheduler capacity, traffic model, and HARQ limits.
        direction: ``"dl"`` for downlink or ``"ul"`` for uplink; selects
            direction-specific precoder dimensions and allocation storage.

    Returns:
        LinkState: Newly allocated state with inactive UEs, empty HARQ
        processes and schedule, unit linear OLLA weights, and PF averages
        initialized to ``PF_AVERAGE_FLOOR``. Tensor UE axes use global UE
        order. Tensors use the device and real/complex dtypes from ``p.runtime``, with
        boolean masks and integer indices. NFB traffic receives empty
        per-UE packet queues; full-buffer traffic has no packet queues.
    """
    u = p.num_ues
    c = p.num_cells
    dynamic = direction == "dl" and p.scheduler.algorithm == "baseline"
    allocations = _allocation_capacity(p, direction)
    mu = p.max_num_ues_mu_mimo
    tb_rank = p.max_tb_rank

    traffic = TrafficState(
        active_mask=torch.zeros(u, dtype=torch.bool, device=p.runtime.device),
        file_size_remaining=torch.zeros(u, dtype=p.runtime.real_dtype, device=p.runtime.device),
        arrival_slot=torch.full((u,), EMPTY_SLOT, dtype=torch.long, device=p.runtime.device),
        file_queues=create_file_state(p, direction),
    )
    harq = _create_harq_state(p, direction)
    olla_width = p.max_bs_rank if direction == "dl" else mu
    olla_offsets = torch.ones(u, olla_width, dtype=p.runtime.real_dtype, device=p.runtime.device)
    schedule_shape = (c, tb_rank, mu, allocations)
    schedule = ScheduleState(
        served_ues=torch.full(
            (c, mu, allocations), EMPTY_SLOT, dtype=torch.long, device=p.runtime.device
        ),
        served_processes=torch.full(
            (c, mu, allocations), EMPTY_SLOT, dtype=torch.long, device=p.runtime.device
        ),
        rank=torch.zeros(schedule_shape, dtype=torch.long, device=p.runtime.device),
        mcs=torch.full(schedule_shape, EMPTY_SLOT, dtype=torch.long, device=p.runtime.device),
        tbs=torch.zeros(schedule_shape, dtype=p.runtime.real_dtype, device=p.runtime.device),
        prb_start=(
            torch.full((c, allocations), EMPTY_SLOT, dtype=torch.long, device=p.runtime.device)
            if dynamic
            else None
        ),
        prb_length=(
            torch.zeros(c, allocations, dtype=torch.long, device=p.runtime.device)
            if dynamic
            else None
        ),
        frequency_instances=[[] for _ in range(c)] if dynamic else None,
        payload_bits=torch.zeros(
            schedule_shape, dtype=p.runtime.real_dtype, device=p.runtime.device
        )
        if dynamic or traffic.payload_state is not None
        else None,
    )
    if direction == "dl":
        precoder_shape = (c, p.num_antenna_ports_report, p.max_bs_rank, p.num_prbgs)
    else:
        precoder_shape = (
            c,
            p.num_rx,
            p.max_ue_rank,
            p.sched_alloc_size,
            mu,
            allocations,
        )
    return LinkState(
        direction=direction,
        traffic=traffic,
        harq=harq,
        olla_offsets=olla_offsets,
        schedule=schedule,
        tx_precoder=torch.zeros(
            precoder_shape, dtype=p.runtime.complex_dtype, device=p.runtime.device
        ),
        pf_average_tbs=torch.full(
            (u,), PF_AVERAGE_FLOOR, dtype=p.runtime.real_dtype, device=p.runtime.device
        ),
    )


def init_sim_state(
    p: SimParams,
    drop: ChannelDrop,
) -> SimulationState:
    """Build canonical state for the configured link directions."""
    direction = p.direction
    return SimulationState(
        serving_cell=drop.serving_cell,
        feedback=FeedbackState(
            occasion_slots={process.source: [] for process in p.feedback_processes}
        ),
        downlink=init_link_state(p, "dl") if direction in {"dl", "both"} else None,
        uplink=init_link_state(p, "ul") if direction in {"ul", "both"} else None,
    )

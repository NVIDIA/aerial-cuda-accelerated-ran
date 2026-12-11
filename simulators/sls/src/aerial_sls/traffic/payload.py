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

"""File payload ownership across transport-block attempts."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from .arrivals import ArrivalSchedule, FileArrival
from .progress import SchedulingProgress
from .queue import FileQueues

if TYPE_CHECKING:
    from ..harq.outcome import HarqOutcome
    from ..harq.transmission import HarqTransmissionId


def _nonnegative_integer(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


@dataclass(frozen=True, slots=True)
class FileRange:
    """A contiguous range of original file payload.

    Args:
        file_id: Nonnegative file identifier within one link's run.
        offset_bits: Nonnegative bit offset from the beginning of the file.
        size_bits: Positive integer length of the range in bits.

    Raises:
        ValueError: An identifier, offset or length is invalid.
    """

    file_id: int
    offset_bits: int
    size_bits: int

    def __post_init__(self) -> None:
        """Validate exact integer bit coordinates."""
        for name in ("file_id", "offset_bits", "size_bits"):
            _nonnegative_integer(getattr(self, name), name)
        if self.size_bits == 0:
            raise ValueError("a file range must contain payload")


@dataclass(frozen=True, slots=True)
class PayloadSelection:
    """An immutable FIFO selection that does not reserve or consume payload.

    Args:
        ue_id: Nonnegative global UE identifier.
        ranges: File ranges in transmission order, excluding padding.

    Raises:
        ValueError: The UE identifier is invalid.
    """

    ue_id: int
    ranges: tuple[FileRange, ...]

    def __post_init__(self) -> None:
        """Detach ranges from the caller's container."""
        _nonnegative_integer(self.ue_id, "ue_id")
        object.__setattr__(self, "ranges", tuple(self.ranges))

    @property
    def payload_bits(self) -> int:
        """Return the total useful payload length.

        Returns:
            Exact integer bits in the selected file ranges, excluding padding.
        """
        return sum(part.size_bits for part in self.ranges)


@dataclass(frozen=True, slots=True)
class PayloadBalance:
    """A detached accounting snapshot for a link or one UE.

    Args:
        arrived_bits: Total integer file payload bits offered so far.
        queued_bits: Bits not yet committed to a transport block.
        in_flight_bits: Bits awaiting an ACK or terminal loss.
        delivered_bits: Bits acknowledged successfully.
        discarded_bits: Bits lost after the final permitted attempt.
    """

    arrived_bits: int
    queued_bits: int
    in_flight_bits: int
    delivered_bits: int
    discarded_bits: int


@dataclass(frozen=True, slots=True)
class FileProgress:
    """A detached snapshot of one file's delivery state.

    Args:
        arrival: Original file identity, arrival time and payload length.
        queued_bits: Integer bits not yet committed to a transport block.
        in_flight_bits: Integer bits awaiting an ACK or terminal loss.
        delivered_bits: Integer bits acknowledged successfully.
        discarded_bits: Integer bits lost after the final permitted attempt.
        completion_slot: Zero-based slot of the ACK completing the entire file,
            or ``None`` while any bits remain unresolved or have been lost.
    """

    arrival: FileArrival
    queued_bits: int
    in_flight_bits: int = 0
    delivered_bits: int = 0
    discarded_bits: int = 0
    completion_slot: int | None = None


@dataclass(frozen=True, slots=True)
class _TransmissionPayload:
    selection: PayloadSelection
    terminal_kind: Literal["ack", "drop"] | None = None


class FilePayloadState:
    """Own FIFO queues and file payload accounting for one link.

    Selection is read-only. Commit binds file ranges to a finalized TB identity;
    only HARQ outcomes can deliver or discard the committed payload.
    Each UE/process pair retains its latest TB association until process reuse;
    per-file accounting remains available after older associations are retired.

    Args:
        num_ues: Positive number of global UE identifiers in the link.

    Raises:
        ValueError: ``num_ues`` is not a positive integer.
    """

    def __init__(self, num_ues: int) -> None:
        """Initialize the sole queue and payload ledger for this link."""
        self._queues = FileQueues(num_ues)
        self.scheduling = SchedulingProgress(num_ues)
        self._files: dict[int, FileProgress] = {}
        self._transmissions: dict[HarqTransmissionId, _TransmissionPayload] = {}
        self._processes: dict[tuple[int, int], HarqTransmissionId] = {}
        self._arrived_bits = [0] * num_ues
        self._delivered_bits = [0] * num_ues
        self._discarded_bits = [0] * num_ues
        self._revision = 0

    def ingest(self, arrivals: ArrivalSchedule, slot: int) -> tuple[int, ...]:
        """Append the files arriving in the next wall-clock slot.

        Args:
            arrivals: Immutable event sequence for this link's run.
            slot: Zero-based slot, starting at zero and advancing consecutively.

        Returns:
            Global UE identifiers receiving files, without repeats.

        Raises:
            ValueError: The slot, a file identifier or a UE identifier is invalid.
        """
        events = arrivals.at_slot(slot)
        if any(event.file_id in self._files for event in events):
            raise ValueError("file identifiers must be unique within the link")
        changed = self._queues.ingest(arrivals, slot)
        for event in events:
            self._files[event.file_id] = FileProgress(event, event.size_bits)
            self._arrived_bits[event.ue_id] += event.size_bits
        self._revision += 1
        return changed

    def queued_bits(self, ue: int) -> int:
        """Read new-data demand without including unresolved transmissions.

        Args:
            ue: Zero-based global UE identifier.

        Returns:
            Exact integer unscheduled payload length in bits.

        Raises:
            IndexError: The UE identifier is outside the link.
        """
        return self._queues.queued_bits(ue)

    def buffer_totals(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Snapshot all queued and unresolved payload without per-UE validation.

        Returns:
            Pair of integer-bit tuples in global UE order: queued payload and
            in-flight payload; retransmissions do not increase either total.
        """
        queued = self._queues.queued_totals()
        in_flight = tuple(
            self._arrived_bits[ue] - bits - self._delivered_bits[ue] - self._discarded_bits[ue]
            for ue, bits in enumerate(queued)
        )
        return queued, in_flight

    def select_payload(self, ue: int, capacity_bits: int) -> PayloadSelection:
        """Read the FIFO prefix that fits a candidate transport block.

        Args:
            ue: Zero-based global UE identifier.
            capacity_bits: Nonnegative integer TB capacity in bits, including
                any space that will remain padding when demand is smaller.

        Returns:
            Detached file ranges totaling at most ``capacity_bits`` bits.
            Discarding this selection has no effect on queues or accounting.

        Raises:
            IndexError: The UE identifier is outside the link.
            ValueError: Capacity is not a nonnegative integer.
        """
        return self._select_payload(ue, capacity_bits)

    def _select_payload(self, ue: int, capacity_bits: int, skip_bits: int = 0) -> PayloadSelection:
        selected = self._queues.select_prefix(ue, capacity_bits, skip_bits=skip_bits)
        return PayloadSelection(
            ue, tuple(FileRange(event.file_id, offset, size) for event, offset, size in selected)
        )

    def in_flight_bits(self, ue: int) -> int:
        """Read unresolved payload without scanning past file records.

        Args:
            ue: Zero-based global UE identifier.

        Returns:
            Exact integer bits awaiting an ACK or terminal loss.

        Raises:
            IndexError: The UE identifier is outside the link.
        """
        queued = self._queues.queued_bits(ue)
        return self._arrived_bits[ue] - queued - self._delivered_bits[ue] - self._discarded_bits[ue]

    def pending_files(self, ue: int) -> tuple[tuple[FileArrival, int], ...]:
        """Read the files with unscheduled payload in FIFO order.

        Args:
            ue: Zero-based global UE identifier.

        Returns:
            Detached tuples of original arrival records and queued integer bits.

        Raises:
            IndexError: The UE identifier is outside the link.
        """
        return self._queues.pending_files(ue)

    def commit(self, transmission: HarqTransmissionId, selection: PayloadSelection) -> None:
        """Bind a finalized TB to its file ranges and dequeue them once.

        Successful process reuse retires the previous TB association.

        Args:
            transmission: Canonical UE, process and initial-slot identity,
                obtained after final scheduling and before reception.
            selection: FIFO selection for the final useful payload size.
                Retransmissions retain this selection without dequeuing again.

        Raises:
            IndexError: The UE identifier is outside the link.
            ValueError: The identity is invalid, the process still carries
                another TB, or the selection no longer matches the FIFO.
                Repeating a commit with changed file ranges is also rejected.
        """
        workspace = PayloadSchedulingWorkspace(self)
        workspace.commit(transmission, selection)
        workspace.prepare_commit()()

    def payload_for(self, transmission: HarqTransmissionId) -> PayloadSelection:
        """Read a TB's payload association until its HARQ process is reused.

        Args:
            transmission: Canonical identity of a committed TB.

        Returns:
            Immutable original file ranges, unchanged across retransmissions
            and retained after the terminal outcome until process reuse.

        Raises:
            KeyError: The identity is unknown or was retired by process reuse.
        """
        return self._transmissions[transmission].selection

    def resolve(self, outcome: HarqOutcome) -> None:
        """Apply one HARQ outcome without consuming new queued payload.

        After an ACK or terminal drop, only the same terminal kind may be
        reported again until process reuse; retries and conflicting decisions
        are rejected. Outcomes for retired TB identities are also rejected.

        Args:
            outcome: HARQ result carrying the original TB identity, reception
                slot and useful payload size. A retry retains in-flight bits;
                an ACK delivers them; a terminal drop discards them.

        Raises:
            KeyError: The outcome's identity is unknown or retired.
            ValueError: The payload size differs from the committed selection,
                or the result contradicts an already recorded terminal outcome.
        """
        self.prepare_outcomes((outcome,))()

    def prepare_outcomes(self, outcomes: tuple[HarqOutcome, ...]) -> Callable[[], None]:
        """Prepare a complete reception batch without changing packet accounting.

        Args:
            outcomes: Immutable HARQ results for distinct processes in one slot,
                retaining each TB's original identity and useful payload size.

        Returns:
            Callable[[], None]: Commit function applying the prepared packet and
            TB records without further validation. Call it once, immediately
            after preparation, without intervening changes to this ledger.
            Temporary storage covers only records touched by this batch.

        Raises:
            KeyError: An outcome refers to an unknown or retired TB identity.
            ValueError: Processes repeat, slots differ, payload sizes change,
                or an outcome conflicts with a recorded terminal decision.
        """
        files: dict[int, FileProgress] = {}
        transmissions: dict[HarqTransmissionId, _TransmissionPayload] = {}
        processes = set()
        for outcome in outcomes:
            identity = outcome.transmission
            key = identity.ue_id, identity.process_id
            if key in processes:
                raise ValueError("a payload outcome batch must contain distinct processes")
            processes.add(key)
            if outcome.slot != outcomes[0].slot:
                raise ValueError("a payload outcome batch must belong to one slot")
            self._prepare_outcome(outcome, files, transmissions)

        commit_reporting = self.scheduling.prepare_outcomes(
            tuple(
                outcome
                for outcome in outcomes
                if self._transmissions[outcome.transmission].terminal_kind is None
            )
        )
        totals = {}
        for identity, binding in transmissions.items():
            ue = identity.ue_id
            delivered, discarded = totals.get(
                ue, (self._delivered_bits[ue], self._discarded_bits[ue])
            )
            bits = binding.selection.payload_bits
            totals[ue] = (
                delivered + (bits if binding.terminal_kind == "ack" else 0),
                discarded + (bits if binding.terminal_kind == "drop" else 0),
            )

        def commit() -> None:
            commit_reporting()
            self._files.update(files)
            self._transmissions.update(transmissions)
            for ue, (delivered, discarded) in totals.items():
                self._delivered_bits[ue] = delivered
                self._discarded_bits[ue] = discarded
            if transmissions:
                self._revision += 1

        return commit

    def _prepare_outcome(
        self,
        outcome: HarqOutcome,
        files: dict[int, FileProgress],
        transmissions: dict[HarqTransmissionId, _TransmissionPayload],
    ) -> None:
        """Accumulate validated replacements, including TBs sharing one packet."""
        binding = self._transmissions[outcome.transmission]
        if isinstance(outcome.payload_bits, bool) or outcome.payload_bits != (
            binding.selection.payload_bits
        ):
            raise ValueError("a HARQ outcome must retain the committed payload size")
        if binding.terminal_kind is not None:
            if outcome.kind != binding.terminal_kind:
                raise ValueError("conflicting terminal outcomes for one TB")
            return
        if outcome.kind == "retry":
            return

        for part in binding.selection.ranges:
            progress = files.get(part.file_id, self._files[part.file_id])
            delivered = progress.delivered_bits + (part.size_bits if outcome.kind == "ack" else 0)
            discarded = progress.discarded_bits + (part.size_bits if outcome.kind == "drop" else 0)
            files[part.file_id] = replace(
                progress,
                in_flight_bits=progress.in_flight_bits - part.size_bits,
                delivered_bits=delivered,
                discarded_bits=discarded,
                completion_slot=(outcome.slot if delivered == progress.arrival.size_bits else None),
            )
        transmissions[outcome.transmission] = replace(binding, terminal_kind=outcome.kind)

    def file_progress(self, file_id: int) -> FileProgress:
        """Read one file's original arrival and current delivery accounting.

        Args:
            file_id: Identifier of an ingested file.

        Returns:
            Immutable snapshot; later state transitions do not alter it.

        Raises:
            KeyError: The file has not arrived.
        """
        return self._files[file_id]

    def file_snapshots(self) -> tuple[FileProgress, ...]:
        """Read delivery accounting for all files that have arrived.

        Returns:
            Immutable file snapshots in ingestion order; subsequent queue or
            HARQ updates do not alter the records or their integer bit totals.
        """
        return tuple(self._files.values())

    def balance(self, ue: int | None = None) -> PayloadBalance:
        """Summarize the disjoint payload states in exact integer bits.

        Per-UE queries take constant work; whole-link queries sum per-UE totals.
        Neither query traverses packet or transport-block history.

        Args:
            ue: Global UE identifier, or ``None`` to include the entire link.

        Returns:
            Detached totals satisfying arrived = queued + in flight + delivered
            + discarded, excluding padding and repeated transmission attempts.

        Raises:
            IndexError: The requested UE identifier is outside the link.
        """
        if ue is None:
            arrived = sum(self._arrived_bits)
            queued = sum(self._queues.queued_bits(i) for i in range(len(self._arrived_bits)))
            delivered = sum(self._delivered_bits)
            discarded = sum(self._discarded_bits)
        else:
            queued = self._queues.queued_bits(ue)
            arrived = self._arrived_bits[ue]
            delivered = self._delivered_bits[ue]
            discarded = self._discarded_bits[ue]
        return PayloadBalance(
            arrived_bits=arrived,
            queued_bits=queued,
            in_flight_bits=arrived - queued - delivered - discarded,
            delivered_bits=delivered,
            discarded_bits=discarded,
        )


class PayloadSchedulingWorkspace:
    """Stage one slot's payload assignments while borrowing the live ledger.

    Args:
        owner: Authoritative payload state, which must remain unchanged until
            the workspace is committed or discarded. Only new assignments and
            per-UE consumed-bit counts are stored in the workspace.
    """

    def __init__(self, owner: FilePayloadState) -> None:
        """Start an empty assignment set without traversing queues or history."""
        self._owner = owner
        self._revision = owner._revision
        self._closed = False
        self._consumed: dict[int, int] = {}
        self._transmissions: dict[HarqTransmissionId, _TransmissionPayload] = {}
        self._processes: dict[tuple[int, int], HarqTransmissionId] = {}

    def queued_bits(self, ue: int) -> int:
        """Read queued demand after this workspace's proposed assignments.

        Args:
            ue: Zero-based global UE identifier.

        Returns:
            Exact integer payload bits still available to new transport blocks.

        Raises:
            IndexError: The UE identifier is outside the link.
            RuntimeError: The workspace was committed or its owner changed.
        """
        self._check_current()
        return self._owner.queued_bits(ue) - self._consumed.get(ue, 0)

    def in_flight_bits(self, ue: int) -> int:
        """Read unresolved payload including this slot's proposed assignments.

        Args:
            ue: Zero-based global UE identifier.

        Returns:
            Exact integer payload bits in retained or newly proposed TBs.

        Raises:
            IndexError: The UE identifier is outside the link.
            RuntimeError: The workspace was committed or its owner changed.
        """
        self._check_current()
        return self._owner.in_flight_bits(ue) + self._consumed.get(ue, 0)

    def select_payload(self, ue: int, capacity_bits: int) -> PayloadSelection:
        """Read the next unassigned FIFO range without modifying the owner.

        Args:
            ue: Zero-based global UE identifier.
            capacity_bits: Nonnegative integer TB capacity in bits.

        Returns:
            Immutable packet ranges, excluding earlier workspace assignments
            and padding when capacity exceeds remaining demand.

        Raises:
            IndexError: The UE identifier is outside the link.
            ValueError: Capacity is not a nonnegative integer.
            RuntimeError: The workspace was committed or its owner changed.
        """
        self._check_current()
        return self._owner._select_payload(ue, capacity_bits, self._consumed.get(ue, 0))

    def payload_for(self, transmission: HarqTransmissionId) -> PayloadSelection:
        """Read a proposed or retained TB association by its exact identity.

        Args:
            transmission: Canonical UE, process and initial-slot identity.

        Returns:
            Immutable original packet ranges, shared without copying history.

        Raises:
            KeyError: The identity is unknown or retired by committed or staged
                process reuse.
            RuntimeError: The workspace was committed or its owner changed.
        """
        self._check_current()
        binding = self._binding(transmission)
        if binding is None:
            raise KeyError(transmission)
        return binding.selection

    def commit(self, transmission: HarqTransmissionId, selection: PayloadSelection) -> None:
        """Record a finalized TB assignment locally without consuming live queues.

        A reused process hides its previous association in this workspace;
        the owner retains that association until the workspace is published.

        Args:
            transmission: Canonical UE, process and initial-slot identity.
            selection: Immutable FIFO selection for the finalized payload size;
                retries must retain their original selection.

        Returns:
            None. Updates only this workspace's assignments and queued-bit view.

        Raises:
            IndexError: The UE identifier is outside the link.
            ValueError: Identity, process reuse or payload selection is invalid.
            RuntimeError: The workspace was committed or its owner changed.
        """
        self._check_current()
        for name in ("ue_id", "process_id", "initial_slot"):
            _nonnegative_integer(getattr(transmission, name), name)
        if transmission.ue_id != selection.ue_id:
            raise ValueError("the TB and payload selection must identify the same UE")
        existing = self._binding(transmission)
        if existing is not None:
            if existing.selection != selection:
                raise ValueError("a committed TB must retain its original file ranges")
            return
        key = transmission.ue_id, transmission.process_id
        previous = self._processes.get(key, self._owner._processes.get(key))
        if previous is not None:
            binding = self._binding(previous)
            assert binding is not None
            if binding.terminal_kind is None:
                raise ValueError("the HARQ process already carries unresolved payload")
            if transmission.initial_slot <= previous.initial_slot:
                raise ValueError("a reused process requires a later initial slot")
        if selection != self.select_payload(selection.ue_id, selection.payload_bits):
            raise ValueError("the payload selection no longer matches the FIFO")
        if any(
            self._owner._files[part.file_id].arrival.available_slot > transmission.initial_slot
            for part in selection.ranges
        ):
            raise ValueError("a TB cannot precede its file arrivals' availability")
        self._transmissions[transmission] = _TransmissionPayload(selection)
        self._processes[key] = transmission
        self._consumed[selection.ue_id] = (
            self._consumed.get(selection.ue_id, 0) + selection.payload_bits
        )

    def prepare_commit(self) -> Callable[[], None]:
        """Validate freshness and prepare updates to only the affected records.

        Returns:
            Callable[[], None]: Commit function consuming the selected queue
            prefixes, retiring replaced TB associations and retaining the new
            associations in the original owner.
            Call once, immediately after preparation; discard on scheduling or
            transfer failure. No full-history traversal or copy is performed.

        Raises:
            RuntimeError: The workspace was committed or its owner changed.
        """
        self._check_current()
        owner = self._owner
        retired = tuple(
            previous
            for key in self._processes
            if (previous := owner._processes.get(key)) is not None
        )
        files = {}
        for binding in self._transmissions.values():
            for part in binding.selection.ranges:
                progress = files.get(part.file_id, owner._files[part.file_id])
                files[part.file_id] = replace(
                    progress,
                    queued_bits=progress.queued_bits - part.size_bits,
                    in_flight_bits=progress.in_flight_bits + part.size_bits,
                )

        def apply() -> None:
            for ue, bits in self._consumed.items():
                owner._queues.consume(ue, bits)
            owner._files.update(files)
            for identity in retired:
                del owner._transmissions[identity]
            owner._transmissions.update(self._transmissions)
            owner._processes.update(self._processes)
            for identity, binding in self._transmissions.items():
                owner.scheduling.register(
                    identity,
                    tuple((part.file_id, part.size_bits) for part in binding.selection.ranges),
                )
            if self._transmissions:
                owner._revision += 1
            self._closed = True

        return apply

    def _binding(self, identity: HarqTransmissionId) -> _TransmissionPayload | None:
        proposed = self._processes.get((identity.ue_id, identity.process_id))
        if proposed is not None and proposed != identity:
            return None
        return self._transmissions.get(identity) or self._owner._transmissions.get(identity)

    def _check_current(self) -> None:
        if self._closed or self._owner._revision != self._revision:
            raise RuntimeError("payload scheduling workspace is closed or its owner changed")

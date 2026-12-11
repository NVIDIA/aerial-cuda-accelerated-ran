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

"""Per-UE FIFO storage for unscheduled packet payload."""

from __future__ import annotations

from collections import deque

from .arrivals import ArrivalSchedule, FileArrival


class FileQueues:
    """Own packet queues and exact queued-payload totals for one link.

    Args:
        num_ues: Positive number of global UE identifiers in the link.

    Raises:
        ValueError: ``num_ues`` is not a positive integer.
    """

    def __init__(self, num_ues: int) -> None:
        """Initialize empty FIFOs and exact integer totals."""
        if isinstance(num_ues, bool) or not isinstance(num_ues, int) or num_ues < 1:
            raise ValueError("num_ues must be a positive integer")
        self._queues: list[deque[tuple[FileArrival, int]]] = [deque() for _ in range(num_ues)]
        self._bits = [0] * num_ues
        self._last_slot = -1

    def __deepcopy__(self, memo: dict[int, object]) -> FileQueues:
        """Copy mutable queue state while sharing immutable arrival records.

        Args:
            memo: Copy registry preserving aliases within the containing state.

        Returns:
            Independent FIFO containers, payload totals and ingestion cursor.
        """
        cloned = object.__new__(type(self))
        memo[id(self)] = cloned
        cloned._queues = [deque(queue) for queue in self._queues]
        cloned._bits = self._bits.copy()
        cloned._last_slot = self._last_slot
        return cloned

    def ingest(self, arrivals: ArrivalSchedule, slot: int) -> tuple[int, ...]:
        """Append all arrivals in the next wall-clock slot.

        Args:
            arrivals: Immutable packet-arrival schedule for this link's run.
            slot: Zero-based wall-clock slot, starting at zero and advancing
                by one on each call, including slots with no arrivals.

        Returns:
            Global UE identifiers whose queues received packets, without repeats.

        Raises:
            ValueError: A slot is skipped or repeated, or an event refers to
                a UE outside this link.
        """
        if slot != self._last_slot + 1:
            raise ValueError("packet arrivals must be ingested once in consecutive slots")
        events = arrivals.at_slot(slot)
        if any(event.ue_id >= len(self._queues) for event in events):
            raise ValueError("arrival UE identifier is outside the link")
        for event in events:
            self._queues[event.ue_id].append((event, event.size_bits))
            self._bits[event.ue_id] += event.size_bits
        self._last_slot = slot
        return tuple(dict.fromkeys(event.ue_id for event in events))

    def queued_bits(self, ue: int) -> int:
        """Read the exact unscheduled payload for one UE.

        Args:
            ue: Zero-based global UE identifier.

        Returns:
            Nonnegative integer payload length in bits, excluding padding.

        Raises:
            IndexError: The UE identifier is outside the link.
        """
        self._validate_ue(ue)
        return self._bits[ue]

    def queued_totals(self) -> tuple[int, ...]:
        """Snapshot queued payload for every UE.

        Returns:
            Integer payload bits in global UE order, excluding padding.
        """
        return tuple(self._bits)

    def pending_files(self, ue: int) -> tuple[tuple[FileArrival, int], ...]:
        """Read a detached view of a UE's FIFO.

        Args:
            ue: Zero-based global UE identifier.

        Returns:
            Tuples of original arrival records and remaining unscheduled bits,
            ordered oldest first. Consuming a prefix preserves the packet record.

        Raises:
            IndexError: The UE identifier is outside the link.
        """
        self._validate_ue(ue)
        return tuple(self._queues[ue])

    def select_prefix(
        self, ue: int, capacity_bits: int, *, skip_bits: int = 0
    ) -> tuple[tuple[FileArrival, int, int], ...]:
        """Identify queued packet bits that fit a transport block without removing them.

        Args:
            ue: Zero-based global UE identifier.
            capacity_bits: Nonnegative integer payload capacity in bits.
            skip_bits: Integer queued bits already assigned earlier in the same
                scheduling operation, between zero and the queued total.

        Returns:
            Tuples of immutable arrival record, bit offset within that packet,
            and selected bit count, in FIFO order; the queues remain unchanged.
            Traversal stops when the requested capacity is reached.

        Raises:
            IndexError: The UE identifier is outside the link.
            ValueError: Capacity or skip is invalid, or skip exceeds the queue.
        """
        self._validate_ue(ue)
        for name, value in (("capacity_bits", capacity_bits), ("skip_bits", skip_bits)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if skip_bits > self._bits[ue]:
            raise ValueError("skip_bits exceeds the queued payload")
        remaining = min(capacity_bits, self._bits[ue] - skip_bits)
        if not remaining:
            return ()
        selected = []
        for event, queued in self._queues[ue]:
            if skip_bits >= queued:
                skip_bits -= queued
                continue
            size = min(remaining, queued - skip_bits)
            selected.append((event, event.size_bits - queued + skip_bits, size))
            remaining -= size
            if not remaining:
                break
            skip_bits = 0
        return tuple(selected)

    def consume(self, ue: int, capacity_bits: int) -> int:
        """Remove FIFO payload for a finalized new-data transmission.

        Args:
            ue: Zero-based global UE identifier.
            capacity_bits: Nonnegative integer transmission capacity in bits.

        Returns:
            Integer payload bits removed, capped by the UE's queued demand.
            This operation does not declare delivery or packet completion.

        Raises:
            IndexError: The UE identifier is outside the link.
            ValueError: Capacity is not a nonnegative integer.
        """
        self._validate_ue(ue)
        if (
            isinstance(capacity_bits, bool)
            or not isinstance(capacity_bits, int)
            or capacity_bits < 0
        ):
            raise ValueError("capacity_bits must be a nonnegative integer")
        consumed = min(capacity_bits, self._bits[ue])
        remaining = consumed
        queue = self._queues[ue]
        while remaining:
            event, bits = queue.popleft()
            take = min(remaining, bits)
            if take < bits:
                queue.appendleft((event, bits - take))
            remaining -= take
        self._bits[ue] -= consumed
        return consumed

    def _validate_ue(self, ue: int) -> None:
        if isinstance(ue, bool) or not isinstance(ue, int) or not 0 <= ue < len(self._queues):
            raise IndexError("UE identifier is outside the link")

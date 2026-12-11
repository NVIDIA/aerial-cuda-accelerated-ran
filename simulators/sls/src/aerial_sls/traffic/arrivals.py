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

"""Immutable packet arrivals indexed by zero-based wall-clock slot."""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field


def arrival_slots(arrival_time: float, slot_duration: float) -> tuple[int, int]:
    """Locate a packet's physical arrival and first scheduling opportunity.

    Args:
        arrival_time: Finite nonnegative time in seconds from run start.
        slot_duration: Finite positive slot duration in seconds.

    Returns:
        Pair of zero-based slots: the slot containing the arrival and the
        first slot whose start is at or after the arrival time.

    Raises:
        ValueError: Either time is outside its permitted range.
    """
    if not math.isfinite(arrival_time) or arrival_time < 0:
        raise ValueError("arrival_time must be finite and nonnegative")
    if not math.isfinite(slot_duration) or slot_duration <= 0:
        raise ValueError("slot_duration must be finite and positive")
    slot = math.floor(arrival_time / slot_duration)
    # Compare actual edges because division may round across a slot boundary.
    if arrival_time < slot * slot_duration:
        slot -= 1
    elif arrival_time >= (slot + 1) * slot_duration:
        slot += 1
    return slot, slot if arrival_time == slot * slot_duration else slot + 1


@dataclass(frozen=True)
class FileArrival:
    """One packet offered to a UE.

    Args:
        file_id: Nonnegative packet identifier, unique within one link's run.
        ue_id: Nonnegative global UE identifier.
        arrival_time: Original arrival time in seconds from the start of the run.
        slot: Zero-based wall-clock slot containing the arrival.
        size_bits: Positive integer payload length in bits.
        available_slot: Zero-based first slot whose start is at or after arrival.

    Raises:
        ValueError: An identifier, time, slot or payload length is invalid.
    """

    file_id: int
    ue_id: int
    arrival_time: float
    slot: int
    size_bits: int
    available_slot: int = field(kw_only=True)

    def __post_init__(self) -> None:
        """Validate packet identity, time and payload units."""
        for name in ("file_id", "ue_id", "slot", "size_bits", "available_slot"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.size_bits == 0:
            raise ValueError("size_bits must be positive")
        if not math.isfinite(self.arrival_time) or self.arrival_time < 0:
            raise ValueError("arrival_time must be finite and nonnegative")
        if self.available_slot not in (self.slot, self.slot + 1):
            raise ValueError("available_slot must be the arrival slot or the following slot")


@dataclass(frozen=True)
class ArrivalSchedule:
    """A lossless packet-arrival schedule for one simulation run.

    Args:
        events: Packets ordered by arrival time, with consecutive ``file_id``
            values starting at zero and nondecreasing availability slots.
        num_slots: Positive number of wall-clock slots in the run.

    Raises:
        ValueError: Events are unordered, have inconsistent identifiers, or
            fall outside the run, or ``num_slots`` is invalid.
    """

    events: tuple[FileArrival, ...]
    num_slots: int
    _slots: tuple[int, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Validate ordering and build the sparse slot index."""
        if (
            isinstance(self.num_slots, bool)
            or not isinstance(self.num_slots, int)
            or self.num_slots < 1
        ):
            raise ValueError("num_slots must be a positive integer")
        events = tuple(self.events)
        previous = (-1, -1.0)
        for file_id, event in enumerate(events):
            current = (event.available_slot, event.arrival_time)
            if (
                event.file_id != file_id
                or current[0] < previous[0]
                or current[1] < previous[1]
                or event.available_slot >= self.num_slots
            ):
                raise ValueError(
                    "arrival events must be ordered, consecutively identified and in range"
                )
            previous = current
        object.__setattr__(self, "events", events)
        object.__setattr__(self, "_slots", tuple(event.available_slot for event in events))

    def at_slot(self, slot: int) -> tuple[FileArrival, ...]:
        """Return every packet becoming available in one wall-clock slot.

        Args:
            slot: Zero-based slot within this run.

        Returns:
            Immutable tuple of packet records in arrival order; empty when none arrive.

        Raises:
            ValueError: The slot is outside the run.
        """
        if isinstance(slot, bool) or not isinstance(slot, int) or not 0 <= slot < self.num_slots:
            raise ValueError("arrival slot is outside the run")
        return self.events[bisect_left(self._slots, slot) : bisect_right(self._slots, slot)]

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

"""Packets enter the FIFO at their first eligible slot boundary."""

from __future__ import annotations

import pytest

from aerial_sls.harq.transmission import HarqTransmissionId
from aerial_sls.traffic import assign_arrivals
from aerial_sls.traffic.arrivals import ArrivalSchedule, FileArrival, arrival_slots
from aerial_sls.traffic.payload import FilePayloadState


def test_fractional_arrival_waits_without_losing_physical_time_or_fifo_order() -> None:
    arrivals = assign_arrivals(
        [[0.0006, 0.0006, 0.0009]],
        num_slots=4,
        slot_duration=0.0005,
        size_bits=40,
    )
    state = FilePayloadState(1)
    for slot in (0, 1):
        state.ingest(arrivals, slot)
        assert state.queued_bits(0) == 0
    state.ingest(arrivals, 2)
    assert state.queued_bits(0) == 120
    assert [event.file_id for event, _ in state.pending_files(0)] == [0, 1, 2]
    assert arrivals.events[0].arrival_time == 0.0006
    assert (arrivals.events[0].slot, arrivals.events[0].available_slot) == (1, 2)
    selection = state.select_payload(0, 60)
    with pytest.raises(ValueError, match="availability"):
        state.commit(HarqTransmissionId(0, 0, 1), selection)
    assert state.queued_bits(0) == 120
    state.commit(HarqTransmissionId(0, 0, 2), selection)
    assert state.queued_bits(0) == 60


def test_generated_final_slot_arrivals_are_excluded_but_boundary_is_available() -> None:
    arrivals = assign_arrivals(
        [[0.001, 0.0011, 0.0015]],
        num_slots=3,
        slot_duration=0.0005,
        size_bits=8,
    )
    assert len(arrivals.events) == 1
    assert arrivals.at_slot(2)[0].arrival_time == 0.001


@pytest.mark.parametrize("available", [-1, True, 1.5, 3])
def test_invalid_availability_is_rejected(available: int | bool | float) -> None:
    with pytest.raises(ValueError, match="available_slot"):
        FileArrival(0, 0, 0.0006, 1, 8, available_slot=available)  # ty: ignore[invalid-argument-type]  # Exercise invalid input validation.


def test_schedule_rejects_files_unavailable_within_its_run() -> None:
    with pytest.raises(ValueError, match="in range"):
        ArrivalSchedule((FileArrival(0, 0, 0.0006, 1, 8, available_slot=2),), 2)


@pytest.mark.parametrize("time,duration", [(-1, 1), (float("inf"), 1), (0, 0)])
def test_slot_conversion_rejects_invalid_times(time: int | float, duration: int) -> None:
    with pytest.raises(ValueError):
        arrival_slots(time, duration)

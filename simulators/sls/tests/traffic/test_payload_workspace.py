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

"""Slot-local assignments preserve FIFO ownership without copying packet history."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator
from copy import deepcopy

import pytest

from aerial_sls.harq.outcome import HarqOutcome
from aerial_sls.harq.transmission import HarqTransmissionId
from aerial_sls.traffic.arrivals import ArrivalSchedule, FileArrival
from aerial_sls.traffic.payload import FilePayloadState, FileRange, PayloadSchedulingWorkspace


def _owner() -> tuple[FilePayloadState, ArrivalSchedule, HarqTransmissionId]:
    owner = FilePayloadState(2)
    arrivals = ArrivalSchedule(
        (
            FileArrival(0, 0, 0, 0, 10, available_slot=0),
            FileArrival(1, 0, 0, 0, 7, available_slot=0),
            FileArrival(2, 1, 0, 0, 9, available_slot=0),
        ),
        3,
    )
    owner.ingest(arrivals, 0)
    resolved = HarqTransmissionId(0, 0, 0)
    owner.commit(resolved, owner.select_payload(0, 3))
    owner.resolve(HarqOutcome(resolved, "ack", 0, 3))
    retained = HarqTransmissionId(0, 1, 0)
    owner.commit(retained, owner.select_payload(0, 2))
    return owner, arrivals, retained


def test_workspace_packs_and_segments_packets_without_replacing_the_owner() -> None:
    owner, _, retained = _owner()
    reference = deepcopy(owner)
    before = owner.balance()
    old = HarqTransmissionId(0, 0, 0)
    old_payload = owner.payload_for(old)
    workspace = PayloadSchedulingWorkspace(owner)
    original = owner.payload_for(retained)
    assert workspace.payload_for(retained) is original
    workspace.commit(retained, original)
    assignments = []
    for identity, capacity in (
        (HarqTransmissionId(0, 0, 1), 6),
        (HarqTransmissionId(0, 2, 1), 20),
        (HarqTransmissionId(1, 0, 1), 4),
    ):
        selected = workspace.select_payload(identity.ue_id, capacity)
        workspace.commit(identity, selected)
        workspace.commit(identity, selected)
        assignments.append((identity, selected))
        reference.commit(identity, selected)
    assert assignments[0][1].ranges == (FileRange(0, 5, 5), FileRange(1, 0, 1))
    assert assignments[1][1].ranges == (FileRange(1, 1, 6),)
    assert workspace.queued_bits(0) == 0
    assert workspace.queued_bits(1) == 5
    assert owner.balance() == before
    assert owner.payload_for(old) is old_payload
    with pytest.raises(KeyError):
        workspace.payload_for(old)
    with pytest.raises(ValueError):
        workspace.commit(old, old_payload)
    with pytest.raises(KeyError):
        owner.payload_for(assignments[0][0])
    publish = workspace.prepare_commit()
    assert owner.balance() == before
    assert owner.payload_for(old) is old_payload
    publish()
    with pytest.raises(KeyError):
        owner.payload_for(old)
    assert owner.balance() == reference.balance()
    for file_id in range(3):
        assert owner.file_progress(file_id) == reference.file_progress(file_id)
    for ue in range(2):
        assert owner.in_flight_bits(ue) == reference.in_flight_bits(ue)
        assert owner.pending_files(ue) == reference.pending_files(ue)
    for identity, selected in assignments:
        assert owner.payload_for(identity) == selected
    assert owner.payload_for(retained) is original
    assert set(owner._transmissions) == {retained, *(identity for identity, _ in assignments)}
    with pytest.raises(RuntimeError, match="closed"):
        workspace.prepare_commit()


@pytest.mark.parametrize("change", ["arrival", "commit", "outcome"])
def test_owner_changes_invalidate_pending_workspace_assignments(change: str) -> None:
    owner, arrivals, retained = _owner()
    workspace = PayloadSchedulingWorkspace(owner)
    proposed = HarqTransmissionId(0, 2, 1)
    workspace.commit(proposed, workspace.select_payload(0, 4))
    if change == "arrival":
        owner.ingest(arrivals, 1)
    elif change == "commit":
        owner.commit(HarqTransmissionId(0, 3, 1), owner.select_payload(0, 1))
    else:
        owner.resolve(HarqOutcome(retained, "ack", 1, 2))
    before = owner.balance()
    with pytest.raises(RuntimeError, match="owner changed"):
        workspace.prepare_commit()
    assert owner.balance() == before
    with pytest.raises(KeyError):
        owner.payload_for(proposed)


@pytest.mark.parametrize("queued_packets", [10, 10000])
def test_payload_selection_and_commit_read_only_the_needed_fifo_prefix(queued_packets: int) -> None:
    class CountingQueue(deque):
        visited = 0

        def __iter__(self) -> Iterator[int]:
            for entry in super().__iter__():
                self.visited += 1
                yield entry

    owner = FilePayloadState(1)
    owner.ingest(
        ArrivalSchedule(
            tuple(FileArrival(i, 0, 0, 0, 8, available_slot=0) for i in range(queued_packets)), 1
        ),
        0,
    )
    queue = CountingQueue(owner._queues._queues[0])
    owner._queues._queues[0] = queue
    assert owner.select_payload(0, 0).ranges == ()
    selected = owner.select_payload(0, 3)
    assert selected.ranges == (FileRange(0, 0, 3),)
    assert queue.visited == 1
    owner.commit(HarqTransmissionId(0, 0, 0), selected)
    assert queue.visited == 2
    assert owner.queued_bits(0) == queued_packets * 8 - 3

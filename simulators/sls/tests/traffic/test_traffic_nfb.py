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

"""FIFO backlog survives overlapping packets and partial scheduling."""

from __future__ import annotations

from copy import deepcopy
from functools import partial

import pytest
import torch

from _sim_params import sim_params
from aerial_sls.harq.transmission import HarqTransmissionId
from aerial_sls.sim_params import SimParams
from aerial_sls.state import TrafficState, init_link_state
from aerial_sls.traffic import (
    ArrivalSchedule,
    FileArrival,
    FileQueues,
    assign_arrivals,
    detect_active_ues,
)
from aerial_sls.traffic.payload import FilePayloadState


def _fixture(
    times: list[list[float]], size_bits: int = 64
) -> tuple[SimParams, TrafficState, ArrivalSchedule]:
    p = sim_params(
        num_tiers=0,
        num_ues_cell=2,
        num_slots=4,
        traffic_model=1,
        build_codebook=False,
        build_phy=False,
    )
    traffic = init_link_state(p, "dl").traffic
    arrivals = assign_arrivals(
        times,
        num_slots=p.num_slots,
        slot_duration=p.slot_duration,
        size_bits=size_bits,
    )
    return p, traffic, arrivals


def _commit(traffic: TrafficState, capacity: int, *, process: int = 0, slot: int = 0) -> float:
    assert traffic.payload_state is not None
    selected = traffic.payload_state.select_payload(0, capacity)
    traffic.commit_payload(HarqTransmissionId(0, process, slot), selected)
    return selected.payload_bits


def test_same_ue_arrival_keeps_previous_packet_identity_and_remaining_bytes() -> None:
    p, traffic, arrivals = _fixture([[]])
    arrivals = assign_arrivals(
        [[0.0, p.slot_duration]],
        num_slots=p.num_slots,
        slot_duration=p.slot_duration,
        size_bits=64,
    )
    detect_active_ues(traffic, p, 0, arrivals)
    first = arrivals.events[0]
    assert _commit(traffic, 24) == 24
    detect_active_ues(traffic, p, 1, arrivals)
    assert isinstance(traffic.file_queues, FilePayloadState)
    assert traffic.file_queues.pending_files(0) == ((first, 40), (arrivals.events[1], 64))
    assert traffic.file_queues.queued_bits(0) == 104
    assert traffic.file_size_remaining[0] == 104
    assert traffic.active_mask[0]
    assert traffic.arrival_slot[0] == 1
    assert _commit(traffic, 48, process=1, slot=1) == 48
    assert traffic.file_queues.pending_files(0) == ((arrivals.events[1], 56),)
    assert _commit(traffic, 1000, process=2, slot=1) == 56
    assert traffic.file_size_remaining[0] == 0
    assert traffic.file_queues.pending_files(0) == ()
    assert traffic.active_mask[0]
    assert traffic.payload_state is not None
    assert traffic.payload_state.in_flight_bits(0) == 128
    assert first.arrival_time == 0.0


def test_all_ues_in_a_colliding_slot_are_activated_once() -> None:
    p, traffic, arrivals = _fixture([[0.0, 0.0], [0.0, 0.0], [0.0], [0.0], [0.0], [0.0]])
    covariance = detect_active_ues(traffic, p, 0, arrivals)
    assert traffic.active_mask.all()
    assert traffic.file_size_remaining.tolist() == [128, 128, 64, 64, 64, 64]
    assert traffic.file_queues is not None
    assert sum(traffic.file_queues.queued_bits(ue) for ue in range(p.num_ues)) == 8 * 64
    assert covariance is not None
    assert covariance.shape == (p.num_ues,)
    assert (covariance == 0).all()
    before = traffic.file_size_remaining.clone()
    with pytest.raises(ValueError, match="unique"):
        detect_active_ues(traffic, p, 0, arrivals)
    assert torch.equal(before, traffic.file_size_remaining)
    detect_active_ues(traffic, p, 1, arrivals)
    assert torch.equal(before, traffic.file_size_remaining)


def test_fifo_preserves_exact_large_payload_totals() -> None:
    p, traffic, arrivals = _fixture([[0.0]], size_bits=2**30 + 7)
    detect_active_ues(traffic, p, 0, arrivals)
    _commit(traffic, 8)
    assert traffic.file_queues is not None
    assert traffic.file_queues.queued_bits(0) == 2**30 - 1


def test_separate_links_do_not_share_queue_state() -> None:
    p, traffic, arrivals = _fixture([[0.0]])
    other = init_link_state(p, "dl").traffic
    detect_active_ues(traffic, p, 0, arrivals)
    detect_active_ues(other, p, 0, arrivals)
    _commit(traffic, 16)
    assert traffic.file_queues is not None
    assert traffic.file_queues.queued_bits(0) == 48
    assert other.file_queues is not None
    assert other.file_queues.queued_bits(0) == 64


def test_deepcopy_isolates_consumption_and_ingestion_without_copying_arrivals() -> None:
    first = FileArrival(0, 0, 0.0, 0, 64, available_slot=0)
    second = FileArrival(1, 0, 0.1, 1, 32, available_slot=1)
    arrivals = ArrivalSchedule((first, second), 2)
    original = FileQueues(2)
    original.ingest(arrivals, 0)
    original.consume(0, 16)
    cloned, alias = deepcopy([original, original])
    assert cloned is alias
    assert cloned.pending_files(0)[0][0] is first

    cloned.consume(0, 8)
    cloned.ingest(arrivals, 1)
    assert cloned.pending_files(0) == ((first, 40), (second, 32))
    assert cloned.queued_bits(0) == 72
    assert original.pending_files(0) == ((first, 48),)
    assert original.queued_bits(0) == 48
    original.ingest(arrivals, 1)
    assert original.queued_bits(0) == 80
    assert cloned.queued_bits(0) == 72


@pytest.mark.parametrize("operation", ["ingest", "consume"])
def test_missing_packet_queues_are_rejected_without_changing_demand(operation: str) -> None:
    p, traffic, arrivals = _fixture([[0.0]])
    traffic.file_queues = None
    traffic.file_size_remaining[0] = 64
    call = (
        partial(detect_active_ues, traffic, p, 0, arrivals)
        if operation == "ingest"
        else partial(traffic.consume_bits, 0, 128)
    )
    with pytest.raises(RuntimeError, match="initialized packet queues"):
        call()
    assert traffic.file_queues is None
    assert traffic.file_size_remaining[0] == 64
    assert not traffic.active_mask.any()


def test_queue_ingestion_rejects_skips_and_out_of_range_ues_without_mutation() -> None:
    p, _, arrivals = _fixture([[0.0], [0.0]])
    queues = FileQueues(1)
    with pytest.raises(ValueError, match="consecutive"):
        queues.ingest(arrivals, 1)
    with pytest.raises(ValueError, match="outside"):
        queues.ingest(arrivals, 0)
    assert queues.queued_bits(0) == 0
    empty = assign_arrivals([[]], num_slots=p.num_slots, slot_duration=p.slot_duration, size_bits=8)
    assert queues.ingest(empty, 0) == ()


def test_full_buffer_dispatch_preserves_infinite_demand() -> None:
    p, traffic, _ = _fixture([[]])
    p.traffic_model = 0
    traffic.file_queues = None
    assert detect_active_ues(traffic, p, 0, None) is None
    assert traffic.active_mask.all()
    assert torch.isinf(traffic.file_size_remaining).all()
    assert (traffic.arrival_slot == 0).all()

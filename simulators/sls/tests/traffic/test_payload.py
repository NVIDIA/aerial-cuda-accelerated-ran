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

"""File-bit conservation across queued, in-flight, delivered and discarded states."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import fields, replace
from itertools import combinations
from typing import Literal

import pytest
import torch

from _sim_params import sim_params
from aerial_sls.harq import harq_model_from_params
from aerial_sls.harq.outcome import HarqOutcome
from aerial_sls.harq.protocol import HarqModel, HarqStepInput
from aerial_sls.harq.transmission import HarqTransmissionId, record_transmission
from aerial_sls.state import HarqState, init_link_state
from aerial_sls.traffic.arrivals import ArrivalSchedule, FileArrival
from aerial_sls.traffic.payload import (
    FilePayloadState,
    FileRange,
    PayloadBalance,
    PayloadSelection,
)


def _bits(file_id: int, start: int, stop: int) -> set[tuple[int, int]]:
    return {(file_id, offset) for offset in range(start, stop)}


def _partition(events: tuple[FileArrival, ...]) -> dict[str, set[tuple[int, int]]]:
    return {
        "queued": set().union(*(_bits(event.file_id, 0, event.size_bits) for event in events)),
        "in_flight": set(),
        "delivered": set(),
        "discarded": set(),
    }


def _move(
    partition: dict[str, set[tuple[int, int]]],
    source: str,
    destination: str,
    bits: set[tuple[int, int]],
) -> None:
    assert bits <= partition[source]
    assert not bits & partition[destination]
    partition[source] -= bits
    partition[destination] |= bits


def _check(
    state: FilePayloadState,
    events: tuple[FileArrival, ...],
    partition: dict[str, set[tuple[int, int]]],
) -> None:
    offered = set().union(*(_bits(event.file_id, 0, event.size_bits) for event in events))
    assert set.union(*partition.values()) == offered
    assert all(not left & right for left, right in combinations(partition.values(), 2))
    balance = state.balance()
    assert balance.arrived_bits == len(offered)
    for name, bits in partition.items():
        assert getattr(balance, f"{name}_bits") == len(bits)
    for event in events:
        progress = state.file_progress(event.file_id)
        assert progress.arrival == event
        file_bits = _bits(event.file_id, 0, event.size_bits)
        for name, bits in partition.items():
            assert getattr(progress, f"{name}_bits") == len(bits & file_bits)
    for ue in {event.ue_id for event in events}:
        ids = {event.file_id for event in events if event.ue_id == ue}
        balance = state.balance(ue)
        for name, bits in partition.items():
            assert getattr(balance, f"{name}_bits") == sum(file in ids for file, _ in bits)
        assert state.queued_bits(ue) == balance.queued_bits
        assert state.in_flight_bits(ue) == balance.in_flight_bits


def _transition(
    state: FilePayloadState,
    events: tuple[FileArrival, ...],
    partition: dict[str, set[tuple[int, int]]],
    source: str,
    destination: str,
    bits: set[tuple[int, int]],
) -> None:
    _move(partition, source, destination, bits)
    _check(state, events, partition)


@pytest.mark.parametrize("num_ues", [0, -1, True, 1.5, "2", None])
def test_payload_state_rejects_invalid_ue_counts(num_ues: int | bool | float | str | None) -> None:
    with pytest.raises(ValueError, match="^num_ues must be a positive integer$"):
        FilePayloadState(num_ues)  # ty: ignore[invalid-argument-type]  # Exercise invalid input validation.


def test_segmentation_packing_out_of_order_ack_and_process_reuse() -> None:
    events = (
        FileArrival(0, 0, 0.0, 0, 8, available_slot=0),
        FileArrival(1, 0, 0.0, 0, 6, available_slot=0),
        FileArrival(2, 0, 0.001, 1, 4, available_slot=1),
        FileArrival(3, 1, 0.001, 1, 5, available_slot=1),
    )
    arrivals = ArrivalSchedule(events, num_slots=8)
    state = FilePayloadState(2)
    state.ingest(arrivals, 0)
    partition = _partition(events[:2])
    _check(state, events[:2], partition)

    first = state.select_payload(0, 5)
    assert first == PayloadSelection(0, (FileRange(0, 0, 5),))

    early = HarqTransmissionId(0, 0, 0)
    state.commit(early, first)
    _transition(state, events[:2], partition, "queued", "in_flight", _bits(0, 0, 5))

    later = HarqTransmissionId(0, 1, 0)
    packed = state.select_payload(0, 6)
    assert packed == PayloadSelection(0, (FileRange(0, 5, 3), FileRange(1, 0, 3)))
    state.commit(later, packed)
    second_bits = _bits(0, 5, 8) | _bits(1, 0, 3)
    _transition(state, events[:2], partition, "queued", "in_flight", second_bits)
    assert state.file_progress(0).completion_slot is None

    state.ingest(arrivals, 1)
    partition["queued"] |= _bits(2, 0, 4) | _bits(3, 0, 5)
    _check(state, events, partition)
    ack = HarqOutcome(later, "ack", 1, 6)
    state.resolve(ack)
    _transition(state, events, partition, "in_flight", "delivered", second_bits)
    assert state.file_progress(0).completion_slot is None

    state.resolve(HarqOutcome(early, "retry", 2, 5))
    assert state.payload_for(early) == first
    _check(state, events, partition)
    reused = HarqTransmissionId(0, 1, 2)
    final = state.select_payload(0, 20)
    assert final == PayloadSelection(0, (FileRange(1, 3, 3), FileRange(2, 0, 4)))
    assert final.payload_bits == 7
    state.commit(reused, final)
    final_bits = _bits(1, 3, 6) | _bits(2, 0, 4)
    _transition(state, events, partition, "queued", "in_flight", final_bits)
    with pytest.raises(KeyError):
        state.resolve(ack)
    _check(state, events, partition)
    state.resolve(HarqOutcome(reused, "retry", 3, 7))
    _check(state, events, partition)
    assert state.file_progress(1).completion_slot is None
    assert state.file_progress(2).completion_slot is None

    state.resolve(HarqOutcome(early, "ack", 4, 5))
    _transition(state, events, partition, "in_flight", "delivered", _bits(0, 0, 5))
    assert state.file_progress(0).completion_slot == 4
    state.resolve(HarqOutcome(reused, "ack", 5, 7))
    _transition(state, events, partition, "in_flight", "delivered", final_bits)
    assert state.file_progress(1).completion_slot == 5
    assert state.file_progress(2).completion_slot == 5

    assert state.file_progress(3).completion_slot is None


def test_terminal_loss_never_requeues_or_completes_a_partly_lost_file() -> None:
    events = (
        FileArrival(0, 0, 0.0, 0, 5, available_slot=0),
        FileArrival(1, 0, 0.0, 0, 3, available_slot=0),
    )
    state = FilePayloadState(1)
    state.ingest(ArrivalSchedule(events, num_slots=6), 0)
    partition = _partition(events)
    lost = HarqTransmissionId(0, 0, 0)
    state.commit(lost, state.select_payload(0, 2))
    _transition(state, events, partition, "queued", "in_flight", _bits(0, 0, 2))
    state.resolve(HarqOutcome(lost, "retry", 1, 2))
    _check(state, events, partition)
    drop = HarqOutcome(lost, "drop", 2, 2)
    state.resolve(drop)
    _transition(state, events, partition, "in_flight", "discarded", _bits(0, 0, 2))
    state.resolve(drop)
    _check(state, events, partition)
    with pytest.raises(ValueError, match="conflicting terminal"):
        state.resolve(HarqOutcome(lost, "ack", 2, 2))

    rest = HarqTransmissionId(0, 0, 3)
    selected = state.select_payload(0, 20)
    assert selected == PayloadSelection(0, (FileRange(0, 2, 3), FileRange(1, 0, 3)))
    state.commit(rest, selected)
    remaining = _bits(0, 2, 5) | _bits(1, 0, 3)
    _transition(state, events, partition, "queued", "in_flight", remaining)
    state.resolve(HarqOutcome(rest, "ack", 4, 6))
    _transition(state, events, partition, "in_flight", "delivered", remaining)
    assert state.file_progress(0).completion_slot is None
    assert state.file_progress(1).completion_slot == 4
    with pytest.raises(KeyError):
        state.resolve(HarqOutcome(lost, "ack", 5, 2))
    _check(state, events, partition)


def test_invalid_commit_or_outcome_leaves_existing_payload_unchanged() -> None:
    events = (FileArrival(0, 0, 0.0, 0, 8, available_slot=0),)
    state = FilePayloadState(2)
    state.ingest(ArrivalSchedule(events, num_slots=3), 0)
    initial = state.balance()
    stale = state.select_payload(0, 5)
    assert state.select_payload(0, 20).payload_bits == 8
    assert state.balance() == initial
    identity = HarqTransmissionId(0, 0, 0)
    original = state.select_payload(0, 2)
    state.commit(identity, original)
    partition = _partition(events)
    _transition(state, events, partition, "queued", "in_flight", _bits(0, 0, 2))
    state.commit(identity, original)
    _check(state, events, partition)

    actions = (
        (ValueError, lambda: state.commit(HarqTransmissionId(0, 1, 0), stale)),
        (ValueError, lambda: state.commit(identity, stale)),
        (ValueError, lambda: state.commit(HarqTransmissionId(0, 0, 1), state.select_payload(0, 2))),
        (ValueError, lambda: state.commit(HarqTransmissionId(1, 0, 0), original)),
        (ValueError, lambda: state.resolve(HarqOutcome(identity, "ack", 1, 3))),
        (KeyError, lambda: state.resolve(HarqOutcome(HarqTransmissionId(0, 1, 0), "ack", 1, 2))),
    )
    for error, action in actions:
        with pytest.raises(error):
            action()
        _check(state, events, partition)
        assert state.payload_for(identity) == original


@pytest.mark.parametrize("cycles", [1, 1000])
def test_tb_associations_are_bounded_by_used_processes(cycles: int) -> None:
    state = FilePayloadState(2)
    state.ingest(
        ArrivalSchedule(
            (
                FileArrival(0, 0, 0, 0, cycles + 3, available_slot=0),
                FileArrival(1, 1, 0, 0, 2 * cycles, available_slot=0),
            ),
            cycles,
        ),
        0,
    )
    pending = HarqTransmissionId(0, 1, 0)
    retained = state.select_payload(0, 3)
    state.commit(pending, retained)
    latest = {(0, 1): pending}
    delivered, discarded = [0, 0], [0, 0]
    for slot in range(cycles):
        for ue, process in ((0, 0), (1, 0), (1, 1)):
            identity = HarqTransmissionId(ue, process, slot)
            selected = state.select_payload(ue, 1)
            state.commit(identity, selected)
            kind = "ack" if (slot + ue + process) % 2 == 0 else "drop"
            outcome = HarqOutcome(identity, kind, slot, 1)
            state.resolve(outcome)
            state.resolve(outcome)
            state.commit(identity, selected)
            assert state.payload_for(identity) == selected
            (delivered if kind == "ack" else discarded)[ue] += 1
            latest[ue, process] = identity
            assert set(state._transmissions) == set(latest.values())
            assert state._processes == latest
        assert state.payload_for(pending) is retained
    for ue, size, in_flight in ((0, cycles + 3, 3), (1, 2 * cycles, 0)):
        assert state.balance(ue) == PayloadBalance(size, 0, in_flight, delivered[ue], discarded[ue])
        progress = state.file_progress(ue)
        assert progress.in_flight_bits == in_flight
        assert progress.delivered_bits == delivered[ue]
        assert progress.discarded_bits == discarded[ue]


@pytest.mark.parametrize("stale_kind", ["ack", "drop", "retry"])
def test_retired_identity_rejects_the_whole_outcome_batch(
    stale_kind: Literal["ack", "retry", "drop"],
) -> None:
    state = FilePayloadState(1)
    state.ingest(ArrivalSchedule((FileArrival(0, 0, 0, 0, 10, available_slot=0),), 4), 0)
    old = HarqTransmissionId(0, 0, 0)
    selection = state.select_payload(0, 2)
    state.commit(old, selection)
    state.resolve(HarqOutcome(old, "ack", 0, 2))
    current = HarqTransmissionId(0, 0, 1)
    before = state.balance()
    with pytest.raises(ValueError, match="FIFO"):
        state.commit(current, selection)
    assert state.payload_for(old) is selection
    assert state.balance() == before
    state.commit(current, state.select_payload(0, 2))
    other = HarqTransmissionId(0, 1, 1)
    state.commit(other, state.select_payload(0, 2))
    before, progress = state.balance(), state.file_progress(0)
    with pytest.raises(ValueError):
        state.commit(old, selection)
    with pytest.raises(KeyError):
        state.payload_for(old)
    with pytest.raises(KeyError):
        state.prepare_outcomes(
            (HarqOutcome(other, "ack", 2, 2), HarqOutcome(old, stale_kind, 2, 2))
        )
    assert state.balance() == before
    assert state.file_progress(0) == progress
    assert set(state._transmissions) == {current, other}
    state.resolve(HarqOutcome(other, "ack", 2, 2))
    state.resolve(HarqOutcome(current, "ack", 2, 2))
    with pytest.raises(ValueError, match="later initial slot"):
        state.commit(old, selection)
    assert state.balance().delivered_bits == 6


@pytest.mark.parametrize("file_count", [1, 10000])
def test_balance_uses_exact_per_ue_totals_without_reading_history(
    monkeypatch: pytest.MonkeyPatch, file_count: int
) -> None:
    large = 2**60 + 3
    events = (
        FileArrival(0, 0, 0, 0, large, available_slot=0),
        *(FileArrival(i, 1, 0, 0, 7, available_slot=0) for i in range(1, file_count + 1)),
    )
    state = FilePayloadState(3)
    state.ingest(ArrivalSchedule(events, 2), 0)
    outcomes = []
    for ue, process, size, kind in (
        (0, 0, large - 3, "ack"),
        (1, 0, 3, "ack"),
        (1, 1, 2, "drop"),
        (1, 2, 1, "retry"),
    ):
        identity = HarqTransmissionId(ue, process, 0)
        state.commit(identity, state.select_payload(ue, size))
        outcomes.append(HarqOutcome(identity, kind, 1, size))
    before = [state.balance(ue) for ue in range(3)]
    publish = state.prepare_outcomes(tuple(outcomes))
    assert [state.balance(ue) for ue in range(3)] == before
    publish()
    state.prepare_outcomes(tuple(outcomes))()

    monkeypatch.setattr(state, "_files", object())
    monkeypatch.setattr(state, "_transmissions", object())
    assert state.balance(0) == PayloadBalance(large, 3, 0, large - 3, 0)
    assert state.balance(1) == PayloadBalance(7 * file_count, 7 * file_count - 6, 1, 3, 2)
    assert state.balance(2) == PayloadBalance(0, 0, 0, 0, 0)
    assert state.balance() == PayloadBalance(
        large + 7 * file_count, 7 * file_count - 3, 1, large, 2
    )
    with pytest.raises(IndexError):
        state.balance(3)


def test_rejected_arrival_batch_preserves_totals_and_accepts_a_corrected_batch() -> None:
    events = (
        FileArrival(0, 0, 0, 0, 5, available_slot=0),
        FileArrival(1, 0, 0.001, 1, 7, available_slot=1),
        FileArrival(2, 2, 0.001, 1, 11, available_slot=1),
    )
    arrivals = ArrivalSchedule(events, 2)
    state = FilePayloadState(2)
    state.ingest(arrivals, 0)
    before = [state.balance(ue) for ue in (None, 0, 1)]
    with pytest.raises(ValueError, match="UE identifier"):
        state.ingest(arrivals, 1)
    assert [state.balance(ue) for ue in (None, 0, 1)] == before
    with pytest.raises(KeyError):
        state.file_progress(1)
    corrected = replace(arrivals, events=(*events[:2], replace(events[2], ue_id=1)))
    state.ingest(corrected, 1)
    assert state.balance(0) == PayloadBalance(12, 12, 0, 0, 0)
    assert state.balance(1) == PayloadBalance(11, 11, 0, 0, 0)


@pytest.mark.parametrize("mode", ["off", "chase", "ir"])
def test_harq_step_delivers_file_payload_through_the_prepared_batch(mode: str) -> None:
    params = sim_params(num_tiers=0, num_ues_cell=1, build_codebook=False, build_phy=False)
    harq = init_link_state(params, "dl").harq
    model = harq_model_from_params(replace(params.harq, mode=mode))
    state = FilePayloadState(1)
    events = (FileArrival(0, 0, 0.0, 0, 5, available_slot=0),)
    state.ingest(ArrivalSchedule(events, num_slots=1), 0)
    record_transmission(harq, 0, 0, slot=0, rank=1, mcs=8, coded_tbs=128.0, payload_bits=5.0)
    state.commit(HarqTransmissionId(0, 0, 0), state.select_payload(0, 128))
    inputs = HarqStepInput(
        uu=0,
        cp=0,
        is_harq=0,
        n_attempts=0,
        sinr_f=torch.ones((12, 1), dtype=torch.float32),
        slot=0,
        payload_bits=5.0,
        prb_inds=[0],
        ri_harq=1,
        mcs_ue=8,
        coded_tbs=128.0,
    )

    delivered = model.step(
        harq, [inputs], retx_delay=4, max_retrans=4, prepare_outcomes=state.prepare_outcomes
    )

    assert delivered == [5.0]
    assert not bool(harq.process_occupied[0, 0])
    partition = _partition(events)
    _transition(state, events, partition, "queued", "delivered", _bits(0, 0, 5))
    assert state.file_progress(0).completion_slot == 0


def _reception_batch(
    mode: str, invalid: str | None = None
) -> tuple[HarqState, HarqModel, FilePayloadState, list[HarqStepInput]]:
    params = sim_params(num_tiers=0, num_ues_cell=1, build_codebook=False, build_phy=False)
    harq = init_link_state(params, "dl").harq
    model = harq_model_from_params(replace(params.harq, mode=mode))
    payload = FilePayloadState(1)
    payload.ingest(
        ArrivalSchedule((FileArrival(0, 0, 0.0, 0, 200, available_slot=0),), num_slots=3), 0
    )
    inputs = []
    for process in (0, 1):
        record_transmission(
            harq, 0, process, slot=0, rank=1, mcs=8, coded_tbs=128.0, payload_bits=100.0
        )
        identity = HarqTransmissionId(0, process, 0)
        if not (process == 1 and invalid == "missing"):
            size = 99 if process == 1 and invalid == "payload" else 100
            payload.commit(identity, payload.select_payload(0, size))
        inputs.append(HarqStepInput(0, process, 0, 0, torch.ones(12, 1), 2, 100, [0], 1, 8, 128))
    if invalid == "conflict":
        payload.resolve(HarqOutcome(HarqTransmissionId(0, 1, 0), "ack", 1, 100))
        inputs[1] = replace(inputs[1], is_harq=1, n_attempts=4)
    elif invalid == "duplicate":
        inputs[1] = inputs[0]
    return harq, model, payload, inputs


def _assert_same_harq(actual: HarqState, expected: HarqState) -> None:
    for field in fields(actual):
        value = getattr(actual, field.name)
        other = getattr(expected, field.name)
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(value, other, rtol=0, atol=0)
        else:
            assert value == other


@pytest.mark.parametrize("mode", ["chase", "ir"])
@pytest.mark.parametrize("terminal_kind", ["ack", "drop"])
def test_retry_after_terminal_outcome_rejects_the_whole_reception_batch(
    mode: str, terminal_kind: Literal["ack", "drop"]
) -> None:
    harq, model, payload, inputs = _reception_batch(mode)
    terminal = HarqOutcome(HarqTransmissionId(0, 1, 0), terminal_kind, 1, 100)
    payload.resolve(terminal)
    before_harq = deepcopy(harq)
    before_balance = payload.balance()
    before_packet = payload.file_progress(0)
    payload.resolve(terminal)

    with pytest.raises(ValueError, match="conflicting terminal"):
        payload.resolve(HarqOutcome(terminal.transmission, "retry", 2, 100))

    inputs[1] = replace(inputs[1], is_harq=1)
    with pytest.raises(ValueError, match="conflicting terminal"):
        model.step(
            harq, inputs, retx_delay=4, max_retrans=4, prepare_outcomes=payload.prepare_outcomes
        )

    _assert_same_harq(harq, before_harq)
    assert payload.balance() == before_balance
    assert payload.file_progress(0) == before_packet
    payload.resolve(HarqOutcome(HarqTransmissionId(0, 0, 0), "ack", 2, 100))
    assert payload.balance().delivered_bits == before_balance.delivered_bits + 100


@pytest.mark.parametrize("mode", ["off", "chase", "ir"])
@pytest.mark.parametrize("invalid", ["missing", "payload", "conflict", "duplicate"])
@pytest.mark.parametrize("first_nack", [False, True])
def test_rejected_payload_batch_preserves_harq_and_all_packet_records(
    mode: str, invalid: str, first_nack: bool
) -> None:
    harq, model, payload, inputs = _reception_batch(mode, invalid)
    inputs[0] = replace(inputs[0], is_harq=int(first_nack))
    before_harq = deepcopy(harq)
    before_balance = payload.balance()
    before_packet = payload.file_progress(0)

    with pytest.raises((ValueError, KeyError)):
        model.step(
            harq, inputs, retx_delay=4, max_retrans=4, prepare_outcomes=payload.prepare_outcomes
        )

    _assert_same_harq(harq, before_harq)
    assert payload.balance() == before_balance
    assert payload.file_progress(0) == before_packet
    payload.resolve(HarqOutcome(HarqTransmissionId(0, 0, 0), "ack", 2, 100))
    assert payload.balance().delivered_bits == before_balance.delivered_bits + 100


@pytest.mark.parametrize("mode", ["off", "chase", "ir"])
@pytest.mark.parametrize("second_nack", [False, True])
def test_prepared_batch_matches_harq_and_combines_updates_to_one_packet(
    mode: str, second_nack: bool
) -> None:
    harq, model, payload, inputs = _reception_batch(mode)
    inputs[1] = replace(inputs[1], is_harq=int(second_nack))
    expected = deepcopy(harq)
    expected_delivery = model.step(expected, inputs, retx_delay=4, max_retrans=4)

    delivered = model.step(
        harq, inputs, retx_delay=4, max_retrans=4, prepare_outcomes=payload.prepare_outcomes
    )

    assert delivered == expected_delivery
    _assert_same_harq(harq, expected)
    packet = payload.file_progress(0)
    assert packet.delivered_bits == sum(delivered)
    assert packet.discarded_bits == (100 if second_nack and mode == "off" else 0)
    assert packet.in_flight_bits == (100 if second_nack and mode != "off" else 0)
    assert packet.completion_slot == (None if second_nack else 2)


@pytest.mark.parametrize("mode", ["chase", "ir"])
@pytest.mark.parametrize("invalid", ["sinr", "allocation", "timing"])
def test_invalid_retry_preparation_preserves_payload_and_harq(mode: str, invalid: str) -> None:
    harq, model, payload, inputs = _reception_batch(mode)
    inputs[1] = replace(inputs[1], is_harq=1)
    kwargs = {}
    if invalid == "sinr":
        inputs[1].sinr_f = torch.ones(harq.sinr_buffer.shape[-2] + 1, 1)
    elif invalid == "allocation":
        inputs[1].prb_inds = [harq.allocation_mask.shape[-1]]
    else:
        kwargs["pattern"] = ("U",)
    before_harq = deepcopy(harq)
    before_balance = payload.balance()

    with pytest.raises(ValueError):
        model.step(
            harq,
            inputs,
            retx_delay=4,
            max_retrans=4,
            prepare_outcomes=payload.prepare_outcomes,
            **kwargs,  # ty: ignore[invalid-argument-type]  # Exercise invalid input validation.
        )

    _assert_same_harq(harq, before_harq)
    assert payload.balance() == before_balance

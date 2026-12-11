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

"""Per-file outcomes and completion times remain separate from outstanding work."""

from __future__ import annotations

from dataclasses import replace
from typing import Literal, get_type_hints, is_typeddict

import pytest

from aerial_sls.harq.outcome import HarqOutcome
from aerial_sls.harq.transmission import HarqTransmissionId
from aerial_sls.traffic.arrivals import ArrivalSchedule, FileArrival
from aerial_sls.traffic.payload import FilePayloadState
from aerial_sls.traffic.results import TrafficResults, snapshot_traffic


@pytest.mark.parametrize("method_name", ["profile_data", "service_summary", "report", "summary"])
def test_public_metric_annotations_resolve_at_runtime(method_name: str) -> None:
    hints = get_type_hints(getattr(TrafficResults, method_name))
    assert is_typeddict(hints["return"])


def _commit(
    state: FilePayloadState, ue: int, process: int, slot: int, capacity: int
) -> tuple[HarqTransmissionId, float]:
    identity = HarqTransmissionId(ue, process, slot)
    selection = state.select_payload(ue, capacity)
    state.commit(identity, selection)
    return identity, selection.payload_bits


def _resolve(
    state: FilePayloadState,
    transmission: tuple[HarqTransmissionId, float],
    kind: Literal["ack", "retry", "drop"],
    slot: int,
) -> None:
    identity, payload_bits = transmission
    state.resolve(HarqOutcome(identity, kind, slot, payload_bits))


def _overlapping_files() -> tuple[FilePayloadState, tuple[HarqTransmissionId, float]]:
    arrivals = ArrivalSchedule(
        (
            FileArrival(0, 0, 0.0, 0, 8, available_slot=0),
            FileArrival(1, 0, 0.00025, 0, 6, available_slot=1),
            FileArrival(2, 1, 0.0009, 0, 5, available_slot=1),
            FileArrival(3, 0, 0.001, 1, 4, available_slot=1),
            FileArrival(4, 1, 0.0015, 1, 7, available_slot=2),
            FileArrival(5, 2, 0.006, 6, 3, available_slot=6),
        ),
        num_slots=8,
    )
    state = FilePayloadState(3)
    state.ingest(arrivals, 0)
    first = _commit(state, 0, 0, 0, 5)
    state.ingest(arrivals, 1)
    packed = _commit(state, 0, 1, 1, 6)
    lost = _commit(state, 1, 0, 1, 2)
    _resolve(state, packed, "ack", 1)
    partial = _commit(state, 1, 1, 1, 1)
    state.ingest(arrivals, 2)
    padded = _commit(state, 0, 1, 2, 20)
    assert padded[1] == 7
    _resolve(state, lost, "drop", 2)
    state.ingest(arrivals, 3)
    _resolve(state, padded, "ack", 3)
    _resolve(state, partial, "ack", 3)
    outstanding = _commit(state, 1, 0, 3, 3)
    state.ingest(arrivals, 4)
    _resolve(state, outstanding, "retry", 4)
    _resolve(state, first, "ack", 4)
    for slot in range(5, arrivals.num_slots):
        state.ingest(arrivals, slot)
    return state, outstanding


def test_file_outcomes_match_overlapping_packed_and_padded_transmissions() -> None:
    state, _ = _overlapping_files()
    result = snapshot_traffic(state, num_slots=8, slot_duration=0.001)
    files = result.files[0]

    assert [file.file_id for file in files] == list(range(6))
    assert [file.ue_id for file in files] == [0, 0, 1, 0, 1, 2]
    assert [file.outcome for file in files] == [
        "completed",
        "completed",
        "failed",
        "completed",
        "unfinished",
        "unfinished",
    ]
    assert [file.completion_time for file in files] == [0.005, 0.004, None, 0.004, None, None]
    assert result.completion_latencies() == pytest.approx((0.005, 0.00375, 0.003))
    assert result.outstanding_ages() == pytest.approx((0.0071, 0.0065, 0.002))
    assert (
        files[2].queued_bits,
        files[2].in_flight_bits,
        files[2].delivered_bits,
        files[2].discarded_bits,
    ) == (0, 2, 1, 2)
    assert (files[4].queued_bits, files[4].in_flight_bits) == (6, 1)
    assert all(
        file.size_bits
        == file.queued_bits + file.in_flight_bits + file.delivered_bits + file.discarded_bits
        for file in files
    )

    summary = result.summary()
    expected_counts = {
        "arrived_files": 6,
        "completed_files": 3,
        "failed_files": 1,
        "unfinished_files": 2,
        "arrived_bits": 33,
        "queued_bits": 9,
        "in_flight_bits": 3,
        "delivered_bits": 19,
        "discarded_bits": 2,
    }
    assert expected_counts.items() <= summary.items()
    assert summary["completed_fraction"] == 3 / 6
    assert summary["failed_fraction"] == 1 / 6
    assert summary["unfinished_fraction"] == 2 / 6
    assert result.completed_file_goodput() == 18 / 0.008
    assert result.delivered_payload_throughput() == 19 / 0.008
    assert summary["completed_file_goodput_bps"] == 18 / 0.008
    assert summary["delivered_payload_throughput_bps"] == 19 / 0.008


@pytest.mark.parametrize(
    "arrival_time,slot,expected_latency", [(0.00075, 0, 0.00125), (0.001, 1, 0.001)]
)
def test_delivery_latency_includes_wait_for_availability(
    arrival_time: float, slot: int, expected_latency: float
) -> None:
    state = FilePayloadState(1)
    arrivals = ArrivalSchedule(
        (FileArrival(0, 0, arrival_time, slot, 3, available_slot=1),), num_slots=2
    )
    for current_slot in range(2):
        state.ingest(arrivals, current_slot)
    transmission = _commit(state, 0, 0, 1, 128)
    _resolve(state, transmission, "ack", 1)

    result = snapshot_traffic(state, num_slots=2, slot_duration=0.001)

    assert result.files[0][0].arrival_time == arrival_time
    assert result.files[0][0].completion_time == 0.002
    assert result.files[0][0].available_slot == 1
    assert result.completion_latencies() == pytest.approx((expected_latency,))
    assert result.summary()["arrived_bits"] == 3
    assert result.summary()["delivered_bits"] == 3


def test_snapshot_detaches_before_later_payload_resolution() -> None:
    state, outstanding = _overlapping_files()
    before = snapshot_traffic(state, num_slots=8, slot_duration=0.001)
    before_summary = before.summary()
    _resolve(state, outstanding, "ack", 7)

    after = snapshot_traffic(state, num_slots=8, slot_duration=0.001)

    assert before.summary() == before_summary
    assert before.files[0][2].in_flight_bits == 2
    assert after.files[0][2].in_flight_bits == 0
    assert after.files[0][2].outcome == "failed"
    assert after.files[0][2].completion_time is None
    assert after.summary()["delivered_bits"] == 22
    assert after.outstanding_ages() == pytest.approx((0.0065, 0.002))


def test_trial_aggregation_preserves_local_ids_all_outcomes_and_time_horizons() -> None:
    state, _ = _overlapping_files()
    first = snapshot_traffic(state, num_slots=8, slot_duration=0.001)
    empty = TrafficResults(((),), (0.002,))
    second = snapshot_traffic(state, num_slots=10, slot_duration=0.001)

    combined = TrafficResults.combine((first, empty, second))

    assert combined.files == (first.files[0], (), second.files[0])
    assert combined.trial_durations == (0.008, 0.002, 0.01)
    assert [trial[0].file_id for trial in combined.files if trial] == [0, 0]
    assert combined.completion_latencies() == pytest.approx(first.completion_latencies() * 2)
    assert combined.outstanding_ages() == pytest.approx(
        (0.0071, 0.0065, 0.002, 0.0091, 0.0085, 0.004)
    )
    summary = combined.summary()
    assert [
        summary[key]
        for key in ("arrived_files", "completed_files", "failed_files", "unfinished_files")
    ] == [12, 6, 2, 4]
    assert summary["completed_fraction"] == 6 / 12
    assert summary["failed_fraction"] == 2 / 12
    assert summary["unfinished_fraction"] == 4 / 12
    assert combined.completed_file_goodput() == pytest.approx(36 / 0.020)
    assert combined.delivered_payload_throughput() == pytest.approx(38 / 0.020)
    assert summary["completed_file_goodput_bps"] == combined.completed_file_goodput()
    assert summary["delivered_payload_throughput_bps"] == combined.delivered_payload_throughput()


def test_empty_trial_has_no_file_samples_or_completion_denominator() -> None:
    state = FilePayloadState(1)
    result = snapshot_traffic(state, num_slots=1, slot_duration=0.001)

    assert result.completion_latencies() == ()
    assert result.outstanding_ages() == ()
    summary = result.summary()
    assert summary["arrived_files"] == 0
    assert summary["completed_fraction"] is None
    assert summary["failed_fraction"] is None
    assert summary["unfinished_fraction"] is None
    assert result.completed_file_goodput() == 0.0
    assert result.delivered_payload_throughput() == 0.0
    assert summary["completed_file_goodput_bps"] == 0.0
    assert summary["delivered_payload_throughput_bps"] == 0.0
    with pytest.raises(ValueError):
        TrafficResults.combine(())


def test_results_reject_broken_payload_accounting_and_trial_boundaries() -> None:
    state, _ = _overlapping_files()
    result = snapshot_traffic(state, num_slots=8, slot_duration=0.001)
    first = result.files[0][0]

    with pytest.raises(ValueError, match="conserved"):
        replace(first, delivered_bits=first.delivered_bits + 1)
    with pytest.raises(ValueError, match="completion"):
        replace(first, completion_time=None)
    with pytest.raises(ValueError, match="unique"):
        TrafficResults(((first, first),), (0.008,))
    with pytest.raises(ValueError, match="finite"):
        TrafficResults(result.files, (float("inf"),))
    with pytest.raises(ValueError, match="arrival"):
        TrafficResults(((replace(result.files[0][-1], arrival_time=0.008),),), (0.008,))
    with pytest.raises(ValueError, match="completion"):
        TrafficResults(((first,),), (0.004,))
    with pytest.raises(ValueError, match="slots"):
        snapshot_traffic(state, num_slots=4, slot_duration=0.001)
    with pytest.raises(ValueError, match="finite"):
        snapshot_traffic(state, num_slots=8, slot_duration=float("inf"))


def test_snapshot_rejects_arrival_time_assigned_to_the_previous_slot() -> None:
    state = FilePayloadState(1)
    arrivals = ArrivalSchedule((FileArrival(0, 0, 0.001, 0, 3, available_slot=0),), num_slots=2)
    state.ingest(arrivals, 0)
    state.ingest(arrivals, 1)

    with pytest.raises(ValueError, match="arrival and availability slots"):
        snapshot_traffic(state, num_slots=2, slot_duration=0.001)

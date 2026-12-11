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

"""Measure retained memory for detached per-file traffic results.

Short and long sparse runs retain the same number of files. A loaded run
increases the file count while keeping the long run's duration. Each case
contains completed files, failed files with queued remainders, and unfinished
files with queued and in-flight payload.

    uv run python benchmarks/bench_file_results.py --repeats 3

Tracemalloc starts after payload state construction and measures incremental
projection allocations, excluding immutable scalars reused from that state.
The retained-result estimate counts its records, tuples and scalar fields
once per object, including those shared scalars. Measurements
are medians over repeated projections. Both memory measures exclude native
allocations and do not describe complete simulation memory or throughput.
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
import time
import tracemalloc
from dataclasses import fields

from aerial_sls.harq.outcome import HarqOutcome
from aerial_sls.harq.transmission import HarqTransmissionId
from aerial_sls.traffic.arrivals import ArrivalSchedule, FileArrival
from aerial_sls.traffic.payload import FilePayloadState
from aerial_sls.traffic.results import FileResult, TrafficResults, snapshot_traffic


def _payload_state(num_slots: int, num_files: int) -> FilePayloadState:
    events = tuple(
        FileArrival(
            file,
            file % 16,
            # Boundary arrivals let the benchmark process packets in the same slot.
            (file * num_slots // num_files) * 0.001,
            file * num_slots // num_files,
            1024,
            available_slot=file * num_slots // num_files,
        )
        for file in range(num_files)
    )
    arrivals = ArrivalSchedule(events, num_slots)
    state = FilePayloadState(16)
    for slot in range(num_slots):
        state.ingest(arrivals, slot)
        for event in arrivals.at_slot(slot):
            kind = event.file_id % 3
            capacity = 1024 if kind == 0 else 512
            identity = HarqTransmissionId(event.ue_id, event.file_id, slot)
            selection = state.select_payload(event.ue_id, capacity)
            state.commit(identity, selection)
            if kind != 2:
                state.resolve(
                    HarqOutcome(
                        identity, "ack" if kind == 0 else "drop", slot, selection.payload_bits
                    )
                )
    return state


def _retained_result_size(result: TrafficResults) -> int:
    pending = [result]
    seen = set()
    total = 0
    while pending:
        value = pending.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        total += sys.getsizeof(value)
        if isinstance(value, (FileResult, TrafficResults)):
            pending.extend(getattr(value, field.name) for field in fields(value))
        elif isinstance(value, tuple):
            pending.extend(value)
        elif not isinstance(value, (int, float, str, type(None))):
            raise TypeError("a detached result must contain only immutable records and scalars")
    return total


def _measure(
    state: FilePayloadState, num_slots: int, num_files: int
) -> tuple[int, int, int, float]:
    gc.collect()
    tracemalloc.start()
    started = time.perf_counter()
    result = snapshot_traffic(state, num_slots=num_slots, slot_duration=0.001)
    elapsed = time.perf_counter() - started
    incremental_bytes, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    retained_bytes = _retained_result_size(result)
    assert len(result.files[0]) == num_files
    return incremental_bytes, peak_bytes, retained_bytes, elapsed


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--long-slots", type=int, default=100_000)
    parser.add_argument("--sparse-files", type=int, default=100)
    parser.add_argument("--loaded-files", type=int, default=10_000)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.long_slots, args.sparse_files, args.loaded_files, args.repeats) < 1:
        parser.error("slot, file, and repetition counts must be positive")
    cases = (
        ("short_sparse", 1_000, args.sparse_files),
        ("long_sparse", args.long_slots, args.sparse_files),
        ("loaded", args.long_slots, args.loaded_files),
    )
    measurements = []
    for label, num_slots, num_files in cases:
        state = _payload_state(num_slots, num_files)
        samples = [_measure(state, num_slots, num_files) for _ in range(args.repeats)]
        incremental, peak, retained, elapsed = (
            statistics.median(column) for column in zip(*samples, strict=True)
        )
        measurements.append(
            {
                "case": label,
                "slots": num_slots,
                "files": num_files,
                "incremental_projection_bytes": incremental,
                "peak_incremental_projection_bytes": peak,
                "retained_result_bytes": retained,
                "retained_result_bytes_per_file": retained / num_files,
                "projection_seconds": elapsed,
            }
        )
    sys.stdout.write(
        json.dumps({"repeats": args.repeats, "measurements": measurements}, indent=2) + "\n"
    )


if __name__ == "__main__":
    _main()

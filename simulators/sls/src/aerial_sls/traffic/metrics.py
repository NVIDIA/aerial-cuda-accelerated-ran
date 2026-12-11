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

"""Traffic measurement snapshots, buffer recording and numeric analysis."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypedDict

import torch

from ..shared._validation import require_int_at_least
from .reporting import _totals, _TrafficTotals

if TYPE_CHECKING:
    from .payload import FilePayloadState
    from .progress import SchedulingSnapshot
    from .results import FileResult, TrafficResults
    from .service_types import TransmissionOutcome


type _FileSelection = tuple[tuple[int, ...], tuple[tuple[FileResult, ...], ...]]


class _ProfileData(TypedDict):
    slot_edges: tuple[int, ...]
    time_edges_ms: tuple[float, ...]
    sample_slots: tuple[int, ...]
    sample_times_ms: tuple[float, ...]
    offered_mbps: tuple[float, ...]
    delivered_mbps: tuple[float, ...] | None
    discarded_mbps: tuple[float, ...] | None
    queued_bits: tuple[int, ...]
    in_flight_bits: tuple[int, ...]
    outstanding_bits: tuple[int, ...]
    expected_offered_mbps: float | None
    slot_pattern: str | None
    bin_slots: int


class _Distribution(TypedDict):
    count: int
    p50: float | None
    p95: float | None
    p99: float | None
    max: float | None


class _DeadlineSummary(TypedDict):
    threshold_ms: float
    eligible_files: int
    met_files: int
    missed_files: int
    recent_arrivals_excluded: int
    met_fraction: float | None


class _ServiceSummary(_TrafficTotals):
    trials: list[int]
    ue: int | None
    cell: int | None
    duration_s: float
    completed_fraction: float | None
    failed_fraction: float | None
    unfinished_fraction: float | None
    offered_bps: float
    delivered_payload_throughput_bps: float
    completed_file_goodput_bps: float
    completion_latency_ms: _Distribution
    outstanding_age_ms: _Distribution
    deadline: _DeadlineSummary | None


@dataclass(frozen=True)
class TrafficContext:
    """Record the offered-load configuration and repeating wall-clock pattern.

    Args:
        arrival_lambda: Positive Poisson rate in packets/s per UE.
        file_size_bits: Positive integer payload bits per generated file.
        slot_pattern: Repeating D/U/S pattern; ``D`` denotes continuous FDD DL.

    Raises:
        ValueError: Rate, file size or slot pattern is invalid.
    """

    arrival_lambda: float
    file_size_bits: int
    slot_pattern: str = "D"

    def __post_init__(self) -> None:
        """Validate detached metadata without allocating slot histories."""
        if (
            isinstance(self.arrival_lambda, bool)
            or not math.isfinite(self.arrival_lambda)
            or self.arrival_lambda <= 0
            or isinstance(self.file_size_bits, bool)
            or not isinstance(self.file_size_bits, int)
            or self.file_size_bits <= 0
            or not self.slot_pattern
            or set(self.slot_pattern) - set("DUS")
        ):
            raise ValueError("invalid traffic context")


@dataclass(frozen=True)
class TrafficHistory:
    """End-of-slot queued and unresolved payload for one link trial.

    Args:
        queued_bits: Nonnegative CPU int64 payload bits shaped ``(UE, slot)``
            after arrivals, scheduling and reception in each wall-clock slot.
        in_flight_bits: Nonnegative CPU int64 payload bits awaiting ACK or
            terminal loss, with the same shape; retries do not add payload.
        serving_cell: Nonnegative CPU int64 cell IDs shaped ``(UE,)`` in
            global UE order, used to select cells when plotting.

    Raises:
        ValueError: Shapes, dtypes, devices or payload values are invalid.
    """

    queued_bits: torch.Tensor
    in_flight_bits: torch.Tensor
    serving_cell: torch.Tensor

    def __post_init__(self) -> None:
        """Validate the shared CPU integer history contract."""
        if self.queued_bits.ndim != 2 or min(self.queued_bits.shape) < 1:
            raise ValueError("traffic history requires nonempty (UE, slot) axes")
        if self.in_flight_bits.shape != self.queued_bits.shape:
            raise ValueError("traffic buffer histories must share (UE, slot) axes")
        if self.serving_cell.shape != (self.queued_bits.shape[0],):
            raise ValueError("traffic history cell IDs must match the UE axis")
        for value in (self.queued_bits, self.in_flight_bits, self.serving_cell):
            if value.device.type != "cpu" or value.dtype != torch.int64:
                raise ValueError("traffic history requires CPU int64 tensors")
            if bool((value < 0).any()):
                raise ValueError("traffic history values cannot be negative")

    @property
    def num_slots(self) -> int:
        """Return the number of recorded wall-clock slots.

        Returns:
            int: Number of end-of-slot samples in each UE's dense buffer history.
        """
        return self.queued_bits.shape[1]


class _TrafficRecorder:
    """Retain two integer buffer counts per UE and wall-clock slot."""

    def __init__(self, num_ues: int, num_slots: int) -> None:
        self.queued_bits = torch.zeros(num_ues, num_slots, dtype=torch.int64, device="cpu")
        self.in_flight_bits = torch.zeros_like(self.queued_bits)
        self._finished = False

    def record(self, payload: FilePayloadState, slot: int) -> None:
        """Read the ledger's current buffer counts into one slot.

        Args:
            payload: Authoritative finite-traffic payload ledger in global UE order.
            slot: Zero-based wall-clock slot within the allocated history.

        Returns:
            None. Copies the current queued and unresolved counts into this slot.

        Raises:
            RuntimeError: Ownership of the buffers has already been transferred.
        """
        if self._finished:
            raise RuntimeError("traffic recorder has already been finalized")
        queued, in_flight = payload.buffer_totals()
        self.queued_bits[:, slot] = torch.tensor(queued, dtype=torch.int64, device="cpu")
        self.in_flight_bits[:, slot] = torch.tensor(in_flight, dtype=torch.int64, device="cpu")

    def finish(self, serving_cell: torch.Tensor) -> TrafficHistory:
        """Transfer the recorded buffers and copy their UE-to-cell mapping.

        Args:
            serving_cell: Integer serving-cell IDs shaped ``(UE,)`` on any device.

        Returns:
            TrafficHistory owning the CPU int64 buffers shaped ``(UE, slot)``
            and a copied cell map shaped ``(UE,)``; recording is then disabled.

        Raises:
            RuntimeError: This recorder has already been finalized.
        """
        if self._finished:
            raise RuntimeError("traffic recorder has already been finalized")
        history = TrafficHistory(
            self.queued_bits,
            self.in_flight_bits,
            serving_cell.detach().to(device="cpu", dtype=torch.int64).clone(),
        )
        self._finished = True
        return history


def _trial_indices(results: TrafficResults, trial: int | None) -> tuple[int, ...]:
    if trial is None:
        return tuple(range(len(results.files)))
    try:
        require_int_at_least("trial", trial, 0)
    except ValueError:
        raise IndexError("traffic trial index is outside the results") from None
    if trial >= len(results.files):
        raise IndexError("traffic trial index is outside the results")
    return (trial,)


def _ue_cells(results: TrafficResults, trial: int) -> dict[int, int] | None:
    history = results.history[trial] if results.history else None
    if history is not None:
        return dict(enumerate(history.serving_cell.tolist()))
    scheduling = results.scheduling[trial] if results.scheduling else None
    if scheduling is not None:
        mapping = {item.ue_id: item.cell_id for item in scheduling.ues}
        if mapping:
            return mapping
    return None


def _selected_ids(
    results: TrafficResults, trial: int, ue: int | None, cell: int | None
) -> set[int] | None:
    if ue is None and cell is None:
        return None
    if ue is not None and cell is not None:
        raise ValueError("select either ue or cell, not both")
    for name, value in (("ue", ue), ("cell", cell)):
        if value is not None:
            require_int_at_least(name, value, 0)
    mapping = _ue_cells(results, trial)
    if ue is not None:
        if mapping is not None and ue not in mapping:
            raise ValueError("requested UE was not recorded")
        return {ue}
    if cell is not None:
        if mapping is None:
            raise ValueError("cell selection requires a recorded UE-to-cell mapping")
        selected = {key for key, value in mapping.items() if value == cell}
        if not selected:
            raise ValueError("requested cell has no recorded UEs")
        return selected
    return None


def _file_groups(
    results: TrafficResults,
    *,
    trial: int | None = None,
    ue: int | None = None,
    cell: int | None = None,
) -> _FileSelection:
    indices = _trial_indices(results, trial)
    groups = []
    for index in indices:
        selected = _selected_ids(results, index, ue, cell)
        groups.append(
            results.files[index]
            if selected is None
            else tuple(f for f in results.files[index] if f.ue_id in selected)
        )
    return indices, tuple(groups)


def _percentile(values: Sequence[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    left, right = math.floor(position), math.ceil(position)
    return ordered[left] + (ordered[right] - ordered[left]) * (position - left)


def _slot_window(
    num_slots: int, slot_range: Sequence[int] | None, bin_slots: int
) -> tuple[int, int]:
    require_int_at_least("bin_slots", bin_slots, 1)
    if slot_range is None:
        return 0, num_slots
    if not isinstance(slot_range, (tuple, list)) or len(slot_range) != 2:
        raise ValueError("slot_range must contain start and stop slots")
    require_int_at_least("slot_range start", slot_range[0], 0)
    require_int_at_least("slot_range stop", slot_range[1], 1)
    if not slot_range[0] < slot_range[1] <= num_slots:
        raise ValueError("slot_range must be (start, stop) within the trial, with stop excluded")
    return slot_range[0], slot_range[1]


def _binned_rate(
    events: Iterable[tuple[int, int]], edges: Sequence[int], slot_duration: float, bin_slots: int
) -> tuple[float, ...]:
    bits = [0] * (len(edges) - 1)
    for slot, size in events:
        if edges[0] <= slot < edges[-1]:
            bits[(slot - edges[0]) // bin_slots] += size
    return tuple(
        value / ((stop - start) * slot_duration * 1e6)
        for value, start, stop in zip(bits, edges[:-1], edges[1:], strict=True)
    )


def _expected_rate(results: TrafficResults, trial: int, selected: set[int] | None) -> float | None:
    context = results.context[trial] if results.context else None
    if context is None:
        return None
    mapping = _ue_cells(results, trial)
    if mapping is None:
        return None
    members = set(mapping) if selected is None else selected
    sources = len(members)
    return sources * context.arrival_lambda * context.file_size_bits / 1e6


def _terminal_events(
    snapshot: SchedulingSnapshot, outcome: TransmissionOutcome, selected: set[int] | None
) -> list[tuple[int, int]] | None:
    """Collect terminal payload events, or return None when a transmit slot is missing."""
    events = []
    for tb in snapshot.transmissions:
        if tb.outcome != outcome or (selected is not None and tb.identity.ue_id not in selected):
            continue
        slot = tb.last_tx_slot
        if slot is None:
            return None
        events.append((slot, sum(bits for _, bits in tb.file_bits)))
    return events


def _terminal_rates(
    results: TrafficResults,
    trial: int,
    files: Sequence[FileResult],
    selected: set[int] | None,
    edges: Sequence[int],
    slot_duration: float,
    bin_slots: int,
) -> tuple[tuple[float, ...] | None, tuple[float, ...] | None]:
    snapshot = results.scheduling[trial] if results.scheduling else None
    if snapshot is None:
        return None, None
    rates = []
    for outcome, field in (("ack", "delivered_bits"), ("drop", "discarded_bits")):
        events = _terminal_events(snapshot, outcome, selected)
        if events is None or sum(size for _, size in events) != sum(
            getattr(file, field) for file in files
        ):
            return None, None
        rates.append(_binned_rate(events, edges, slot_duration, bin_slots))
    return rates[0], rates[1]


def _buffer_samples(
    values: torch.Tensor, selected: set[int] | None, columns: Sequence[int]
) -> tuple[int, ...]:
    if selected is None:
        totals = values.sum(0)
    else:
        totals = torch.zeros_like(values[0])
        for ue in sorted(selected):
            totals.add_(values[ue])
    return tuple(totals[list(columns)].tolist())


def _profile_data(
    results: TrafficResults,
    *,
    trial: int | None = 0,
    ue: int | None = None,
    cell: int | None = None,
    bin_slots: int = 1,
    slot_range: Sequence[int] | None = None,
    file_selection: _FileSelection | None = None,
) -> _ProfileData:
    if trial is None:
        raise ValueError("profiles require one trial; select trial=0 or another trial index")
    if file_selection is None:
        file_selection = _file_groups(results, trial=trial, ue=ue, cell=cell)
    _, groups = file_selection
    history = results.history[trial] if results.history else None
    if history is None:
        raise ValueError(
            "traffic profiles require recorded buffer history from a finite-traffic run"
        )
    selected = _selected_ids(results, trial, ue, cell)
    num_slots = history.num_slots
    slot_duration = results.trial_durations[trial] / num_slots
    start, stop = _slot_window(num_slots, slot_range, bin_slots)
    edges = (*range(start, stop, bin_slots), stop)
    samples = tuple(edge - 1 for edge in edges[1:])
    buffers = [
        _buffer_samples(values, selected, samples)
        for values in (history.queued_bits, history.in_flight_bits)
    ]
    delivered, discarded = _terminal_rates(
        results, trial, groups[0], selected, edges, slot_duration, bin_slots
    )
    context = results.context[trial] if results.context else None
    return {
        "slot_edges": edges,
        "time_edges_ms": tuple(edge * slot_duration * 1000 for edge in edges),
        "sample_slots": samples,
        "sample_times_ms": tuple((slot + 1) * slot_duration * 1000 for slot in samples),
        "offered_mbps": _binned_rate(
            ((f.arrival_slot, f.size_bits) for f in groups[0]), edges, slot_duration, bin_slots
        ),
        "delivered_mbps": delivered,
        "discarded_mbps": discarded,
        "queued_bits": buffers[0],
        "in_flight_bits": buffers[1],
        "outstanding_bits": tuple(q + f for q, f in zip(*buffers, strict=True)),
        "expected_offered_mbps": _expected_rate(results, trial, selected),
        "slot_pattern": None if context is None else context.slot_pattern,
        "bin_slots": bin_slots,
    }


def _positive_number(value: float, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be positive and finite")
    return float(value)


def _distribution(values: Sequence[float]) -> _Distribution:
    return {
        "count": len(values),
        "p50": _percentile(values, 0.5),
        "p95": _percentile(values, 0.95),
        "p99": _percentile(values, 0.99),
        "max": max(values, default=None),
    }


def _deadline_summary(
    groups: Sequence[Sequence[FileResult]], durations: Sequence[float], deadline_ms: float
) -> _DeadlineSummary:
    deadline = _positive_number(deadline_ms, "deadline_ms") / 1000
    eligible = met = excluded = 0
    for records, duration in zip(groups, durations, strict=True):
        for file in records:
            observation = duration - file.arrival_time
            if observation < deadline and not math.isclose(observation, deadline, abs_tol=1e-12):
                excluded += 1
                continue
            eligible += 1
            if file.latency is not None and (
                file.latency <= deadline or math.isclose(file.latency, deadline, abs_tol=1e-12)
            ):
                met += 1
    return {
        "threshold_ms": deadline_ms,
        "eligible_files": eligible,
        "met_files": met,
        "missed_files": eligible - met,
        "recent_arrivals_excluded": excluded,
        "met_fraction": met / eligible if eligible else None,
    }


def _service_summary(
    results: TrafficResults,
    *,
    trial: int | None = None,
    ue: int | None = None,
    cell: int | None = None,
    deadline_ms: float | None = None,
    file_selection: _FileSelection | None = None,
) -> _ServiceSummary:
    if file_selection is None:
        file_selection = _file_groups(results, trial=trial, ue=ue, cell=cell)
    indices, groups = file_selection
    files = groups[0] if len(groups) == 1 else tuple(file for group in groups for file in group)
    durations = tuple(results.trial_durations[i] for i in indices)
    duration = sum(durations)
    totals = _totals(files)
    count = totals["arrived_files"]
    latencies = [1000 * file.latency for file in files if file.latency is not None]
    ages = [
        1000 * (duration - file.arrival_time)
        for group, duration in zip(groups, durations, strict=True)
        for file in group
        if file.queued_bits or file.in_flight_bits
    ]
    return {
        "trials": list(indices),
        "ue": ue,
        "cell": cell,
        "duration_s": duration,
        **totals,
        "completed_fraction": totals["completed_files"] / count if count else None,
        "failed_fraction": totals["failed_files"] / count if count else None,
        "unfinished_fraction": totals["unfinished_files"] / count if count else None,
        "offered_bps": totals["arrived_bits"] / duration,
        "delivered_payload_throughput_bps": totals["delivered_bits"] / duration,
        "completed_file_goodput_bps": sum(
            file.size_bits for file in files if file.outcome == "completed"
        )
        / duration,
        "completion_latency_ms": _distribution(latencies),
        "outstanding_age_ms": _distribution(ages),
        "deadline": None
        if deadline_ms is None
        else _deadline_summary(groups, durations, deadline_ms),
    }

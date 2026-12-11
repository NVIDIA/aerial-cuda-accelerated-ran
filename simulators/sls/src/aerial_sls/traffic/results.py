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

"""Detached per-file delivery outcomes and trial-level traffic metrics."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from itertools import chain
from typing import TYPE_CHECKING, Literal, SupportsIndex

from . import plotting
from .arrivals import FileArrival, arrival_slots
from .metrics import (
    TrafficContext,
    TrafficHistory,
    _profile_data,
    _ProfileData,
    _service_summary,
    _ServiceSummary,
)
from .payload import FilePayloadState
from .progress import SchedulingSnapshot
from .reporting import _TrafficReport, _TrafficSummary, report_traffic

if TYPE_CHECKING:
    from matplotlib.axes import Axes


def _finite_time(value: float, name: str, *, positive: bool = False) -> float:
    try:
        finite = not isinstance(value, bool) and math.isfinite(value)
    except (TypeError, OverflowError):
        finite = False
    if not finite or (value <= 0 if positive else value < 0):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}")
    return float(value)


@dataclass(frozen=True, slots=True)
class FileResult:
    """One file's original arrival and final payload accounting.

    Args:
        file_id: Nonnegative file identifier local to one link trial.
        ue_id: Nonnegative global UE identifier within that trial.
        arrival_time: Original arrival time in seconds from trial start.
        arrival_slot: Zero-based wall-clock slot containing the arrival.
        size_bits: Positive integer file payload size in bits.
        queued_bits: Integer payload bits not committed to a transport block.
        in_flight_bits: Integer payload bits awaiting an ACK or terminal loss.
        delivered_bits: Integer payload bits successfully acknowledged.
        discarded_bits: Integer payload bits lost after terminal failure.
        completion_slot: Slot acknowledging the file's last bytes, or ``None``
            when the entire file has not been delivered successfully.
        completion_time: Completion time in seconds, or ``None``. Reception in
            slot ``s`` completes at the end of that slot in simulator results.
        available_slot: Zero-based first slot in which the file can be scheduled.

    Raises:
        ValueError: Identity, time, bit conservation or completion is invalid.
    """

    file_id: int
    ue_id: int
    arrival_time: float
    arrival_slot: int
    size_bits: int
    queued_bits: int
    in_flight_bits: int
    delivered_bits: int
    discarded_bits: int
    completion_slot: int | None
    completion_time: float | None
    available_slot: int = field(kw_only=True)

    def __post_init__(self) -> None:
        """Validate exact payload totals and the completion-time pair."""
        arrival_time = _finite_time(self.arrival_time, "arrival_time")
        FileArrival(
            self.file_id,
            self.ue_id,
            arrival_time,
            self.arrival_slot,
            self.size_bits,
            available_slot=self.available_slot,
        )
        for name in ("queued_bits", "in_flight_bits", "delivered_bits", "discarded_bits"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.size_bits != (
            self.queued_bits + self.in_flight_bits + self.delivered_bits + self.discarded_bits
        ):
            raise ValueError("file payload bits must be conserved")
        completed = self.delivered_bits == self.size_bits
        if completed != (self.completion_slot is not None and self.completion_time is not None):
            raise ValueError("only a wholly delivered file has a completion slot and time")
        if (self.completion_slot is None) != (self.completion_time is None):
            raise ValueError("completion slot and time must be provided together")
        object.__setattr__(self, "arrival_time", arrival_time)
        if completed:
            slot = self.completion_slot
            if isinstance(slot, bool) or not isinstance(slot, int) or slot < self.available_slot:
                raise ValueError(
                    "completion_slot must be an integer no earlier than available_slot"
                )
            assert self.completion_time is not None
            completion_time = _finite_time(self.completion_time, "completion_time", positive=True)
            if completion_time < arrival_time:
                raise ValueError("completion_time cannot precede arrival_time")
            object.__setattr__(self, "completion_time", completion_time)

    @property
    def outcome(self) -> Literal["completed", "failed", "unfinished"]:
        """Read the file outcome separately from its remaining work.

        Returns:
            ``"completed"`` for full successful delivery, ``"failed"`` if any
            payload was discarded, or ``"unfinished"`` otherwise. A failed
            file may still have queued or in-flight bytes.
        """
        if self.delivered_bits == self.size_bits:
            return "completed"
        return "failed" if self.discarded_bits else "unfinished"

    @property
    def latency(self) -> float | None:
        """Read successful whole-file completion latency.

        Returns:
            Seconds from original arrival to completion, or ``None`` for failed
            and unfinished files; their outstanding ages are not latencies.
        """
        return None if self.completion_time is None else self.completion_time - self.arrival_time


@dataclass(frozen=True, slots=True)
class TrafficResults:
    """Immutable, ragged per-file results grouped by link trial.

    Args:
        files: One tuple of file records per trial in ingestion order, retaining
            trial-local identifiers. FIFO positions use this order, including
            ties in arrival time. Empty tuples preserve trials with no arrivals.
        trial_durations: Positive elapsed wall-clock durations in seconds, one
            per trial, including idle, special and uplink slots.
        scheduling: Optional detached observations aligned with trials; None
            marks a trial without scheduling observations.
        slot_durations: Optional positive slot durations in seconds, aligned
            with trials, for interpreting zero-based HARQ timestamps. None
            marks a trial whose slot duration is unknown.
        history: Optional end-of-slot buffer histories aligned with trials;
            None marks manually assembled results without buffer observations.
        context: Optional traffic configuration snapshots aligned with trials;
            None marks a trial without configured-load or slot-pattern metadata.

    Raises:
        ValueError: Trials are absent, durations do not align, identifiers repeat
            within a trial, or arrival/completion times fall outside a trial.
        TypeError: A file record is not a ``FileResult``.
    """

    files: tuple[tuple[FileResult, ...], ...]
    trial_durations: tuple[float, ...]
    scheduling: tuple[SchedulingSnapshot | None, ...] = ()
    slot_durations: tuple[float | None, ...] = ()
    history: tuple[TrafficHistory | None, ...] = ()
    context: tuple[TrafficContext | None, ...] = ()

    def __post_init__(self) -> None:
        """Detach caller containers and validate trial boundaries."""
        files = tuple(tuple(trial) for trial in self.files)
        durations = tuple(
            _finite_time(value, "trial duration", positive=True) for value in self.trial_durations
        )
        if not files or len(files) != len(durations):
            raise ValueError(
                "traffic results require aligned files and durations for at least one trial"
            )
        for trial, duration in zip(files, durations, strict=True):
            _validate_trial_files(trial, duration)
        scheduling = _validated_scheduling(self.scheduling, len(files))
        slots = _validated_slot_durations(self.slot_durations, durations)
        object.__setattr__(self, "scheduling", scheduling)
        object.__setattr__(self, "slot_durations", slots)
        object.__setattr__(self, "files", files)
        object.__setattr__(self, "trial_durations", durations)
        context = tuple(self.context)
        if context and (
            len(context) != len(files)
            or any(item is not None and not isinstance(item, TrafficContext) for item in context)
        ):
            raise ValueError("traffic contexts must align with trials")
        object.__setattr__(self, "context", context)
        self._validate_history()

    def _validate_history(self) -> None:
        history = tuple(self.history)
        if history and len(history) != len(self.files):
            raise ValueError("traffic histories must align with trials")
        for trial, item in enumerate(history):
            if item is None:
                continue
            if not isinstance(item, TrafficHistory):
                raise TypeError("traffic history entries must be TrafficHistory records or None")
            slot_duration = self.slot_durations[trial] if self.slot_durations else None
            if slot_duration is not None and not math.isclose(
                item.num_slots * slot_duration, self.trial_durations[trial]
            ):
                raise ValueError("traffic history slot axis must span the trial")
            if any(file.ue_id >= item.queued_bits.shape[0] for file in self.files[trial]):
                raise ValueError("traffic history must cover every file's UE")
        object.__setattr__(self, "history", history)

    @classmethod
    def combine(cls, results: Iterable[TrafficResults]) -> TrafficResults:
        """Concatenate trials without renumbering their file identifiers.

        Args:
            results: Nonempty iterable of detached traffic results for one link.

        Returns:
            Detached results preserving each input's trials in iteration order.

        Raises:
            ValueError: The iterable contains no trials.
        """
        snapshots = tuple(results)
        return cls(
            files=tuple(chain.from_iterable(result.files for result in snapshots)),
            trial_durations=tuple(
                chain.from_iterable(result.trial_durations for result in snapshots)
            ),
            scheduling=tuple(
                chain.from_iterable(
                    result.scheduling or (None,) * len(result.files) for result in snapshots
                )
            ),
            slot_durations=tuple(
                chain.from_iterable(
                    result.slot_durations or (None,) * len(result.files) for result in snapshots
                )
            ),
            history=tuple(
                chain.from_iterable(
                    result.history or (None,) * len(result.files) for result in snapshots
                )
            )
            if any(result.history for result in snapshots)
            else (),
            context=tuple(
                chain.from_iterable(
                    result.context or (None,) * len(result.files) for result in snapshots
                )
            )
            if any(result.context for result in snapshots)
            else (),
        )

    def plot_outcomes(
        self,
        *,
        trial: int | None = None,
        ue: int | None = None,
        cell: int | None = None,
        ax: Axes | None = None,
    ) -> Axes:
        """Plot completed, failed and unfinished file counts.

        Args:
            trial: Zero-based trial index, or None to pool files from all trials.
            ue: Optional global UE ID within each selected trial.
            cell: Optional serving-cell ID, mutually exclusive with ue; requires
                scheduling observations or history containing the cell mapping.
            ax: Existing Matplotlib Axes, or None to create one plot.

        Returns:
            Matplotlib Axes with one bar per file outcome, annotated with counts
            and percentages of selected arrivals. No buffer history is required.

        Raises:
            IndexError: The trial is not a valid zero-based integer index.
            TypeError: ax is not a Matplotlib Axes.
            ValueError: Selection is invalid or a required cell mapping is absent.
        """
        return plotting._plot_traffic_outcomes_ax(self, trial=trial, ue=ue, cell=cell, ax=ax)

    def plot_latency_cdf(
        self,
        *,
        trial: int | None = None,
        ue: int | None = None,
        cell: int | None = None,
        ax: Axes | None = None,
    ) -> Axes:
        """Plot the empirical CDF of successful file completion latencies.

        Args:
            trial: Zero-based trial index, or None to pool files from all trials.
            ue: Optional global UE ID within each selected trial.
            cell: Optional serving-cell ID, mutually exclusive with ue; requires
                scheduling observations or history containing the cell mapping.
            ax: Existing Matplotlib Axes, or None to create one plot.

        Returns:
            Matplotlib Axes with completion latency in milliseconds, one equally
            weighted sample per completed file, and sample p50/p95/p99 values.
            Failed and unfinished files are excluded. An empty completed
            population displays a message. No buffer history is required.

        Raises:
            IndexError: The trial is not a valid zero-based integer index.
            TypeError: ax is not a Matplotlib Axes.
            ValueError: Selection is invalid or a required cell mapping is absent.
        """
        return plotting._plot_traffic_latency_cdf_ax(self, trial=trial, ue=ue, cell=cell, ax=ax)

    def plot_profile(
        self,
        *,
        trial: int = 0,
        ue: int | None = None,
        cell: int | None = None,
        bin_slots: int = 1,
        slot_range: tuple[int, int] | None = None,
        time_unit: Literal["ms", "slot"] = "ms",
        ax: Axes | None = None,
    ) -> Axes:
        """Plot arriving, acknowledged and discarded useful-payload rates.

        Args:
            trial: Zero-based result index.
            ue: Optional global UE ID; omitted with cell selects all UEs.
            cell: Optional serving-cell ID; mutually exclusive with ue.
            bin_slots: Positive slots per rate bin; the final bin uses its actual width.
            slot_range: Optional (start, stop) wall-clock slot window, stop excluded.
            time_unit: Horizontal axis in milliseconds or wall-clock slot boundaries.
            ax: Existing Matplotlib Axes, or None to create one plot.

        Returns:
            Matplotlib Axes showing useful-payload rates in Mbps and the configured
            mean arrival rate when known. The title identifies the observed slot
            window. TDD U/S slots are shaded for windows of at most 500 slots;
            wider windows label shading's omission. Missing reception timestamps
            are labeled unavailable instead of displaying zero delivery.

        Raises:
            ValueError: History was not recorded or selection/window/binning is invalid.
            TypeError: ax is not a Matplotlib Axes.
            IndexError: The result index is outside the results.
        """
        return plotting._plot_traffic_profile_ax(
            self,
            kind="rates",
            trial=trial,
            ue=ue,
            cell=cell,
            bin_slots=bin_slots,
            slot_range=slot_range,
            time_unit=time_unit,
            ax=ax,
        )

    def plot_buffer_state(
        self,
        *,
        trial: int = 0,
        ue: int | None = None,
        cell: int | None = None,
        bin_slots: int = 1,
        slot_range: tuple[int, int] | None = None,
        time_unit: Literal["ms", "slot"] = "ms",
        ax: Axes | None = None,
    ) -> Axes:
        """Plot queued, in-flight and total outstanding useful payload.

        Args:
            trial: Zero-based result index.
            ue: Optional global UE ID; omitted with cell selects all UEs.
            cell: Optional serving-cell ID; mutually exclusive with ue.
            bin_slots: Positive slots per bin; each bin retains its last recorded sample.
            slot_range: Optional (start, stop) wall-clock slot window, stop excluded.
            time_unit: Horizontal axis in milliseconds or wall-clock slot boundaries.
            ax: Existing Matplotlib Axes, or None to create one plot.

        Returns:
            Matplotlib Axes showing recorded end-of-slot payload in bits. Values
            are buffer occupancy, not cumulative delivery. Samples retain their
            actual times without interpolation. The title identifies the slot
            window and bin width. TDD U/S slots are shaded for
            windows of at most 500 slots; wider windows label shading's omission.

        Raises:
            ValueError: History was not recorded or selection/window/binning is invalid.
            TypeError: ax is not a Matplotlib Axes.
            IndexError: The result index is outside the results.
        """
        return plotting._plot_traffic_profile_ax(
            self,
            kind="buffers",
            trial=trial,
            ue=ue,
            cell=cell,
            bin_slots=bin_slots,
            slot_range=slot_range,
            time_unit=time_unit,
            ax=ax,
        )

    def profile_data(
        self,
        *,
        trial: int = 0,
        ue: int | None = None,
        cell: int | None = None,
        bin_slots: int = 1,
        slot_range: tuple[int, int] | None = None,
    ) -> _ProfileData:
        """Return the numeric data used by the rate and buffer-state plots.

        Args:
            trial: Zero-based trial index; profiles require one trial.
            ue: Optional global UE ID.
            cell: Optional serving-cell ID, mutually exclusive with ue.
            bin_slots: Positive number of slots per rate bin.
            slot_range: Optional (start, stop) wall-clock slots, stop excluded.

        Returns:
            JSON-compatible slot/time bin edges, buffer sample slots and times
            in milliseconds, rates in Mbps and payload counts in bits. Rates
            use exact terminal-TB payloads, excluding padding and repeated
            attempts; unavailable delivery rates or configuration are None.
            Buffer counts use the final slot in each bin.

        Raises:
            IndexError: The trial index is invalid.
            ValueError: History is absent or selection/window/binning is invalid.
        """
        return _profile_data(
            self, trial=trial, ue=ue, cell=cell, bin_slots=bin_slots, slot_range=slot_range
        )

    def service_summary(
        self,
        *,
        trial: int | None = None,
        ue: int | None = None,
        cell: int | None = None,
        deadline_ms: float | None = None,
    ) -> _ServiceSummary:
        """Summarize a selected traffic population and its observation limits.

        Args:
            trial: Zero-based trial index, or None to pool all trials.
            ue: Optional global UE ID within each selected trial.
            cell: Optional serving-cell ID, mutually exclusive with ue.
            deadline_ms: Optional positive delivery deadline in milliseconds.

        Returns:
            JSON-compatible counts, fractions, payload bits and rates in bits/s
            over summed trial durations. Completion-latency and outstanding-age
            distributions give counts and p50/p95/p99/max in milliseconds, with
            None for empty samples. Deadline fractions include only arrivals
            observed for at least the deadline, even if a more recent file has
            already completed; recent arrivals are counted separately.

        Raises:
            IndexError: The trial index is invalid.
            ValueError: Selection, cell mapping or deadline is invalid.
        """
        return _service_summary(self, trial=trial, ue=ue, cell=cell, deadline_ms=deadline_ms)

    def plot_payload(
        self,
        *,
        trial: int | None = None,
        ue: int | None = None,
        cell: int | None = None,
        ax: Axes | None = None,
    ) -> Axes:
        """Plot acknowledged, discarded, queued and in-flight payload totals.

        Args:
            trial: Zero-based trial index, or None to pool files from all trials.
            ue: Optional global UE ID within each selected trial.
            cell: Optional serving-cell ID, mutually exclusive with ue; requires
                scheduling observations or history containing the cell mapping.
            ax: Existing Matplotlib Axes, or None to create one plot.

        Returns:
            Matplotlib Axes with payload totals in Mbit, annotated as percentages
            of arrived payload. The four categories conserve the selected arrival
            payload. No buffer history is required.

        Raises:
            IndexError: The trial is not a valid zero-based integer index.
            TypeError: ax is not a Matplotlib Axes.
            ValueError: Selection is invalid or a required cell mapping is absent.
        """
        return plotting._plot_traffic_payload_ax(self, trial=trial, ue=ue, cell=cell, ax=ax)

    def plot_deadline(
        self,
        *,
        deadline_ms: float,
        trial: int | None = None,
        ue: int | None = None,
        cell: int | None = None,
        ax: Axes | None = None,
    ) -> Axes:
        """Plot file counts meeting or missing a delivery deadline.

        Args:
            deadline_ms: Positive finite delivery deadline in milliseconds.
            trial: Zero-based trial index, or None to pool files from all trials.
            ue: Optional global UE ID within each selected trial.
            cell: Optional serving-cell ID, mutually exclusive with ue; requires
                scheduling observations or history containing the cell mapping.
            ax: Existing Matplotlib Axes, or None to create one plot.

        Returns:
            Matplotlib Axes with met, missed and too-recent file counts. The met
            fraction includes only arrivals observed for at least deadline_ms;
            more recent arrivals are excluded even if they already completed.
            No eligible arrivals produces an unavailable fraction. No buffer
            history is required.

        Raises:
            IndexError: The trial is not a valid zero-based integer index.
            TypeError: ax is not a Matplotlib Axes.
            ValueError: Selection, required cell mapping or deadline is invalid.
        """
        return plotting._plot_traffic_deadline_ax(
            self, deadline_ms=deadline_ms, trial=trial, ue=ue, cell=cell, ax=ax
        )

    def report(self, *, trial: SupportsIndex = 0) -> _TrafficReport:
        """Inspect one trial's files, associated TBs and recorded HARQ progress.

        Args:
            trial: Zero-based trial index supporting integer indexing; booleans are rejected.

        Returns:
            JSON-compatible dictionary with ``duration_s``, ``scheduling_observed``,
            ``totals``, ``files``, ``ues``, ``cells`` and ``transmissions``; the
            traffic guide defines each record. Every record of the same kind has
            the same keys; unavailable or inapplicable values are None.
            Payload is in bits, rates in bits/s, and ages in seconds. Reasons
            describe recorded decisions, not inferred causes. Nothing is printed.

        Raises:
            TypeError: The trial index is boolean or does not support integer indexing.
            IndexError: The trial index is outside the results.
        """
        return report_traffic(self, trial=trial)

    def completion_latencies(self) -> tuple[float, ...]:
        """Collect only successfully completed file latencies.

        Returns:
            Latencies in seconds in trial/file order. Failed and unfinished
            arrivals are excluded; ``summary`` retains their separate counts.
        """
        return tuple(
            file.latency for trial in self.files for file in trial if file.latency is not None
        )

    def outstanding_ages(self) -> tuple[float, ...]:
        """Collect ages of files with unresolved work at trial end.

        Returns:
            Seconds from original arrival to that trial's end, for files with
            queued or in-flight bits, including failed files with remaining work.
        """
        return tuple(
            duration - file.arrival_time
            for trial, duration in zip(self.files, self.trial_durations, strict=True)
            for file in trial
            if file.queued_bits or file.in_flight_bits
        )

    def completed_file_goodput(self) -> float:
        """Measure payload belonging to wholly completed files.

        Returns:
            Bits per second: original sizes of completed files divided by the
            sum of full trial durations. Padding and partial delivery are excluded.
        """
        return sum(
            file.size_bits for trial in self.files for file in trial if file.outcome == "completed"
        ) / sum(self.trial_durations)

    def delivered_payload_throughput(self) -> float:
        """Measure useful payload acknowledged across all file outcomes.

        Returns:
            Bits per second: acknowledged bits divided by the sum of full trial
            durations, including delivered portions of failed or unfinished files
            and excluding padding and repeated transmission attempts.
        """
        return sum(file.delivered_bits for trial in self.files for file in trial) / sum(
            self.trial_durations
        )

    def summary(self) -> _TrafficSummary:
        """Summarize arrival outcomes, disjoint bit totals and useful rates.

        Returns:
            Counts under ``arrived_files``, ``completed_files``, ``failed_files``
            and ``unfinished_files``; corresponding outcome ``*_fraction`` values
            use all arrived files as denominator, or ``None`` if none arrived.
            ``arrived_bits``, ``queued_bits``, ``in_flight_bits``, ``delivered_bits``
            and ``discarded_bits`` are exact integer payload totals.
            ``completed_file_goodput_bps`` and ``delivered_payload_throughput_bps``
            report the respective rates in bits per second.
        """
        counts = {"completed": 0, "failed": 0, "unfinished": 0}
        arrived_bits = queued_bits = in_flight_bits = delivered_bits = discarded_bits = 0
        completed_bits = 0
        for trial in self.files:
            for file in trial:
                outcome = file.outcome
                counts[outcome] += 1
                arrived_bits += file.size_bits
                queued_bits += file.queued_bits
                in_flight_bits += file.in_flight_bits
                delivered_bits += file.delivered_bits
                discarded_bits += file.discarded_bits
                if outcome == "completed":
                    completed_bits += file.size_bits

        arrived_files = sum(counts.values())
        duration = sum(self.trial_durations)
        return {
            "arrived_files": arrived_files,
            "completed_files": counts["completed"],
            "completed_fraction": counts["completed"] / arrived_files if arrived_files else None,
            "failed_files": counts["failed"],
            "failed_fraction": counts["failed"] / arrived_files if arrived_files else None,
            "unfinished_files": counts["unfinished"],
            "unfinished_fraction": counts["unfinished"] / arrived_files if arrived_files else None,
            "arrived_bits": arrived_bits,
            "queued_bits": queued_bits,
            "in_flight_bits": in_flight_bits,
            "delivered_bits": delivered_bits,
            "discarded_bits": discarded_bits,
            "completed_file_goodput_bps": completed_bits / duration,
            "delivered_payload_throughput_bps": delivered_bits / duration,
        }


def _validate_trial_files(files: Iterable[FileResult], duration: float) -> None:
    seen = set()
    for file in files:
        if not isinstance(file, FileResult):
            raise TypeError("each file record must be a FileResult")
        if file.file_id in seen:
            raise ValueError("file identifiers must be unique within a trial")
        seen.add(file.file_id)
        if file.arrival_time >= duration:
            raise ValueError("file arrival must precede the end of its trial")
        if file.completion_time is not None and file.completion_time > duration:
            raise ValueError("file completion cannot follow the end of its trial")


def _validated_scheduling(
    observations: Iterable[SchedulingSnapshot | None], num_trials: int
) -> tuple[SchedulingSnapshot | None, ...]:
    scheduling = tuple(observations)
    if scheduling and len(scheduling) != num_trials:
        raise ValueError("scheduling observations must align with trials")
    if any(item is not None and not isinstance(item, SchedulingSnapshot) for item in scheduling):
        raise TypeError("scheduling observations must be SchedulingSnapshot records")
    return scheduling


def _validated_slot_durations(
    slot_durations: Iterable[float | None], trial_durations: tuple[float, ...]
) -> tuple[float | None, ...]:
    slots = tuple(
        None if s is None else _finite_time(s, "slot_duration", positive=True)
        for s in slot_durations
    )
    if slots and (
        len(slots) != len(trial_durations)
        or any(s is not None and s > d for s, d in zip(slots, trial_durations, strict=True))
    ):
        raise ValueError("slot durations must align with trials and fit within them")
    return slots


def snapshot_traffic(
    payload_state: FilePayloadState,
    *,
    num_slots: int,
    slot_duration: float,
    history: TrafficHistory | None = None,
    context: TrafficContext | None = None,
) -> TrafficResults:
    """Project one link's payload ledger into detached per-file results.

    Args:
        payload_state: Traffic-owned file accounting for the completed run.
        num_slots: Positive integer number of wall-clock slots in the run.
        slot_duration: Positive finite wall-clock slot duration in seconds.
        history: Optional detached end-of-slot buffers for this link trial.
        context: Optional immutable traffic configuration snapshot for this trial.

    Returns:
        One trial of immutable file records and its full run duration. Successful
        reception in zero-based slot ``s`` completes at ``(s + 1) * slot_duration``.
        Only files already ingested by the ledger are included.

    Raises:
        ValueError: Run length, duration or file slot/time boundaries are invalid.
    """
    if isinstance(num_slots, bool) or not isinstance(num_slots, int) or num_slots < 1:
        raise ValueError("num_slots must be a positive integer")
    duration = _finite_time(slot_duration, "slot_duration", positive=True)
    records = []
    for progress in payload_state.file_snapshots():
        arrival = progress.arrival
        if arrival.available_slot >= num_slots or (
            progress.completion_slot is not None and progress.completion_slot >= num_slots
        ):
            raise ValueError("file slots must be within the run")
        if (arrival.slot, arrival.available_slot) != arrival_slots(arrival.arrival_time, duration):
            raise ValueError("file arrival time must match its arrival and availability slots")
        records.append(
            FileResult(
                file_id=arrival.file_id,
                ue_id=arrival.ue_id,
                arrival_time=arrival.arrival_time,
                arrival_slot=arrival.slot,
                available_slot=arrival.available_slot,
                size_bits=arrival.size_bits,
                queued_bits=progress.queued_bits,
                in_flight_bits=progress.in_flight_bits,
                delivered_bits=progress.delivered_bits,
                discarded_bits=progress.discarded_bits,
                completion_slot=progress.completion_slot,
                completion_time=(
                    None
                    if progress.completion_slot is None
                    else (progress.completion_slot + 1) * duration
                ),
            )
        )
    observations = payload_state.scheduling.snapshot()
    return TrafficResults(
        (tuple(records),),
        (num_slots * duration,),
        (observations,),
        (duration,),
        () if history is None else (history,),
        () if context is None else (context,),
    )

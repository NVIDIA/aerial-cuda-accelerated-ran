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

"""Inspect file payload, transport blocks and recorded scheduling decisions."""

from __future__ import annotations

import operator
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, fields
from typing import TYPE_CHECKING, Literal, SupportsIndex, TypedDict, cast

from .progress import UeServiceRecord
from .service_types import (
    PendingState,
    QueuedState,
    QueueWaitReason,
    RetryDeferralReason,
    TransmissionOutcome,
)

if TYPE_CHECKING:
    from .progress import SchedulingSnapshot, TransmissionProgress
    from .results import FileResult, TrafficResults


type _FilesByGroup = defaultdict[int, list[FileResult]]


class _TrafficTotals(TypedDict):
    arrived_files: int
    completed_files: int
    failed_files: int
    unfinished_files: int
    arrived_bits: int
    queued_bits: int
    in_flight_bits: int
    delivered_bits: int
    discarded_bits: int


class _TrafficSummary(_TrafficTotals):
    completed_fraction: float | None
    failed_fraction: float | None
    unfinished_fraction: float | None
    completed_file_goodput_bps: float
    delivered_payload_throughput_bps: float


class _TransmissionIdentity(TypedDict):
    ue_id: int
    process_id: int
    initial_slot: int


class _FileTransmissionRow(TypedDict):
    identity: _TransmissionIdentity
    bits: int
    outcome: TransmissionOutcome
    attempts_sent: int
    last_tx_slot: int | None
    next_retry_slot: int | None
    last_deferral_reason: RetryDeferralReason | None


class _TransmissionRow(TypedDict):
    identity: _TransmissionIdentity
    file_bits: tuple[tuple[int, int], ...]
    attempts_sent: int
    last_tx_slot: int | None
    outcome: TransmissionOutcome
    next_retry_slot: int | None
    due_dl_opportunities: int
    deferred_dl_opportunities: int
    max_due_wait_slots: int
    deferral_reasons: dict[RetryDeferralReason, int]
    last_deferral_reason: RetryDeferralReason | None
    retransmissions_sent: int
    pending: bool
    terminal_reason: Literal["terminal_nack"] | None
    tb_age_s: float | None
    pending_state: PendingState | None


class _FileRow(TypedDict):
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
    available_slot: int
    outcome: Literal["completed", "failed", "unfinished"]
    cell_id: int | None
    outstanding_age_s: float | None
    queued_ahead_bits: int
    queued_state: QueuedState | None
    transmissions: list[_FileTransmissionRow]
    ue_last_wait_reason: QueueWaitReason | None
    in_flight_state: Literal["unresolved_harq"] | None


class _UeRow(_TrafficTotals):
    ue_id: int
    cell_id: int | None
    backlogged_dl_slots: int | None
    eligible_dl_slots: int | None
    selected_dl_slots: int | None
    new_data_slots: int | None
    retry_slots: int | None
    waiting_reasons: dict[QueueWaitReason, int] | None
    last_wait_reason: QueueWaitReason | None
    last_observed_slot: int | None
    last_delivery_slot: int | None
    max_no_delivery_dl_slots: int | None
    delivered_bps: float


class _CellRow(_TrafficTotals):
    cell_id: int
    dl_slots: int | None
    occupied_prb_slots: int | None
    available_prb_slots: int | None
    first_queued_bits: int
    last_queued_bits: int
    peak_queued_bits: int
    offered_bps: float
    delivered_bps: float
    dl_prb_utilization: float | None
    queue_change_bits: int


class _TrafficReport(TypedDict):
    duration_s: float
    scheduling_observed: bool
    totals: _TrafficTotals
    files: list[_FileRow]
    ues: list[_UeRow]
    cells: list[_CellRow]
    transmissions: list[_TransmissionRow]


def report_traffic(results: TrafficResults, *, trial: SupportsIndex) -> _TrafficReport:
    """Build a JSON-compatible report for one trial without assigning speculative causes.

    Args:
        results: Detached file results and optional scheduling observations.
        trial: Zero-based trial index supporting integer indexing; booleans are rejected.

    Returns:
        JSON-compatible dictionary with ``duration_s``, ``scheduling_observed``,
        ``totals``, ``files``, ``ues``, ``cells`` and ``transmissions``. Record
        keys are consistent within each collection; unavailable observations
        and inapplicable states use None. Payload is in bits, rates in bits/s,
        and ages in seconds. The traffic guide defines the complete record schema.

    Raises:
        TypeError: The trial index is boolean or does not support integer indexing.
        IndexError: The trial index is outside the results.
    """
    if isinstance(trial, bool):
        raise TypeError("trial index must be a non-boolean integer")
    trial = operator.index(trial)
    if not 0 <= trial < len(results.files):
        raise IndexError("trial index is outside traffic results")
    files = results.files[trial]
    duration = results.trial_durations[trial]
    slot_duration = results.slot_durations[trial] if results.slot_durations else None
    snapshot = results.scheduling[trial] if results.scheduling else None
    ues = {} if snapshot is None else {ue.ue_id: ue for ue in snapshot.ues}
    transmissions, by_file = _transmission_rows(snapshot, duration, slot_duration)
    file_rows, per_ue, per_cell = _file_rows(files, ues, by_file, duration)
    return {
        "duration_s": duration,
        "scheduling_observed": snapshot is not None,
        "totals": _totals(files),
        "files": file_rows,
        "ues": _ue_rows(ues, per_ue, duration),
        "cells": _cell_rows(snapshot, per_cell, duration),
        "transmissions": transmissions,
    }


def _pending_state(
    tb: TransmissionProgress, duration: float, slot_duration: float | None
) -> PendingState | None:
    if tb.next_retry_slot is None:
        return "awaiting_retry_date"
    if slot_duration is None:
        return None
    return "retry_not_yet_due" if tb.next_retry_slot * slot_duration >= duration else "retry_due"


def _transmission_rows(
    snapshot: SchedulingSnapshot | None, duration: float, slot_duration: float | None
) -> tuple[list[_TransmissionRow], defaultdict[int, list[_FileTransmissionRow]]]:
    by_file: defaultdict[int, list[_FileTransmissionRow]] = defaultdict(list)
    transmissions: list[_TransmissionRow] = []
    for tb in () if snapshot is None else snapshot.transmissions:
        record = cast(_TransmissionRow, asdict(tb))
        record["deferral_reasons"] = dict(tb.deferral_reasons)
        record["retransmissions_sent"] = max(0, tb.attempts_sent - 1)
        record["pending"] = tb.outcome in {"pending", "retry"}
        record["terminal_reason"] = "terminal_nack" if tb.outcome == "drop" else None
        record["tb_age_s"] = (
            duration - tb.identity.initial_slot * slot_duration
            if record["pending"] and slot_duration is not None
            else None
        )
        record["pending_state"] = (
            _pending_state(tb, duration, slot_duration) if record["pending"] else None
        )
        transmissions.append(record)
        for file_id, bits in tb.file_bits:
            by_file[file_id].append(
                {
                    "identity": record["identity"],
                    "bits": bits,
                    "outcome": tb.outcome,
                    "attempts_sent": tb.attempts_sent,
                    "last_tx_slot": tb.last_tx_slot,
                    "next_retry_slot": tb.next_retry_slot,
                    "last_deferral_reason": tb.last_deferral_reason,
                }
            )
    return transmissions, by_file


def _queued_state(file: FileResult, queued_ahead: int) -> QueuedState | None:
    if not file.queued_bits:
        return None
    return "waiting_behind_queued_payload" if queued_ahead else "at_queue_head"


def _file_rows(
    files: Sequence[FileResult],
    ues: Mapping[int, UeServiceRecord],
    by_file: Mapping[int, list[_FileTransmissionRow]],
    duration: float,
) -> tuple[list[_FileRow], _FilesByGroup, _FilesByGroup]:
    rows: list[_FileRow] = []
    per_ue: _FilesByGroup = defaultdict(list)
    per_cell: _FilesByGroup = defaultdict(list)
    queued_prefix: defaultdict[int, int] = defaultdict(int)
    for file in files:
        ue = ues.get(file.ue_id)
        queued_ahead = queued_prefix[file.ue_id] if file.queued_bits else 0
        queued_prefix[file.ue_id] += file.queued_bits
        row = cast(_FileRow, asdict(file))
        row.update(
            outcome=file.outcome,
            cell_id=None if ue is None else ue.cell_id,
            outstanding_age_s=duration - file.arrival_time
            if file.queued_bits or file.in_flight_bits
            else None,
            queued_ahead_bits=queued_ahead,
            queued_state=_queued_state(file, queued_ahead),
            transmissions=by_file[file.file_id],
            ue_last_wait_reason=None if ue is None or not file.queued_bits else ue.last_wait_reason,
            in_flight_state="unresolved_harq" if file.in_flight_bits else None,
        )
        rows.append(row)
        per_ue[file.ue_id].append(file)
        if ue is not None:
            per_cell[ue.cell_id].append(file)
    return rows, per_ue, per_cell


def _ue_rows(
    ues: Mapping[int, UeServiceRecord], per_ue: Mapping[int, list[FileResult]], duration: float
) -> list[_UeRow]:
    rows: list[_UeRow] = []
    for ue_id in sorted(set(ues) | set(per_ue)):
        observation = ues.get(ue_id)
        row = cast(
            _UeRow,
            dict.fromkeys(field.name for field in fields(UeServiceRecord))
            if observation is None
            else asdict(observation),
        )
        totals = _totals(per_ue[ue_id])
        row.update(ue_id=ue_id, **totals)
        row["waiting_reasons"] = None if observation is None else dict(observation.waiting_reasons)
        row["delivered_bps"] = totals["delivered_bits"] / duration
        rows.append(row)
    return rows


def _cell_rows(
    snapshot: SchedulingSnapshot | None, per_cell: Mapping[int, list[FileResult]], duration: float
) -> list[_CellRow]:
    rows: list[_CellRow] = []
    for cell in () if snapshot is None else snapshot.cells:
        row = cast(_CellRow, asdict(cell))
        totals = _totals(per_cell[cell.cell_id])
        row.update(**totals)
        utilization = None
        if cell.available_prb_slots:
            assert cell.occupied_prb_slots is not None
            utilization = cell.occupied_prb_slots / cell.available_prb_slots
        row.update(
            offered_bps=totals["arrived_bits"] / duration,
            delivered_bps=totals["delivered_bits"] / duration,
            dl_prb_utilization=utilization,
            queue_change_bits=totals["queued_bits"] - cell.first_queued_bits,
        )
        rows.append(row)
    return rows


def _totals(files: Iterable[FileResult]) -> _TrafficTotals:
    records = tuple(files)
    return {
        "arrived_files": len(records),
        "completed_files": sum(f.outcome == "completed" for f in records),
        "failed_files": sum(f.outcome == "failed" for f in records),
        "unfinished_files": sum(f.outcome == "unfinished" for f in records),
        "arrived_bits": sum(f.size_bits for f in records),
        "queued_bits": sum(f.queued_bits for f in records),
        "in_flight_bits": sum(f.in_flight_bits for f in records),
        "delivered_bits": sum(f.delivered_bits for f in records),
        "discarded_bits": sum(f.discarded_bits for f in records),
    }

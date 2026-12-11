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

"""Detached file-service observations and summaries of completed scheduling history."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..harq.outcome import HarqOutcome
    from ..harq.transmission import HarqTransmissionId
    from .service_types import QueueWaitReason, RetryDeferralReason, TransmissionOutcome


def _increment[Reason: str](
    counts: tuple[tuple[Reason, int], ...], reason: Reason
) -> tuple[tuple[Reason, int], ...]:
    values = dict(counts)
    values[reason] = values.get(reason, 0) + 1
    return tuple(sorted(values.items()))


@dataclass(frozen=True, slots=True)
class UeServiceRecord:
    """Cumulative service observations for one UE, restricted to backlogged DL slots.

    Args:
        ue_id: Global UE identifier.
        cell_id: Serving cell identifier.
        backlogged_dl_slots: Observed DL slots with queued or in-flight payload.
        eligible_dl_slots: DL slots considering the UE, derived from scheduler
            history at result assembly, or None without that history.
        selected_dl_slots: DL slots selecting the UE as a candidate, or None
            without scheduler history.
        new_data_slots: DL slots scheduling at least one new TB, or None without
            scheduler history.
        retry_slots: DL slots scheduling at least one retry, or None without
            scheduler history.
        waiting_reasons: Counts of reasons for queued payload receiving no new TB.
        last_wait_reason: Reason for no new TB in the last backlogged DL slot,
            or None if new data was sent or no queued bytes were waiting.
        last_observed_slot: Last observed zero-based wall-clock slot.
        last_delivery_slot: Last successful reception slot, or None.
        max_no_delivery_dl_slots: Longest observed sequence of backlogged DL
            opportunities ending without payload delivery; U/S slots do not count.
    """

    ue_id: int
    cell_id: int
    backlogged_dl_slots: int = 0
    eligible_dl_slots: int | None = None
    selected_dl_slots: int | None = None
    new_data_slots: int | None = None
    retry_slots: int | None = None
    waiting_reasons: tuple[tuple[QueueWaitReason, int], ...] = ()
    last_wait_reason: QueueWaitReason | None = None
    last_observed_slot: int | None = None
    last_delivery_slot: int | None = None
    max_no_delivery_dl_slots: int = 0


@dataclass(frozen=True, slots=True)
class TransmissionProgress:
    """Transmission and deferral counts for a TB whose process ID may later be reused.

    Args:
        identity: UE, process and initial-transmission slot identifying this TB.
        file_bits: Pairs of file identifier and payload bits carried by this TB.
        attempts_sent: Actual transmissions with recorded reception outcomes,
            including the initial transmission; deferred opportunities are excluded.
        last_tx_slot: Most recent actual transmission slot, or None.
        outcome: Latest outcome: pending, retry, ack or drop.
        next_retry_slot: Current zero-based due slot, or None after terminal outcome.
        due_dl_opportunities: DL scheduling opportunities when the retry was due.
        deferred_dl_opportunities: Due opportunities without an actual transmission.
        max_due_wait_slots: Maximum wall-clock lateness relative to a retry's due slot.
        deferral_reasons: Counts per scheduling reason.
        last_deferral_reason: Latest deferral reason, cleared when a retry is sent.
    """

    identity: HarqTransmissionId
    file_bits: tuple[tuple[int, int], ...]
    attempts_sent: int = 0
    last_tx_slot: int | None = None
    outcome: TransmissionOutcome = "pending"
    next_retry_slot: int | None = None
    due_dl_opportunities: int = 0
    deferred_dl_opportunities: int = 0
    max_due_wait_slots: int = 0
    deferral_reasons: tuple[tuple[RetryDeferralReason, int], ...] = ()
    last_deferral_reason: RetryDeferralReason | None = None


@dataclass(frozen=True, slots=True)
class CellServiceRecord:
    """Queue observations and frequency occupancy derived from scheduler history.

    Args:
        cell_id: Global cell identifier.
        dl_slots: DL slots including idle slots, or None without scheduler history.
        occupied_prb_slots: Distinct occupied physical PRBs summed over DL slots,
            derived at result assembly, or None without scheduler history.
        available_prb_slots: Schedulable physical PRBs summed over DL slots,
            or None without scheduler history.
        first_queued_bits: Queue size before the first observed scheduling decision.
        last_queued_bits: Queue size before the last observed scheduling decision.
        peak_queued_bits: Largest queue size before scheduling.
    """

    cell_id: int
    dl_slots: int | None = None
    occupied_prb_slots: int | None = None
    available_prb_slots: int | None = None
    first_queued_bits: int = 0
    last_queued_bits: int = 0
    peak_queued_bits: int = 0


@dataclass(frozen=True, slots=True)
class SchedulingSnapshot:
    """Detached observations for one trial; memory grows by UE, cell and committed TB.

    Args:
        ues: UE counters, ordered by global UE identifier.
        cells: Cell counters, ordered by cell identifier.
        transmissions: TB records in commit order, including terminal outcomes.
    """

    ues: tuple[UeServiceRecord, ...] = ()
    cells: tuple[CellServiceRecord, ...] = ()
    transmissions: tuple[TransmissionProgress, ...] = ()


class SchedulingProgress:
    """Accumulate reporting observations without changing scheduling or payload state.

    Args:
        num_ues: Number of global UE identifiers in the link.
    """

    def __init__(self, num_ues: int) -> None:
        """Initialize empty counters without allocating a per-slot history."""
        self.num_ues = num_ues
        self._ues: dict[int, UeServiceRecord] = {}
        self._cells: dict[int, CellServiceRecord] = {}
        self._transmissions: dict[HarqTransmissionId, TransmissionProgress] = {}
        self._no_delivery = [0] * num_ues
        self._active: set[int] = set()

    def assign_cells(self, cells: tuple[int, ...]) -> None:
        """Associate all UEs with cells, including those that have not received traffic.

        Args:
            cells: Serving cell IDs in global UE order.

        Returns:
            None. Initializes missing UE counters without counting opportunities.
        """
        for ue, cell in enumerate(cells):
            self._ues.setdefault(ue, UeServiceRecord(ue, cell))

    def register(
        self, identity: HarqTransmissionId, file_bits: tuple[tuple[int, int], ...]
    ) -> None:
        """Record a new TB's immutable file association.

        Args:
            identity: Canonical TB identity, including its initial slot.
            file_bits: File identifiers and integer payload sizes in bits.

        Returns:
            None. Repeated registration of the same identity leaves counters intact.
        """
        self._transmissions.setdefault(identity, TransmissionProgress(identity, file_bits))

    def observe_ue(
        self,
        *,
        slot: int,
        ue: int,
        cell: int,
        wait_reason: QueueWaitReason | None,
    ) -> None:
        """Count one backlogged DL opportunity, before transmission outcomes are known.

        Args:
            slot: Zero-based wall-clock slot.
            ue: Global UE identifier with queued or in-flight bits.
            cell: Serving cell identifier.
            wait_reason: Reason for queued bits receiving no new TB, or None.

        Returns:
            None. Updates compact per-UE counters.
        """
        previous = self._ues.get(ue, UeServiceRecord(ue, cell))
        self._active.add(ue)
        self._ues[ue] = replace(
            previous,
            cell_id=cell,
            backlogged_dl_slots=previous.backlogged_dl_slots + 1,
            waiting_reasons=previous.waiting_reasons
            if wait_reason is None
            else _increment(previous.waiting_reasons, wait_reason),
            last_wait_reason=wait_reason,
            last_observed_slot=slot,
        )

    def observe_cell(self, *, cell: int, queued_bits: int) -> None:
        """Retain exact pre-scheduling queue sizes for one cell.

        Args:
            cell: Global cell identifier.
            queued_bits: Cell-wide queued payload bits before scheduling consumes them.

        Returns:
            None. Updates one cell's cumulative counters.
        """
        previous = self._cells.get(cell, CellServiceRecord(cell, first_queued_bits=queued_bits))
        self._cells[cell] = replace(
            previous,
            last_queued_bits=queued_bits,
            peak_queued_bits=max(previous.peak_queued_bits, queued_bits),
        )

    def observe_retry(
        self,
        identity: HarqTransmissionId,
        *,
        slot: int,
        due_slot: int,
        reason: RetryDeferralReason | None,
    ) -> None:
        """Count one due retry opportunity, distinguishing transmission from deferral.

        Args:
            identity: Identity of the pending TB.
            slot: Current zero-based DL slot.
            due_slot: Original due date of the next unattempted retry.
            reason: Deferral reason, or None when this retry is scheduled.

        Returns:
            None. Updates lateness and deferral counts, never attempts sent.
        """
        previous = self._transmissions[identity]
        self._transmissions[identity] = replace(
            previous,
            next_retry_slot=due_slot,
            due_dl_opportunities=previous.due_dl_opportunities + 1,
            deferred_dl_opportunities=previous.deferred_dl_opportunities + int(reason is not None),
            max_due_wait_slots=max(previous.max_due_wait_slots, slot - due_slot),
            deferral_reasons=previous.deferral_reasons
            if reason is None
            else _increment(previous.deferral_reasons, reason),
            last_deferral_reason=reason,
        )

    def record_outcome(self, outcome: HarqOutcome) -> None:
        """Count an actual reception once and retain its terminal disposition.

        Args:
            outcome: Receiver outcome associated with an already registered TB.

        Returns:
            None. Updates transmission count and last successful UE delivery.

        Raises:
            ValueError: Outcomes are out of order or conflict within the same slot.
        """
        self.prepare_outcomes((outcome,))()

    def prepare_outcomes(self, outcomes: tuple[HarqOutcome, ...]) -> Callable[[], None]:
        """Validate reception observations without changing reporting state.

        Args:
            outcomes: Reception outcomes for registered TBs in transmission order.

        Returns:
            Callable[[], None]: Publish only the affected TB and UE records once,
                when the corresponding payload outcome batch commits.

        Raises:
            KeyError: An outcome refers to an unregistered TB.
            ValueError: Outcomes are out of order or conflict within one slot.
        """
        transmissions = {}
        ues = {}
        for outcome in outcomes:
            identity = outcome.transmission
            previous = transmissions.get(identity, self._transmissions[identity])
            if previous.last_tx_slot is not None and outcome.slot <= previous.last_tx_slot:
                if outcome.slot == previous.last_tx_slot and outcome.kind == previous.outcome:
                    continue
                raise ValueError("HARQ reporting outcomes must follow transmission order")
            transmissions[identity] = replace(
                previous,
                attempts_sent=previous.attempts_sent + 1,
                last_tx_slot=outcome.slot,
                outcome=outcome.kind,
                next_retry_slot=None,
                last_deferral_reason=None,
            )
            if outcome.kind == "ack" and identity.ue_id in self._ues:
                ues[identity.ue_id] = replace(
                    self._ues[identity.ue_id], last_delivery_slot=outcome.slot
                )

        def commit() -> None:
            self._transmissions.update(transmissions)
            self._ues.update(ues)

        return commit

    def finish_slot(
        self, slot: int, pending: tuple[tuple[HarqTransmissionId, int | None], ...]
    ) -> None:
        """Close one DL opportunity after HARQ feedback and retry-date updates.

        Args:
            slot: Zero-based completed DL slot.
            pending: Live TB identities and their next retry dates after reception.

        Returns:
            None. Updates due dates and consecutive backlogged opportunities
            without delivery; idle intervals reset the latter count.
        """
        for identity, due in pending:
            self._transmissions[identity] = replace(
                self._transmissions[identity], next_retry_slot=due
            )
        for ue in range(self.num_ues):
            if ue not in self._active:
                self._no_delivery[ue] = 0
                continue
            record = self._ues[ue]
            self._no_delivery[ue] = (
                0 if record.last_delivery_slot == slot else self._no_delivery[ue] + 1
            )
            self._ues[ue] = replace(
                record,
                max_no_delivery_dl_slots=max(
                    record.max_no_delivery_dl_slots, self._no_delivery[ue]
                ),
            )
        self._active.clear()

    def snapshot(self) -> SchedulingSnapshot:
        """Detach the current reporting state.

        Returns:
            Immutable UE, cell and TB records; later observations cannot change them.
        """
        return SchedulingSnapshot(
            tuple(self._ues[key] for key in sorted(self._ues)),
            tuple(self._cells[key] for key in sorted(self._cells)),
            tuple(self._transmissions.values()),
        )

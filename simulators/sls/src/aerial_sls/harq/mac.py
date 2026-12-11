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

"""Shared Medium Access Control (MAC) state machine for Chase and IR HARQ."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Literal, TypedDict

import torch

from .history import allocation_history_records
from .outcome import PrepareHarqOutcomes, _capture_outcomes
from .protocol import HarqClassification, HarqStepInput
from .transmission import HarqTransmissionId, record_transmission, validate_transmission

if TYPE_CHECKING:
    from ..state import HarqState, ScheduleState


class _TransmissionParameters(TypedDict):
    rank: int
    mcs: int
    coded_tbs: float
    payload_bits: float


# A process key pairs the global UE ID with its HARQ process ID.
type _ProcessKey = tuple[int, int]
type _ScheduledTransmissions = dict[_ProcessKey, tuple[int, _TransmissionParameters]]
type _TransmissionIdentities = dict[_ProcessKey, HarqTransmissionId]
type _AllocationsByProcess = dict[_ProcessKey, list[int]]


def current_retry_due_slot(harq: HarqState, ue: int, process: int) -> int | None:
    """Read the due slot of a process's next unattempted retry.

    Args:
        harq: Shared HARQ process state.
        ue: Global UE index.
        process: HARQ process index within the UE.

    Returns:
        Zero-based wall-clock slot, or ``None`` if no retry date is assigned.

    Raises:
        ValueError: The attempt count does not identify a retained retry opportunity.
    """
    attempt = int(harq.num_attempts[ue, process])
    if attempt == 0:
        return None
    index = attempt - 1
    if not 0 <= index < harq.retransmission_slots.shape[-1]:
        raise ValueError("pending HARQ process has no remaining retransmission opportunity")
    date = int(harq.retransmission_slots[ue, process, index])
    return date if date >= 0 else None


def pending_processes(harq: HarqState, ue: int, slot: int) -> list[int]:
    """Return occupied processes whose next retry is due or overdue.

    Only the next unattempted retry determines eligibility; later precomputed
    dates do not create additional opportunities before that retry is sent.

    Args:
        harq: Shared HARQ process state, read without modification.
        ue: Global UE index whose occupied processes are checked.
        slot: Current zero-based engine slot index.

    Returns:
        Process IDs with an assigned retry date at or before ``slot``, ordered
        by ascending retry date, then ascending process ID. Processes with no
        assigned retry are excluded.

    Raises:
        ValueError: An occupied process's attempt count does not identify a
            remaining retry opportunity.
    """
    due = []
    for process in harq.process_occupied[ue].nonzero(as_tuple=True)[0].tolist():
        date = current_retry_due_slot(harq, ue, process)
        if date is not None and date <= slot:
            due.append((date, process))
    return [process for _, process in sorted(due)]


def prepare_harq_for_scheduling(
    harq: HarqState,
    ue_ids: list[int] | range,
    slot: int,
    *,
    enabled: bool,
) -> None:
    """Select due or overdue retries, then an available process for new data.

    Args:
        harq: Shared HARQ state; only slot-local selections are modified.
        ue_ids: Global UE indices to consider in this scheduling pass.
        slot: Current zero-based wall-clock slot.
        enabled: Whether retransmissions are enabled.

    Returns:
        None. Writes due processes in retry-date and process-ID order, up to
        the per-UE slot limit, and selects a free process when space remains.
        Excess retries retain their due dates and remain pending.

    Raises:
        ValueError: A pending process has no remaining retry opportunity.
    """
    harq.due_processes.fill_(-1)
    harq.new_process.fill_(-1)
    harq.scheduling_prepared = True
    max_due = harq.due_processes.shape[1]
    for ue in ue_ids:
        due = pending_processes(harq, ue, slot)[:max_due] if enabled else []
        if due:
            harq.due_processes[ue, : len(due)] = torch.tensor(
                due, dtype=torch.long, device=harq.due_processes.device
            )
        if len(due) < max_due:
            process = harq.first_free_process(ue)
            if process is not None:
                harq.new_process[ue] = process


def _validate_fixed_allocations(harq: HarqState, tb_allocations: _AllocationsByProcess) -> None:
    """Require every transmitted fixed-grid retry to retain its complete PRBG mask."""
    for (ue, process), indices in tb_allocations.items():
        if int(harq.num_attempts[ue, process]) == 0:
            continue
        original = harq.allocation_mask[ue, process]
        assigned = torch.zeros_like(original)
        assigned[indices] = True
        if not torch.equal(assigned, original):
            raise ValueError("fixed-grid HARQ must retransmit the complete original allocation")


def _scheduled_transmissions(
    harq: HarqState, schedule: ScheduleState, slot: int
) -> tuple[
    _ScheduledTransmissions,
    _TransmissionIdentities,
    _AllocationsByProcess,
]:
    """Validate TBs in schedule order before any persistent HARQ state is changed."""
    occupied = schedule.served_ues != -1
    transmissions = {}
    identities = {}
    tb_allocations = {}
    payload = schedule.tbs if schedule.payload_bits is None else schedule.payload_bits
    indices = occupied.nonzero(as_tuple=True)
    coded_sizes = schedule.tbs[:, 0][indices].tolist()
    payload_sizes = coded_sizes if payload is schedule.tbs else payload[:, 0][indices].tolist()
    allocation_rows = zip(
        indices[0].tolist(),
        indices[2].tolist(),
        schedule.served_ues[indices].tolist(),
        schedule.served_processes[indices].tolist(),
        schedule.rank[:, 0][indices].tolist(),
        schedule.mcs[:, 0][indices].tolist(),
        coded_sizes,
        payload_sizes,
        strict=True,
    )
    for (
        cell,
        allocation,
        ue_value,
        process_value,
        rank,
        mcs,
        coded_tbs,
        payload_bits,
    ) in allocation_rows:
        ue = int(ue_value)
        process = int(process_value)
        if process < 0:
            raise ValueError("a scheduled UE requires a valid HARQ process")
        key = ue, process
        tb_allocations.setdefault(key, []).append(allocation)
        parameters: _TransmissionParameters = {
            "rank": int(rank),
            "mcs": int(mcs),
            "coded_tbs": float(coded_tbs),
            "payload_bits": float(payload_bits),
        }
        if key in transmissions:
            if transmissions[key] != (cell, parameters):
                raise ValueError(
                    "all allocations of one HARQ TB must share a cell, rank, MCS, "
                    "coded TBS, and payload size"
                )
            continue
        validate_transmission(harq, ue, process, **parameters)
        transmissions[key] = cell, parameters
        if harq.allocation_history is not None:
            initial_slot = int(harq.initial_slot[ue, process])
            identities[key] = HarqTransmissionId(
                ue, process, slot if initial_slot < 0 else initial_slot
            )

    return transmissions, identities, tb_allocations


def commit_harq_schedule(
    harq: HarqState,
    schedule: ScheduleState,
    *,
    slot: int,
) -> None:
    """Validate the completed schedule, then commit TB parameters and resources.

    Args:
        harq: Shared HARQ state receiving selected transmission parameters.
        schedule: Completed downlink schedule indexed by cell, spatial position
            and allocation, with transport-block fields on an additional TB axis.
        slot: Current zero-based wall-clock slot.

    Returns:
        None. Reserves selected processes, records dynamic allocation history
        when present, and ends the scheduling preparation phase.

    Raises:
        ValueError: The slot, process identity or transmission parameters are
            invalid, or a fixed-grid retry omits or changes an original PRBG.
    """
    if slot < 0:
        raise ValueError("a HARQ transmission requires a nonnegative slot")
    transmissions, identities, tb_allocations = _scheduled_transmissions(harq, schedule, slot)

    if harq.allocation_history is None:
        _validate_fixed_allocations(harq, tb_allocations)

    records = (
        allocation_history_records(schedule, identities)
        if harq.allocation_history is not None
        else ()
    )
    if harq.allocation_history is not None:
        harq.allocation_history.validate(*records)
    for (ue, process), (_, parameters) in transmissions.items():
        record_transmission(harq, ue, process, slot=slot, **parameters)
    if harq.allocation_history is not None:
        harq.allocation_history.record(*records)
    harq.scheduling_prepared = False


def next_eligible_slot(
    pattern: tuple[str, ...],
    direction: Literal["dl", "ul"],
    nominal_slot: int,
) -> int:
    """Return the first eligible zero-based wall-clock slot."""
    if direction not in {"dl", "ul"}:
        raise ValueError(f"invalid HARQ direction {direction!r}")
    if not pattern:
        raise ValueError("HARQ slot pattern must not be empty")
    invalid = set(pattern) - {"D", "U", "S"}
    if invalid:
        raise ValueError(f"invalid slot type(s) in HARQ pattern: {sorted(invalid)}")
    required = "D" if direction == "dl" else "U"
    if required not in pattern:
        raise ValueError(f"HARQ pattern has no {direction}-eligible slot")
    for deferred in range(len(pattern)):
        slot = nominal_slot + deferred
        if pattern[slot % len(pattern)] == required:
            return slot
    raise AssertionError("eligible HARQ slot was not found")


def retry_dates(
    transmission_slot: int,
    count: int,
    *,
    retx_delay: int,
    pattern: tuple[str, ...] | None,
    direction: Literal["dl", "ul"],
) -> list[int]:
    """Generate future retry dates after an actual transmission.

    Args:
        transmission_slot: Zero-based wall-clock slot of the transmission.
        count: Nonnegative number of future retry opportunities.
        retx_delay: Minimum delay in wall-clock slots before each retry.
        pattern: TDD slot types, or ``None`` for fixed-delay FDD timing.
        direction: Link direction used to select eligible TDD slots.

    Returns:
        Zero-based retry slots, excluding ``transmission_slot``. Dates are
        chained from each preceding opportunity, advancing by ``retx_delay``
        before selecting the next eligible TDD slot. Zero opportunities
        returns an empty list.
    """
    if pattern is None:
        return [transmission_slot + retx_delay * attempt for attempt in range(1, count + 1)]
    dates = []
    previous = transmission_slot
    for _ in range(count):
        previous = next_eligible_slot(pattern, direction, previous + retx_delay)
        dates.append(previous)
    return dates


def step_uplink_harq(
    harq: HarqState,
    *,
    ue: int,
    process: int | None,
    allocation: int,
    slot: int,
    rank: int,
    mcs: int,
    nack: bool,
    n_attempts: int,
    coded_tbs: float,
    payload_bits: float,
    sinr: torch.Tensor,
    max_retrans: int,
) -> float:
    """Update the legacy uplink lifecycle, which reserves new processes on first NACK."""
    if process is not None:
        validate_transmission(
            harq,
            ue,
            process,
            rank=rank,
            mcs=mcs,
            coded_tbs=coded_tbs,
            payload_bits=payload_bits,
        )
    if nack and n_attempts < max_retrans:
        if process is None:
            process = harq.first_free_process(ue)
        if process is None:
            return 0.0
        record_transmission(
            harq,
            ue,
            process,
            slot=slot,
            rank=rank,
            mcs=mcs,
            coded_tbs=coded_tbs,
            payload_bits=payload_bits,
        )
        rows, cols = sinr.shape
        harq.allocation_mask[ue, process].zero_()
        harq.allocation_mask[ue, process, allocation] = True
        harq.num_attempts[ue, process] = n_attempts + 1
        harq.sinr_buffer[ue, process].zero_()
        harq.sinr_buffer[ue, process, :rows, :cols] = sinr
        harq.sinr_rows[ue, process] = rows
        harq.sinr_cols[ue, process] = cols
        return 0.0
    if process is not None:
        harq.release_process(ue, process)
    return 0.0 if nack else payload_bits


def find_next_avail_harq_process(harq_vec: torch.Tensor) -> int | None:
    """First free HARQ process (0-based index) or None if all occupied."""
    free = (harq_vec.reshape(-1) == 0).nonzero(as_tuple=True)[0]
    if free.numel() == 0:
        return None
    return int(free[0])


def classify_harq(
    ue_id: int,
    harq: HarqState,
    slot: int,
    *,
    n_alloc: int,
) -> HarqClassification:
    """Classify one UE's HARQ status and allocate processes when needed."""
    avail = harq.process_occupied[ue_id]
    occupied = (avail != 0).nonzero(as_tuple=True)[0]
    cnt = 0
    procs: list[int] = []
    for cind0 in occupied.tolist():
        tx_slots = harq.retransmission_slots[ue_id, cind0]
        if bool(((tx_slots >= 0) & (tx_slots == slot)).any()):
            cnt += 1
            procs.append(cind0)  # 0-based process id

    retx_alloc = [0] * n_alloc

    if cnt == 0:
        return _classify_new(ue_id, harq, avail, retx_alloc)
    if cnt == 1:
        return _classify_one_retx(ue_id, harq, avail, procs, retx_alloc)
    if cnt == 2:
        return _classify_two_retx(ue_id, harq, procs, n_alloc, retx_alloc)
    raise ValueError(f"HARQ cnt > 2 unsupported (got {cnt}).")


def _classify_new(
    ue_id: int,
    harq: HarqState,
    avail: torch.Tensor,
    retx_alloc: list[int],
) -> HarqClassification:
    """cnt==0: reserve a fresh HARQ process (status 1)."""
    num_proc_out = find_next_avail_harq_process(avail)
    if num_proc_out is not None:
        harq.process_occupied[ue_id, num_proc_out] = True
        return HarqClassification(status=1, active_processes=[num_proc_out], retx_alloc=retx_alloc)
    return HarqClassification(status=1, active_processes=[], retx_alloc=retx_alloc)


def _classify_one_retx(
    ue_id: int,
    harq: HarqState,
    avail: torch.Tensor,
    procs: list[int],
    retx_alloc: list[int],
) -> HarqClassification:
    """cnt==1: one pending retx plus a freshly reserved process (status 2)."""
    num_proc_out = find_next_avail_harq_process(avail)
    if num_proc_out is not None:
        harq.process_occupied[ue_id, num_proc_out] = True
        return HarqClassification(
            status=2, active_processes=[procs[0], num_proc_out], retx_alloc=retx_alloc
        )
    return HarqClassification(status=2, active_processes=[procs[0]], retx_alloc=retx_alloc)


def _classify_two_retx(
    ue_id: int,
    harq: HarqState,
    procs: list[int],
    n_alloc: int,
    retx_alloc: list[int],
) -> HarqClassification:
    """cnt==2: two pending retxs, no new reservation (status 3)."""
    for ia in range(n_alloc):
        if bool(harq.allocation_mask[ue_id, procs[0], ia]):
            retx_alloc[ia] = 1
        elif bool(harq.allocation_mask[ue_id, procs[1], ia]):
            retx_alloc[ia] = 2
    return HarqClassification(status=3, active_processes=procs, retx_alloc=retx_alloc)


def step_harq(
    harq: HarqState,
    inputs: list[HarqStepInput],
    *,
    retx_delay: int,
    max_retrans: int,
    pattern: tuple[str, ...] | None = None,
    direction: Literal["dl", "ul"] = "dl",
    prepare_outcomes: PrepareHarqOutcomes | None = None,
) -> list[float]:
    """Prepare and commit HARQ and optional payload updates for a reception batch.

    Args:
        harq: Shared HARQ process state, updated in place.
        inputs: Receiver decisions for distinct processes in one wall-clock slot.
        retx_delay: Minimum delay in wall-clock slots before a retransmission.
        max_retrans: Maximum retransmissions after the initial attempt.
        pattern: TDD slot types, or ``None`` for fixed-delay FDD timing.
        direction: Link direction used to select eligible TDD retry slots.
        prepare_outcomes: Optional outcome-batch callback returning a commit
            function. See [HarqModel.step][aerial_sls.harq.protocol.HarqModel.step]
            for the callback contract.

    Returns:
        Delivered payload bits per input, excluding padding; zero for every NACK.

    Raises:
        ValueError: An input changes retained TB parameters, or an outcome
            batch repeats a process, has an invalid slot, or lacks a committed TB.
    """
    if not inputs:
        return []

    if prepare_outcomes is not None:
        outcomes = _capture_outcomes(harq, inputs, max_retrans=int(max_retrans))
        commit_harq = _prepare_tracked_step(
            harq, inputs, int(max_retrans), retx_delay, pattern, direction
        )
        commit_payload = prepare_outcomes(outcomes)
        commit_harq()
        commit_payload()
        return _delivered_tbs(inputs, len(inputs), int(max_retrans))

    for entry in inputs:
        if int(harq.initial_slot[entry.uu, entry.cp]) >= 0:
            validate_transmission(
                harq,
                entry.uu,
                entry.cp,
                rank=entry.ri_harq,
                mcs=entry.mcs_ue,
                coded_tbs=entry.coded_tbs,
                payload_bits=entry.payload_bits,
            )

    max_retrans = int(max_retrans)
    n = len(inputs)

    uu_t = torch.tensor(
        [e.uu for e in inputs], dtype=torch.long, device=harq.process_occupied.device
    )
    cp_t = torch.tensor(
        [e.cp for e in inputs], dtype=torch.long, device=harq.process_occupied.device
    )
    natt_t = torch.tensor(
        [e.n_attempts for e in inputs], dtype=torch.long, device=harq.process_occupied.device
    )
    is_nack_t = torch.tensor([bool(e.is_harq) for e in inputs], device=harq.process_occupied.device)
    below_max_t = natt_t < max_retrans
    nack_t = is_nack_t & below_max_t
    ack_t = (~is_nack_t) & below_max_t
    max_t = ~below_max_t
    first_nack_t = nack_t & (natt_t == 0)

    _apply_nack_counts(harq, uu_t, cp_t, nack_t)
    _apply_first_nack(
        harq,
        inputs,
        uu_t,
        cp_t,
        first_nack_t,
        retx_delay,
        max_retrans,
        pattern,
        direction,
    )
    _store_nack_sinr(harq, inputs, nack_t)
    _release_finished(harq, inputs, ack_t | max_t)
    return _delivered_tbs(inputs, n, max_retrans)


def _prepare_tracked_step(
    harq: HarqState,
    inputs: list[HarqStepInput],
    max_retrans: int,
    retx_delay: int,
    pattern: tuple[str, ...] | None,
    direction: Literal["dl", "ul"],
) -> Callable[[], None]:
    """Stage only affected retry values after validating committed identities."""
    writes: list[tuple[torch.Tensor, torch.Tensor]] = []
    released = []
    for entry in inputs:
        if not entry.is_harq or entry.n_attempts >= max_retrans:
            released.append((entry.uu, entry.cp))
            continue
        _prepare_retry_writes(harq, entry, writes, max_retrans, retx_delay, pattern, direction)

    def commit() -> None:
        for target, value in writes:
            target.copy_(value)
        harq.release_processes(released)

    return commit


def _prepare_retry_writes(
    harq: HarqState,
    entry: HarqStepInput,
    writes: list[tuple[torch.Tensor, torch.Tensor]],
    max_retrans: int,
    retx_delay: int,
    pattern: tuple[str, ...] | None,
    direction: Literal["dl", "ul"],
) -> None:
    """Validate and materialize one retry without modifying its process."""
    ue, process = entry.uu, entry.cp

    def stage(target: torch.Tensor, value: torch.Tensor | list[int] | int) -> None:
        prepared = torch.empty_like(target)
        prepared.copy_(torch.as_tensor(value, dtype=target.dtype, device=target.device))
        writes.append((target, prepared))

    stage(harq.num_attempts[ue, process], harq.num_attempts[ue, process] + 1)
    if entry.n_attempts == 0:
        dates = retry_dates(
            entry.slot, max_retrans, retx_delay=retx_delay, pattern=pattern, direction=direction
        )
        stage(harq.retransmission_slots[ue, process], dates)
        mask = harq.allocation_mask[ue, process].clone()
        for allocation in entry.prb_inds:
            if not 0 <= allocation < mask.numel():
                raise ValueError("HARQ allocation index is outside the nominal grid")
            mask[allocation] = True
        writes.append((harq.allocation_mask[ue, process], mask))

    rows, cols = entry.sinr_f.shape
    target = harq.sinr_buffer[ue, process, :rows, :cols]
    if target.shape != entry.sinr_f.shape:
        raise ValueError("HARQ SINR samples exceed the process buffer")
    stage(target, entry.sinr_f)
    stage(harq.sinr_rows[ue, process], rows)
    stage(harq.sinr_cols[ue, process], cols)


def _apply_nack_counts(
    harq: HarqState,
    uu_t: torch.Tensor,
    cp_t: torch.Tensor,
    nack_t: torch.Tensor,
) -> None:
    """Increment attempt count for all NACKs (vectorized)."""
    if nack_t.any():
        nack_idx = nack_t.nonzero(as_tuple=True)[0]
        harq.num_attempts[uu_t[nack_idx], cp_t[nack_idx]] += 1


def _apply_first_nack(
    harq: HarqState,
    inputs: list[HarqStepInput],
    uu_t: torch.Tensor,
    cp_t: torch.Tensor,
    first_nack_t: torch.Tensor,
    retx_delay: int,
    max_retrans: int,
    pattern: tuple[str, ...] | None,
    direction: Literal["dl", "ul"],
) -> None:
    """First-NACK path: n_attempts was 0 → now 1 (vectorized)."""
    if not first_nack_t.any():
        return
    fn_idx = first_nack_t.nonzero(as_tuple=True)[0]
    fn_uu = uu_t[fn_idx]
    fn_cp = cp_t[fn_idx]
    due_slots = retry_dates(
        inputs[0].slot,
        max_retrans,
        retx_delay=retx_delay,
        pattern=pattern,
        direction=direction,
    )
    tx_base = torch.tensor(
        due_slots, dtype=harq.retransmission_slots.dtype, device=harq.retransmission_slots.device
    )
    harq.retransmission_slots[fn_uu, fn_cp, :] = tx_base.unsqueeze(0).expand(fn_idx.numel(), -1)
    for i in fn_idx.tolist():
        e = inputs[int(i)]
        record_transmission(
            harq,
            e.uu,
            e.cp,
            slot=e.slot,
            rank=e.ri_harq,
            mcs=e.mcs_ue,
            coded_tbs=e.coded_tbs,
            payload_bits=e.payload_bits,
        )
        for i_prbg in e.prb_inds:
            harq.allocation_mask[e.uu, e.cp, i_prbg] = True


def _store_nack_sinr(
    harq: HarqState,
    inputs: list[HarqStepInput],
    nack_t: torch.Tensor,
) -> None:
    """SINR store for all NACKs (per-entry; shapes vary by UE rank)."""
    for i in nack_t.nonzero(as_tuple=True)[0].tolist():
        e = inputs[int(i)]
        rows, cols = e.sinr_f.shape
        harq.sinr_buffer[e.uu, e.cp, :rows, :cols] = e.sinr_f
        harq.sinr_cols[e.uu, e.cp] = cols
        harq.sinr_rows[e.uu, e.cp] = rows


def _release_finished(
    harq: HarqState,
    inputs: list[HarqStepInput],
    finished_t: torch.Tensor,
) -> None:
    """Release on ACK and max retransmissions (per-entry)."""
    for i in finished_t.nonzero(as_tuple=True)[0].tolist():
        harq.release_process(inputs[int(i)].uu, inputs[int(i)].cp)


def _delivered_tbs(
    inputs: list[HarqStepInput],
    n: int,
    max_retrans: int,
) -> list[float]:
    """Delivered TBS per input entry."""
    delivered = [0.0] * n
    for i, e in enumerate(inputs):
        if e.n_attempts >= max_retrans:
            delivered[i] = 0.0 if e.is_harq else e.payload_bits
        elif not e.is_harq:
            delivered[i] = e.payload_bits
    return delivered

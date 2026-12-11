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

"""Write finalized transport blocks and joint frequency-dependent precoders."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from ...harq.transmission import transmission_identity
from ...state import FrequencyInstance

if TYPE_CHECKING:
    from ...harq.history import HarqAllocationHistory
    from ...state import HarqState
    from ..model import CellScheduleContext, PriorityResult
    from .frequency_evaluation import FrequencyLayoutEvaluation
    from .group_evaluation import AllocationEvaluation
    from .groups import AllocationGroup, AllocationMember
    from .scheduler import TimeDomainSchedOutput
    from .tb_eval import TransportBlockEvaluation


def write_allocations(
    context: CellScheduleContext,
    result: PriorityResult[TimeDomainSchedOutput],
    finalized: FrequencyLayoutEvaluation,
) -> None:
    """Write one MCS/TBS per process across its retained allocations.

    Each allocation repeats its members' whole-TB values; reception and HARQ
    accounting group them by UE/process. New payload is budgeted once per TB.
    Retransmissions preserve their original rank, MCS, TBS and payload, and
    never consume the new-data buffer. Tracked file payload remains queued until
    the runtime commits the final HARQ transmission parameters. Empty groups leave
    no schedule entry. Transmission values and allocation compatibility are
    validated before replacing the cell's schedule or changing payload budgets.

    Args:
        context: Cell identity, parameters, and link state containing the
            destination schedule, HARQ process state, and traffic buffers.
        result: UE candidates in time-domain queue order, with available
            payload in bits in the aligned ``buffer_bits`` tensor.
        finalized: Final allocation groups with aligned joint evaluations and
            one whole-TB estimate per new transport block.

    Returns:
        None. Replaces this cell's schedule, including physical PRB ranges and
        frequency-dependent precoders. For NFB traffic, reduces the
        slot-local ``result.buffer_bits`` by each new TB's payload. Link traffic
        buffers are consumed here only on legacy paths without a payload ledger.

    Raises:
        ValueError: Whole-TB estimates have not been calculated, the finalized
            groups exceed schedule capacity, estimates are inconsistent or unusable, or
            retransmission metadata disagrees with retained HARQ state.
    """
    assert result.buffer_bits is not None
    link, cell = context.link, context.cell
    schedule = link.schedule
    values, payloads = _validate_transmissions(context, result, finalized)

    assert schedule.prb_start is not None
    assert schedule.prb_length is not None
    assert schedule.payload_bits is not None
    assert schedule.frequency_instances is not None
    schedule.clear_cell(cell)
    for group_index, (group, evaluation) in enumerate(
        zip(finalized.layout.groups, finalized.allocations, strict=True)
    ):
        if not group.members:
            continue
        assert evaluation is not None
        schedule.prb_start[cell, group_index] = group.prb_start
        schedule.prb_length[cell, group_index] = group.prb_length
        for position, member in enumerate(group.members):
            mcs, tbs, payload = values[member.ue_id, member.process_id]
            schedule.served_ues[cell, position, group_index] = member.ue_id
            schedule.served_processes[cell, position, group_index] = member.process_id
            schedule.rank[cell, 0, position, group_index] = member.rank
            schedule.mcs[cell, 0, position, group_index] = mcs
            schedule.tbs[cell, 0, position, group_index] = tbs
            schedule.payload_bits[cell, 0, position, group_index] = payload
        first = 0
        for overlap in group.frequency_overlaps:
            stop = first + overlap.prb_length
            precoder = evaluation.precoder[first:stop]
            schedule.frequency_instances[cell].append(
                FrequencyInstance(group_index, overlap.prb_start, overlap.prb_length, precoder)
            )
            first = stop
    if context.params.traffic_model:
        for (ue, _), (row, payload) in payloads.items():
            if link.traffic.payload_state is None:
                link.traffic.consume_bits(ue, payload)
            result.buffer_bits[row] -= payload


def _validate_transmissions(
    context: CellScheduleContext,
    result: PriorityResult[TimeDomainSchedOutput],
    state: FrequencyLayoutEvaluation,
) -> tuple[
    dict[tuple[int, int], tuple[int, float, float]],
    dict[tuple[int, int], tuple[int, float]],
]:
    """Resolve and validate every TB before mutating schedule or traffic state."""
    if state.new_tb_evaluations is None:
        raise ValueError("whole-TB estimates must be calculated before writeback")
    schedule = context.link.schedule
    if len(state.layout.groups) > schedule.served_ues.shape[-1]:
        raise ValueError("baseline scheduler allocation count exceeds writeback capacity")
    new_tb_evaluations = {(tb.ue_id, tb.process_id): tb for tb in state.new_tb_evaluations}
    if len(new_tb_evaluations) != len(state.new_tb_evaluations):
        raise ValueError("final writeback requires one estimate per new transport block")
    payloads = {}
    values = {}
    groups_by_process = {}
    originals: dict[tuple[int, int], list[tuple[HarqAllocationHistory, int]]] = {}
    for group_index in sorted(
        range(len(state.layout.groups)), key=lambda index: state.layout.groups[index].prb_start
    ):
        group = state.layout.groups[group_index]
        evaluation = state.allocations[group_index]
        if not group.members:
            continue
        _validate_allocation(context, group, evaluation)
        for member in group.members:
            key = member.ue_id, member.process_id
            groups_by_process.setdefault(key, []).append(group_index)
            location = f"UE {member.ue_id} process {member.process_id} group_index {group_index}"
            try:
                if member.harq is not None:
                    values[key], original = _retransmission_values(
                        context.link.harq, member, group.prb_length
                    )
                    originals.setdefault(key, []).append(original)
                else:
                    values[key] = _new_tb_values(
                        result, member, new_tb_evaluations.get(key), group_index
                    )
                    payloads[key] = member.queue_index, values[key][2]
            except ValueError as exc:
                raise ValueError(f"{location}: {exc}") from exc
            mcs, tbs, payload = values[key]
            if mcs < 0 or not math.isfinite(tbs) or tbs <= 0 or not 0 < payload <= tbs:
                raise ValueError(
                    f"{location}: final writeback requires usable transport-block values"
                )

    _validate_complete_processes(new_tb_evaluations, originals, groups_by_process, payloads)
    return values, payloads


def _retransmission_values(
    harq: HarqState, member: AllocationMember, prb_length: int
) -> tuple[tuple[int, float, float], tuple[HarqAllocationHistory, int]]:
    """Resolve fixed TB values and the original allocation for a retransmission.

    Returns:
        ``((mcs, coded_tbs, payload_bits), (history, allocation_index))``.

    Raises:
        ValueError: Identity, rank, or allocation metadata does not match the
            retained HARQ process and its original resource record.
    """
    key = member.ue_id, member.process_id
    identity = member.harq
    assert identity is not None
    if (identity.ue_id, identity.process_id) != key:
        raise ValueError(
            f"HARQ identity belongs to UE {identity.ue_id} process {identity.process_id}"
        )
    if harq.allocation_history is None:
        raise ValueError("HARQ allocation history is unavailable")
    transmission = harq.allocation_history.get(identity)
    if transmission is None:
        raise ValueError("original HARQ allocation record is missing")
    current_identity = transmission_identity(harq, *key)
    if current_identity != identity:
        raise ValueError(
            f"HARQ identity is stale: initial slot {identity.initial_slot} differs from "
            f"current initial slot {current_identity.initial_slot}"
        )
    rank = int(harq.rank[key])
    if member.rank != rank:
        raise ValueError(f"retransmission rank {member.rank} differs from original rank {rank}")
    index = member.original_allocation_index
    if index is None:
        raise ValueError("original_allocation_index is missing")
    if not 0 <= index < len(transmission.allocations):
        raise ValueError(
            f"original_allocation_index {index} is outside [0, {len(transmission.allocations)})"
        )
    original_width = transmission.allocations[index].prb_length
    if prb_length != original_width:
        raise ValueError(
            f"retransmission width {prb_length} PRBs differs from original width "
            f"{original_width} PRBs at original_allocation_index {index}"
        )
    values = int(harq.mcs[key]), float(harq.coded_tbs[key]), float(harq.payload_bits[key])
    return values, (transmission, index)


def _new_tb_values(
    result: PriorityResult[TimeDomainSchedOutput],
    member: AllocationMember,
    tb: TransportBlockEvaluation | None,
    group_index: int,
) -> tuple[int, float, float]:
    """Resolve supported TB values and buffered payload without consuming data.

    Returns:
        ``(mcs, coded_tbs, payload_bits)`` for the entire new transport block.

    Raises:
        ValueError: The whole-TB estimate is missing or misaligned, or the
            buffered demand cannot supply a positive payload.
    """
    if tb is None:
        raise ValueError("whole-TB estimate is missing")
    if tb.rank != member.rank:
        raise ValueError(f"new-data rank {member.rank} differs from estimated rank {tb.rank}")
    if group_index not in tb.group_indices:
        raise ValueError(f"whole-TB estimate does not include this group: {tb.group_indices}")
    assert result.buffer_bits is not None
    demand = float(result.buffer_bits[member.queue_index])
    payload = min(demand, tb.supported_tbs)
    if math.isnan(demand) or payload <= 0:
        raise ValueError("new-data writeback requires a positive buffered payload")
    return tb.supported_mcs, tb.supported_tbs, payload


def _validate_allocation(
    context: CellScheduleContext, group: AllocationGroup, evaluation: AllocationEvaluation | None
) -> None:
    """Check joint precoder dimensions against the destination schedule."""
    schedule = context.link.schedule
    if evaluation is None or evaluation.group != group:
        raise ValueError("every occupied allocation requires an aligned joint evaluation")
    if len(group.members) > schedule.served_ues.shape[1]:
        raise ValueError("baseline scheduler allocation exceeds UE writeback capacity")
    expected_shape = (
        group.prb_length,
        context.params.num_antenna_ports_report,
        sum(member.rank for member in group.members),
    )
    if evaluation.precoder.shape != expected_shape or not bool(
        torch.isfinite(evaluation.precoder).all()
    ):
        raise ValueError("joint precoders must match the allocation's frequency and layer axes")


def _validate_complete_processes(
    new_tb_evaluations: dict[tuple[int, int], TransportBlockEvaluation],
    originals: dict[tuple[int, int], list[tuple[HarqAllocationHistory, int]]],
    groups_by_process: dict[tuple[int, int], list[int]],
    payloads: dict[tuple[int, int], tuple[int, float]],
) -> None:
    """Check process completeness using allocations collected in physical frequency order."""
    if set(new_tb_evaluations) != set(groups_by_process) - set(originals):
        raise ValueError("final estimates must match the scheduled new transport blocks")
    for records in originals.values():
        original = records[0][0]
        if any(record != original for record, _ in records) or [
            index for _, index in records
        ] != list(range(len(original.allocations))):
            raise ValueError("HARQ writeback requires every original allocation in order")
    for key, tb in new_tb_evaluations.items():
        if tuple(groups_by_process[key]) != tb.group_indices:
            raise ValueError("new-data writeback requires the complete estimated allocation range")
    if len({ue for ue, _ in payloads}) != len(payloads):
        raise ValueError(
            "the baseline scheduler permits at most one new transport block per UE per slot"
        )

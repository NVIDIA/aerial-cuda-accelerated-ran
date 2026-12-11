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

"""Construct contiguous single-user allocations from an ordered candidate list."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING

import torch

from ...shared._validation import require_int_at_least
from .frequency import NominalAllocationOverlap, nominal_overlaps

if TYPE_CHECKING:
    from collections.abc import Callable

    from ...harq.transmission import HarqTransmissionId


@dataclass(frozen=True)
class AllocationMember:
    """One UE/process contribution to an allocation, before joint evaluation.

    `queue_index` locates this UE's TDS estimates; `ue_id` is global.
    `bits_per_prb` is a sizing density, not a finalized transport block size.
    New data takes its estimates from TDS. For a retransmission, `harq` identifies
    the TB in shared process state and `original_allocation_index` identifies its
    allocation within that TB; `bits_per_prb` is unused and zero. Both metadata
    fields must be absent for new data and present for a retransmission.
    """

    ue_id: int
    queue_index: int
    process_id: int
    rank: int
    bits_per_prb: float
    harq: HarqTransmissionId | None = None
    original_allocation_index: int | None = None

    def __post_init__(self) -> None:
        """Require complete retransmission metadata and an unused sizing density."""
        if (self.harq is None) != (self.original_allocation_index is None):
            raise ValueError("harq and original_allocation_index must be set together")
        if self.harq is not None:
            require_int_at_least("original_allocation_index", self.original_allocation_index, 0)
            if self.bits_per_prb != 0:
                raise ValueError("bits_per_prb must be zero for a retransmission")


@dataclass(frozen=True)
class AllocationGroup:
    """One positive physical-PRB range with at most one entry per UE."""

    prb_start: int
    prb_length: int
    members: tuple[AllocationMember, ...]
    frequency_overlaps: tuple[NominalAllocationOverlap, ...]

    def __post_init__(self) -> None:
        """Validate the PRB bounds and unique UE membership."""
        require_int_at_least("prb_start", self.prb_start, 0)
        require_int_at_least("prb_length", self.prb_length, 1)
        if len({member.ue_id for member in self.members}) != len(self.members):
            raise ValueError("each allocation must have at most one entry per UE")


@dataclass(frozen=True)
class FrequencyLayout:
    """Immutable slot-local groups; pruning may leave empty groups at fixed PRBs.

    This layout owns no link state and does not commit a transmission.
    Groups must lie within the positive scheduled bandwidth and cannot overlap;
    gaps and unordered groups are allowed, and their order is preserved.
    Later stages replace records when membership or PRB extents change.
    `deferred_harq` identifies whole processes omitted from this slot's layout;
    their persistent state and retry timing remain the HARQ controller's concern.
    """

    groups: tuple[AllocationGroup, ...]
    max_rbs_scheduled: int
    deferred_harq: tuple[HarqTransmissionId, ...] = ()

    def __post_init__(self) -> None:
        """Validate bandwidth, containment, and non-overlapping allocation ranges."""
        require_int_at_least("max_rbs_scheduled", self.max_rbs_scheduled, 1)
        ranges = []
        for group in self.groups:
            end = group.prb_start + group.prb_length
            if end > self.max_rbs_scheduled:
                raise ValueError("allocation ranges must end within max_rbs_scheduled")
            ranges.append((group.prb_start, end))
        if any(left[1] > right[0] for left, right in pairwise(sorted(ranges))):
            raise ValueError("allocation ranges must not overlap")

    @property
    def occupied_prbs(self) -> int:
        """Number of physical PRBs occupied by the nonoverlapping groups."""
        return sum(group.prb_length for group in self.groups if group.members)


def estimate_su_rates(
    rank_one_tbs: torch.Tensor,
    *,
    allocation_size_rbs: int,
) -> torch.Tensor:
    """Average rank-one TBS over the band to estimate bits per physical PRB.

    All nominal allocations contribute equally, including zero-TBS entries.

    Args:
        rank_one_tbs: Finite, nonnegative ``(UE, allocation)`` rank-one TDS
            estimates in bits, including OLLA, with a nonempty allocation axis.
            Floating inputs retain their precision; integers use float32.
        allocation_size_rbs: Positive integer size of each nominal allocation
            in physical PRBs.

    Returns:
        torch.Tensor: ``(UE,)`` bits per physical PRB on the input device, in
        its floating computation dtype; this does not select a final MCS or TBS.

    Raises:
        ValueError: If the allocation size, estimate shape, or values are invalid.
    """
    require_int_at_least("allocation_size_rbs", allocation_size_rbs, 1)
    if rank_one_tbs.ndim != 2 or rank_one_tbs.shape[1] == 0:
        raise ValueError("rank-one TBS must have shape (UE, allocation) with a nonempty band")
    if bool((~torch.isfinite(rank_one_tbs) | (rank_one_tbs < 0)).any()):
        raise ValueError("rank-one TBS must be finite and nonnegative")
    real_dtype = rank_one_tbs.dtype if rank_one_tbs.is_floating_point() else torch.float32
    return rank_one_tbs.to(real_dtype).mean(dim=1) / allocation_size_rbs


def _initial_layout_end(layout: FrequencyLayout | None, max_rbs_scheduled: int) -> int:
    """Validate an ordered prefix from PRB 0 and return its exclusive end."""
    if layout is None:
        return 0
    if layout.max_rbs_scheduled != max_rbs_scheduled:
        raise ValueError("HARQ and new-data layouts must use the same scheduled bandwidth")
    end = 0
    for group in layout.groups:
        if group.prb_start != end:
            raise ValueError(
                "initial_layout groups must form an ordered contiguous prefix starting at PRB 0"
            )
        end = group.prb_start + group.prb_length
    return end


def _validate_su_sizing(demand: float, density: float) -> None:
    """Require nonnegative buffer demand and finite SU sizing density."""
    if math.isnan(demand) or demand < 0:
        raise ValueError("buffer demand must be nonnegative, with +inf for full buffer")
    if not math.isfinite(density):
        raise ValueError("SU sizing density must be finite")


def _validate_su_inputs(
    fields: tuple[torch.Tensor, ...], max_rbs_scheduled: int, allocation_size_rbs: int
) -> None:
    """Validate band geometry and aligned candidate shapes before layout state."""
    require_int_at_least("max_rbs_scheduled", max_rbs_scheduled, 1)
    require_int_at_least("allocation_size_rbs", allocation_size_rbs, 1)
    if max_rbs_scheduled % allocation_size_rbs:
        raise ValueError("the scheduled band must contain whole nominal allocations")
    ue_ids = fields[0]
    if ue_ids.ndim != 1 or any(field.shape != ue_ids.shape for field in fields):
        raise ValueError("SU layout inputs must have matching (UE,) shapes")


def _validate_su_selection(
    selected: AllocationGroup,
    proposed: AllocationGroup,
    *,
    keep_start: bool,
    prb_end_limit: int,
    allocation_size_rbs: int,
    max_rbs_scheduled: int,
) -> None:
    """Require a selected range to retain the candidate and matching grid overlaps."""
    end = selected.prb_start + selected.prb_length
    if (
        selected.members != proposed.members
        or selected.prb_start < proposed.prb_start
        or end > prb_end_limit
        or (keep_start and selected.prb_start != proposed.prb_start)
        or selected.frequency_overlaps
        != nominal_overlaps(
            selected.prb_start,
            selected.prb_length,
            allocation_size_rbs=allocation_size_rbs,
            max_rbs_scheduled=max_rbs_scheduled,
        )
    ):
        raise ValueError("SU selection must preserve the candidate and its allowed range")


def _select_candidate_group(
    member: AllocationMember,
    demand: float,
    free_ranges: list[tuple[int, int]],
    ue_end: int | None,
    *,
    allocation_size_rbs: int,
    max_rbs_scheduled: int,
    select_group: Callable[[AllocationGroup, bool, int], AllocationGroup] | None,
) -> tuple[int, AllocationGroup] | None:
    """Try free ranges in frequency order, retaining an existing UE's endpoint."""
    keep_start = ue_end is not None
    for index, (start, stop) in enumerate(free_ranges):
        if keep_start and start != ue_end:
            continue
        width = (
            math.ceil(min(demand / member.bits_per_prb, stop - start))
            if member.bits_per_prb > 0
            else 1
        )
        proposed = AllocationGroup(
            start,
            width,
            (member,),
            nominal_overlaps(
                start,
                width,
                allocation_size_rbs=allocation_size_rbs,
                max_rbs_scheduled=max_rbs_scheduled,
            ),
        )
        selected = proposed if select_group is None else select_group(proposed, keep_start, stop)
        if not selected.members:
            continue
        _validate_su_selection(
            selected,
            proposed,
            keep_start=keep_start,
            prb_end_limit=stop,
            allocation_size_rbs=allocation_size_rbs,
            max_rbs_scheduled=max_rbs_scheduled,
        )
        return index, selected
    return None


def build_su_layout(
    ue_ids: torch.Tensor,
    process_ids: torch.Tensor,
    buffer_bits: torch.Tensor,
    bits_per_prb: torch.Tensor,
    *,
    max_rbs_scheduled: int,
    allocation_size_rbs: int,
    initial_layout: FrequencyLayout | None = None,
    select_group: Callable[[AllocationGroup, bool, int], AllocationGroup] | None = None,
) -> FrequencyLayout:
    """Allocate rank-one new-data groups in queue order without changing link state.

    All UE axes follow the same candidate queue; identifiers use integer
    tensors. Process ID -1 means no free process. The caller has already
    applied the UE candidate limit; each usable entry receives at most one
    group until the band is full. Candidates try free ranges in frequency order.
    Range selection runs before reserving PRBs, so a shortened or rejected group
    leaves those PRBs available to later candidates. A UE already present can
    only extend the end of its contiguous range. Positive infinite demand means
    full buffer. Restored groups are preserved without applying range selection.

    Args:
        ue_ids: Global UE identifiers shaped ``(candidate UE,)`` in queue order.
        process_ids: New-data process identifiers in the same order; -1 skips a UE.
        buffer_bits: Available payload in bits, shaped ``(candidate UE,)``.
        bits_per_prb: Estimated bits per physical PRB in the same queue order.
            Zero-density finite candidates start at one PRB when ``select_group``
            is supplied, so exact-width selection can test their feasibility.
        max_rbs_scheduled: Positive physical PRB count for the scheduled band.
        allocation_size_rbs: Physical PRBs per nominal frequency allocation.
        initial_layout: Restored groups forming an ordered, contiguous prefix
            from PRB 0, using the same scheduled bandwidth; ``None`` starts empty.
        select_group: Optional selection function receiving a provisional group,
            whether its start must remain fixed for UE contiguity, and the
            exclusive end PRB of the free range. It may shorten or widen the
            group within that range, retaining its members and matching nominal
            overlaps, or return an empty group to reject it. ``None`` accepts
            the complete provisional range.

    Returns:
        Frequency-ordered groups and the initial layout's deferred HARQ identities.
        Inputs, traffic buffers and persistent HARQ state are unchanged.

    Raises:
        ValueError: Bandwidth, input shapes, demand, sizing density, the initial
            prefix or a selected range is invalid.
    """
    fields = (ue_ids, process_ids, buffer_bits, bits_per_prb)
    _validate_su_inputs(fields, max_rbs_scheduled, allocation_size_rbs)

    start = _initial_layout_end(initial_layout, max_rbs_scheduled)
    groups = list(initial_layout.groups) if initial_layout is not None else []
    ue_ends = {
        member.ue_id: group.prb_start + group.prb_length
        for group in groups
        for member in group.members
    }
    free_ranges = [(start, max_rbs_scheduled)] if start < max_rbs_scheduled else []
    for row, (ue, process, demand, density) in enumerate(
        zip(*(field.tolist() for field in fields), strict=True)
    ):
        _validate_su_sizing(demand, density)
        if process < 0 or demand == 0 or density < 0:
            continue
        if density == 0 and (select_group is None or not math.isfinite(demand)):
            continue
        if not free_ranges:
            break
        member = AllocationMember(int(ue), row, int(process), rank=1, bits_per_prb=density)
        selection = _select_candidate_group(
            member,
            demand,
            free_ranges,
            ue_ends.get(ue),
            allocation_size_rbs=allocation_size_rbs,
            max_rbs_scheduled=max_rbs_scheduled,
            select_group=select_group,
        )
        if selection is None:
            continue
        index, selected = selection
        start, stop = free_ranges[index]
        end = selected.prb_start + selected.prb_length
        groups.append(selected)
        free_ranges[index : index + 1] = [
            (first, last)
            for first, last in ((start, selected.prb_start), (end, stop))
            if first < last
        ]
        ue_ends[ue] = end
    deferred = initial_layout.deferred_harq if initial_layout is not None else ()
    return FrequencyLayout(
        tuple(sorted(groups, key=lambda group: group.prb_start)), max_rbs_scheduled, deferred
    )

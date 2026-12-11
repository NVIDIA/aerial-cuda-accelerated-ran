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

"""Select usable contiguous single-user ranges before joint evaluation."""

from __future__ import annotations

import math
from dataclasses import replace
from itertools import pairwise
from typing import TYPE_CHECKING

import torch

from .frequency import nominal_overlaps
from .rank_evaluation import prb_channel

if TYPE_CHECKING:
    from collections.abc import Iterator

    from ..model import CellScheduleContext, PriorityResult
    from .frequency import NominalAllocationOverlap
    from .groups import AllocationGroup, FrequencyLayout
    from .scheduler import TimeDomainSchedOutput


def select_su_layout(
    context: CellScheduleContext,
    result: PriorityResult[TimeDomainSchedOutput],
    layout: FrequencyLayout,
) -> FrequencyLayout:
    """Select usable contiguous ranges in an existing layout without allocating gaps.

    A supported complete range is retained. Otherwise, a rank-one new-data SU
    group is shortened to its best supported contiguous subrange, or becomes an
    empty group if no range is usable. HARQ, multi-user and higher-rank groups
    are preserved. A new-data range beside another process of the same UE keeps
    its starting PRB to preserve contiguity.

    Args:
        context: Cell inputs supplying PHY tables, target BLER and link adaptation.
        result: Time-domain results whose rank estimates follow the candidate
            queue; each member's ``queue_index`` addresses that UE axis.
        layout: Provisional physical PRB groups and their nominal-grid overlaps.

    Returns:
        A layout with selected or empty groups in the original group order,
        preserving scheduled bandwidth and deferred HARQ identities. No schedule,
        traffic buffer or persistent HARQ state is modified.

    Raises:
        ValueError: PHY inputs are invalid or the selected layout is invalid.
    """
    groups = []
    for group in layout.groups:
        keep_start = any(
            other is not group
            and any(m.ue_id == member.ue_id for m in other.members for member in group.members)
            for other in layout.groups
        )
        groups.append(select_su_group(context, result, group, keep_start=keep_start))
    return replace(layout, groups=tuple(groups))


def select_su_group(
    context: CellScheduleContext,
    result: PriorityResult[TimeDomainSchedOutput],
    group: AllocationGroup,
    *,
    keep_start: bool = False,
    prb_end_limit: int | None = None,
) -> AllocationGroup:
    """Select a supported SU range before its PRBs are reserved.

    Args:
        context: Cell inputs supplying PHY tables, target BLER and link adaptation.
        result: Queue-aligned rank estimates addressed by the member's queue index.
            With ``prb_end_limit``, ``buffer_bits`` supplies queued bits per
            UE, using positive infinity for full-buffer traffic.
        group: Provisional physical range and nominal-frequency overlaps. Only
            rank-one new-data SU groups are changed; other groups pass through.
        keep_start: Require the selected range to start at the original PRB,
            for a UE whose new transmission extends an existing allocation.
        prb_end_limit: Index of the first PRB beyond the free interval.
            Finite payloads may widen toward this bound during initialization.
            ``None`` restricts selection to the provisional group.

    Returns:
        A supported range, or the original range with no members if unusable.
        With ``prb_end_limit`` and finite demand, retain the selected range
        if its TBS suffices; otherwise try widths from one PRB to the usable free
        interval's width, stopping at the first that fits. If none fits, keep the
        largest supported TBS, preferring the shorter width on ties. Without the
        exact-width search, selection keeps a supported
        complete group or its highest-TBS subrange, with ties favoring the lowest
        frequency. No payload or link state is modified.

    Raises:
        ValueError: PHY inputs or the free interval bound are invalid.
    """
    if len(group.members) != 1 or group.members[0].harq is not None or group.members[0].rank != 1:
        return group
    if prb_end_limit is not None and not (
        group.prb_start + group.prb_length <= prb_end_limit <= context.params.max_rbs_scheduled
    ):
        raise ValueError("the free interval must contain the provisional SU group")
    member = group.members[0]
    estimates = result.policy_state.rank_estimates
    channel = prb_channel(estimates, member.queue_index, group)[..., :1]
    sinr = estimates.sinr[member.queue_index, 0].flatten(0, 1)[
        group.prb_start : group.prb_start + group.prb_length, :1
    ]
    selected = _select_su_range(
        context, group.frequency_overlaps, channel, sinr, keep_start=keep_start
    )
    chosen = replace(group, members=())
    if selected is not None:
        first, stop, _ = selected
        overlaps = group.frequency_overlaps[first:stop]
        chosen = replace(
            group,
            prb_start=overlaps[0].prb_start,
            prb_length=sum(overlap.prb_length for overlap in overlaps),
            frequency_overlaps=overlaps,
        )
    if prb_end_limit is None:
        return chosen
    assert result.buffer_bits is not None
    demand = float(result.buffer_bits[member.queue_index])
    if not math.isfinite(demand):
        return chosen
    selected_tbs = selected[2] if selected is not None else 0.0
    if selected_tbs >= demand:
        return chosen
    return _search_su_widths(
        context, result, chosen if chosen.members else group, prb_end_limit, demand, selected_tbs
    )


def _search_su_widths(
    context: CellScheduleContext,
    result: PriorityResult[TimeDomainSchedOutput],
    group: AllocationGroup,
    prb_end_limit: int,
    demand: float,
    selected_tbs: float,
) -> AllocationGroup:
    """Try consecutive widths without assuming TBS increases with bandwidth."""
    p = context.params
    assert p.phy is not None
    row = group.members[0].queue_index
    estimates = result.policy_state.rank_estimates
    channel = estimates.effective_channel[row].flatten(0, 1)[
        group.prb_start : prb_end_limit, ..., :1
    ]
    power = channel.abs().square().sum(dim=(-2, -1))
    unusable = ((power <= 0) | ~torch.isfinite(power)).nonzero().flatten()
    max_width = int(unusable[0]) if unusable.numel() else prb_end_limit - group.prb_start
    if max_width == 0:
        return replace(group, members=())
    sinr = estimates.sinr[row, 0].flatten(0, 1)[group.prb_start : group.prb_start + max_width, :1]
    _, tbs = context.illa.prefix_sinr_to_mcs_to_tbs(sinr, p.phy, target_bler=p.target_bler_pdsch)
    if group.prb_length <= max_width:
        tbs[group.prb_length - 1] = selected_tbs
    fitting = (tbs >= demand).nonzero().flatten()
    index = int(fitting[0]) if fitting.numel() else int(tbs.argmax())
    if float(tbs[index]) <= 0:
        return replace(group, members=())
    width = index + 1
    overlaps = nominal_overlaps(
        group.prb_start,
        width,
        allocation_size_rbs=p.scheduler_allocation_size_rbs,
        max_rbs_scheduled=p.max_rbs_scheduled,
    )
    return replace(group, prb_length=width, frequency_overlaps=overlaps)


def _select_su_range(
    context: CellScheduleContext,
    overlaps: tuple[NominalAllocationOverlap, ...],
    channel: torch.Tensor,
    sinr: torch.Tensor,
    *,
    keep_start: bool = False,
) -> tuple[int, int, float] | None:
    """Keep a supported full range, otherwise select a contiguous usable subset.

    Returns:
        Inclusive-start and exclusive-end indices into ``overlaps`` and the
        supported TBS in bits, or ``None`` when no range supports a transmission.
    """
    power = channel.abs().square().sum(dim=(-2, -1))
    usable_prbs = (power > 0) & torch.isfinite(power)
    bounds = [0]
    for overlap in overlaps:
        bounds.append(bounds[-1] + overlap.prb_length)
    usable = torch.stack([usable_prbs[first:stop].all() for first, stop in pairwise(bounds)])
    count = len(overlaps)
    if bool(usable.all()):
        mcs, tbs = _evaluate_su_range(context, overlaps, sinr)
        if int(mcs) >= 0:
            return 0, count, float(tbs)

    best = None
    best_tbs = 0.0
    for start, end in _candidate_su_ranges(usable.tolist(), keep_start=keep_start):
        if start == 0 and end == count:
            continue
        mcs, tbs = _evaluate_su_range(
            context, overlaps[start:end], sinr[bounds[start] : bounds[end]]
        )
        if int(mcs) >= 0 and float(tbs) > best_tbs:
            best = start, end, float(tbs)
            best_tbs = float(tbs)
    return best


def _usable_overlap_runs(usable: list[bool]) -> Iterator[tuple[int, int]]:
    """Yield contiguous supported overlap runs in ascending frequency order."""
    first = 0
    count = len(usable)
    while first < count:
        if not usable[first]:
            first += 1
            continue
        stop = first + 1
        while stop < count and usable[stop]:
            stop += 1
        yield first, stop
        first = stop


def _candidate_su_ranges(usable: list[bool], *, keep_start: bool) -> Iterator[tuple[int, int]]:
    """Yield subranges in the original start-first, descending-end tie order."""
    for first, stop in _usable_overlap_runs(usable):
        for start in range(first, stop):
            if keep_start and start != 0:
                continue
            for end in range(stop, start, -1):
                yield start, end


def _evaluate_su_range(
    context: CellScheduleContext,
    overlaps: tuple[NominalAllocationOverlap, ...],
    sinr: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select one MCS and TBS using the exact overlap widths and their SINR samples."""
    assert context.params.phy is not None
    return context.illa.batched_pooled_sinr_to_mcs_to_tbs(
        sinr,
        1,
        context.params.phy,
        target_bler=context.params.target_bler_pdsch,
        num_physical_prbs=sum(overlap.prb_length for overlap in overlaps),
    )

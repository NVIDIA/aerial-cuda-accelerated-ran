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

"""MU candidate geometry preserves UE contiguity without conflating processes."""

from __future__ import annotations

from dataclasses import replace

import pytest

from aerial_sls.scheduler.baseline.adjacency import can_join_allocation
from aerial_sls.scheduler.baseline.frequency import nominal_overlaps
from aerial_sls.scheduler.baseline.groups import AllocationGroup, AllocationMember, FrequencyLayout
from aerial_sls.scheduler.baseline.harq import HarqCandidate, restore_harq_allocations
from aerial_sls.scheduler.baseline.limits import LayerLimits

from .test_harq_layout import _ref, _transmission


def _layout(*groups: tuple[int, int, list[tuple[int, int]]]) -> FrequencyLayout:
    return FrequencyLayout(
        tuple(
            AllocationGroup(
                start,
                width,
                tuple(
                    AllocationMember(ue, row, process, 1, 100.0)
                    for row, (ue, process) in enumerate(members)
                ),
                nominal_overlaps(start, width, allocation_size_rbs=16, max_rbs_scheduled=272),
            )
            for start, width, members in groups
        ),
        max_rbs_scheduled=272,
    )


@pytest.mark.parametrize(
    ("allocation", "ue", "process", "expected"),
    [
        (0, 7, 0, True),  # Extend the middle UE's process to the left.
        (2, 7, 0, True),  # Extend it to the right.
        (3, 7, 0, False),  # A populated allocation separates the two ranges.
        (1, 7, 0, True),  # Another layer of the incumbent does not change PRBs.
        (1, 7, 1, False),  # Two processes of one UE cannot share PRBs.
        (1, 9, 2, True),  # A UE absent from the layout may start a new run.
        (1, 0, 0, True),  # Process IDs are local to each UE.
    ],
)
def test_candidate_geometry_uses_global_ue_and_process_ids(
    allocation: int, ue: int, process: int, expected: bool
) -> None:
    layout = _layout((0, 7, [(0, 0)]), (7, 9, [(7, 0)]), (16, 12, [(2, 0)]), (28, 4, [(3, 0)]))

    assert can_join_allocation(layout, allocation, ue_id=ue, process_id=process) is expected


@pytest.mark.parametrize("target_members", [[], [(1, 0)]])
def test_neighboring_group_indices_do_not_hide_a_physical_gap_or_wrap_the_band(
    target_members: list[tuple[int, int]],
) -> None:
    layout = _layout((0, 8, [(7, 0)]), (16, 8, target_members), (264, 8, [(2, 0)]))

    assert not can_join_allocation(layout, 1, ue_id=7, process_id=0)
    assert not can_join_allocation(layout, 0, ue_id=2, process_id=0)


def test_second_process_is_adjacent_to_the_ue_without_overlapping_or_splitting_either_tb() -> None:
    layout = _layout((0, 8, [(7, 0)]), (8, 8, [(7, 1)]), (16, 8, [(2, 0)]))

    assert can_join_allocation(layout, 2, ue_id=7, process_id=1)
    assert not can_join_allocation(layout, 2, ue_id=7, process_id=0)
    assert not can_join_allocation(layout, 1, ue_id=7, process_id=0)

    first_only = replace(layout, groups=(layout.groups[0], replace(layout.groups[1], members=())))
    assert can_join_allocation(first_only, 1, ue_id=7, process_id=1)


def test_real_prb_boundaries_determine_adjacency_independently_of_tuple_order() -> None:
    layout = _layout((16, 9, [(7, 0)]), (7, 9, [(1, 0)]))

    assert can_join_allocation(layout, 1, ue_id=7, process_id=0)


def test_restored_original_partners_and_process_ids_remain_unchanged() -> None:
    first = _transmission(7, 0, [20])
    partner = _transmission(1, 0, [20])
    second = _transmission(7, 1, [20], partners=[[_ref(partner)]])
    restored = restore_harq_allocations(
        tuple(HarqCandidate(row, 1, t, rank=2) for row, t in enumerate((first, partner, second))),
        max_rbs_scheduled=272,
        allocation_size_rbs=16,
        layer_limits=LayerLimits(2, 16, 64),
    )
    tail = _layout((40, 8, [(2, 0)])).groups[0]
    layout = replace(restored, groups=(*restored.groups, tail))
    before = repr(layout)

    assert can_join_allocation(layout, 2, ue_id=7, process_id=1)
    assert not can_join_allocation(layout, 1, ue_id=7, process_id=0)
    assert can_join_allocation(layout, 1, ue_id=7, process_id=1)
    assert repr(layout) == before
    assert layout.groups[1].members[-1].harq == second.identity


@pytest.mark.parametrize("allocation_index", [-1, 1])
def test_target_must_be_an_existing_group(allocation_index: int) -> None:
    layout = _layout((0, 8, [(7, 0)]))

    with pytest.raises(IndexError, match="existing layout group"):
        can_join_allocation(layout, allocation_index, ue_id=7, process_id=0)


@pytest.mark.parametrize("allocation_index", [True, False, 0.5, 1.0, "0", None])
def test_target_index_requires_a_non_boolean_integer(
    allocation_index: bool | float | str | None,
) -> None:
    layout = _layout((0, 8, [(0, 0)]), (8, 8, [(1, 0)]))

    with pytest.raises(TypeError, match="allocation_index.*non-boolean integer"):
        can_join_allocation(layout, allocation_index, ue_id=7, process_id=0)  # ty: ignore[invalid-argument-type]  # Exercise runtime index validation.


def test_valid_gaps_and_unordered_groups_allow_admission_without_reordering() -> None:
    layout = _layout((40, 8, [(1, 0)]), (8, 8, [(7, 0)]), (16, 8, []))
    groups_before = layout.groups

    assert can_join_allocation(layout, 2, ue_id=7, process_id=0)
    assert can_join_allocation(layout, 0, ue_id=9, process_id=0)
    assert layout.groups == groups_before
    assert [group.prb_start for group in layout.groups] == [40, 8, 16]

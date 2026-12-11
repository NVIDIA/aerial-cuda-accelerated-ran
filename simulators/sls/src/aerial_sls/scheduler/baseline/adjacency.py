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

"""Check physical-PRB contiguity before adding a layer to an allocation."""

from __future__ import annotations

from itertools import pairwise
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .groups import FrequencyLayout


def can_join_allocation(
    layout: FrequencyLayout,
    allocation_index: int,
    *,
    ue_id: int,
    process_id: int,
) -> bool:
    """Check whether this UE/process can join an existing allocation geometrically.

    `allocation_index` is a position in `layout.groups`, not a nominal-grid
    index; UE and process IDs retain their link-state identities. The layout
    validates its geometry at construction. This check permits gaps and unordered
    groups and preserves their order.

    Both the process's PRBs and the union of the UE's PRBs must be contiguous
    after the addition. Another process of the same UE cannot occupy the target.
    An existing member passes this check when adding another spatial layer
    would leave its frequency support unchanged.

    This read-only check does not establish candidate eligibility, layer/rank
    limits, PF gain or HARQ feasibility; admission must check those separately.

    Raises:
        TypeError: The allocation index is not a non-boolean integer.
        IndexError: The allocation index does not identify an existing group.
    """
    if type(allocation_index) is not int:
        raise TypeError("allocation_index must be a non-boolean integer")
    if not 0 <= allocation_index < len(layout.groups):
        raise IndexError("allocation_index must identify an existing layout group")

    target = layout.groups[allocation_index]
    if any(member.ue_id == ue_id and member.process_id != process_id for member in target.members):
        return False

    target_range = (target.prb_start, target.prb_start + target.prb_length)
    ue_ranges = [target_range]
    process_ranges = [target_range]
    for index, group in enumerate(layout.groups):
        if index == allocation_index:
            continue
        member = next((member for member in group.members if member.ue_id == ue_id), None)
        if member is not None:
            interval = (group.prb_start, group.prb_start + group.prb_length)
            ue_ranges.append(interval)
            if member.process_id == process_id:
                process_ranges.append(interval)
    return _is_contiguous(ue_ranges) and _is_contiguous(process_ranges)


def _is_contiguous(ranges: list[tuple[int, int]]) -> bool:
    """Require consecutive physical ranges to meet exactly, without gaps or overlap."""
    return all(left[1] == right[0] for left, right in pairwise(sorted(ranges)))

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

"""Map contiguous physical PRB ranges onto the fixed nominal allocation grid."""

from dataclasses import dataclass

from ...shared._validation import require_int_at_least

__all__ = ["NominalAllocationOverlap", "nominal_overlaps"]


@dataclass(frozen=True)
class NominalAllocationOverlap:
    """Intersection with one nominal allocation, in absolute physical PRBs.

    ``allocation_index`` is zero-based on the unchanged nominal frequency grid.
    ``prb_start`` is the first physical PRB in the intersection, and
    ``prb_length`` counts its PRBs.
    """

    allocation_index: int
    prb_start: int
    prb_length: int


def nominal_overlaps(
    prb_start: int,
    prb_length: int,
    *,
    allocation_size_rbs: int,
    max_rbs_scheduled: int,
) -> tuple[NominalAllocationOverlap, ...]:
    """Split a positive physical PRB range across nominal frequency allocations.

    The scheduled band must contain whole, uniformly sized nominal allocations.
    The range must lie within that band; intersections follow frequency order
    and retain the original nominal allocation indices.
    """
    require_int_at_least("prb_start", prb_start, 0)
    require_int_at_least("prb_length", prb_length, 1)
    require_int_at_least("allocation_size_rbs", allocation_size_rbs, 1)
    require_int_at_least("max_rbs_scheduled", max_rbs_scheduled, 1)
    if max_rbs_scheduled % allocation_size_rbs:
        raise ValueError("max_rbs_scheduled must be divisible by allocation_size_rbs")

    prb_end = prb_start + prb_length
    if prb_end > max_rbs_scheduled:
        raise ValueError("PRB range must lie within max_rbs_scheduled")

    overlaps = []
    first_allocation = prb_start // allocation_size_rbs
    last_allocation = (prb_end - 1) // allocation_size_rbs
    for allocation_index in range(first_allocation, last_allocation + 1):
        overlap_start = max(prb_start, allocation_index * allocation_size_rbs)
        overlap_end = min(prb_end, (allocation_index + 1) * allocation_size_rbs)
        overlaps.append(
            NominalAllocationOverlap(allocation_index, overlap_start, overlap_end - overlap_start)
        )
    return tuple(overlaps)

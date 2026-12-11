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

"""Validate physical allocation geometry, membership, and nominal-grid intersections."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import partial

import pytest

from aerial_sls.scheduler.baseline.frequency import NominalAllocationOverlap, nominal_overlaps
from aerial_sls.scheduler.baseline.groups import AllocationGroup, AllocationMember, FrequencyLayout


def test_unaligned_range_crosses_three_nominal_allocations() -> None:
    assert nominal_overlaps(8, 32, allocation_size_rbs=16, max_rbs_scheduled=272) == (
        NominalAllocationOverlap(0, 8, 8),
        NominalAllocationOverlap(1, 16, 16),
        NominalAllocationOverlap(2, 32, 8),
    )


def test_full_band_retains_seventeen_frequency_instances() -> None:
    overlaps = nominal_overlaps(0, 272, allocation_size_rbs=16, max_rbs_scheduled=272)

    assert len(overlaps) == 17
    assert [overlap.allocation_index for overlap in overlaps] == list(range(17))
    assert [overlap.prb_start for overlap in overlaps] == list(range(0, 272, 16))
    assert all(overlap.prb_length == 16 for overlap in overlaps)


@pytest.mark.parametrize("size", [1, 2, 3, 4, 7, 8, 16, 32])
def test_every_subrange_has_ordered_complete_nonduplicated_coverage(size: int) -> None:
    band = 3 * size
    for start in range(band):
        for length in range(1, band - start + 1):
            overlaps = nominal_overlaps(
                start, length, allocation_size_rbs=size, max_rbs_scheduled=band
            )
            covered_prbs = [
                prb
                for overlap in overlaps
                for prb in range(overlap.prb_start, overlap.prb_start + overlap.prb_length)
            ]
            assert covered_prbs == list(range(start, start + length))
            assert all(0 < overlap.prb_length <= size for overlap in overlaps)
            indices = [overlap.allocation_index for overlap in overlaps]
            assert indices == sorted({prb // size for prb in covered_prbs})
            for overlap in overlaps:
                assert all(
                    prb // size == overlap.allocation_index
                    for prb in range(overlap.prb_start, overlap.prb_start + overlap.prb_length)
                )


@pytest.mark.parametrize(
    ("start", "length", "size", "band", "message"),
    [
        (-1, 1, 16, 272, "prb_start must be >= 0"),
        (0, 0, 16, 272, "prb_length must be >= 1"),
        (0, 1, 0, 272, "allocation_size_rbs must be >= 1"),
        (0, 1, 16, 0, "max_rbs_scheduled must be >= 1"),
        (0, 1, 16, 273, "max_rbs_scheduled must be divisible"),
        (271, 2, 16, 272, "PRB range must lie within max_rbs_scheduled"),
    ],
)
def test_invalid_bounds_and_grid_are_rejected(
    start: int, length: int, size: int, band: int, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        nominal_overlaps(start, length, allocation_size_rbs=size, max_rbs_scheduled=band)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("prb_start", 0.5),
        ("prb_length", True),
        ("allocation_size_rbs", 1.5),
        ("max_rbs_scheduled", True),
    ],
)
def test_noninteger_arguments_are_rejected(name: str, value: float | bool) -> None:
    arguments = dict(prb_start=0, prb_length=1, allocation_size_rbs=16, max_rbs_scheduled=272)
    arguments[name] = value  # ty: ignore[invalid-assignment]  # Inject a noninteger into the otherwise valid fixture.

    with pytest.raises(ValueError, match=f"{name} must be an integer"):
        nominal_overlaps(**arguments)


def _group(start: int = 0, width: int = 8) -> AllocationGroup:
    return AllocationGroup(
        start,
        width,
        (),
        nominal_overlaps(start, width, allocation_size_rbs=16, max_rbs_scheduled=272),
    )


@pytest.fixture(params=["construct", "replace"])
def group_factory(request: pytest.FixtureRequest) -> Callable[..., AllocationGroup]:
    group = _group()
    if request.param == "replace":
        return partial(replace, group)
    return partial(
        AllocationGroup,
        prb_start=group.prb_start,
        prb_length=group.prb_length,
        members=group.members,
        frequency_overlaps=group.frequency_overlaps,
    )


@pytest.fixture(params=["construct", "replace"])
def layout_factory(request: pytest.FixtureRequest) -> Callable[..., FrequencyLayout]:
    if request.param == "replace":
        return partial(replace, FrequencyLayout((), 272))
    return partial(FrequencyLayout, groups=(), max_rbs_scheduled=272)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"prb_start": -1}, "prb_start"),
        ({"prb_start": 16.5}, "prb_start"),
        ({"prb_start": True}, "prb_start"),
        ({"prb_start": False}, "prb_start"),
        ({"prb_length": 0}, "prb_length"),
        ({"prb_length": -8}, "prb_length"),
        ({"prb_length": 8.5}, "prb_length"),
        ({"prb_length": True}, "prb_length"),
    ],
)
def test_group_requires_a_nonnegative_integer_start_and_positive_integer_length(
    group_factory: Callable[..., AllocationGroup],
    changes,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        group_factory(**changes)


@pytest.mark.parametrize("processes", [(0, 0), (0, 1)])
def test_group_rejects_duplicate_ue_membership(
    group_factory: Callable[..., AllocationGroup], processes: tuple[int, int]
) -> None:
    members = tuple(AllocationMember(7, 0, process, 1, 100.0) for process in processes)

    with pytest.raises(ValueError, match="at most one entry per UE"):
        group_factory(members=members)


@pytest.mark.parametrize("bandwidth", [0, -1, 272.0, True])
def test_even_an_empty_layout_requires_positive_integer_bandwidth(
    layout_factory: Callable[..., FrequencyLayout], bandwidth: float | bool
) -> None:
    with pytest.raises(ValueError, match="max_rbs_scheduled"):
        layout_factory(max_rbs_scheduled=bandwidth)


@pytest.mark.parametrize("changes", [{"prb_start": 272}, {"prb_start": 268}, {"prb_length": 273}])
def test_layout_rejects_out_of_band_groups(
    layout_factory: Callable[..., FrequencyLayout], changes
) -> None:
    group = replace(_group(), **changes)

    with pytest.raises(ValueError, match="end within max_rbs_scheduled"):
        layout_factory(groups=(group,))


@pytest.mark.parametrize("ranges", [((0, 16), (8, 16)), ((0, 32), (8, 8)), ((8, 8), (8, 8))])
@pytest.mark.parametrize("reverse", [False, True])
def test_layout_rejects_overlaps_in_any_tuple_order(
    layout_factory: Callable[..., FrequencyLayout],
    ranges: tuple[tuple[int, int], tuple[int, int]],
    reverse: bool,
) -> None:
    groups = tuple(_group(start, width) for start, width in ranges)
    if reverse:
        groups = tuple(reversed(groups))

    with pytest.raises(ValueError, match="overlap"):
        layout_factory(groups=groups)


@pytest.mark.parametrize("occupied", [False, True])
def test_layout_accepts_gaps_and_touching_ranges_without_reordering(
    layout_factory: Callable[..., FrequencyLayout], occupied: bool
) -> None:
    groups = (_group(264, 8), _group(8, 8), _group(16, 8))
    if occupied:
        groups = tuple(
            replace(group, members=(AllocationMember(ue, ue, 0, 1, 0),))
            for ue, group in enumerate(groups)
        )

    layout = layout_factory(groups=groups)

    assert layout.groups == groups
    assert layout.occupied_prbs == (24 if occupied else 0)


def test_replacing_bandwidth_revalidates_existing_groups() -> None:
    layout = FrequencyLayout((_group(0, 264), _group(264, 8)), 272)

    with pytest.raises(ValueError, match="end within max_rbs_scheduled"):
        replace(layout, max_rbs_scheduled=271)


def test_replacing_groups_revalidates_the_final_end() -> None:
    layout = FrequencyLayout((_group(0, 264), _group(264, 8)), 272)

    with pytest.raises(ValueError, match="end within max_rbs_scheduled"):
        replace(layout, groups=(layout.groups[0], replace(layout.groups[1], prb_length=9)))

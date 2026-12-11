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

"""SU allocations append to a validated prefix and use mean rank-one TBS estimates."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import TypedDict, Unpack

import pytest
import torch

from aerial_sls.harq.transmission import HarqTransmissionId
from aerial_sls.scheduler.baseline.frequency import nominal_overlaps
from aerial_sls.scheduler.baseline.groups import (
    AllocationGroup,
    AllocationMember,
    FrequencyLayout,
    build_su_layout,
    estimate_su_rates,
)

REAL = torch.float32


def _estimate(
    rank_one_tbs: list[list[int]] | torch.Tensor | list[list[float]],
    *,
    allocation_size_rbs: int = 16,
) -> torch.Tensor:
    return estimate_su_rates(
        torch.as_tensor(rank_one_tbs, dtype=REAL),
        allocation_size_rbs=allocation_size_rbs,
    )


class _LayoutOptions(TypedDict, total=False):
    ue_ids: torch.Tensor
    process_ids: torch.Tensor
    buffer_bits: torch.Tensor
    bits_per_prb: torch.Tensor
    max_rbs_scheduled: int
    allocation_size_rbs: int
    initial_layout: FrequencyLayout | None
    select_group: Callable[[AllocationGroup, bool, int], AllocationGroup] | None


def _layout(
    demands: list[int] | list[float], **overrides: Unpack[_LayoutOptions]
) -> FrequencyLayout:
    """Build a 272-PRB fixture with a rank-one TBS of 3368 bits per nominal allocation."""
    count = len(demands)
    arguments: _LayoutOptions = {
        "ue_ids": torch.arange(count),
        "process_ids": torch.zeros(count, dtype=torch.long),
        "buffer_bits": torch.tensor(demands, dtype=REAL),
        "bits_per_prb": estimate_su_rates(
            torch.full((count, 17), 3368.0, dtype=REAL), allocation_size_rbs=16
        ),
        "max_rbs_scheduled": 272,
        "allocation_size_rbs": 16,
    }
    return build_su_layout(**(arguments | overrides))


@pytest.mark.parametrize(
    ("rank_one_tbs", "allocation_size_rbs", "expected"),
    [
        ([[3368, 3368, 3368], [1600, 3200, 4800]], 16, [210.5, 200.0]),
        ([[1600, 3200, 4800]], 4, [800.0]),
        ([[0, 3368, 0, 3368], [0, 0, 0, 0]], 16, [105.25, 0.0]),
        ([[1000, 1001, 1002]], 16, [62.5625]),
    ],
    ids=["flat-and-varying", "allocation-size", "zero-allocations", "fractional-density"],
)
def test_density_averages_all_rank_one_tbs_values(
    rank_one_tbs: list[list[int]], allocation_size_rbs: int, expected: list[float]
) -> None:
    density = _estimate(rank_one_tbs, allocation_size_rbs=allocation_size_rbs)

    assert density.tolist() == expected


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64, torch.float32, torch.float64])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
        ),
    ],
)
def test_rate_density_promotes_integer_tbs_and_preserves_floating_precision(
    dtype: torch.dtype, device: str
) -> None:
    estimates = torch.tensor([[3368, 3368], [1000, 1001]], dtype=dtype, device=device)
    density = estimate_su_rates(estimates, allocation_size_rbs=16)

    expected_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    assert density.dtype == expected_dtype
    assert density.device == estimates.device
    torch.testing.assert_close(
        density,
        torch.tensor([210.5, 62.53125], dtype=expected_dtype, device=device),
        rtol=0,
        atol=0,
    )


def test_an_empty_ue_queue_has_an_empty_rate_vector() -> None:
    density = _estimate(torch.empty((0, 17), dtype=REAL))

    assert density.shape == (0,)


@pytest.mark.parametrize("tbs", [-1.0, float("nan"), float("inf"), float("-inf")])
def test_invalid_tbs_is_rejected(tbs: float) -> None:
    with pytest.raises(ValueError, match="finite and nonnegative"):
        _estimate([[3368.0, tbs]])


@pytest.mark.parametrize("shape", [(), (2,), (2, 1, 3), (2, 0)])
def test_tbs_inputs_require_a_nonempty_nominal_allocation_axis(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="allocation"):
        _estimate(torch.zeros(shape, dtype=REAL))


@pytest.mark.parametrize(
    ("buffer_bits", "expected_width"), [(421, 2), (422, 3), (3368, 16), (3369, 17)]
)
def test_buffer_rounding_preserves_physical_prb_boundaries(
    buffer_bits: int, expected_width: int
) -> None:
    layout = _layout([buffer_bits])

    assert layout.occupied_prbs == expected_width
    assert layout.groups[0].prb_start == 0
    assert layout.groups[0].prb_length == expected_width
    assert layout.groups[0].members[0].bits_per_prb == 210.5


@pytest.mark.parametrize("last_demand", [100_000.0, float("inf")])
def test_oversubscribed_last_group_takes_the_remaining_band(last_demand: float) -> None:
    layout = _layout([421, 422, last_demand, 421])

    assert [(group.prb_start, group.prb_length) for group in layout.groups] == [
        (0, 2),
        (2, 3),
        (5, 267),
    ]
    assert layout.occupied_prbs == 272
    assert [group.members[0].ue_id for group in layout.groups] == [0, 1, 2]


def test_queue_indices_and_ue_process_pairs_stay_aligned_when_a_candidate_is_skipped() -> None:
    layout = _layout(
        [421, 999, 1000, 3368],
        ue_ids=torch.tensor([91, 2, 91, 17]),
        process_ids=torch.tensor([3, -1, 6, 4]),
        bits_per_prb=torch.tensor([210.5, 210.5, 500.0, 210.5], dtype=REAL),
    )

    assert [
        (member.ue_id, member.queue_index, member.process_id, member.rank)
        for group in layout.groups
        for member in group.members
    ] == [(91, 0, 3, 1), (91, 2, 6, 1), (17, 3, 4, 1)]
    assert [(group.prb_start, group.prb_length) for group in layout.groups] == [
        (0, 2),
        (2, 2),
        (4, 16),
    ]


def test_zero_demand_and_unsupported_full_buffer_ues_do_not_consume_prbs() -> None:
    layout = _layout(
        [float("inf"), 0, float("inf"), 421],
        bits_per_prb=_estimate([[0, 0], [3368, 3368], [0, 0], [3368, 3368]]),
    )

    assert len(layout.groups) == 1
    assert layout.groups[0].members[0].queue_index == 3
    assert layout.groups[0].prb_length == 2


def test_su_groups_can_outnumber_the_seventeen_nominal_samples() -> None:
    layout = _layout([1] * 21)

    assert len(layout.groups) == 21
    assert layout.occupied_prbs == 21
    assert [group.prb_start for group in layout.groups] == list(range(21))
    assert [group.members[0].queue_index for group in layout.groups] == list(range(21))
    assert {
        part.allocation_index for group in layout.groups for part in group.frequency_overlaps
    } == {
        0,
        1,
    }


def test_consecutive_groups_keep_absolute_nominal_frequency_overlaps() -> None:
    layout = _layout([210.5 * width for width in (8, 32, 17)])

    assert [(group.prb_start, group.prb_length) for group in layout.groups] == [
        (0, 8),
        (8, 32),
        (40, 17),
    ]
    assert [
        [
            (part.allocation_index, part.prb_start, part.prb_length)
            for part in group.frequency_overlaps
        ]
        for group in layout.groups
    ] == [
        [(0, 0, 8)],
        [(0, 8, 8), (1, 16, 16), (2, 32, 8)],
        [(2, 40, 8), (3, 48, 9)],
    ]
    assert layout.occupied_prbs == 57


def test_layout_does_not_consume_buffer_or_modify_queue_and_rate_inputs() -> None:
    bits_per_prb = _estimate([[3368, 3368], [0, 3368], [3368, 0]])
    ue_ids = torch.tensor([23, 4, 8])
    process_ids = torch.tensor([2, -1, 6])
    demand = torch.tensor([421, 1000, float("inf")], dtype=REAL)
    inputs = (ue_ids, process_ids, demand, bits_per_prb)
    before = [value.clone() for value in inputs]

    _layout(
        [], ue_ids=ue_ids, process_ids=process_ids, buffer_bits=demand, bits_per_prb=bits_per_prb
    )

    for actual, expected in zip(inputs, before, strict=True):
        assert torch.equal(actual, expected)


@pytest.mark.parametrize(
    "invalid_selection",
    ["outside", "other-member", "detached", "stale-overlaps", "wrong-overlap-index"],
)
def test_range_selection_rejects_inconsistent_members_bounds_or_overlaps(
    invalid_selection: str,
) -> None:
    initial = _initial_layout([(0, 8)]) if invalid_selection == "detached" else None
    ue = 20 if initial is not None else 0

    def select(group: AllocationGroup, keep_start: bool, prb_end_limit: int) -> AllocationGroup:
        if invalid_selection == "outside":
            return replace(group, prb_length=prb_end_limit - group.prb_start + 1)
        if invalid_selection == "other-member":
            return replace(group, members=(replace(group.members[0], ue_id=99),))
        if invalid_selection == "stale-overlaps":
            return replace(group, prb_start=group.prb_start + 1, prb_length=group.prb_length - 1)
        if invalid_selection == "wrong-overlap-index":
            return replace(
                group,
                frequency_overlaps=tuple(
                    replace(overlap, allocation_index=overlap.allocation_index + 1)
                    for overlap in group.frequency_overlaps
                ),
            )
        start = group.prb_start + int(keep_start)
        length = group.prb_length - 1
        return replace(
            group,
            prb_start=start,
            prb_length=length,
            frequency_overlaps=nominal_overlaps(
                start, length, allocation_size_rbs=16, max_rbs_scheduled=272
            ),
        )

    with pytest.raises(ValueError, match="SU selection must preserve the candidate"):
        _layout(
            [3368],
            ue_ids=torch.tensor([ue]),
            initial_layout=initial,
            select_group=select,
        )


@pytest.mark.parametrize("demand", [-1.0, float("nan"), float("-inf")])
def test_invalid_buffer_demand_is_rejected(demand: float) -> None:
    with pytest.raises(ValueError, match="buffer demand must be nonnegative"):
        _layout([demand])


@pytest.mark.parametrize("density", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_sizing_density_is_rejected(density: float) -> None:
    with pytest.raises(ValueError, match="SU sizing density must be finite"):
        _layout([421], bits_per_prb=torch.tensor([density], dtype=REAL))


@pytest.mark.parametrize("demands", [[], [421, 422], [float("inf")]])
def test_layout_does_not_consume_global_rng(demands: list[float]) -> None:
    before = torch.random.get_rng_state().clone()

    layout = _layout(demands)

    assert torch.equal(torch.random.get_rng_state(), before)
    assert not layout.groups or layout.groups[0].prb_start == 0


def _initial_layout(ranges: list[tuple[int, int]]) -> FrequencyLayout:
    groups = tuple(
        AllocationGroup(
            start,
            length,
            (AllocationMember(20 + index, index, 0, 1, 1.0),),
            nominal_overlaps(start, length, allocation_size_rbs=16, max_rbs_scheduled=272),
        )
        for index, (start, length) in enumerate(ranges)
    )
    return FrequencyLayout(groups, 272, (HarqTransmissionId(31, 0, 4),))


@pytest.mark.parametrize(
    ("ranges", "new_ranges"),
    [([], [(0, 272)]), ([(0, 8), (8, 9)], [(17, 255)]), ([(0, 272)], [])],
    ids=["empty", "partial-band", "full-band"],
)
def test_new_data_starts_at_the_validated_end_and_preserves_initial_groups(
    ranges: list[tuple[int, int]], new_ranges: list[tuple[int, int]]
) -> None:
    initial = _initial_layout(ranges)

    layout = _layout([float("inf")], initial_layout=initial)

    assert layout.groups[: len(initial.groups)] == initial.groups
    assert [
        (group.prb_start, group.prb_length) for group in layout.groups[len(initial.groups) :]
    ] == new_ranges
    assert layout.occupied_prbs == 272
    assert layout.deferred_harq == initial.deferred_harq


@pytest.mark.parametrize(
    "ranges",
    [[(8, 8)], [(0, 8), (16, 8)], [(8, 8), (0, 8)]],
    ids=["nonzero-origin", "gap", "reordered"],
)
@pytest.mark.parametrize("demands", [[], [float("inf")]], ids=["empty-queue", "new-data"])
def test_initial_layout_requires_an_ordered_contiguous_prefix(
    ranges: list[tuple[int, int]], demands: list[float]
) -> None:
    initial = _initial_layout(ranges)

    with pytest.raises(ValueError, match="ordered contiguous prefix starting at PRB 0"):
        _layout(demands, initial_layout=initial)


def test_initial_layout_must_use_the_same_scheduled_bandwidth() -> None:
    initial = replace(_initial_layout([]), max_rbs_scheduled=128)

    with pytest.raises(ValueError, match="same scheduled bandwidth"):
        _layout([float("inf")], initial_layout=initial)

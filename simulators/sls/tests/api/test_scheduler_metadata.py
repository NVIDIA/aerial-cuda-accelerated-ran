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

"""Validation tests for persisted scheduler decision metadata."""

from __future__ import annotations

from typing import TypedDict, cast

import pytest
import torch

from aerial_sls.results import LinkResults, SchedulerStats


class _SchedulerFields(TypedDict):
    algorithm: str
    allocation_size_rbs: int
    max_spatial_layers: int
    eligible: torch.Tensor
    priority: torch.Tensor
    queue_position: torch.Tensor
    harq_pending: torch.Tensor
    buffer_bits: torch.Tensor
    spatial_position: torch.Tensor
    process_id: torch.Tensor
    is_retransmission: torch.Tensor
    rank: torch.Tensor
    mcs: torch.Tensor
    tbs: torch.Tensor


def _scheduler_fields(*, users: int = 2, allocations: int = 3, slots: int = 4) -> _SchedulerFields:
    ue_shape = (users, slots)
    allocation_shape = (users, allocations, slots)
    tb_shape = (users, 2, allocations, slots)
    return {
        "algorithm": "greedy",
        "allocation_size_rbs": 16,
        "max_spatial_layers": 8,
        "eligible": torch.zeros(ue_shape, dtype=torch.bool),
        "priority": torch.full(ue_shape, torch.nan, dtype=torch.float32),
        "queue_position": torch.full(ue_shape, -1, dtype=torch.int32),
        "harq_pending": torch.zeros(ue_shape, dtype=torch.bool),
        "buffer_bits": torch.zeros(ue_shape, dtype=torch.float32),
        "spatial_position": torch.full(allocation_shape, -1, dtype=torch.int32),
        "process_id": torch.full(allocation_shape, -1, dtype=torch.int32),
        "is_retransmission": torch.zeros(allocation_shape, dtype=torch.bool),
        "rank": torch.zeros(tb_shape, dtype=torch.int16),
        "mcs": torch.full(tb_shape, -1, dtype=torch.int16),
        "tbs": torch.zeros(tb_shape, dtype=torch.float32),
    }


def _results(scheduler: SchedulerStats) -> LinkResults:
    return LinkResults(
        direction="dl",
        user_tbs=torch.zeros(1, 2),
        cell_tbs=torch.zeros(1, 1, 4),
        num_layers=torch.zeros(1, 3, 1, 4),
        num_ues=torch.zeros(1, 3, 1, 4),
        active_slot_mask=torch.ones(4, dtype=torch.bool),
        scheduler=scheduler,
    )


def test_complete_scheduler_decision_metadata_is_accepted() -> None:
    scheduler = SchedulerStats(
        pf_weights=torch.zeros(2, 4),
        ues_scheduled=torch.zeros(1, 4),
        olla_offset=torch.zeros(2, 1),
        **_scheduler_fields(),
    )

    assert _results(scheduler).scheduler is scheduler


def _dynamic_scheduler() -> SchedulerStats:
    fields = _scheduler_fields(allocations=2)
    fields["algorithm"] = "baseline"
    fields["rank"][0, 0, 0, 0] = 1
    start = torch.full((2, 2, 4), -1, dtype=torch.int32)
    length = torch.zeros_like(start)
    start[0, 0, 0] = 8
    length[0, 0, 0] = 20
    return SchedulerStats(
        pf_weights=torch.zeros(2, 4),
        ues_scheduled=torch.zeros(1, 4),
        olla_offset=torch.zeros(2, 1),
        prb_start=start,
        prb_length=length,
        **fields,
    )


def test_dynamic_decision_capacity_is_independent_of_nominal_statistics_bins() -> None:
    result = _results(_dynamic_scheduler())

    assert result.scheduler is not None
    assert result.scheduler.rank is not None
    assert result.scheduler.rank.shape[2] == 2
    assert result.num_layers.shape[1] == 3
    assert result.scheduler.prb_start is not None
    assert result.scheduler.prb_start[0, 0, 0] == 8
    assert result.scheduler.prb_length is not None
    assert result.scheduler.prb_length[0, 0, 0] == 20


@pytest.mark.parametrize(("start", "length"), [(-1, 20), (8, 0), (40, 20)])
def test_dynamic_decision_extents_must_fit_the_scheduled_band(start: int, length: int) -> None:
    scheduler = _dynamic_scheduler()
    assert scheduler.prb_start is not None
    scheduler.prb_start[0, 0, 0] = start
    assert scheduler.prb_length is not None
    scheduler.prb_length[0, 0, 0] = length

    with pytest.raises(ValueError, match="scheduled PRB extents"):
        _results(scheduler)


def test_partial_scheduler_decision_metadata_is_rejected() -> None:
    scheduler = SchedulerStats(
        pf_weights=torch.zeros(2, 4),
        ues_scheduled=torch.zeros(1, 4),
        olla_offset=torch.zeros(2, 1),
        algorithm="greedy",
    )

    with pytest.raises(ValueError, match="all scheduler decision fields"):
        _results(scheduler)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("priority", torch.zeros(2, 3), "scheduler.priority must have shape"),
        (
            "queue_position",
            torch.zeros(2, 4, dtype=torch.int64),
            "scheduler.queue_position must use dtype",
        ),
        (
            "rank",
            torch.zeros(2, 2, 3, 4, dtype=torch.int32),
            "scheduler.rank must use dtype",
        ),
        (
            "priority",
            torch.zeros(2, 4, dtype=torch.float32, device="meta"),
            "scheduler.priority must be on CPU",
        ),
        (
            "transmission_state",
            torch.zeros(2, 3, dtype=torch.int8),
            "scheduler.transmission_state must have shape",
        ),
        (
            "transmission_state",
            torch.zeros(2, 4, dtype=torch.float32),
            "scheduler.transmission_state must use dtype",
        ),
        (
            "transmission_state",
            torch.zeros(2, 4, dtype=torch.int8, device="meta"),
            "scheduler.transmission_state must be on CPU",
        ),
    ],
)
def test_scheduler_decision_metadata_validates_shape_and_dtype(
    field: str, value: torch.Tensor, message: str
) -> None:
    fields = _scheduler_fields()
    cast(dict[str, torch.Tensor | str | int], fields)[field] = value
    scheduler = SchedulerStats(
        pf_weights=torch.zeros(2, 4),
        ues_scheduled=torch.zeros(1, 4),
        olla_offset=torch.zeros(2, 1),
        **fields,
    )

    with pytest.raises(ValueError, match=message):
        _results(scheduler)

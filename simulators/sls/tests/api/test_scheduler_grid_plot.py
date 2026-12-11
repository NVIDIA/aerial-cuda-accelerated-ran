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

"""Frequency-space scheduler grid plot tests."""

from __future__ import annotations

from typing import cast

import matplotlib
import pytest
import torch
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from aerial_sls.results import SchedulerStats, SimResults


def _results_with_decisions() -> SimResults:
    users, allocations, slots = 2, 3, 1
    user_slot = (users, slots)
    allocation_slot = (users, allocations, slots)
    transport_block_allocation_slot = (users, 2, allocations, slots)
    spatial = torch.full(allocation_slot, -1, dtype=torch.int32)
    process = torch.full(allocation_slot, -1, dtype=torch.int32)
    rank = torch.zeros(transport_block_allocation_slot, dtype=torch.int16)
    mcs = torch.full(transport_block_allocation_slot, -1, dtype=torch.int16)
    tbs = torch.zeros(transport_block_allocation_slot, dtype=torch.float32)

    spatial[0, :, 0] = 0
    process[0, :, 0] = 2
    rank[0, 0, :, 0] = 1
    mcs[0, 0, :, 0] = torch.tensor([5, 5, 6], dtype=torch.int16)
    tbs[0, 0, :, 0] = 100

    spatial[1, 0, 0] = 1
    process[1, 0, 0] = 3
    rank[1, :, 0, 0] = 1
    mcs[1, :, 0, 0] = torch.tensor([10, 12], dtype=torch.int16)
    tbs[1, :, 0, 0] = torch.tensor([200, 300], dtype=torch.float32)

    scheduler = SchedulerStats(
        pf_weights=torch.zeros(user_slot),
        ues_scheduled=torch.ones(1, slots, dtype=torch.int32),
        olla_offset=torch.zeros(users, 1),
        algorithm="greedy",
        allocation_size_rbs=16,
        max_spatial_layers=8,
        eligible=torch.ones(user_slot, dtype=torch.bool),
        priority=torch.tensor([[1.0], [2.0]], dtype=torch.float32),
        queue_position=torch.tensor([[1], [0]], dtype=torch.int32),
        harq_pending=torch.tensor([[False], [True]]),
        buffer_bits=torch.tensor([[1000.0], [2000.0]], dtype=torch.float32),
        spatial_position=spatial,
        process_id=process,
        is_retransmission=torch.zeros(allocation_slot, dtype=torch.bool),
        rank=rank,
        mcs=mcs,
        tbs=tbs,
    )
    return SimResults(
        user_tbs=torch.zeros(1, users),
        cell_tbs=torch.zeros(1, 1, slots),
        num_layers=torch.ones(1, allocations, 1, slots),
        num_ues=torch.ones(1, allocations, 1, slots),
        serving_cell=torch.zeros(1, users, dtype=torch.long),
        slot_duration=5e-4,
        num_slots=slots,
        scheduler=scheduler,
    )


def _blocks(ax: Axes) -> list[Rectangle]:
    blocks = []
    for patch in ax.patches:
        if (patch.get_gid() or "").startswith("scheduler-ue-"):
            assert isinstance(patch, Rectangle)
            blocks.append(patch)
    return blocks


def test_scheduler_grid_joins_frequency_bins_and_labels_each_spatial_layer() -> None:
    ax = _results_with_decisions().plot_scheduler_grid(slot=0, cell=0)

    blocks = _blocks(ax)
    ue_zero = [block for block in blocks if block.get_gid() == "scheduler-ue-0"]
    ue_one = [block for block in blocks if block.get_gid() == "scheduler-ue-1"]
    assert len(blocks) == 4
    assert sorted(block.get_height() for block in ue_zero) == [1, 2]
    assert len(ue_one) == 2
    assert all(block.get_width() == 1 for block in blocks)
    assert ue_one[0].get_x() + ue_one[0].get_width() == ue_one[1].get_x()
    assert ue_one[0].get_facecolor() == ue_one[1].get_facecolor()
    ue_one_labels = [text.get_text() for text in ax.texts if text.get_text().startswith("UE 1")]
    assert sorted(ue_one_labels) == [
        "UE 1\nR1 · MCS 10\n200 bits",
        "UE 1\nR1 · MCS 12\n300 bits",
    ]
    assert ax.get_xlim() == (0.0, 3.0)
    assert ax.get_xticks().tolist() == [0.5, 1.5, 2.5]
    assert [tick.get_text() for tick in ax.get_xticklabels()] == ["0", "1", "2"]
    assert [tick.get_text() for tick in ax.get_yticklabels()] == [
        "RBs 0-15",
        "RBs 16-31",
        "RBs 32-47",
    ]
    plt.close(cast(Figure, ax.figure))


def test_scheduler_grid_preserves_custom_axes() -> None:
    fig, ax = plt.subplots()

    result = _results_with_decisions().plot_scheduler_grid(slot=0, cell=0, ax=ax)

    assert result is ax
    assert len(_blocks(ax)) == 4
    plt.close(fig)


def test_scheduler_grid_draws_dynamic_physical_prb_extents() -> None:
    results = _results_with_decisions()
    scheduler = results.scheduler
    assert scheduler is not None
    assert scheduler.rank is not None
    scheduler.rank.zero_()
    scheduler.rank[0, 0, 0, 0] = 1
    scheduler.prb_start = torch.full((2, 3, 1), -1, dtype=torch.int32)
    scheduler.prb_length = torch.zeros_like(scheduler.prb_start)
    scheduler.prb_start[0, 0, 0] = 8
    scheduler.prb_length[0, 0, 0] = 20

    ax = results.plot_scheduler_grid(slot=0, cell=0)

    blocks = _blocks(ax)
    assert len(blocks) == 1
    assert blocks[0].get_y() == 0.5
    assert blocks[0].get_height() == 1.25
    assert ax.get_ylim() == (3.0, 0.0)
    plt.close(cast(Figure, ax.figure))


@pytest.mark.parametrize(("slot", "cell"), [(-1, 0), (1, 0), (0, -1), (0, 1)])
def test_scheduler_grid_rejects_invalid_slot_or_cell(slot: int, cell: int) -> None:
    with pytest.raises(ValueError, match="outside"):
        _results_with_decisions().plot_scheduler_grid(slot=slot, cell=cell)


@pytest.mark.parametrize(
    "field",
    [
        "allocation_size_rbs",
        "max_spatial_layers",
        "spatial_position",
        "process_id",
        "is_retransmission",
        "rank",
        "mcs",
        "tbs",
    ],
)
def test_scheduler_grid_requires_decision_metadata(field: str) -> None:
    results = _results_with_decisions()
    setattr(results.scheduler, field, None)

    with pytest.raises(ValueError, match="scheduler decision metadata"):
        results.plot_scheduler_grid(slot=0, cell=0)

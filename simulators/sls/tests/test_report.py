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

"""Offline tests for aerial_sls.report."""

from __future__ import annotations

from typing import cast

import matplotlib
import pytest
import torch
from matplotlib.patches import Rectangle

from aerial_sls.report import (
    _cdf_xy,
    basic_stats,
    format_basic_stats,
    plot_scheduled_layers_hist,
    plot_throughput_cdf,
)
from aerial_sls.results import SimResults


def _results() -> SimResults:
    """A tiny hand-built SimResults with known statistics.

    total_time = num_slots * slot_duration = 2 * 0.5 = 1.0, so UE throughput in
    Mbps equals user_tbs/1e6 = [1, 2, 3, 4]. cell_tbs/slot_duration/1e9 (per slot,
    row-major over cell then slot) = [1, 2, 3, 4] Gbps. Both scheduling metrics
    have slot-1 values [1, 1] and slot-2 values [2, 4].
    """
    return SimResults(
        user_tbs=torch.tensor([[1e6, 2e6, 3e6, 4e6]], dtype=torch.float64),
        cell_tbs=torch.tensor([[[0.5e9, 1.0e9], [1.5e9, 2.0e9]]], dtype=torch.float64),
        num_layers=torch.tensor([[[[1.0, 2.0], [1.0, 4.0]]]], dtype=torch.float64),
        num_ues=torch.tensor([[[[1.0, 2.0], [1.0, 4.0]]]], dtype=torch.float64),
        serving_cell=torch.zeros(1, 4, dtype=torch.long),
        ru_factor=None,
        slot_duration=0.5,
        num_slots=2,
    )


def test_basic_stats_interpolate_midpoint_percentiles_and_clamp_tails() -> None:
    """Interpolate midpoint percentiles and clamp outside the sample range."""
    # Positions [12.5, 37.5, 62.5, 87.5] clamp p5/p95 to 1/4 and interpolate p50 to 2.5.
    s = basic_stats(_results())
    assert s.ue_throughput_mbps.as_tuple() == pytest.approx((1.0, 2.5, 4.0, 2.5))
    assert s.cell_throughput_gbps.as_tuple() == pytest.approx((1.5, 2.5, 3.5, 2.5))
    assert s.cell_slot_rate_gbps.as_tuple() == pytest.approx((1.0, 2.5, 4.0, 2.5))


def test_scheduling_statistics_include_all_slots_by_default_and_allow_explicit_start() -> None:
    res = _results()

    assert res.mean_scheduled_layers() == pytest.approx(2.0)
    assert res.mean_scheduled_ues_per_cell() == pytest.approx(2.0)
    assert basic_stats(res).mean_scheduled_layers == pytest.approx(2.0)
    assert basic_stats(res).mean_scheduled_ues_per_cell == pytest.approx(2.0)
    assert res.mean_scheduled_layers(since_slot=2) == pytest.approx(3.0)
    assert res.mean_scheduled_ues_per_cell(since_slot=2) == pytest.approx(3.0)


def test_summary_accepts_an_explicit_statistics_start_slot() -> None:
    stats = _results().summary(since_slot=2)

    assert stats.mean_scheduled_layers == pytest.approx(3.0)
    assert stats.mean_scheduled_ues_per_cell == pytest.approx(3.0)


def test_scheduled_layer_histogram_includes_all_slots_by_default() -> None:
    default_ax = plot_scheduled_layers_hist(_results())
    later_ax = plot_scheduled_layers_hist(_results(), since_slot=2)

    assert cast(Rectangle, default_ax.patches[1]).get_height() == 2
    assert cast(Rectangle, later_ax.patches[1]).get_height() == 0


@pytest.mark.parametrize("since_slot", [0, -1])
def test_scheduled_layer_histogram_rejects_nonpositive_start(since_slot: int) -> None:
    with pytest.raises(ValueError, match="since_slot is one-based and must be positive"):
        plot_scheduled_layers_hist(_results(), since_slot=since_slot)


def test_format_basic_stats_is_a_block() -> None:
    text = format_basic_stats(basic_stats(_results()))
    assert "UE throughput" in text and "active-slot rate" in text and "layers" in text


def test_plot_returns_axes() -> None:
    matplotlib.use("Agg")
    ax = plot_throughput_cdf(_results())
    assert ax.get_xlabel() == "UE throughput [Mbps]"


@pytest.mark.parametrize(
    ("values", "expected_x", "expected_y"),
    [
        ([4.0], [4.0], [1.0]),
        ([2.0, 1.0], [1.0, 2.0], [0.5, 1.0]),
        ([3.0, 3.0, 1.0], [1.0, 3.0, 3.0], [1 / 3, 2 / 3, 1.0]),
    ],
)
def test_cdf_xy_uses_i_over_n(
    values: list[float], expected_x: list[float], expected_y: list[float] | list[int | float]
) -> None:
    x, y = _cdf_xy(torch.tensor(values))

    assert x == expected_x
    assert y == pytest.approx(expected_y)

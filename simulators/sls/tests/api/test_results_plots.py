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


from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from aerial_sls.report import plot_throughput_cdf
from aerial_sls.results import SchedulerStats, SimResults


def _make_results(
    num_ues: int = 6, num_cells: int = 3, num_slots: int = 10, num_alloc: int = 1
) -> SimResults:
    return SimResults(
        user_tbs=torch.zeros(1, num_ues),
        cell_tbs=torch.zeros(1, num_cells, num_slots),
        num_layers=torch.zeros(1, num_alloc, num_cells, num_slots),
        num_ues=torch.ones(1, num_alloc, num_cells, num_slots),
        serving_cell=torch.zeros(1, num_ues, dtype=torch.long),
        ru_factor=None,
        slot_duration=5e-4,
        num_slots=num_slots,
        scheduler=SchedulerStats(
            pf_weights=torch.rand(num_ues, num_slots),
            ues_scheduled=torch.ones(num_cells, num_slots, dtype=torch.int),
            olla_offset=torch.ones(num_ues, 4),
        ),
    )


def test_plot_throughput_cdf() -> None:
    r = _make_results()
    r.user_tbs = torch.rand(1, 6) * 1e6
    fig, ax = plt.subplots()
    result = r.plot_throughput_cdf(ax=ax)
    assert result is ax
    plt.close(fig)


def test_standalone_and_result_method_use_identical_cdf_coordinates() -> None:
    results = _make_results(num_ues=1)
    results.user_tbs.fill_(2.5e6)
    fig, (standalone_ax, method_ax) = plt.subplots(1, 2)

    plot_throughput_cdf(results, ax=standalone_ax)
    results.plot_throughput_cdf(ax=method_ax)

    standalone = standalone_ax.lines[0]
    method = method_ax.lines[0]
    assert standalone.get_xdata().tolist() == method.get_xdata().tolist()
    assert standalone.get_ydata().tolist() == method.get_ydata().tolist() == [1.0]
    plt.close(fig)


def test_plot_slot_metrics() -> None:
    r = _make_results()
    r.plot_slot_metrics()
    plt.close("all")


def test_plot_slot_metrics_uses_provided_axes() -> None:
    r = _make_results()
    fig, axes = plt.subplots(2, 1)

    result = r.plot_slot_metrics(ax=axes)

    assert result is axes
    plt.close(fig)


def test_plot_scheduler_stats() -> None:
    r = _make_results()
    r.plot_scheduler_stats()
    plt.close("all")


def test_plot_scheduler_stats_uses_provided_axes() -> None:
    r = _make_results()
    fig, axes = plt.subplots(2, 1)

    result = r.plot_scheduler_stats(ax=axes)

    assert result is axes
    plt.close(fig)


def test_scheduler_plot_masks_inactive_link_slots() -> None:
    results = _make_results(num_slots=3)
    link = results.downlink
    assert link is not None
    link.active_slot_mask = torch.tensor([True, False, True])

    axes = link.plot_scheduler_stats()

    pf_value = float(np.asarray(axes[0].lines[0].get_ydata())[1])
    scheduled_value = float(np.asarray(axes[1].lines[0].get_ydata())[1])
    assert math.isnan(pf_value)
    assert math.isnan(scheduled_value)
    plt.close("all")


def test_plot_harq_timeline() -> None:
    r = _make_results()
    r.plot_harq_timeline(ue_ids=[0, 1])
    plt.close("all")

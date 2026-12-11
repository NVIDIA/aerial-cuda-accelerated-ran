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

"""Service metrics retain partial delivery and avoid deadline boundary bias."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import cast

import matplotlib.pyplot as plt
import pytest
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from aerial_sls.traffic.results import FileResult, TrafficResults


@pytest.fixture
def service_results() -> TrafficResults:
    """Build completed and outstanding files with distinct arrival times.

    Returns:
        Single-trial TrafficResults with partial delivery and recent arrivals.
    """
    return TrafficResults(
        (
            (
                FileResult(0, 0, 0, 0, 100, 0, 0, 100, 0, 1, 0.002, available_slot=0),
                FileResult(1, 1, 0, 0, 100, 20, 30, 40, 10, None, None, available_slot=0),
                FileResult(2, 0, 0.003, 3, 100, 100, 0, 0, 0, None, None, available_slot=3),
                FileResult(3, 0, 0.008, 8, 100, 0, 0, 100, 0, 8, 0.009, available_slot=8),
                FileResult(4, 1, 0.009, 9, 100, 100, 0, 0, 0, None, None, available_slot=9),
            ),
        ),
        (0.01,),
    )


def test_service_summary_preserves_partial_bits_and_excludes_recent_successes(
    service_results: TrafficResults,
) -> None:
    """Retain partial payload delivery and exclude recent arrivals from deadlines.

    Args:
        service_results: Traffic-results fixture with partial delivery and recent arrivals.
    """
    summary = service_results.service_summary(deadline_ms=5)
    assert summary["arrived_bits"] == 500
    assert [
        summary["delivered_bits"],
        summary["discarded_bits"],
        summary["queued_bits"],
        summary["in_flight_bits"],
    ] == [240, 10, 220, 30]
    assert summary["delivered_payload_throughput_bps"] == 24_000
    assert summary["completed_file_goodput_bps"] == 20_000
    assert summary["completion_latency_ms"]["p50"] == pytest.approx(1.5)
    assert summary["outstanding_age_ms"]["count"] == 3
    assert summary["outstanding_age_ms"]["max"] == 10
    assert summary["deadline"] == {
        "threshold_ms": 5,
        "eligible_files": 3,
        "met_files": 1,
        "missed_files": 2,
        "recent_arrivals_excluded": 2,
        "met_fraction": 1 / 3,
    }
    json.dumps(summary, allow_nan=False)


def test_deadline_uses_each_trials_actual_duration(service_results: TrafficResults) -> None:
    """Evaluate deadlines using each trial's actual observation duration.

    Args:
        service_results: Traffic-results fixture with partial delivery and recent arrivals.
    """
    combined = TrafficResults.combine(
        [service_results, replace(service_results, trial_durations=(0.02,))]
    )
    summary = combined.service_summary(deadline_ms=5)
    assert summary["deadline"] is not None
    assert summary["deadline"]["eligible_files"] == 8
    assert summary["deadline"]["met_files"] == 3
    assert summary["delivered_payload_throughput_bps"] == pytest.approx(480 / 0.03)


def test_deadline_boundary_and_empty_population(service_results: TrafficResults) -> None:
    """Include exact deadline boundaries and handle empty eligible populations.

    Args:
        service_results: Traffic-results fixture with partial delivery and recent arrivals.
    """
    file = service_results.files[0][0]
    results = TrafficResults(((file,),), (0.002,))
    boundary = results.service_summary(deadline_ms=2)["deadline"]
    assert boundary is not None
    assert boundary["met_fraction"] == 1
    recent = results.service_summary(deadline_ms=3)["deadline"]
    assert recent is not None
    assert recent["met_fraction"] is None
    summary = results.service_summary(ue=99, deadline_ms=2)
    assert summary["completed_fraction"] is None
    assert summary["completion_latency_ms"]["p99"] is None
    assert summary["deadline"] is not None
    assert summary["deadline"]["eligible_files"] == 0


@pytest.mark.parametrize("deadline", [0, -1, True, float("nan"), float("inf"), "5"])
def test_deadline_rejects_invalid_thresholds(
    service_results: TrafficResults, deadline: int | bool | float | str
) -> None:
    """Reject invalid service-summary deadline thresholds.

    Args:
        service_results: Traffic-results fixture with partial delivery and recent arrivals.
        deadline: Invalid deadline threshold in milliseconds or invalid value type.
    """
    with pytest.raises(ValueError, match="deadline_ms"):
        service_results.service_summary(deadline_ms=deadline)  # ty: ignore[invalid-argument-type]  # Exercise invalid input validation.


def test_payload_plot_preserves_partial_bits(service_results: TrafficResults) -> None:
    """Plot delivered, discarded, queued, and in-flight partial payload totals.

    Args:
        service_results: Traffic-results fixture with partial delivery and recent arrivals.
    """
    ax = service_results.plot_payload()
    try:
        assert len(ax.figure.axes) == 1
        assert [cast(Rectangle, bar).get_height() for bar in ax.patches] == pytest.approx(
            [240e-6, 10e-6, 220e-6, 30e-6]
        )
        assert not ax.lines
        ax.figure.canvas.draw()
    finally:
        plt.close(cast(Figure, ax.figure))


def test_deadline_plot_excludes_recent_successes(service_results: TrafficResults) -> None:
    """Exclude recent successes from eligible deadline outcomes.

    Args:
        service_results: Traffic-results fixture with partial delivery and recent arrivals.
    """
    ax = service_results.plot_deadline(deadline_ms=5)
    try:
        assert len(ax.figure.axes) == 1
        assert [cast(Rectangle, bar).get_height() for bar in ax.patches] == [1, 2, 2]
        assert "33.3%" in ax.get_title()
        assert "3 eligible" in ax.get_title()
        ax.figure.canvas.draw()
    finally:
        plt.close(cast(Figure, ax.figure))


_PLOTS = [
    ("plot_outcomes", {}),
    ("plot_latency_cdf", {}),
    ("plot_payload", {}),
    ("plot_deadline", {"deadline_ms": 5}),
]


@pytest.mark.parametrize("method,kwargs", _PLOTS)
def test_plots_accept_one_existing_axis_without_creating_figures(
    service_results: TrafficResults, method: str, kwargs: dict[str, int]
) -> None:
    """Draw on the supplied axis without replacing existing lines or figures.

    Args:
        service_results: Traffic-results fixture with partial delivery and recent arrivals.
        method: TrafficResults plotting method to exercise.
        kwargs: Method-specific plotting options, including deadlines in milliseconds.
    """
    fig, ax = plt.subplots()
    try:
        ax.plot([0, 1], [0, 1], label="Existing")
        figures = plt.get_fignums()
        assert getattr(service_results, method)(ax=ax, **kwargs) is ax
        assert plt.get_fignums() == figures
        assert ax.lines[0].get_label() == "Existing"
        fig.canvas.draw()
    finally:
        plt.close(fig)


@pytest.mark.parametrize("method,kwargs", _PLOTS)
def test_empty_population_uses_one_axis(method: str, kwargs: dict[str, int]) -> None:
    """Keep each empty-population plot on a single axis.

    Args:
        method: TrafficResults plotting method to exercise.
        kwargs: Method-specific plotting options, including deadlines in milliseconds.
    """
    results = TrafficResults(((),), (0.01,))
    ax = getattr(results, method)(**kwargs)
    try:
        assert len(ax.figure.axes) == 1
        if method == "plot_deadline":
            assert "N/A" in ax.get_title()
        ax.figure.canvas.draw()
    finally:
        plt.close(ax.figure)


@pytest.mark.parametrize("method,kwargs", _PLOTS)
def test_plots_reject_axes_sequences(
    service_results: TrafficResults, method: str, kwargs: dict[str, int]
) -> None:
    """Reject axes sequences without drawing partial plot contents.

    Args:
        service_results: Traffic-results fixture with partial delivery and recent arrivals.
        method: TrafficResults plotting method to exercise.
        kwargs: Method-specific plotting options, including deadlines in milliseconds.
    """
    fig, ax = plt.subplots()
    try:
        with pytest.raises(TypeError, match="Axes"):
            getattr(service_results, method)(ax=(ax,), **kwargs)
        assert not ax.lines and not ax.patches
    finally:
        plt.close(fig)


@pytest.mark.parametrize("method,kwargs", _PLOTS)
@pytest.mark.parametrize(
    "selection,error", [(dict(trial=-1), IndexError), (dict(ue=0, cell=0), ValueError)]
)
def test_invalid_selection_creates_no_figures(
    service_results: TrafficResults,
    method: str,
    kwargs: dict[str, int],
    selection: dict[str, int | str],
    error: type[Exception],
) -> None:
    """Validate invalid plot selections before creating a figure.

    Args:
        service_results: Traffic-results fixture with partial delivery and recent arrivals.
        method: TrafficResults plotting method to exercise.
        kwargs: Method-specific plotting options, including deadlines in milliseconds.
        selection: Invalid trial or simultaneous UE/cell keyword selection.
        error: Expected exception type for the selection.
    """
    figures = plt.get_fignums()
    with pytest.raises(error):
        getattr(service_results, method)(**selection, **kwargs)
    assert plt.get_fignums() == figures


@pytest.mark.parametrize("deadline", [0, -1, True, float("nan"), float("inf"), "5", None])
def test_invalid_deadline_creates_no_figure(
    service_results: TrafficResults, deadline: int | bool | float | str | None
) -> None:
    """Validate invalid deadlines before creating a plot figure.

    Args:
        service_results: Traffic-results fixture with partial delivery and recent arrivals.
        deadline: Invalid deadline threshold in milliseconds or invalid value type.
    """
    figures = plt.get_fignums()
    with pytest.raises(ValueError, match="deadline_ms"):
        service_results.plot_deadline(deadline_ms=deadline)  # ty: ignore[invalid-argument-type]  # Exercise invalid input validation.
    assert plt.get_fignums() == figures

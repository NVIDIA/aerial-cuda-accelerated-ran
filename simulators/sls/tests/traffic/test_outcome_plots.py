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

"""Independent outcome-count and completion-latency plots."""

from __future__ import annotations

from dataclasses import replace
from typing import cast

import matplotlib.pyplot as plt
import pytest
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from aerial_sls.traffic.progress import SchedulingSnapshot, UeServiceRecord
from aerial_sls.traffic.results import FileResult, TrafficResults


@pytest.fixture
def outcomes() -> TrafficResults:
    """Build file outcomes for two trials without dense buffer history.

    Returns:
        TrafficResults containing completed, dropped, and outstanding files.
    """
    return TrafficResults(
        (
            (
                FileResult(0, 0, 0, 0, 10, 0, 0, 10, 0, 1, 0.002, available_slot=0),
                FileResult(1, 1, 0, 0, 10, 2, 3, 4, 1, None, None, available_slot=0),
                FileResult(2, 0, 0, 0, 10, 3, 3, 4, 0, None, None, available_slot=0),
            ),
            (FileResult(0, 0, 0, 0, 10, 0, 0, 10, 0, 3, 0.004, available_slot=0),),
        ),
        (0.01, 0.02),
    )


@pytest.mark.parametrize(
    "trial,counts,latencies,cdf",
    [
        (None, [2, 1, 1], [2, 2, 4], [0, 0.5, 1]),
        (0, [1, 1, 1], [2, 2], [0, 1]),
        (1, [1, 0, 0], [4, 4], [0, 1]),
    ],
)
def test_outcome_counts_and_latency_cdf_without_history(
    outcomes: TrafficResults,
    trial: int | None,
    counts: list[int],
    latencies: list[int],
    cdf: list[int | float] | list[int],
) -> None:
    """Plot file outcomes and completion latencies without buffer history.

    Args:
        outcomes: Two-trial traffic-results fixture.
        trial: Zero-based trial to select, or None to aggregate both trials.
        counts: Expected completed, dropped, and outstanding file counts.
        latencies: Expected CDF x coordinates in milliseconds.
        cdf: Expected cumulative-probability y coordinates.
    """
    fig, ax = plt.subplots()
    try:
        returned = outcomes.plot_outcomes(trial=trial, ax=ax)
        assert returned is ax
        assert [cast(Rectangle, bar).get_height() for bar in ax.patches] == counts
        assert not ax.lines
        latency_ax = outcomes.plot_latency_cdf(trial=trial)
        assert len(latency_ax.figure.axes) == 1
        assert not latency_ax.patches
        assert latency_ax.lines[0].get_xdata() == pytest.approx(latencies)
        assert latency_ax.lines[0].get_ydata() == pytest.approx(cdf)
        assert latency_ax.get_xlabel() == "Completion latency (ms)"
        plt.close(cast(Figure, latency_ax.figure))
    finally:
        plt.close(fig)


@pytest.mark.parametrize("empty", [False, True])
def test_no_completions_keeps_counts_and_explains_absent_cdf(
    outcomes: TrafficResults, empty: bool
) -> None:
    """Keep outcome counts visible when completion latencies are absent.

    Args:
        outcomes: Two-trial traffic-results fixture.
        empty: Whether to remove all arrivals instead of only completed files.
    """
    results = TrafficResults((() if empty else outcomes.files[0][1:],), (0.01,))
    ax = results.plot_outcomes()
    try:
        assert [cast(Rectangle, bar).get_height() for bar in ax.patches] == (
            [0, 0, 0] if empty else [0, 1, 1]
        )
        latency_ax = results.plot_latency_cdf()
        assert not latency_ax.lines
        assert latency_ax.texts[0].get_text() == ("No arrivals" if empty else "No completed files")
        plt.close(cast(Figure, latency_ax.figure))
        ax.figure.canvas.draw()
    finally:
        plt.close(cast(Figure, ax.figure))


@pytest.mark.parametrize("trial", [-1, 2, True, 0.5])
def test_outcome_plot_rejects_invalid_trial(
    outcomes: TrafficResults, trial: int | bool | float
) -> None:
    """Reject invalid trial selections.

    Args:
        outcomes: Two-trial traffic-results fixture.
        trial: Out-of-range index or invalid trial-selector value.
    """
    with pytest.raises(IndexError, match="trial"):
        outcomes.plot_outcomes(trial=trial)  # ty: ignore[invalid-argument-type]  # Exercise invalid input validation.


def test_outcome_plot_rejects_axes_sequences(outcomes: TrafficResults) -> None:
    """Require a single plotting axis rather than an axes sequence.

    Args:
        outcomes: Two-trial traffic-results fixture.
    """
    fig, ax = plt.subplots()
    try:
        with pytest.raises(TypeError, match="Axes"):
            outcomes.plot_outcomes(ax=(ax,))  # ty: ignore[invalid-argument-type]  # Exercise invalid input validation.
    finally:
        plt.close(fig)


def test_outcome_selection_uses_cell_mapping_without_dense_history(
    outcomes: TrafficResults,
) -> None:
    """Filter outcomes by the scheduling cell map without dense history.

    Args:
        outcomes: Two-trial traffic-results fixture.
    """
    mapping = SchedulingSnapshot(ues=(UeServiceRecord(0, 2), UeServiceRecord(1, 3)))
    results = replace(outcomes, scheduling=(mapping, mapping))
    ax = results.plot_outcomes(cell=2)
    try:
        assert [cast(Rectangle, bar).get_height() for bar in ax.patches] == [2, 0, 1]
        assert "Cell 2 · 2 runs · Observation window · 30 ms total" in ax.get_title()
        assert "66.7%" in ax.texts[0].get_text()
        latency_ax = results.plot_latency_cdf(cell=2)
        assert "n=2 / 3" in latency_ax.get_title()
        assert "p95=3.9" in latency_ax.texts[0].get_text()
        plt.close(cast(Figure, latency_ax.figure))
    finally:
        plt.close(cast(Figure, ax.figure))


def test_outcome_ue_filter_and_unknown_cell_mapping(outcomes: TrafficResults) -> None:
    """Support UE filtering and reject cell filtering without a mapping.

    Args:
        outcomes: Two-trial traffic-results fixture.
    """
    ax = outcomes.plot_outcomes(trial=0, ue=1)
    try:
        assert [cast(Rectangle, bar).get_height() for bar in ax.patches] == [0, 1, 0]
        assert "UE 1 · Observation window · 10 ms" in ax.get_title()
    finally:
        plt.close(cast(Figure, ax.figure))
    with pytest.raises(ValueError, match="mapping"):
        outcomes.plot_outcomes(cell=0)


@pytest.mark.parametrize("selection", [{"ue": True}, {"cell": -1}, {"ue": 0, "cell": 0}])
def test_outcome_selection_rejects_ambiguous_or_invalid_ids(
    outcomes: TrafficResults, selection: dict[str, bool] | dict[str, int]
) -> None:
    """Reject invalid identifiers and simultaneous UE and cell selections.

    Args:
        outcomes: Two-trial traffic-results fixture.
        selection: Invalid UE/cell keyword selection to exercise.
    """
    with pytest.raises(ValueError):
        outcomes.plot_outcomes(**selection)  # ty: ignore[invalid-argument-type]  # Exercise invalid input validation.


@pytest.mark.parametrize("method", ["plot_outcomes", "plot_latency_cdf"])
def test_titles_identify_observed_slots(outcomes: TrafficResults, method: str) -> None:
    """Identify the observed slot interval in each outcome plot title.

    Args:
        outcomes: Two-trial traffic-results fixture.
        method: TrafficResults plotting method to exercise.
    """
    results = replace(outcomes, slot_durations=(0.0005, 0.0005))
    ax = getattr(results, method)(trial=0)
    try:
        assert "Slots [0, 20) · 10 ms" in ax.get_title()
        assert "Trial" not in ax.get_title()
    finally:
        plt.close(ax.figure)


def test_nonintegral_slot_duration_preserves_actual_observation_time() -> None:
    """Keep the actual observation duration when it spans a fractional slot."""
    results = TrafficResults(((),), (0.0104,), slot_durations=(0.001,))
    ax = results.plot_outcomes()
    try:
        assert "Observation window · 10.4 ms" in ax.get_title()
        assert "Slots" not in ax.get_title()
    finally:
        plt.close(cast(Figure, ax.figure))

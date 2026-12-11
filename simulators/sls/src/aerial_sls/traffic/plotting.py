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

"""Independent traffic rate, buffer-state and file-delivery plots."""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import groupby
from typing import TYPE_CHECKING, Literal

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.ticker import MaxNLocator

from .metrics import (
    _file_groups,
    _percentile,
    _positive_number,
    _profile_data,
    _ProfileData,
    _service_summary,
)

if TYPE_CHECKING:
    from .results import TrafficResults

_MAX_SHADED_SLOTS = 500


def _observation_window(
    results: TrafficResults, index: int, slot_range: Sequence[int] | None
) -> tuple[tuple[int, int] | None, float]:
    duration = results.trial_durations[index]
    slot_duration = results.slot_durations[index] if results.slot_durations else None
    history = results.history[index] if results.history else None
    if slot_duration is None and history is not None:
        slot_duration = duration / history.num_slots
    if slot_duration is None:
        return None, duration * 1000
    if slot_range is None:
        slots = duration / slot_duration
        if not math.isclose(slots, round(slots), rel_tol=1e-9, abs_tol=1e-9):
            return None, duration * 1000
        return (0, round(slots)), duration * 1000
    start, stop = slot_range
    return (start, stop), (stop - start) * slot_duration * 1000


def _selection_label(
    results: TrafficResults,
    indices: Sequence[int],
    ue: int | None,
    cell: int | None,
    *,
    slot_range: Sequence[int] | None = None,
) -> str:
    population = f"UE {ue}" if ue is not None else f"Cell {cell}" if cell is not None else "All UEs"
    observations = [_observation_window(results, index, slot_range) for index in indices]
    windows = {window for window, _ in observations}
    window = next(iter(windows)) if len(windows) == 1 else None
    if window is not None:
        start, stop = window
        window_label = f"Slots [{start}, {stop})"
    else:
        window_label = "Observation window"
    runs = f"{len(indices)} runs · " if len(indices) > 1 else ""
    duration = sum(milliseconds for _, milliseconds in observations)
    total = " total" if len(indices) > 1 else ""
    return f"{population} · {runs}{window_label} · {duration:g} ms{total}"


def _traffic_axis(ax: Axes | None, *, figsize: tuple[int, int] = (6, 4)) -> Axes:
    if ax is None:
        return plt.subplots(figsize=figsize, layout="constrained")[1]
    if not isinstance(ax, Axes):
        raise TypeError("ax must be a matplotlib Axes")
    return ax


def _shade_slots(ax: Axes, data: _ProfileData, time_unit: str) -> None:
    pattern = data["slot_pattern"]
    if pattern is None or set(pattern) == {"D"}:
        return
    edges = data["slot_edges"]
    if edges[-1] - edges[0] > _MAX_SHADED_SLOTS:
        ax.set_title(
            ax.get_title()
            + f"\nSlot shading omitted; use slot_range for at most {_MAX_SHADED_SLOTS} slots"
        )
        return
    scale = (data["time_edges_ms"][-1] - data["time_edges_ms"][0]) / (edges[-1] - edges[0])
    if time_unit == "slot":
        scale = 1
    spans: dict[str, list[tuple[float, float]]] = {"U": [], "S": []}
    for kind, slots in groupby(range(edges[0], edges[-1]), key=lambda s: pattern[s % len(pattern)]):
        group = list(slots)
        if kind in spans:
            spans[kind].append((group[0] * scale, len(group) * scale))
    for kind, color in (("U", "#56B4E9"), ("S", "#999999")):
        if spans[kind]:
            ax.broken_barh(
                spans[kind],
                (0, 1),
                transform=ax.get_xaxis_transform(),
                facecolors=color,
                alpha=0.15,
                zorder=0,
                label=f"{kind} slots",
            )


def _plot_rates(ax: Axes, data: _ProfileData, edges: Sequence[float]) -> None:
    for key, label, color in (
        ("offered_mbps", "Arriving payload", "#0072B2"),
        ("delivered_mbps", "Acknowledged payload", "#009E73"),
        ("discarded_mbps", "Discarded payload", "#D55E00"),
    ):
        rates = data[key]
        if rates is not None:
            ax.step(edges, (*rates, rates[-1]), where="post", label=label, color=color)
    expected = data["expected_offered_mbps"]
    if expected is not None:
        ax.axhline(expected, ls="--", color="#555555", label="Configured mean arrival rate")
    if data["delivered_mbps"] is None:
        ax.text(
            0.99,
            0.95,
            "Delivery timestamps unavailable",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize="small",
        )
    ax.set_ylabel("Payload rate (Mbps)")


def _plot_buffers(ax: Axes, data: _ProfileData, time_unit: str) -> None:
    times = (
        data["sample_times_ms"] if time_unit == "ms" else tuple(s + 1 for s in data["sample_slots"])
    )
    for key, label, color in (
        ("queued_bits", "Queued", "#0072B2"),
        ("in_flight_bits", "In flight", "#CC79A7"),
        ("outstanding_bits", "Total outstanding", "#E69F00"),
    ):
        ax.step(
            times,
            data[key],
            where="post",
            marker="." if len(times) < 200 else None,
            label=label,
            color=color,
            linestyle="--" if key == "outstanding_bits" else "-",
        )
    ax.set_ylabel("Payload (bits)")


def _plot_traffic_profile_ax(
    results: TrafficResults,
    *,
    kind: Literal["rates", "buffers"],
    trial: int | None = 0,
    ue: int | None = None,
    cell: int | None = None,
    bin_slots: int = 1,
    slot_range: Sequence[int] | None = None,
    time_unit: str = "ms",
    ax: Axes | None = None,
) -> Axes:
    if kind not in {"rates", "buffers"}:
        raise ValueError("unknown traffic profile plot kind")
    if time_unit not in {"ms", "slot"}:
        raise ValueError("time_unit must be 'ms' or 'slot'")
    data = _profile_data(
        results,
        trial=trial,
        ue=ue,
        cell=cell,
        bin_slots=bin_slots,
        slot_range=slot_range,
    )
    assert trial is not None
    ax = _traffic_axis(ax, figsize=(10, 4))
    edges = data["time_edges_ms"] if time_unit == "ms" else data["slot_edges"]
    if kind == "rates":
        _plot_rates(ax, data, edges)
        detail = f"Payload rates · {bin_slots}-slot bins"
    else:
        _plot_buffers(ax, data, time_unit)
        detail = f"Buffer state · last sample per {bin_slots}-slot bin"
    window = (data["slot_edges"][0], data["slot_edges"][-1])
    selection = _selection_label(results, (trial,), ue, cell, slot_range=window)
    pattern = data["slot_pattern"]
    context = f" · slots {pattern}" if pattern else ""
    ax.set(
        xlabel="Elapsed time (ms)" if time_unit == "ms" else "Wall-clock slot boundary",
        xlim=(edges[0], edges[-1]),
        title=f"{selection}{context}\n{detail}",
    )
    _shade_slots(ax, data, time_unit)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize="small", ncols=2)
    ax.grid(alpha=0.2)
    return ax


def _plot_traffic_outcomes_ax(
    results: TrafficResults,
    *,
    trial: int | None = None,
    ue: int | None = None,
    cell: int | None = None,
    ax: Axes | None = None,
) -> Axes:
    indices, groups = _file_groups(results, trial=trial, ue=ue, cell=cell)
    counts = dict.fromkeys(("completed", "failed", "unfinished"), 0)
    for records in groups:
        for file in records:
            counts[file.outcome] += 1
    ax = _traffic_axis(ax)
    bars = ax.bar(
        [name.capitalize() for name in counts],
        list(counts.values()),
        color=("#0072B2", "#D55E00", "#E69F00"),
    )
    total = sum(counts.values())
    ax.bar_label(
        bars,
        labels=[f"{count}\n({count / total:.1%})" if total else "0" for count in counts.values()],
        padding=3,
    )
    ax.set(
        ylabel="Files",
        title=f"{_selection_label(results, indices, ue, cell)}\nOutcomes: {total} arrivals",
        ylim=(0, max(counts.values()) * 1.3 + 1),
    )
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    return ax


def _plot_traffic_latency_cdf_ax(
    results: TrafficResults,
    *,
    trial: int | None = None,
    ue: int | None = None,
    cell: int | None = None,
    ax: Axes | None = None,
) -> Axes:
    indices, groups = _file_groups(results, trial=trial, ue=ue, cell=cell)
    total = sum(len(group) for group in groups)
    latencies_ms = [
        1000 * file.latency for group in groups for file in group if file.latency is not None
    ]
    ax = _traffic_axis(ax)
    if latencies_ms:
        ax.ecdf(latencies_ms, color="#0072B2")
        statistics = " · ".join(
            f"p{int(fraction * 100)}={_percentile(latencies_ms, fraction):.3g}"
            for fraction in (0.5, 0.95, 0.99)
        )
        ax.text(
            0.98,
            0.05,
            f"{statistics} ms\nObserved sample percentiles",
            ha="right",
            va="bottom",
            transform=ax.transAxes,
            fontsize="small",
        )
    else:
        ax.text(
            0.5,
            0.5,
            "No arrivals" if not total else "No completed files",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
    ax.set(
        xlabel="Completion latency (ms)",
        ylabel="Cumulative fraction",
        title=f"{_selection_label(results, indices, ue, cell)}\n"
        f"Completed files only: n={len(latencies_ms)} / {total}",
        ylim=(0, 1.05),
    )
    ax.grid(alpha=0.25)
    return ax


def _plot_traffic_payload_ax(
    results: TrafficResults,
    *,
    trial: int | None = None,
    ue: int | None = None,
    cell: int | None = None,
    ax: Axes | None = None,
) -> Axes:
    indices, groups = _file_groups(results, trial=trial, ue=ue, cell=cell)
    summary = _service_summary(
        results, trial=trial, ue=ue, cell=cell, file_selection=(indices, groups)
    )
    bits = [
        summary["delivered_bits"],
        summary["discarded_bits"],
        summary["queued_bits"],
        summary["in_flight_bits"],
    ]
    ax = _traffic_axis(ax)
    bars = ax.bar(
        ["Delivered", "Discarded", "Queued", "In flight"],
        [value / 1e6 for value in bits],
        color=("#0072B2", "#D55E00", "#E69F00", "#CC79A7"),
    )
    total = summary["arrived_bits"]
    ax.bar_label(
        bars, labels=[f"{value / total:.1%}" if total else "0" for value in bits], padding=3
    )
    ax.set(
        ylabel="Payload (Mbit)",
        ylim=(0, max(bits, default=0) / 1e6 * 1.2 + 1e-6),
        title=f"{_selection_label(results, indices, ue, cell)}\nPayload accounting",
    )
    return ax


def _plot_traffic_deadline_ax(
    results: TrafficResults,
    *,
    deadline_ms: float,
    trial: int | None = None,
    ue: int | None = None,
    cell: int | None = None,
    ax: Axes | None = None,
) -> Axes:
    deadline_ms = _positive_number(deadline_ms, "deadline_ms")
    indices, groups = _file_groups(results, trial=trial, ue=ue, cell=cell)
    summary = _service_summary(
        results,
        trial=trial,
        ue=ue,
        cell=cell,
        deadline_ms=deadline_ms,
        file_selection=(indices, groups),
    )
    deadline = summary["deadline"]
    assert deadline is not None
    counts = [deadline["met_files"], deadline["missed_files"], deadline["recent_arrivals_excluded"]]
    ax = _traffic_axis(ax)
    bars = ax.bar(["Met", "Missed", "Too recent"], counts, color=("#0072B2", "#D55E00", "#999999"))
    ax.bar_label(bars, padding=3)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    fraction = deadline["met_fraction"]
    rate = "N/A" if fraction is None else f"{fraction:.1%}"
    ax.set(
        ylabel="Files",
        ylim=(0, max(counts) * 1.2 + 1),
        title=f"{_selection_label(results, indices, ue, cell)}\n"
        f"Delivered within {deadline_ms:g} ms: {rate}; {deadline['eligible_files']} eligible",
    )
    return ax

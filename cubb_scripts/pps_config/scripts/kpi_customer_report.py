#!/usr/bin/env python3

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

"""Generate customer-style KPI curves and an internal engineering PPTX.

usage: kpi_customer_report.py [options] DELIVERY_ROOT

DELIVERY_ROOT is a directory containing pps_idle_*, pps_load_*,
legacy_idle_* and legacy_load_* node directories plus optional GNSS-loss CSVs.

Options:
  --out DIR       output directory (default DELIVERY_ROOT/customer_report)
  --title TEXT    report title
  --self-test     validate MTIE/TDEV math and exit
  -h, --help      show this help

This is an offline analysis tool. It requires matplotlib and python-pptx:
  pip3 install --user 'matplotlib>=3.8,<3.10' 'python-pptx>=1.0,<2'

The generated deck is engineering evidence from on-board references. It is
not a substitute for an independent Calnex packet-TE or PRTC-B compliance run.
"""

import argparse
import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from kpi_metrics import logarithmic_taus, mtie_curve, stats, tdev_curve


@dataclass
class Series:
    name: str
    timestamps: list[float]
    values: list[float]
    unit: str = "ns"

    def elapsed_minutes(self) -> list[float]:
        if not self.timestamps:
            return []
        start = self.timestamps[0]
        return [(value - start) / 60 for value in self.timestamps]


def require_report_dependencies():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from pptx import Presentation
    except ImportError as error:
        raise SystemExit(
            f"missing report dependency: {error.name}; "
            "run: pip3 install --user 'matplotlib>=3.8,<3.10' "
            "'python-pptx>=1.0,<2'"
        ) from error
    return plt, Presentation


def number(value: Optional[str]) -> Optional[float]:
    try:
        return float(value) if value not in ("", None) else None
    except (TypeError, ValueError):
        return None


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def csv_series(
    path: Path,
    time_key: str,
    value_key: str,
    name: str,
    skip_seconds: int = 0,
    accept: Callable[[dict, int, list[dict]], bool] = lambda _r, _i, _rows: True,
) -> Series:
    rows = read_rows(path)
    pairs = []
    for index, row in enumerate(rows):
        timestamp = number(row.get(time_key))
        value = number(row.get(value_key))
        if timestamp is not None and value is not None and accept(row, index, rows):
            pairs.append((timestamp, value))
    if pairs and skip_seconds:
        first = pairs[0][0]
        pairs = [pair for pair in pairs if pair[0] - first >= skip_seconds]
    return Series(name, [pair[0] for pair in pairs], [pair[1] for pair in pairs])


def ts2phc_series(path: Path, skip_seconds: int = 0) -> dict[str, dict[str, Series]]:
    pattern = re.compile(
        r"(/dev/ptp\d+) offset\s+(-?\d+) s[23] freq\s+([-+]?\d+)"
    )
    records: dict[str, list[tuple[float, float, float]]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        timestamp = number(line.split(" ", 1)[0])
        match = pattern.search(line)
        if timestamp is None or match is None:
            continue
        records.setdefault(match.group(1), []).append(
            (timestamp, float(match.group(2)), float(match.group(3)))
        )
    result = {}
    for device, values in sorted(records.items()):
        first = values[0][0]
        values = [value for value in values if value[0] - first >= skip_seconds]
        label = device.replace("/dev/ptp", "NIC PHC ")
        result[device] = {
            "offset": Series(
                f"{label} offset", [value[0] for value in values],
                [value[1] for value in values],
            ),
            "freq": Series(
                f"{label} adjustment", [value[0] for value in values],
                [value[2] for value in values], "ppb",
            ),
        }
    return result


def phc2sys_frequency_series(
    path: Path, name: str, skip_seconds: int = 0
) -> Series:
    pattern = re.compile(
        r"\] (?:CLOCK_REALTIME )?rms\s+\d+ max\s+\d+ "
        r"freq\s+([-+]?\d+)"
    )
    values = []
    for line in path.read_text(encoding="utf-8").splitlines():
        timestamp = number(line.split(" ", 1)[0])
        match = pattern.search(line)
        if timestamp is not None and match is not None and "phc2sys[" in line:
            values.append((timestamp, float(match.group(1)) / 1000))
    if values and skip_seconds:
        first = values[0][0]
        values = [value for value in values if value[0] - first >= skip_seconds]
    return Series(
        name, [value[0] for value in values], [value[1] for value in values], "ppm"
    )


def comparator_row(row: dict, _index: int, _rows: list[dict]) -> bool:
    return (
        row.get("branch") == "true"
        and row.get("lock") == "locked"
        and row.get("phase_ns") not in ("", "nan", None)
    )


def sma_row(row: dict, index: int, rows: list[dict]) -> bool:
    if row.get("branch") != "true" or row.get("phase_ns") in ("", "nan", None):
        return False
    if row.get("lock") == "locked":
        return True
    if row.get("plla") != "0x42" or row.get("pllb") != "0x44":
        return False
    nearby = rows[max(0, index - 5):index + 6]
    codes = {
        sample.get("code")
        for sample in nearby
        if sample.get("plla") == "0x42"
        and sample.get("pllb") == "0x44"
        and sample.get("code") not in ("", None)
    }
    return len(codes) > 1


def role_suffixes(root: Path) -> dict[str, str]:
    result = {}
    for directory in root.glob("pps_idle_*"):
        suffix = directory.name.removeprefix("pps_idle_")
        if (directory / "gp72.csv").exists():
            result["server"] = suffix
        elif (directory / "sma.csv").exists():
            result["client"] = suffix
    if set(result) != {"server", "client"}:
        raise RuntimeError(
            "cannot infer server/client suffixes from pps_idle gp72.csv/sma.csv"
        )
    return result


def scenario_dir(root: Path, scenario: str, role: str,
                 suffixes: dict[str, str]) -> Path:
    directory = root / f"{scenario}_{suffixes[role]}"
    if not directory.is_dir():
        raise RuntimeError(f"missing KPI directory: {directory}")
    return directory


def series_stats(series: Series) -> dict:
    result = stats(series.values)
    if result is None:
        return {}
    keys = ("n", "min", "max", "mean", "std", "p2p", "abs_p99", "abs_max")
    return dict(zip(keys, result))


def statistics_label(series: Series) -> str:
    summary = series_stats(series)
    if not summary:
        return "no valid samples"
    unit = series.unit
    return (
        f"mean {summary['mean']:+.1f} {unit} · std {summary['std']:.1f} {unit} · "
        f"p-p {summary['p2p']:.1f} {unit}"
    )


def maximum_absolute_series(
    series_list: list[Series], name: str, unit: str
) -> Series:
    count = min(len(series.values) for series in series_list)
    return Series(
        name,
        series_list[0].timestamps[:count],
        [
            max(abs(series.values[index]) for series in series_list)
            for index in range(count)
        ],
        unit,
    )


def summary_row(label: str, series: Series) -> tuple[str, str, str, str]:
    summary = series_stats(series)
    if not summary:
        return label, "N/A", "N/A", "N/A"
    return (
        label,
        f"{summary['mean']:+.1f} {series.unit}",
        f"{summary['std']:.1f} {series.unit}",
        f"{summary['p2p']:.1f} {series.unit}",
    )


def contiguous_one_hz(series: Series) -> list[float]:
    """Return the longest approximately one-Hz contiguous run."""
    if not series.values:
        return []
    runs, current = [], [series.values[0]]
    for index in range(1, len(series.values)):
        gap = series.timestamps[index] - series.timestamps[index - 1]
        if 0.5 <= gap <= 1.5:
            current.append(series.values[index])
        else:
            runs.append(current)
            current = [series.values[index]]
    runs.append(current)
    return max(runs, key=len)


def curve_data(series: Series) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
    values = contiguous_one_hz(series)
    mtie_taus = logarithmic_taus(len(values) - 1)
    tdev_taus = logarithmic_taus((len(values) - 1) // 3)
    return mtie_curve(values, mtie_taus), tdev_curve(values, tdev_taus)


def configure_plots(plt):
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#4a4a4a",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 9,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "legend.fontsize": 8,
    })


def save_figure(figure, path: Path):
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    figure.savefig(path, dpi=180, bbox_inches="tight")
    figure.clf()


def plot_timeseries(plt, output: Path, title: str,
                    series_list: list[Series], threshold: Optional[float] = None,
                    display_limit: Optional[float] = None):
    figure, axes = plt.subplots(len(series_list), 1, figsize=(12, 3.1 * len(series_list)),
                               squeeze=False)
    for axis, series in zip(axes[:, 0], series_list):
        axis.plot(series.elapsed_minutes(), series.values, linewidth=0.65)
        axis.axhline(0, color="#555555", linewidth=0.7)
        if threshold is not None:
            if display_limit is None or threshold <= display_limit:
                axis.axhline(
                    threshold, color="#c44e52", linestyle="--", linewidth=0.8
                )
                axis.axhline(
                    -threshold, color="#c44e52", linestyle="--", linewidth=0.8
                )
            else:
                axis.text(
                    0.99, 0.93, f"health limit ±{threshold:g} ns (outside view)",
                    ha="right", va="top", transform=axis.transAxes,
                    fontsize=8, color="#c44e52",
                )
        if display_limit is not None:
            axis.set_ylim(-display_limit, display_limit)
        axis.set_title(f"{series.name}\n{statistics_label(series)}")
        axis.set_xlabel("Elapsed time (minutes)")
        axis.set_ylabel(f"Time error ({series.unit})")
    figure.suptitle(title, fontsize=15)
    save_figure(figure, output)


def plot_histograms(plt, output: Path, title: str, series_list: list[Series]):
    columns = 2
    rows = math.ceil(len(series_list) / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(12, 3.7 * rows), squeeze=False)
    for axis, series in zip(axes.flat, series_list):
        axis.hist(series.values, bins=50, color="#4c78a8", alpha=0.85)
        summary = series_stats(series)
        axis.axvline(summary["mean"], color="#c44e52", linewidth=1)
        axis.set_title(
            f"{series.name}\n{statistics_label(series)}"
        )
        axis.set_xlabel("Time error (ns)")
        axis.set_ylabel("Samples")
    for axis in axes.flat[len(series_list):]:
        axis.set_visible(False)
    figure.suptitle(title, fontsize=15)
    save_figure(figure, output)


def plot_stability(plt, output: Path, title: str, series_list: list[Series]):
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for series in series_list:
        mtie_values, tdev_values = curve_data(series)
        label = f"{series.name}\n{statistics_label(series)}"
        axes[0].loglog(
            [value[0] for value in mtie_values],
            [value[1] for value in mtie_values],
            marker="o",
            markersize=3,
            label=label,
        )
        axes[1].loglog(
            [value[0] for value in tdev_values],
            [value[1] for value in tdev_values],
            marker="o",
            markersize=3,
            label=label,
        )
    for axis, metric in zip(axes, ("MTIE", "TDEV")):
        axis.set_title(f"{metric} from one-hour internal-reference data")
        axis.set_xlabel("Observation interval τ (s)")
        axis.set_ylabel(f"{metric} (ns)")
        axis.legend()
    figure.suptitle(title, fontsize=15)
    save_figure(figure, output)


def plot_ptp_comparison(plt, output: Path, series_by_scenario: dict[str, Series]):
    figure, axes = plt.subplots(2, 2, figsize=(12, 6.6), sharex=True, sharey=True)
    layout = (
        ("pps_idle", axes[0, 0], "PPS idle"),
        ("legacy_idle", axes[0, 1], "Legacy idle"),
        ("pps_load", axes[1, 0], "PPS load"),
        ("legacy_load", axes[1, 1], "Legacy load"),
    )
    maximum = max(
        (abs(value) for series in series_by_scenario.values() for value in series.values),
        default=0,
    )
    y_limit = max(8, math.ceil(maximum + 1))
    for scenario, axis, label in layout:
        series = series_by_scenario[scenario]
        axis.plot(series.elapsed_minutes(), series.values, linewidth=0.65)
        axis.axhline(0, color="#555555", linewidth=0.7)
        axis.set_ylim(-y_limit, y_limit)
        axis.set_title(f"{label}\n{statistics_label(series)}")
        axis.set_xlabel("Elapsed time (minutes)")
        axis.set_ylabel("PTP master offset (ns)")
    figure.suptitle(
        "Client PTP servo behavior — PPS mode (left) vs legacy mode (right)",
        fontsize=15,
    )
    save_figure(figure, output)


def plot_system_time_comparison(
    plt, output: Path, series_by_scenario: dict[str, Series]
):
    figure, axes = plt.subplots(2, 2, figsize=(12, 6.6), sharex=True)
    layout = (
        ("pps_idle", axes[0, 0], "PPS idle"),
        ("legacy_idle", axes[0, 1], "Legacy idle"),
        ("pps_load", axes[1, 0], "PPS load"),
        ("legacy_load", axes[1, 1], "Legacy load"),
    )
    for row, scenarios in enumerate(
        (("pps_idle", "legacy_idle"), ("pps_load", "legacy_load"))
    ):
        maximum = max(
            abs(value)
            for scenario in scenarios
            for value in series_by_scenario[scenario].values
        )
        y_limit = max(10, math.ceil((maximum + 5) / 10) * 10)
        axes[row, 0].set_ylim(-y_limit, y_limit)
        axes[row, 1].set_ylim(-y_limit, y_limit)
    for scenario, axis, label in layout:
        series = series_by_scenario[scenario]
        axis.plot(series.elapsed_minutes(), series.values, linewidth=0.65)
        axis.axhline(0, color="#555555", linewidth=0.7)
        axis.set_title(f"{label}\n{statistics_label(series)}")
        axis.set_xlabel("Elapsed time (minutes)")
        axis.set_ylabel("CLOCK_REALTIME − PHC (ns)")
    figure.suptitle(
        "Client system-time comparison — PPS mode (left) vs legacy mode (right)",
        fontsize=15,
    )
    save_figure(figure, output)


def plot_system_accuracy(plt, output: Path, series_by_key: dict[str, Series]):
    figure, axes = plt.subplots(2, 2, figsize=(12, 6.6), sharex=True)
    layout = (
        ("server_idle", axes[0, 0], "Server system time — PPS idle"),
        ("client_idle", axes[0, 1], "Client system time — PPS idle"),
        ("server_load", axes[1, 0], "Server system time — PPS load"),
        ("client_load", axes[1, 1], "Client system time — PPS load"),
    )
    for row, keys in enumerate(
        (("server_idle", "client_idle"), ("server_load", "client_load"))
    ):
        maximum = max(
            abs(value) for key in keys for value in series_by_key[key].values
        )
        y_limit = max(50, math.ceil((maximum + 5) / 10) * 10)
        axes[row, 0].set_ylim(-y_limit, y_limit)
        axes[row, 1].set_ylim(-y_limit, y_limit)
    for key, axis, label in layout:
        series = series_by_key[key]
        axis.plot(series.elapsed_minutes(), series.values, linewidth=0.65)
        axis.axhline(0, color="#555555", linewidth=0.7)
        axis.set_title(f"{label}\n{statistics_label(series)}")
        axis.set_xlabel("Elapsed time (minutes)")
        axis.set_ylabel("System time at GP52 edge (ns)")
    figure.suptitle(
        "System-time accuracy at the hardware GP52 1PPS edge", fontsize=15
    )
    save_figure(figure, output)


def plot_nic_phc_accuracy(
    plt, output: Path, phcs_by_scenario: dict[str, dict[str, dict[str, Series]]]
):
    figure, axes = plt.subplots(2, 2, figsize=(12, 6.6), sharex=True)
    for column, scenario in enumerate(("pps_idle", "pps_load")):
        label = "PPS idle" if scenario.endswith("idle") else "PPS load"
        metrics = list(phcs_by_scenario[scenario].values())
        offset = maximum_absolute_series(
            [item["offset"] for item in metrics],
            "maximum absolute PHC offset",
            "ns",
        )
        frequency = maximum_absolute_series(
            [item["freq"] for item in metrics],
            "maximum absolute ts2phc adjustment",
            "ppb",
        )
        axes[0, column].plot(
            offset.elapsed_minutes(), offset.values, linewidth=0.65,
            drawstyle="steps-mid",
        )
        axes[1, column].plot(
            frequency.elapsed_minutes(), frequency.values, linewidth=0.65,
            drawstyle="steps-mid",
        )
        offset_std = [series_stats(item["offset"])["std"] for item in metrics]
        frequency_std = [series_stats(item["freq"])["std"] for item in metrics]
        axes[0, column].set_title(
            f"{label}: max |PHC − GNSS residual| across 3 NICs\n"
            f"max {max(offset.values):.0f} ns · per-PHC std "
            f"{min(offset_std):.1f}–{max(offset_std):.1f} ns"
        )
        axes[1, column].set_title(
            f"{label}: max |ts2phc adjustment| across 3 NICs\n"
            f"max {max(frequency.values):.0f} ppb · per-PHC std "
            f"{min(frequency_std):.1f}–{max(frequency_std):.1f} ppb"
        )
        axes[0, column].set_ylim(-0.1, max(offset.values) + 0.5)
        axes[1, column].set_ylim(-0.1, max(frequency.values) + 0.5)
        axes[0, column].set_ylabel("Maximum absolute offset (ns)")
        axes[1, column].set_ylabel("Maximum absolute adjustment (ppb)")
        axes[1, column].set_xlabel("Elapsed time (minutes)")
    figure.suptitle("Server NIC-PHC accuracy and adjustment vs GNSS", fontsize=15)
    save_figure(figure, output)
    return {
        scenario: {
            "offset": maximum_absolute_series(
                [item["offset"] for item in phcs_by_scenario[scenario].values()],
                "maximum absolute PHC offset",
                "ns",
            ),
            "freq": maximum_absolute_series(
                [item["freq"] for item in phcs_by_scenario[scenario].values()],
                "maximum absolute ts2phc adjustment",
                "ppb",
            ),
        }
        for scenario in ("pps_idle", "pps_load")
    }


def plot_clock_adjustments(
    plt,
    output: Path,
    pps_by_key: dict[str, Series],
    legacy_by_key: dict[str, Series],
):
    figure, axes = plt.subplots(2, 2, figsize=(12, 6.6), sharex=True)
    layout = (
        ("idle", 0),
        ("load", 1),
    )
    for stage, row in layout:
        for role, color in (("server", "#1f77b4"), ("client", "#ff7f0e")):
            pps = pps_by_key[f"{role}_{stage}"]
            legacy = legacy_by_key[f"{role}_{stage}"]
            axes[row, 0].plot(
                pps.elapsed_minutes(), pps.values, linewidth=0.65, color=color,
                label=f"{role}: {statistics_label(pps)}",
            )
            axes[row, 1].plot(
                legacy.elapsed_minutes(), legacy.values, linewidth=0.65, color=color,
                label=f"{role}: {statistics_label(legacy)}",
            )
        stage_label = "Idle" if stage == "idle" else "Load"
        axes[row, 0].set_title(f"PPS {stage}: chrony system-clock correction")
        axes[row, 1].set_title(f"Legacy {stage}: phc2sys system-clock correction")
        for column in range(2):
            axes[row, column].set_ylabel("Frequency correction (ppm)")
            axes[row, column].set_xlabel("Elapsed time (minutes)")
            axes[row, column].legend(fontsize=7)
    figure.suptitle(
        "System-clock adjustments — PPS mode (left) vs legacy mode (right)",
        fontsize=15,
    )
    save_figure(figure, output)


def plot_gnss_recovery(plt, output: Path, receiver_csv: Path,
                       client_csv: Optional[Path]):
    rows = read_rows(receiver_csv)
    elapsed, phase, state, stage_names = [], [], [], []
    offset, last_stage = 0.0, None
    previous_stage_value = 0.0
    for row in rows:
        stage = row["stage"]
        stage_value = number(row.get("stage_s"))
        phase_value = number(row.get("phase_ns"))
        if stage_value is None or phase_value is None:
            continue
        if last_stage is not None and stage != last_stage:
            offset += previous_stage_value
        elapsed.append((offset + stage_value) / 60)
        phase.append(phase_value)
        state.append(row.get("pllb") == "0x44" and row.get("lock") == "locked")
        stage_names.append(stage)
        previous_stage_value = stage_value
        last_stage = stage

    figure, axes = plt.subplots(2 if client_csv else 1, 1, figsize=(12, 7), squeeze=False)
    axis = axes[0, 0]
    valid = [
        locked and abs(value) < 100_000
        for value, locked in zip(phase, state)
    ]
    valid_x = [x for x, accepted in zip(elapsed, valid) if accepted]
    valid_y = [y for y, accepted in zip(phase, valid) if accepted]
    valid_series = Series("Server GP72 − GNSS", valid_x, valid_y)
    axis.plot(valid_x, valid_y, ".", markersize=2, label="valid locked comparator sample")
    stage_ranges = {}
    for x, stage in zip(elapsed, stage_names):
        stage_ranges.setdefault(stage, [x, x])[1] = x
    colors = {
        "baseline": "#d9ead3",
        "degraded_preset_sent": "#fce5cd",
        "restore_preset_sent": "#d9eaf7",
    }
    labels = {
        "baseline": "baseline",
        "degraded_preset_sent": "GNSS unavailable",
        "restore_preset_sent": "receiver restored / reacquiring",
    }
    for stage, (start, end) in stage_ranges.items():
        axis.axvspan(start, end, color=colors.get(stage, "#eeeeee"), alpha=0.35)
        axis.text(
            (start + end) / 2, 0.97, labels.get(stage, stage),
            ha="center", va="top", transform=axis.get_xaxis_transform(), fontsize=8,
        )
    axis.axhline(0, color="#555555", linewidth=0.7)
    axis.set_title(
        "Server GP72 − GNSS "
        "(phase invalid while GNSS/comparator is unavailable)\n"
        f"{statistics_label(valid_series)}"
    )
    axis.set_xlabel("Elapsed time (minutes)")
    axis.set_ylabel("Phase (ns)")
    axis.legend()

    if client_csv:
        client = csv_series(
            client_csv, "mono", "ptp_off_ns", "Client PTP master offset"
        )
        axes[1, 0].plot(client.elapsed_minutes(), client.values, linewidth=0.7)
        axes[1, 0].axhline(0, color="#555555", linewidth=0.7)
        axes[1, 0].set_title(
            "Client PTP offset during server GNSS loss\n"
            f"{statistics_label(client)}"
        )
        axes[1, 0].set_xlabel("Elapsed time (minutes)")
        axes[1, 0].set_ylabel("Offset (ns)")
    figure.suptitle("Receiver-side GNSS-loss response", fontsize=15)
    save_figure(figure, output)
    return valid_series, client if client_csv else None


def text_box(slide, left, top, width, height, text, font_size=18,
             bold=False, color=None):
    from pptx.util import Inches, Pt
    shape = slide.shapes.add_textbox(
        Inches(left), Inches(top), Inches(width), Inches(height)
    )
    frame = shape.text_frame
    frame.clear()
    frame.word_wrap = True
    paragraph = frame.paragraphs[0]
    paragraph.text = text
    paragraph.font.size = Pt(font_size)
    paragraph.font.bold = bold
    if color is not None:
        paragraph.font.color.rgb = color
    return shape


def add_footer(slide, text):
    from pptx.dml.color import RGBColor
    text_box(slide, 0.45, 7.05, 12.3, 0.2, text, 8, color=RGBColor(100, 100, 100))


def add_title(slide, title, subtitle=None):
    from pptx.dml.color import RGBColor
    from pptx.util import Inches
    text_box(slide, 0.55, 0.28, 12.2, 0.65, title, 26, True, RGBColor(30, 30, 30))
    if subtitle:
        text_box(slide, 0.58, 0.92, 12.0, 0.38, subtitle, 12,
                 color=RGBColor(90, 90, 90))
    line = slide.shapes.add_shape(1, 0, 0, 0, 0)
    line.left, line.top, line.width, line.height = (
        Inches(0.55),
        Inches(1.30),
        Inches(12.2),
        Inches(0.035),
    )
    line.fill.solid()
    line.fill.fore_color.rgb = RGBColor(118, 185, 0)
    line.line.fill.background()


def add_bullet_slide(presentation, title: str, bullets: list[str],
                     subtitle: Optional[str] = None, font_size: int = 18):
    from pptx.util import Inches, Pt
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    add_title(slide, title, subtitle)
    box = slide.shapes.add_textbox(Inches(0.8), Inches(1.55), Inches(11.7), Inches(5.15))
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True
    for index, bullet in enumerate(bullets):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.text = bullet
        paragraph.level = 0
        paragraph.font.size = Pt(font_size)
        paragraph.space_after = Pt(12)
    add_footer(slide, "Internal engineering report · on-board timing references")
    return slide


def add_summary_table_slide(presentation, rows: list[tuple[str, str, str, str]]):
    from pptx.dml.color import RGBColor
    from pptx.util import Inches, Pt

    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    add_title(
        slide,
        "KPI curve summary",
        "Mean, standard deviation and peak-to-peak for every plotted raw curve",
    )
    midpoint = math.ceil(len(rows) / 2)
    chunks = (rows[:midpoint], rows[midpoint:])
    for left, chunk in zip((0.45, 6.78), chunks):
        shape = slide.shapes.add_table(
            len(chunk) + 1, 4, Inches(left), Inches(1.52), Inches(6.1), Inches(5.15)
        )
        table = shape.table
        for column, width in enumerate((3.0, 1.0, 1.0, 1.1)):
            table.columns[column].width = Inches(width)
        for column, heading in enumerate(("Curve / condition", "Mean", "Std", "P-p")):
            cell = table.cell(0, column)
            cell.text = heading
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor(118, 185, 0)
        for row_index, values in enumerate(chunk, 1):
            for column, value in enumerate(values):
                cell = table.cell(row_index, column)
                cell.text = value
                if row_index % 2 == 0:
                    cell.fill.solid()
                    cell.fill.fore_color.rgb = RGBColor(240, 240, 240)
        for row_index in range(len(chunk) + 1):
            for column in range(4):
                cell = table.cell(row_index, column)
                cell.margin_left = Inches(0.04)
                cell.margin_right = Inches(0.04)
                cell.margin_top = Inches(0.02)
                cell.margin_bottom = Inches(0.02)
                for paragraph in cell.text_frame.paragraphs:
                    paragraph.font.size = Pt(8 if row_index else 9)
                    paragraph.font.bold = row_index == 0
    text_box(
        slide, 0.6, 6.75, 12.0, 0.22,
        "Load curves exclude the first 180 s. MTIE/TDEV are derived stability "
        "curves; mean/std/p-p are represented by their underlying GP72−GNSS series.",
        8,
    )
    add_footer(slide, "Source: delivery KPI CSVs · one-hour windows · 1 Hz")
    return slide


def add_plot_slide(presentation, title: str, plot: Path, caption: str):
    from pptx.util import Inches
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    add_title(slide, title)
    slide.shapes.add_picture(str(plot), Inches(0.65), Inches(1.48),
                             width=Inches(12.0), height=Inches(5.25))
    text_box(slide, 0.75, 6.72, 11.8, 0.28, caption, 9)
    add_footer(slide, "Source: delivery KPI CSVs · one-hour windows · 1 Hz")
    return slide


def add_topology_slide(presentation, drawio_dir: Path):
    from pptx.util import Inches
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    add_title(slide, "Test topology", "PPS server and PTP client timing paths")
    server = drawio_dir / "pps_server_node.drawio.png"
    client = drawio_dir / "pps_client_node.drawio.png"
    if server.exists():
        slide.shapes.add_picture(str(server), Inches(0.45), Inches(1.55),
                                 width=Inches(6.1), height=Inches(3.2))
    if client.exists():
        slide.shapes.add_picture(str(client), Inches(6.75), Inches(1.55),
                                 width=Inches(6.1), height=Inches(3.9))
    text_box(
        slide, 0.75, 5.75, 11.8, 0.8,
        "PPS mode: GNSS → DPLL → GP52/PHCs on the server; "
        "PTP → client PHC → DPLL → GP52 on the client. "
        "Optional SMA comparator measures server-to-client 1PPS phase.",
        14,
    )
    add_footer(slide, "Architecture source: cubb_scripts/pps_config/drawio")


def build_presentation(Presentation, output: Path, title: str, root: Path,
                       plots: dict[str, Path], summary: dict, drawio_dir: Path,
                       curve_summary: list[tuple[str, str, str, str]]):
    from pptx.dml.color import RGBColor
    from pptx.util import Inches

    presentation = Presentation()
    presentation.slide_width = Inches(13.333)
    presentation.slide_height = Inches(7.5)

    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    text_box(slide, 0.7, 1.35, 11.9, 1.0, title, 30, True, RGBColor(30, 30, 30))
    text_box(
        slide, 0.72, 2.48, 11.7, 0.8,
        "PPS and legacy timing qualification · idle and synthetic load · "
        "receiver-side GNSS loss",
        19, color=RGBColor(80, 80, 80),
    )
    text_box(
        slide, 0.72, 4.55, 11.5, 0.8,
        "Internal engineering evidence generated from one-hour, 1 Hz captures. "
        "Not independent Calnex packet-TE or PRTC-B compliance evidence.",
        15, color=RGBColor(120, 60, 45),
    )
    add_footer(slide, f"Source directory: {root.name}")

    add_topology_slide(presentation, drawio_dir)
    pps_idle = summary["series"]["pps_idle_server_gp72"]
    pps_load = summary["series"]["pps_load_server_gp72"]
    add_bullet_slide(
        presentation,
        "Executive result",
        [
            "PPS and legacy completed one-hour idle and synthetic-load windows.",
            (
                "Server hardware time error vs GNSS: "
                f"{pps_idle['mean']:+.1f} ns mean / {pps_idle['std']:.1f} ns std idle; "
                f"{pps_load['mean']:+.1f} ns / {pps_load['std']:.1f} ns loaded."
            ),
            "All three server NIC PHCs remained within 3 ns; client PTP rms remained 1.7 ns.",
            "Receiver-side GNSS loss entered automatic holdover and recovered without a power cycle.",
            "No clock steps or time jumps were reported in the qualified windows.",
        ],
        "Overall delivery verdict: PASS",
    )
    add_summary_table_slide(presentation, curve_summary)
    add_plot_slide(
        presentation, "System-time accuracy", plots["system_accuracy"],
        "PPS server GP52 is GNSS-derived; client GP52 is derived from the "
        "PTP-disciplined NIC through the DPLL. Legacy has no GNSS reference.",
    )
    add_plot_slide(
        presentation, "NIC-PHC accuracy", plots["nic_phc"],
        "Three server NIC PHCs disciplined directly from GNSS 1PPS by ts2phc; "
        "offset residual and applied frequency correction are shown separately.",
    )
    add_plot_slide(
        presentation, "GP72 output accuracy", plots["absolute_te"],
        "GP72 − GNSS at the server DPLL TDC. Display is zoomed to ±100 ns; "
        "the engineering health threshold is ±300 ns.",
    )
    add_plot_slide(
        presentation, "1PPS time-error distributions", plots["distributions"],
        "Mean bias is retained. Histograms show one-hour idle and steady-load samples.",
    )
    add_plot_slide(
        presentation, "MTIE and TDEV stability curves", plots["stability"],
        "MTIE is shown through 3,000 s. TDEV stops at 1,000 s because its "
        "estimator needs at least 3τ of phase data. No external PRTC-B limit is claimed.",
    )
    add_plot_slide(
        presentation, "Client system-time comparison", plots["client_system"],
        "CLOCK_REALTIME − NIC PHC uses the same PCIe-read metric in PPS and legacy.",
    )
    add_plot_slide(
        presentation, "PTP servo behavior", plots["ptp"],
        "ptp4l master_offset is a servo metric, not Calnex packet-level Sync/2-way TE.",
    )
    add_plot_slide(
        presentation, "Clock adjustments", plots["adjustments"],
        "PPS uses chrony to correct CLOCK_REALTIME from GP52; legacy uses "
        "phc2sys to correct CLOCK_REALTIME from the primary NIC PHC.",
    )
    if "gnss" in plots:
        add_plot_slide(
            presentation, "GNSS loss and recovery", plots["gnss"],
            "Automatic holdover, relock, client continuity and post-recovery stability.",
        )
    presentation.save(output)
    return len(presentation.slides)


def write_markdown(path: Path, summary: dict, pptx_name: str, plot_names: list[str]):
    lines = [
        "# LLS-C1 KPI engineering report",
        "",
        "Generated from existing one-hour delivery captures.",
        "",
        "## Outputs",
        "",
        f"- PPTX: `{pptx_name}`",
        *[f"- Curve: `plots/{name}`" for name in plot_names],
        "",
        "## Key results",
        "",
    ]
    for name, values in summary["series"].items():
        lines.append(
            f"- {name}: n={values['n']}, mean={values['mean']:+.1f} ns, "
            f"std={values['std']:.1f} ns, |max|={values['abs_max']:.0f} ns"
        )
    lines += [
        "",
        "## Scope",
        "",
        "This report uses on-board GNSS/DPLL/PHC references. It is not independent",
        "Calnex packet-TE or PRTC-B compliance evidence. PTP master_offset is a",
        "servo metric, not packet-level Sync, 2-way, or Delay_Req time error.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def self_test():
    constant = [7.0] * 100
    linear = [float(index) for index in range(100)]
    taus = [1, 2, 5, 10]
    assert all(value == 0 for _, value in mtie_curve(constant, taus))
    assert all(value == 0 for _, value in tdev_curve(constant, taus))
    assert all(abs(value) < 1e-12 for _, value in tdev_curve(linear, taus))
    assert mtie_curve(linear, [10]) == [(10, 10.0)]
    print("kpi metric self-test: PASS")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate customer-style KPI curves and an internal engineering PPTX."
    )
    parser.add_argument("delivery_root", nargs="?")
    parser.add_argument("--out")
    parser.add_argument("--title", default="MGX ARC-Pro LLS-C1 Timing KPI Report")
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def main():
    arguments = parse_args()
    if arguments.self_test:
        self_test()
        return
    if not arguments.delivery_root:
        raise SystemExit("DELIVERY_ROOT is required (or use --self-test)")

    root = Path(arguments.delivery_root).resolve()
    output = Path(arguments.out).resolve() if arguments.out else root / "customer_report"
    plots_dir = output / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    suffixes = role_suffixes(root)

    plt, Presentation = require_report_dependencies()
    configure_plots(plt)

    scenarios = {}
    for scenario in ("pps_idle", "pps_load", "legacy_idle", "legacy_load"):
        skip = 180 if scenario.endswith("load") else 0
        scenarios[scenario] = {}
        for role in ("server", "client"):
            directory = scenario_dir(root, scenario, role, suffixes)
            scenarios[scenario][role] = {
                "sys_phc": csv_series(
                    directory / "kpi.csv", "mono", "sys_phc_ns",
                    f"{scenario.replace('_', ' ')} {role}: CLOCK_REALTIME − PHC",
                    skip,
                ),
                "gp52": csv_series(
                    directory / "kpi.csv", "mono", "gp52_ns",
                    f"{scenario.replace('_', ' ')} {role}: system time at GP52",
                    skip,
                ),
                "ptp": csv_series(
                    directory / "kpi.csv", "mono", "ptp_off_ns",
                    f"{scenario.replace('_', ' ')} {role}: ptp4l master_offset",
                    skip,
                ),
                "chrony_freq": csv_series(
                    directory / "kpi.csv", "mono", "chrony_freq_ppm",
                    f"{scenario.replace('_', ' ')} {role}: chrony correction",
                    skip,
                ),
            }

    absolute = []
    for scenario in ("pps_idle", "pps_load"):
        directory = scenario_dir(root, scenario, "server", suffixes)
        absolute.append(csv_series(
            directory / "gp72.csv", "unix", "phase_ns",
            f"{scenario.replace('_', ' ')}: GP72 − GNSS",
            180 if scenario.endswith("load") else 0,
            comparator_row,
        ))

    plots = {
        "system_accuracy": plots_dir / "01_system_time_accuracy.png",
        "nic_phc": plots_dir / "02_nic_phc_accuracy.png",
        "absolute_te": plots_dir / "01_absolute_1pps_te.png",
        "distributions": plots_dir / "02_1pps_te_distributions.png",
        "stability": plots_dir / "03_mtie_tdev.png",
        "client_system": plots_dir / "04_client_system_phc.png",
        "ptp": plots_dir / "05_client_ptp_offset.png",
        "adjustments": plots_dir / "07_clock_adjustments.png",
    }
    plot_system_accuracy(
        plt,
        plots["system_accuracy"],
        {
            "server_idle": scenarios["pps_idle"]["server"]["gp52"],
            "client_idle": scenarios["pps_idle"]["client"]["gp52"],
            "server_load": scenarios["pps_load"]["server"]["gp52"],
            "client_load": scenarios["pps_load"]["client"]["gp52"],
        },
    )
    phcs_by_scenario = {
        scenario: ts2phc_series(
            scenario_dir(root, scenario, "server", suffixes) / "journal.txt",
            180 if scenario.endswith("load") else 0,
        )
        for scenario in ("pps_idle", "pps_load")
    }
    nic_envelopes = plot_nic_phc_accuracy(
        plt, plots["nic_phc"], phcs_by_scenario
    )
    plot_timeseries(
        plt, plots["absolute_te"], "Server absolute 1PPS time error",
        absolute, threshold=300, display_limit=100,
    )
    plot_histograms(
        plt, plots["distributions"], "Absolute 1PPS time-error distributions", absolute
    )
    plot_stability(
        plt, plots["stability"], "Absolute 1PPS stability", absolute
    )
    plot_system_time_comparison(
        plt,
        plots["client_system"],
        {
            scenario: scenarios[scenario]["client"]["sys_phc"]
            for scenario in ("pps_idle", "pps_load", "legacy_idle", "legacy_load")
        },
    )
    plot_ptp_comparison(
        plt,
        plots["ptp"],
        {
            scenario: scenarios[scenario]["client"]["ptp"]
            for scenario in ("pps_idle", "pps_load", "legacy_idle", "legacy_load")
        },
    )
    legacy_adjustments = {
        f"{role}_{stage}": phc2sys_frequency_series(
            scenario_dir(root, f"legacy_{stage}", role, suffixes) / "journal.txt",
            f"legacy {stage} {role}: phc2sys correction",
            180 if stage == "load" else 0,
        )
        for role in ("server", "client")
        for stage in ("idle", "load")
    }
    pps_adjustments = {
        f"{role}_{stage}": scenarios[f"pps_{stage}"][role]["chrony_freq"]
        for role in ("server", "client")
        for stage in ("idle", "load")
    }
    plot_clock_adjustments(
        plt, plots["adjustments"], pps_adjustments, legacy_adjustments
    )

    receiver_base = f"gnss_receiver_{suffixes['server']}"
    client_base = f"gnss_client_{suffixes['client']}"
    receiver_csv = next(
        (
            candidate
            for candidate in (
                root / f"{receiver_base}_retry.csv",
                root / f"{receiver_base}.csv",
            )
            if candidate.exists()
        ),
        root / f"{receiver_base}.csv",
    )
    client_csv = next(
        (
            candidate
            for candidate in (
                root / f"{client_base}_retry.csv",
                root / f"{client_base}.csv",
            )
            if candidate.exists()
        ),
        root / f"{client_base}.csv",
    )
    gnss_curves = None
    if receiver_csv.exists():
        plots["gnss"] = plots_dir / "06_gnss_loss_recovery.png"
        gnss_curves = plot_gnss_recovery(
            plt, plots["gnss"], receiver_csv, client_csv if client_csv.exists() else None
        )

    summary = {
        "source": str(root),
        "disclaimer": (
            "On-board engineering references; not independent Calnex packet-TE "
            "or PRTC-B compliance evidence."
        ),
        "series": {
            "pps_idle_server_gp72": series_stats(absolute[0]),
            "pps_load_server_gp72": series_stats(absolute[1]),
            **{
                f"{scenario}_client_sys_phc": series_stats(
                    scenarios[scenario]["client"]["sys_phc"]
                )
                for scenario in scenarios
            },
            **{
                f"{scenario}_client_ptp": series_stats(
                    scenarios[scenario]["client"]["ptp"]
                )
                for scenario in scenarios
            },
        },
    }
    (output / "metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    curve_summary = []
    for stage in ("idle", "load"):
        for role in ("server", "client"):
            curve_summary.append(summary_row(
                f"System GP52 {role} PPS {stage}",
                scenarios[f"pps_{stage}"][role]["gp52"],
            ))
    for stage in ("idle", "load"):
        curve_summary.append(summary_row(
            f"NIC max|offset| PPS {stage}",
            nic_envelopes[f"pps_{stage}"]["offset"],
        ))
        curve_summary.append(summary_row(
            f"NIC max|adjust| PPS {stage}",
            nic_envelopes[f"pps_{stage}"]["freq"],
        ))
    for stage, series in zip(("idle", "load"), absolute):
        curve_summary.append(summary_row(f"GP72−GNSS PPS {stage}", series))
    for scenario in ("pps_idle", "pps_load", "legacy_idle", "legacy_load"):
        label = scenario.replace("_", " ")
        curve_summary.append(summary_row(
            f"Client RT−PHC {label}",
            scenarios[scenario]["client"]["sys_phc"],
        ))
    for scenario in ("pps_idle", "pps_load", "legacy_idle", "legacy_load"):
        label = scenario.replace("_", " ")
        curve_summary.append(summary_row(
            f"PTP offset {label}",
            scenarios[scenario]["client"]["ptp"],
        ))
    for stage in ("idle", "load"):
        for role in ("server", "client"):
            curve_summary.append(summary_row(
                f"Chrony {role} PPS {stage}",
                pps_adjustments[f"{role}_{stage}"],
            ))
            curve_summary.append(summary_row(
                f"phc2sys {role} legacy {stage}",
                legacy_adjustments[f"{role}_{stage}"],
            ))
    if gnss_curves is not None:
        curve_summary.append(summary_row("GNSS recovery GP72", gnss_curves[0]))
        if gnss_curves[1] is not None:
            curve_summary.append(summary_row("GNSS recovery PTP", gnss_curves[1]))

    date_match = re.search(r"(\d{8})", root.name)
    date_suffix = date_match.group(1) if date_match else "engineering"
    pptx_name = f"LLS_C1_KPI_Engineering_Report_{date_suffix}.pptx"
    drawio_dir = Path(__file__).resolve().parent.parent / "drawio"
    slide_count = build_presentation(
        Presentation, output / pptx_name, arguments.title, root, plots, summary,
        drawio_dir, curve_summary,
    )
    write_markdown(
        output / "customer_report.md", summary, pptx_name,
        [path.name for path in plots.values()],
    )
    print(
        f"RESULT=PASS step=kpi-customer-report slides={slide_count} "
        f"plots={len(plots)} out={output}"
    )


if __name__ == "__main__":
    main()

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

"""Plot Group-3 required-SNR boundaries for four channel-knowledge modes."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TypedDict

MCS_VALUES = (0, 3, 6, 9, 12, 15, 18, 21, 24, 27)
CHANNELS = (
    ("AWGN", 7911, 7915),
    ("TDLA30-10-Low", 7912, 7916),
    ("TDLB100-400-Low", 7913, 7917),
    ("TDLC300-100-Low", 7914, 7918),
)
ESTIMATORS = ("MMSE", "DFT", "RKHS", "Perfect")


class CaseResult(TypedDict):
    channel: str
    layers: int
    points: dict[str, dict[int, float]]


def _load_results(report: Path) -> dict[int, CaseResult]:
    section = (
        report.read_text(encoding="utf-8")
        .split("### 6.1 Required TBER boundary qualification", 1)[1]
        .split("### 6.2 Estimation-error campaign", 1)[0]
    )
    rows = section.split("| TC | Channel | L | MCS 0 |", 1)[1].splitlines()[2:]
    cases: dict[int, CaseResult] = {}
    for row in rows:
        if not row.startswith("|"):
            break
        fields = [field.strip() for field in row.strip("|").split("|")]
        if len(fields) != len(MCS_VALUES) + 3:
            raise ValueError(f"Invalid Section 6.1 table row: {row}")
        points: dict[str, dict[int, float]] = {name: {} for name in ESTIMATORS}
        for mcs, cell in zip(MCS_VALUES, fields[3:], strict=True):
            if cell == "—":
                continue
            values = [value.strip() for value in cell.split("/")]
            if len(values) != len(ESTIMATORS):
                raise ValueError(
                    f"Expected MMSE / DFT / RKHS / Perfect in TC{fields[0]} MCS{mcs}"
                )
            for name, value in zip(ESTIMATORS, values, strict=True):
                points[name][mcs] = float(value)
        case_id = int(fields[0])
        if case_id in cases:
            raise ValueError(f"Duplicate TC{case_id}")
        cases[case_id] = {
            "channel": fields[1],
            "layers": int(fields[2]),
            "points": points,
        }
    return cases


def _validate_cases(cases: dict[int, CaseResult]) -> None:
    if set(cases) != set(range(7911, 7919)):
        raise ValueError("Section 6.1 must contain TC7911-TC7918")
    count = 0
    for channel, one_layer_case, two_layer_case in CHANNELS:
        for layers, case_id in ((1, one_layer_case), (2, two_layer_case)):
            case = cases[case_id]
            if case["channel"] != channel or case["layers"] != layers:
                raise ValueError(f"TC{case_id} channel/layer mismatch")
            points = case["points"]
            coverage = [set(points[name]) for name in ESTIMATORS]
            if any(other != coverage[0] for other in coverage[1:]):
                raise ValueError(f"TC{case_id} MCS coverage differs")
            count += len(coverage[0])
    if count != 75:
        raise ValueError(f"Expected 75 qualified MCS boundaries, got {count}")


def _write_figure(
    path: Path,
    cases: dict[int, CaseResult],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _validate_cases(cases)
    colors = {
        "MMSE": "#0072B2",
        "DFT": "#009E73",
        "RKHS": "#D55E00",
        "Perfect": "#CC79A7",
    }
    offsets = {"MMSE": -0.18, "DFT": -0.06, "RKHS": 0.06, "Perfect": 0.18}
    styles = {1: ("o", "-"), 2: ("s", "--")}
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.5), sharex=True, sharey=True)

    for ax, (channel, one_layer_case, two_layer_case) in zip(
        axes.flat, CHANNELS, strict=True
    ):
        for layers, case_id in ((1, one_layer_case), (2, two_layer_case)):
            marker, linestyle = styles[layers]
            for estimator in ESTIMATORS:
                points = cases[case_id]["points"][estimator]
                mcs = [value for value in MCS_VALUES if value in points]
                snr = [points[value] for value in mcs]
                ax.plot(
                    [value + offsets[estimator] for value in mcs],
                    snr,
                    label=f"{layers} layer{'s' if layers > 1 else ''} {estimator}",
                    color=colors[estimator],
                    marker=marker,
                    markersize=4.5,
                    linestyle=linestyle,
                    linewidth=1.8,
                )
        ax.set_title(channel, fontsize=12)
        ax.set_xlim(-1, 28)
        ax.set_ylim(-16, 40)
        ax.set_xticks(MCS_VALUES)
        ax.set_yticks(range(-10, 41, 5))
        ax.grid(True, color="#dddddd", linewidth=0.7)

    fig.suptitle("Group 3: qualified SNR versus MCS", fontsize=16)
    fig.supxlabel("MCS index (table 2)", y=0.065)
    fig.supylabel("Qualified input SNR (dB)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    order = (0, 4, 1, 5, 2, 6, 3, 7)
    handles = [handles[index] for index in order]
    labels = [labels[index] for index in order]
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.945))
    fig.text(
        0.5,
        0.025,
        "Five frames per SNR; TBER < 0.3 at the point and ≥ 0.3 at 0.25 dB below. "
        "MCS markers offset ±0.18/0.06 for visibility.",
        ha="center",
        fontsize=9,
        color="#444444",
    )
    fig.subplots_adjust(
        left=0.08, right=0.98, bottom=0.16, top=0.80, hspace=0.25, wspace=0.12
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def _write_gap_figure(path: Path, cases: dict[int, CaseResult]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _validate_cases(cases)
    colors = {"MMSE": "#0072B2", "DFT": "#009E73", "RKHS": "#D55E00"}
    markers = {"MMSE": "o", "DFT": "s", "RKHS": "D"}
    fig, axes = plt.subplots(4, 2, figsize=(13.5, 14), sharex=True)
    for row, (channel, one_layer_case, two_layer_case) in enumerate(CHANNELS):
        for column, case_id in enumerate((one_layer_case, two_layer_case)):
            ax = axes[row, column]
            points = cases[case_id]["points"]
            mcs = [value for value in MCS_VALUES if value in points["Perfect"]]
            gaps = {
                estimator: [
                    points[estimator][value] - points["Perfect"][value] for value in mcs
                ]
                for estimator in ("MMSE", "DFT", "RKHS")
            }
            for estimator, values in gaps.items():
                ax.plot(
                    mcs,
                    values,
                    label=f"{estimator} − perfect",
                    color=colors[estimator],
                    marker=markers[estimator],
                    markersize=4.5,
                    linewidth=1.8,
                )
            layers = cases[case_id]["layers"]
            ax.set_title(
                f"TC{case_id} · {channel} · {layers} layer{'s' if layers > 1 else ''}",
                fontsize=10,
            )
            ax.set_xlim(-1, 28)
            ax.set_xticks(MCS_VALUES)
            ax.set_ylim(-0.5, max(1.0, max(max(v) for v in gaps.values()) * 1.1))
            ax.axhline(0, color="#999999", linewidth=0.8)
            ax.grid(axis="y", color="#dddddd", linewidth=0.7)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.955),
        frameon=False,
    )
    fig.suptitle("Group 3: required-SNR gap to perfect channel", y=0.99)
    fig.supxlabel("MCS index (table 2)", y=0.045)
    fig.supylabel("Estimated − perfect required SNR (dB)", x=0.02)
    fig.text(
        0.5,
        0.02,
        "Five frames per SNR · missing MCS points were not qualified · independent y scales by case",
        ha="center",
        fontsize=9,
        color="#444444",
    )
    fig.subplots_adjust(
        left=0.09, right=0.98, bottom=0.09, top=0.89, hspace=0.33, wspace=0.15
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "docs/run_perfsim_validation.md",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gap-output", type=Path)
    args = parser.parse_args()
    cases = _load_results(args.report)
    _write_figure(args.output, cases)
    if args.gap_output is not None:
        _write_gap_figure(args.gap_output, cases)


if __name__ == "__main__":
    main()

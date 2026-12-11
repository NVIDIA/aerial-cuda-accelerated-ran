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

"""Plot Group 3 NMSE and post-SINR results for a PUSCH allocation experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SNR = (-6, 0, 6, 12, 18, 24, 30)
CHANNELS = (
    ("AWGN", 7911, 7915),
    ("TDLA30-10-Low", 7912, 7916),
    ("TDLB100-400-Low", 7913, 7917),
    ("TDLC300-100-Low", 7914, 7918),
)
METHODS = ("MMSE", "DFT", "RKHS")
COLORS = {"MMSE": "#0072B2", "DFT": "#CC79A7", "RKHS": "#009E73", "Perfect": "#D55E00"}
MARKERS = {"MMSE": "o", "DFT": "s", "RKHS": "D", "Perfect": "o"}
STYLES = {"MMSE": "-", "DFT": ":", "RKHS": "--", "Perfect": "--"}


def _load(
    path: Path, schema: str, allocation_prbs: int, field: str
) -> dict[int, list[float]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload["schema"] != schema:
        raise ValueError(f"Unexpected schema in {path}: {payload['schema']}")
    config = payload["configuration"]
    if (
        config["pusch_allocation_prbs"] != allocation_prbs
        or tuple(config["snr_db"]) != SNR
    ):
        raise ValueError(f"Allocation or SNR grid mismatch in {path}")
    values = {}
    for case in payload["cases"]:
        case_id = case["case_id"]
        points = case.get("points", case.get("snr_results"))
        if case_id in values or tuple(point["snr_db"] for point in points) != SNR:
            raise ValueError(
                f"Duplicate case or incomplete SNR grid in {path}: TC{case_id}"
            )
        values[case_id] = [point[field] for point in points]
        if any(value is None for value in values[case_id]):
            raise ValueError(f"Missing {field} in {path}: TC{case_id}")
    expected = {case for _, one, two in CHANNELS for case in (one, two)}
    if set(values) != expected:
        raise ValueError(f"Expected TC7911–7918 in {path}")
    return values


def _save(fig: plt.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".svg"):
        fig.savefig(stem.with_suffix(suffix), dpi=170, facecolor="white")
    plt.close(fig)


def _axes_style(ax: plt.Axes) -> None:
    ax.set_xlim(SNR[0], SNR[-1])
    ax.set_xticks(SNR)
    ax.grid(color="#dddddd", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def _nmse(
    values: dict[str, dict[int, list[float]]], allocation_prbs: int, output: Path
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True, sharey=True)
    layer_colors = {1: "#0072B2", 2: "#D55E00"}
    for index, (channel, one_layer, two_layer) in enumerate(CHANNELS):
        ax = axes.flat[index]
        for case_id, layers in ((one_layer, 1), (two_layer, 2)):
            for method in METHODS:
                ax.plot(
                    SNR,
                    values[method][case_id],
                    color=layer_colors[layers],
                    linestyle=STYLES[method],
                    marker=MARKERS[method],
                    markersize=4.5,
                    linewidth=1.8,
                    label=f"{layers}L {method}",
                )
        ax.set_title(f"{channel}: TC{one_layer} (1L), TC{two_layer} (2L)", fontsize=11)
        _axes_style(ax)
        ax.set_ylim(-55, 5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=6,
        frameon=False,
        bbox_to_anchor=(0.5, 0.93),
        fontsize=9,
    )
    fig.suptitle(
        f"Group 3 channel-estimation NMSE: {allocation_prbs}-PRB PUSCH allocation",
        fontsize=16,
        y=0.995,
    )
    fig.text(
        0.5,
        0.955,
        "MMSE / DFT / RKHS · more-negative NMSE means lower error",
        ha="center",
        fontsize=10,
        color="#555555",
    )
    fig.supxlabel("Input SNR (dB)", y=0.035)
    fig.supylabel("Channel-estimation NMSE (dB)", x=0.02)
    fig.subplots_adjust(
        left=0.09, right=0.98, top=0.84, bottom=0.10, hspace=0.28, wspace=0.13
    )
    _save(fig, output)


def _post_sinr(
    values: dict[str, dict[int, list[float]]],
    allocation_prbs: int,
    output: Path,
    gap_output: Path,
    *,
    gain_adjusted: bool,
) -> None:
    fig, axes = plt.subplots(4, 2, figsize=(14, 15), sharex=True, sharey=True)
    gap_fig, gap_axes = plt.subplots(4, 2, figsize=(14, 15), sharex=True)
    for row, (channel, one_layer, two_layer) in enumerate(CHANNELS):
        for column, case_id in enumerate((one_layer, two_layer)):
            ax, gap_ax = axes[row, column], gap_axes[row, column]
            layers = column + 1
            title = (
                f"TC{case_id} · {channel} · {layers} layer{'s' if layers > 1 else ''}"
            )
            ax.set_title(title, fontsize=10)
            gap_ax.set_title(title, fontsize=10)
            for method in (*METHODS, "Perfect"):
                ax.plot(
                    SNR,
                    values[method][case_id],
                    color=COLORS[method],
                    linestyle=STYLES[method],
                    marker=MARKERS[method],
                    markerfacecolor="white" if method == "Perfect" else COLORS[method],
                    markersize=4.5,
                    linewidth=1.8,
                    label=method,
                )
                if method != "Perfect":
                    gaps = [
                        estimate - perfect
                        for estimate, perfect in zip(
                            values[method][case_id],
                            values["Perfect"][case_id],
                            strict=True,
                        )
                    ]
                    gap_ax.plot(
                        SNR,
                        gaps,
                        color=COLORS[method],
                        linestyle=STYLES[method],
                        marker=MARKERS[method],
                        markersize=4.5,
                        linewidth=1.8,
                        label=f"{method} − perfect",
                    )
            _axes_style(ax)
            _axes_style(gap_ax)
            gap_ax.axhline(0, color="#999999", linewidth=0.8)
            bottom, top = gap_ax.get_ylim()
            gap_ax.set_ylim(min(bottom, -0.25), max(top, 0.25))
    axes[0, 0].set_ylim(-8, 40)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        bbox_to_anchor=(0.5, 0.95),
        frameon=False,
    )
    gap_handles, gap_labels = gap_axes[0, 0].get_legend_handles_labels()
    gap_fig.legend(
        gap_handles,
        gap_labels,
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.95),
        frameon=False,
    )
    fig.suptitle(
        f"Group 3 data-EVM post-EQ SNR: {allocation_prbs}-PRB PUSCH allocation",
        fontsize=16,
        y=0.995,
    )
    gap_fig.suptitle(
        f"Group 3 data-EVM post-EQ SNR gap to perfect: {allocation_prbs}-PRB allocation",
        fontsize=16,
        y=0.995,
    )
    for figure, ylabel in (
        (fig, "Data-EVM post-EQ SNR (dB)"),
        (gap_fig, "Estimated − perfect data-EVM post-EQ SNR (dB)"),
    ):
        figure.supxlabel("Input channel SNR (dB)", y=0.035)
        figure.supylabel(ylabel, x=0.02)
        figure.text(
            0.5,
            0.015,
            "MCS 0 · two frames per SNR · "
            + (
                "MMSE group-gain adjusted at −6 and 0 dB"
                if gain_adjusted
                else "raw results (no MMSE gain compensation)"
            )
            + (" · independent y scales" if figure is gap_fig else ""),
            ha="center",
            fontsize=9,
            color="#555555",
        )
        figure.subplots_adjust(
            left=0.10, right=0.98, top=0.88, bottom=0.08, hspace=0.32, wspace=0.13
        )
    _save(fig, output)
    _save(gap_fig, gap_output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--allocation-prbs", type=int, required=True)
    parser.add_argument(
        "--gain-adjustment-json",
        type=Path,
        help="Oracle MMSE low-SNR gain results for Section 6.3",
    )
    args = parser.parse_args()
    nmse = {
        method: _load(
            args.input_dir / f"section6_2_{method.lower()}.json",
            "lls.group3-estimation-error.v1",
            args.allocation_prbs,
            "channel_estimation_nmse_db",
        )
        for method in METHODS
    }
    post_sinr = {
        method: _load(
            args.input_dir / f"section6_3_{method.lower()}.json",
            "lls.group3-post-sinr.v1",
            args.allocation_prbs,
            "data_evm_post_eq_sinr_db",
        )
        for method in (*METHODS, "Perfect")
    }
    if args.gain_adjustment_json is not None:
        gain = json.loads(args.gain_adjustment_json.read_text(encoding="utf-8"))
        if gain["allocation_prbs"] != args.allocation_prbs:
            raise ValueError("Gain measurements have a different PUSCH allocation")
        corrected = {}
        for point in gain["points"]:
            key = (point["case_id"], point["snr_db"])
            if key in corrected or point["snr_db"] not in (-6, 0):
                raise ValueError(f"Duplicate or unexpected gain point: {key}")
            corrected[key] = point["gain_adjusted_db"]
            index = SNR.index(point["snr_db"])
            if (
                abs(post_sinr["MMSE"][point["case_id"]][index] - point["graph_db"])
                > 0.03
            ):
                raise ValueError(f"Gain/raw post-SINR mismatch: {key}")
        expected = {
            (case, snr)
            for _, one, two in CHANNELS
            for case in (one, two)
            for snr in (-6, 0)
        }
        if set(corrected) != expected:
            raise ValueError(
                "Gain adjustment must cover all eight cases at -6 and 0 dB"
            )
        for (case, snr), value in corrected.items():
            post_sinr["MMSE"][case][SNR.index(snr)] = value
    suffix = f"{args.allocation_prbs}prb"
    _nmse(nmse, args.allocation_prbs, args.output_dir / f"section6_2_nmse_{suffix}")
    _post_sinr(
        post_sinr,
        args.allocation_prbs,
        args.output_dir / f"section6_3_post_sinr_{suffix}",
        args.output_dir / f"section6_3_gap_to_perfect_{suffix}",
        gain_adjusted=args.gain_adjustment_json is not None,
    )


if __name__ == "__main__":
    main()

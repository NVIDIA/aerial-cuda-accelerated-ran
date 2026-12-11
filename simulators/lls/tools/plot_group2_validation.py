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

"""Plot Sections 5.1–5.3 from the documented Group-2 result tables."""

from __future__ import annotations

import argparse
from pathlib import Path

CASE_IDS = (3704, 3720, 3736, 3752, 7704, 7720, 7736)
SNR_DB = (-6, 0, 6, 12, 18, 24, 30)
METHODS = ("MMSE", "DFT", "RKHS")
METHOD_COLORS = {"MMSE": "#0072B2", "DFT": "#009E73", "RKHS": "#D55E00"}
CASE_DESCRIPTIONS = {
    3704: "PDSCH · 1 UE × 2 layers",
    3720: "PDSCH · 2 UEs × 1 layer",
    3736: "PDSCH · 8 UEs × 1 layer",
    3752: "PDSCH · 16 UEs × 1 layer",
    7704: "PUSCH · 1 UE × 2 layers",
    7720: "PUSCH · 2 UEs × 1 layer",
    7736: "PUSCH · 8 UEs × 1 layer",
}


def _rows(section: str, header_prefix: str) -> dict[int, list[str]]:
    lines = section.splitlines()
    header = next(i for i, line in enumerate(lines) if line.startswith(header_prefix))
    rows: dict[int, list[str]] = {}
    for line in lines[header + 2 :]:
        if not line.startswith("|"):
            break
        fields = [value.strip() for value in line.strip("|").split("|")]
        if not fields[0].isdigit():
            break
        case_id = int(fields[0])
        if case_id in rows:
            raise ValueError(f"Duplicate TC{case_id} in {header_prefix}")
        rows[case_id] = fields
    if set(rows) != set(CASE_IDS):
        raise ValueError(f"Expected Section 5 cases {CASE_IDS}, found {sorted(rows)}")
    return rows


def _required(report: str) -> dict[int, dict[str, float]]:
    section = report.split("### 5.1 Required TBER qualification", 1)[1].split(
        "### 5.2 SRS channel-estimation NMSE", 1
    )[0]
    rows = _rows(section, "| TC | Channel | UEs x layers | MCS level |")
    result: dict[int, dict[str, float]] = {}
    for case_id, fields in rows.items():
        if len(fields) != 11 or fields[4] != "20":
            raise ValueError(f"Invalid Section 5.1 row for TC{case_id}")
        result[case_id] = {
            method: float(fields[5 + index]) for index, method in enumerate(METHODS)
        }
    return result


def _srs_nmse(report: str) -> dict[int, dict[str, tuple[float, ...]]]:
    section = report.split("### 5.2 SRS channel-estimation NMSE", 1)[1].split(
        "### 5.3 Post-SNR campaign", 1
    )[0]
    lines = section.splitlines()
    header = next(
        index
        for index, line in enumerate(lines)
        if line.startswith("| TC | UEs x L | -6 dB | 0 dB |")
    )
    result: dict[int, dict[str, tuple[float, ...]]] = {}
    for line in lines[header + 2 :]:
        if not line.startswith("|"):
            break
        fields = [value.strip() for value in line.strip("|").split("|")]
        case_id = int(fields[0])
        if case_id in result or len(fields) != 9:
            raise ValueError(f"Invalid Section 5.2 row for TC{case_id}")
        triples = [tuple(map(float, cell.split("/"))) for cell in fields[2:]]
        if len(triples) != len(SNR_DB) or any(
            len(values) != len(METHODS) for values in triples
        ):
            raise ValueError(f"Incomplete Section 5.2 NMSE row for TC{case_id}")
        result[case_id] = {
            method: tuple(values[index] for values in triples)
            for index, method in enumerate(METHODS)
        }
    if set(result) != set(CASE_IDS[:4]):
        raise ValueError(f"Expected four PDSCH NMSE cases, found {sorted(result)}")
    return result


def _post_snr(report: str) -> dict[tuple[int, str], tuple[float, ...]]:
    section = report.split("### 5.3 Post-SNR campaign", 1)[1].split(
        "## 6. Group 3: 4TR PUSCH", 1
    )[0]
    lines = section.splitlines()
    header = next(
        i
        for i, line in enumerate(lines)
        if line.startswith("| TC | Channel | UEs x L | srsSlotUpdate |")
    )
    result: dict[tuple[int, str], tuple[float, ...]] = {}
    for line in lines[header + 2 :]:
        if not line.startswith("|"):
            break
        fields = [value.strip() for value in line.strip("|").split("|")]
        case_id = int(fields[0])
        if len(fields) != 12:
            raise ValueError(f"Invalid Section 5.3 row for TC{case_id}")
        update = int(fields[3])
        knowledge = fields[4]
        if knowledge == "Estimated (MMSE / DFT / RKHS)":
            if case_id not in CASE_IDS or update != 20:
                raise ValueError(f"Unexpected DFT row for TC{case_id}")
            for index, method in enumerate(METHODS):
                values = tuple(
                    float(cell.split("/")[index].strip()) for cell in fields[5:]
                )
                result[(case_id, method)] = values
        elif knowledge == "Known":
            result[(case_id, "Known")] = tuple(map(float, fields[5:]))
        elif knowledge == "Estimated":
            result[(case_id, "MMSE")] = tuple(map(float, fields[5:]))
        else:
            raise ValueError(f"Unknown channel knowledge for TC{case_id}")
    for case_id in CASE_IDS:
        known20 = case_id - 1
        known1 = case_id + 7
        estimated1 = case_id + 8
        expected = (
            (known20, "Known"),
            *((case_id, method) for method in METHODS),
            (known1, "Known"),
            (estimated1, "MMSE"),
        )
        for key in expected:
            if key not in result or len(result[key]) != len(SNR_DB):
                raise ValueError(f"Missing Section 5.3 curve {key}")
    return result


def _plot_required(path: Path, values: dict[int, dict[str, float]]) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(15, 6.2))
    offsets = {"MMSE": -0.20, "DFT": 0.0, "RKHS": 0.20}
    markers = {"MMSE": "o", "DFT": "s", "RKHS": "D"}
    for method in METHODS:
        ax.scatter(
            [index + offsets[method] for index in range(len(CASE_IDS))],
            [values[case_id][method] for case_id in CASE_IDS],
            s=75,
            marker=markers[method],
            color=METHOD_COLORS[method],
            label=method,
            zorder=3,
        )
    ax.set_xticks(range(len(CASE_IDS)))
    ax.set_xticklabels(
        [f"TC{case_id}\n{CASE_DESCRIPTIONS[case_id]}" for case_id in CASE_IDS],
        fontsize=9,
    )
    ax.set_xlim(-0.6, len(CASE_IDS) - 0.4)
    ax.set_ylim(-9, 5)
    ax.set_yticks(range(-9, 6, 2))
    ax.set_xlabel("Test case / MIMO configuration")
    ax.set_ylabel("Qualified input SNR (dB)")
    ax.axhline(0, color="#888888", linewidth=0.8)
    ax.grid(axis="y", color="#dddddd", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.suptitle("Group 2: five-frame required TBER boundary", y=0.98)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.6, 0.94),
    )
    fig.text(
        0.5,
        0.015,
        "MCS 10 · SRS update every 20 slots · worst-UE TBER < 0.3; "
        "0.25 dB lower control fails",
        ha="center",
        fontsize=9,
        color="#555555",
    )
    fig.subplots_adjust(left=0.07, right=0.98, top=0.83, bottom=0.22)
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)


def _plot_srs_nmse(
    path: Path,
    values: dict[int, dict[str, tuple[float, ...]]],
) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), sharex=True, sharey=True)
    markers = {"MMSE": "o", "DFT": "s", "RKHS": "D"}
    for ax, case_id in zip(axes.flat, CASE_IDS[:4], strict=True):
        for method in METHODS:
            ax.plot(
                SNR_DB,
                values[case_id][method],
                label=method,
                color=METHOD_COLORS[method],
                marker=markers[method],
                linewidth=2,
                markersize=5,
            )
        ax.set_title(f"TC{case_id} · {CASE_DESCRIPTIONS[case_id]}", fontsize=11)
        ax.set_xlim(SNR_DB[0], SNR_DB[-1])
        ax.set_ylim(-46, 0)
        ax.set_xticks(SNR_DB)
        ax.set_yticks(range(-45, 1, 5))
        ax.grid(color="#dddddd", linewidth=0.7)
        ax.set_axisbelow(True)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 0.94),
    )
    fig.suptitle("Group 2: SRS channel-estimation NMSE", y=0.99, fontsize=16)
    fig.supxlabel("Input SNR (dB)", y=0.035)
    fig.supylabel("Channel-estimation NMSE (dB)", x=0.025)
    fig.text(
        0.5,
        0.01,
        "More-negative NMSE means lower estimation error",
        ha="center",
        fontsize=9,
        color="#555555",
    )
    fig.subplots_adjust(
        left=0.09, right=0.98, top=0.85, bottom=0.11, hspace=0.30, wspace=0.13
    )
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)


def _plot_post_snr(
    path: Path,
    values: dict[tuple[int, str], tuple[float, ...]],
) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 2, figsize=(14, 15), sharex=True, sharey=True)
    for panel, case_id in enumerate(CASE_IDS):
        row = panel if panel < 4 else panel - 4
        column = 0 if panel < 4 else 1
        ax = axes[row, column]
        curves = (
            (case_id - 1, "Known", "Known, SRS 20", "#555555", "-", "o"),
            (case_id, "MMSE", "MMSE, SRS 20", METHOD_COLORS["MMSE"], "-", "o"),
            (case_id, "DFT", "DFT, SRS 20", METHOD_COLORS["DFT"], ":", "s"),
            (case_id, "RKHS", "RKHS, SRS 20", METHOD_COLORS["RKHS"], "-.", "D"),
            (case_id + 7, "Known", "Known, SRS 1", "#888888", "--", "o"),
            (case_id + 8, "MMSE", "MMSE, SRS 1", "#0072B2", "--", "^"),
        )
        for curve_case, method, label, color, style, marker in curves:
            ax.plot(
                SNR_DB,
                values[(curve_case, method)],
                label=label,
                color=color,
                linestyle=style,
                marker=marker,
                linewidth=1.7,
                markersize=4.2,
            )
        ax.set_title(f"TC{case_id} · {CASE_DESCRIPTIONS[case_id]}", fontsize=10)
        ax.set_xlim(-6, 30)
        ax.set_ylim(0, 50)
        ax.set_xticks(SNR_DB)
        ax.set_yticks(range(0, 51, 10))
        ax.grid(color="#dddddd", linewidth=0.7)
    axes[3, 1].axis("off")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 0.965),
    )
    fig.suptitle("Group 2: data-EVM post-EQ SNR by MIMO configuration", y=0.995)
    fig.supxlabel("Input channel SNR (dB)", y=0.04)
    fig.supylabel("UE-mean data-EVM post-EQ SNR (dB)", x=0.02)
    fig.text(
        0.5,
        0.02,
        "MCS 0 · two frames per SNR",
        ha="center",
        fontsize=9,
        color="#555555",
    )
    fig.subplots_adjust(
        left=0.09, right=0.98, top=0.89, bottom=0.08, hspace=0.30, wspace=0.13
    )
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)


def _plot_post_snr_gaps(
    path: Path,
    values: dict[tuple[int, str], tuple[float, ...]],
) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 2, figsize=(14, 15), sharex=True)
    for panel, case_id in enumerate(CASE_IDS):
        row = panel if panel < 4 else panel - 4
        column = 0 if panel < 4 else 1
        ax = axes[row, column]
        known20 = values[(case_id - 1, "Known")]
        curves = (
            (
                "Known SRS 1 − known SRS 20",
                tuple(a - b for a, b in zip(values[(case_id + 7, "Known")], known20)),
                "#555555",
                "--",
                "o",
            ),
            *(
                (
                    f"Known SRS 20 − {method} SRS 20",
                    tuple(a - b for a, b in zip(known20, values[(case_id, method)])),
                    METHOD_COLORS[method],
                    style,
                    marker,
                )
                for method, style, marker in (
                    ("MMSE", "-", "o"),
                    ("DFT", ":", "s"),
                    ("RKHS", "-.", "D"),
                )
            ),
        )
        for label, gap, color, style, marker in curves:
            ax.plot(
                SNR_DB,
                gap,
                label=label,
                color=color,
                linestyle=style,
                marker=marker,
                linewidth=1.7,
                markersize=4.2,
            )
        ax.set_title(f"TC{case_id} · {CASE_DESCRIPTIONS[case_id]}", fontsize=10)
        ax.set_xlim(-6, 30)
        ax.set_xticks(SNR_DB)
        ax.set_ylim(-0.1, max(max(gap) for _, gap, _, _, _ in curves) * 1.12 + 0.05)
        ax.axhline(0, color="#999999", linewidth=0.8)
        ax.grid(axis="y", color="#dddddd", linewidth=0.7)
    axes[3, 1].axis("off")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.965),
    )
    fig.suptitle("Group 2: data-EVM post-EQ SNR differences", y=0.995)
    fig.supxlabel("Input channel SNR (dB)", y=0.04)
    fig.supylabel("Data-EVM post-EQ SNR difference (dB)", x=0.02)
    fig.text(
        0.5,
        0.02,
        "MCS 0 · two frames per SNR · independent y scales by case",
        ha="center",
        fontsize=9,
        color="#555555",
    )
    fig.subplots_adjust(
        left=0.09, right=0.98, top=0.89, bottom=0.08, hspace=0.30, wspace=0.13
    )
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = args.report.read_text(encoding="utf-8")
    required = _required(report)
    srs_nmse = _srs_nmse(report)
    post_snr = _post_snr(report)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _plot_required(args.output_dir / "perfsim_group2_required_snr.png", required)
    _plot_srs_nmse(args.output_dir / "perfsim_group2_srs_nmse.png", srs_nmse)
    _plot_post_snr(
        args.output_dir / "perfsim_group2_data_post_snr_by_mimo.png", post_snr
    )
    _plot_post_snr_gaps(
        args.output_dir / "perfsim_group2_post_snr_gaps_by_mimo.png", post_snr
    )


if __name__ == "__main__":
    main()

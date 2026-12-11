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

"""Generate Group-2 Section-5.4 MCS and post-SNR figures."""

from __future__ import annotations

import argparse
import html
from dataclasses import dataclass
from pathlib import Path

SNR_DB = (-6, 0, 6, 12, 18, 24, 30)
MCS_MIN, MCS_MAX = 0.0, 28.0
POST_SNR_MIN_DB, POST_SNR_MAX_DB = -10.0, 60.0
EXPECTED_CASES = (3704, 3720, 3736, 3752, 7704, 7720, 7736)
CASE_LABELS = {
    3704: "PDSCH — SU-MIMO: 1 UE x 2 layers",
    3720: "PDSCH — MU-MIMO: 2 UEs x 1 layer/UE",
    3736: "PDSCH — MU-MIMO: 8 UEs x 1 layer/UE",
    3752: "PDSCH — MU-MIMO: 16 UEs x 1 layer/UE",
    7704: "PUSCH — SU-MIMO: 1 UE x 2 layers",
    7720: "PUSCH — MU-MIMO: 2 UEs x 1 layer/UE",
    7736: "PUSCH — MU-MIMO: 8 UEs x 1 layer/UE",
}


@dataclass(frozen=True)
class Point:
    snr_db: int
    mcs: int
    awgn_snr_db: float
    equation_post_eq_sinr_db: float
    dmrs_evm_post_eq_snr_db: float
    data_evm_post_eq_snr_db: float


@dataclass(frozen=True)
class CaseSeries:
    case_id: int
    points: tuple[Point, ...]


def _parse_table(report: Path) -> tuple[CaseSeries, ...]:
    lines = report.read_text(encoding="utf-8").splitlines()
    header = (
        "| TC | Channel SNR (dB) | MCS | AWGN SNR (dB) | "
        "Equation post-EQ SNR (dB) | DMRS-EVM post-EQ SNR (dB) | "
        "Data-EVM post-EQ SNR (dB) | DMRS minus data (dB) | "
        "Equation minus data (dB) |"
    )
    section_start = lines.index("### 5.4 Post-equalization SNR at the Section-5.2 MCS")
    section_end = lines.index(
        "### 5.5 AWGN equation, DMRS-EVM, data-EVM, and held-out analysis"
    )
    header_indices = [
        index
        for index, line in enumerate(lines[section_start:section_end], section_start)
        if line == header
    ]
    if len(header_indices) != 2:
        raise ValueError("Section 5.4 must contain PDSCH and PUSCH tables")

    by_case: dict[int, list[Point]] = {}
    for header_index in header_indices:
        for line in lines[header_index + 2 :]:
            if not line.startswith("|"):
                break
            fields = [item.strip() for item in line.strip("|").split("|")]
            case_id = int(fields[0])
            by_case.setdefault(case_id, []).append(
                Point(
                    snr_db=int(fields[1]),
                    mcs=int(fields[2]),
                    awgn_snr_db=float(fields[3]),
                    equation_post_eq_sinr_db=float(fields[4]),
                    dmrs_evm_post_eq_snr_db=float(fields[5]),
                    data_evm_post_eq_snr_db=float(fields[6]),
                )
            )

    if tuple(sorted(by_case)) != EXPECTED_CASES:
        raise ValueError(
            f"Section 5.4 must contain cases {EXPECTED_CASES}; "
            f"found {tuple(sorted(by_case))}"
        )
    series = tuple(
        CaseSeries(
            case_id=case_id,
            points=tuple(sorted(points, key=lambda point: point.snr_db)),
        )
        for case_id, points in sorted(by_case.items())
    )
    for item in series:
        if tuple(point.snr_db for point in item.points) != SNR_DB:
            raise ValueError(f"TC{item.case_id} does not contain -6:6:30 dB")
    return series


def _text(x: float, y: float, value: str, **attrs: object) -> str:
    attributes = " ".join(
        f'{key.rstrip("_").replace("_", "-")}="{item}"' for key, item in attrs.items()
    )
    return f'<text x="{x:.1f}" y="{y:.1f}" {attributes}>{html.escape(value)}</text>'


def _marker(shape: str, x: float, y: float, color: str) -> str:
    common = f'fill="white" stroke="{color}" stroke-width="2.5"'
    if shape == "circle":
        return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5" {common}/>'
    if shape == "square":
        return (
            f'<rect x="{x - 5:.2f}" y="{y - 5:.2f}" width="10" height="10" {common}/>'
        )
    if shape == "triangle":
        points = f"{x:.2f},{y - 6:.2f} {x - 6:.2f},{y + 5:.2f} {x + 6:.2f},{y + 5:.2f}"
        return f'<polygon points="{points}" {common}/>'
    if shape == "diamond":
        points = (
            f"{x:.2f},{y - 6:.2f} {x - 6:.2f},{y:.2f} "
            f"{x:.2f},{y + 6:.2f} {x + 6:.2f},{y:.2f}"
        )
        return f'<polygon points="{points}" {common}/>'
    return (
        f'<g stroke="{color}" stroke-width="2.5">'
        f'<line x1="{x - 5:.2f}" y1="{y - 5:.2f}" '
        f'x2="{x + 5:.2f}" y2="{y + 5:.2f}"/>'
        f'<line x1="{x - 5:.2f}" y1="{y + 5:.2f}" '
        f'x2="{x + 5:.2f}" y2="{y - 5:.2f}"/></g>'
    )


def _write_figure(path: Path, series: CaseSeries) -> None:
    width, height = 920, 680
    left, right, top, bottom = 82, 82, 96, 195
    plot_width = width - left - right
    plot_height = height - top - bottom

    def x_position(snr_db: int) -> float:
        marker_inset = 6
        return (
            left
            + marker_inset
            + (plot_width - 2 * marker_inset)
            * (snr_db - SNR_DB[0])
            / (SNR_DB[-1] - SNR_DB[0])
        )

    def mcs_y(value: float) -> float:
        return top + plot_height * (MCS_MAX - value) / (MCS_MAX - MCS_MIN)

    def post_snr_y(value: float) -> float:
        return top + plot_height * (POST_SNR_MAX_DB - value) / (
            POST_SNR_MAX_DB - POST_SNR_MIN_DB
        )

    title = f"TC{series.case_id} — {CASE_LABELS[series.case_id]}"
    description = (
        "Five curves compare selected MCS, the Table 7.2 AWGN SNR threshold, "
        "equation-based post-equalization SINR, and DMRS-RE and data-RE "
        "EVM-based post-equalization SNR over the input-SNR sweep."
    )
    parts = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
            f'height="{height}" viewBox="0 0 {width} {height}" role="img" '
            'aria-labelledby="title description">'
        ),
        f'<title id="title">{html.escape(title)} metrics versus SNR</title>',
        f'<desc id="description">{html.escape(description)}</desc>',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        _text(width / 2, 34, title, text_anchor="middle", class_="title"),
        _text(
            width / 2,
            59,
            "Left axis: MCS · Right axis: SNR / SINR (dB)",
            text_anchor="middle",
            class_="subtitle",
        ),
        (
            "<style>.title{font:500 23px Arial,Helvetica,sans-serif;fill:#202124}"
            ".subtitle{font:400 14px Arial,Helvetica,sans-serif;fill:#5f6368}"
            ".axis{font:400 13px Arial,Helvetica,sans-serif;fill:#202124}"
            ".legend{font:400 13px Arial,Helvetica,sans-serif;fill:#202124}"
            ".grid{stroke:#e0e0e0;stroke-width:1}"
            ".frame{fill:none;stroke:#9aa0a6;stroke-width:1}</style>"
        ),
    ]

    for snr_db in SNR_DB:
        x = x_position(snr_db)
        parts.append(
            f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" '
            f'y2="{top + plot_height}" class="grid"/>'
        )
        parts.append(
            _text(
                x,
                top + plot_height + 25,
                str(snr_db),
                text_anchor="middle",
                class_="axis",
            )
        )
    for mcs in range(0, 29, 4):
        y = mcs_y(float(mcs))
        parts.append(
            f'<line x1="{left}" y1="{y:.2f}" x2="{left + plot_width}" '
            f'y2="{y:.2f}" class="grid"/>'
        )
        parts.append(
            _text(left - 12, y + 4, str(mcs), text_anchor="end", class_="axis")
        )
    for value in range(-10, 61, 10):
        y = post_snr_y(float(value))
        parts.append(
            _text(
                left + plot_width + 12,
                y + 4,
                str(value),
                text_anchor="start",
                class_="axis",
            )
        )
    parts.append(
        f'<rect x="{left}" y="{top}" width="{plot_width}" '
        f'height="{plot_height}" class="frame"/>'
    )

    curves = (
        (
            "#0072B2",
            "",
            "circle",
            mcs_y,
            [(point.snr_db, float(point.mcs)) for point in series.points],
        ),
        (
            "#CC79A7",
            "3 5",
            "cross",
            post_snr_y,
            [(point.snr_db, point.awgn_snr_db) for point in series.points],
        ),
        (
            "#D55E00",
            "",
            "square",
            post_snr_y,
            [(point.snr_db, point.equation_post_eq_sinr_db) for point in series.points],
        ),
        (
            "#009E73",
            "10 6",
            "triangle",
            post_snr_y,
            [(point.snr_db, point.dmrs_evm_post_eq_snr_db) for point in series.points],
        ),
        (
            "#E69F00",
            "7 4",
            "diamond",
            post_snr_y,
            [(point.snr_db, point.data_evm_post_eq_snr_db) for point in series.points],
        ),
    )
    for color, dash, marker, y_position, values in curves:
        points = " ".join(
            f"{x_position(snr_db):.2f},{y_position(value):.2f}"
            for snr_db, value in values
        )
        dash_attribute = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(
            f'<polyline points="{points}" fill="none" stroke="{color}" '
            f'stroke-width="3"{dash_attribute} stroke-linecap="round" '
            'stroke-linejoin="round"/>'
        )
        for snr_db, value in values:
            parts.append(
                _marker(
                    shape=marker, x=x_position(snr_db), y=y_position(value), color=color
                )
            )

    legend = (
        (145, 585, "#0072B2", "", "circle", "Selected MCS"),
        (520, 585, "#CC79A7", "3 5", "cross", "AWGN SNR at TBER=0.3"),
        (145, 615, "#D55E00", "", "square", "Equation post-EQ SINR"),
        (520, 615, "#009E73", "10 6", "triangle", "DMRS-RE EVM post-EQ SNR"),
        (145, 645, "#E69F00", "7 4", "diamond", "Data-RE EVM post-EQ SNR"),
    )
    for x, y, color, dash, marker, label in legend:
        dash_attribute = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(
            f'<line x1="{x - 38}" y1="{y - 4}" x2="{x - 8}" '
            f'y2="{y - 4}" stroke="{color}" stroke-width="3"'
            f"{dash_attribute}/>"
        )
        parts.append(_marker(shape=marker, x=x - 23, y=y - 4, color=color))
        parts.append(_text(x, y, label, class_="legend"))

    parts.extend(
        (
            _text(
                width / 2,
                top + plot_height + 52,
                "Channel SNR (dB)",
                text_anchor="middle",
                class_="subtitle",
            ),
            (
                f'<text x="24" y="{top + plot_height / 2}" '
                'text-anchor="middle" class="subtitle" '
                f'transform="rotate(-90 24 {top + plot_height / 2})">'
                "Selected MCS index</text>"
            ),
            (
                f'<text x="902" y="{top + plot_height / 2}" '
                'text-anchor="middle" class="subtitle" '
                f'transform="rotate(90 902 {top + plot_height / 2})">'
                "SNR / SINR (dB)</text>"
            ),
            "</svg>",
        )
    )
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for series in _parse_table(args.report):
        output = (
            args.output_dir
            / f"group2_tc{series.case_id}_mcs_post_snr_vs_channel_snr.svg"
        )
        _write_figure(output, series)
        print(output)


if __name__ == "__main__":
    main()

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

"""Plot equation-based versus data-EVM post-SNR for seven AWGN cases."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

CASES = (3702, 3718, 3734, 3750, 7702, 7718, 7734)
TDLA_CASES = (3704, 3720, 3736, 3752, 7704, 7720, 7736)
LABELS = {
    3702: "PDSCH · 1 UE × 2 layers",
    3718: "PDSCH · 2 UEs × 1 layer/UE",
    3734: "PDSCH · 8 UEs × 1 layer/UE",
    3750: "PDSCH · 16 UEs × 1 layer/UE",
    7702: "PUSCH · 1 UE × 2 layers",
    7718: "PUSCH · 2 UEs × 1 layer/UE",
    7734: "PUSCH · 8 UEs × 1 layer/UE",
    3704: "PDSCH · 1 UE × 2 layers",
    3720: "PDSCH · 2 UEs × 1 layer/UE",
    3736: "PDSCH · 8 UEs × 1 layer/UE",
    3752: "PDSCH · 16 UEs × 1 layer/UE",
    7704: "PUSCH · 1 UE × 2 layers",
    7720: "PUSCH · 2 UEs × 1 layer/UE",
    7736: "PUSCH · 8 UEs × 1 layer/UE",
}
SNR_POINTS = (-6, 0, 6, 12, 18, 24, 30)


def _text(x: float, y: float, value: str, css: str, anchor: str = "start") -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" class="{css}" '
        f'text-anchor="{anchor}">{html.escape(value)}</text>'
    )


def _path(points: list[tuple[float, float]], color: str, dash: str = "") -> str:
    commands = " ".join(
        ("M" if index == 0 else "L") + f" {x:.2f} {y:.2f}"
        for index, (x, y) in enumerate(points)
    )
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<path d="{commands}" fill="none" stroke="{color}" '
        f'stroke-width="2.5"{dash_attr}/>'
    )


def _markers(points: list[tuple[float, float]], color: str) -> str:
    return "".join(
        f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.5" '
        f'fill="white" stroke="{color}" stroke-width="2"/>'
        for x, y in points
    )


def _load_json(
    path: Path, expected_cases: tuple[int, ...]
) -> dict[int, list[dict[str, float]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    cases = {int(item["case_id"]): item["rows"] for item in payload["cases"]}
    if tuple(cases) != expected_cases:
        raise ValueError(f"expected cases {expected_cases}, found {tuple(cases)}")
    for case_id, rows in cases.items():
        if tuple(int(row["snr_db"]) for row in rows) != SNR_POINTS:
            raise ValueError(f"TC{case_id} does not contain the -6:6:30 dB grid")
    return cases


def _load_report(path: Path) -> dict[int, list[dict[str, float]]]:
    from plot_group2_post_snr import _parse_table

    return {
        series.case_id: [
            {
                "snr_db": point.snr_db,
                "equation_post_eq_snr_db": point.equation_post_eq_sinr_db,
                "dmrs_evm_post_eq_snr_db": point.dmrs_evm_post_eq_snr_db,
                "data_evm_post_eq_snr_db": point.data_evm_post_eq_snr_db,
            }
            for point in series.points
        ]
        for series in _parse_table(path)
    }


def _panel(
    case_id: int,
    rows: list[dict[str, float]],
    x0: float,
    y0: float,
    width: float,
    height: float,
    gap_limits: tuple[float, float],
) -> str:
    left, right, top, bottom = 58.0, 48.0, 39.0, 43.0
    px0, py0 = x0 + left, y0 + top
    pw, ph = width - left - right, height - top - bottom

    def x(value: float) -> float:
        return px0 + pw * (value - SNR_POINTS[0]) / (SNR_POINTS[-1] - SNR_POINTS[0])

    def y_snr(value: float) -> float:
        return py0 + ph * (56.0 - value) / 56.0

    def y_gap(value: float) -> float:
        gap_min, gap_max = gap_limits
        return py0 + ph * (gap_max - value) / (gap_max - gap_min)

    values = [
        (
            float(row["snr_db"]),
            float(row["equation_post_eq_snr_db"]),
            float(row["dmrs_evm_post_eq_snr_db"]),
            float(row["data_evm_post_eq_snr_db"]),
        )
        for row in rows
    ]
    equation = [(x(snr), y_snr(value)) for snr, value, _dmrs, _data in values]
    dmrs = [(x(snr), y_snr(value)) for snr, _equation, value, _data in values]
    data = [(x(snr), y_snr(value)) for snr, _equation, _dmrs, value in values]
    gap = [
        (x(snr), y_gap(equation_value - data_value))
        for snr, equation_value, _dmrs_value, data_value in values
    ]

    parts = [
        f'<g id="tc{case_id}">',
        _text(
            x=x0 + width / 2,
            y=y0 + 22,
            value=f"TC{case_id} — {LABELS[case_id]}",
            css="panel-title",
            anchor="middle",
        ),
    ]
    for snr in SNR_POINTS:
        xpos = x(float(snr))
        parts.append(
            f'<line x1="{xpos:.2f}" y1="{py0:.2f}" x2="{xpos:.2f}" '
            f'y2="{py0 + ph:.2f}" class="grid"/>'
        )
        parts.append(
            _text(x=xpos, y=py0 + ph + 18, value=str(snr), css="tick", anchor="middle")
        )
    for value in (0, 10, 20, 30, 40, 50):
        ypos = y_snr(float(value))
        parts.append(
            f'<line x1="{px0:.2f}" y1="{ypos:.2f}" x2="{px0 + pw:.2f}" '
            f'y2="{ypos:.2f}" class="grid"/>'
        )
        parts.append(
            _text(x=px0 - 8, y=ypos + 4, value=str(value), css="tick", anchor="end")
        )
    for value in range(int(gap_limits[0]), int(gap_limits[1]) + 1, 4):
        parts.append(
            _text(
                x=px0 + pw + 8,
                y=y_gap(float(value)) + 4,
                value=str(value),
                css="gap-tick",
            )
        )
    parts.extend(
        [
            f'<rect x="{px0:.2f}" y="{py0:.2f}" width="{pw:.2f}" height="{ph:.2f}" class="frame"/>',
            _path(equation, "#D55E00"),
            _markers(equation, "#D55E00"),
            _path(dmrs, "#CC79A7", "4 4"),
            _markers(dmrs, "#CC79A7"),
            _path(data, "#0072B2"),
            _markers(data, "#0072B2"),
            _path(gap, "#009E73", "8 5"),
            _markers(gap, "#009E73"),
            _text(
                x=px0 + pw / 2,
                y=y0 + height - 6,
                value="Channel SNR (dB)",
                css="axis-title",
                anchor="middle",
            ),
            (
                f'<text x="{x0 + 13:.1f}" y="{py0 + ph / 2:.1f}" '
                f'class="axis-title" text-anchor="middle" '
                f'transform="rotate(-90 {x0 + 13:.1f} {py0 + ph / 2:.1f})">'
                "Post-EQ SNR (dB)</text>"
            ),
            (
                f'<text x="{x0 + width - 4:.1f}" y="{py0 + ph / 2:.1f}" '
                f'class="gap-axis-title" text-anchor="middle" '
                f'transform="rotate(90 {x0 + width - 4:.1f} {py0 + ph / 2:.1f})">'
                "Equation − data (dB)</text>"
            ),
            "</g>",
        ]
    )
    return "".join(parts)


def _legend(
    x0: float,
    y0: float,
    width: float,
    height: float,
    notes: tuple[str, ...],
) -> str:
    items = (
        ("#D55E00", "", "Equation-based post-EQ SNR"),
        ("#CC79A7", "4 4", "DMRS-EVM post-EQ SNR"),
        ("#0072B2", "", "Data-EVM post-EQ SNR"),
        ("#009E73", "8 5", "Equation − data gap (right axis)"),
    )
    parts = [
        f'<g id="legend"><rect x="{x0:.1f}" y="{y0:.1f}" width="{width:.1f}" '
        f'height="{height:.1f}" rx="12" class="legend-box"/>',
        _text(x=x0 + 28, y=y0 + 40, value="Reading the comparison", css="legend-title"),
    ]
    y = y0 + 78
    for color, dash, label in items:
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(
            f'<line x1="{x0 + 32:.1f}" y1="{y:.1f}" x2="{x0 + 88:.1f}" '
            f'y2="{y:.1f}" stroke="{color}" stroke-width="3"{dash_attr}/>'
        )
        parts.append(
            f'<circle cx="{x0 + 60:.1f}" cy="{y:.1f}" r="4" fill="white" '
            f'stroke="{color}" stroke-width="2"/>'
        )
        parts.append(_text(x=x0 + 105, y=y + 5, value=label, css="legend"))
        y += 38
    y += 4
    for note in notes:
        parts.append(_text(x=x0 + 32, y=y, value=note, css="note"))
        y += 25
    parts.append("</g>")
    return "".join(parts)


def write_figure(source: Path, output: Path, suite: str) -> None:
    if suite == "awgn":
        case_ids = CASES
        cases = _load_json(source, case_ids)
        title = "AWGN: equation, DMRS-EVM, and data-EVM post-EQ SNR"
        subtitle = "MCS-table-2 index 0 · two frames · first reported UE"
        gap_limits = (-8.0, 8.0)
        notes = (
            "At 0 dB, equation − data is 0.62–1.33 dB for independent",
            "single-layer PDSCH, ≈2.6 dB for joint two-layer detection,",
            "and 5.62 dB for the joint eight-layer PUSCH detector.",
            "The 40 dB Ree ceiling causes the high-SNR gap to turn negative.",
        )
    else:
        case_ids = TDLA_CASES
        cases = _load_report(source)
        title = "TDLA30-10: equation, DMRS-EVM, and data-EVM post-EQ SNR"
        subtitle = "20-slot SRS update · estimated beamforming · Section 5.2 MCS"
        gap_limits = (-8.0, 12.0)
        notes = (
            "At 0 dB, equation − data is 0.81–2.68 dB for PDSCH",
            "and 4.02–6.26 dB for the joint PUSCH detector groups.",
            "Fading, channel interpolation, and SRS-based beamforming",
            "increase the payload error not represented by DMRS-position Ree.",
        )
    width, height = 1400, 1430
    margin_x, top = 48.0, 92.0
    column_gap, row_gap = 28.0, 18.0
    panel_width = (width - 2 * margin_x - column_gap) / 2
    panel_height = 310.0
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
        f'<title id="title">{html.escape(title)}</title>',
        '<desc id="desc">Seven panels compare equation-based, DMRS-EVM, and data-EVM post-equalization SNR plus the equation-minus-data difference from minus 6 through 30 dB channel SNR.</desc>',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        "<style>"
        ".title{font:600 27px Arial,Helvetica,sans-serif;fill:#202124}"
        ".subtitle{font:400 15px Arial,Helvetica,sans-serif;fill:#5f6368}"
        ".panel-title{font:600 16px Arial,Helvetica,sans-serif;fill:#202124}"
        ".axis-title{font:400 12px Arial,Helvetica,sans-serif;fill:#3c4043}"
        ".gap-axis-title,.gap-tick{font:400 11px Arial,Helvetica,sans-serif;fill:#087f5b}"
        ".tick{font:400 11px Arial,Helvetica,sans-serif;fill:#5f6368}"
        ".grid{stroke:#e8eaed;stroke-width:1}"
        ".frame{fill:none;stroke:#9aa0a6;stroke-width:1}"
        ".legend-box{fill:#f8f9fa;stroke:#dadce0;stroke-width:1}"
        ".legend-title{font:600 19px Arial,Helvetica,sans-serif;fill:#202124}"
        ".legend{font:400 15px Arial,Helvetica,sans-serif;fill:#202124}"
        ".note{font:400 14px Arial,Helvetica,sans-serif;fill:#3c4043}"
        "</style>",
        _text(x=width / 2, y=38, value=title, css="title", anchor="middle"),
        _text(x=width / 2, y=65, value=subtitle, css="subtitle", anchor="middle"),
    ]
    for index, case_id in enumerate(case_ids):
        row, column = divmod(index, 2)
        x0 = margin_x + column * (panel_width + column_gap)
        y0 = top + row * (panel_height + row_gap)
        parts.append(
            _panel(
                case_id=case_id,
                rows=cases[case_id],
                x0=x0,
                y0=y0,
                width=panel_width,
                height=panel_height,
                gap_limits=gap_limits,
            )
        )
    legend_x = margin_x + panel_width + column_gap
    legend_y = top + 3 * (panel_height + row_gap)
    parts.append(
        _legend(
            x0=legend_x,
            y0=legend_y,
            width=panel_width,
            height=panel_height,
            notes=notes,
        )
    )
    parts.append("</svg>")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(parts), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--suite", choices=("awgn", "tdla"), default="awgn")
    arguments = parser.parse_args()
    write_figure(arguments.source, arguments.output, arguments.suite)


if __name__ == "__main__":
    main()

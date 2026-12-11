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

"""Render the current multi-panel Group-3 and Group-4 validation figures."""

from __future__ import annotations

import argparse
import json
from html import escape
from pathlib import Path

SNR_GRID = (-6, 0, 6, 12, 18, 24, 30)
BLUE = "#0072B2"
ORANGE = "#D55E00"


def _text(x: float, y: float, value: str, **attrs: str) -> str:
    extra = " ".join(
        f'{key.replace("_", "-")}="{escape(val)}"' for key, val in attrs.items()
    )
    return f'<text x="{x:.1f}" y="{y:.1f}" {extra}>{escape(value)}</text>'


def _base(width: int, height: int, title: str, description: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title description">',
        f'<title id="title">{escape(title)}</title>',
        f'<desc id="description">{escape(description)}</desc>',
        '<rect width="100%" height="100%" fill="#fff"/>',
        "<style>.title{font:600 22px Arial,sans-serif;fill:#202124}"
        ".subtitle{font:13px Arial,sans-serif;fill:#5f6368}"
        ".panel{font:600 15px Arial,sans-serif;fill:#202124}"
        ".axis{font:11px Arial,sans-serif;fill:#3c4043}"
        ".legend{font:13px Arial,sans-serif;fill:#3c4043}"
        ".grid{stroke:#e5e5e5;stroke-width:1}"
        ".frame{fill:none;stroke:#9aa0a6;stroke-width:1}</style>",
        _text(width / 2, 35, title, **{"class": "title", "text_anchor": "middle"}),
    ]


def _axes(
    parts: list[str],
    *,
    left: float,
    top: float,
    width: float,
    height: float,
    x_ticks: tuple[float, ...],
    y_ticks: tuple[float, ...],
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> tuple[object, object]:
    def xp(value: float) -> float:
        return left + width * (value - x_min) / (x_max - x_min)

    def yp(value: float) -> float:
        return top + height * (y_max - value) / (y_max - y_min)

    for tick in x_ticks:
        x = xp(tick)
        parts.append(
            f'<line x1="{x:.2f}" y1="{top:.2f}" x2="{x:.2f}" '
            f'y2="{top + height:.2f}" class="grid"/>'
        )
        parts.append(
            _text(
                x,
                top + height + 18,
                f"{tick:g}",
                **{"class": "axis", "text_anchor": "middle"},
            )
        )
    for tick in y_ticks:
        y = yp(tick)
        parts.append(
            f'<line x1="{left:.2f}" y1="{y:.2f}" '
            f'x2="{left + width:.2f}" y2="{y:.2f}" class="grid"/>'
        )
        parts.append(
            _text(
                left - 8, y + 4, f"{tick:g}", **{"class": "axis", "text_anchor": "end"}
            )
        )
    parts.append(
        f'<rect x="{left:.2f}" y="{top:.2f}" width="{width:.2f}" '
        f'height="{height:.2f}" class="frame"/>'
    )
    return xp, yp


def _line(
    parts: list[str],
    coordinates: list[tuple[float, float]],
    color: str,
    *,
    dashed: bool = False,
) -> None:
    points = " ".join(f"{x:.2f},{y:.2f}" for x, y in coordinates)
    dash = ' stroke-dasharray="8 5"' if dashed else ""
    parts.append(
        f'<polyline points="{points}" fill="none" stroke="{color}" '
        f'stroke-width="2.5"{dash} stroke-linejoin="round"/>'
    )
    for x, y in coordinates:
        if dashed:
            parts.append(
                f'<rect x="{x - 3.5:.2f}" y="{y - 3.5:.2f}" '
                f'width="7" height="7" fill="#fff" stroke="{color}" '
                'stroke-width="2"/>'
            )
        else:
            parts.append(
                f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.5" '
                f'fill="#fff" stroke="{color}" stroke-width="2"/>'
            )


def _plot_post_sinr(source: Path, output: Path) -> None:
    payload = json.loads(source.read_text(encoding="utf-8"))
    cases = sorted(payload["cases"], key=lambda case: case["case_id"])
    if [case["case_id"] for case in cases] != list(range(7911, 7919)):
        raise ValueError("Expected Group-3 TC7911–TC7918")
    parts = _base(
        width=1400,
        height=1480,
        title="Group 3 estimated/perfect data-EVM post-EQ SNR",
        description="Eight panels from the 2026-10-05 two-frame post-SINR JSON run.",
    )
    parts.append(
        _text(
            700,
            60,
            "MCS 0 · two frames per SNR · solid estimated / dashed perfect",
            **{"class": "subtitle", "text_anchor": "middle"},
        )
    )
    for index, case in enumerate(cases):
        column, row = index % 2, index // 2
        left, top = 96 + column * 690, 128 + row * 335
        width, height = 570, 218
        parts.append(
            _text(
                left + width / 2,
                top - 16,
                f"TC{case['case_id']} — {case['channel']} — {case['layers']} layer(s)",
                **{"class": "panel", "text_anchor": "middle"},
            )
        )
        xp, yp = _axes(
            parts,
            left=left,
            top=top,
            width=width,
            height=height,
            x_ticks=SNR_GRID,
            y_ticks=(-5, 0, 10, 20, 30, 40),
            x_min=-6,
            x_max=30,
            y_min=-6,
            y_max=40,
        )
        profiles = {knowledge: {} for knowledge in ("estimated", "perfect")}
        for result in case["snr_results"]:
            profiles[result["channel_knowledge"]][result["snr_db"]] = result[
                "data_evm_post_eq_sinr_db"
            ]
        for knowledge, dashed, color in (
            ("estimated", False, BLUE),
            ("perfect", True, ORANGE),
        ):
            if set(profiles[knowledge]) != set(SNR_GRID):
                raise ValueError(f"TC{case['case_id']} lacks {knowledge} SNR points")
            _line(
                parts,
                [(xp(snr), yp(profiles[knowledge][snr])) for snr in SNR_GRID],
                color,
                dashed=dashed,
            )
        parts.append(
            _text(
                left + width / 2,
                top + height + 39,
                "Input SNR (dB)",
                **{"class": "axis", "text_anchor": "middle"},
            )
        )
    parts.append(
        _text(
            700,
            1462,
            "Data-EVM post-EQ SNR (dB)",
            **{"class": "subtitle", "text_anchor": "middle"},
        )
    )
    parts.append("</svg>")
    output.write_text("\n".join(parts) + "\n", encoding="utf-8")


def _plot_group4(report: Path, output: Path) -> None:
    rows = []
    for line in report.read_text(encoding="utf-8").splitlines():
        fields = [item.strip() for item in line.strip("|").split("|")]
        if len(fields) != 7 or not fields[0].isdigit():
            continue
        case_id = int(fields[0])
        if 7950 <= case_id <= 7983:
            rows.append(
                (
                    case_id,
                    int(fields[1]),
                    int(fields[2]),
                    int(fields[3]),
                    float(fields[4]),
                    float(fields[5]),
                )
            )
    if [row[0] for row in rows] != list(range(7950, 7984)):
        raise ValueError("Expected 34 Group-4 qualification rows")
    parts = _base(
        width=1400,
        height=635,
        title="Group 4 minimum passing SNR",
        description="Thirty-four qualified AWGN PUSCH cases; passing TBER is below 0.3.",
    )
    parts.append(
        _text(
            700,
            60,
            "10 frames per point · strict passing TBER < 0.3",
            **{"class": "subtitle", "text_anchor": "middle"},
        )
    )
    for group, left, xmin, xmax, ymax in (
        (1, 88, -5.5, 27.5, 27),
        (5, 788, -9.0, -4.0, 5),
    ):
        selected = [row for row in rows if row[1] == group]
        if len(selected) != (28 if group == 1 else 6):
            raise ValueError(f"Unexpected table-{group} coverage")
        title = (
            "Table 1: CP-OFDM, 273 PRBs"
            if group == 1
            else "Table 5: DFT-s-OFDM, 24 PRBs"
        )
        parts.append(
            _text(left + 295, 91, title, **{"class": "panel", "text_anchor": "middle"})
        )
        x_ticks = (-5, 0, 5, 10, 15, 20, 25) if group == 1 else (-9, -8, -7, -6, -5, -4)
        y_ticks = (
            (0, 3, 6, 9, 12, 15, 18, 21, 24, 27) if group == 1 else (0, 1, 2, 3, 4, 5)
        )
        xp, yp = _axes(
            parts,
            left=left,
            top=108,
            width=590,
            height=412,
            x_ticks=x_ticks,
            y_ticks=y_ticks,
            x_min=xmin,
            x_max=xmax,
            y_min=0,
            y_max=ymax,
        )
        _line(
            parts,
            [(xp(row[4]), yp(row[2])) for row in selected],
            BLUE if group == 1 else ORANGE,
        )
        parts.append(
            _text(
                left + 295,
                552,
                "Qualified input SNR (dB)",
                **{"class": "axis", "text_anchor": "middle"},
            )
        )
    parts.append(
        _text(
            700,
            608,
            "Each plotted point passes; its 0.25 dB lower neighbor fails",
            **{"class": "subtitle", "text_anchor": "middle"},
        )
    )
    parts.append("</svg>")
    output.write_text("\n".join(parts) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--post-sinr-json", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _plot_post_sinr(
        args.post_sinr_json, args.output_dir / "perfsim_group3_data_post_sinr.svg"
    )
    _plot_group4(args.report, args.output_dir / "perfsim_group4_boundaries.svg")


if __name__ == "__main__":
    main()

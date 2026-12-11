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

"""Plot the Section 6.2 Group-3 channel-estimation NMSE table."""

from __future__ import annotations

import argparse
import html
from pathlib import Path

SNR_DB = (-6, 0, 6, 12, 18, 24, 30)
Y_MIN_DB = -45.0
Y_MAX_DB = 0.0
STYLES = (
    ("#0072B2", "", "circle"),
    ("#D55E00", "", "square"),
    ("#009E73", "", "triangle"),
    ("#CC79A7", "", "diamond"),
    ("#0072B2", "8 5", "circle"),
    ("#D55E00", "8 5", "square"),
    ("#009E73", "8 5", "triangle"),
    ("#CC79A7", "8 5", "diamond"),
)


def _parse_report(report: Path) -> tuple[tuple[int, str, tuple[float, ...]], ...]:
    lines = report.read_text(encoding="utf-8").splitlines()
    marker = "| TC | Channel | L | -6 dB | 0 dB | 6 dB |"
    header = next(index for index, line in enumerate(lines) if line.startswith(marker))
    rows = []
    for line in lines[header + 2 :]:
        if not line.startswith("|"):
            break
        fields = [item.strip() for item in line.strip("|").split("|")]
        rows.append((int(fields[0]), fields[1], tuple(map(float, fields[3:]))))
    if tuple(row[0] for row in rows) != tuple(range(7911, 7919)):
        raise ValueError("Section 6.2 must contain TC7911-TC7918")
    if any(len(row[2]) != len(SNR_DB) for row in rows):
        raise ValueError("Every Section 6.2 row must contain seven SNR points")
    return tuple(rows)


def _text(x: float, y: float, value: str, **attrs: object) -> str:
    attributes = " ".join(
        f'{key.rstrip("_").replace("_", "-")}="{item}"' for key, item in attrs.items()
    )
    return f'<text x="{x:.2f}" y="{y:.2f}" {attributes}>{html.escape(value)}</text>'


def _marker(x: float, y: float, color: str, shape: str) -> str:
    common = f'fill="white" stroke="{color}" stroke-width="2"'
    if shape == "circle":
        return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4" {common}/>'
    if shape == "square":
        return f'<rect x="{x - 4:.2f}" y="{y - 4:.2f}" width="8" height="8" {common}/>'
    if shape == "triangle":
        points = (
            f"{x:.2f},{y - 4.7:.2f} {x - 4.4:.2f},{y + 3.8:.2f} "
            f"{x + 4.4:.2f},{y + 3.8:.2f}"
        )
        return f'<polygon points="{points}" {common}/>'
    points = (
        f"{x:.2f},{y - 4.8:.2f} {x - 4.8:.2f},{y:.2f} "
        f"{x:.2f},{y + 4.8:.2f} {x + 4.8:.2f},{y:.2f}"
    )
    return f'<polygon points="{points}" {common}/>'


def _write_figure(
    output: Path,
    rows: tuple[tuple[int, str, tuple[float, ...]], ...],
) -> None:
    width, height = 1180, 720
    left, right, top, bottom = 95, 35, 92, 170
    plot_width = width - left - right
    plot_height = height - top - bottom

    def x_position(snr_db: int) -> float:
        return left + plot_width * (snr_db - SNR_DB[0]) / (SNR_DB[-1] - SNR_DB[0])

    def y_position(value: float) -> float:
        return top + plot_height * (Y_MAX_DB - value) / (Y_MAX_DB - Y_MIN_DB)

    parts = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
            f'height="{height}" viewBox="0 0 {width} {height}" role="img" '
            'aria-labelledby="title description">'
        ),
        '<title id="title">Group 3 channel-estimation NMSE</title>',
        (
            '<desc id="description">Channel-estimation NMSE in dB versus input '
            "SNR for TC7911 through TC7918.</desc>"
        ),
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        (
            "<style>.title{font:500 24px Arial,Helvetica,sans-serif;fill:#202124}"
            ".subtitle{font:400 14px Arial,Helvetica,sans-serif;fill:#5f6368}"
            ".axis{font:400 12px Arial,Helvetica,sans-serif;fill:#202124}"
            ".axis-title{font:400 14px Arial,Helvetica,sans-serif;fill:#202124}"
            ".legend{font:400 12px Arial,Helvetica,sans-serif;fill:#202124}"
            ".grid{stroke:#e0e0e0;stroke-width:1}"
            ".frame{fill:none;stroke:#9aa0a6;stroke-width:1}</style>"
        ),
        _text(
            width / 2,
            34,
            "Group 3 channel-estimation NMSE",
            text_anchor="middle",
            class_="title",
        ),
        _text(
            width / 2,
            59,
            "Aggregate NMSE; more-negative values indicate better channel estimates",
            text_anchor="middle",
            class_="subtitle",
        ),
    ]

    for snr_db in SNR_DB:
        x = x_position(snr_db)
        parts.append(
            f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{top + plot_height}" class="grid"/>'
        )
        parts.append(
            _text(
                x,
                top + plot_height + 24,
                str(snr_db),
                text_anchor="middle",
                class_="axis",
            )
        )
    for value in range(-45, 1, 5):
        y = y_position(float(value))
        parts.append(
            f'<line x1="{left}" y1="{y:.2f}" x2="{left + plot_width}" y2="{y:.2f}" class="grid"/>'
        )
        parts.append(
            _text(left - 10, y + 4, str(value), text_anchor="end", class_="axis")
        )
    parts.append(
        f'<rect x="{left}" y="{top}" width="{plot_width}" height="{plot_height}" class="frame"/>'
    )

    for (case_id, channel, values), (color, dash, shape) in zip(
        rows, STYLES, strict=True
    ):
        points = " ".join(
            f"{x_position(snr):.2f},{y_position(value):.2f}"
            for snr, value in zip(SNR_DB, values, strict=True)
        )
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(
            f'<polyline points="{points}" fill="none" stroke="{color}" '
            f'stroke-width="2.5"{dash_attr} stroke-linecap="round" '
            'stroke-linejoin="round"/>'
        )
        for snr, value in zip(SNR_DB, values, strict=True):
            parts.append(
                _marker(
                    x=x_position(snr), y=y_position(value), color=color, shape=shape
                )
            )

        legend_index = case_id - 7911
        legend_row, legend_column = divmod(legend_index, 4)
        legend_x = 100 + legend_column * 270
        legend_y = 612 + legend_row * 35
        parts.append(
            f'<line x1="{legend_x}" y1="{legend_y - 4}" x2="{legend_x + 34}" '
            f'y2="{legend_y - 4}" stroke="{color}" stroke-width="2.5"{dash_attr}/>'
        )
        parts.append(_marker(x=legend_x + 17, y=legend_y - 4, color=color, shape=shape))
        layers = 1 if case_id <= 7914 else 2
        parts.append(
            _text(
                legend_x + 43,
                legend_y,
                f"TC{case_id} {channel} ({layers}L)",
                class_="legend",
            )
        )

    parts.extend(
        (
            _text(
                width / 2,
                top + plot_height + 62,
                "Input SNR (dB)",
                text_anchor="middle",
                class_="axis-title",
            ),
            (
                f'<text x="25" y="{top + plot_height / 2}" text-anchor="middle" '
                f'class="axis-title" transform="rotate(-90 25 {top + plot_height / 2})">'
                "Channel-estimation NMSE (dB)</text>"
            ),
            "</svg>",
        )
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(parts) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    _write_figure(args.output, _parse_report(args.report))


if __name__ == "__main__":
    main()

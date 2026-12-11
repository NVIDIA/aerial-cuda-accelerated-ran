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

"""Plot Group-3 alpha-adjusted estimated/perfect data-EVM SINR."""

from __future__ import annotations

import argparse
import html
from dataclasses import dataclass
from pathlib import Path

SNR_DB = (-6, 0, 6, 12, 18, 24, 30)
SINR_MIN_DB = -6.0
SINR_MAX_DB = 38.0


@dataclass(frozen=True)
class Point:
    snr_db: int
    estimated_db: float
    perfect_db: float


@dataclass(frozen=True)
class CaseSeries:
    case_id: int
    channel: str
    layers: int
    points: tuple[Point, ...]


def _parse_report(report: Path) -> tuple[CaseSeries, ...]:
    lines = report.read_text(encoding="utf-8").splitlines()
    header_index = next(
        index
        for index, line in enumerate(lines)
        if line.startswith("| TC | Channel | L | -6 dB |")
    )
    headers = [item.strip() for item in lines[header_index].strip("|").split("|")]
    column = {name: index for index, name in enumerate(headers)}
    snr_columns = tuple(f"{snr_db} dB" for snr_db in SNR_DB)
    required = ("TC", "Channel", "L", *snr_columns)
    missing = [name for name in required if name not in column]
    if missing:
        raise ValueError(f"Table 6.2 lacks required columns: {missing}")

    by_case: dict[int, list[Point]] = {}
    metadata: dict[int, tuple[str, int]] = {}
    for line in lines[header_index + 2 :]:
        if not line.startswith("|"):
            break
        fields = [item.strip() for item in line.strip("|").split("|")]
        case_id = int(fields[column["TC"]])
        channel = fields[column["Channel"]]
        layers = int(fields[column["L"]])
        points = []
        for snr_db, snr_column in zip(SNR_DB, snr_columns, strict=True):
            estimated_text, perfect_text = (
                item.strip() for item in fields[column[snr_column]].split("/")
            )
            points.append(
                Point(
                    snr_db=snr_db,
                    estimated_db=float(estimated_text),
                    perfect_db=float(perfect_text),
                )
            )
        by_case[case_id] = points
        current_metadata = (channel, layers)
        if case_id in metadata and metadata[case_id] != current_metadata:
            raise ValueError(f"TC{case_id} has inconsistent channel metadata")
        metadata[case_id] = current_metadata

    series = tuple(
        CaseSeries(
            case_id=case_id,
            channel=metadata[case_id][0],
            layers=metadata[case_id][1],
            points=tuple(sorted(points, key=lambda point: point.snr_db)),
        )
        for case_id, points in sorted(by_case.items())
    )
    if tuple(item.case_id for item in series) != tuple(range(7911, 7919)):
        raise ValueError("Table 6.2 must contain TC7911-TC7918")
    for item in series:
        if tuple(point.snr_db for point in item.points) != SNR_DB:
            raise ValueError(f"TC{item.case_id} does not contain the expected SNR grid")
    return series


def _text(x: float, y: float, value: str, **attrs: object) -> str:
    attributes = " ".join(
        f'{key.rstrip("_").replace("_", "-")}="{item}"' for key, item in attrs.items()
    )
    return f'<text x="{x:.1f}" y="{y:.1f}" {attributes}>{html.escape(value)}</text>'


def _marker(x: float, y: float, color: str, shape: str) -> str:
    common = f'fill="white" stroke="{color}" stroke-width="2.5"'
    if shape == "circle":
        return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5" {common}/>'
    return f'<rect x="{x - 5:.2f}" y="{y - 5:.2f}" width="10" height="10" {common}/>'


def _write_figure(path: Path, series: CaseSeries) -> None:
    width, height = 900, 600
    left, right, top, bottom = 86, 36, 92, 155
    plot_width = width - left - right
    plot_height = height - top - bottom

    def x_position(snr_db: int) -> float:
        return left + plot_width * (snr_db - SNR_DB[0]) / (SNR_DB[-1] - SNR_DB[0])

    def y_position(sinr_db: float) -> float:
        return top + plot_height * (SINR_MAX_DB - sinr_db) / (SINR_MAX_DB - SINR_MIN_DB)

    layer_label = "layer" if series.layers == 1 else "layers"
    title = f"TC{series.case_id} — {series.channel} — {series.layers} {layer_label}"
    parts = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
            f'height="{height}" viewBox="0 0 {width} {height}" role="img" '
            'aria-labelledby="title description">'
        ),
        (
            f'<title id="title">{html.escape(title)} alpha-adjusted '
            "data-EVM post-EQ SINR</title>"
        ),
        (
            '<desc id="description">Estimated-channel and perfect-channel '
            "alpha-adjusted data-RE EVM post-equalization SINR versus input "
            "SNR.</desc>"
        ),
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        _text(width / 2, 33, title, text_anchor="middle", class_="title"),
        _text(
            width / 2,
            58,
            "Alpha-adjusted data-RE EVM post-EQ SINR: estimated versus perfect channel",
            text_anchor="middle",
            class_="subtitle",
        ),
        (
            "<style>.title{font:500 23px Arial,Helvetica,sans-serif;fill:#202124}"
            ".subtitle{font:400 14px Arial,Helvetica,sans-serif;fill:#5f6368}"
            ".axis{font:400 13px Arial,Helvetica,sans-serif;fill:#202124}"
            ".legend{font:400 14px Arial,Helvetica,sans-serif;fill:#202124}"
            ".grid{stroke:#e0e0e0;stroke-width:1}"
            ".zero{stroke:#9aa0a6;stroke-width:1.4}"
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
    for sinr_db in range(-5, 36, 5):
        y = y_position(float(sinr_db))
        grid_class = "zero" if sinr_db == 0 else "grid"
        parts.append(
            f'<line x1="{left}" y1="{y:.2f}" x2="{left + plot_width}" '
            f'y2="{y:.2f}" class="{grid_class}"/>'
        )
        parts.append(
            _text(left - 12, y + 4, str(sinr_db), text_anchor="end", class_="axis")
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
            tuple((point.snr_db, point.estimated_db) for point in series.points),
        ),
        (
            "#D55E00",
            "9 5",
            "square",
            tuple((point.snr_db, point.perfect_db) for point in series.points),
        ),
    )
    for color, dash, shape, values in curves:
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
                    x=x_position(snr_db), y=y_position(value), color=color, shape=shape
                )
            )

    legend = (
        (245, 550, "#0072B2", "", "circle", "Estimated channel"),
        (555, 550, "#D55E00", "9 5", "square", "Perfect channel"),
    )
    for x, y, color, dash, shape, label in legend:
        dash_attribute = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(
            f'<line x1="{x - 42}" y1="{y - 4}" x2="{x - 10}" '
            f'y2="{y - 4}" stroke="{color}" stroke-width="3"'
            f"{dash_attribute}/>"
        )
        parts.append(_marker(x=x - 26, y=y - 4, color=color, shape=shape))
        parts.append(_text(x, y, label, class_="legend"))

    parts.extend(
        (
            _text(
                width / 2,
                top + plot_height + 54,
                "Input SNR (dB)",
                text_anchor="middle",
                class_="subtitle",
            ),
            (
                f'<text x="25" y="{top + plot_height / 2}" '
                'text-anchor="middle" class="subtitle" '
                f'transform="rotate(-90 25 {top + plot_height / 2})">'
                "Alpha-adjusted data-RE EVM post-EQ SINR (dB)</text>"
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
    for series in _parse_report(args.report):
        output = (
            args.output_dir
            / f"group3_tc{series.case_id}_data_sinr_estimated_vs_perfect.svg"
        )
        _write_figure(output, series)
        print(output)


if __name__ == "__main__":
    main()

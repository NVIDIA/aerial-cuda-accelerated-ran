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

"""Plot Group-3 data-EVM or equation-SINR comparisons as one SVG."""

from __future__ import annotations

import argparse
import html
import re
from dataclasses import dataclass
from pathlib import Path

SNR_DB = (-6, 0, 6, 12, 18, 24, 30)
Y_MIN_DB = -10.0
Y_MAX_DB = 45.0


@dataclass(frozen=True)
class Point:
    snr_db: int
    estimated_db: float
    perfect_db: float
    channel_estimation_nmse_db: float
    awgn_snr_db: float | None


@dataclass(frozen=True)
class CaseSeries:
    case_id: int
    channel: str
    layers: int
    points: tuple[Point, ...]


def _parse_mcs_log(mcs_log: Path) -> dict[int, dict[int, int | None]]:
    pattern = re.compile(
        r"^(79(?:1[1-8]))\s+\S+\s+\d+\s+(-?\d+(?:\.\d+)?)\s+(-|\d+)\s+"
    )
    result: dict[int, dict[int, int | None]] = {}
    for line in mcs_log.read_text(encoding="utf-8").splitlines():
        match = pattern.match(line)
        if match is None:
            continue
        case_id = int(match.group(1))
        snr_db = int(float(match.group(2)))
        mcs = None if match.group(3) == "-" else int(match.group(3))
        result.setdefault(case_id, {})[snr_db] = mcs
    expected_cases = set(range(7911, 7919))
    if set(result) != expected_cases:
        raise ValueError("MCS log must contain TC7911-TC7918")
    for case_id, values in result.items():
        if tuple(sorted(values)) != SNR_DB:
            raise ValueError(f"MCS log must contain all SNR points for TC{case_id}")
    return result


def _parse_report(report: Path, metric: str, mcs_log: Path) -> tuple[CaseSeries, ...]:
    lines = report.read_text(encoding="utf-8").splitlines()
    nmse_marker = "| TC | Channel | L | -6 dB | 0 dB | 6 dB |"
    nmse_header_index = next(
        index for index, line in enumerate(lines) if line.startswith(nmse_marker)
    )
    nmse_by_case: dict[int, tuple[float, ...]] = {}
    for line in lines[nmse_header_index + 2 :]:
        if not line.startswith("|"):
            break
        fields = [item.strip() for item in line.strip("|").split("|")]
        nmse_by_case[int(fields[0])] = tuple(float(value) for value in fields[3:])

    awgn_marker = "| MCS | SNR at TBER=0.3 (dB) |"
    awgn_header_index = next(
        index for index, line in enumerate(lines) if line.startswith(awgn_marker)
    )
    awgn_snr_by_mcs: dict[int, float] = {}
    for line in lines[awgn_header_index + 2 :]:
        if not line.startswith("|"):
            break
        fields = [item.strip() for item in line.strip("|").split("|")]
        awgn_snr_by_mcs[int(fields[0])] = float(fields[1])
    if tuple(sorted(awgn_snr_by_mcs)) != tuple(range(28)):
        raise ValueError("AWGN threshold table must contain MCS 0-27")

    mcs_by_case = _parse_mcs_log(mcs_log)

    marker = "| TC | Channel | L | -6 dB | 0 dB | 6 dB |"
    header_indices = [
        index for index, line in enumerate(lines) if line.startswith(marker)
    ]
    table_index = 0 if metric == "data" else 1
    if len(header_indices) <= table_index:
        raise ValueError(f"report does not contain the {metric} table")
    header_index = header_indices[table_index]
    series: list[CaseSeries] = []
    for line in lines[header_index + 2 :]:
        if not line.startswith("|"):
            break
        fields = [item.strip() for item in line.strip("|").split("|")]
        case_id = int(fields[0])
        points = []
        nmse_values = nmse_by_case[case_id]
        for snr_db, value, nmse_db in zip(SNR_DB, fields[3:], nmse_values, strict=True):
            estimated, perfect = (float(item.strip()) for item in value.split("/"))
            selected_mcs = mcs_by_case[case_id][snr_db]
            points.append(
                Point(
                    snr_db=snr_db,
                    estimated_db=estimated,
                    perfect_db=perfect,
                    channel_estimation_nmse_db=nmse_db,
                    awgn_snr_db=(
                        None if selected_mcs is None else awgn_snr_by_mcs[selected_mcs]
                    ),
                )
            )
        series.append(
            CaseSeries(
                case_id=case_id,
                channel=fields[1],
                layers=int(fields[2]),
                points=tuple(points),
            )
        )
    if tuple(item.case_id for item in series) != tuple(range(7911, 7919)):
        raise ValueError("alpha-adjusted table must contain TC7911-TC7918")
    if tuple(sorted(nmse_by_case)) != tuple(range(7911, 7919)):
        raise ValueError("NMSE table must contain TC7911-TC7918")
    return tuple(series)


def _text(x: float, y: float, value: str, **attrs: object) -> str:
    attributes = " ".join(
        f'{key.rstrip("_").replace("_", "-")}="{item}"' for key, item in attrs.items()
    )
    return f'<text x="{x:.1f}" y="{y:.1f}" {attributes}>{html.escape(value)}</text>'


def _marker(x: float, y: float, color: str, shape: str) -> str:
    common = f'fill="white" stroke="{color}" stroke-width="2"'
    if shape == "circle":
        return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.8" {common}/>'
    if shape == "triangle":
        points = (
            f"{x:.2f},{y - 4.6:.2f} "
            f"{x - 4.3:.2f},{y + 3.6:.2f} "
            f"{x + 4.3:.2f},{y + 3.6:.2f}"
        )
        return f'<polygon points="{points}" {common}/>'
    if shape == "diamond":
        points = (
            f"{x:.2f},{y - 4.5:.2f} "
            f"{x - 4.5:.2f},{y:.2f} "
            f"{x:.2f},{y + 4.5:.2f} "
            f"{x + 4.5:.2f},{y:.2f}"
        )
        return f'<polygon points="{points}" {common}/>'
    return (
        f'<rect x="{x - 3.8:.2f}" y="{y - 3.8:.2f}" width="7.6" height="7.6" {common}/>'
    )


def _write_figure(path: Path, all_series: tuple[CaseSeries, ...], metric: str) -> None:
    width, height = 1400, 1450
    panel_width, panel_height = 650, 292
    gap_x, gap_y = 42, 38
    origin_x, origin_y = 42, 128
    left, right, top, bottom = 67, 18, 36, 46
    plot_width = panel_width - left - right
    plot_height = panel_height - top - bottom

    def x_position(panel_x: float, snr_db: int) -> float:
        return (
            panel_x
            + left
            + plot_width * ((snr_db - SNR_DB[0]) / (SNR_DB[-1] - SNR_DB[0]))
        )

    def y_position(panel_y: float, value: float) -> float:
        return (
            panel_y + top + plot_height * ((Y_MAX_DB - value) / (Y_MAX_DB - Y_MIN_DB))
        )

    if metric == "data":
        accessible_title = (
            "Group-3 alpha-adjusted data-EVM post-EQ SNR and negative "
            "channel-estimation NMSE"
        )
        accessible_description = (
            "Eight subfigures compare estimated- and perfect-channel "
            "alpha-adjusted data-EVM post-equalization SNR, negated "
            "estimated-channel channel-estimation NMSE, and the AWGN "
            "TBER-equals-0.3 threshold for the selected estimated-channel "
            "MCS from minus 6 through 30 dB input SNR."
        )
        figure_title = "Group-3 data-EVM post-EQ SNR and -ChEst NMSE"
        subtitle = "MCS table 2, MCS 0, two frames; data-EVM SNR is alpha adjusted"
        estimated_label = "Estimated data-EVM SNR"
        perfect_label = "Perfect data-EVM SNR"
        y_axis_label = "Data-EVM SNR / -ChEst NMSE (dB)"
    else:
        accessible_title = (
            "Group-3 equation-based post-EQ SINR and negative channel-estimation NMSE"
        )
        accessible_description = (
            "Eight subfigures compare estimated- and perfect-channel "
            "equation-based post-equalization SINR, negated estimated-channel "
            "channel-estimation NMSE, and the AWGN TBER-equals-0.3 threshold "
            "for the selected estimated-channel MCS from minus 6 through "
            "30 dB input SNR."
        )
        figure_title = "Group-3 equation-based post-EQ SINR and -ChEst NMSE"
        subtitle = "MCS table 2, MCS 0, two frames"
        estimated_label = "Estimated equation SINR"
        perfect_label = "Perfect equation SINR"
        y_axis_label = "Equation SINR / -ChEst NMSE (dB)"

    parts = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
            f'height="{height}" viewBox="0 0 {width} {height}" role="img" '
            'aria-labelledby="title description">'
        ),
        f'<title id="title">{accessible_title}</title>',
        f'<desc id="description">{accessible_description}</desc>',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        _text(
            width / 2,
            34,
            figure_title,
            text_anchor="middle",
            class_="title",
        ),
        _text(
            width / 2,
            59,
            subtitle,
            text_anchor="middle",
            class_="subtitle",
        ),
        (
            "<style>.title{font:500 22px Arial,Helvetica,sans-serif;fill:#202124}"
            ".subtitle{font:400 13px Arial,Helvetica,sans-serif;fill:#5f6368}"
            ".panel-title{font:500 15px Arial,Helvetica,sans-serif;fill:#202124}"
            ".axis{font:400 11px Arial,Helvetica,sans-serif;fill:#202124}"
            ".axis-title{font:400 12px Arial,Helvetica,sans-serif;fill:#202124}"
            ".legend{font:400 13px Arial,Helvetica,sans-serif;fill:#202124}"
            ".grid{stroke:#e0e0e0;stroke-width:1}"
            ".zero{stroke:#9aa0a6;stroke-width:1.3}"
            ".frame{fill:none;stroke:#9aa0a6;stroke-width:1}</style>"
        ),
    ]

    legend_y = 94
    for x, color, dash, shape, label in (
        (95, "#0072B2", "", "circle", estimated_label),
        (430, "#D55E00", "9 5", "square", perfect_label),
        (755, "#009E73", "3 4", "triangle", "Estimated -ChEst NMSE"),
        (1095, "#CC79A7", "12 4", "diamond", "AWGN SNR at TBER=0.3"),
    ):
        dash_attribute = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(
            f'<line x1="{x - 46}" y1="{legend_y - 4}" x2="{x - 14}" '
            f'y2="{legend_y - 4}" stroke="{color}" stroke-width="2.6"'
            f"{dash_attribute}/>"
        )
        parts.append(_marker(x=x - 30, y=legend_y - 4, color=color, shape=shape))
        parts.append(_text(x, legend_y, label, class_="legend"))

    for index, series in enumerate(all_series):
        row, column = divmod(index, 2)
        panel_x = origin_x + column * (panel_width + gap_x)
        panel_y = origin_y + row * (panel_height + gap_y)
        layer_word = "layer" if series.layers == 1 else "layers"
        parts.append(
            _text(
                panel_x + panel_width / 2,
                panel_y + 17,
                f"TC{series.case_id} — {series.channel} — {series.layers} {layer_word}",
                text_anchor="middle",
                class_="panel-title",
            )
        )

        for snr_db in SNR_DB:
            x = x_position(panel_x, snr_db)
            parts.append(
                f'<line x1="{x:.2f}" y1="{panel_y + top}" '
                f'x2="{x:.2f}" y2="{panel_y + top + plot_height}" '
                'class="grid"/>'
            )
            parts.append(
                _text(
                    x,
                    panel_y + top + plot_height + 17,
                    str(snr_db),
                    text_anchor="middle",
                    class_="axis",
                )
            )
        for value_db in range(-10, 41, 10):
            y = y_position(panel_y, float(value_db))
            parts.append(
                f'<line x1="{panel_x + left}" y1="{y:.2f}" '
                f'x2="{panel_x + left + plot_width}" y2="{y:.2f}" '
                f'class="{"zero" if value_db == 0 else "grid"}"/>'
            )
            parts.append(
                _text(
                    panel_x + left - 8,
                    y + 4,
                    str(value_db),
                    text_anchor="end",
                    class_="axis",
                )
            )
        parts.append(
            f'<rect x="{panel_x + left}" y="{panel_y + top}" '
            f'width="{plot_width}" height="{plot_height}" class="frame"/>'
        )

        curves = (
            (
                "#0072B2",
                "",
                "circle",
                tuple((p.snr_db, p.estimated_db) for p in series.points),
            ),
            (
                "#D55E00",
                "9 5",
                "square",
                tuple((p.snr_db, p.perfect_db) for p in series.points),
            ),
            (
                "#009E73",
                "3 4",
                "triangle",
                tuple((p.snr_db, -p.channel_estimation_nmse_db) for p in series.points),
            ),
            (
                "#CC79A7",
                "12 4",
                "diamond",
                tuple(
                    (p.snr_db, p.awgn_snr_db)
                    for p in series.points
                    if p.awgn_snr_db is not None
                ),
            ),
        )
        for color, dash, shape, values in curves:
            points = " ".join(
                f"{x_position(panel_x, snr):.2f},{y_position(panel_y, value):.2f}"
                for snr, value in values
            )
            dash_attribute = f' stroke-dasharray="{dash}"' if dash else ""
            parts.append(
                f'<polyline points="{points}" fill="none" stroke="{color}" '
                f'stroke-width="2.6"{dash_attribute} stroke-linecap="round" '
                'stroke-linejoin="round"/>'
            )
            for snr, value in values:
                parts.append(
                    _marker(
                        x=x_position(panel_x, snr),
                        y=y_position(panel_y, value),
                        color=color,
                        shape=shape,
                    )
                )

        parts.append(
            _text(
                panel_x + left + plot_width / 2,
                panel_y + panel_height - 2,
                "Input SNR (dB)",
                text_anchor="middle",
                class_="axis-title",
            )
        )
        parts.append(
            (
                f'<text x="{panel_x + 15}" '
                f'y="{panel_y + top + plot_height / 2}" text-anchor="middle" '
                'class="axis-title" '
                f'transform="rotate(-90 {panel_x + 15} '
                f'{panel_y + top + plot_height / 2})">'
                f"{y_axis_label}</text>"
            )
        )

    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--mcs-log", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metric", choices=("data", "equation"), default="data")
    args = parser.parse_args()
    _write_figure(
        args.output,
        _parse_report(args.report, args.metric, args.mcs_log),
        args.metric,
    )


if __name__ == "__main__":
    main()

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

"""Generate Group-3 Mode-10 MCS and SNR figures from Tables 6.2 and 7.2."""

from __future__ import annotations

import argparse
import html
from dataclasses import dataclass
from pathlib import Path

SNR_DB = (-6, 0, 6, 12, 18, 24, 30)
MCS_MIN, MCS_MAX = 0.0, 28.0
POST_EQ_MIN_DB, POST_EQ_MAX_DB = -5.0, 45.0


@dataclass(frozen=True)
class Point:
    snr_db: int
    mcs: float | None
    equation_post_eq_sinr_db: float
    dmrs_evm_post_eq_sinr_db: float
    data_evm_post_eq_sinr_db: float
    awgn_tber_03_snr_db: float | None


@dataclass(frozen=True)
class CaseSeries:
    case_id: int
    channel: str
    points: tuple[Point, ...]


def _parse_table(report: Path) -> tuple[CaseSeries, ...]:
    lines = report.read_text(encoding="utf-8").splitlines()
    threshold_header_index = next(
        index
        for index, line in enumerate(lines)
        if line.startswith("| MCS | SNR at TBER=0.3 (dB) |")
    )
    awgn_threshold_by_mcs: dict[int, float] = {}
    for line in lines[threshold_header_index + 2 :]:
        if not line.startswith("|"):
            break
        fields = [item.strip() for item in line.strip("|").split("|")]
        awgn_threshold_by_mcs[int(fields[0])] = float(fields[1])
    if tuple(sorted(awgn_threshold_by_mcs)) != tuple(range(28)):
        raise ValueError("Table 7.2 must contain AWGN thresholds for MCS 0-27")

    header_index = next(
        index
        for index, line in enumerate(lines)
        if line.startswith("| TC | Channel | SNR (dB) | Estimated-channel MCS |")
    )
    headers = [item.strip() for item in lines[header_index].strip("|").split("|")]
    column = {name: index for index, name in enumerate(headers)}
    required = (
        "TC",
        "Channel",
        "SNR (dB)",
        "Estimated-channel MCS",
        "AWGN SNR at TBER=0.3 (dB)",
        "Post-EQ SNR meas (dB)",
        "DMRS-RE EVM post-EQ SINR (dB)",
        "Data-RE EVM post-EQ SINR (dB)",
    )
    missing = [name for name in required if name not in column]
    if missing:
        raise ValueError(
            f"Mode-10 metrics source table lacks required columns: {missing}"
        )

    by_case: dict[int, list[Point]] = {}
    channels: dict[int, str] = {}
    for line in lines[header_index + 2 :]:
        if not line.startswith("|"):
            break
        fields = [item.strip() for item in line.strip("|").split("|")]
        case_id = int(fields[column["TC"]])
        channel = fields[column["Channel"]]
        mcs_text = fields[column["Estimated-channel MCS"]]
        mcs = None if mcs_text == "—" else float(mcs_text)
        awgn_text = fields[column["AWGN SNR at TBER=0.3 (dB)"]]
        awgn = None if awgn_text == "—" else float(awgn_text)
        expected_awgn = None if mcs is None else awgn_threshold_by_mcs[int(mcs)]
        if awgn != expected_awgn:
            raise ValueError(
                f"TC{case_id} MCS {mcs_text} has AWGN threshold {awgn_text}; "
                f"Table 7.2 requires {expected_awgn}"
            )
        point = Point(
            snr_db=int(fields[column["SNR (dB)"]]),
            mcs=mcs,
            equation_post_eq_sinr_db=float(fields[column["Post-EQ SNR meas (dB)"]]),
            dmrs_evm_post_eq_sinr_db=float(
                fields[column["DMRS-RE EVM post-EQ SINR (dB)"]]
            ),
            data_evm_post_eq_sinr_db=float(
                fields[column["Data-RE EVM post-EQ SINR (dB)"]]
            ),
            awgn_tber_03_snr_db=awgn,
        )
        by_case.setdefault(case_id, []).append(point)
        if case_id in channels and channels[case_id] != channel:
            raise ValueError(f"TC{case_id} has inconsistent channel labels")
        channels[case_id] = channel

    series = tuple(
        CaseSeries(
            case_id=case_id,
            channel=channels[case_id],
            points=tuple(sorted(points, key=lambda item: item.snr_db)),
        )
        for case_id, points in sorted(by_case.items())
    )
    if tuple(item.case_id for item in series) != tuple(range(7911, 7919)):
        raise ValueError("Mode-10 metrics source table must contain TC7911-TC7918")
    for item in series:
        if tuple(point.snr_db for point in item.points) != SNR_DB:
            raise ValueError(f"TC{item.case_id} does not contain the expected SNR grid")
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

    def post_eq_y(value: float) -> float:
        return top + plot_height * (POST_EQ_MAX_DB - value) / (
            POST_EQ_MAX_DB - POST_EQ_MIN_DB
        )

    layers = 1 if series.case_id <= 7914 else 2
    layer_label = "layer" if layers == 1 else "layers"
    title = f"TC{series.case_id} — {series.channel} — {layers} {layer_label}"
    description = (
        "Five curves compare estimated-channel MCS, equation-based "
        "post-equalization SINR, DMRS-RE and data-RE EVM-based "
        "post-equalization SINR, and the Table 7.2 AWGN SNR threshold for "
        "the selected MCS."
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
            "Left axis: MCS · Right axis: post-EQ SNR / SINR (dB)",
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
    for value in range(-5, 46, 10):
        y = post_eq_y(float(value))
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
            [
                (point.snr_db, point.mcs)
                for point in series.points
                if point.mcs is not None
            ],
        ),
        (
            "#D55E00",
            "",
            "square",
            [(point.snr_db, point.equation_post_eq_sinr_db) for point in series.points],
        ),
        (
            "#009E73",
            "10 6",
            "triangle",
            [(point.snr_db, point.dmrs_evm_post_eq_sinr_db) for point in series.points],
        ),
        (
            "#E69F00",
            "7 4",
            "diamond",
            [(point.snr_db, point.data_evm_post_eq_sinr_db) for point in series.points],
        ),
        (
            "#CC79A7",
            "3 5",
            "cross",
            [
                (point.snr_db, point.awgn_tber_03_snr_db)
                for point in series.points
                if point.awgn_tber_03_snr_db is not None
            ],
        ),
    )
    for index, (color, dash, marker, values) in enumerate(curves):
        y_position = mcs_y if index == 0 else post_eq_y
        points = " ".join(
            f"{x_position(snr_db):.2f},{y_position(float(value)):.2f}"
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
                    shape=marker,
                    x=x_position(snr_db),
                    y=y_position(float(value)),
                    color=color,
                )
            )

    legend = (
        (145, 585, "#0072B2", "", "circle", "Estimated-channel MCS"),
        (520, 585, "#D55E00", "", "square", "Equation post-EQ SINR"),
        (145, 615, "#009E73", "10 6", "triangle", "DMRS-RE EVM post-EQ SINR"),
        (520, 615, "#E69F00", "7 4", "diamond", "Data-RE EVM post-EQ SINR"),
        (145, 645, "#CC79A7", "3 5", "cross", "AWGN SNR at TBER=0.3"),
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
                "Input SNR (dB)",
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
                "Post-EQ SNR / SINR (dB)</text>"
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
            / f"group3_tc{series.case_id}_mcs_post_eq_snr_vs_input_snr.svg"
        )
        _write_figure(output, series)
        print(output)


if __name__ == "__main__":
    main()

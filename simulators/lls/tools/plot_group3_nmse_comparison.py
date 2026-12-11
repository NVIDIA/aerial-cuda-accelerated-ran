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

"""Render the MMSE/DFT/RKHS NMSE comparison from validation Section 6.2."""

from __future__ import annotations

import argparse
from html import escape
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SNR = (-6, 0, 6, 12, 18, 24, 30)
CHANNELS = (
    ("AWGN", 7911, 7915),
    ("TDLA30-10-Low", 7912, 7916),
    ("TDLB100-400-Low", 7913, 7917),
    ("TDLC300-100-Low", 7914, 7918),
)
COLORS = {1: "#0072B2", 2: "#D55E00"}
METHODS = ("MMSE", "DFT", "RKHS")
DASH_PATTERNS = {"MMSE": None, "DFT": (3.0, 5.0), "RKHS": (9.0, 6.0)}


def _read_section(report: Path) -> dict[tuple[int, str], tuple[float, ...]]:
    section = (
        report.read_text(encoding="utf-8").split("### 6.2", 1)[1].split("### 6.3", 1)[0]
    )
    header = "| TC | Channel | Layers | -6 dB |"
    rows = section.split(header, 1)[1].splitlines()[2:]
    values: dict[tuple[int, str], tuple[float, ...]] = {}
    for row in rows:
        if not row.startswith("|"):
            break
        fields = [value.strip() for value in row.strip("|").split("|")]
        triples = [tuple(map(float, cell.split("/"))) for cell in fields[3:]]
        if len(triples) != len(SNR) or any(len(triple) != 3 for triple in triples):
            raise ValueError(f"Invalid MMSE/DFT/RKHS NMSE row: {row}")
        case_id = int(fields[0])
        for index, method in enumerate(METHODS):
            values[case_id, method] = tuple(triple[index] for triple in triples)
    expected = {
        (case, method)
        for _, one, two in CHANNELS
        for case in (one, two)
        for method in METHODS
    }
    if set(values) != expected or any(
        len(points) != len(SNR) for points in values.values()
    ):
        raise ValueError(
            "Section 6.2 must have MMSE, DFT, and RKHS for all eight cases and seven SNRs"
        )
    return values


def _font(
    size: int, *, bold: bool = False
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    path = Path("/usr/share/fonts/truetype/dejavu") / name
    return (
        ImageFont.truetype(str(path), size)
        if path.exists()
        else ImageFont.load_default()
    )


def _render(values: dict[tuple[int, str], tuple[float, ...]], stem: Path) -> None:
    width, height = 1400, 900
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title description">',
        '<title id="title">Group 3 MMSE, DFT, and RKHS channel-estimation NMSE</title>',
        '<desc id="description">Four panels compare MMSE, DFT, and RKHS channel-estimation '
        "NMSE across input SNR for TC7911 through TC7918.</desc>",
        '<rect width="100%" height="100%" fill="white"/>',
    ]

    def line(
        points: list[tuple[float, float]],
        color: str,
        *,
        dash_pattern: tuple[float, float] | None = None,
        width_px: int = 2,
    ) -> None:
        if dash_pattern is not None:
            dash_length, gap_length = dash_pattern
            for start, end in zip(points, points[1:]):
                dx, dy = end[0] - start[0], end[1] - start[1]
                distance = (dx * dx + dy * dy) ** 0.5
                position = 0.0
                while position < distance:
                    final = min(position + dash_length, distance)
                    draw.line(
                        (
                            start[0] + dx * position / distance,
                            start[1] + dy * position / distance,
                            start[0] + dx * final / distance,
                            start[1] + dy * final / distance,
                        ),
                        fill=color,
                        width=width_px,
                    )
                    position += dash_length + gap_length
        else:
            draw.line(points, fill=color, width=width_px, joint="curve")
        coordinates = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        dash_attribute = (
            f' stroke-dasharray="{dash_pattern[0]:g} {dash_pattern[1]:g}"'
            if dash_pattern is not None
            else ""
        )
        svg.append(
            f'<polyline points="{coordinates}" fill="none" stroke="{color}" '
            f'stroke-width="{width_px}"{dash_attribute}/>'
        )

    def circle(x: float, y: float, color: str, *, open_marker: bool = False) -> None:
        fill = "white" if open_marker else color
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=fill, outline=color, width=2)
        svg.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4" fill="{fill}" '
            f'stroke="{color}" stroke-width="2"/>'
        )

    def square(x: float, y: float, color: str) -> None:
        draw.rectangle(
            (x - 4, y - 4, x + 4, y + 4), fill="white", outline=color, width=2
        )
        svg.append(
            f'<rect x="{x - 4:.2f}" y="{y - 4:.2f}" width="8" height="8" '
            f'fill="white" stroke="{color}" stroke-width="2"/>'
        )

    def label(
        x: float,
        y: float,
        value: str,
        *,
        size: int = 14,
        bold: bool = False,
        color: str = "#202124",
        centered: bool = False,
    ) -> None:
        font = _font(size, bold=bold)
        if centered:
            bounds = draw.textbbox((0, 0), value, font=font)
            draw.text(
                (x - (bounds[2] - bounds[0]) / 2, y), value, fill=color, font=font
            )
        else:
            draw.text((x, y), value, fill=color, font=font)
        anchor = ' text-anchor="middle"' if centered else ""
        svg.append(
            f'<text x="{x:.2f}" y="{y + size:.2f}"{anchor} '
            f'font-family="DejaVu Sans,sans-serif" font-size="{size}" '
            f'font-weight="{700 if bold else 400}" fill="{color}">{escape(value)}</text>'
        )

    label(
        width / 2,
        22,
        "Group 3 channel-estimation NMSE: MMSE / DFT / RKHS",
        size=24,
        bold=True,
        centered=True,
    )
    label(
        width / 2,
        54,
        "More-negative NMSE means lower channel-estimation error",
        size=14,
        color="#5f6368",
        centered=True,
    )
    for x, text, color, dashed in (
        (245, "1 layer", COLORS[1], None),
        (405, "2 layers", COLORS[2], None),
        (585, "MMSE", "#202124", None),
        (735, "DFT", "#202124", DASH_PATTERNS["DFT"]),
        (855, "RKHS", "#202124", DASH_PATTERNS["RKHS"]),
    ):
        line([(x, 100), (x + 34, 100)], color, dash_pattern=dashed, width_px=3)
        label(x + 44, 90, text)

    for panel_index, (channel, one_layer, two_layers) in enumerate(CHANNELS):
        column, row = panel_index % 2, panel_index // 2
        left, top = 90 + column * 650, 175 + row * 345
        plot_width, plot_height = 530, 245
        label(
            left,
            top - 34,
            f"{channel}: TC{one_layer} (1L), TC{two_layers} (2L)",
            size=16,
            bold=True,
        )

        def x_position(snr: int) -> float:
            return left + plot_width * (snr - SNR[0]) / (SNR[-1] - SNR[0])

        def y_position(nmse: float) -> float:
            return top + plot_height * (-nmse) / 55.0

        for snr in SNR:
            x = x_position(snr)
            line([(x, top), (x, top + plot_height)], "#e0e0e0", width_px=1)
            label(x, top + plot_height + 8, str(snr), size=12, centered=True)
        for nmse in range(-50, 1, 10):
            y = y_position(nmse)
            line([(left, y), (left + plot_width, y)], "#e0e0e0", width_px=1)
            label(left - 28, y - 9, str(nmse), size=12)
        for case, layers in ((one_layer, 1), (two_layers, 2)):
            for method in METHODS:
                points = [
                    (x_position(snr), y_position(nmse))
                    for snr, nmse in zip(SNR, values[case, method], strict=True)
                ]
                color = COLORS[layers]
                line(points, color, dash_pattern=DASH_PATTERNS[method], width_px=3)
                for x, y in points:
                    if method == "DFT":
                        square(x, y, color)
                    else:
                        circle(x, y, color, open_marker=method == "RKHS")
        label(
            left + plot_width / 2,
            top + plot_height + 35,
            "Input SNR (dB)",
            size=13,
            centered=True,
        )

    label(
        width / 2,
        857,
        "Channel-estimation NMSE (dB); solid = MMSE, dotted = DFT, dashed = RKHS",
        size=14,
        centered=True,
    )
    svg.append("</svg>")
    stem.parent.mkdir(parents=True, exist_ok=True)
    image.save(stem.with_suffix(".png"))
    stem.with_suffix(".svg").write_text("\n".join(svg) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output-stem", type=Path, required=True)
    args = parser.parse_args()
    _render(_read_section(args.report), args.output_stem)


if __name__ == "__main__":
    main()

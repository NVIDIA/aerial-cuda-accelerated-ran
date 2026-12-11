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

"""Render Group-3 highest confirmed MCS for MMSE, DFT, RKHS, and perfect channels."""

from __future__ import annotations

import argparse
from html import escape
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SNR = (-6, 0, 6, 12, 18, 24, 30)
CASES = tuple(range(7911, 7919))
SERIES = (
    ("MMSE", "#0072B2"),
    ("DFT", "#CC79A7"),
    ("RKHS", "#009E73"),
    ("Perfect", "#D55E00"),
)


def _read_report(path: Path) -> dict[str, dict[int, dict[str, object]]]:
    section = (
        path.read_text(encoding="utf-8")
        .split("### 6.4 Highest confirmed MCS", 1)[1]
        .split("#### Weighted throughput", 1)[0]
    )
    rows = section.split("| TC | Channel | L | -6 dB |", 1)[1].splitlines()[2:]
    results: dict[str, dict[int, dict[str, object]]] = {name: {} for name, _ in SERIES}
    for row in rows:
        if not row.startswith("|"):
            break
        fields = [value.strip() for value in row.strip("|").split("|")]
        if len(fields) != len(SNR) + 3:
            raise ValueError(f"Invalid Section 6.4 table row: {row}")
        case_id = int(fields[0])
        if case_id not in CASES or case_id in results["MMSE"]:
            raise ValueError(f"Unexpected or duplicate TC{case_id}")
        for name, _ in SERIES:
            results[name][case_id] = {
                "channel": fields[1],
                "layers": int(fields[2]),
                "snr_results": [],
            }
        for snr, cell in zip(SNR, fields[3:], strict=True):
            entries = [value.strip() for value in cell.split("/")]
            if len(entries) != len(SERIES):
                raise ValueError(f"Expected MMSE / DFT / RKHS / perfect in TC{case_id}")
            for (name, _), entry in zip(SERIES, entries, strict=True):
                mcs = None if entry == "--" else int(entry)
                if mcs is not None and not 0 <= mcs <= 27:
                    raise ValueError(f"Invalid MCS {mcs} in TC{case_id}")
                results[name][case_id]["snr_results"].append(
                    {"snr_db": snr, "selected_mcs": mcs}
                )
    if set(results["MMSE"]) != set(CASES):
        raise ValueError(f"Incomplete Group-3 case set in {path}")
    return results


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    return (
        ImageFont.truetype(str(path), size)
        if path.exists()
        else ImageFont.load_default()
    )


def _render(
    results: dict[str, dict[int, dict[str, object]]],
    output_stem: Path,
    *,
    png_only: bool = False,
) -> None:
    width, height = 1500, 1650
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
    ]

    def label(x: float, y: float, value: str, size: int = 14) -> None:
        draw.text((x, y), value, fill="#202124", font=_font(size))
        svg.append(
            f'<text x="{x:.1f}" y="{y + size:.1f}" '
            f'font-family="DejaVu Sans,sans-serif" font-size="{size}" '
            f'fill="#202124">{escape(value)}</text>'
        )

    def line(
        points: list[tuple[float, float]],
        color: str,
        *,
        dash_pattern: tuple[int, int] | None = None,
        stroke: int = 2,
    ) -> None:
        if dash_pattern is not None:
            dash_length, gap_length = dash_pattern
            for first, second in zip(points, points[1:]):
                dx, dy = second[0] - first[0], second[1] - first[1]
                distance = (dx * dx + dy * dy) ** 0.5
                position = 0.0
                while position < distance:
                    end = min(position + dash_length, distance)
                    draw.line(
                        (
                            first[0] + dx * position / distance,
                            first[1] + dy * position / distance,
                            first[0] + dx * end / distance,
                            first[1] + dy * end / distance,
                        ),
                        fill=color,
                        width=stroke,
                    )
                    position += dash_length + gap_length
        else:
            draw.line(points, fill=color, width=stroke)
        dash = (
            f' stroke-dasharray="{dash_pattern[0]} {dash_pattern[1]}"'
            if dash_pattern is not None
            else ""
        )
        coords = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
        svg.append(
            f'<polyline points="{coords}" fill="none" stroke="{color}" '
            f'stroke-width="{stroke}"{dash}/>'
        )

    def marker(x: float, y: float, name: str, color: str) -> None:
        if name == "MMSE":
            draw.ellipse(
                (x - 4, y - 4, x + 4, y + 4), fill="white", outline=color, width=2
            )
            svg.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" '
                f'fill="white" stroke="{color}" stroke-width="2"/>'
            )
        elif name == "DFT":
            polygon = [(x, y - 5), (x + 5, y + 4), (x - 5, y + 4)]
            draw.polygon(polygon, fill="white", outline=color)
            svg.append(
                f'<polygon points="{x:.1f},{y - 5:.1f} '
                f'{x + 5:.1f},{y + 4:.1f} {x - 5:.1f},{y + 4:.1f}" '
                f'fill="white" stroke="{color}" stroke-width="2"/>'
            )
        elif name == "RKHS":
            polygon = [(x, y - 5), (x + 5, y), (x, y + 5), (x - 5, y)]
            draw.polygon(polygon, fill="white", outline=color)
            svg.append(
                f'<polygon points="{x:.1f},{y - 5:.1f} '
                f"{x + 5:.1f},{y:.1f} {x:.1f},{y + 5:.1f} "
                f'{x - 5:.1f},{y:.1f}" fill="white" stroke="{color}" '
                'stroke-width="2"/>'
            )
        else:
            draw.rectangle(
                (x - 4, y - 4, x + 4, y + 4), fill="white", outline=color, width=2
            )
            svg.append(
                f'<rect x="{x - 4:.1f}" y="{y - 4:.1f}" width="8" '
                f'height="8" fill="white" stroke="{color}" stroke-width="2"/>'
            )

    label(290, 18, "Group 3 highest confirmed MCS: MMSE, DFT, RKHS, perfect", 23)
    label(475, 51, "Table 2; five-frame confirmation; strict TBER < 0.3", 15)
    for x, (name, color) in zip((245, 510, 775, 1040), SERIES, strict=True):
        pattern = (3, 5) if name == "DFT" else (9, 6) if name == "Perfect" else None
        line([(x, 103), (x + 55, 103)], color, dash_pattern=pattern, stroke=3)
        marker(x + 28, 103, name, color)
        label(x + 65, 92, name, 16)

    for index, case_id in enumerate(CASES):
        column, row = index % 2, index // 2
        left, top = 100 + column * 745, 180 + row * 365
        plot_width, plot_height = 585, 260
        case = results["MMSE"][case_id]
        layers = case["layers"]
        label(
            left, top - 33, f"TC{case_id} · {case['channel']} · {layers} layer(s)", 17
        )

        def xpos(snr: int) -> float:
            return left + plot_width * (snr + 6) / 36

        def ypos(mcs: int) -> float:
            return top + plot_height * (28 - mcs) / 28

        for snr in SNR:
            x = xpos(snr)
            line([(x, top), (x, top + plot_height)], "#e0e0e0", stroke=1)
            label(x - 8, top + plot_height + 8, str(snr), 12)
        for mcs in (0, 4, 8, 12, 16, 20, 24, 28):
            y = ypos(mcs)
            line([(left, y), (left + plot_width, y)], "#e0e0e0", stroke=1)
            label(left - 30, y - 8, str(mcs), 12)
        for name, color in SERIES:
            case_results = {
                int(point["snr_db"]): point["selected_mcs"]
                for point in results[name][case_id]["snr_results"]
            }
            points = [
                (xpos(snr), ypos(case_results[snr]))
                for snr in SNR
                if case_results[snr] is not None
            ]
            if len(points) > 1:
                pattern = (
                    (3, 5) if name == "DFT" else (9, 6) if name == "Perfect" else None
                )
                line(points, color, dash_pattern=pattern, stroke=3)
            for x, y in points:
                marker(x=x, y=y, name=name, color=color)

    label(610, 1610, "Input SNR (dB); vertical axis: confirmed MCS index", 16)
    svg.append("</svg>")
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_stem.with_suffix(".png"))
    if not png_only:
        output_stem.with_suffix(".svg").write_text(
            "\n".join(svg) + "\n", encoding="utf-8"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output-stem", type=Path, required=True)
    parser.add_argument("--png-only", action="store_true")
    args = parser.parse_args()
    _render(_read_report(args.report), args.output_stem, png_only=args.png_only)


if __name__ == "__main__":
    main()

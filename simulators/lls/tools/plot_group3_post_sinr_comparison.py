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

"""Plot Section 6.3's MMSE, DFT, RKHS, and known-channel post-SINR."""

from __future__ import annotations

import argparse
import json
from html import escape
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SNR = (-6, 0, 6, 12, 18, 24, 30)
CASES = tuple(range(7911, 7919))
COLORS = {
    "MMSE": "#0072B2",
    "DFT": "#CC79A7",
    "RKHS": "#009E73",
    "Perfect": "#D55E00",
}


def _read_results(
    path: Path,
    knowledge: tuple[str, ...] = ("estimated", "perfect"),
) -> dict[tuple[int, str, int], float]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload["schema"] != "lls.group3-post-sinr.v1":
        raise ValueError(f"Unexpected post-SINR schema in {path}")
    values = {}
    for case in payload["cases"]:
        case_id = case["case_id"]
        for point in case["snr_results"]:
            key = (case_id, point["channel_knowledge"], int(point["snr_db"]))
            if key in values:
                raise ValueError(f"Duplicate {key} in {path}")
            values[key] = point["data_evm_post_eq_sinr_db"]
    expected = {
        (case, profile, snr) for case in CASES for profile in knowledge for snr in SNR
    }
    if set(values) != expected:
        raise ValueError(f"Incomplete post-SINR grid in {path}")
    return values


def _read_report_values(path: Path) -> dict[tuple[int, str, int], float]:
    """Read the displayed curves, including low-SNR MMSE gain compensation."""

    lines = (
        path.read_text(encoding="utf-8")
        .split("### 6.3", 1)[1]
        .split("### 6.4", 1)[0]
        .splitlines()
    )
    header = "| TC | Channel | L | -6 dB | 0 dB | 6 dB |"
    start = next(
        (index for index, line in enumerate(lines) if line.startswith(header)),
        None,
    )
    if start is None:
        raise ValueError(f"Section 6.3 table not found in {path}")
    values: dict[tuple[int, str, int], float] = {}
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        case = int(cells[0])
        for index, snr in enumerate(SNR, start=3):
            parts = [part.strip() for part in cells[index].split("/")]
            if len(parts) != 4:
                raise ValueError(f"Expected MMSE / DFT / RKHS / perfect: {line}")
            for name, value in zip(
                ("MMSE", "DFT", "RKHS", "Perfect"), parts, strict=True
            ):
                values[case, name, snr] = float(value)
    expected = {
        (case, name, snr)
        for case in CASES
        for name in ("MMSE", "DFT", "RKHS", "Perfect")
        for snr in SNR
    }
    if set(values) != expected:
        raise ValueError(f"Incomplete Section 6.3 table in {path}")
    return values


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    return (
        ImageFont.truetype(str(path), size)
        if path.exists()
        else ImageFont.load_default()
    )


def _render(
    mmse: dict[tuple[int, str, int], float],
    dft: dict[tuple[int, str, int], float],
    rkhs: dict[tuple[int, str, int], float],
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

    def marker(x: float, y: float, color: str, *, open_marker: bool) -> None:
        fill = "white" if open_marker else color
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=fill, outline=color)
        svg.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="{fill}" stroke="{color}"/>'
        )

    def square(x: float, y: float, color: str) -> None:
        draw.rectangle(
            (x - 4, y - 4, x + 4, y + 4), fill="white", outline=color, width=2
        )
        svg.append(
            f'<rect x="{x - 4:.1f}" y="{y - 4:.1f}" width="8" height="8" '
            f'fill="white" stroke="{color}" stroke-width="2"/>'
        )

    label(295, 18, "Group 3 data-EVM post-EQ SNR: MMSE, DFT, RKHS, perfect", 23)
    label(425, 51, "MCS 0; two frames; MMSE gain-compensated at -6 and 0 dB", 15)
    for x, name in ((255, "MMSE"), (510, "DFT"), (765, "RKHS"), (1020, "Perfect")):
        color = COLORS[name]
        pattern = (3, 5) if name == "DFT" else (9, 6) if name == "Perfect" else None
        line([(x, 103), (x + 55, 103)], color, dash_pattern=pattern, stroke=3)
        label(x + 65, 92, name, 16)

    channels = ("AWGN", "TDLA30-10-Low", "TDLB100-400-Low", "TDLC300-100-Low")
    for index, case in enumerate(CASES):
        column, row = index % 2, index // 2
        left, top = 100 + column * 745, 180 + row * 365
        plot_width, plot_height = 585, 260
        layers = 1 if case <= 7914 else 2
        label(
            left,
            top - 33,
            f"TC{case} · {channels[(case - 7911) % 4]} · {layers} layer(s)",
            17,
        )

        def xpos(snr: int) -> float:
            return left + plot_width * (snr + 6) / 36

        def ypos(value: float) -> float:
            return top + plot_height * (40 - value) / 48

        for snr in SNR:
            x = xpos(snr)
            line([(x, top), (x, top + plot_height)], "#e0e0e0", stroke=1)
            label(x - 8, top + plot_height + 8, str(snr), 12)
        for value in (-8, 0, 10, 20, 30, 40):
            y = ypos(value)
            line([(left, y), (left + plot_width, y)], "#e0e0e0", stroke=1)
            label(left - 35, y - 8, str(value), 12)
        for name, values, knowledge in (
            ("MMSE", mmse, "estimated"),
            ("DFT", dft, "estimated"),
            ("RKHS", rkhs, "estimated"),
            ("Perfect", mmse, "perfect"),
        ):
            points = [(xpos(snr), ypos(values[case, knowledge, snr])) for snr in SNR]
            color = COLORS[name]
            pattern = (3, 5) if name == "DFT" else (9, 6) if name == "Perfect" else None
            line(points, color, dash_pattern=pattern, stroke=3)
            for x, y in points:
                if name == "DFT":
                    square(x, y, color)
                else:
                    marker(x, y, color, open_marker=name == "Perfect")

    label(605, 1610, "Input SNR (dB); vertical axis: data-EVM post-EQ SNR (dB)", 16)
    svg.append("</svg>")
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_stem.with_suffix(".png"))
    if not png_only:
        output_stem.with_suffix(".svg").write_text(
            "\n".join(svg) + "\n", encoding="utf-8"
        )


def _render_gaps(
    values: dict[tuple[int, str, int], float],
    path: Path,
) -> None:
    import matplotlib.pyplot as plt

    channels = ("AWGN", "TDLA30-10-Low", "TDLB100-400-Low", "TDLC300-100-Low")
    markers = {"MMSE": "o", "DFT": "s", "RKHS": "D"}
    fig, axes = plt.subplots(4, 2, figsize=(14, 15), sharex=True)
    for case in CASES:
        row = (case - 7911) % 4
        column = 0 if case <= 7914 else 1
        ax = axes[row, column]
        gaps = {
            name: [
                values[case, name, snr] - values[case, "Perfect", snr] for snr in SNR
            ]
            for name in ("MMSE", "DFT", "RKHS")
        }
        for name, difference in gaps.items():
            ax.plot(
                SNR,
                difference,
                label=f"{name} − perfect",
                color=COLORS[name],
                marker=markers[name],
                markersize=4.5,
                linewidth=1.8,
            )
        layers = 1 if column == 0 else 2
        ax.set_title(
            f"TC{case} · {channels[row]} · {layers} layer{'s' if layers > 1 else ''}",
            fontsize=10,
        )
        minimum = min(min(difference) for difference in gaps.values())
        maximum = max(0, *(max(difference) for difference in gaps.values()))
        margin = max(0.1, 0.08 * (maximum - minimum))
        ax.set_ylim(minimum - margin, maximum + margin)
        ax.set_xlim(-6, 30)
        ax.set_xticks(SNR)
        ax.axhline(0, color="#999999", linewidth=0.8)
        ax.grid(axis="y", color="#dddddd", linewidth=0.7)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.965),
        frameon=False,
    )
    fig.suptitle("Group 3: data-EVM post-EQ SNR gap to perfect channel", y=0.995)
    fig.supxlabel("Input channel SNR (dB)", y=0.04)
    fig.supylabel("Estimated − perfect data-EVM post-EQ SNR (dB)", x=0.02)
    fig.text(
        0.5,
        0.02,
        "MCS 0 · two frames per SNR · MMSE gain-compensated at −6 and 0 dB · independent y scales",
        ha="center",
        fontsize=9,
        color="#555555",
    )
    fig.subplots_adjust(
        left=0.09, right=0.98, top=0.89, bottom=0.08, hspace=0.30, wspace=0.13
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mmse-json", type=Path, required=True)
    parser.add_argument("--dft-json", type=Path, required=True)
    parser.add_argument("--rkhs-json", type=Path, required=True)
    parser.add_argument(
        "--perfect-json",
        type=Path,
        help="shared perfect-channel result for estimated-only runs",
    )
    parser.add_argument("--report", type=Path)
    parser.add_argument("--png-only", action="store_true")
    parser.add_argument("--output-stem", type=Path, required=True)
    parser.add_argument("--gap-output", type=Path)
    args = parser.parse_args()
    if args.perfect_json is None:
        mmse = _read_results(args.mmse_json)
        dft = _read_results(args.dft_json)
        rkhs = _read_results(args.rkhs_json)
    else:
        perfect = _read_results(args.perfect_json, ("perfect",))
        mmse = _read_results(args.mmse_json, ("estimated",)) | perfect
        dft = _read_results(args.dft_json, ("estimated",)) | perfect
        rkhs = _read_results(args.rkhs_json, ("estimated",)) | perfect
    for case in CASES:
        for snr in SNR:
            key = (case, "perfect", snr)
            if mmse[key] != rkhs[key] or mmse[key] != dft[key]:
                raise ValueError(f"Known-channel results disagree at {key}")
    if args.report is not None:
        displayed = _read_report_values(args.report)
        for case in CASES:
            for snr in SNR:
                key = (case, "estimated", snr)
                if snr in (-6, 0):
                    mmse[key] = displayed[case, "MMSE", snr]
                elif abs(mmse[key] - displayed[case, "MMSE", snr]) > 0.015:
                    raise ValueError(f"MMSE report/JSON mismatch at {(case, snr)}")
                for name, values in (("DFT", dft), ("RKHS", rkhs)):
                    if abs(values[key] - displayed[case, name, snr]) > 0.015:
                        raise ValueError(
                            f"{name} report/JSON mismatch at {(case, snr)}"
                        )
                perfect_key = (case, "perfect", snr)
                if abs(mmse[perfect_key] - displayed[case, "Perfect", snr]) > 0.015:
                    raise ValueError(f"Perfect report/JSON mismatch at {(case, snr)}")
    _render(mmse, dft, rkhs, args.output_stem, png_only=args.png_only)
    if args.gap_output is not None:
        if args.report is None:
            parser.error("--gap-output requires --report for compensated MMSE values")
        _render_gaps(displayed, args.gap_output)


if __name__ == "__main__":
    main()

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

"""Plot elapsed command time for the current run_perfsim validation report."""

from __future__ import annotations

import argparse
import html
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

CAMPAIGNS = (
    ("4 Group 1 conformance", 716.515, "#0072B2"),
    ("5.1 Group 2 qualification (MMSE)", 802.696, "#D55E00"),
    ("5.3 Group 2 post-SNR (MMSE)", 2806.176, "#D55E00"),
    ("6.1 Group 3 required", 304.526, "#009E73"),
    ("6.2 Group 3 estimation error", 66.335, "#009E73"),
    ("6.3 Group 3 post-SINR", 351.873, "#009E73"),
    ("6.4 Group 3 MCS estimated fixed", 141.205, "#009E73"),
    ("6.4 Group 3 MCS perfect fixed", 668.000, "#009E73"),
    ("7 Group 4 qualification", 135.172, "#CC79A7"),
)


def _text(x: float, y: float, value: str, **attrs: object) -> str:
    attributes = " ".join(
        f'{key.rstrip("_").replace("_", "-")}="{item}"' for key, item in attrs.items()
    )
    return f'<text x="{x:.2f}" y="{y:.2f}" {attributes}>{html.escape(value)}</text>'


def _write_figure(output: Path) -> None:
    width, height = 1180, 680
    left, right, top, bottom = 280, 85, 82, 70
    plot_width = width - left - right
    plot_height = height - top - bottom
    maximum_minutes = 55.0
    row_height = plot_height / len(CAMPAIGNS)

    svg = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
            f'height="{height}" viewBox="0 0 {width} {height}" role="img" '
            'aria-labelledby="title description">'
        ),
        '<title id="title">Latest run_perfsim command runtimes</title>',
        (
            '<desc id="description">Elapsed wall time for nine selected '
            "campaigns run with four GPU workers.</desc>"
        ),
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        (
            "<style>.title{font:500 22px Arial,Helvetica,sans-serif;fill:#202124}"
            ".subtitle{font:400 13px Arial,Helvetica,sans-serif;fill:#5f6368}"
            ".axis{font:400 11px Arial,Helvetica,sans-serif;fill:#202124}"
            ".axis-title{font:400 12px Arial,Helvetica,sans-serif;fill:#202124}"
            ".grid{stroke:#e0e0e0;stroke-width:1}"
            ".frame{fill:none;stroke:#9aa0a6;stroke-width:1}</style>"
        ),
        _text(
            width / 2,
            32,
            "Latest run_perfsim command runtimes",
            class_="title",
            text_anchor="middle",
        ),
        _text(
            width / 2,
            55,
            "fast / FP32 / Torch / required CUDA graph; four GPU workers",
            class_="subtitle",
            text_anchor="middle",
        ),
    ]

    for minutes in range(0, 56, 10):
        x = left + plot_width * minutes / maximum_minutes
        svg.append(
            f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" '
            f'y2="{top + plot_height}" class="grid"/>'
        )
        svg.append(
            _text(
                x,
                top + plot_height + 22,
                str(minutes),
                class_="axis",
                text_anchor="middle",
            )
        )

    for index, (label, seconds, color) in enumerate(CAMPAIGNS):
        y = top + index * row_height + row_height / 2
        bar_y = y - 10
        bar_width = plot_width * (seconds / 60.0) / maximum_minutes
        svg.append(_text(left - 12, y + 4, label, class_="axis", text_anchor="end"))
        svg.append(
            f'<rect x="{left}" y="{bar_y:.2f}" width="{bar_width:.2f}" '
            f'height="20" fill="{color}" opacity="0.88"/>'
        )
        label_x = left + bar_width + 7
        anchor = "start"
        if label_x > width - right - 35:
            label_x = left + bar_width - 7
            anchor = "end"
        svg.append(
            _text(
                label_x,
                y + 4,
                f"{seconds:.1f} s",
                class_="axis",
                text_anchor=anchor,
            )
        )

    svg.extend(
        [
            (
                f'<rect x="{left}" y="{top}" width="{plot_width}" '
                f'height="{plot_height}" class="frame"/>'
            ),
            _text(
                left + plot_width / 2,
                height - 18,
                "Elapsed time (minutes)",
                class_="axis-title",
                text_anchor="middle",
            ),
            "</svg>",
        ]
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(svg) + "\n", encoding="utf-8")

    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    font_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")

    def font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        return (
            ImageFont.truetype(str(font_path), size)
            if font_path.exists()
            else ImageFont.load_default()
        )

    draw.text(
        (width / 2, 25),
        "Latest run_perfsim command runtimes",
        fill="#202124",
        font=font(22),
        anchor="mt",
    )
    draw.text(
        (width / 2, 53),
        "fast / FP32 / Torch / required CUDA graph; four GPU workers",
        fill="#5f6368",
        font=font(13),
        anchor="mt",
    )
    for minutes in range(0, 56, 10):
        x = left + plot_width * minutes / maximum_minutes
        draw.line((x, top, x, top + plot_height), fill="#e0e0e0")
        draw.text(
            (x, top + plot_height + 12),
            str(minutes),
            fill="#202124",
            font=font(11),
            anchor="mt",
        )
    for index, (label, seconds, color) in enumerate(CAMPAIGNS):
        y = top + index * row_height + row_height / 2
        bar_width = plot_width * (seconds / 60.0) / maximum_minutes
        draw.text((left - 12, y), label, fill="#202124", font=font(11), anchor="rm")
        draw.rectangle((left, y - 10, left + bar_width, y + 10), fill=color)
        draw.text(
            (left + bar_width + 7, y),
            f"{seconds:.1f} s",
            fill="#202124",
            font=font(11),
            anchor="lm",
        )
    draw.rectangle((left, top, left + plot_width, top + plot_height), outline="#9aa0a6")
    draw.text(
        (left + plot_width / 2, height - 18),
        "Elapsed time (minutes)",
        fill="#202124",
        font=font(12),
        anchor="mm",
    )
    image.save(output.with_suffix(".png"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    _write_figure(args.output)


if __name__ == "__main__":
    main()

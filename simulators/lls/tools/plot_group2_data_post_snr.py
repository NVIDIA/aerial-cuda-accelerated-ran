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

"""Generate Group-2 data-EVM post-SNR figures from report Table 5.2."""

from __future__ import annotations

import argparse
import html
from dataclasses import dataclass
from pathlib import Path

SNR_DB = (-6, 0, 6, 12, 18, 24, 30)
POST_SNR_MIN_DB, POST_SNR_MAX_DB = 0.0, 50.0


@dataclass(frozen=True)
class Curve:
    case_id: int
    beamforming: str
    srs_update_slots: int
    variant: str = "baseline"


@dataclass(frozen=True)
class Figure:
    channel: str
    mimo: str
    slug: str
    curves: tuple[Curve, ...]


FIGURES = (
    Figure(
        channel="PDSCH",
        mimo="SU-MIMO: 1 UE x 2 layers",
        slug="pdsch_su_1ue_2layer",
        curves=(
            Curve(3703, "Known BF", 20),
            Curve(3704, "Estimated BF", 20),
            Curve(3711, "Known BF", 1),
            Curve(3712, "Estimated BF", 1),
            Curve(3704, "Estimated BF", 20, "rkhs"),
            Curve(3704, "Estimated BF", 20, "dft"),
        ),
    ),
    Figure(
        channel="PDSCH",
        mimo="MU-MIMO: 2 UEs x 1 layer/UE",
        slug="pdsch_mu_2ue_1layer",
        curves=(
            Curve(3719, "Known BF", 20),
            Curve(3720, "Estimated BF", 20),
            Curve(3727, "Known BF", 1),
            Curve(3728, "Estimated BF", 1),
            Curve(3720, "Estimated BF", 20, "rkhs"),
            Curve(3720, "Estimated BF", 20, "dft"),
        ),
    ),
    Figure(
        channel="PDSCH",
        mimo="MU-MIMO: 8 UEs x 1 layer/UE",
        slug="pdsch_mu_8ue_1layer",
        curves=(
            Curve(3735, "Known BF", 20),
            Curve(3736, "Estimated BF", 20),
            Curve(3743, "Known BF", 1),
            Curve(3744, "Estimated BF", 1),
            Curve(3736, "Estimated BF", 20, "rkhs"),
            Curve(3736, "Estimated BF", 20, "dft"),
        ),
    ),
    Figure(
        channel="PDSCH",
        mimo="MU-MIMO: 16 UEs x 1 layer/UE",
        slug="pdsch_mu_16ue_1layer",
        curves=(
            Curve(3751, "Known BF", 20),
            Curve(3752, "Estimated BF", 20),
            Curve(3759, "Known BF", 1),
            Curve(3760, "Estimated BF", 1),
            Curve(3752, "Estimated BF", 20, "rkhs"),
            Curve(3752, "Estimated BF", 20, "dft"),
        ),
    ),
    Figure(
        channel="PUSCH",
        mimo="SU-MIMO: 1 UE x 2 layers",
        slug="pusch_su_1ue_2layer",
        curves=(
            Curve(7703, "Known BF", 20),
            Curve(7704, "Estimated BF", 20),
            Curve(7711, "Known BF", 1),
            Curve(7712, "Estimated BF", 1),
            Curve(7704, "Estimated BF", 20, "rkhs"),
            Curve(7704, "Estimated BF", 20, "dft"),
        ),
    ),
    Figure(
        channel="PUSCH",
        mimo="MU-MIMO: 2 UEs x 1 layer/UE",
        slug="pusch_mu_2ue_1layer",
        curves=(
            Curve(7719, "Known BF", 20),
            Curve(7720, "Estimated BF", 20),
            Curve(7727, "Known BF", 1),
            Curve(7728, "Estimated BF", 1),
            Curve(7720, "Estimated BF", 20, "rkhs"),
            Curve(7720, "Estimated BF", 20, "dft"),
        ),
    ),
    Figure(
        channel="PUSCH",
        mimo="MU-MIMO: 8 UEs x 1 layer/UE",
        slug="pusch_mu_8ue_1layer",
        curves=(
            Curve(7735, "Known BF", 20),
            Curve(7736, "Estimated BF", 20),
            Curve(7743, "Known BF", 1),
            Curve(7744, "Estimated BF", 1),
            Curve(7736, "Estimated BF", 20, "rkhs"),
            Curve(7736, "Estimated BF", 20, "dft"),
        ),
    ),
)


STYLES = (
    ("#0072B2", "", "circle"),
    ("#D55E00", "", "square"),
    ("#009E73", "10 6", "triangle"),
    ("#CC79A7", "10 6", "diamond"),
    ("#9C1C4A", "2 5", "circle"),
    ("#00896B", "3 4", "square"),
)


def _parse_table(report: Path) -> dict[tuple[int, str], tuple[float, ...]]:
    lines = report.read_text(encoding="utf-8").splitlines()
    section_start = lines.index("### 5.2 Post-SNR campaign")
    section_end = lines.index("## 6. Group 3: 4TR PUSCH")
    by_case: dict[tuple[int, str], tuple[float, ...]] = {}
    for line in lines[section_start:section_end]:
        if not line.startswith("|"):
            continue
        fields = [item.strip() for item in line.strip("|").split("|")]
        try:
            case_id = int(fields[0])
        except (ValueError, IndexError):
            continue
        if len(fields) != 12:
            raise ValueError(f"Unexpected Table 5.2 row for TC{case_id}: {line}")
        paired = fields[4] == "Estimated (MMSE / DFT / RKHS)"
        variants = (
            (("baseline", 0), ("dft", 1), ("rkhs", 2)) if paired else (("baseline", 0),)
        )
        for variant, index in variants:
            values = tuple(
                float(cell.split("/")[index].strip()) for cell in fields[5:12]
            )
            if len(values) != len(SNR_DB):
                raise ValueError(f"TC{case_id} does not contain -6:6:30 dB")
            key = (case_id, variant)
            if key in by_case:
                raise ValueError(f"Duplicate Table 5.2 row for TC{case_id} {variant}")
            by_case[key] = values

    expected_cases = {
        (curve.case_id, curve.variant) for figure in FIGURES for curve in figure.curves
    }
    if set(by_case) != expected_cases:
        raise ValueError(
            f"Table 5.2 curve inventory mismatch: expected {sorted(expected_cases)}, "
            f"found {sorted(by_case)}"
        )
    return by_case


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
    points = (
        f"{x:.2f},{y - 6:.2f} {x - 6:.2f},{y:.2f} "
        f"{x:.2f},{y + 6:.2f} {x + 6:.2f},{y:.2f}"
    )
    return f'<polygon points="{points}" {common}/>'


def _write_figure(
    path: Path,
    figure: Figure,
    values_by_case: dict[tuple[int, str], tuple[float, ...]],
) -> None:
    width, height = 920, 635
    left, right, top, bottom = 82, 34, 96, 150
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

    def y_position(value: float) -> float:
        return top + plot_height * (POST_SNR_MAX_DB - value) / (
            POST_SNR_MAX_DB - POST_SNR_MIN_DB
        )

    title = f"{figure.channel} — {figure.mimo}"
    description = (
        "Six UE-mean data-RE EVM post-equalization SNR curves compare "
        "known-channel, MMSE, DFT, and RKHS SRS-estimated beamforming with "
        "SRS updates every one and twenty slots."
    )
    parts = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
            f'height="{height}" viewBox="0 0 {width} {height}" role="img" '
            'aria-labelledby="title description">'
        ),
        f'<title id="title">{html.escape(title)} data post-SNR</title>',
        f'<desc id="description">{html.escape(description)}</desc>',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        _text(width / 2, 34, title, text_anchor="middle", class_="title"),
        _text(
            width / 2,
            59,
            "MCS 0 · 2 frames · UE-mean data-RE EVM post-EQ SNR",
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
    for value in range(0, 51, 5):
        y = y_position(float(value))
        parts.append(
            f'<line x1="{left}" y1="{y:.2f}" x2="{left + plot_width}" '
            f'y2="{y:.2f}" class="grid"/>'
        )
        parts.append(
            _text(left - 12, y + 4, str(value), text_anchor="end", class_="axis")
        )
    parts.append(
        f'<rect x="{left}" y="{top}" width="{plot_width}" '
        f'height="{plot_height}" class="frame"/>'
    )

    for curve, (color, dash, marker) in zip(figure.curves, STYLES, strict=True):
        values = values_by_case[(curve.case_id, curve.variant)]
        points = " ".join(
            f"{x_position(snr_db):.2f},{y_position(value):.2f}"
            for snr_db, value in zip(SNR_DB, values, strict=True)
        )
        dash_attribute = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(
            f'<polyline points="{points}" fill="none" stroke="{color}" '
            f'stroke-width="3"{dash_attribute} stroke-linecap="round" '
            'stroke-linejoin="round"/>'
        )
        for snr_db, value in zip(SNR_DB, values, strict=True):
            parts.append(
                _marker(
                    shape=marker, x=x_position(snr_db), y=y_position(value), color=color
                )
            )

    legend_positions = (
        (145, 564),
        (515, 564),
        (145, 590),
        (515, 590),
        (145, 616),
        (515, 616),
    )
    for (x, y), curve, (color, dash, marker) in zip(
        legend_positions, figure.curves, STYLES, strict=True
    ):
        dash_attribute = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(
            f'<line x1="{x - 38}" y1="{y - 4}" x2="{x - 8}" '
            f'y2="{y - 4}" stroke="{color}" stroke-width="3"'
            f"{dash_attribute}/>"
        )
        parts.append(_marker(shape=marker, x=x - 23, y=y - 4, color=color))
        parts.append(
            _text(
                x,
                y,
                f"TC{curve.case_id}: {curve.beamforming}, "
                f"SRS {curve.srs_update_slots}"
                + (
                    ", RKHS"
                    if curve.variant == "rkhs"
                    else ", DFT"
                    if curve.variant == "dft"
                    else ""
                ),
                class_="legend",
            )
        )

    parts.extend(
        (
            _text(
                width / 2,
                top + plot_height + 52,
                "Channel SNR (dB)",
                text_anchor="middle",
                class_="subtitle",
            ),
            (
                f'<text x="24" y="{top + plot_height / 2}" '
                'text-anchor="middle" class="subtitle" '
                f'transform="rotate(-90 24 {top + plot_height / 2})">'
                "Data-RE EVM post-EQ SNR (dB)</text>"
            ),
            "</svg>",
        )
    )
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def _panel(
    figure: Figure,
    values_by_case: dict[tuple[int, str], tuple[float, ...]],
    x_offset: float,
    y_offset: float,
) -> str:
    width, height = 760, 410
    left, right, top, bottom = 68, 20, 96, 58
    plot_width = width - left - right
    plot_height = height - top - bottom

    def x_position(snr_db: int) -> float:
        marker_inset = 5
        return (
            left
            + marker_inset
            + (plot_width - 2 * marker_inset)
            * (snr_db - SNR_DB[0])
            / (SNR_DB[-1] - SNR_DB[0])
        )

    def y_position(value: float) -> float:
        return top + plot_height * (POST_SNR_MAX_DB - value) / (
            POST_SNR_MAX_DB - POST_SNR_MIN_DB
        )

    title = f"{figure.channel} · {figure.mimo}"
    parts = [
        f'<g transform="translate({x_offset:.1f} {y_offset:.1f})">',
        f'<rect width="{width}" height="{height}" rx="8" fill="#ffffff" stroke="#dadce0"/>',
        _text(width / 2, 27, title, text_anchor="middle", class_="panel-title"),
    ]

    legend_positions = ((80, 50), (265, 50), (450, 50), (625, 50), (80, 75), (265, 75))
    for (x, y), curve, (color, dash, marker) in zip(
        legend_positions, figure.curves, STYLES, strict=True
    ):
        dash_attribute = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(
            f'<line x1="{x - 35}" y1="{y}" x2="{x - 10}" y2="{y}" '
            f'stroke="{color}" stroke-width="2.5"{dash_attribute}/>'
        )
        parts.append(_marker(shape=marker, x=x - 22.5, y=y, color=color))
        knowledge = (
            "Known"
            if curve.beamforming == "Known BF"
            else "RKHS"
            if curve.variant == "rkhs"
            else "DFT"
            if curve.variant == "dft"
            else "MMSE"
        )
        parts.append(
            _text(
                x,
                y + 4,
                f"TC{curve.case_id} {knowledge}, SRS {curve.srs_update_slots}",
                class_="panel-legend",
            )
        )

    for snr_db in SNR_DB:
        x = x_position(snr_db)
        parts.append(
            f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" '
            f'y2="{top + plot_height}" class="grid"/>'
        )
        parts.append(
            _text(
                x,
                top + plot_height + 18,
                str(snr_db),
                text_anchor="middle",
                class_="panel-axis",
            )
        )
    for value in range(0, 51, 10):
        y = y_position(float(value))
        parts.append(
            f'<line x1="{left}" y1="{y:.2f}" x2="{left + plot_width}" '
            f'y2="{y:.2f}" class="grid"/>'
        )
        parts.append(
            _text(
                left - 9,
                y + 4,
                str(value),
                text_anchor="end",
                class_="panel-axis",
            )
        )
    parts.append(
        f'<rect x="{left}" y="{top}" width="{plot_width}" '
        f'height="{plot_height}" class="frame"/>'
    )

    for curve, (color, dash, marker) in zip(figure.curves, STYLES, strict=True):
        values = values_by_case[(curve.case_id, curve.variant)]
        points = " ".join(
            f"{x_position(snr_db):.2f},{y_position(value):.2f}"
            for snr_db, value in zip(SNR_DB, values, strict=True)
        )
        dash_attribute = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(
            f'<polyline points="{points}" fill="none" stroke="{color}" '
            f'stroke-width="2.5"{dash_attribute} stroke-linecap="round" '
            'stroke-linejoin="round"/>'
        )
        for snr_db, value in zip(SNR_DB, values, strict=True):
            parts.append(
                _marker(
                    shape=marker, x=x_position(snr_db), y=y_position(value), color=color
                )
            )

    parts.extend(
        (
            _text(
                width / 2,
                height - 11,
                "Channel SNR (dB)",
                text_anchor="middle",
                class_="panel-axis-title",
            ),
            (
                f'<text x="17" y="{top + plot_height / 2}" '
                'text-anchor="middle" class="panel-axis-title" '
                f'transform="rotate(-90 17 {top + plot_height / 2})">'
                "Data-RE EVM post-EQ SNR (dB)</text>"
            ),
            "</g>",
        )
    )
    return "\n".join(parts)


def _write_combined_figure(
    path: Path,
    values_by_case: dict[tuple[int, str], tuple[float, ...]],
) -> None:
    width, height = 1580, 1785
    positions = (
        (20, 70),
        (800, 70),
        (20, 500),
        (800, 500),
        (20, 930),
        (800, 930),
        (410, 1360),
    )
    title = "Group 2 — data-RE EVM post-EQ SNR by MIMO configuration"
    description = (
        "Seven panels compare known-channel, MMSE, DFT, and RKHS SRS-estimated "
        "beamforming with SRS updates every one and twenty slots for the "
        "PDSCH and PUSCH MIMO configurations in Table 5.2."
    )
    parts = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
            f'height="{height}" viewBox="0 0 {width} {height}" role="img" '
            'aria-labelledby="title description">'
        ),
        f'<title id="title">{html.escape(title)}</title>',
        f'<desc id="description">{html.escape(description)}</desc>',
        '<rect width="100%" height="100%" fill="#f8f9fa"/>',
        _text(width / 2, 31, title, text_anchor="middle", class_="figure-title"),
        _text(
            width / 2,
            55,
            "MCS 0 · 2 frames · UE-mean · common 0-50 dB vertical scale",
            text_anchor="middle",
            class_="figure-subtitle",
        ),
        (
            "<style>.figure-title{font:500 24px Arial,Helvetica,sans-serif;fill:#202124}"
            ".figure-subtitle{font:400 14px Arial,Helvetica,sans-serif;fill:#5f6368}"
            ".panel-title{font:500 17px Arial,Helvetica,sans-serif;fill:#202124}"
            ".panel-legend{font:400 10.5px Arial,Helvetica,sans-serif;fill:#202124}"
            ".panel-axis{font:400 11px Arial,Helvetica,sans-serif;fill:#202124}"
            ".panel-axis-title{font:400 12px Arial,Helvetica,sans-serif;fill:#5f6368}"
            ".grid{stroke:#e0e0e0;stroke-width:1}"
            ".frame{fill:none;stroke:#9aa0a6;stroke-width:1}</style>"
        ),
    ]
    for figure, (x_offset, y_offset) in zip(FIGURES, positions, strict=True):
        parts.append(
            _panel(
                figure=figure,
                values_by_case=values_by_case,
                x_offset=x_offset,
                y_offset=y_offset,
            )
        )
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    values_by_case = _parse_table(args.report)
    output = args.output_dir / "perfsim_group2_data_post_snr_by_mimo.svg"
    _write_combined_figure(output, values_by_case)
    print(output)


if __name__ == "__main__":
    main()

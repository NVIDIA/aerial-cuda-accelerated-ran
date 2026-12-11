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

"""Generate Group-2 MCS-versus-SNR figures for the validation report."""

from __future__ import annotations

import argparse
import html
from dataclasses import dataclass
from pathlib import Path

SNR_DB = (-6, 0, 6, 12, 18, 24, 30)


@dataclass(frozen=True)
class Curve:
    case_id: int
    beamforming: str
    srs_update_slots: int
    mcs: tuple[int, ...]


@dataclass(frozen=True)
class Figure:
    channel: str
    mimo: str
    slug: str
    curves: tuple[Curve, Curve, Curve, Curve]


FIGURES = (
    Figure(
        channel="PDSCH",
        mimo="SU-MIMO: 1 UE x 2 layers",
        slug="pdsch_su_1ue_2layer",
        curves=(
            Curve(
                case_id=3703,
                beamforming="Known BF",
                srs_update_slots=20,
                mcs=(11, 17, 23, 27, 27, 27, 27),
            ),
            Curve(
                case_id=3704,
                beamforming="Estimated BF",
                srs_update_slots=20,
                mcs=(10, 17, 23, 27, 27, 27, 27),
            ),
            Curve(
                case_id=3711,
                beamforming="Known BF",
                srs_update_slots=1,
                mcs=(11, 17, 23, 27, 27, 27, 27),
            ),
            Curve(
                case_id=3712,
                beamforming="Estimated BF",
                srs_update_slots=1,
                mcs=(10, 17, 23, 27, 27, 27, 27),
            ),
        ),
    ),
    Figure(
        channel="PDSCH",
        mimo="MU-MIMO: 2 UEs x 1 layer/UE",
        slug="pdsch_mu_2ue_1layer",
        curves=(
            Curve(
                case_id=3719,
                beamforming="Known BF",
                srs_update_slots=20,
                mcs=(11, 18, 24, 27, 27, 27, 27),
            ),
            Curve(
                case_id=3720,
                beamforming="Estimated BF",
                srs_update_slots=20,
                mcs=(6, 16, 23, 27, 27, 27, 27),
            ),
            Curve(
                case_id=3727,
                beamforming="Known BF",
                srs_update_slots=1,
                mcs=(11, 18, 24, 27, 27, 27, 27),
            ),
            Curve(
                case_id=3728,
                beamforming="Estimated BF",
                srs_update_slots=1,
                mcs=(6, 16, 23, 27, 27, 27, 27),
            ),
        ),
    ),
    Figure(
        channel="PDSCH",
        mimo="MU-MIMO: 8 UEs x 1 layer/UE",
        slug="pdsch_mu_8ue_1layer",
        curves=(
            Curve(
                case_id=3735,
                beamforming="Known BF",
                srs_update_slots=20,
                mcs=(11, 15, 18, 19, 19, 19, 19),
            ),
            Curve(
                case_id=3736,
                beamforming="Estimated BF",
                srs_update_slots=20,
                mcs=(3, 13, 17, 18, 19, 19, 19),
            ),
            Curve(
                case_id=3743,
                beamforming="Known BF",
                srs_update_slots=1,
                mcs=(12, 18, 24, 27, 27, 27, 27),
            ),
            Curve(
                case_id=3744,
                beamforming="Estimated BF",
                srs_update_slots=1,
                mcs=(4, 13, 21, 27, 27, 27, 27),
            ),
        ),
    ),
    Figure(
        channel="PDSCH",
        mimo="MU-MIMO: 16 UEs x 1 layer/UE",
        slug="pdsch_mu_16ue_1layer",
        curves=(
            Curve(
                case_id=3751,
                beamforming="Known BF",
                srs_update_slots=20,
                mcs=(8, 10, 11, 11, 11, 11, 11),
            ),
            Curve(
                case_id=3752,
                beamforming="Estimated BF",
                srs_update_slots=20,
                mcs=(0, 5, 10, 11, 11, 11, 11),
            ),
            Curve(
                case_id=3759,
                beamforming="Known BF",
                srs_update_slots=1,
                mcs=(12, 18, 23, 25, 26, 26, 26),
            ),
            Curve(
                case_id=3760,
                beamforming="Estimated BF",
                srs_update_slots=1,
                mcs=(0, 5, 14, 21, 25, 26, 26),
            ),
        ),
    ),
    Figure(
        channel="PUSCH",
        mimo="SU-MIMO: 1 UE x 2 layers",
        slug="pusch_su_1ue_2layer",
        curves=(
            Curve(
                case_id=7703,
                beamforming="Known BF",
                srs_update_slots=20,
                mcs=(6, 11, 17, 23, 27, 27, 27),
            ),
            Curve(
                case_id=7704,
                beamforming="Estimated BF",
                srs_update_slots=20,
                mcs=(4, 10, 16, 23, 27, 27, 27),
            ),
            Curve(
                case_id=7711,
                beamforming="Known BF",
                srs_update_slots=1,
                mcs=(6, 11, 17, 23, 27, 27, 27),
            ),
            Curve(
                case_id=7712,
                beamforming="Estimated BF",
                srs_update_slots=1,
                mcs=(4, 10, 16, 23, 27, 27, 27),
            ),
        ),
    ),
    Figure(
        channel="PUSCH",
        mimo="MU-MIMO: 2 UEs x 1 layer/UE",
        slug="pusch_mu_2ue_1layer",
        curves=(
            Curve(
                case_id=7719,
                beamforming="Known BF",
                srs_update_slots=20,
                mcs=(10, 15, 20, 25, 27, 27, 27),
            ),
            Curve(
                case_id=7720,
                beamforming="Estimated BF",
                srs_update_slots=20,
                mcs=(6, 14, 19, 25, 27, 27, 27),
            ),
            Curve(
                case_id=7727,
                beamforming="Known BF",
                srs_update_slots=1,
                mcs=(10, 15, 20, 25, 27, 27, 27),
            ),
            Curve(
                case_id=7728,
                beamforming="Estimated BF",
                srs_update_slots=1,
                mcs=(6, 14, 19, 25, 27, 27, 27),
            ),
        ),
    ),
    Figure(
        channel="PUSCH",
        mimo="MU-MIMO: 8 UEs x 1 layer/UE",
        slug="pusch_mu_8ue_1layer",
        curves=(
            Curve(
                case_id=7735,
                beamforming="Known BF",
                srs_update_slots=20,
                mcs=(6, 12, 18, 24, 27, 27, 27),
            ),
            Curve(
                case_id=7736,
                beamforming="Estimated BF",
                srs_update_slots=20,
                mcs=(3, 10, 17, 23, 27, 27, 27),
            ),
            Curve(
                case_id=7743,
                beamforming="Known BF",
                srs_update_slots=1,
                mcs=(6, 12, 18, 24, 27, 27, 27),
            ),
            Curve(
                case_id=7744,
                beamforming="Estimated BF",
                srs_update_slots=1,
                mcs=(3, 10, 17, 24, 27, 27, 27),
            ),
        ),
    ),
)


STYLES = (
    ("#0072B2", "", "circle"),
    ("#D55E00", "", "square"),
    ("#009E73", "10 6", "triangle"),
    ("#CC79A7", "10 6", "diamond"),
)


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
    points = f"{x:.2f},{y - 6:.2f} {x - 6:.2f},{y:.2f} {x:.2f},{y + 6:.2f} {x + 6:.2f},{y:.2f}"
    return f'<polygon points="{points}" {common}/>'


def _write_figure(path: Path, figure: Figure) -> None:
    width, height = 920, 610
    left, right, top, bottom = 82, 34, 96, 125
    plot_width = width - left - right
    plot_height = height - top - bottom

    def x_position(snr: int) -> float:
        marker_inset = 6
        return (
            left
            + marker_inset
            + (plot_width - 2 * marker_inset)
            * (snr - SNR_DB[0])
            / (SNR_DB[-1] - SNR_DB[0])
        )

    def y_position(mcs: int) -> float:
        return top + plot_height * (28 - mcs) / 28

    title = f"{figure.channel} — {figure.mimo}"
    description = (
        "Four MCS-table-2 curves compare known-channel and SRS-estimated "
        "beamforming with SRS updates every one and twenty slots."
    )
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title description">',
        f'<title id="title">{html.escape(title)} MCS versus SNR</title>',
        f'<desc id="description">{html.escape(description)}</desc>',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        _text(width / 2, 34, title, text_anchor="middle", class_="title"),
        _text(
            width / 2,
            59,
            "Highest MCS-table-2 index with strict per-UE TBER < 0.3",
            text_anchor="middle",
            class_="subtitle",
        ),
        "<style>.title{font:500 23px Arial,Helvetica,sans-serif;fill:#202124}.subtitle{font:400 14px Arial,Helvetica,sans-serif;fill:#5f6368}.axis{font:400 13px Arial,Helvetica,sans-serif;fill:#202124}.legend{font:400 13px Arial,Helvetica,sans-serif;fill:#202124}.grid{stroke:#e0e0e0;stroke-width:1}.frame{fill:none;stroke:#9aa0a6;stroke-width:1}</style>",
    ]
    for snr in SNR_DB:
        x = x_position(snr)
        parts.append(
            f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{top + plot_height}" class="grid"/>'
        )
        parts.append(
            _text(
                x, top + plot_height + 25, str(snr), text_anchor="middle", class_="axis"
            )
        )
    for mcs in range(0, 29, 4):
        y = y_position(mcs)
        parts.append(
            f'<line x1="{left}" y1="{y:.2f}" x2="{left + plot_width}" y2="{y:.2f}" class="grid"/>'
        )
        parts.append(
            _text(left - 12, y + 4, str(mcs), text_anchor="end", class_="axis")
        )
    parts.append(
        f'<line x1="{left}" y1="{y_position(27):.2f}" x2="{left + plot_width}" y2="{y_position(27):.2f}" stroke="#9aa0a6" stroke-width="1" stroke-dasharray="3 5"/>'
    )
    parts.append(_text(left + 8, y_position(27) - 7, "MCS ceiling 27", class_="axis"))
    parts.append(
        f'<rect x="{left}" y="{top}" width="{plot_width}" height="{plot_height}" class="frame"/>'
    )

    for curve, (color, dash, marker) in zip(figure.curves, STYLES, strict=True):
        points = " ".join(
            f"{x_position(snr):.2f},{y_position(mcs):.2f}"
            for snr, mcs in zip(SNR_DB, curve.mcs, strict=True)
        )
        dash_attribute = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(
            f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3"{dash_attribute} stroke-linecap="round" stroke-linejoin="round"/>'
        )
        for snr, mcs in zip(SNR_DB, curve.mcs, strict=True):
            parts.append(
                _marker(shape=marker, x=x_position(snr), y=y_position(mcs), color=color)
            )

    legend_positions = ((145, 564), (515, 564), (145, 590), (515, 590))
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
                f"TC{curve.case_id}: {curve.beamforming}, SRS {curve.srs_update_slots}",
                class_="legend",
            )
        )

    parts.extend(
        (
            _text(
                width / 2,
                top + plot_height + 52,
                "SNR (dB)",
                text_anchor="middle",
                class_="subtitle",
            ),
            f'<text x="24" y="{top + plot_height / 2}" text-anchor="middle" class="subtitle" transform="rotate(-90 24 {top + plot_height / 2})">Selected MCS index</text>',
            "</svg>",
        )
    )
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for figure in FIGURES:
        output = args.output_dir / f"group2_{figure.slug}_mcs_vs_snr.svg"
        _write_figure(output, figure)
        print(output)


if __name__ == "__main__":
    main()

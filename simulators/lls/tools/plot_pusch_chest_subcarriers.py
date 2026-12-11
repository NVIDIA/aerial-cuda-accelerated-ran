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

"""Plot one-slot Mode-10 PUSCH channel-estimation error by subcarrier."""

from __future__ import annotations

import argparse
import csv
import html
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from aerial_lls.channel import tdl_frame_start_batch, tdl_frequency_response_for_slot
from aerial_lls.pusch import PuschPerformancePlan, performance_case_config
from aerial_lls.runtime import ExecutionPolicy

CASES = (7912, 7913, 7914)


@dataclass(frozen=True)
class Curve:
    case_id: int
    profile: str
    dmrs_symbol: int
    subcarriers: np.ndarray
    nmse_db: np.ndarray
    global_nmse_db: float


def _run_case(case_id: int, *, snr_db: float, device: str) -> Curve:
    # These Mode-10 cases have an authored SNR of 0 dB, so the offset is the
    # requested absolute SNR. Keep the assertion to prevent silent misuse if
    # the catalog changes.
    base = performance_case_config(case_id, frame_count=1)
    offset_db = float(snr_db) - float(base.channel.snr_db)
    config = performance_case_config(case_id, frame_count=1, snr_offset_db=offset_db)
    if not math.isclose(float(config.channel.snr_db), float(snr_db)):
        raise RuntimeError(f"TC{case_id} did not resolve to {snr_db:g} dB")

    policy = ExecutionPolicy(
        device=device,
        fidelity="exact",
        precision="fp64",
        noise_backend="threefry",
        optimization_backend="original",
    )
    plan = PuschPerformancePlan(config, policy, slot_count=1)
    result = plan.run(None)
    if not isinstance(plan._matrix, torch.Tensor):
        raise RuntimeError(f"TC{case_id} did not retain a TDL matrix")

    dmrs_symbol = int(config.dmrs.symbols[0])
    estimate = result.slots[0].receiver.channel_estimates[0].estimate
    genie = tdl_frequency_response_for_slot(
        plan._matrix,
        config.channel,
        config.carrier,
        slot_index=0,
        matrix_start_batch=tdl_frame_start_batch(config.channel, 0),
    )[..., dmrs_symbol - 1]
    genie = genie[:, : config.allocation.layers]
    if config.normalize_power_over_layers:
        genie = genie / config.allocation.layers**0.5

    first = 12 * (config.allocation.start_prb_one_based - 1)
    count = 12 * config.allocation.rb_size
    estimate = estimate[..., first : first + count]
    genie = genie[..., first : first + count]
    error_power = torch.sum(torch.abs(estimate - genie) ** 2, dim=(0, 1))
    reference_power = torch.sum(torch.abs(genie) ** 2, dim=(0, 1))
    tiny = torch.finfo(reference_power.dtype).tiny
    pointwise = 10 * torch.log10(error_power / reference_power.clamp(min=tiny))
    global_nmse = 10 * torch.log10(
        error_power.sum() / reference_power.sum().clamp(min=tiny)
    )

    curve = Curve(
        case_id=case_id,
        profile=str(config.channel.profile),
        dmrs_symbol=dmrs_symbol,
        subcarriers=np.arange(count, dtype=np.int64),
        nmse_db=pointwise.detach().cpu().numpy(),
        global_nmse_db=float(global_nmse.detach().cpu()),
    )
    plan.close()
    return curve


def _write_csv(path: Path, curves: tuple[Curve, ...], snr_db: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "case_id",
                "channel_profile",
                "snr_db",
                "dmrs_symbol_one_based",
                "allocated_subcarrier",
                "pointwise_nmse_db",
            )
        )
        for curve in curves:
            writer.writerows(
                (
                    curve.case_id,
                    curve.profile,
                    f"{snr_db:.6f}",
                    curve.dmrs_symbol,
                    int(subcarrier),
                    f"{error:.9f}",
                )
                for subcarrier, error in zip(
                    curve.subcarriers, curve.nmse_db, strict=True
                )
            )


def _svg_text(x: float, y: float, value: str, **attributes: object) -> str:
    extras = " ".join(
        f'{key.rstrip("_").replace("_", "-")}="{item}"'
        for key, item in attributes.items()
    )
    return f'<text x="{x:.1f}" y="{y:.1f}" {extras}>{html.escape(value)}</text>'


def _write_svg(path: Path, curves: tuple[Curve, ...], snr_db: float) -> None:
    width, height = 1400, 1050
    left, right, top, bottom = 125, 45, 105, 80
    gap = 48
    panel_height = (height - top - bottom - 2 * gap) / 3
    plot_width = width - left - right
    finite = np.concatenate(
        [curve.nmse_db[np.isfinite(curve.nmse_db)] for curve in curves]
    )
    y_min = 5 * math.floor(float(finite.min()) / 5)
    y_max = 5 * math.ceil(float(finite.max()) / 5)
    if y_max <= y_min:
        y_max = y_min + 5
    x_max = max(int(curve.subcarriers[-1]) for curve in curves)
    x_ticks = np.linspace(0, x_max, 7, dtype=np.int64)
    y_ticks = np.linspace(y_min, y_max, 7)
    colors = ("#2563eb", "#d97706", "#059669")

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        "<style>text{font-family:Inter,Arial,sans-serif;fill:#172033}.title{font-size:26px;font-weight:700}.subtitle{font-size:16px;fill:#4b5563}.axis{font-size:13px;fill:#4b5563}.panel{font-size:17px;font-weight:650}.grid{stroke:#d9dee8;stroke-width:1}.border{stroke:#7d8798;stroke-width:1;fill:none}</style>",
        _svg_text(
            width / 2,
            38,
            "PUSCH channel-estimation error over subcarriers",
            text_anchor="middle",
            class_="title",
        ),
        _svg_text(
            width / 2,
            68,
            f"One slot, first DMRS symbol, exact FP64/Threefry, SNR = {snr_db:g} dB",
            text_anchor="middle",
            class_="subtitle",
        ),
    ]
    for panel, (curve, color) in enumerate(zip(curves, colors, strict=True)):
        y0 = top + panel * (panel_height + gap)
        for tick in y_ticks:
            y = y0 + panel_height * (y_max - tick) / (y_max - y_min)
            parts.append(
                f'<line x1="{left}" y1="{y:.2f}" x2="{left + plot_width}" y2="{y:.2f}" class="grid"/>'
            )
            parts.append(
                _svg_text(
                    left - 12, y + 4, f"{tick:.0f}", text_anchor="end", class_="axis"
                )
            )
        for tick in x_ticks:
            x = left + plot_width * tick / x_max
            parts.append(
                f'<line x1="{x:.2f}" y1="{y0}" x2="{x:.2f}" y2="{y0 + panel_height}" class="grid"/>'
            )
            parts.append(
                _svg_text(
                    x,
                    y0 + panel_height + 22,
                    str(int(tick)),
                    text_anchor="middle",
                    class_="axis",
                )
            )
        points = []
        for subcarrier, error in zip(curve.subcarriers, curve.nmse_db, strict=True):
            x = left + plot_width * float(subcarrier) / x_max
            y = y0 + panel_height * (y_max - float(error)) / (y_max - y_min)
            points.append(f"{x:.2f},{y:.2f}")
        parts.extend(
            (
                f'<rect x="{left}" y="{y0}" width="{plot_width}" height="{panel_height}" class="border"/>',
                f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="1.35" stroke-linejoin="round"/>',
                _svg_text(
                    left + 12,
                    y0 + 25,
                    f"TC{curve.case_id} — {curve.profile} — first-DMRS aggregate NMSE {curve.global_nmse_db:.2f} dB",
                    class_="panel",
                ),
            )
        )
    parts.extend(
        (
            _svg_text(
                width / 2,
                height - 24,
                "Allocated subcarrier index",
                text_anchor="middle",
                class_="subtitle",
            ),
            f'<text x="28" y="{height / 2}" text-anchor="middle" class="subtitle" transform="rotate(-90 28 {height / 2})">Pointwise NMSE (dB)</text>',
            "</svg>",
        )
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snr-db", type=float, default=30.0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    curves = tuple(
        _run_case(case_id, snr_db=args.snr_db, device=args.device) for case_id in CASES
    )
    _write_csv(args.output.with_suffix(".csv"), curves, args.snr_db)
    _write_svg(args.output.with_suffix(".svg"), curves, args.snr_db)
    for curve in curves:
        print(
            f"TC{curve.case_id} {curve.profile}: first DMRS symbol "
            f"{curve.dmrs_symbol}, aggregate NMSE = {curve.global_nmse_db:.3f} dB, "
            f"pointwise range = [{curve.nmse_db.min():.3f}, "
            f"{curve.nmse_db.max():.3f}] dB"
        )
    print(args.output.with_suffix(".svg"))
    print(args.output.with_suffix(".csv"))


if __name__ == "__main__":
    main()

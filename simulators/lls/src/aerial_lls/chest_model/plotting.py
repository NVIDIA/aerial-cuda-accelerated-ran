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

"""Render the same canonical table schema for SRS, DMRS and CSI-RS."""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from .config import canonical
from .results import validate_result


def _panel_coordinate(coordinate):
    return {
        k: v
        for k, v in coordinate.items()
        if k not in ("estimator", "symbols", "precoder", "srs_received_snr_db")
    }


def _draw_curve(axis, table):
    coordinate = table["coordinates"]
    estimator = coordinate["estimator"]
    label = estimator.upper()
    if coordinate["family"] == "dmrs":
        label += " · symbols " + ",".join(map(str, coordinate["symbols"]))
    points = sorted(table["points"], key=lambda p: p["input_snr_db"])
    values = [p["statistics"]["aggregate_nmse_db"] for p in points]
    (line,) = axis.plot(
        [p["input_snr_db"] for p in points],
        [v if v is not None else math.nan for v in values],
        marker="o",
        markersize=3,
        label=label,
    )
    intervals = [
        p["statistics"]["aggregate_uncertainty"]["bootstrap_ci_95_db"] for p in points
    ]
    axis.fill_between(
        [p["input_snr_db"] for p in points],
        [v[0] if v is not None and v[0] is not None else math.nan for v in intervals],
        [v[1] if v is not None and v[1] is not None else math.nan for v in intervals],
        color=line.get_color(),
        alpha=0.12,
    )
    zero = [
        str(p["input_snr_db"])
        for p in points
        if p["statistics"]["status"] == "zero_error"
    ]
    if zero:
        axis.text(
            0.02,
            0.02 + 0.055 * (len(axis.lines) - 1),
            f"{label}: exact zero error at {', '.join(zero)} dB",
            transform=axis.transAxes,
            fontsize=7,
            color=line.get_color(),
        )


def _render_results(
    result: dict[str, Any], output_dir: Path | str, *, overwrite=False, summary=False
) -> tuple[Path, Path]:
    """Plot stored measurements and drop-bootstrap bands; never simulate.

    Exact zero remains undefined in dB and receives a textual annotation.
    ``summary=True`` explicitly permits the compact, validated assembly view.
    """
    import matplotlib

    from .artifacts import preflight_output

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    validate_result(result, summary=summary)
    directory = preflight_output(
        output_dir, ("nmse.png", "nmse.svg"), overwrite=overwrite
    )
    panels = defaultdict(list)
    for table in result["tables"]:
        panels[canonical(_panel_coordinate(table["coordinates"]))].append(table)
    columns = min(3, len(panels))
    rows = math.ceil(len(panels) / columns)
    figure, axes = plt.subplots(
        rows, columns, figsize=(6 * columns, 4 * rows), squeeze=False
    )
    try:
        for axis, tables in zip(axes.flat, panels.values()):
            for table in tables:
                _draw_curve(axis, table)
            coordinate = _panel_coordinate(tables[0]["coordinates"])
            title = coordinate.pop("family").upper()
            axis.set_title(
                title + " · " + ", ".join(f"{k}={v}" for k, v in coordinate.items()),
                fontsize=9,
            )
            reference = result["manifest"]["snr_reference"]
            axis.set(
                xlabel=f"{reference.capitalize()} pilot Es/N0 (dB)",
                ylabel="Channel NMSE (dB)",
            )
            axis.grid(True, alpha=0.25)
            axis.legend(fontsize=7)
        for axis in list(axes.flat)[len(panels) :]:
            axis.set_visible(False)
        figure.suptitle(
            f"Channel estimation · {result['manifest']['drops']} independent drops · 95% drop-bootstrap intervals",
            fontsize=11,
        )
        figure.tight_layout(rect=(0, 0, 1, 1 - 0.025 / max(1, rows)))
        paths = (directory / "nmse.png", directory / "nmse.svg")
        figure.savefig(paths[0], dpi=160)
        figure.savefig(paths[1])
    finally:
        plt.close(figure)
    return paths


def plot_results(
    result: dict[str, Any], output_dir: Path | str, *, overwrite=False, summary=False
) -> tuple[Path, Path]:
    """Reserve output ownership and render only validated saved measurements."""
    from .artifacts import publication_reservation

    validate_result(result, summary=summary)
    with publication_reservation(
        output_dir, ("nmse.png", "nmse.svg"), overwrite=overwrite
    ) as directory:
        return _render_results(result, directory, overwrite=overwrite, summary=summary)

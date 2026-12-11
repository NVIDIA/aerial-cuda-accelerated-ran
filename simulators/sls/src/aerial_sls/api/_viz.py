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

"""Geometry and channel visualization helpers for the public API."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import torch
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from ..geometry.antenna import BS_BORESIGHTS_DEG

if TYPE_CHECKING:
    from .scene import Scene

__all__ = [
    "plot_channel",
    "plot_channel_distribution",
    "plot_layout",
    "plot_ues_colored",
    "plot_ues_geometry",
]

# 21-color palette (one per cell for a tier-1 layout with 21 cells)
_PALETTE = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
    "#aec7e8",
    "#ffbb78",
    "#98df8a",
    "#ff9896",
    "#c5b0d5",
    "#c49c94",
    "#f7b6d2",
    "#c7c7c7",
    "#dbdb8d",
    "#9edae5",
    "#393b79",
]

_BS_HEIGHT = 25.0  # metres, TR 38.901 UMa


def _geometry_samples(values: torch.Tensor, name: str) -> torch.Tensor:
    if (
        not isinstance(values, torch.Tensor)
        or values.ndim != 1
        or values.numel() == 0
        or values.is_complex()
        or values.dtype == torch.bool
        or not torch.isfinite(values).all()
    ):
        raise ValueError(f"{name} must be a nonempty 1-D real finite tensor")
    return values.detach().to(device="cpu", dtype=torch.float64)


def _distribution_axis(ax: Axes | None) -> Axes:
    if ax is None:
        return plt.subplots(figsize=(6, 4), layout="constrained")[1]
    if not isinstance(ax, Axes):
        raise TypeError("ax must be a matplotlib Axes")
    return ax


def plot_channel_distribution(
    values: torch.Tensor,
    *,
    metric: Literal["SNR", "SINR"],
    kind: Literal["cdf", "hist"],
    ax: Axes | None = None,
    label: str | None = None,
    bins: int | str | Sequence[float] = 20,
) -> Axes:
    """Plot one initial channel-geometry metric with shared distribution styling.

    Args:
        values: Real, finite tensor shaped ``(num_ues,)`` in dB, one observation
            per UE, on CPU or CUDA. Inputs are detached without modification.
        metric: ``"SNR"`` or ``"SINR"``, identifying the stored metric and labels.
        kind: ``"cdf"`` for an empirical CDF or ``"hist"`` for UE counts per bin.
        ax: Existing matplotlib Axes, or None to create one plot.
        label: Legend label with the UE count appended; defaults to "Channel drop".
        bins: Histogram bin count, bin edges in dB, or a NumPy binning strategy
            such as "auto"; defaults to 20 and is unused for CDFs.

    Returns:
        Matplotlib Axes with the selected distribution. Existing curves or
        histogram bars are retained. CDFs give every UE equal weight, including
        ties; histograms count each UE in its containing bin.

    Raises:
        TypeError: ax is not a matplotlib Axes or histogram bins have an invalid type.
        ValueError: Metric, kind, sample tensor or histogram bins are invalid.
    """
    if metric not in {"SNR", "SINR"} or kind not in {"cdf", "hist"}:
        raise ValueError("metric must be SNR or SINR and kind must be cdf or hist")
    sample = _geometry_samples(values, f"geometry_{metric.lower()}")
    axis = _distribution_axis(ax)
    curve_label = f"{label if label is not None else 'Channel drop'} (n={sample.numel()})"
    if kind == "cdf":
        xs, counts = sample.sort().values.unique_consecutive(return_counts=True)
        ys = counts.cumsum(0).to(torch.float64) / sample.numel()
        axis.step(
            [float(xs[0]), *xs.tolist()],
            [0.0, *ys.tolist()],
            where="post",
            label=curve_label,
        )
        axis.set_ylim(0.0, 1.02)
    else:
        axis.hist(sample.numpy(), bins=bins, label=curve_label)
    axis.set(
        xlabel=f"Geometry {metric} [dB]",
        ylabel="Cumulative fraction" if kind == "cdf" else "UE count",
        title=f"Initial geometry {metric}",
    )
    axis.grid(True, alpha=0.3)
    axis.legend()
    return axis


def _bs_markers(ax: Axes, bs_pos: torch.Tensor) -> None:
    """Draw black triangle markers at each BS site."""
    x = bs_pos[:, 0].numpy()
    y = bs_pos[:, 1].numpy()
    ax.scatter(x, y, marker="^", c="black", s=60, zorder=5, label="_bs_markers")


def plot_layout(scene: Scene, *, ax: Axes | None = None) -> Axes:
    """Draw the hexagonal BS layout with sector wedges.

    Args:
        scene: Scene to draw.
        ax: Optional existing matplotlib `Axes`. A new figure is created when
            `None`.

    Returns:
        The matplotlib axes containing the layout.
    """
    if ax is None:
        _, ax = plt.subplots()

    isd = scene.isd
    bs_pos = scene.bs_positions  # (numSites, 3)

    # ISD reference circle (dashed gray)
    circle = plt.Circle((0, 0), isd, color="gray", fill=False, linestyle="--", linewidth=1)
    ax.add_patch(circle)

    num_cells = scene.num_cells
    num_sites = scene.num_sites
    palette = (_PALETTE * math.ceil(num_cells / len(_PALETTE)))[:num_cells]

    # Sector wedges: azimuth is counter-clockwise from east.
    wedge_angle = 120.0  # degrees

    legend_patches: list[mpatches.Patch] = []
    for site_i in range(num_sites):
        cx = float(bs_pos[site_i, 0])
        cy = float(bs_pos[site_i, 1])
        for sector_i, bore in enumerate(BS_BORESIGHTS_DEG):
            cell_idx = sector_i * num_sites + site_i
            color = palette[cell_idx]
            theta1 = bore - wedge_angle / 2
            theta2 = bore + wedge_angle / 2
            wedge = mpatches.Wedge(
                (cx, cy),
                r=isd * 0.48,
                theta1=theta1,
                theta2=theta2,
                alpha=0.25,
                color=color,
                linewidth=0,
            )
            ax.add_patch(wedge)
            if cell_idx < min(num_cells, 7):
                legend_patches.append(
                    mpatches.Patch(color=color, label=f"Cell {cell_idx}", alpha=0.6)
                )

    _bs_markers(ax, bs_pos)

    if legend_patches:
        ax.legend(handles=legend_patches, loc="upper right", fontsize=7)

    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(f"BS Layout — {num_sites} sites, {num_cells} cells, ISD={isd} m")

    margin = isd * 1.2
    ax.set_xlim(-margin, margin)
    ax.set_ylim(-margin, margin)

    return ax


def plot_ues_geometry(
    scene: Scene, *, orientations: bool = False, legend: bool = False, ax: Axes | None = None
) -> Axes:
    """Scatter UE positions colored by cell, optionally with serving-link arrows.

    Args:
        scene: Scene whose UEs have already been dropped.
        orientations: Draw quiver arrows showing the serving-link azimuth.
        legend: Add a legend mapping colors to sites and sectors.
        ax: Optional existing matplotlib `Axes`.

    Returns:
        The matplotlib axes containing the UE geometry.
    """
    ue_placement = scene._require_ues()

    if ax is None:
        _, ax = plt.subplots(dpi=200)

    num_cells = scene.num_cells
    num_ues_cell = scene.num_ues_cell
    palette = (_PALETTE * math.ceil(num_cells / len(_PALETTE)))[:num_cells]

    # ue_position: (numUEsCell, numCells) complex
    ue_pos = ue_placement.ue_position  # (numUEsCell, numCells)
    for cell_i in range(num_cells):
        col_pos = ue_pos[:, cell_i]  # (numUEsCell,) complex
        x = col_pos.real.numpy()
        y = col_pos.imag.numpy()
        site_i = cell_i % scene.num_sites
        sector_i = cell_i // scene.num_sites
        lbl = f"Site {site_i} · Sec {sector_i}" if legend else None
        ax.scatter(x, y, c=palette[cell_i], s=12, alpha=0.7, zorder=3, label=lbl)

    if legend:
        ax.legend(
            fontsize=7,
            markerscale=1.5,
            title="Site · Sector",
            title_fontsize=7,
            loc="upper left",
            bbox_to_anchor=(1.01, 1),
            borderaxespad=0,
        )

    if orientations:
        # azimuth: (numCells, numUEs) — row=cell, col=ue
        # Draw per-cell serving-cell azimuth arrows for each cell's UEs.
        for cell_i in range(num_cells):
            col_pos = ue_pos[:, cell_i]  # (numUEsCell,)
            x = col_pos.real.numpy()
            y = col_pos.imag.numpy()
            sector_i = cell_i // scene.num_sites
            # azim[cell_i, :] has shape (numUEs,) = (numUEsCell * numCells,)
            # but we want just this cell's UEs — index range
            start = cell_i * num_ues_cell
            end = start + num_ues_cell
            relative_az = ue_placement.azimuth[cell_i, start:end]
            az = relative_az + math.radians(BS_BORESIGHTS_DEG[sector_i])
            dx = torch.cos(az).numpy()
            dy = torch.sin(az).numpy()
            arrow_scale = scene.isd * 0.08
            ax.quiver(
                x,
                y,
                dx,
                dy,
                scale=1.0 / arrow_scale,
                scale_units="xy",
                color=palette[cell_i],
                alpha=0.5,
                width=0.002,
            )

    _bs_markers(ax, scene.bs_positions)

    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(f"UE Positions — {num_ues_cell} UEs/cell, {num_cells} cells")

    return ax


def plot_ues_colored(
    scene: Scene,
    values: torch.Tensor,
    *,
    color_by: str,
    cmap: str = "viridis",
    ax: Axes | None = None,
) -> Axes:
    """Scatter all UEs colored by a continuous ``values`` tensor.

    Args:
        scene: Scene whose UEs have already been dropped.
        values: One-dimensional `(numUEs,)` tensor providing the color values.
        color_by: Label for the colorbar.
        cmap: Matplotlib colormap name.
        ax: Optional existing matplotlib `Axes`.

    Returns:
        The matplotlib axes containing the colored UEs.
    """
    ue_placement = scene._require_ues()

    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()

    # ue_position: (numUEsCell, numCells) — flatten column-major to get (numUEs,)
    ue_pos = ue_placement.ue_position.transpose(0, 1).reshape(-1)  # (numUEs,)
    x = ue_pos.real.numpy()
    y = ue_pos.imag.numpy()
    v = values.detach().cpu().float().numpy()

    sc = ax.scatter(x, y, c=v, cmap=cmap, s=12, zorder=3)
    assert fig is not None
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label(color_by)

    _bs_markers(ax, scene.bs_positions)

    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(f"UE {color_by} — {scene.num_cells} cells")

    return ax


def plot_channel(
    h_ue: torch.Tensor, serving_cell: int, *, ue_id: int, title: str | None = None
) -> Figure:
    """Three-panel plot of one UE's channel: freq response, PDP, spatial covariance.

    Args:
        h_ue: One UE's CFR with shape `(numCells, n_freq, Rx, Tx)`.
        serving_cell: Cell index to plot.
        ue_id: UE index, for labelling only.
        title: Optional figure title.

    Returns:
        The three-panel matplotlib figure.
    """
    # One device transfer; every reduction below is then a cheap CPU view.
    h = h_ue[serving_cell].cpu()  # (n_freq, Rx, Tx)

    freq_power = h.abs().pow(2).mean(dim=(-1, -2)).float().numpy()
    pdp = torch.fft.ifft(h, dim=0).abs().pow(2).mean(dim=(-1, -2)).float().numpy()
    pdp = pdp[: len(pdp) // 4]
    h_mat = h.reshape(h.shape[0], -1)
    R = (h_mat.T.conj() @ h_mat / h_mat.shape[0]).abs().float().numpy()

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13, 3.5))
    ax1.plot(freq_power, lw=1.0)
    ax1.set_xlabel("Subcarrier")
    ax1.set_ylabel("|H|²")
    ax1.set_title(f"UE {ue_id} cell {serving_cell}: freq")

    ax2.stem(pdp, markerfmt="C0.", linefmt="C0-", basefmt="k-")
    ax2.set_xlabel("Delay tap")
    ax2.set_title("PDP")

    im = ax3.imshow(R, aspect="auto", cmap="viridis")
    fig.colorbar(im, ax=ax3)
    ax3.set_title("Spatial cov |R|")
    if title:
        fig.suptitle(title, fontsize=10)
    plt.tight_layout()
    return fig

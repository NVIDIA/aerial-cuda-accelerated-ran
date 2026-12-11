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

"""KPI post-processing and plots.

:func:`basic_stats` computes the main figures of merit for one link:

* per-UE and per-cell throughput over the full wall-clock run,
* per-cell rate inside slots allocated to the direction,
* mean number of scheduled MU-MIMO layers per scheduled allocation.

Percentiles use the ``prctile`` convention (sample positions
``100*(i-0.5)/N`` with end-clamping) rather than torch's default ``quantile``
interpolation.

The stats are pure-``torch``; the plotting helpers use matplotlib.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import torch
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.transforms import Bbox

from .shared._transmission_state import _decode_transmission_state
from .shared.math import interp1_linear

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from .results import LinkResults, SchedulerStats, SimResults

__all__ = [
    "BasicStats",
    "Percentiles",
    "basic_stats",
    "format_basic_stats",
    "plot_scheduled_layers_hist",
    "plot_throughput_cdf",
    "plot_topology",
    "print_basic_stats",
    "summary_figure",
]

# Matplotlib subplot arrays and explicit sequences both hold multiple axes.
type PlotAxes = Sequence[Axes] | NDArray[np.object_]

_MBPS = 1.0e6
_GBPS = 1.0e9
_KBIT = 1.0e3
_MBIT = 1.0e6


def _tight_layout(ax: Axes) -> None:
    """Apply layout to axes attached to a full matplotlib figure."""
    figure = ax.figure
    assert isinstance(figure, Figure), "tight_layout requires axes attached to a Figure"
    figure.tight_layout()


@dataclass(frozen=True)
class _SchedulerGridBlock:
    """One scheduled spatial layer spanning one or more adjacent allocations."""

    ue: int
    transport_block: int
    transport_layer: int
    allocation: float
    allocation_count: float
    spatial_position: int
    rank: int
    process_id: int
    is_retransmission: bool
    mcs: int
    tbs: float

    @property
    def join_key(self) -> tuple[int, int, int, int, int, int, bool, int, float]:
        """Fields that must remain identical across a visual merge."""
        return (
            self.ue,
            self.transport_block,
            self.transport_layer,
            self.spatial_position,
            self.rank,
            self.process_id,
            self.is_retransmission,
            self.mcs,
            self.tbs,
        )


def _scheduler_ue_color(ue: int) -> tuple[float, float, float, float]:
    """Return the deterministic color shared by scheduler visualizations."""
    return plt.get_cmap("tab20")(ue % 20)


@dataclass(frozen=True)
class _SchedulerQueueEntry:
    """One UE in the stored post-HARQ candidate order."""

    position: int
    ue: int
    priority: float
    buffer_bits: float
    transmission_state: int | None


@dataclass(frozen=True)
class Percentiles:
    """5th / 50th / 95th percentile and mean of a distribution (already scaled)."""

    p5: float
    p50: float
    p95: float
    mean: float

    def as_tuple(self) -> tuple[float, float, float, float]:
        """Return ``(p5, p50, p95, mean)``."""
        return (self.p5, self.p50, self.p95, self.mean)

    def __repr__(self) -> str:
        """Compact one-line representation with three decimal places."""
        return (
            f"Percentiles(p5={self.p5:.3f}, p50={self.p50:.3f},"
            f" p95={self.p95:.3f}, mean={self.mean:.3f})"
        )


@dataclass(frozen=True)
class BasicStats:
    """Wall-clock throughput, active-slot rate, and scheduling statistics."""

    ue_throughput_mbps: Percentiles
    cell_throughput_gbps: Percentiles
    cell_slot_rate_gbps: Percentiles
    mean_scheduled_layers: float
    mean_scheduled_ues_per_cell: float

    def __repr__(self) -> str:
        """Multi-line pretty-print matching :func:`format_basic_stats`."""
        return format_basic_stats(self)


def _prctile(values: torch.Tensor, percents: torch.Tensor) -> torch.Tensor:
    """``prctile`` for a flat sample (positions ``100*(i-0.5)/N``, clamped)."""
    xs = values.reshape(-1).sort().values
    n = xs.numel()
    q = percents.to(xs.dtype)
    if n == 1:
        return xs.expand_as(q).clone()
    pos = 100.0 * (torch.arange(1, n + 1, dtype=xs.dtype, device=xs.device) - 0.5) / n
    # Clamp to the extreme samples outside [pos[0], pos[-1]] (no extrapolation),
    # so clamp the query rather than relying on interp1_linear.
    return interp1_linear(pos, xs, q.clamp(min=pos[0], max=pos[-1]))


def _percentiles(values: torch.Tensor, scale: float) -> Percentiles:
    """Scale ``values`` by ``1/scale`` then summarize as :class:`Percentiles`."""
    scaled = values.reshape(-1) / scale
    if not scaled.numel():
        raise ValueError("cannot summarize an empty metric")
    p = _prctile(scaled, torch.tensor([5.0, 50.0, 95.0], dtype=scaled.dtype, device=scaled.device))
    return Percentiles(p5=float(p[0]), p50=float(p[1]), p95=float(p[2]), mean=float(scaled.mean()))


def basic_stats(results: SimResults | LinkResults, *, since_slot: int = 1) -> BasicStats:
    """Compute the basic UE/cell throughput + MU-MIMO layer statistics.

    Args:
        results: a finished :class:`~aerial_sls.sim.SimResults`.
        since_slot: One-based first slot counted in the scheduling statistics;
            sliced as ``since_slot - 1``. The default includes every simulated slot.

    Returns:
        The wall-clock throughput, active-slot rate, and scheduling statistics.
    """
    if results.num_active_slots == 0:
        raise ValueError(
            f"cannot compute KPIs for {results.direction!r}: "
            f"the {results.num_slots}-slot run allocates no slot to that direction"
        )
    active_rates = results.cell_rate_per_active_slot()
    mean_layers = results.mean_scheduled_layers(since_slot=since_slot)
    mean_ues = results.mean_scheduled_ues_per_cell(since_slot=since_slot)
    assert active_rates is not None
    assert mean_layers is not None
    assert mean_ues is not None
    return BasicStats(
        ue_throughput_mbps=_percentiles(results.ue_throughput(), _MBPS),
        cell_throughput_gbps=_percentiles(results.cell_throughput(), _GBPS),
        cell_slot_rate_gbps=_percentiles(active_rates, _GBPS),
        mean_scheduled_layers=mean_layers,
        mean_scheduled_ues_per_cell=mean_ues,
    )


def format_basic_stats(stats: BasicStats) -> str:
    """Render :class:`BasicStats` as an aligned, human-readable block."""
    ue = stats.ue_throughput_mbps
    cell = stats.cell_throughput_gbps
    slot = stats.cell_slot_rate_gbps
    return "\n".join(
        [
            "basic KPI statistics            5th      50th      95th      mean",
            (
                f"  UE throughput   [Mbps] : {ue.p5:8.2f}  {ue.p50:8.2f}  "
                f"{ue.p95:8.2f}  {ue.mean:8.2f}"
            ),
            (
                f"  cell throughput [Gbps] : {cell.p5:8.3f}  {cell.p50:8.3f}  "
                f"{cell.p95:8.3f}  {cell.mean:8.3f}"
            ),
            (
                f"  cell active-slot rate [Gbps] : {slot.p5:8.3f}  {slot.p50:8.3f}  "
                f"{slot.p95:8.3f}  {slot.mean:8.3f}"
            ),
            f"  mean scheduled MU-MIMO layers / allocation : {stats.mean_scheduled_layers:.3f}",
            f"  mean scheduled UEs / cell / active slot : {stats.mean_scheduled_ues_per_cell:.3f}",
        ]
    )


def print_basic_stats(results: SimResults | LinkResults, *, since_slot: int = 1) -> BasicStats:
    """Compute, print, and return the :class:`BasicStats` for ``results``."""
    stats = basic_stats(results, since_slot=since_slot)
    print(format_basic_stats(stats))
    return stats


def _print_report(text: str) -> None:
    """Write a formatted report to stdout with one trailing newline."""
    print(text)


def _cdf_xy(values: torch.Tensor) -> tuple[list[float], list[float]]:
    """Sorted values and their empirical CDF ``i/N`` (as plain lists for matplotlib)."""
    xs = values.reshape(-1).double().sort().values
    n = xs.numel()
    ys = (torch.arange(1, n + 1, dtype=torch.float64, device=values.device) / n).tolist()
    return xs.tolist(), ys


def plot_throughput_cdf(results: SimResults | LinkResults, *, ax: Axes | None = None) -> Axes:
    """Empirical CDF of per-UE throughput [Mbps] (the classic SLS coverage curve)."""
    ax = ax or plt.subplots()[1]
    x, y = _cdf_xy(results.ue_throughput() / _MBPS)
    ax.plot(x, y, lw=2)
    ax.set_xlabel("UE throughput [Mbps]")
    ax.set_ylabel("CDF")
    ax.set_title("Per-UE throughput")
    ax.grid(True, alpha=0.3)
    return ax


def plot_scheduled_layers_hist(
    results: SimResults | LinkResults, *, ax: Axes | None = None, since_slot: int = 1
) -> Axes:
    """Histogram of scheduled MU-MIMO layers per (non-empty) allocation."""
    if since_slot < 1:
        raise ValueError("since_slot is one-based and must be positive")
    ax = ax or plt.subplots()[1]
    x = results.num_layers[:, :, :, since_slot - 1 :]
    vals = x[x > 0].round().long()
    if vals.numel():
        counts = torch.bincount(vals)
        layers = list(range(len(counts)))
        ax.bar(layers, counts.tolist(), width=0.8)
        ax.set_xticks([k for k in layers if counts[k] > 0])
    ax.set_xlabel("layers per scheduled allocation")
    ax.set_ylabel("count")
    ax.set_title("MU-MIMO layer usage")
    ax.grid(True, axis="y", alpha=0.3)
    return ax


def plot_topology(
    bs_position: torch.Tensor, ue_position: torch.Tensor, *, ax: Axes | None = None
) -> Axes:
    """Scatter the BS sites and the dropped UEs (colored by their cell).

    Args:
        bs_position: complex site positions ``(numSites,)`` (``x + 1j*y`` [m]).
        ue_position: complex UE positions ``(numUEsCell, numCells)`` (the
            :class:`~aerial_sls.geometry.ue.UePlacement` ``ue_position`` field).
        ax: optional axes to draw on.
    """
    ax = ax or plt.subplots(figsize=(6, 6))[1]
    num_cells = ue_position.shape[1]
    for cell in range(num_cells):
        col = ue_position[:, cell]
        ax.scatter(col.real.tolist(), col.imag.tolist(), s=10, label=f"cell {cell}")
    ax.scatter(
        bs_position.real.tolist(),
        bs_position.imag.tolist(),
        marker="^",
        s=140,
        c="black",
        zorder=3,
        label="BS site",
    )
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(f"Topology — {num_cells} cells, {ue_position.numel()} UEs")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, alpha=0.3)
    return ax


def summary_figure(results: SimResults | LinkResults, *, since_slot: int = 1) -> Figure:
    """A two-panel summary figure: UE-throughput CDF + scheduled-layer histogram."""
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 4))
    plot_throughput_cdf(results, ax=ax0)
    plot_scheduled_layers_hist(results, ax=ax1, since_slot=since_slot)
    fig.tight_layout()
    return fig


def _plot_throughput_cdf_ax(results: SimResults | LinkResults, *, ax: Axes | None = None) -> Axes:
    """Per-UE throughput CDF (private helper for :meth:`SimResults.plot_throughput_cdf`)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    tput = results.ue_throughput().float().cpu() / 1e6
    tput_s, cdf = _cdf_xy(tput)
    ax.plot(tput_s, cdf, lw=1.8)
    ax.set_xlabel("UE throughput [Mbps]")
    ax.set_ylabel("CDF")
    ax.set_title("Per-UE throughput CDF")
    ax.grid(True, alpha=0.3)
    return ax


def _plot_slot_metrics_ax(
    results: SimResults | LinkResults, *, ax: PlotAxes | None = None
) -> PlotAxes:
    """Per-slot cell throughput and MU-MIMO layers (private helper)."""
    cell_tput = results.cell_tbs.mean(dim=(0, 1)).float().cpu() / (results.slot_duration * 1e6)
    layers = results.num_layers.mean(dim=(0, 1, 2)).float().cpu()
    slots = list(range(results.num_slots))
    axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True)[1] if ax is None else ax
    axes[0].plot(slots, cell_tput.tolist(), lw=1.2)
    axes[0].set_ylabel("Cell tput [Mbps]")
    axes[0].set_title("Per-slot metrics")
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(slots, layers.tolist(), lw=1.2, color="tab:orange")
    axes[1].set_ylabel("Mean MU-MIMO layers")
    axes[1].set_xlabel("Slot")
    axes[1].grid(True, alpha=0.3)
    _tight_layout(axes[0])
    return axes


def _plot_harq_timeline_ax(
    results: SimResults | LinkResults, *, ue_ids: list[int], ax: Axes | None = None
) -> Axes:
    """Per-UE scheduling map: PRBGs scheduled per UE per slot (private helper).

    Heatmap of ``ue_sched_prbgs`` — for each selected UE, the number of PRBG
    (allocation × MU-layer) slots it won each slot. Reveals the proportional-fair
    rotation: who gets scheduled when, and how much. Empty (dark) where a UE is
    not scheduled. Falls back to a message if per-UE scheduling was not recorded.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 0.5 * len(ue_ids) + 1.5))
    if results.ue_sched_prbgs is None:
        ax.text(0.5, 0.5, "per-UE scheduling not recorded", ha="center", transform=ax.transAxes)
        return ax
    sched = results.ue_sched_prbgs[0].float().cpu()  # (numUEs, numSlots)
    data = sched[ue_ids].tolist()  # (len(ue_ids), numSlots)
    im = ax.imshow(
        data,
        aspect="auto",
        cmap="viridis",
        interpolation="nearest",
        extent=(0.5, results.num_slots + 0.5, len(ue_ids) - 0.5, -0.5),
    )
    ax.set_yticks(range(len(ue_ids)))
    ax.set_yticklabels([f"UE {u}" for u in ue_ids])
    ax.set_xlabel("Slot")
    ax.set_title("Scheduling map — PRBGs scheduled per UE per slot")
    cbar = ax.figure.colorbar(im, ax=ax)
    cbar.set_label("PRBGs scheduled")
    return ax


def _plot_scheduler_stats_ax(
    results: SimResults | LinkResults, *, ax: PlotAxes | None = None
) -> PlotAxes:
    """PF weight evolution and scheduling frequency (private helper)."""
    axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True)[1] if ax is None else ax
    if results.scheduler is None:
        axes[0].text(
            0.5, 0.5, "SchedulerStats not available", ha="center", transform=axes[0].transAxes
        )
        return axes
    pf = results.scheduler.pf_weights.float().cpu().clone()
    ues_sched = results.scheduler.ues_scheduled.float().cpu().clone()
    active_slot_mask = getattr(results, "active_slot_mask", None)
    if active_slot_mask is not None:
        inactive = ~active_slot_mask.cpu()
        pf[..., inactive] = float("nan")
        ues_sched[..., inactive] = float("nan")
    slots = list(range(results.num_slots))
    for ue_idx in range(min(pf.shape[0], 6)):
        axes[0].plot(slots, pf[ue_idx].tolist(), lw=0.9, alpha=0.7, label=f"UE {ue_idx}")
    axes[0].set_ylabel("PF weight")
    axes[0].set_title("PF weight evolution")
    axes[0].legend(fontsize=7, ncol=3)
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(slots, ues_sched.mean(0).tolist(), lw=1.2, color="tab:green")
    axes[1].set_ylabel("Active-cell fraction")
    axes[1].set_xlabel("Slot")
    axes[1].grid(True, alpha=0.3)
    _tight_layout(axes[0])
    return axes


def _require_scheduler_selection(
    results: LinkResults, slot: int, cell: int, required_fields: tuple[str, ...]
) -> SchedulerStats:
    """Validate a scheduler view's required fields and zero-based selectors."""
    scheduler = results.scheduler
    if scheduler is None or any(getattr(scheduler, field) is None for field in required_fields):
        raise ValueError("scheduler decision metadata is not available")
    if slot < 0 or slot >= results.num_slots:
        raise ValueError(f"slot {slot} is outside the {results.num_slots}-slot run")
    num_cells = results.cell_tbs.shape[1]
    if cell < 0 or cell >= num_cells:
        raise ValueError(f"cell {cell} is outside the {num_cells}-cell result")
    if results.serving_cell is None:
        raise ValueError("scheduler visualization requires serving-cell metadata")
    return scheduler


def _scheduler_grid_blocks(results: LinkResults, slot: int, cell: int) -> list[_SchedulerGridBlock]:
    """Extract completed UE placements for one cell and slot."""
    required_fields = (
        "allocation_size_rbs",
        "max_spatial_layers",
        "spatial_position",
        "process_id",
        "is_retransmission",
        "rank",
        "mcs",
        "tbs",
    )
    scheduler = _require_scheduler_selection(results, slot, cell, required_fields)

    assert results.serving_cell is not None
    assert scheduler.rank is not None
    assert scheduler.spatial_position is not None
    assert scheduler.process_id is not None
    assert scheduler.is_retransmission is not None
    assert scheduler.mcs is not None
    assert scheduler.tbs is not None
    assert scheduler.allocation_size_rbs is not None
    serving_cell = results.serving_cell[0].cpu()
    rank = scheduler.rank[..., slot].cpu()
    spatial = scheduler.spatial_position[..., slot].cpu()
    process = scheduler.process_id[..., slot].cpu()
    retransmission = scheduler.is_retransmission[..., slot].cpu()
    mcs = scheduler.mcs[..., slot].cpu()
    tbs = scheduler.tbs[..., slot].cpu()
    blocks = []
    for allocation in range(rank.shape[2]):
        allocation_rank = rank[:, :, allocation]
        total_rank = allocation_rank.sum(dim=1)
        scheduled = ((serving_cell == cell) & (total_rank > 0)).nonzero(as_tuple=True)[0]
        for ue in scheduled.tolist():
            start = allocation
            length = 1
            if scheduler.prb_start is not None:
                assert scheduler.prb_length is not None
                size = scheduler.allocation_size_rbs
                start = float(scheduler.prb_start[ue, allocation, slot]) / size
                length = float(scheduler.prb_length[ue, allocation, slot]) / size
            transport_offset = 0
            for transport_block in range(rank.shape[1]):
                transport_rank = int(allocation_rank[ue, transport_block])
                blocks.extend(
                    _SchedulerGridBlock(
                        ue=ue,
                        transport_block=transport_block,
                        transport_layer=transport_layer,
                        allocation=start,
                        allocation_count=length,
                        spatial_position=(
                            int(spatial[ue, allocation]) + transport_offset + transport_layer
                        ),
                        rank=transport_rank,
                        process_id=int(process[ue, allocation]),
                        is_retransmission=bool(retransmission[ue, allocation]),
                        mcs=int(mcs[ue, transport_block, allocation]),
                        tbs=float(tbs[ue, transport_block, allocation]),
                    )
                    for transport_layer in range(transport_rank)
                )
                transport_offset += transport_rank
    return blocks


def _join_scheduler_grid_blocks(
    blocks: list[_SchedulerGridBlock],
) -> list[_SchedulerGridBlock]:
    """Coalesce vertically adjacent blocks with identical decisions."""
    joined: list[_SchedulerGridBlock] = []
    latest: dict[tuple, int] = {}
    for block in blocks:
        previous_index = latest.get(block.join_key)
        if previous_index is not None:
            previous = joined[previous_index]
            if previous.allocation + previous.allocation_count == block.allocation:
                joined[previous_index] = _SchedulerGridBlock(
                    ue=previous.ue,
                    transport_block=previous.transport_block,
                    transport_layer=previous.transport_layer,
                    allocation=previous.allocation,
                    allocation_count=previous.allocation_count + block.allocation_count,
                    spatial_position=previous.spatial_position,
                    rank=previous.rank,
                    process_id=previous.process_id,
                    is_retransmission=previous.is_retransmission,
                    mcs=previous.mcs,
                    tbs=previous.tbs,
                )
                continue
        latest[block.join_key] = len(joined)
        joined.append(block)
    return sorted(joined, key=lambda block: (block.allocation, block.spatial_position))


def _plot_scheduler_grid_ax(
    results: LinkResults,
    slot: int,
    cell: int,
    *,
    ax: Axes | None = None,
) -> Axes:
    """Plot a completed scheduler decision on frequency and spatial axes."""
    blocks = _join_scheduler_grid_blocks(_scheduler_grid_blocks(results, slot, cell))
    allocations = results.num_layers.shape[1]
    assert results.scheduler is not None
    max_layers = results.scheduler.max_spatial_layers
    assert max_layers is not None
    if ax is None:
        _, ax = plt.subplots(figsize=(10, max(4, allocations * 0.55)))

    used_layers = max(
        (block.spatial_position + 1 for block in blocks),
        default=0,
    )
    visible_layers = min(max_layers, max(1, used_layers))
    for block in blocks:
        color = _scheduler_ue_color(block.ue)
        patch = Rectangle(
            (block.spatial_position, block.allocation),
            1,
            block.allocation_count,
            facecolor=color,
            edgecolor="0.25",
            linewidth=0.8,
            alpha=0.72,
        )
        patch.set_gid(f"scheduler-ue-{block.ue}")
        ax.add_patch(patch)
        retransmission = " · HARQ" if block.is_retransmission else ""
        ax.text(
            block.spatial_position + 0.5,
            block.allocation + block.allocation_count / 2,
            (f"UE {block.ue}{retransmission}\nR{block.rank} · MCS {block.mcs}\n{block.tbs:g} bits"),
            ha="center",
            va="center",
            fontsize=8,
            clip_on=True,
        )

    allocation_size = results.scheduler.allocation_size_rbs
    assert allocation_size is not None
    centers = [allocation + 0.5 for allocation in range(allocations)]
    labels = [
        f"RBs {allocation * allocation_size}-{(allocation + 1) * allocation_size - 1}"
        for allocation in range(allocations)
    ]
    ax.set_yticks(centers, labels)
    ax.set_ylim(allocations, 0)
    ax.set_xlim(0, visible_layers)
    ax.set_xticks(
        [layer + 0.5 for layer in range(visible_layers)],
        [str(layer) for layer in range(visible_layers)],
    )
    ax.set_xlabel("spatial layers")
    ax.set_ylabel("frequency allocation")
    ax.set_title(
        f"Scheduler frequency-space grid · slot {slot} · cell {cell} · "
        f"showing {visible_layers}/{max_layers} layers"
    )
    ax.grid(True, axis="x", linestyle="--", alpha=0.25)
    ax.set_axisbelow(True)
    _tight_layout(ax)
    return ax


def _scheduler_queue_entries(
    results: LinkResults, slot: int, cell: int
) -> list[_SchedulerQueueEntry]:
    """Read candidate inputs independently of the completed frequency allocation."""
    required_fields = ("algorithm", "queue_position", "priority", "buffer_bits")
    scheduler = _require_scheduler_selection(results, slot, cell, required_fields)
    assert results.serving_cell is not None
    serving_cell = results.serving_cell[0].cpu()
    assert scheduler.queue_position is not None
    assert scheduler.priority is not None
    assert scheduler.buffer_bits is not None
    positions = scheduler.queue_position[:, slot].cpu()
    queued = ((serving_cell == cell) & (positions >= 0)).nonzero(as_tuple=True)[0]
    states = scheduler.transmission_state
    entries = [
        _SchedulerQueueEntry(
            position=int(positions[ue]),
            ue=ue,
            priority=float(scheduler.priority[ue, slot]),
            buffer_bits=float(scheduler.buffer_bits[ue, slot]),
            transmission_state=int(states[ue, slot]) if states is not None else None,
        )
        for ue in queued.tolist()
    ]
    return sorted(entries, key=lambda entry: entry.position)


def _format_buffer_bits(bits: float, *, full_label: str = "full buffer") -> str:
    """Render a queue buffer with compact decimal units."""
    if bits == float("inf"):
        return full_label
    if abs(bits) >= _MBIT or abs(round(bits / _KBIT, 2)) >= _KBIT:
        return f"{bits / _MBIT:.2f} Mbit"
    if abs(bits) >= _KBIT or abs(float(f"{bits:g}")) >= _KBIT:
        return f"{bits / _KBIT:.2f} kbit"
    return f"{bits:g} bit"


def _format_scheduler_priorities(results: LinkResults, slot: int, cell: int) -> str:
    """Format the stored candidate order and pre-scheduling inputs."""
    entries = _scheduler_queue_entries(results, slot, cell)
    assert results.scheduler is not None
    assert results.scheduler.algorithm is not None
    algorithm = results.scheduler.algorithm.lower()
    lines = [f"scheduler candidate order · slot {slot} · cell {cell} · {algorithm}"]
    if not entries:
        return "\n".join((*lines, "  queue is empty"))
    rows = [
        ["pos", "ue", "priority", "buffer", "tx"],
        *[
            [
                str(entry.position),
                str(entry.ue),
                f"{entry.priority:#.4g}",
                _format_buffer_bits(entry.buffer_bits, full_label="full"),
                _format_available_transmissions(entry).lower(),
            ]
            for entry in entries
        ],
    ]
    widths = [max(len(row[column]) for row in rows) for column in range(4)]
    lines.append("")
    lines.extend(
        "  ".join(f"{value:>{width}}" for value, width in zip(row[:-1], widths, strict=True))
        + f"  {row[-1]}"
        for row in rows
    )
    return "\n".join(lines)


def _format_available_transmissions(entry: _SchedulerQueueEntry) -> str:
    """Describe prepared slot candidates without implying they were scheduled."""
    if entry.transmission_state is None or entry.transmission_state < 0:
        return "—"
    retries, initial = _decode_transmission_state(entry.transmission_state)
    labels = ["Initial"] if initial else []
    if retries:
        labels.append("RETX" if retries == 1 else f"{retries}× RETX")
    return " + ".join(labels) if labels else "None"


def _plot_scheduler_priorities_ax(
    results: LinkResults,
    slot: int,
    cell: int,
    *,
    ax: Axes | None = None,
) -> Axes:
    """Show one candidate-order table with pre-scheduling transmission metadata."""
    entries = _scheduler_queue_entries(results, slot, cell)
    widths = [0.12, 0.12, 0.198, 0.208, 0.252]
    if ax is None:
        inches_per_width_unit, horizontal_padding_inches = 8.2, 0.3
        figure_width = inches_per_width_unit * sum(widths) + horizontal_padding_inches
        _, ax = plt.subplots(figsize=(figure_width, max(2.2, len(entries) * 0.42 + 1.3)))
    assert results.scheduler is not None
    title = f"Scheduler candidate order · slot {slot} · cell {cell} · {results.scheduler.algorithm}"
    ax.set_title(title)
    ax.set_axis_off()
    if not entries:
        ax.text(0.5, 0.5, "queue is empty", ha="center", va="center", transform=ax.transAxes)
        return ax

    headers = ["Position", "UE", "Raw priority", "Buffer", "Transmissions"]
    rows = [
        [
            str(entry.position),
            f"UE {entry.ue}",
            f"{entry.priority:#.4g}",
            _format_buffer_bits(entry.buffer_bits),
            _format_available_transmissions(entry),
        ]
        for entry in entries
    ]
    table = ax.table(
        cellText=rows,
        colLabels=headers,
        colWidths=widths,
        cellLoc="center",
        bbox=Bbox.from_bounds(0, 0, 1, 0.9),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for (row, _), cell_artist in table.get_celld().items():
        cell_artist.set_edgecolor("0.8")
        cell_artist.set_linewidth(0.6)
        if row == 0:
            cell_artist.set_facecolor("0.95")
            cell_artist.get_text().set_fontweight("bold")
    for row, entry in enumerate(entries, start=1):
        ue_cell = table[row, 1]
        ue_cell.set_facecolor((*_scheduler_ue_color(entry.ue)[:3], 0.72))
        ue_cell.set_gid(f"scheduler-ue-{entry.ue}")
    _tight_layout(ax)
    return ax

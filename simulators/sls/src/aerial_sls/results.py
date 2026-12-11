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

"""Simulation results, per-slot scheduler statistics, and plotting accessors."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import torch

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from .report import BasicStats, PlotAxes
    from .scheduler.metadata import SchedulerDecisionHistory

from .report import (
    _format_scheduler_priorities,
    _plot_harq_timeline_ax,
    _plot_scheduler_grid_ax,
    _plot_scheduler_priorities_ax,
    _plot_scheduler_stats_ax,
    _plot_slot_metrics_ax,
    _plot_throughput_cdf_ax,
    _print_report,
    basic_stats,
    format_basic_stats,
    summary_figure,
)
from .shared.pretty import shape_str
from .traffic.metrics import TrafficContext, TrafficHistory
from .traffic.results import FileResult, TrafficResults

__all__ = [
    "FeedbackStats",
    "FileResult",
    "LinkResults",
    "RunMetadata",
    "SchedulerStats",
    "SimResults",
    "TrafficContext",
    "TrafficHistory",
    "TrafficResults",
    "TrialStats",
]

_AMBIGUOUS_RESULTS_ERROR = (
    "bidirectional results are ambiguous; use results.downlink or results.uplink"
)


@dataclass(frozen=True)
class RunMetadata:
    """Wall-clock timing and slot allocation for one simulation run."""

    num_slots: int
    """Number of wall-clock slots in the run."""
    slot_duration: float
    """Duration of one wall-clock slot in seconds."""
    slot_types: tuple[str, ...]
    """Expanded slot sequence containing one ``D``, ``U``, or ``S`` per slot."""
    seed: int | None = None
    """Seed used for the run, or ``None`` when no seed was recorded."""

    def __post_init__(self) -> None:
        """Validate and detach the expanded slot sequence."""
        if self.num_slots < 1:
            raise ValueError("metadata.num_slots must be positive")
        if self.slot_duration <= 0:
            raise ValueError("metadata.slot_duration must be positive")
        slot_types = tuple(self.slot_types)
        if len(slot_types) != self.num_slots:
            raise ValueError("metadata.slot_types must contain one entry per wall-clock slot")
        invalid = sorted(set(slot_types) - {"D", "U", "S"})
        if invalid:
            raise ValueError(f"metadata.slot_types contains invalid values: {invalid}")
        object.__setattr__(self, "slot_types", slot_types)


@dataclass
class FeedbackStats:
    """Slots on which each feedback process produced a report."""

    occasion_slots: dict[str, tuple[int, ...]]
    """Wall-clock reporting slots keyed by feedback source."""

    def __post_init__(self) -> None:
        """Detach caller-owned collections and normalize slots to tuples."""
        self.occasion_slots = {
            str(source): tuple(int(slot) for slot in slots)
            for source, slots in self.occasion_slots.items()
        }


@dataclass
class SchedulerStats:
    """Per-slot scheduler statistics populated by the simulation engine.

    When physical PRB extents are present, allocation axes retain dynamic group
    positions rather than nominal frequency bins. History capacity grows as
    needed; it need not match the scheduler's slot-local capacity bound.
    """

    pf_weights: torch.Tensor
    """PF accumulator by UE and slot, shaped ``(U, S)``."""
    ues_scheduled: torch.Tensor
    """Cell scheduling-activity indicator, shaped ``(C, S)`` with values 0 or 1."""
    olla_offset: torch.Tensor
    """Final linear OLLA multiplier by UE and OLLA position."""
    algorithm: str | None = None
    """Scheduler policy that produced these decisions, when recorded."""
    allocation_size_rbs: int | None = None
    """Scheduler allocation size in RBs, when recorded."""
    max_spatial_layers: int | None = None
    """Maximum configured spatial-layer count, when recorded."""
    eligible: torch.Tensor | None = None
    """Eligibility mask by UE and slot, shaped ``(U, S)``."""
    priority: torch.Tensor | None = None
    """Scheduling priority by UE and slot, shaped ``(U, S)``."""
    queue_position: torch.Tensor | None = None
    """Queue position by UE and slot, shaped ``(U, S)``."""
    harq_pending: torch.Tensor | None = None
    """Pending-HARQ mask by UE and slot, shaped ``(U, S)``."""
    buffer_bits: torch.Tensor | None = None
    """Buffered payload bits by UE and slot, shaped ``(U, S)``."""
    spatial_position: torch.Tensor | None = None
    """MU position by UE, allocation, and slot."""
    process_id: torch.Tensor | None = None
    """HARQ process identifier by UE, allocation, and slot."""
    is_retransmission: torch.Tensor | None = None
    """Retransmission mask by UE, allocation, and slot."""
    rank: torch.Tensor | None = None
    """Scheduled rank by UE, TB, allocation, and slot."""
    mcs: torch.Tensor | None = None
    """Standard MCS by UE, TB, allocation, and slot; unused entries are -1."""
    tbs: torch.Tensor | None = None
    """Whole-TB bits repeated on each occupied allocation."""
    prb_start: torch.Tensor | None = None
    """Absolute starting PRB, shaped ``(U, allocation capacity, S)``, when recorded."""
    prb_length: torch.Tensor | None = None
    """Physical PRB count aligned with ``prb_start``."""
    transmission_state: torch.Tensor | None = None
    """Prepared candidates as CPU int8 ``(U, S)``: ``2 * retries + has_initial``.

    ``has_initial`` is 0 or 1; retries range from 0 to 63. Codes: -1 unrecorded,
    0 none, 1 initial, 2 RETX, 3 initial + RETX, 4 two RETX, and so on.
    """


@dataclass
class LinkResults:
    """Results for one data-link direction.

    Per-slot tensors use ``NaN`` outside slots allocated to this direction.
    Cumulative per-UE TBS remains numeric and throughput uses the full run time.
    Dynamic allocations contribute to nominal-grid layer and UE counts in
    proportion to their PRB overlap; scheduler metadata retains exact extents.

    Args:
        direction: Data-link direction, ``"dl"`` or ``"ul"``.
        user_tbs: Delivered payload bits, shaped ``(trial, UE)``.
        cell_tbs: Delivered payload bits, shaped ``(trial, cell, slot)``.
        num_layers: Scheduled layers, shaped ``(trial, allocation, cell, slot)``.
        num_ues: Scheduled UEs, shaped like ``num_layers``.
        active_slot_mask: Boolean directional-slot mask, shaped ``(slot,)``.
        serving_cell: Optional serving-cell identifiers, shaped ``(trial, UE)``.
        ru_factor: Optional resource-utilization factors, shaped like ``cell_tbs``.
        ue_sched_prbgs: Optional scheduled PRBG counts, shaped ``(trial, UE, slot)``.
        scheduler: Optional detailed scheduler statistics.
        traffic: Optional detached file outcomes for this direction, with one
            ragged file collection and wall-clock duration in seconds per trial.
        _aggregated: Whether slot and allocation axes were reduced, leaving
            ``cell_tbs``, ``num_layers`` and ``num_ues`` shaped ``(trial, cell)``.

    Raises:
        ValueError: A direction, tensor shape, scheduler trace, or traffic trial
            count is inconsistent with the result set.
    """

    direction: Literal["dl", "ul"]
    """Radio direction represented by this result set."""
    user_tbs: torch.Tensor
    """Cumulative delivered bits by trial and UE, shaped ``(T, U)``."""
    cell_tbs: torch.Tensor
    """Delivered bits by trial, cell, and wall-clock slot."""
    num_layers: torch.Tensor
    """Scheduled layers by trial, allocation, cell, and slot."""
    num_ues: torch.Tensor
    """Scheduled UEs by trial, allocation, cell, and slot."""
    active_slot_mask: torch.Tensor
    """Boolean mask selecting slots allocated to this direction, shaped ``(S,)``."""
    serving_cell: torch.Tensor | None = None
    """Zero-based serving-cell identifier by trial and UE, when retained."""
    ru_factor: torch.Tensor | None = None
    """NFB resource-utilization factor by trial, cell, and slot."""
    ue_sched_prbgs: torch.Tensor | None = None
    """Scheduled PRBG count by trial, UE, and slot."""
    scheduler: SchedulerStats | None = None
    """Optional detailed scheduler decisions and traces."""
    traffic: TrafficResults | None = None
    """Detached finite-file outcomes by trial, when payload tracking is enabled."""
    _aggregated: bool = field(default=False, repr=False, compare=False)
    _metadata: RunMetadata | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Validate shapes and mark inactive per-slot values as missing."""
        self._validate_common_fields()
        if self._aggregated:
            self._validate_aggregated_fields()
            return

        num_slots = self.active_slot_mask.numel()
        self._validate_and_mask_slot_tensors(num_slots)
        users, cells = self._validate_metric_axes(num_slots)
        self._validate_scheduler_axes(users, cells, self.num_layers.shape[1], num_slots)

    def _validate_common_fields(self) -> None:
        """Validate fields shared by detailed and aggregated results."""
        if self.direction not in {"dl", "ul"}:
            raise ValueError(f"link direction must be 'dl' or 'ul', got {self.direction!r}")
        if self.user_tbs.ndim != 2:
            raise ValueError("user_tbs must have shape (trials, UEs)")
        if torch.isnan(self.user_tbs).any():
            raise ValueError("user_tbs must remain numeric")
        if self.active_slot_mask.ndim != 1 or self.active_slot_mask.dtype != torch.bool:
            raise ValueError("active_slot_mask must be a one-dimensional boolean tensor")
        if self.traffic is not None and len(self.traffic.files) != self.user_tbs.shape[0]:
            raise ValueError("traffic and user_tbs must have the same trial dimension")

    def _validate_aggregated_fields(self) -> None:
        """Validate the reduced tensors produced by trial aggregation."""
        if any(tensor.ndim != 2 for tensor in (self.cell_tbs, self.num_layers, self.num_ues)):
            raise ValueError("aggregated result tensors must have shape (trials, cells)")

    def _validate_and_mask_slot_tensors(self, num_slots: int) -> None:
        """Validate per-slot tensor contracts and mask inactive slots."""
        tensors = {
            "cell_tbs": (self.cell_tbs, 3),
            "num_layers": (self.num_layers, 4),
            "num_ues": (self.num_ues, 4),
            "ru_factor": (self.ru_factor, 3),
            "ue_sched_prbgs": (self.ue_sched_prbgs, 3),
        }
        for name, (tensor, ndim) in tensors.items():
            if tensor is None:
                continue
            if tensor.ndim != ndim or tensor.shape[-1] != num_slots:
                raise ValueError(
                    f"{name} must have {ndim} dimensions and a {num_slots}-slot trailing axis"
                )
            if tensor.shape[0] != self.user_tbs.shape[0]:
                raise ValueError(f"{name} and user_tbs must have the same trial dimension")
            if not tensor.is_floating_point():
                raise ValueError(f"{name} must use a floating dtype")
            mask = self.active_slot_mask.to(tensor.device)
            if torch.isnan(tensor[..., mask]).any():
                raise ValueError(f"{name} must be numeric in active slots")
            if bool((~mask).any()):
                value = tensor.clone()
                value[..., ~mask] = float("nan")
                setattr(self, name, value)

    def _validate_metric_axes(self, num_slots: int) -> tuple[int, int]:
        """Validate relationships among link-level metric axes."""
        trials, users = self.user_tbs.shape
        cells = self.cell_tbs.shape[1]
        allocations = self.num_layers.shape[1]
        if self.num_layers.shape != (trials, allocations, cells, num_slots):
            raise ValueError("num_layers axes must match cell_tbs")
        if self.num_ues.shape != self.num_layers.shape:
            raise ValueError("num_ues must have the same shape as num_layers")
        if self.serving_cell is not None and self.serving_cell.shape != (trials, users):
            raise ValueError("serving_cell must have shape (trials, UEs)")
        if self.ru_factor is not None and self.ru_factor.shape != (trials, cells, num_slots):
            raise ValueError("ru_factor axes must match cell_tbs")
        if self.ue_sched_prbgs is not None and self.ue_sched_prbgs.shape != (
            trials,
            users,
            num_slots,
        ):
            raise ValueError("ue_sched_prbgs must have shape (trials, UEs, slots)")
        return users, cells

    def _validate_scheduler_axes(
        self, users: int, cells: int, allocations: int, num_slots: int
    ) -> None:
        """Validate the shapes of optional scheduler statistics."""
        if self.scheduler is None:
            return
        expected = {
            "pf_weights": (users, num_slots),
            "ues_scheduled": (cells, num_slots),
        }
        for name, shape in expected.items():
            if getattr(self.scheduler, name).shape != shape:
                raise ValueError(f"scheduler.{name} must have shape {shape}")
        olla = self.scheduler.olla_offset
        if olla.ndim != 2 or olla.shape[0] != users or olla.shape[1] < 1:
            raise ValueError("scheduler.olla_offset must have shape (UEs, positive OLLA width)")
        self._validate_scheduler_decisions(users, allocations, num_slots)

    def _validate_scheduler_decisions(self, users: int, allocations: int, num_slots: int) -> None:
        """Validate the optional all-or-none scheduler decision contract."""
        scheduler = self.scheduler
        assert scheduler is not None
        fields = (
            "algorithm",
            "allocation_size_rbs",
            "max_spatial_layers",
            "eligible",
            "priority",
            "queue_position",
            "harq_pending",
            "buffer_bits",
            "spatial_position",
            "process_id",
            "is_retransmission",
            "rank",
            "mcs",
            "tbs",
        )
        present = [getattr(scheduler, name) is not None for name in fields]
        extents = (scheduler.prb_start, scheduler.prb_length)
        if (extents[0] is None) != (extents[1] is None):
            raise ValueError("scheduler.prb_start and prb_length must be provided together")
        if not any(present) and extents[0] is None and scheduler.transmission_state is None:
            return
        if not all(present):
            raise ValueError("all scheduler decision fields must be provided together")
        if not scheduler.algorithm:
            raise ValueError("scheduler.algorithm must be non-empty")
        assert scheduler.allocation_size_rbs is not None
        assert scheduler.max_spatial_layers is not None
        if scheduler.allocation_size_rbs < 1:
            raise ValueError("scheduler.allocation_size_rbs must be positive")
        if scheduler.max_spatial_layers < 1:
            raise ValueError("scheduler.max_spatial_layers must be positive")

        self._validate_scheduler_decision_tensors(users, allocations, num_slots)
        self._validate_scheduler_prb_extents(allocations)

    def _validate_scheduler_decision_tensors(
        self, users: int, allocations: int, num_slots: int
    ) -> None:
        """Validate scheduler decision tensor shapes, dtypes, and CPU placement."""
        scheduler = self.scheduler
        assert scheduler is not None
        ue_shape = (users, num_slots)
        assert scheduler.rank is not None
        tb_shape = scheduler.rank.shape
        capacity = (
            tb_shape[2] if len(tb_shape) == 4 and scheduler.prb_start is not None else allocations
        )
        allocation_shape = (users, capacity, num_slots)
        if (
            len(tb_shape) != 4
            or tb_shape[0] != users
            or tb_shape[1] < 1
            or tb_shape[2:] != (capacity, num_slots)
            or capacity < 1
        ):
            raise ValueError(
                "scheduler.rank must have shape "
                f"({users}, max_transport_blocks, {capacity}, {num_slots})"
            )
        contracts = {
            "eligible": (ue_shape, torch.bool),
            "priority": (ue_shape, torch.float32),
            "queue_position": (ue_shape, torch.int32),
            "harq_pending": (ue_shape, torch.bool),
            "buffer_bits": (ue_shape, torch.float32),
            "spatial_position": (allocation_shape, torch.int32),
            "process_id": (allocation_shape, torch.int32),
            "is_retransmission": (allocation_shape, torch.bool),
            "rank": (tb_shape, torch.int16),
            "mcs": (tb_shape, torch.int16),
            "tbs": (tb_shape, torch.float32),
            "prb_start": (allocation_shape, torch.int32),
            "prb_length": (allocation_shape, torch.int32),
            "transmission_state": (ue_shape, torch.int8),
        }
        contracts = {
            name: contract
            for name, contract in contracts.items()
            if getattr(scheduler, name) is not None
        }
        for name, (shape, dtype) in contracts.items():
            tensor = getattr(scheduler, name)
            if tensor.shape != shape:
                raise ValueError(f"scheduler.{name} must have shape {shape}")
            if tensor.dtype != dtype:
                raise ValueError(f"scheduler.{name} must use dtype {dtype}")
            if tensor.device.type != "cpu":
                raise ValueError(f"scheduler.{name} must be on CPU")

    def _validate_scheduler_prb_extents(self, nominal_allocations: int) -> None:
        """Require every scheduled dynamic allocation to fit the physical band."""
        scheduler = self.scheduler
        assert scheduler is not None
        if scheduler.prb_start is None:
            return
        assert scheduler.rank is not None
        assert scheduler.prb_length is not None
        assert scheduler.allocation_size_rbs is not None
        scheduled = scheduler.rank.sum(dim=1) > 0
        start, length = scheduler.prb_start, scheduler.prb_length
        band_prbs = nominal_allocations * scheduler.allocation_size_rbs
        if bool(((start[scheduled] < 0) | (length[scheduled] <= 0)).any()):
            raise ValueError(
                "scheduled PRB extents require a nonnegative start and positive length"
            )
        if bool(((start + length)[scheduled] > band_prbs).any()):
            raise ValueError("scheduled PRB extents exceed the scheduled bandwidth")

    def _bind_metadata(self, metadata: RunMetadata) -> None:
        if self._metadata is not None and self._metadata != metadata:
            raise ValueError("LinkResults is already bound to different run metadata")
        if self.traffic is not None:
            duration = metadata.num_slots * metadata.slot_duration
            if any(not math.isclose(value, duration) for value in self.traffic.trial_durations):
                raise ValueError("traffic trial durations must match run metadata")
        self._metadata = metadata

    def _require_metadata(self) -> RunMetadata:
        if self._metadata is None:
            raise ValueError("LinkResults KPI methods require a parent SimResults")
        return self._metadata

    @property
    def num_slots(self) -> int:
        """Number of wall-clock slots in the run."""
        return self._require_metadata().num_slots

    @property
    def slot_duration(self) -> float:
        """Duration of one wall-clock slot [s]."""
        return self._require_metadata().slot_duration

    @property
    def total_time(self) -> float:
        """Full simulated wall-clock time [s]."""
        return self.num_slots * self.slot_duration

    @property
    def num_active_slots(self) -> int:
        """Number of slots allocated to this direction."""
        return int(self.active_slot_mask.sum())

    @property
    def duty_cycle(self) -> float:
        """Fraction of wall-clock slots allocated to this direction."""
        return self.num_active_slots / self.num_slots

    def ue_throughput(self) -> torch.Tensor:
        """Per-UE throughput [bits/s] over full wall-clock time."""
        return (self.user_tbs / self.total_time).reshape(-1)

    def cell_throughput(self) -> torch.Tensor:
        """Per-cell throughput [bits/s] over full wall-clock time."""
        total = self.cell_tbs if self._aggregated else torch.nansum(self.cell_tbs, dim=-1)
        return (total / self.total_time).reshape(-1)

    def cell_rate_per_active_slot(self) -> torch.Tensor | None:
        """Per-cell rate [bits/s] in each slot allocated to this direction."""
        if self._aggregated:
            return None
        mask = self.active_slot_mask.to(self.cell_tbs.device)
        return (self.cell_tbs[..., mask] / self.slot_duration).reshape(-1)

    def cell_throughput_per_slot(self) -> torch.Tensor | None:
        """Compatibility alias for ``cell_rate_per_active_slot``."""
        return self.cell_rate_per_active_slot()

    def mean_scheduled_layers(self, *, since_slot: int = 1) -> float | None:
        """Mean layers per non-empty allocation over active slots.

        Args:
            since_slot: One-based first slot included in the statistic.
        """
        if self._aggregated:
            return None
        if since_slot < 1:
            raise ValueError("since_slot is one-based and must be positive")
        mask = self.active_slot_mask.to(self.num_layers.device).clone()
        mask[: since_slot - 1] = False
        values = self.num_layers[..., mask]
        scheduled = values[values > 0]
        return float(scheduled.mean()) if scheduled.numel() else 0.0

    def mean_scheduled_ues_per_cell(self, *, since_slot: int = 1) -> float | None:
        """Mean scheduled UEs per cell and active slot.

        Args:
            since_slot: One-based first slot included in the statistic.
        """
        if self._aggregated:
            return None
        if since_slot < 1:
            raise ValueError("since_slot is one-based and must be positive")
        mask = self.active_slot_mask.to(self.num_ues.device).clone()
        mask[: since_slot - 1] = False
        values = self.num_ues[..., mask].sum(dim=1)
        return float(values.mean()) if values.numel() else 0.0

    def mean_ru(self) -> float | None:
        """Mean resource utilization [%] over active slots."""
        if self.ru_factor is None or self._aggregated:
            return None
        mask = self.active_slot_mask.to(self.ru_factor.device)
        active = self.ru_factor[..., mask]
        if not active.numel():
            return 0.0
        num_allocations = self.num_layers.shape[1]
        return float(torch.nansum(active) / (num_allocations * active.numel()) * 100.0)

    def summary(self, *, since_slot: int = 1) -> BasicStats:
        """Return KPI statistics for this direction.

        Args:
            since_slot: One-based first slot included in scheduling statistics;
                throughput continues to use the complete run.
        """
        return basic_stats(self, since_slot=since_slot)

    def plot(self, *, since_slot: int = 1) -> Figure:
        """Return the KPI summary figure for this direction.

        Args:
            since_slot: One-based first slot included in the layer histogram.
        """
        return summary_figure(self, since_slot=since_slot)

    def plot_throughput_cdf(self, *, ax: Axes | None = None) -> Axes:
        """Plot this direction's per-UE throughput CDF."""
        return _plot_throughput_cdf_ax(self, ax=ax)

    def plot_slot_metrics(self, *, ax: PlotAxes | None = None) -> PlotAxes:
        """Plot per-active-slot cell rate and scheduled layers."""
        return _plot_slot_metrics_ax(self, ax=ax)

    def plot_harq_timeline(self, ue_ids: list[int], *, ax: Axes | None = None) -> Axes:
        """Plot per-UE scheduling activity."""
        return _plot_harq_timeline_ax(self, ue_ids=ue_ids, ax=ax)

    def plot_scheduler_stats(self, *, ax: PlotAxes | None = None) -> PlotAxes:
        """Plot scheduler statistics."""
        return _plot_scheduler_stats_ax(self, ax=ax)

    def plot_scheduler_grid(
        self,
        slot: int,
        cell: int,
        *,
        ax: Axes | None = None,
    ) -> Axes:
        """Plot one completed scheduler decision in frequency and space."""
        return _plot_scheduler_grid_ax(
            self,
            slot,
            cell,
            ax=ax,
        )

    def format_scheduler_priorities(self, slot: int, cell: int) -> str:
        """Format the stored candidate inputs.

        Args:
            slot: Zero-based wall-clock slot.
            cell: Zero-based serving cell.

        Returns:
            str: Aligned candidate-order table, not allocation outcomes.

        Raises:
            ValueError: Metadata is missing or a selector is out of range.
        """
        return _format_scheduler_priorities(self, slot, cell)

    def print_scheduler_priorities(self, slot: int, cell: int) -> None:
        """Print the stored candidate inputs to stdout.

        Args:
            slot: Zero-based wall-clock slot.
            cell: Zero-based serving cell.

        Returns:
            None.

        Raises:
            ValueError: Metadata is missing or a selector is out of range.
        """
        _print_report(self.format_scheduler_priorities(slot, cell))

    def plot_scheduler_priorities(self, slot: int, cell: int, *, ax: Axes | None = None) -> Axes:
        """Plot the stored candidate inputs as a table.

        Args:
            slot: Zero-based wall-clock slot.
            cell: Zero-based serving cell.
            ax: Existing axes; creates a figure when omitted.

        Returns:
            Axes: Candidate-order table, not allocation outcomes.

        Raises:
            ValueError: Metadata is missing or a selector is out of range.
        """
        return _plot_scheduler_priorities_ax(self, slot, cell, ax=ax)


@dataclass
class TrialStats:
    """Per-trial statistics collected over the slot loop.

    Current engine paths retain the complete wall-clock slot axis for FDD and
    TDD. The optional slot counts support legacy aggregate construction.

    Args:
        user_tbs: Delivered payload bits by UE, shaped ``(UE,)``.
        cell_tbs: Delivered payload bits, shaped ``(cell, slot)``.
        num_layers: Scheduled layers, shaped ``(allocation, cell, slot)``.
        num_ues: Scheduled UEs, shaped like ``num_layers``.
        serving_cell: Serving-cell identifiers, shaped ``(UE,)``.
        scheduled_tbs: Final proportional-fair accumulator, shaped ``(UE,)``.
        ru_factor: Optional resource-utilization factors, shaped ``(cell, slot)``.
        ue_latency_slots: Optional legacy latency estimates in slots by UE.
        ue_tx_tbs: Optional legacy transmitted-bit statistics by UE.
        pf_weights_history: Optional PF accumulator, shaped ``(UE, slot)``.
        ue_sched_prbgs: Optional scheduled PRBG counts, shaped ``(UE, slot)``.
        olla_values: Optional final linear OLLA multipliers by UE and position.
        scheduler_decisions: Optional detailed scheduler decision history.
        num_dl_slots: Optional legacy downlink-slot count.
        num_ul_slots: Optional legacy uplink-slot count.
        traffic: Optional detached file outcomes for this direction and trial,
            including its wall-clock duration in seconds.

    Raises:
        ValueError: ``traffic`` contains more or fewer than one trial.
    """

    user_tbs: torch.Tensor
    """Cumulative delivered bits by UE, shaped ``(U,)``."""
    cell_tbs: torch.Tensor
    """Delivered bits by cell and wall-clock slot, shaped ``(C, S)``."""
    num_layers: torch.Tensor
    """Scheduled layers by allocation, cell, and slot, shaped ``(A, C, S)``."""
    num_ues: torch.Tensor
    """Scheduled UEs by allocation, cell, and slot, shaped ``(A, C, S)``."""
    serving_cell: torch.Tensor
    """Zero-based serving-cell identifier by UE, shaped ``(U,)``."""
    scheduled_tbs: torch.Tensor
    """Final proportional-fair accumulator by UE, shaped ``(U,)``."""
    ru_factor: torch.Tensor | None = None
    """NFB resource-utilization factor by cell and slot."""
    ue_latency_slots: torch.Tensor | None = None
    """Legacy per-UE latency in slots; absent for payload-tracked finite files."""
    ue_tx_tbs: torch.Tensor | None = None
    """Legacy NFB bits by UE; absent for payload-tracked finite files."""
    pf_weights_history: torch.Tensor | None = None
    """Proportional-fair accumulator history by UE and slot."""
    ue_sched_prbgs: torch.Tensor | None = None
    """Scheduled PRBG count by UE and slot."""
    olla_values: torch.Tensor | None = None
    """Final linear OLLA multipliers by UE and OLLA position."""
    scheduler_decisions: SchedulerDecisionHistory | None = None
    """Detailed scheduler decisions retained during the slot loop."""
    num_dl_slots: int | None = None
    """Legacy downlink-slot count; unused by the current engine."""
    num_ul_slots: int | None = None
    """Legacy uplink-slot count; unused by the current engine."""
    traffic: TrafficResults | None = None
    """Detached finite-file outcomes for this trial and direction, when tracked."""

    def __post_init__(self) -> None:
        """Require traffic outcomes to describe exactly this trial."""
        if self.traffic is not None and len(self.traffic.files) != 1:
            raise ValueError("TrialStats.traffic must contain exactly one trial")


def _validate_legacy_arguments(
    downlink: LinkResults | None,
    uplink: LinkResults | None,
    metadata: RunMetadata | None,
    legacy_values: tuple[torch.Tensor | None, ...],
    slot_duration: float | None,
    num_slots: int | None,
) -> None:
    """Require a complete flat constructor without directional arguments."""
    if downlink is not None or uplink is not None or metadata is not None:
        raise TypeError("cannot mix directional and flat SimResults arguments")
    if any(value is None for value in legacy_values):
        raise TypeError("flat SimResults requires all four result tensors")
    if slot_duration is None or num_slots is None:
        raise TypeError("flat SimResults requires slot_duration and num_slots")


def _legacy_aggregate_slots(
    direction: Literal["dl", "ul"],
    slot_types: tuple[str, ...] | None,
    num_slots: int,
    num_dl_slots: int | None,
    num_ul_slots: int | None,
) -> tuple[Literal["dl", "ul"], tuple[str, ...]]:
    """Validate legacy aggregates and resolve their direction and slot sequence."""
    n_dl = int(num_dl_slots or 0)
    n_ul = int(num_ul_slots or 0)
    if n_dl and n_ul:
        raise ValueError("mixed TDD aggregates cannot be split into directional results")
    if slot_types is None:
        raise ValueError("aggregated TDD results require the exact slot_types sequence")
    if len(slot_types) != num_slots:
        raise ValueError("directional slot counts exceed num_slots")
    if n_dl == 0 and n_ul:
        direction = "ul"
    return direction, slot_types


@dataclass(init=False)
class SimResults:
    """Directional simulation results plus common run metadata.

    Flat attributes remain available when exactly one link is present. Callers
    must select ``downlink`` or ``uplink`` for bidirectional results.
    """

    downlink: LinkResults | None
    """Downlink results, or ``None`` when downlink was not simulated."""
    uplink: LinkResults | None
    """Uplink results, or ``None`` when uplink was not simulated."""
    feedback: FeedbackStats
    """Feedback reporting occasions across the run."""
    metadata: RunMetadata
    """Common slot timing and seed metadata."""
    gen_drop_seconds: float | None
    """Channel-drop generation time in seconds, when measured."""
    run_seconds: float | None
    """Slot-loop execution time in seconds, when measured."""
    _legacy_num_dl_slots: int | None
    _legacy_num_ul_slots: int | None

    def __init__(
        self,
        downlink: LinkResults | None = None,
        uplink: LinkResults | None = None,
        feedback: FeedbackStats | None = None,
        metadata: RunMetadata | None = None,
        *,
        user_tbs: torch.Tensor | None = None,
        cell_tbs: torch.Tensor | None = None,
        num_layers: torch.Tensor | None = None,
        num_ues: torch.Tensor | None = None,
        serving_cell: torch.Tensor | None = None,
        ru_factor: torch.Tensor | None = None,
        slot_duration: float | None = None,
        num_slots: int | None = None,
        scheduler: SchedulerStats | None = None,
        num_dl_slots: int | None = None,
        num_ul_slots: int | None = None,
        gen_drop_seconds: float | None = None,
        run_seconds: float | None = None,
        ue_sched_prbgs: torch.Tensor | None = None,
        direction: Literal["dl", "ul"] = "dl",
        seed: int | None = None,
        slot_types: tuple[str, ...] | None = None,
    ) -> None:
        """Build directional results or adapt the legacy flat constructor.

        Args:
            downlink: Explicit downlink results, when simulated.
            uplink: Explicit uplink results, when simulated.
            feedback: Reporting occasions; defaults to an empty history.
            metadata: Common run metadata, required with explicit links.
            user_tbs: Legacy cumulative delivered bits, shaped ``(trials, UEs)``.
            cell_tbs: Legacy delivered bits, shaped ``(trials, cells, slots)``
                or ``(trials, cells)`` for aggregates.
            num_layers: Legacy scheduled layers, shaped
                ``(trials, allocations, cells, slots)`` or aggregate cell values.
            num_ues: Legacy scheduled UE counts with the same shape as ``num_layers``.
            serving_cell: Optional legacy serving-cell indices, shaped ``(trials, UEs)``.
            ru_factor: Optional legacy resource utilization, shaped ``(trials, cells, slots)``.
            slot_duration: Legacy wall-clock slot duration in seconds.
            num_slots: Legacy number of wall-clock slots.
            scheduler: Optional legacy scheduler statistics.
            num_dl_slots: Legacy aggregate downlink-slot count.
            num_ul_slots: Legacy aggregate uplink-slot count.
            gen_drop_seconds: Measured channel-drop generation time in seconds.
            run_seconds: Measured slot-loop execution time in seconds.
            ue_sched_prbgs: Optional legacy scheduled PRBG counts, shaped
                ``(trials, UEs, slots)``.
            direction: Legacy link direction; aggregate slot counts may select uplink.
            seed: Legacy run seed, when recorded.
            slot_types: Legacy exact ``D``, ``U``, or ``S`` wall-clock sequence;
                detailed results default to slots of their direction only when
                this argument is omitted or ``None``.

        Raises:
            TypeError: Directional and flat arguments are mixed, required flat
                arguments are missing, or explicit results lack metadata.
            ValueError: Legacy aggregates mix directions, the slot sequence is
                invalid, or link tensors and metadata violate result contracts.
        """
        legacy_values = (user_tbs, cell_tbs, num_layers, num_ues)
        using_legacy = any(value is not None for value in legacy_values)
        if using_legacy:
            _validate_legacy_arguments(
                downlink, uplink, metadata, legacy_values, slot_duration, num_slots
            )
            assert user_tbs is not None
            assert cell_tbs is not None
            assert num_layers is not None
            assert num_ues is not None
            assert num_slots is not None
            assert slot_duration is not None
            aggregated = cell_tbs.ndim == 2
            if aggregated:
                direction, slot_types = _legacy_aggregate_slots(
                    direction, slot_types, num_slots, num_dl_slots, num_ul_slots
                )
            active_slot = "D" if direction == "dl" else "U"
            if slot_types is None:
                slot_types = (active_slot,) * num_slots
            active_slot_mask = torch.tensor(
                [slot == active_slot for slot in slot_types],
                dtype=torch.bool,
                device=cell_tbs.device,
            )
            link = LinkResults(
                direction=direction,
                user_tbs=user_tbs,
                cell_tbs=cell_tbs,
                num_layers=num_layers,
                num_ues=num_ues,
                active_slot_mask=active_slot_mask,
                serving_cell=serving_cell,
                ru_factor=ru_factor,
                ue_sched_prbgs=ue_sched_prbgs,
                scheduler=scheduler,
                _aggregated=aggregated,
            )
            downlink, uplink = (link, None) if direction == "dl" else (None, link)
            metadata = RunMetadata(
                num_slots=num_slots,
                slot_duration=slot_duration,
                slot_types=slot_types,
                seed=seed,
            )
        elif metadata is None:
            raise TypeError("directional SimResults requires metadata")

        self.downlink = downlink
        self.uplink = uplink
        self.feedback = feedback or FeedbackStats(occasion_slots={})
        self.metadata = metadata
        self.gen_drop_seconds = gen_drop_seconds
        self.run_seconds = run_seconds
        self._legacy_num_dl_slots = num_dl_slots
        self._legacy_num_ul_slots = num_ul_slots
        self._validate_and_bind()

    def _validate_and_bind(self) -> None:
        if self.downlink is None and self.uplink is None:
            raise ValueError("SimResults requires at least one directional link")
        expected_slots = {"dl": "D", "ul": "U"}
        for direction, link in (("dl", self.downlink), ("ul", self.uplink)):
            if link is None:
                continue
            if link.direction != direction:
                raise ValueError(f"results.{direction} has the wrong direction")
            if link.active_slot_mask.numel() != self.metadata.num_slots:
                raise ValueError(f"results.{direction}.active_slot_mask has the wrong length")
            if not link._aggregated:
                expected = torch.tensor(
                    [slot == expected_slots[direction] for slot in self.metadata.slot_types],
                    dtype=torch.bool,
                    device=link.active_slot_mask.device,
                )
                if not torch.equal(link.active_slot_mask, expected):
                    raise ValueError(
                        f"results.{direction}.active_slot_mask conflicts with metadata.slot_types"
                    )
            link._bind_metadata(self.metadata)

    def _single_link(self) -> LinkResults:
        links = [link for link in (self.downlink, self.uplink) if link is not None]
        if len(links) != 1:
            raise ValueError(_AMBIGUOUS_RESULTS_ERROR)
        return links[0]

    @property
    def direction(self) -> str:
        """Direction of a single-link result."""
        return self._single_link().direction

    @property
    def user_tbs(self) -> torch.Tensor:
        """Single-link cumulative per-UE delivered TBS."""
        return self._single_link().user_tbs

    @user_tbs.setter
    def user_tbs(self, value: torch.Tensor) -> None:
        self._single_link().user_tbs = value

    @property
    def cell_tbs(self) -> torch.Tensor:
        """Single-link per-cell delivered TBS."""
        return self._single_link().cell_tbs

    @property
    def num_layers(self) -> torch.Tensor:
        """Single-link scheduled-layer metric."""
        return self._single_link().num_layers

    @property
    def num_ues(self) -> torch.Tensor:
        """Single-link scheduled-UE metric."""
        return self._single_link().num_ues

    @property
    def serving_cell(self) -> torch.Tensor | None:
        """Single-link serving-cell indices."""
        return self._single_link().serving_cell

    @property
    def ru_factor(self) -> torch.Tensor | None:
        """Single-link resource-utilization metric."""
        return self._single_link().ru_factor

    @property
    def ue_sched_prbgs(self) -> torch.Tensor | None:
        """Single-link scheduled-PRBG metric."""
        return self._single_link().ue_sched_prbgs

    @property
    def scheduler(self) -> SchedulerStats | None:
        """Single-link scheduler statistics."""
        return self._single_link().scheduler

    @property
    def traffic(self) -> TrafficResults | None:
        """Return detached finite-file outcomes for the single data-link direction.

        Returns:
            TrafficResults or None: File outcomes and trial durations for the
            single link, or ``None`` when finite-file payloads were not tracked.

        Raises:
            ValueError: Both downlink and uplink results are present.
        """
        return self._single_link().traffic

    @property
    def num_slots(self) -> int:
        """Number of wall-clock slots."""
        return self.metadata.num_slots

    @property
    def slot_duration(self) -> float:
        """Wall-clock slot duration [s]."""
        return self.metadata.slot_duration

    @property
    def slot_types(self) -> tuple[str, ...]:
        """Expanded wall-clock slot sequence."""
        return self.metadata.slot_types

    @property
    def num_dl_slots(self) -> int | None:
        """Legacy aggregated TDD downlink slot count."""
        return self._legacy_num_dl_slots

    @property
    def num_ul_slots(self) -> int | None:
        """Legacy aggregated TDD uplink slot count."""
        return self._legacy_num_ul_slots

    @property
    def total_time(self) -> float:
        """Full simulated wall-clock time [s]."""
        return self.num_slots * self.slot_duration

    @property
    def num_active_slots(self) -> int:
        """Single-link active slot count."""
        return self._single_link().num_active_slots

    @property
    def duty_cycle(self) -> float:
        """Single-link directional duty cycle."""
        return self._single_link().duty_cycle

    def __repr__(self) -> str:
        """Compact result shapes, timing, and single-link KPIs."""
        links = [link for link in (self.downlink, self.uplink) if link is not None]
        first = links[0]
        n_trials, n_ues = first.user_tbs.shape
        n_cells = first.cell_tbs.shape[1]
        lines = [
            (
                f"SimResults: {n_trials} trial(s) · {n_cells} cells · {n_ues} UEs · "
                f"{self.num_slots} slots ({self.total_time * 1e3:.1f} ms air time)"
            )
        ]
        lines.extend(
            (
                f"  {link.direction}: user_tbs ({shape_str(link.user_tbs)})  "
                f"cell_tbs ({shape_str(link.cell_tbs)})  "
                f"num_layers ({shape_str(link.num_layers)})"
            )
            for link in links
        )
        if self.gen_drop_seconds is not None:
            lines.append(f"  gen_drop    {self.gen_drop_seconds:.1f}s")
        if self.run_seconds is not None:
            lines.append(
                f"  slot loop   {self.run_seconds:.1f}s "
                f"({self.run_seconds / self.num_slots:.2f}s/slot)"
            )
        if len(links) == 1 and not first._aggregated and first.num_active_slots:
            lines.append(format_basic_stats(basic_stats(first)))
        return "\n".join(lines)

    def ue_throughput(self) -> torch.Tensor:
        """Delegate single-link per-UE throughput."""
        return self._single_link().ue_throughput()

    def cell_throughput(self) -> torch.Tensor:
        """Delegate single-link per-cell throughput."""
        return self._single_link().cell_throughput()

    def cell_rate_per_active_slot(self) -> torch.Tensor | None:
        """Delegate single-link per-active-slot cell rate."""
        return self._single_link().cell_rate_per_active_slot()

    def cell_throughput_per_slot(self) -> torch.Tensor | None:
        """Compatibility alias for ``cell_rate_per_active_slot``."""
        return self.cell_rate_per_active_slot()

    def mean_scheduled_layers(self, *, since_slot: int = 1) -> float | None:
        """Delegate the single-link scheduled-layer average from `since_slot`."""
        return self._single_link().mean_scheduled_layers(since_slot=since_slot)

    def mean_scheduled_ues_per_cell(self, *, since_slot: int = 1) -> float | None:
        """Delegate the single-link scheduled-UE average from `since_slot`."""
        return self._single_link().mean_scheduled_ues_per_cell(since_slot=since_slot)

    def mean_ru(self) -> float | None:
        """Delegate single-link resource utilization."""
        return self._single_link().mean_ru()

    def summary(self, *, since_slot: int = 1) -> BasicStats:
        """Return single-link KPI statistics, using scheduling data from `since_slot`."""
        return self._single_link().summary(since_slot=since_slot)

    def plot(self, *, since_slot: int = 1) -> Figure:
        """Return the single-link KPI summary figure from `since_slot`."""
        return self._single_link().plot(since_slot=since_slot)

    def plot_throughput_cdf(self, *, ax: Axes | None = None) -> Axes:
        """Plot the single-link per-UE throughput CDF."""
        return self._single_link().plot_throughput_cdf(ax=ax)

    def plot_slot_metrics(self, *, ax: PlotAxes | None = None) -> PlotAxes:
        """Plot single-link per-active-slot metrics."""
        return self._single_link().plot_slot_metrics(ax=ax)

    def plot_harq_timeline(self, ue_ids: list[int], *, ax: Axes | None = None) -> Axes:
        """Plot single-link per-UE scheduling activity."""
        return self._single_link().plot_harq_timeline(ue_ids=ue_ids, ax=ax)

    def plot_scheduler_stats(self, *, ax: PlotAxes | None = None) -> PlotAxes:
        """Plot single-link scheduler statistics."""
        return self._single_link().plot_scheduler_stats(ax=ax)

    def plot_scheduler_grid(
        self,
        slot: int,
        cell: int,
        *,
        ax: Axes | None = None,
    ) -> Axes:
        """Plot one completed single-link scheduler decision."""
        return self._single_link().plot_scheduler_grid(
            slot,
            cell,
            ax=ax,
        )

    def format_scheduler_priorities(self, slot: int, cell: int) -> str:
        """Format candidate inputs for the single simulated link.

        Args:
            slot: Zero-based wall-clock slot.
            cell: Zero-based serving cell.

        Returns:
            str: Aligned candidate-order table, not allocation outcomes.

        Raises:
            ValueError: The run is not single-link, metadata is missing, or a
                selector is out of range.
        """
        return self._single_link().format_scheduler_priorities(slot, cell)

    def print_scheduler_priorities(self, slot: int, cell: int) -> None:
        """Print candidate inputs for the single simulated link to stdout.

        Args:
            slot: Zero-based wall-clock slot.
            cell: Zero-based serving cell.

        Returns:
            None.

        Raises:
            ValueError: The run is not single-link, metadata is missing, or a
                selector is out of range.
        """
        _print_report(self.format_scheduler_priorities(slot, cell))

    def plot_scheduler_priorities(self, slot: int, cell: int, *, ax: Axes | None = None) -> Axes:
        """Plot candidate inputs for the single simulated link.

        Args:
            slot: Zero-based wall-clock slot.
            cell: Zero-based serving cell.
            ax: Existing axes; creates a figure when omitted.

        Returns:
            Axes: Candidate-order table, not allocation outcomes.

        Raises:
            ValueError: The run is not single-link, metadata is missing, or a
                selector is out of range.
        """
        return self._single_link().plot_scheduler_priorities(slot, cell, ax=ax)

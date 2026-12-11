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

"""Public orchestration of channel drops and FDD or TDD downlink simulations."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypedDict, Unpack

import torch
from tqdm.auto import tqdm

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from ..channel.model import ChannelDrop, ChannelModel, ChannelObserver
    from ..memory import MemoryEstimate
    from ..sim_params import SimParams
    from ..state import LinkState

from ..channel import Channel
from ..channel.backend import get_channel_backend
from ..engine import run_attached_simulation, validate_public_run_config
from ..feedback.process import normalize_csi_processes
from ..geometry.sites import place_base_station_sites
from ..harq import Harq
from ..memory import check_run_memory, estimate_run_memory
from ..results import SimResults
from ..runtime import RuntimeContext
from ..scheduler import Scheduler
from ..traffic import Traffic
from . import _viz
from ._errors import SimError, SimulationConfigError
from ._lls import _LlsDump
from ._params_builder import build_params as _build_params
from .csi import Csi
from .phy import Phy
from .scene import Scene
from .sim_config import SimConfig

__all__ = ["Simulation"]


class _MemoryCheckOptions(TypedDict, total=False):
    chunk: int | None
    channel_state_allocated: bool
    available_bytes: int | None
    available_host_bytes: int | None
    raise_on_insufficient: bool


@dataclass
class Simulation:
    """Orchestrator that wires configuration blocks into a runnable experiment.

    Args:
        scene: Geometry block for BS layout and UE dropping. Defaults to a
            tier-1 layout with 10 UEs per cell at 500 m ISD.
        channel: Channel backend and model configuration. Defaults to automatic
            backend selection for UMa.
        harq: HARQ configuration.
        csi: CSI type, rank, and reporting-period configuration.
        scheduler: Scheduler configuration. Defaults to greedy PF scheduling.
        traffic: Traffic model. Defaults to full-buffer.
        phy: PHY and link-budget configuration. Defaults to 100 MHz bandwidth.
        sim: Duplex, direction, slot-count, TDD-pattern, and seed configuration.
            Defaults to FDD downlink with 1000 slots.
        runtime: Immutable tensor placement and precision. ``None`` creates a
            fresh context using current CUDA when available, otherwise CPU,
            with float32/complex64. Settings are read-only after construction.
    """

    scene: Scene = field(default_factory=Scene)
    channel: Channel = field(default_factory=Channel)
    harq: Harq = field(default_factory=Harq)
    csi: Csi | Sequence[Csi] = field(default_factory=Csi)
    scheduler: Scheduler = field(default_factory=Scheduler)
    traffic: Traffic = field(default_factory=Traffic)
    phy: Phy = field(default_factory=Phy)
    sim: SimConfig = field(default_factory=SimConfig)
    runtime: RuntimeContext | None = None

    _placement_scene: Scene | None = field(default=None, init=False, repr=False)

    # Private — not constructor args.
    drop: ChannelDrop | None = field(default=None, init=False, repr=False)
    _channel_model: ChannelModel | None = field(default=None, init=False, repr=False)
    _generator: torch.Generator | None = field(default=None, init=False, repr=False)
    _gen_drop_seconds: float | None = field(default=None, init=False, repr=False)
    _run_seconds: float | None = field(default=None, init=False, repr=False)
    _seed: int | None = field(default=None, init=False, repr=False)
    _stream_chunk_override: int | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:  # noqa: D105
        if self.scene is None:
            self.scene = Scene()
        self.csi = normalize_csi_processes(self.csi)
        if self.runtime is not None and not isinstance(self.runtime, RuntimeContext):
            raise TypeError("runtime must be a RuntimeContext or None")
        object.__setattr__(self, "runtime", self.runtime or RuntimeContext())

    def __setattr__(self, name: str, value: object) -> None:
        """Keep runtime ownership fixed after construction."""
        if name == "runtime" and "runtime" in self.__dict__:
            raise AttributeError("Simulation.runtime is read-only; construct a new simulation")
        object.__setattr__(self, name, value)

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def build_params(self, num_slots: int | None = None) -> SimParams:
        """Lower the configuration blocks to a `SimParams`.

        Args:
            num_slots: Optional slot-count override.

        Returns:
            The validated, derived runtime parameters.

        Raises:
            SimulationConfigError: If the public configuration is invalid.
        """
        try:
            return _build_params(
                scene=self.scene,
                runtime=self.runtime,
                channel=self.channel,
                csi=self.csi,
                harq=self.harq,
                scheduler=self.scheduler,
                traffic=self.traffic,
                phy=self.phy,
                duplex=self.sim.duplex,
                direction=self.sim.direction,
                num_slots=num_slots if num_slots is not None else self.sim.num_slots,
                tdd_pattern=self.sim.tdd_pattern,
            )
        except ValueError as exc:
            raise SimulationConfigError(str(exc)) from exc

    def estimate_memory(self) -> MemoryEstimate:
        """Estimate memory for `gen_drop()` and `run()`.

        Returns:
            The estimated runtime memory requirements.
        """
        return estimate_run_memory(self.build_params())

    def _check_run_memory(self, p: SimParams, **kwargs: Unpack[_MemoryCheckOptions]) -> None:
        """Discard optional initial channels before reporting a memory shortfall."""
        try:
            check_run_memory(p, **kwargs)
        except MemoryError:
            if self.drop is None or not self.drop._warmup_channels:
                raise
            self.drop._warmup_channels = []
            check_run_memory(p, **kwargs)

    def gen_drop(
        self,
        seed: int | None = None,
        *,
        verbose: bool = False,
        skip_memory_check: bool = False,
        keep_channel: bool = False,
    ) -> None:
        """Generate a new channel drop (UE placement + per-link channel).

        Args:
            seed: Optional seed for a reproducible `torch.Generator`.
            verbose: Print the drop-generation wall-clock time when complete.
            skip_memory_check: Bypass the conservative host and device memory
                preflight checks; runtime history-growth checks remain enabled.
            keep_channel: Materialize the full per-UE channel on `self.drop.H`.
                The default streams it to reduce peak memory.
        """
        self._gen_drop(
            seed, verbose=verbose, skip_memory_check=skip_memory_check, keep_channel=keep_channel
        )

    def _gen_drop(
        self,
        seed: int | None = None,
        *,
        verbose: bool = False,
        skip_memory_check: bool = False,
        keep_channel: bool = False,
        params: SimParams | None = None,
    ) -> None:
        t0 = time.perf_counter()
        runtime = self.runtime
        assert runtime is not None
        generator = torch.Generator(device="cpu")
        if seed is None:
            generator.seed()
        else:
            generator.manual_seed(seed)
        placement_scene = replace(self.scene)
        if self.scene.ues is None:
            placement_scene.drop_ues(seed=seed, runtime=self.runtime)
        else:
            placement = self.scene.ues
            placement_scene._ues = replace(
                placement,
                **{
                    item.name: getattr(placement, item.name)
                    .to(
                        device="cpu",
                        dtype=(
                            runtime.complex_dtype
                            if getattr(placement, item.name).is_complex()
                            else runtime.real_dtype
                            if getattr(placement, item.name).is_floating_point()
                            else getattr(placement, item.name).dtype
                        ),
                    )
                    .clone()
                    for item in fields(placement)
                },
            )

        p = self.build_params() if params is None else params
        if not skip_memory_check:
            self._check_run_memory(p, chunk=p.num_ues if keep_channel else None)
        bs_pos = place_base_station_sites(
            self.scene.num_tiers, self.scene.isd, runtime=self.runtime
        )

        channel_backend = get_channel_backend(self.channel.backend, model=self.channel.model)
        channel_model = channel_backend.make_channel_model(p, generator=generator)
        drop = channel_model.gen_drop(
            placement_scene._require_ues(),
            bs_pos,
            generator=generator,
            keep_channel=keep_channel,
        )

        self.drop = drop
        self._placement_scene = placement_scene
        self._channel_model = channel_model
        self._generator = generator
        self._seed = seed
        self._gen_drop_seconds = time.perf_counter() - t0
        if verbose:
            print(f"drop generated  ({self._gen_drop_seconds:.1f}s)")  # noqa: T201

    def run(
        self,
        num_slots: int | None = None,
        *,
        verbose: bool = False,
        skip_memory_check: bool = False,
    ) -> SimResults:
        """Run the slot loop and return aggregated results.

        Args:
            num_slots: Number of slots to simulate. Defaults to `sim.num_slots`.
            verbose: Show a progress bar and stage timing.
            skip_memory_check: Bypass the conservative host and device memory
                preflight checks; runtime history-growth checks remain enabled.

        Returns:
            Single-trial directional results with a leading size-one trial
            dimension. Finite-file runs include per-file outcomes and payload
            accounting in ``results.downlink.traffic``.

        Raises:
            SimulationConfigError: The public configuration is invalid.
            ValueError: The scheduler lacks required TDD reciprocity or feedback,
                including the SRS processes needed by greedy ``use_srs_channel``.
            NotImplementedError: Uplink or bidirectional payload, or another
                unsupported engine combination, was requested.
            MemoryError: The memory preflight check finds an insufficient budget.
        """
        return self._run(num_slots, verbose=verbose, skip_memory_check=skip_memory_check)

    def dump_lls(
        self,
        directory: str | Path,
        *,
        slots: int | Sequence[int] | None = None,
        cells: int | Sequence[int] | Literal["median"] | None = None,
        num_slots: int | None = None,
        num_cells: int | None = None,
        verbose: bool = False,
        skip_memory_check: bool = False,
    ) -> SimResults:
        """Run downlink slots and export three LLS input files as NumPy and text.

        Writes uncompressed ``channel.npz`` and ``bfw.npz``, plus ``slot_config.txt``.
        Channels are the exact serving-link frequency-domain coefficients captured
        before estimation error. The text rows and beamforming matrices retain
        the actual completed schedules. Selecting
        cells retains the full network during simulation and exports channels
        for every UE attached to those cells, including unscheduled UEs.

        Channel arrays use keys ``slot_<slot>/ue_<ue>`` and shape
        ``(num_tx * num_rx, num_subcarriers)``, with Rx fastest in the row index.
        The band follows scheduled subcarriers in increasing frequency.
        Beamforming arrays use keys ``slot_<slot>/cell_<cell>`` and shape
        ``(num_prbgs * num_tx, N)``, with Tx fastest in the row index; columns
        follow scheduling-text rows, then layers, with zeros outside allocations.
        Both archives load with ``numpy.load(path, allow_pickle=False)``.

        Text columns are ``cell_num slot_num ue_ind mcs_ind layer_ind prb_st
        prb_len``. Cell, slot and UE IDs are global and one-based; MCS and PRB
        starts are zero-based. ``layer_ind`` is the layer count and ``prb_len``
        is the PRB count. Rows are ordered by cell, then slot.

        Archive metadata uses ``metadata/<name>`` keys, including selected
        ``slot_indices``, ``cell_indices`` and ``ue_indices``. Per-matrix keys
        ``metadata/<matrix key>/<name>`` hold channel ``serving_cell`` and
        signed propagation gain ``prop_loss_db``, or BFW ``layer_ue_indices``.
        Optional ``phy.downlink_fronthaul_ports``, ``phy.uplink_fronthaul_ports``
        and ``phy.srs_fronthaul_ports`` are exported as explicit target interface
        counts when configured; omitted values remain absent, without inference.
        These settings describe the LLS target and do not simulate a fronthaul split.
        Native channels exclude propagation gain; multiply by
        ``10 ** (prop_loss_db / 20)`` to include it. GPU3GPP already includes
        gain and records zero here. No additional transmit-power scaling is applied.

        Args:
            directory: New output directory; existing directories are rejected.
            slots: One-based slot index or sequence of indices to export;
                ``None`` exports all downlink slots, skipping uplink and special
                slots. Explicitly selected slots must be downlink slots.
            cells: One-based cell index or sequence, ``None`` for all cells, or
                ``"median"`` for the cell at the lower middle rank of total
                delivered bits across the full run, with cell ID breaking ties.
            num_slots: Number of wall-clock slots to simulate, including slots
                outside ``slots``; defaults to ``sim.num_slots``.
            num_cells: Export the first N cells; mutually exclusive with ``cells``.
            verbose: Show simulation progress and timing.
            skip_memory_check: Bypass simulation memory preflight checks.

        Returns:
            SimResults: Results for the entire simulated network, independent of
            the exported subset. Archive metadata records the selected global IDs.

        Raises:
            FileExistsError: The output directory already exists.
            TypeError: An index selector has an unsupported type.
            ValueError: A selector is invalid, channels are not sampled
                per subcarrier, the selection contains no downlink slots or
                explicitly includes non-downlink slots, or a precoder varies
                inside a scheduler PRBG and cannot be represented exactly.
            NotImplementedError: The simulation configuration is unsupported.
            MemoryError: Simulation preflight detects insufficient memory.
            OSError: Output files could not be written.
        """
        p = self.build_params(num_slots=num_slots)
        dump = _LlsDump(p, directory, slots=slots, cells=cells, num_cells=num_cells)
        with dump._collect():
            results = self._run(
                num_slots,
                verbose=verbose,
                skip_memory_check=skip_memory_check,
                downlink_observer=dump._capture,
                channel_observers=dict.fromkeys(
                    (slot - 1 for slot in dump.slots),
                    lambda slot, ues, channels: dump._capture_channels(
                        slot, ues, channels, self._require_drop("run").serving_cell
                    ),
                ),
            )
            dump._write(results, self._require_drop("run"))
        return results

    def _run(
        self,
        num_slots: int | None,
        *,
        verbose: bool,
        skip_memory_check: bool,
        downlink_observer: Callable[[int, LinkState], None] | None = None,
        channel_observers: Mapping[int, ChannelObserver] | None = None,
    ) -> SimResults:
        p = self.build_params(num_slots=num_slots)
        validate_public_run_config(p)
        if not skip_memory_check:
            self._check_run_memory(p, channel_state_allocated=self.drop is not None)

        if self.drop is None:
            if verbose:
                print("gen_drop …")  # noqa: T201
            self._gen_drop(seed=self.sim.seed, skip_memory_check=True, verbose=verbose, params=p)
        _progress = (lambda r: tqdm(r, desc="slots", unit="slot", leave=True)) if verbose else None
        channel_model = self._channel_model
        assert channel_model is not None
        results = run_attached_simulation(
            p,
            self._require_drop("run"),
            channel_model,
            generator=self._generator,
            stream_chunk=self._stream_chunk_override,
            progress=_progress,
            seed=self._seed,
            gen_drop_seconds=self._gen_drop_seconds,
            downlink_observer=downlink_observer,
            channel_observers=channel_observers,
        )

        assert results.run_seconds is not None
        self._run_seconds = results.run_seconds
        if verbose:
            print(  # noqa: T201
                f"slot loop done  "
                f"({self._run_seconds:.1f}s, {self._run_seconds / p.num_slots:.2f}s/slot)"
            )

        return results

    def plot_ues(self, *, color_by: str = "sinr", ax: Axes | None = None) -> Axes:
        """Scatter all UEs colored by a per-UE metric.

        Args:
            color_by: `"sinr"` for geometry SINR in dB or `"pathloss"` for
                serving-cell path loss in dB.
            ax: Optional existing matplotlib `Axes`.

        Returns:
            The matplotlib axes containing the UEs.

        Raises:
            SimError: If `gen_drop()` has not been called yet.
        """
        drop = self._require_drop("plot_ues")

        if color_by == "sinr":
            values = drop.geometry_sinr
        elif color_by == "pathloss":
            # Use coupling loss (= prop_loss + 10log10|H|²): the backend-agnostic
            # path metric. gpu3gpp folds path loss into H, so its prop_loss is zero.
            loss = drop.coupling_loss if drop.coupling_loss is not None else drop.prop_loss
            num_ues = loss.shape[1]
            idx = torch.arange(num_ues, device=loss.device)
            values = loss[drop.serving_cell, idx]
        else:
            raise ValueError(f"color_by must be 'sinr' or 'pathloss', got {color_by!r}")

        scene = self._placement_scene
        assert scene is not None
        return _viz.plot_ues_colored(scene, values, color_by=color_by, ax=ax)

    def plot_snr_cdf(self, *, ax: Axes | None = None, label: str | None = None) -> Axes:
        """Plot an empirical CDF of initial per-UE geometry SNR.

        Args:
            ax: Existing matplotlib Axes, or None to create one plot.
            label: Legend label with the UE count appended; defaults to "Channel drop".

        Returns:
            Matplotlib Axes containing the CDF of stored SNR values in dB,
            with one equally weighted sample per UE. Existing curves are retained.

        Raises:
            SimError: ``gen_drop()`` has not been called yet.
            TypeError: ax is not a matplotlib Axes.
            ValueError: The stored SNR samples are empty, nonfinite or malformed.
        """
        drop = self._require_drop("plot_snr_cdf")
        return _viz.plot_channel_distribution(
            drop.geometry_snr, metric="SNR", kind="cdf", ax=ax, label=label
        )

    def plot_snr_hist(
        self,
        *,
        bins: int | str | Sequence[float] = 20,
        ax: Axes | None = None,
        label: str | None = None,
    ) -> Axes:
        """Plot a histogram of initial per-UE geometry SNR.

        Args:
            bins: Histogram bin count, bin edges in dB, or a NumPy binning
                strategy such as "auto"; defaults to 20.
            ax: Existing matplotlib Axes, or None to create one plot.
            label: Legend label with the UE count appended; defaults to "Channel drop".

        Returns:
            Matplotlib Axes containing UE counts per bin of stored SNR values
            in dB. Existing plots are retained.

        Raises:
            SimError: ``gen_drop()`` has not been called yet.
            TypeError: ax is not a matplotlib Axes or bins have an invalid type.
            ValueError: The stored SNR samples or histogram bins are invalid.
        """
        drop = self._require_drop("plot_snr_hist")
        return _viz.plot_channel_distribution(
            drop.geometry_snr, metric="SNR", kind="hist", ax=ax, label=label, bins=bins
        )

    def plot_sinr_cdf(self, *, ax: Axes | None = None, label: str | None = None) -> Axes:
        """Plot an empirical CDF of initial per-UE geometry SINR.

        Args:
            ax: Existing matplotlib Axes, or None to create one plot.
            label: Legend label with the UE count appended; defaults to "Channel drop".

        Returns:
            Matplotlib Axes containing the CDF of stored SINR values in dB,
            with one equally weighted sample per UE. Existing curves are retained.

        Raises:
            SimError: ``gen_drop()`` has not been called yet.
            TypeError: ax is not a matplotlib Axes.
            ValueError: The stored SINR samples are empty, nonfinite or malformed.
        """
        drop = self._require_drop("plot_sinr_cdf")
        return _viz.plot_channel_distribution(
            drop.geometry_sinr, metric="SINR", kind="cdf", ax=ax, label=label
        )

    def plot_sinr_hist(
        self,
        *,
        bins: int | str | Sequence[float] = 20,
        ax: Axes | None = None,
        label: str | None = None,
    ) -> Axes:
        """Plot a histogram of initial per-UE geometry SINR.

        Args:
            bins: Histogram bin count, bin edges in dB, or a NumPy binning
                strategy such as "auto"; defaults to 20.
            ax: Existing matplotlib Axes, or None to create one plot.
            label: Legend label with the UE count appended; defaults to "Channel drop".

        Returns:
            Matplotlib Axes containing UE counts per bin of stored SINR values
            in dB. Existing plots are retained.

        Raises:
            SimError: ``gen_drop()`` has not been called yet.
            TypeError: ax is not a matplotlib Axes or bins have an invalid type.
            ValueError: The stored SINR samples or histogram bins are invalid.
        """
        drop = self._require_drop("plot_sinr_hist")
        return _viz.plot_channel_distribution(
            drop.geometry_sinr, metric="SINR", kind="hist", ax=ax, label=label, bins=bins
        )

    def plot_channel_drop(self, ue_id: int, *, ax: Axes | None = None) -> Figure:
        """Three-panel figure showing the per-drop channel for one UE.

        Args:
            ue_id: Zero-based UE index.
            ax: Unused; retained for API consistency.

        Returns:
            The three-panel matplotlib figure.

        Raises:
            SimError: If `gen_drop()` has not been called yet.
        """
        drop = self._require_drop("plot_channel_drop")
        # H is released after the warmup; regenerate slot 1 if it has gone.
        if drop.H:
            h_ue = drop.H[ue_id]
        else:
            channel_model = self._channel_model
            assert channel_model is not None
            h_ue = channel_model.gen_slot(drop.states, 1)[ue_id]
        return _viz.plot_channel(h_ue, int(drop.serving_cell[ue_id]), ue_id=ue_id)

    def plot_channel_slot(self, ue_id: int, slot: int, *, ax: Axes | None = None) -> Figure:
        """Three-panel figure showing the Doppler-evolved channel at a given slot.

        Args:
            ue_id: Zero-based UE index.
            slot: One-based slot index.
            ax: Unused; retained for API consistency.

        Returns:
            The three-panel matplotlib figure.

        Raises:
            SimError: If `gen_drop()` has not been called yet.
        """
        drop = self._require_drop("plot_channel_slot")
        channel_model = self._channel_model
        assert channel_model is not None
        h_ue = channel_model.gen_slot(drop.states, slot)[ue_id]
        return _viz.plot_channel(
            h_ue,
            int(drop.serving_cell[ue_id]),
            ue_id=ue_id,
            title=f"UE {ue_id} — slot {slot} (Doppler)",
        )

    # ------------------------------------------------------------------ #
    # Private helpers                                                      #
    # ------------------------------------------------------------------ #

    def _require_drop(self, method: str) -> ChannelDrop:
        """Raise `SimError` if no drop has been generated yet."""
        if self.drop is None:
            raise SimError(f"{method}() requires a channel drop — call gen_drop() first.")
        return self.drop

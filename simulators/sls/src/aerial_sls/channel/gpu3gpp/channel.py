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

"""TR 38.901 channel model backed by NVIDIA ``gpu3gppchan``.

The returned CFR already includes path loss, shadowing, antenna patterns, and
small-scale fading, so ``prop_loss`` is zero. Subcarrier mode emits ``size_fft``
bins; PRB/PRBG modes slice the backend grid to ``n_freq``. BS elements represent
virtualized TXRU ports, making the CFR axes map directly to ``(num_rx, num_tx)``.
Positions use the simulator's global metric frame and antenna angles are degrees.
UE speed is floored above zero because the backend divides by it for Doppler.
"""

from __future__ import annotations

import contextlib
import ctypes
import importlib
import math
import os
import sys
from collections.abc import Generator, Iterator
from dataclasses import dataclass
from types import ModuleType
from typing import Protocol

import torch

from ...geometry.ue import UePlacement
from ...memory import (
    MEMORY_SAFETY_FACTOR,
    check_host_allocation,
    choose_chunk,
    chunk_budget_bytes,
    complex_itemsize,
    per_ue_channel_bytes,
    per_ue_chunk_bytes,
)
from ...sim_params import SimParams
from ..model import ChannelDrop, ChannelModel, _compute_attach_fields

__all__ = ["Gpu3gppChannel"]

_INSTALL_HINT = (
    "gpu3gppchan is not importable. Install the project dependencies: "
    "uv sync (requires Linux or Windows and a compatible CUDA GPU)."
)

#: A vanishing UE speed makes gpu3gppchan's Doppler divide by zero (-> NaN CFR);
#: floor the speed at this many m/s.
_MIN_SPEED_MS = 1e-2

# TR 38.901 clause 7.4.3.1 selects Table 7.4.3-3 below 6 GHz and Table 7.4.3-2 otherwise.
_O2I_HALF_LOW_HALF_HIGH_LOSS = 2
_O2I_SUB6_MODEL = 4
_SUB6_FREQUENCY_GHZ = 6.0


def _flush_c_stdio() -> None:
    """Flush C stdio using the platform runtime, tolerating missing CRT access."""
    try:
        if sys.platform == "win32":
            ctypes.cdll.msvcrt.fflush(None)
        else:
            ctypes.CDLL(None).fflush(None)
    except (OSError, AttributeError):  # pragma: no cover - platform-dependent
        pass


@contextlib.contextmanager
def _suppress_c_stdout() -> Generator[None]:
    """Redirect the backend's unconditional C-level debug output to devnull."""
    # C printf writes to fd 1 even when Python replaces sys.stdout (for example,
    # in Jupyter), so redirect the descriptor directly.
    fd = 1
    saved = os.dup(fd)
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, fd)
        yield
    finally:
        # Flush before restoring stdout so buffered extension output stays hidden.
        _flush_c_stdio()
        os.dup2(saved, fd)
        os.close(saved)
        os.close(devnull)


def _require_gpu3gpp() -> ModuleType:
    """Return ``gpu3gppchan`` or raise an actionable :class:`ImportError`."""
    try:
        return importlib.import_module("gpu3gppchan")
    except ImportError as exc:
        raise ImportError(_INSTALL_HINT) from exc


def _require_cupy() -> ModuleType:
    """Return CuPy, preserving its standard missing-module error when absent."""
    return importlib.import_module("cupy")


def _ue_speed_ms(p: SimParams, is_outdoor: torch.Tensor) -> torch.Tensor:
    """Per-UE speed [m/s], floored at :data:`_MIN_SPEED_MS`.

    Args:
        p: Simulation parameters. ``ue_speed_kmh`` is one speed for every UE, or
            ``[indoor, outdoor]`` speeds.
        is_outdoor: Bool tensor of shape ``(num_ues,)``, true for outdoor UEs.

    Returns:
        Float64 CPU tensor of shape ``(num_ues,)`` with each UE's speed in m/s.

    Raises:
        ValueError: If ``ue_speed_kmh`` is a sequence whose length is not 1 or 2.
    """
    spd = p.ue_speed_kmh
    if isinstance(spd, (tuple, list)):
        if len(spd) not in (1, 2):
            raise ValueError(f"ue_speed_kmh must have length 1 or 2, got {len(spd)}.")
        indoor_outdoor_kmh = [float(spd[0]), float(spd[-1])]
    else:
        indoor_outdoor_kmh = [float(spd), float(spd)]
    kmh = torch.tensor(indoor_outdoor_kmh, dtype=torch.float64, device="cpu")
    speed = kmh[is_outdoor.to(device="cpu", dtype=torch.long)] * 1000.0 / 3600.0
    return speed.clamp_min(_MIN_SPEED_MS)


def _draw_ut_bearing_and_direction(
    num_ues: int, generator: torch.Generator | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw each UT's array bearing and direction of motion (TR 38.901 §7.5 steps 1e-1f).

    The bearing follows TR 38.901 Table 7.8-2 and the direction of motion is
    isotropic in the horizontal plane. The two are independent, as in the native
    backend.

    Args:
        num_ues: Number of UEs in the drop.
        generator: Drop generator on CPU; ``None`` uses torch's global RNG.

    Returns:
        ``(bearing_deg, direction_rad)``, each a float64 CPU tensor of shape
        ``(num_ues,)``: the bearing uniform on ``[0, 360)`` degrees and the
        direction of motion uniform on ``[0, 2*pi)`` radians, both measured from
        the global +x axis.
    """
    u = torch.rand(2, num_ues, generator=generator, dtype=torch.float64, device="cpu")
    return 360.0 * u[0], 2.0 * math.pi * u[1]


class _AntennaPanel(Protocol):
    n_ant: int
    ant_size: list[int]
    ant_spacing: list[float]
    ant_polar_angles: list[float]
    ant_model: int
    antenna_virtual_enable: int
    antenna_virtual_size: list[int]
    antenna_virtual_steering_deg: list[float]
    antenna_virtual_coe: list[float]
    n_ant_port: int


class _SystemConfig(Protocol):
    n_site: int
    n_sector_per_site: int
    n_ut: int
    enable_ue_mobility_wraparound: int
    enable_st_mobility_wraparound: int
    o2i_building_penetr_loss_ind: int
    force_los_prob: list[float]
    disable_small_scale_fading: int


class _SimulationConfig(Protocol):
    run_mode: int
    internal_memory_mode: int
    cpu_only_mode: int
    n_prb: int
    n_prbg: int
    fft_size: int
    freq_convert_type: int


class _UserConfig(Protocol):
    ant_panel_orientation: list[float]
    velocity: list[float]
    outdoor_ind: int


class _ExternalConfig(Protocol):
    cell_config: list
    ut_config: list[_UserConfig]
    ant_panel_config: list[_AntennaPanel]


class _StatisticalChannel(Protocol):
    def run(
        self,
        *,
        ref_time: float,
        continuous_fading: int,
        active_cell: list[int],
        active_ut: list[list[int]],
        cfr_sc: list | None = None,
        cfr_prbg: list | None = None,
    ) -> None: ...


@dataclass
class _Gpu3gppDropState:
    """Shared per-drop bookkeeping the per-slot regeneration reads.

    One instance is created per :meth:`Gpu3gppChannel.gen_drop` and referenced by
    every ``states[ue][ic]`` entry, so :meth:`Gpu3gppChannel.gen_slot` (which only
    receives ``states``) can drive the same gpu3gpp model.
    """

    chan: _StatisticalChannel  # gpu3gppchan.StatisticalChannel (the large-scale model)
    num_cells: int
    num_ues: int
    size_fft: int
    num_rx: int
    num_tx: int
    n_bs_ant: int
    n_ut_ant: int
    active_cell: list[int]
    n_freq: int  # emitted H frequency axis length (size_fft or scheduled-band samples)
    granularity: str  # "subcarrier" | "prb" | "prbg" — selects run_mode and chan.run() kwarg
    n_prbg_full: int  # raw gpu3gpp frequency axis (size_fft or scheduled-band samples)
    prbg_slice: slice  # raw output frequency slice, with no additional guard offset
    cid_of_ic: tuple[int, ...] = ()  # our sector-major cell index -> gpu3gpp site-major cid
    cfr_buf: list | None = None  # cupy CFR output buffers, allocated once and reused
    cfr_rows: int = 0  # first-dim of cfr_buf; buffers are reallocated when it changes
    chunk: int = 0  # auto-sized UE chunk, resolved once per drop (0 = not yet resolved)


_RAND_SEED_MAX = 2**31 - 1
_UINT64_MASK = 2**64 - 1
# Constants of the splitmix64 reference implementation, https://prng.di.unimi.it/splitmix64.c.
_SPLITMIX64_INCREMENT = 0x9E3779B97F4A7C15
_SPLITMIX64_MULTIPLIER_1 = 0xBF58476D1CE4E5B9
_SPLITMIX64_MULTIPLIER_2 = 0x94D049BB133111EB


def _splitmix64(x: int) -> int:
    """Return the splitmix64 hash of ``x`` as an unsigned 64-bit integer.

    splitmix64 is a standard 64-bit integer mixer: inputs that are close together,
    or a round number apart, map to unrelated outputs.
    """
    z = (x + _SPLITMIX64_INCREMENT) & _UINT64_MASK
    z = ((z ^ (z >> 30)) * _SPLITMIX64_MULTIPLIER_1) & _UINT64_MASK
    z = ((z ^ (z >> 27)) * _SPLITMIX64_MULTIPLIER_2) & _UINT64_MASK
    return z ^ (z >> 31)


def _rand_seed_from(generator: torch.Generator | None) -> int:
    """gpu3gpp ``rand_seed`` for this drop, mirroring the backend-agnostic contract.

    A seeded drop must be reproducible and two different seeds must decorrelate.
    gpu3gppchan 0.1.6 seeded its curand state for thread ``tid`` with
    ``rand_seed + 1000 * tid``, so seeds that differ by a multiple of 1000 shared
    shifted random streams. The drop seed is therefore hashed with splitmix64, which
    spreads nearby or round seeds over the whole range whatever the stream layout.
    An unseeded drop must vary run to run, which means seeding a local generator
    rather than letting gpu3gpp fall back to its default of 0 -- that default is
    what froze every drop onto a single shadow-fading realization.
    """
    seed = (
        generator.initial_seed() if generator is not None else torch.Generator(device="cpu").seed()
    )
    return _splitmix64(int(seed) & _UINT64_MASK) % _RAND_SEED_MAX


def _build_antenna_panels(
    gpu3gpp: ModuleType, p: SimParams
) -> tuple[_AntennaPanel, _AntennaPanel, int, int]:
    """Build backend antenna panels and return their CFR port counts."""
    bs_m = int(p.antenna_bs.num_m)
    bs_n = int(p.antenna_bs.num_n)
    bs_p = int(p.antenna_bs.num_p)
    ut_m = int(p.antenna_ue.num_m)
    ut_n = int(p.antenna_ue.num_n)
    ut_p = int(p.antenna_ue.num_p)
    n_bs_ant = bs_m * bs_n * bs_p
    n_ut_ant = ut_m * ut_n * ut_p
    n_bs_ports = n_bs_ant // (int(p.subarray_v) * int(p.subarray_h))
    if n_bs_ports != p.num_tx or n_ut_ant != p.num_rx:
        raise ValueError(
            "gpu3gpp antenna mapping mismatch: BS panel "
            f"{bs_m}x{bs_n}x{bs_p} with {p.subarray_v}x{p.subarray_h} subarrays "
            f"gives {n_bs_ports} ports (expected num_tx={p.num_tx}), "
            f"UE panel {ut_m}x{ut_n}x{ut_p}={n_ut_ant} (expected num_rx={p.num_rx})."
        )
    bs_panel = gpu3gpp.AntPanelConfig(
        n_ant=n_bs_ant,
        ant_size=[1, 1, bs_m, bs_n, bs_p],
        ant_spacing=[2.5, 2.5, float(p.antenna_bs.sp_h), float(p.antenna_bs.sp_v)],
        ant_polar_angles=[45.0, -45.0],
        ant_model=1,
    )
    if int(p.subarray_v) > 1 or int(p.subarray_h) > 1:
        bs_panel.antenna_virtual_enable = 1
        bs_panel.antenna_virtual_size = [
            1,
            1,
            bs_m // int(p.subarray_v),
            bs_n // int(p.subarray_h),
            bs_p,
        ]
        bs_panel.n_ant_port = n_bs_ports
        bs_panel.antenna_virtual_steering_deg = [0.0, 0.0]
        bs_panel.antenna_virtual_coe = []
    ut_panel = gpu3gpp.AntPanelConfig(
        n_ant=n_ut_ant,
        ant_size=[1, 1, ut_m, ut_n, ut_p],
        ant_spacing=[2.5, 2.5, float(p.antenna_ue.sp_h), float(p.antenna_ue.sp_v)],
        ant_polar_angles=[0.0, 90.0],
        ant_model=0,
    )
    return bs_panel, ut_panel, n_bs_ports, n_ut_ant


def _build_system_config(gpu3gpp: ModuleType, p: SimParams, scenario: str) -> _SystemConfig:
    """Build the backend system-level config: layout, wraparound and O2I model."""
    scenario_map = {"UMa": gpu3gpp.Scenario.UMa, "UMi": gpu3gpp.Scenario.UMi}
    if scenario not in scenario_map:  # pragma: no cover - guarded in gen_drop
        raise NotImplementedError(f"scenario {scenario!r} unsupported")
    system_config = gpu3gpp.SystemLevelConfig(
        scenario=scenario_map[scenario],
        n_site=int(p.num_sites),
        n_sector_per_site=int(p.num_cells_site),
        n_ut=int(p.num_ues),
        isd=float(p.isd),
    )
    system_config.enable_st_mobility_wraparound = 0
    system_config.enable_ue_mobility_wraparound = int(p.wrap_around)
    # gpu3gpp defaults to indicator 1, which puts every indoor UE in a low-loss building.
    system_config.o2i_building_penetr_loss_ind = _o2i_building_loss_indicator(
        float(p.carrier_frequency_ghz)
    )
    return system_config


def _o2i_building_loss_indicator(carrier_frequency_ghz: float) -> int:
    """Return the gpu3gpp O2I building-loss indicator that matches the native backend.

    TR 38.901 clause 7.4.3.1 says Table 7.4.3-3 should be used for UMa and UMi
    single-frequency simulations below 6 GHz. From 6 GHz up, indoor UEs are in
    low-loss or high-loss buildings with equal probability.

    Args:
        carrier_frequency_ghz: Carrier frequency in GHz.

    Returns:
        ``4`` (Table 7.4.3-3) below 6 GHz, otherwise ``2`` (50% low-loss,
        50% high-loss).
    """
    if carrier_frequency_ghz < _SUB6_FREQUENCY_GHZ:
        return _O2I_SUB6_MODEL
    return _O2I_HALF_LOW_HALF_HIGH_LOSS


class Gpu3gppChannel(ChannelModel):
    """gpu3gppchan-based TR 38.901 channel model (CUDA, ``UMa``/``UMi``).

    Args:
        p: Derived simulation parameters.
        scenario: TR 38.901 scenario name (``"UMa"`` or ``"UMi"``).

    Raises:
        ImportError: if the ``gpu3gppchan`` package is not importable.
    """

    #: Scenarios wired end-to-end; everything else raises NotImplementedError.
    _RUNNABLE: frozenset[str] = frozenset({"UMa", "UMi"})

    def __init__(self, p: SimParams, scenario: str) -> None:
        """Store parameters; use :meth:`from_params` to construct safely."""
        self._p = p
        self._runtime = p.runtime
        self._compute_device = (
            p.runtime.device.index
            if p.runtime.device.type == "cuda"
            else (torch.cuda.current_device() if torch.cuda.is_available() else 0)
        )
        self._scenario = scenario
        self._state: _Gpu3gppDropState | None = None

    @classmethod
    def from_params(cls, p: SimParams) -> Gpu3gppChannel:
        """Construct for the scenario declared in ``p.channel_model``."""
        scenario = p.channel_model or "UMa"
        return cls.for_scenario(scenario, p)

    @classmethod
    def for_scenario(cls, scenario: str, p: SimParams) -> Gpu3gppChannel:
        """Construct for an explicit scenario, failing loudly if gpu3gpp is missing."""
        _require_gpu3gpp()
        return cls(p, scenario)

    # ------------------------------------------------------------------ #
    # Geometry / config construction
    # ------------------------------------------------------------------ #
    def _build_configs(
        self,
        ue_placement: UePlacement,
        bs_position: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[_SimulationConfig, _SystemConfig, object, _ExternalConfig, int, int, int, list[int]]:
        """Build the gpu3gpp config objects from our geometry + antenna layout.

        ``generator`` draws each UT's bearing and direction of motion.

        Returns ``(sim_config, system_config, link_config, external_config,
        n_bs_ant, n_ut_ant, n_prbg_cfg)``.
        """
        gpu3gpp = _require_gpu3gpp()
        p = self._p
        num_cells = int(p.num_cells)
        num_sites = int(p.num_sites)
        num_ues = int(p.num_ues)
        ncs = int(p.num_cells_site)
        size_fft = int(p.size_fft)

        system_config = _build_system_config(gpu3gpp, p, self._scenario)

        # GPU3GPP projects the physical BS elements into the configured TXRU ports.
        bs_panel, ut_panel, n_bs_ant, n_ut_ant = _build_antenna_panels(gpu3gpp, p)

        # --- cells: our ordering is cell = site + num_sites*cellInSite -------
        bores = p.antenna_bs.boresight_deg
        downtilt = float(p.antenna_bs.tilt_deg or 0.0)
        # gpu3gpp derives the site from the cell id as ``cid / n_sector_per_site``
        # (sls_chan_topology.cu) and indexes link parameters by that derived site,
        # so cids must be SITE-MAJOR. Our own cell index is sector-major, hence the
        # explicit ic -> cid permutation, which _run_cfr undoes on the output.
        cells: list = [None] * num_cells
        cid_of_ic: list[int] = []
        for ic in range(num_cells):
            site = ic % num_sites
            cell_in_site = ic // num_sites
            cid = site * ncs + cell_in_site
            cid_of_ic.append(cid)
            loc = gpu3gpp.Coordinate(
                float(bs_position[site, 0]),
                float(bs_position[site, 1]),
                float(p.site_height),
            )
            cells[cid] = gpu3gpp.CellParam(
                cid=cid,
                site_id=site,
                loc=loc,
                ant_panel_idx=0,
                # gpu3gpp's field is (theta, phi, slant): theta is the mechanical
                # downtilt, phi the boresight azimuth. Not (azimuth, downtilt).
                ant_panel_orientation=[downtilt, float(bores[cell_in_site]), 0.0],
            )

        # --- UEs: flatten convention u = ue_in_cell + numUEsCell*cell --------
        ue_flat = ue_placement.ue_position.transpose(0, 1).reshape(-1)
        z = ue_placement.ue_position_zaxis[0]
        outdoor = ue_placement.is_ue_outdoor[0]
        speed = _ue_speed_ms(p, outdoor)
        bearing_deg, direction_rad = _draw_ut_bearing_and_direction(num_ues, generator)
        vel_x = (speed * torch.cos(direction_rad)).tolist()
        vel_y = (speed * torch.sin(direction_rad)).tolist()
        bearing = bearing_deg.tolist()
        uts: list = []
        for u in range(num_ues):
            loc = gpu3gpp.Coordinate(
                float(ue_flat[u].real),
                float(ue_flat[u].imag),
                float(z[u]),
            )
            uts.append(
                gpu3gpp.UtParamCfg(
                    uid=u,
                    loc=loc,
                    outdoor_ind=int(outdoor[u]),
                    ant_panel_idx=1,
                    # gpu3gpp's UT orientation is (zenith, bearing, slant); zenith 90 is horizontal.
                    ant_panel_orientation=[90.0, bearing[u], 0.0],
                    velocity=[vel_x[u], vel_y[u], 0.0],
                )
            )

        gran = getattr(p, "freq_granularity", "subcarrier")
        if gran == "subcarrier":
            run_mode = 4
            n_prbg_cfg = int(p.max_rbs_allowed)
            n_prb_cfg = int(p.max_rbs_allowed)
            converter_size = size_fft
        else:  # prb / prbg -> CIR + CFR(PRBG)
            run_mode = 1
            n_prbg_cfg = int(p.n_freq)
            n_prb_cfg = int(p.max_rbs_scheduled)
            # Mode 1 centres against fft_size and extends its final group to that boundary.
            converter_size = 12 * n_prb_cfg

        sim_config = gpu3gpp.SimConfig(
            link_sim_ind=0,
            center_freq_hz=float(p.carrier_frequency_ghz) * 1e9,
            bandwidth_hz=float(p.bw_dl_mhz) * 1e6,
            sc_spacing_hz=float(p.scs_khz) * 1e3,
            fft_size=converter_size,
            n_prb=n_prb_cfg,
            n_prbg=n_prbg_cfg,
            n_snapshot_per_slot=1,
            run_mode=run_mode,  # 4=CFR all subcarriers; 1=CIR+CFR(PRBG)
            internal_memory_mode=1,
            freq_convert_type=1,
            sc_sampling=1,
            proc_sig_freq=0,
            optional_cfr_dim=0,
            cpu_only_mode=0,
        )
        link_config = gpu3gpp.LinkLevelConfig(fast_fading_type=0)
        external_config = gpu3gpp.ExternalConfig(
            cell_config=cells, ut_config=uts, ant_panel_config=[bs_panel, ut_panel]
        )
        return (
            sim_config,
            system_config,
            link_config,
            external_config,
            n_bs_ant,
            n_ut_ant,
            n_prbg_cfg,
            cid_of_ic,
        )

    # ------------------------------------------------------------------ #
    # Per-slot CFR -> H
    # ------------------------------------------------------------------ #
    def _cfr_buffers(self, st: _Gpu3gppDropState, n_rows: int) -> list:
        """Return zeroed per-cell CFR buffers with ``n_rows`` UE rows."""
        cp = _require_cupy()
        with torch.cuda.device(self._compute_device), cp.cuda.Device(self._compute_device):
            if st.cfr_buf is None or st.cfr_rows != n_rows:
                st.cfr_buf = None  # drop the old set before allocating the new one
                st.cfr_buf = [
                    cp.zeros(
                        (n_rows, 1, st.n_ut_ant, st.n_bs_ant, st.n_prbg_full),
                        dtype=cp.complex64,
                    )
                    for _ in range(st.num_cells)
                ]
                st.cfr_rows = n_rows
            else:
                for buf in st.cfr_buf:
                    buf.fill(0)
            return st.cfr_buf

    def _run_cfr(
        self,
        st: _Gpu3gppDropState,
        ref_time: float,
        ue_ids: list[int],
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Generate CFR rows for the absolute indices in ``ue_ids``."""
        cp = _require_cupy()
        with torch.cuda.device(self._compute_device), cp.cuda.Device(self._compute_device):
            n_rows = len(ue_ids)
            bufs = self._cfr_buffers(st, n_rows)
            kwarg = "cfr_sc" if st.granularity == "subcarrier" else "cfr_prbg"
            with _suppress_c_stdout():
                st.chan.run(
                    ref_time=ref_time,
                    continuous_fading=1,
                    active_cell=st.active_cell,
                    active_ut=[list(ue_ids) for _ in range(st.num_cells)],
                    **{kwarg: bufs},
                )
            cp.cuda.get_current_stream().synchronize()

            if out is None:
                out = torch.empty(
                    n_rows,
                    st.num_cells,
                    st.n_freq,
                    st.num_rx,
                    st.num_tx,
                    dtype=self._runtime.complex_dtype,
                    device=self._runtime.device,
                )
            for ic in range(st.num_cells):
                # gpu3gpp writes buffer slot i for active_cell[i] (copyContiguousToPerCell
                # loops over the active list by position, not by cid). We pass
                # active_cell = range(num_cells), so slot == cid, and cid is site-major
                # while our own cell index is sector-major -- hence the permutation.
                # bufs[cid]: (n_ut, 1, n_ut_ant=Rx, n_bs_ant=Tx, n_axis) complex64 on GPU.
                cell_cfr = torch.from_dlpack(bufs[st.cid_of_ic[ic] if st.cid_of_ic else ic])
                sliced = cell_cfr[:n_rows, 0, :, :, st.prbg_slice]  # (n_ut, Rx, Tx, n_freq)
                # (n_ut, Rx, Tx, n_freq) -> (n_ut, n_freq, Rx, Tx); the assignment does the
                # dtype/device conversion in one copy, with no full-size temporary.
                out[:, ic] = sliced.permute(0, 3, 1, 2)
            return out

    # ------------------------------------------------------------------ #
    # ChannelModel interface
    # ------------------------------------------------------------------ #
    def gen_drop(
        self,
        ue_placement: UePlacement,
        bs_position: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
        keep_channel: bool = False,
    ) -> ChannelDrop:
        """Steps 2-9 via gpu3gpp: large-scale setup + slot-0 CFR for all UEs.

        Args:
            ue_placement: UE positions/geometry from
                :func:`~aerial_sls.geometry.ue.place_user_equipment`.
            bs_position: real BS site positions, shape ``(numSites, 2)``.
            generator: CPU generator that draws each UT's bearing and direction
                of motion, even when the simulation runs on CUDA, and seeds
                gpu3gpp's own RNG (see :func:`_rand_seed_from`); gpu3gpp draws its
                shadow fading and LOS state internally rather than from this
                generator, so only the seed crosses over for those.
            keep_channel: retain the full per-UE channel instead of streaming it.

        Returns:
            :class:`ChannelDrop` with zero ``prop_loss`` (folded into H) and slot
            states. ``H`` is empty unless ``keep_channel=True``.

        Raises:
            NotImplementedError: if the scenario is not runnable (only UMa/UMi).
            MemoryError: if a requested dense channel will not fit.
        """
        if self._scenario not in self._RUNNABLE:
            raise NotImplementedError(
                f"{self._scenario!r} channel model is not wired through the gpu3gpp "
                "backend. Runnable scenarios: 'UMa', 'UMi'."
            )
        p = self._p
        sim_c, sys_c, link_c, ext_c, n_bs_ant, n_ut_ant, n_prbg_cfg, cid_of_ic = (
            self._build_configs(ue_placement, bs_position, generator=generator)
        )

        # Coarse CFR samples cover the centred scheduled band without extra edge PRBs.
        gran = getattr(p, "freq_granularity", "subcarrier")
        if gran == "subcarrier":
            n_freq = int(p.size_fft)
            n_prbg_full = int(p.size_fft)
            prbg_slice = slice(0, int(p.size_fft))
        else:
            n_prbg_full = n_prbg_cfg
            n_freq = int(p.n_freq)
            prbg_slice = slice(0, n_freq)
        # gpu3gpp draws shadow fading and the per-link LOS state with its own RNG, and
        # ``rand_seed`` defaults to 0 -- so leaving it out replays ONE frozen realisation
        # for every drop. That realisation is not zero-mean (per-site offsets spanning
        # -2.7..+1.6 dB here), which reads as a systematic level difference against any
        # other backend. Feed it the drop's seed so successive drops decorrelate.
        with (
            torch.cuda.device(self._compute_device),
            _require_cupy().cuda.Device(self._compute_device),
        ):
            chan = _require_gpu3gpp().StatisticalChannel(
                sim_config=sim_c,
                system_level_config=sys_c,
                link_level_config=link_c,
                external_config=ext_c,
                rand_seed=_rand_seed_from(generator),
            )

        num_cells = int(p.num_cells)
        num_ues = int(p.num_ues)
        # Every UE needs every cell's CFR for inter-cell interference.
        active_cell = list(range(num_cells))

        st = _Gpu3gppDropState(
            chan=chan,
            num_cells=num_cells,
            num_ues=num_ues,
            size_fft=int(p.size_fft),
            num_rx=int(p.num_rx),
            num_tx=int(p.num_tx),
            n_bs_ant=n_bs_ant,
            n_ut_ant=n_ut_ant,
            active_cell=active_cell,
            n_freq=n_freq,
            granularity=gran,
            n_prbg_full=n_prbg_full,
            prbg_slice=prbg_slice,
            cid_of_ic=tuple(cid_of_ic),
        )
        self._state = st
        if keep_channel:
            # Retained chunk views add up to a dense channel; the CFR buffer is extra.
            self._check_dense_fits(
                st,
                "gen_drop(keep_channel=True)",
                extra_bytes=self._auto_chunk(st) * per_ue_channel_bytes(p),
            )

        states: list[list] = [[st] * num_cells for _ in range(num_ues)]
        # gpu3gpp's CFR is the full physical channel (pathloss + SF + antenna +
        # small-scale), so prop_loss is zero and the attach derives everything
        # from |H|^2.
        prop_loss = torch.zeros(
            num_cells, num_ues, dtype=self._runtime.real_dtype, device=self._runtime.device
        )

        H_list: list[torch.Tensor] = []

        def _chunks() -> Iterator[tuple[list[int], torch.Tensor]]:
            for ue_ids, h_chunk in self.gen_slot_chunks(states, islot=1):
                if keep_channel:
                    H_list.extend(h_chunk.unbind(0))
                yield ue_ids, h_chunk

        attach = _compute_attach_fields(p, _chunks(), prop_loss, states)
        return ChannelDrop(H=H_list, prop_loss=prop_loss, states=states, **attach)

    def _auto_chunk(self, st: _Gpu3gppDropState, *, use_cache: bool = True) -> int:
        """Choose a chunk from free VRAM, caching it for streaming calls."""
        if use_cache and st.chunk:
            return st.chunk

        p = self._p
        free, _total = torch.cuda.mem_get_info(self._compute_device)
        budget = chunk_budget_bytes(p, int(free), free_is_host_ram=False)
        size = choose_chunk(st.num_ues, per_ue_chunk_bytes(p), budget)
        if use_cache:
            st.chunk = size
        return size

    def release_buffers(self) -> None:
        """Drop the cupy CFR buffers so the pool can be reclaimed. Idempotent."""
        if self._state is not None:
            self._state.cfr_buf = None
            self._state.cfr_rows = 0

    def _ref_time(self, islot: int) -> float:
        """Return the coherence-block start time."""
        p = self._p
        coherence = max(1, int(p.channel_coherence_slots))
        return float((islot - 1) // coherence * coherence) * p.slot_duration

    def _chunk_bounds(self, st: _Gpu3gppDropState, chunk: int | None) -> Iterator[tuple[int, int]]:
        """Yield contiguous ascending ``(start, stop)`` UE ranges."""
        size = int(chunk) if chunk is not None else self._auto_chunk(st)
        size = max(1, min(size, st.num_ues))
        for start in range(0, st.num_ues, size):
            yield start, min(start + size, st.num_ues)

    def gen_slot_chunks(
        self, states: list[list], islot: int, *, chunk: int | None = None
    ) -> Iterator[tuple[list[int], torch.Tensor]]:
        """Yield ascending ``(ue_ids, H_chunk)`` batches for one slot."""
        st: _Gpu3gppDropState = states[0][0]
        ref_time = self._ref_time(islot)
        for start, stop in self._chunk_bounds(st, chunk):
            ue_ids = list(range(start, stop))
            yield ue_ids, self._run_cfr(st, ref_time, ue_ids)

    def _check_dense_fits(
        self, st: _Gpu3gppDropState, caller: str, *, extra_bytes: int = 0
    ) -> None:
        """Raise when an all-UE channel plus ``extra_bytes`` cannot fit."""
        nbytes = (
            st.num_ues
            * st.num_cells
            * st.n_freq
            * st.num_rx
            * st.num_tx
            * complex_itemsize(self._runtime)
        )
        need = nbytes + int(extra_bytes)
        if self._runtime.device.type == "cpu":
            check_host_allocation(need, context=f"gpu3gpp {caller} dense output")
            return
        free, _total = torch.cuda.mem_get_info(self._compute_device)
        if MEMORY_SAFETY_FACTOR * need <= free:
            return
        # Cached allocator blocks count as used in mem_get_info but are reusable.
        with torch.cuda.device(self._compute_device):
            torch.cuda.empty_cache()
        free, _total = torch.cuda.mem_get_info(self._compute_device)
        if MEMORY_SAFETY_FACTOR * need <= free:
            return
        raise MemoryError(
            f"gpu3gpp {caller} needs {need / 1e9:.1f} GB of GPU memory for one dense "
            f"{nbytes / 1e9:.1f} GB all-UE channel "
            f"(numUEs={st.num_ues}, numCells={st.num_cells}, n_freq={st.n_freq}, "
            f"numRx={st.num_rx}, numTx={st.num_tx}) but only {free / 1e9:.1f} GB is free. "
            "The pre-flight estimate covers the streaming run() path, "
            "which never materialises this channel. Options, largest effect first: "
            "freq_granularity='prbg' (far fewer frequency bins than subcarrier), "
            "lower [phy] bandwidth_mhz, reduce UEs/cells, or run on a larger-VRAM GPU. "
            "(torch.cuda.empty_cache() has already been tried: this is what the "
            "allocator can hand out, not merely what it has not reserved.) Code calling "
            "this directly can iterate gen_slot_chunks() instead and never build the "
            "tensor."
        )

    def gen_slot(self, states: list[list], islot: int) -> torch.Tensor:
        """Generate one dense all-UE channel, filling it in contiguous chunks."""
        st: _Gpu3gppDropState = states[0][0]
        self._check_dense_fits(st, "gen_slot")
        out = torch.empty(
            st.num_ues,
            st.num_cells,
            st.n_freq,
            st.num_rx,
            st.num_tx,
            dtype=self._runtime.complex_dtype,
            device=self._runtime.device,
        )
        ref_time = self._ref_time(islot)
        for start, stop in self._chunk_bounds(st, self._auto_chunk(st, use_cache=False)):
            # out[start:stop] is a view; out[ue_ids] with a list would not be.
            self._run_cfr(st, ref_time, list(range(start, stop)), out=out[start:stop])
        return out

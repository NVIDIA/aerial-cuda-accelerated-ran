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

"""Build derived simulation parameters from public configuration blocks.

Builds :class:`SimParams` from the user-facing config
blocks (Scene/Channel/Csi/Harq/Scheduler/Traffic/Phy), computing all the
fixed/derived quantities the downlink path consumes: antenna geometry, FFT
size, RB/allocation counts, subcarrier indices, noise floors, penetration
losses, HARQ/OLLA/scheduler constants, the CSI-RS codebook, and the
PHY-abstraction tables.

Feedback periods are resolved against the configured duplex frame. TDD
downlink runs may need uplink measurement inputs for SRS even when no uplink
payload is enabled. The engine validates supported run configurations before
channel generation.

Index convention: ``subcarrier_inds`` / ``subcarrier_inds_mid`` are stored
**0-based** (torch-native). Everything else is a plain numeric value.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from ..channel.backend import resolve_backend_name
from ..feedback.codebook import build_codebooks
from ..feedback.process import (
    CsiSource,
    FeedbackProcess,
    normalize_csi_processes,
)
from ..frame import simulation_mode_for, validate_tdd_pattern
from ..geometry.antenna import BS_BORESIGHTS_DEG, AntennaArray
from ..harq.params import HarqParams
from ..link_adaptation.olla import olla_from_target_bler
from ..phy import build_phy_params
from ..runtime import RuntimeContext
from ..scheduler.greedy.config import GreedyParameters, validate_srs_channel_config
from ..scheduler.model import SchedulerModel
from ..shared.linalg import interp1_linear
from ..sim_params import SimParams
from .phy import Phy
from .sim_config import SimConfig

if TYPE_CHECKING:
    from ..channel import Channel
    from ..feedback.codebook import Codebooks
    from ..harq import Harq
    from ..scheduler import Scheduler
    from ..traffic import Traffic
    from .csi import Csi
    from .scene import Scene

__all__ = ["build_params"]

#: ``scsKHz -> {bwDlMHz: maxRbsAllowed}`` — TS 38.101-1 Table 5.3.2-1, FR1.
#: 15 kHz stops at 50 MHz; wider carriers are not defined for that numerology.
_MAX_RBS_ALLOWED = {
    15: {5: 25, 10: 52, 15: 79, 20: 106, 25: 133, 30: 160, 40: 216, 50: 270},
    30: {
        5: 11,
        10: 24,
        15: 38,
        20: 51,
        25: 65,
        30: 78,
        40: 106,
        50: 133,
        60: 162,
        70: 189,
        80: 217,
        90: 245,
        100: 273,
    },
}

# scenario -> BS site height in m (lines 203-210).
_SITE_HEIGHT = {"UMa": 25.0, "UMi": 10.0}


@dataclass(frozen=True)
class _FeedbackSelection:
    """Resolved feedback processes and scheduler report sources."""

    processes: tuple[Csi, ...]
    dl_report_source: CsiSource | None
    ul_report_source: CsiSource | None
    legacy_csi: Csi
    beamforming_mode: int
    max_ue_rank: int


def _select_feedback(
    csi: Csi | Sequence[Csi], scheduler: Scheduler, direction: str
) -> _FeedbackSelection:
    """Resolve configured feedback processes into DL and UL scheduler sources."""
    processes = normalize_csi_processes(csi)
    configured = {process.type: process for process in processes}
    default_slots = {"csirs": ("D",), "srs": ("U",), "perfect": ("D", "U")}
    dl_sources = {
        source: process
        for source, process in configured.items()
        if "D" in (process.slot_types or default_slots[source])
    }
    ul_sources = {
        source: process
        for source, process in configured.items()
        if "U" in (process.slot_types or default_slots[source])
    }
    dl_source = (
        scheduler.resolve_report_source("dl", dl_sources) if direction in {"dl", "both"} else None
    )
    ul_source = (
        scheduler.resolve_report_source("ul", ul_sources) if direction in {"ul", "both"} else None
    )
    legacy_source = ul_source if direction == "ul" else dl_source
    assert legacy_source is not None
    legacy_csi = configured[legacy_source]
    return _FeedbackSelection(
        processes=processes,
        dl_report_source=dl_source,
        ul_report_source=ul_source,
        legacy_csi=legacy_csi,
        beamforming_mode=1 if legacy_csi.type == "srs" else 2,
        max_ue_rank=max(process.max_rank for process in processes),
    )


def _default_cqi_granularity(algorithm: str) -> str:
    """The CQI form an algorithm needs, when the config does not say.

    RAT 1 reports one wideband CQI per UE (`aerial_dl_scheduler_spec.pdf` §7.1),
    while `greedy` adapts per allocation and reads that axis directly. Deriving
    the form rather than defaulting it keeps either algorithm from silently
    receiving the other's.
    """
    return "wideband" if algorithm == "baseline" else "per_allocation"


def _resolve_feedback_timing(
    processes: tuple[Csi, ...],
    *,
    duplex: str,
    direction: str,
    tdd_pattern: str,
    slot_duration: float,
    algorithm: str,
) -> tuple[FeedbackProcess, ...]:
    """Resolve feedback availability against the active duplex frame."""
    if algorithm == "baseline" and any(
        process.type == "csirs" and process.cqi_granularity == "per_allocation"
        for process in processes
    ):
        raise ValueError(
            "the baseline scheduler requires wideband CSI-RS CQI; leave cqi_granularity unset "
            'or set it to "wideband"'
        )
    granularity = _default_cqi_granularity(algorithm)
    if duplex == "TDD":
        frame = validate_tdd_pattern(tdd_pattern, direction)
        return tuple(
            FeedbackProcess.from_config(
                process,
                slot_duration=slot_duration,
                frame=frame,
                default_cqi_granularity=granularity,
            )
            for process in processes
        )
    return tuple(
        FeedbackProcess.from_config(
            process,
            slot_duration=slot_duration,
            frame=tuple(
                (process.slot_types or (("U",) if process.type == "srs" else ("D",)))[0] * 10
            ),
            default_cqi_granularity=granularity,
        )
        for process in processes
    )


def _size_fft_for(max_rbs_allowed: int) -> int:
    """Smallest power-of-two FFT that holds the allowed RB subcarriers."""
    return 1 << (max_rbs_allowed * 12 - 1).bit_length()


def _slot_duration_for(scs_khz: int) -> float:
    """Slot duration [s] for a numerology: 1 ms at 15 kHz, halving per SCS doubling."""
    return 1e-03 * 15 / scs_khz


def _max_rbs_for(
    bw_dl_mhz: int, scheduler_allocation_size_rbs: int, scs_khz: int = Phy.subcarrier_spacing_khz
) -> tuple[int, int]:
    """``(maxRbsAllowed, maxRbsScheduled)`` for a bandwidth + allocation size.

    The scheduled total is whatever the allocation grid tiles, counted by
    `SchedulerModel.num_prbgs` so every policy and this builder
    share one rule. Any remainder is unreachable by a uniform grid and is
    reported through ``scaling_ratio_scheduler``.
    """
    allowed = _MAX_RBS_ALLOWED[scs_khz][bw_dl_mhz]
    num_prbgs = SchedulerModel.num_prbgs(allowed, scheduler_allocation_size_rbs)
    return allowed, num_prbgs * scheduler_allocation_size_rbs


def _noise_floor(scs_khz: float, noise_figure_db: float) -> float:
    """Per-subcarrier noise floor (linear): 10^(0.1*(-174 + 10log10(scs_Hz) + NF))."""
    return 10.0 ** (0.1 * (-174.0 + 10.0 * math.log10(scs_khz * 1e3) + noise_figure_db))


def _validate_config(
    scenario: str,
    bw_dl_mhz: int,
    scheduler_allocation_size_rbs: int,
    scs_khz: int,
    max_ue_rank: int,
) -> None:
    """Reject out-of-scope scenario / SCS / bandwidth / rank configurations.

    The BS panel is no longer checked here: MR !39 replaced the ``_VIRT_LENGTH``
    row-count table with ``scene.bs_subarray``, and ``_derive_antennas`` now
    validates the sub-array against the panel directly.
    """
    # Also checked in build_phy_params, which build_params skips when build_phy=False.
    if max_ue_rank not in (1, 2):
        raise NotImplementedError(
            f"csi.max_rank={max_ue_rank} unsupported: only rank-1 and rank-2 "
            "codebooks exist, so higher ranks inflate throughput."
        )
    if scenario not in _SITE_HEIGHT:
        raise NotImplementedError(
            f"scenario={scenario!r} unknown; only 'UMa'/'UMi' are in the "
            "parameter switch. Note: the downstream pathloss/channel code is "
            "UMa-only ('UMi' is 'to be added')."
        )
    if scs_khz not in _MAX_RBS_ALLOWED:
        raise NotImplementedError(
            f"subcarrier_spacing_khz={scs_khz} is not supported. "
            f"Supported: {sorted(_MAX_RBS_ALLOWED)}."
        )
    allowed_for_scs = _MAX_RBS_ALLOWED[scs_khz]
    if bw_dl_mhz not in allowed_for_scs:
        raise NotImplementedError(
            f"bandwidth_mhz={bw_dl_mhz} is not supported at {scs_khz} kHz SCS. "
            f"Supported (FR1, {scs_khz} kHz): {sorted(allowed_for_scs)}."
        )
    _, scheduled = _max_rbs_for(bw_dl_mhz, scheduler_allocation_size_rbs, scs_khz)
    if scheduled < scheduler_allocation_size_rbs:
        raise ValueError(
            f"bandwidth_mhz={bw_dl_mhz} at {scs_khz} kHz SCS carries only "
            f"{allowed_for_scs[bw_dl_mhz]} RBs, which cannot hold even one "
            f"scheduler allocation of {scheduler_allocation_size_rbs} RBs. Lower "
            f"scheduler.allocation_size_rbs or raise the bandwidth."
        )


def _derive_antennas(
    *,
    num_bs_antenna_elements_m: int,
    num_bs_antenna_elements_n: int,
    num_ue_antenna_elements_m: int,
    num_ue_antenna_elements_n: int,
    downtilt_deg: float,
    spacing_vert_bs: float,
    bs_polarization_type: str,
    bs_subarray: tuple[int, int],
) -> tuple[int, int, AntennaArray, AntennaArray, int, int]:
    """Antenna / TXRU sub-array geometry (lines 110-257).

    Returns ``(subarray_v, subarray_h, antenna_bs, antenna_ue, num_tx, num_rx)``.
    """
    subarray_v, subarray_h = (int(bs_subarray[0]), int(bs_subarray[1]))
    for name, sub, elems in (
        ("rows", subarray_v, num_bs_antenna_elements_m),
        ("cols", subarray_h, num_bs_antenna_elements_n),
    ):
        if sub < 1 or elems % sub:
            raise ValueError(
                f"scene.bs_subarray {name}={sub} must be >= 1 and divide bs_ant "
                f"{name}={elems} exactly (integer sub-arrays only)."
            )
    bs_num_p = ue_num_p = 2
    plz_ue = (0.0, 90.0)
    antenna_bs = AntennaArray(
        boresight_deg=BS_BORESIGHTS_DEG,
        tilt_deg=downtilt_deg,
        vert_beamwidth_deg=65.0,
        vert_sla_db=30.0,
        horz_beamwidth_deg=65.0,
        horz_atten_max=30.0,
        gain_db=8.0,
        num_m=num_bs_antenna_elements_m,
        num_n=num_bs_antenna_elements_n,
        num_p=bs_num_p,
        sp_h=0.5,
        sp_v=spacing_vert_bs,
        plz_ue=plz_ue,
        subarray_v=subarray_v,
        subarray_h=subarray_h,
        polarization_type=bs_polarization_type,
    )
    antenna_ue = AntennaArray(
        boresight_deg=(),
        tilt_deg=None,
        vert_beamwidth_deg=360.0,
        vert_sla_db=60.0,
        horz_beamwidth_deg=360.0,
        horz_atten_max=60.0,
        gain_db=0.0,
        num_m=num_ue_antenna_elements_m,
        num_n=num_ue_antenna_elements_n,
        num_p=ue_num_p,
        sp_h=0.5,
        sp_v=spacing_vert_bs,
        plz_ue=plz_ue,  # UE reuses BS spacings
    )
    num_tx = (antenna_bs.num_m // subarray_v) * (antenna_bs.num_n // subarray_h) * antenna_bs.num_p
    num_rx = antenna_ue.num_m * antenna_ue.num_n * antenna_ue.num_p
    return subarray_v, subarray_h, antenna_bs, antenna_ue, num_tx, num_rx


def _derive_freq_structure(
    *,
    freq_granularity: str,
    scheduler_allocation_size_rbs: int,
    channel: Channel,
    runtime: RuntimeContext,
    size_fft: int,
    max_rbs_scheduled: int,
    num_prbgs: int,
) -> tuple[int, int, int, int, int, int, torch.Tensor, torch.Tensor]:
    """Derive channel samples on the centred scheduled physical FFT band.

    Returns ``(rbs_per_prbg, freq_samples_per_prbg, n_freq, n_prbg, total_res,
    guard_band_length, subcarrier_inds, subcarrier_inds_mid)``.

    ``freq_samples_per_prbg`` = channel samples per scheduler PRBG. subcarrier ->
    12 per RB; prb -> 1 per RB; prbg -> 1 per ``rbs_per_prbg`` RBs.
    Even-width PRBs/groups use their upper midpoint FFT bin.
    """
    if freq_granularity == "subcarrier":
        rbs_per_prbg = scheduler_allocation_size_rbs
        freq_samples_per_prbg = scheduler_allocation_size_rbs * 12
    elif freq_granularity == "prb":
        rbs_per_prbg = 1
        freq_samples_per_prbg = scheduler_allocation_size_rbs
    elif freq_granularity == "prbg":
        rbs_per_prbg = (
            channel.rbs_per_prbg
            if channel.rbs_per_prbg is not None
            else scheduler_allocation_size_rbs
        )
        if scheduler_allocation_size_rbs % rbs_per_prbg != 0:
            raise ValueError(
                f"rbs_per_prbg ({rbs_per_prbg}) must divide the scheduler allocation "
                f"size ({scheduler_allocation_size_rbs})."
            )
        freq_samples_per_prbg = scheduler_allocation_size_rbs // rbs_per_prbg
    else:
        raise ValueError(f"unknown freq_granularity {freq_granularity!r}")
    n_freq = freq_samples_per_prbg * num_prbgs
    n_prbg = n_freq
    total_res = n_freq
    occupied_subcarriers = 12 * max_rbs_scheduled
    guard_band_length = (size_fft - occupied_subcarriers) // 2
    sample_width = 1 if freq_granularity == "subcarrier" else 12 * rbs_per_prbg
    sample_offsets = torch.arange(n_freq, dtype=torch.long, device=runtime.device) * sample_width
    subcarrier_inds = guard_band_length + sample_width // 2 + sample_offsets
    subcarrier_inds_mid = torch.arange(
        guard_band_length + 6,
        guard_band_length + occupied_subcarriers,
        12,
        dtype=torch.long,
        device=runtime.device,
    )
    return (
        rbs_per_prbg,
        freq_samples_per_prbg,
        n_freq,
        n_prbg,
        total_res,
        guard_band_length,
        subcarrier_inds,
        subcarrier_inds_mid,
    )


def _derive_penetration_loss(fc: float) -> tuple[float, float]:
    """O2I building-penetration losses (lines 160-166). Returns ``(low, high)``."""
    l_glass = 2 + 0.2 * fc
    l_concrete = 5 + 4 * fc
    l_irr_glass = 25.4 + 0.11 * fc
    low_loss = 5 - 10 * math.log10(0.3 * 10 ** (-0.1 * l_glass) + 0.7 * 10 ** (-0.1 * l_concrete))
    high_loss = 5 - 10 * math.log10(
        0.7 * 10 ** (-0.1 * l_irr_glass) + 0.3 * 10 ** (-0.1 * l_concrete)
    )
    return low_loss, high_loss


def _derive_tdd_slot_struct(duplex: str, direction: str, tdd_pattern: str | None) -> list[int]:
    """Convert a literal TDD pattern to the internal slot codes."""
    if duplex == "FDD":
        if tdd_pattern:
            raise ValueError("tdd_pattern is only valid when duplex='TDD'")
        return []
    if not tdd_pattern:
        raise ValueError("duplex='TDD' requires tdd_pattern")
    slot_code = {"D": 1, "U": 2, "S": 3}
    return [slot_code[slot] for slot in validate_tdd_pattern(tdd_pattern, direction)]


def _ce_nmse_table(
    snr_pts: list[float], nmse_db: list[float], snr_range: list[float], runtime: RuntimeContext
) -> torch.Tensor:
    """``(2, N)`` CE-error table: row 0 = query SNR grid, row 1 = interpolated NMSE [dB].

    Linearly interpolates the ``(snr_pts, nmse_db)`` anchor curve at ``snr_range``
    via the shared :func:`~aerial_sls.shared.linalg.interp1_linear` (the query grid
    spans exactly the anchor range, so no extrapolation is needed).
    """
    xp = torch.tensor(snr_pts, dtype=runtime.real_dtype, device=runtime.device)
    fp = torch.tensor(nmse_db, dtype=runtime.real_dtype, device=runtime.device)
    xq = torch.tensor(snr_range, dtype=runtime.real_dtype, device=runtime.device)
    return torch.stack([xq, interp1_linear(xp, fp, xq)])


def _derive_ce_error_tables(
    include_ce_error_model: bool | int, srs_or_csirs_based_dl_bf: int, runtime: RuntimeContext
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """CE-error-model NMSE tables. Returns ``(nmse_vs_sinr, nmse_vs_sinr_srs)``."""
    nmse_vs_sinr: torch.Tensor | None = None
    nmse_vs_sinr_srs: torch.Tensor | None = None
    if not include_ce_error_model:
        return nmse_vs_sinr, nmse_vs_sinr_srs

    csi_snr_pts = [-10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0]
    csi_nmse_lin = [6e-1, 3.5e-1, 1.8e-1, 8.5e-2, 4e-2, 1.8e-2, 8e-3, 4e-3, 2e-3]
    csi_nmse_db = [10.0 * math.log10(v) for v in csi_nmse_lin]
    snr_range_csi = [float(s) for s in range(-10, 31)]
    nmse_vs_sinr = _ce_nmse_table(csi_snr_pts, csi_nmse_db, snr_range_csi, runtime)

    if srs_or_csirs_based_dl_bf == 1:
        srs_snr_pts = [float(s) for s in range(-40, 11, 5)]
        srs_nmse_db = [
            14.5 - 4,
            10.1 - 4,
            6.3376 - 4,
            2.7572 - 4,
            -0.6066 - 4,
            -4.2485 - 4,
            -7.7791 - 4,
            -10.9188 - 4,
            -13.9517 - 4,
            -17.0290 - 4,
            -20.0582 - 4,
        ]
        snr_range_srs = [float(s) for s in range(-40, 11)]
        nmse_vs_sinr_srs = _ce_nmse_table(srs_snr_pts, srs_nmse_db, snr_range_srs, runtime)
    return nmse_vs_sinr, nmse_vs_sinr_srs


def _build_codebooks_checked(
    build_codebook: bool,
    srs_or_csirs_based_dl_bf: int,
    num_tx: int,
    n1: int,
    n2: int,
    runtime: RuntimeContext,
) -> Codebooks | None:
    """CSI-RS codebook (or ``None``), asserting the row count matches ``num_tx``.

    ``n1``/``n2`` are the horizontal/vertical TXRU counts, so the codebook follows
    ``scene.bs_subarray`` instead of assuming the 8x4 default grid.
    """
    # TS 38.214 Table 5.2.2.2.1-2: a TXRU dimension of 1 is not oversampled --
    # at O=4 its four "beams" are the same vector, a 4x redundant CSI search.
    codebooks = (
        build_codebooks(n1=n1, n2=n2, o1=4 if n1 > 1 else 1, o2=4 if n2 > 1 else 1, runtime=runtime)
        if (build_codebook and srs_or_csirs_based_dl_bf == 2)
        else None
    )
    if codebooks is not None:
        assert num_tx == codebooks.rank1.shape[0], "numTx must equal the codebook row count"
    return codebooks


def build_params(
    *,
    scene: Scene,
    channel: Channel,
    csi: Csi | Sequence[Csi],
    harq: Harq,
    scheduler: Scheduler,
    traffic: Traffic,
    phy: Phy,
    duplex: str = SimConfig.duplex,
    direction: str = SimConfig.direction,
    num_slots: int = SimConfig.num_slots,
    tdd_pattern: str | None = SimConfig.tdd_pattern,
    build_codebook: bool = True,
    build_phy: bool = True,
    runtime: RuntimeContext | None = None,
) -> SimParams:
    """Resolve public configuration blocks into simulation runtime parameters.

    Args:
        scene: Scene configuration for topology, antenna arrays and UE motion.
        channel: Channel configuration, including backend and frequency sampling.
        harq: HARQ configuration for retransmission timing and process limits.
        csi: One CSI configuration or a tuple of configurations for distinct sources.
        scheduler: Resolved Scheduler configuration with active policy parameters.
        traffic: Traffic configuration for full-buffer demand or NFB packet arrivals.
        phy: PHY configuration for bandwidth, subcarrier spacing and link budget.
        duplex: ``"FDD"`` or ``"TDD"``; defaults to SimConfig.duplex.
        direction: Payload direction, ``"dl"``, ``"ul"`` or ``"both"``.
        num_slots: Number of wall-clock slots to represent in the runtime parameters.
        tdd_pattern: Repeating ``D``/``U``/``S`` slot pattern; ``None`` selects
            ``"DDDSU"`` for TDD or an empty string for FDD.
        build_codebook: Whether to construct the CSI beam codebooks.
        build_phy: Whether to load the PHY abstraction tables.
        runtime: Tensor placement and precision; defaults to CPU float32.

    Returns:
        SimParams containing validated configuration, derived geometry and
        frequency-grid quantities, and the requested codebooks and PHY tables.

    Raises:
        ValueError: Configuration values or their combination are invalid.
        NotImplementedError: The scenario, bandwidth, subcarrier spacing or rank
            is not implemented.
    """
    runtime = runtime or RuntimeContext(device="cpu")
    tdd_pattern = SimConfig(
        duplex=duplex, direction=direction, num_slots=num_slots, tdd_pattern=tdd_pattern
    ).tdd_pattern
    assert tdd_pattern is not None
    # Resolve the cross-block values that cannot be read directly from one block.
    scenario = channel.model
    channel_backend = resolve_backend_name(channel.backend, model=channel.model)
    feedback = _select_feedback(csi, scheduler, direction)
    if scheduler.algorithm == "greedy":
        greedy_parameters = scheduler.parameters
        assert isinstance(greedy_parameters, GreedyParameters)
        validate_srs_channel_config(
            greedy_parameters,
            is_tdd=duplex == "TDD",
            direction=direction,
            dl_report_source=feedback.dl_report_source,
            configured_sources={process.type for process in feedback.processes},
        )
        alpha_sched = greedy_parameters.pf_exponent
    else:
        alpha_sched = GreedyParameters().pf_exponent
    traffic_model = 0 if traffic.model == "full_buffer" else 1
    include_ce_error_model = 1 if phy.ce_error_model else 0
    select_strong_interferers = 1 if phy.select_strong_interferers else 0
    simulation_mode = simulation_mode_for(duplex, direction)

    # UL power-control fields remain at their in-scope defaults.
    max_power_ul = 10.0 * math.log10(200e-03 / 1e-03)

    _validate_config(
        scenario,
        phy.bandwidth_mhz,
        scheduler.allocation_size_rbs,
        phy.subcarrier_spacing_khz,
        feedback.max_ue_rank,
    )

    # --- antenna / TXRU sub-array (lines 110-257) ------------------------ #
    subarray_v, subarray_h, antenna_bs, antenna_ue, num_tx, num_rx = _derive_antennas(
        num_bs_antenna_elements_m=scene.bs_ant[0],
        num_bs_antenna_elements_n=scene.bs_ant[1],
        num_ue_antenna_elements_m=scene.ue_ant[0],
        num_ue_antenna_elements_n=scene.ue_ant[1],
        downtilt_deg=SimParams.downtilt_deg,
        spacing_vert_bs=SimParams.spacing_vert_bs,
        bs_polarization_type=SimParams.bs_polarization_type,
        bs_subarray=scene.bs_subarray,
    )

    # --- bandwidth / FFT / RB structure (lines 169-218) ------------------ #
    slot_duration = _slot_duration_for(phy.subcarrier_spacing_khz)
    feedback_processes = _resolve_feedback_timing(
        feedback.processes,
        duplex=duplex,
        direction=direction,
        tdd_pattern=tdd_pattern,
        slot_duration=slot_duration,
        algorithm=scheduler.algorithm,
    )
    max_rbs_allowed, max_rbs_scheduled = _max_rbs_for(
        phy.bandwidth_mhz, scheduler.allocation_size_rbs, phy.subcarrier_spacing_khz
    )
    size_fft = _size_fft_for(max_rbs_allowed)
    sampling_rate_mhz = size_fft * phy.subcarrier_spacing_khz * 1e03 / 1e06
    num_prbgs = SchedulerModel.num_prbgs(max_rbs_allowed, scheduler.allocation_size_rbs)
    scaling_ratio_scheduler = max_rbs_allowed / max_rbs_scheduled

    (
        rbs_per_prbg,
        freq_samples_per_prbg,
        n_freq,
        n_prbg,
        total_res,
        guard_band_length,
        subcarrier_inds,
        subcarrier_inds_mid,
    ) = _derive_freq_structure(
        freq_granularity=channel.freq_granularity,
        scheduler_allocation_size_rbs=scheduler.allocation_size_rbs,
        channel=channel,
        runtime=runtime,
        size_fft=size_fft,
        max_rbs_scheduled=max_rbs_scheduled,
        num_prbgs=num_prbgs,
    )

    # --- topology -------------------------------------------------------- #
    num_cells_site = 3
    num_sites = 1 + scene.num_tiers * (scene.num_tiers + 1) // 2 * 6
    num_cells = num_cells_site * num_sites
    num_ues = num_cells * scene.num_ues_cell
    site_height = _SITE_HEIGHT[scenario]

    # --- penetration loss (lines 160-166) -------------------------------- #
    low_loss, high_loss = _derive_penetration_loss(scene.carrier_frequency_ghz)

    # --- OLLA (lines 308-314) -------------------------------------------- #
    target_bler_pdsch = 0.1
    olla = olla_from_target_bler(target_bler_pdsch)

    tdd_slot_struct = _derive_tdd_slot_struct(duplex, direction, tdd_pattern)

    codebooks = _build_codebooks_checked(
        build_codebook,
        feedback.beamforming_mode,
        num_tx,
        n1=antenna_bs.num_n // subarray_h,
        n2=antenna_bs.num_m // subarray_v,
        runtime=runtime,
    )
    phy_params = (
        build_phy_params(
            bw_dl_mhz=phy.bandwidth_mhz,
            max_ue_rank=feedback.max_ue_rank,
            scheduler_allocation_size_rbs=scheduler.allocation_size_rbs,
            max_rbs_scheduled=max_rbs_scheduled,
            beta_profile="uma" if scenario == "UMa" else "tdl_a",
            runtime=runtime,
        )
        if build_phy
        else None
    )

    # CE error model NMSE tables.
    nmse_vs_sinr, nmse_vs_sinr_srs = _derive_ce_error_tables(
        include_ce_error_model, feedback.beamforming_mode, runtime
    )

    return SimParams(
        runtime=runtime,
        # raw user inputs flattened onto SimParams
        simulation_mode=simulation_mode,
        direction=direction,
        num_tiers=scene.num_tiers,
        isd_set=scene.isd,
        tdd_pattern=tdd_pattern,
        select_strong_interferers=select_strong_interferers,
        srs_or_csirs_based_dl_bf=feedback.beamforming_mode,
        include_ce_error_model=include_ce_error_model,
        ue_speed_kmh=scene.ue_speed_kmh,
        phy_abs_method=phy.abstraction_method,
        num_slots=num_slots,
        scenario=scenario,
        wrap_around=scene.wrap_around,
        carrier_frequency_ghz=scene.carrier_frequency_ghz,
        num_ues_cell=scene.num_ues_cell,
        scheduler_allocation_size_rbs=scheduler.allocation_size_rbs,
        scheduler_num_threads=scheduler.num_threads,
        receiver_num_threads=phy.receiver_num_threads,
        downlink_fronthaul_ports=phy.downlink_fronthaul_ports,
        uplink_fronthaul_ports=phy.uplink_fronthaul_ports,
        srs_fronthaul_ports=phy.srs_fronthaul_ports,
        csi_availability_rate_ms=feedback.legacy_csi.availability_rate_ms,
        channel_backend=channel_backend,
        channel_model=channel.model,
        channel_release=channel.release,
        freq_granularity=channel.freq_granularity,
        channel_coherence_slots=channel.coherence_slots,
        bw_dl_mhz=phy.bandwidth_mhz,
        tx_power_dl=phy.tx_power_dbm,
        max_ue_rank=feedback.max_ue_rank,
        num_bs_antenna_elements_m=scene.bs_ant[0],
        num_bs_antenna_elements_n=scene.bs_ant[1],
        num_ue_antenna_elements_m=scene.ue_ant[0],
        num_ue_antenna_elements_n=scene.ue_ant[1],
        traffic_model=traffic_model,
        traffic_lambda=traffic.arrival_lambda,
        traffic_size_file=traffic.file_size_bytes * 8,
        subarray_v=subarray_v,
        subarray_h=subarray_h,
        num_tx=num_tx,
        num_rx=num_rx,
        antenna_bs=antenna_bs,
        antenna_ue=antenna_ue,
        scs_khz=phy.subcarrier_spacing_khz,
        size_fft=size_fft,
        slot_duration=slot_duration,
        sampling_rate_mhz=sampling_rate_mhz,
        max_rbs_allowed=max_rbs_allowed,
        max_rbs_scheduled=max_rbs_scheduled,
        num_prbgs=num_prbgs,
        scaling_ratio_scheduler=scaling_ratio_scheduler,
        subcarrier_inds=subcarrier_inds,
        subcarrier_inds_mid=subcarrier_inds_mid,
        guard_band_length=guard_band_length,
        total_res=total_res,
        freq_samples_per_prbg=freq_samples_per_prbg,
        n_freq=n_freq,
        n_prbg=n_prbg,
        rbs_per_prbg=rbs_per_prbg,
        num_cells_site=num_cells_site,
        num_sites=num_sites,
        num_cells=num_cells,
        num_ues=num_ues,
        isd=scene.isd,
        site_height=site_height,
        ue_height_min=1.5,
        ue_height_max=22.5,
        min_distance_bs_ue=35.0,
        outdoor_ue_percentage=20.0,
        num_res_rb=12,
        noise_figure_dl=9.0,
        noise_floor_sc=_noise_floor(phy.subcarrier_spacing_khz, 9.0),
        low_loss=low_loss,
        high_loss=high_loss,
        num_trials=1,
        num_of_samples_per_slot=1,
        slot_times=torch.arange(num_slots, dtype=runtime.real_dtype, device=runtime.device)
        * slot_duration,
        num_antenna_ports_report=num_tx,
        max_tb_rank=2,
        max_bs_rank=64,
        max_num_ues_mu_mimo=scheduler.max_mu_ues,
        scheduler=scheduler,
        target_bler_pdsch=target_bler_pdsch,
        alpha_sched=alpha_sched,
        window_sched=25,
        csi_rate_slots=feedback.legacy_csi.availability_rate_ms * 1e-03 / slot_duration,
        feedback_processes=feedback_processes,
        dl_report_source=feedback.dl_report_source,
        ul_report_source=feedback.ul_report_source,
        harq=HarqParams.from_block(harq),
        olla=olla,
        tdd_slot_struct=tdd_slot_struct,
        codebooks=codebooks,
        phy=phy_params,
        noise_floor_sc_ul=_noise_floor(phy.subcarrier_spacing_khz, SimParams.noise_figure_ul),
        num_antenna_ports_report_ul=num_rx,
        sched_alloc_size=max_rbs_scheduled // num_prbgs,
        max_power_ul=max_power_ul,
        sinr_gap_cqi_db=phy.sinr_gap_cqi_db,
        nmse_vs_sinr=nmse_vs_sinr,
        nmse_vs_sinr_srs=nmse_vs_sinr_srs,
    )

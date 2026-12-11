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

"""Dependency-free schema for fully derived simulation parameters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    import torch

    from .feedback.codebook import Codebooks
    from .feedback.process import FeedbackProcess
    from .geometry.antenna import AntennaArray
    from .harq.params import HarqParams
    from .phy.parameters import PhyParams
    from .runtime import RuntimeContext
    from .scheduler.config import Scheduler

__all__ = ["OllaParams", "SimParams"]


@dataclass
class OllaParams:
    """Outer-loop link-adaptation constants."""

    step_dn_db: float
    """OLLA SINR-offset decrement magnitude on a NACK, in dB."""

    step_up_db: float
    """OLLA SINR-offset increment on an ACK, in dB:
    ``step_dn_db * target_bler / (1 - target_bler)``.
    """

    step_dn: float
    """OLLA NACK multiplier, ``10 ** (-step_dn_db / 10)``."""

    step_up: float
    """OLLA ACK multiplier, ``10 ** (step_up_db / 10)``."""


@dataclass
class SimParams:
    """All derived simulation parameters.

    Args:
        runtime: Immutable tensor device and precision settings.
        subarray_v: Vertical BS antenna elements per TXRU.
        subarray_h: Horizontal BS antenna elements per TXRU.
        num_tx: BS transmit ports after subarray virtualization, including polarizations.
        num_rx: UE antenna ports, including polarizations; also the uplink transmit ports.
        antenna_bs: BS antenna geometry, element pattern, orientation, and polarization.
        antenna_ue: UE antenna geometry, element pattern, orientation, and polarization.
        scs_khz: OFDM subcarrier spacing in kHz.
        size_fft: Smallest power-of-two FFT size containing all usable carrier subcarriers.
        slot_duration: Slot duration in seconds.
        sampling_rate_mhz: OFDM sampling rate in MHz, ``size_fft * scs_khz / 1000``.
        max_rbs_allowed: Physical PRBs available in the configured carrier bandwidth.
        max_rbs_scheduled: Physical PRBs covered by the fixed scheduler grid: ``num_prbgs *
            scheduler_allocation_size_rbs``, excluding any remainder.
        num_prbgs: Fixed scheduler PRBG count, ``max_rbs_allowed //
            scheduler_allocation_size_rbs``; independent of channel samples and dynamic
            allocation groups.
        scaling_ratio_scheduler: Reserved ratio of available to scheduled PRBs; reported KPIs do
            not apply it.
        subcarrier_inds: Zero-based FFT-bin indices as ``torch.long (n_freq,)`` on the runtime
            device; coarse samples use upper midpoints.
        subcarrier_inds_mid: Zero-based FFT-bin indices of each PRB's seventh subcarrier as
            ``torch.long (max_rbs_scheduled,)`` on the runtime device.
        guard_band_length: FFT bins preceding the centered scheduled physical band.
        total_res: Sampled frequency positions, equal to ``n_freq``; physical subcarriers only
            in subcarrier mode.
        freq_samples_per_prbg: Channel frequency samples per fixed scheduler PRBG.
        n_freq: Channel frequency samples across the scheduled band, ``freq_samples_per_prbg *
            num_prbgs``.
        n_prbg: Backend CFR sampling-bin count, equal to ``n_freq`` rather than scheduler PRBG
            count.
        rbs_per_prbg: Physical PRBs per channel sample in PRBG mode.
        num_cells_site: Cell sectors per base-station site.
        num_sites: Base-station sites in the hexagonal layout.
        num_cells: Cell sectors across all sites.
        num_ues: UEs across all cells.
        isd: Inter-site distance in meters.
        site_height: Base-station antenna height in meters.
        ue_height_min: Minimum UE height in meters.
        ue_height_max: Maximum UE height in meters.
        min_distance_bs_ue: Minimum horizontal BS-to-UE distance in meters.
        outdoor_ue_percentage: Outdoor UEs as a percentage of the population.
        num_res_rb: Subcarriers per physical PRB.
        noise_figure_dl: UE receiver noise figure in dB.
        noise_floor_sc: Downlink receiver noise power per physical subcarrier, in linear mW.
        low_loss: Low-loss building penetration loss in dB at the carrier frequency.
        high_loss: High-loss building penetration loss in dB at the carrier frequency.
        num_trials: Independent simulation trials; the runtime builder currently sets one.
        num_of_samples_per_slot: Channel impulse-response time samples per slot; currently one.
        slot_times: Zero-based slot start times in seconds, shaped ``(num_slots,)``.
        num_antenna_ports_report: BS antenna ports represented in CSI reports.
        max_tb_rank: Retained maximum transport blocks per UE.
        max_bs_rank: Maximum spatial layers per base station.
        max_num_ues_mu_mimo: Maximum UEs sharing an allocation; sizes per-cell scheduler state.
        scheduler: Resolved shared scheduler settings and immutable policy parameters.
        target_bler_pdsch: Target first-transmission downlink BLER as a probability.
        alpha_sched: Dimensionless exponent of the greedy proportional-fair denominator.
        window_sched: Greedy throughput-accumulator divisor; the accumulator does not evict old
            samples.
        csi_rate_slots: CSI refresh interval in slots for the compatibility feedback process.
        feedback_processes: Resolved periodic CSI processes and their slot timing.
        dl_report_source: Selected downlink scheduling feedback source, or ``None`` when
            inactive.
        ul_report_source: Selected uplink scheduling feedback source, or ``None`` when inactive.
        harq: Resolved HARQ combining, retry, and feedback-delay settings.
        olla: Outer-loop link-adaptation step sizes.
        codebooks: Type-I CSI-RS precoding codebooks, or ``None`` when not built.
        phy: MCS, transport-block sizing, EESM, and BLER tables, or ``None`` when not built.
        simulation_mode: Duplex/direction code from ``frame.SIMULATION_MODES``.
        direction: Payload directions: ``"dl"``, ``"ul"``, or ``"both"``.
        num_tiers: Hexagonal site rings surrounding the central site.
        isd_set: Configured inter-site distance in meters, mirrored by ``isd``.
        tdd_pattern: Configured five- or ten-slot D/U/S pattern; empty for FDD.
        select_strong_interferers: Whether to separate explicit strong interferers from
            aggregate weak interference.
        srs_or_csirs_based_dl_bf: Compatibility beamforming selector: 1 for SRS, 2 for CSI-RS.
        include_ce_error_model: Whether to perturb channels with the configured estimation-error
            model.
        ue_speed_kmh: UE speed in kilometers per hour.
        phy_abs_method: PHY-abstraction selector; only method 2 (EESM) is supported.
        fixed_seed: Retained seed-enable flag; unused by runtime random-stream initialization.
        fixed_seed_value: Retained seed value; runtime random streams use the simulation seed
            instead.
        num_slots: Number of wall-clock slots to simulate.
        scenario: Resolved propagation scenario used by geometry and channel generation.
        wrap_around: Whether to use wrap-around site images for geometry and propagation.
        carrier_frequency_ghz: Carrier center frequency in GHz.
        num_ues_cell: UEs placed per cell sector.
        scheduler_allocation_size_rbs: Physical PRBs per fixed scheduler allocation.
        scheduler_num_threads: Scheduler worker count; zero selects the runtime default.
        receiver_num_threads: Receiver worker count; zero selects the runtime default.
        csi_availability_rate_ms: CSI refresh interval in milliseconds for the compatibility
            feedback process.
        channel_backend: Resolved channel backend name.
        channel_model: Configured propagation-model name.
        channel_release: 3GPP release used by the channel backend.
        freq_granularity: Channel sampling granularity: subcarrier, PRB, or PRBG.
        bs_polarization_type: BS antenna polarization arrangement.
        channel_coherence_slots: Slots between small-scale channel regenerations.
        bw_dl_mhz: Configured downlink carrier bandwidth in MHz.
        tx_power_dl: Total conducted downlink cell power in dBm across ports and usable carrier
            tones; unused tones do not boost others.
        spacing_vert_bs: Vertical BS element spacing in wavelengths.
        downtilt_deg: BS antenna mechanical downtilt from the horizon, in degrees.
        max_ue_rank: Maximum spatial rank requested by configured CSI processes.
        num_bs_antenna_elements_m: Vertical BS antenna elements before subarray virtualization.
        num_bs_antenna_elements_n: Horizontal BS antenna elements before subarray
            virtualization.
        num_ue_antenna_elements_m: Vertical UE antenna elements per polarization.
        num_ue_antenna_elements_n: Horizontal UE antenna elements per polarization.
        pc_mode: Uplink power-control mode: 1 for open-loop initialization, 2 for closed-loop
            updates.
        pc_p0: Open-loop UE power-control baseline P0 in dBm.
        pc_alpha: Dimensionless fraction of path loss compensated in uplink power control.
        target_sinr: Receive-SINR target for closed-loop uplink power control, in dB.
        pc_p0_srs: Reserved SRS power-control baseline in dBm; currently unused.
        pc_alpha_srs: Reserved dimensionless SRS path-loss compensation factor; currently
            unused.
        combs_srs: Reserved SRS frequency-comb spacing in subcarriers; currently unused.
        prbs_srs: Reserved SRS bandwidth in physical PRBs; currently unused.
        traffic_model: Traffic selector: 0 for full buffer, 1 for non-full buffer.
        traffic_lambda: NFB packet-arrival rate in packets per second per UE.
        tdd_slot_struct: Expanded TDD slot types: 1=DL, 2=UL, 3=guard; empty for FDD.
        bw_ul_mhz: Reserved uplink bandwidth in MHz; runtime frequency sampling uses the shared
            carrier grid.
        noise_figure_ul: Base-station uplink receiver noise figure in dB.
        noise_floor_sc_ul: Uplink receiver noise power per physical subcarrier, in linear mW.
        num_antenna_ports_report_ul: UE antenna ports represented in uplink reports.
        sched_alloc_size: Physical PRBs per uplink scheduler allocation.
        max_power_ul: Legacy maximum UE uplink transmit power in dBm.
        sinr_gap_cqi_db: SINR offset applied during CQI calculation, in dB.
        nmse_vs_sinr: CSI-RS/DMRS error table shaped ``(2, 41)``: SINR axis from -10 to 30 dB
            and NMSE in dB; ``None`` when disabled.
        nmse_vs_sinr_srs: SRS error table shaped ``(2, 51)``: SINR axis from -40 to 10 dB and
            NMSE in dB; ``None`` when unused.
        traffic_size_file: NFB packet payload size in bits.
        downlink_fronthaul_ports: Explicit DL data-interface count exported to LLS; not a
            simulated fronthaul. None leaves the export target unspecified.
        uplink_fronthaul_ports: Explicit projected UL data-interface count exported to LLS. None
            leaves the export target unspecified.
        srs_fronthaul_ports: Explicit unprojected SRS receive-interface count exported to LLS.
            None leaves the export target unspecified.
    """

    runtime: RuntimeContext
    """Immutable tensor device and precision settings."""

    # antenna / virtualization
    subarray_v: int
    """Vertical BS antenna elements per TXRU."""

    subarray_h: int
    """Horizontal BS antenna elements per TXRU."""

    num_tx: int
    """BS transmit ports after subarray virtualization, including polarizations."""

    num_rx: int
    """UE antenna ports, including polarizations; also the uplink transmit ports."""

    antenna_bs: AntennaArray
    """BS antenna geometry, element pattern, orientation, and polarization."""

    antenna_ue: AntennaArray
    """UE antenna geometry, element pattern, orientation, and polarization."""

    # bandwidth / FFT / RB structure
    scs_khz: int
    """OFDM subcarrier spacing in kHz."""

    size_fft: int
    """Smallest power-of-two FFT size containing all usable carrier subcarriers."""

    slot_duration: float
    """Slot duration in seconds."""

    sampling_rate_mhz: float
    """OFDM sampling rate in MHz, ``size_fft * scs_khz / 1000``."""

    max_rbs_allowed: int
    """Physical PRBs available in the configured carrier bandwidth."""

    max_rbs_scheduled: int
    """Physical PRBs covered by the fixed scheduler grid:
    ``num_prbgs * scheduler_allocation_size_rbs``, excluding any remainder.
    """

    num_prbgs: int
    """Fixed scheduler PRBG count, ``max_rbs_allowed // scheduler_allocation_size_rbs``;
    independent of channel samples and dynamic allocation groups.
    """

    scaling_ratio_scheduler: float
    """Reserved ratio of available to scheduled PRBs; reported KPIs do not apply it."""

    subcarrier_inds: torch.Tensor
    """Zero-based FFT-bin indices as ``torch.long (n_freq,)`` on the runtime device;
    coarse samples use upper midpoints."""

    subcarrier_inds_mid: torch.Tensor
    """Zero-based FFT-bin indices of each PRB's seventh subcarrier as
    ``torch.long (max_rbs_scheduled,)`` on the runtime device."""

    guard_band_length: int
    """FFT bins preceding the centered scheduled physical band."""

    total_res: int
    """Sampled frequency positions, equal to ``n_freq``; physical subcarriers only in
    subcarrier mode."""

    freq_samples_per_prbg: int
    """Channel frequency samples per fixed scheduler PRBG."""

    n_freq: int
    """Channel frequency samples across the scheduled band,
    ``freq_samples_per_prbg * num_prbgs``.
    """

    n_prbg: int
    """Backend CFR sampling-bin count, equal to ``n_freq`` rather than scheduler PRBG count."""

    rbs_per_prbg: int
    """Physical PRBs per channel sample in PRBG mode."""

    # topology
    num_cells_site: int
    """Cell sectors per base-station site."""

    num_sites: int
    """Base-station sites in the hexagonal layout."""

    num_cells: int
    """Cell sectors across all sites."""

    num_ues: int
    """UEs across all cells."""

    isd: float
    """Inter-site distance in meters."""

    site_height: float
    """Base-station antenna height in meters."""

    ue_height_min: float
    """Minimum UE height in meters."""

    ue_height_max: float
    """Maximum UE height in meters."""

    min_distance_bs_ue: float
    """Minimum horizontal BS-to-UE distance in meters."""

    outdoor_ue_percentage: float
    """Outdoor UEs as a percentage of the population."""

    # link budget / noise
    num_res_rb: int
    """Subcarriers per physical PRB."""

    noise_figure_dl: float
    """UE receiver noise figure in dB."""

    noise_floor_sc: float
    """Downlink receiver noise power per physical subcarrier, in linear mW."""

    low_loss: float
    """Low-loss building penetration loss in dB at the carrier frequency."""

    high_loss: float
    """High-loss building penetration loss in dB at the carrier frequency."""

    # timing
    num_trials: int
    """Independent simulation trials; the runtime builder currently sets one."""

    num_of_samples_per_slot: int
    """Channel impulse-response time samples per slot; currently one."""

    slot_times: torch.Tensor
    """Zero-based slot start times in seconds, shaped ``(num_slots,)``."""

    # reporting / scheduler / HARQ / OLLA
    num_antenna_ports_report: int
    """BS antenna ports represented in CSI reports."""

    max_tb_rank: int
    """Retained maximum transport blocks per UE."""

    max_bs_rank: int
    """Maximum spatial layers per base station."""

    max_num_ues_mu_mimo: int
    """Maximum UEs sharing an allocation; sizes per-cell scheduler state."""

    scheduler: Scheduler
    """Resolved shared scheduler settings and immutable policy parameters."""

    target_bler_pdsch: float
    """Target first-transmission downlink BLER as a probability."""

    alpha_sched: float
    """Dimensionless exponent of the greedy proportional-fair denominator."""

    window_sched: int
    """Greedy throughput-accumulator divisor; the accumulator does not evict old samples."""

    csi_rate_slots: float
    """CSI refresh interval in slots for the compatibility feedback process."""

    feedback_processes: tuple[FeedbackProcess, ...]
    """Resolved periodic CSI processes and their slot timing."""

    dl_report_source: Literal["csirs", "srs", "perfect"] | None
    """Selected downlink scheduling feedback source, or ``None`` when inactive."""

    ul_report_source: Literal["csirs", "srs", "perfect"] | None
    """Selected uplink scheduling feedback source, or ``None`` when inactive."""

    harq: HarqParams
    """Resolved HARQ combining, retry, and feedback-delay settings."""

    olla: OllaParams
    """Outer-loop link-adaptation step sizes."""

    # subsystems
    codebooks: Codebooks | None
    """Type-I CSI-RS precoding codebooks, or ``None`` when not built."""

    phy: PhyParams | None
    """MCS, transport-block sizing, EESM, and BLER tables, or ``None`` when not built."""

    # --- raw user inputs (flattened from the config blocks) -------------- #
    simulation_mode: int = 1
    """Duplex/direction code from ``frame.SIMULATION_MODES``."""

    direction: str = "dl"
    """Payload directions: ``"dl"``, ``"ul"``, or ``"both"``."""

    num_tiers: int = 1
    """Hexagonal site rings surrounding the central site."""

    isd_set: float = 200.0
    """Configured inter-site distance in meters, mirrored by ``isd``."""

    tdd_pattern: str = ""
    """Configured five- or ten-slot D/U/S pattern; empty for FDD."""

    select_strong_interferers: int = 0
    """Whether to separate explicit strong interferers from aggregate weak interference."""

    srs_or_csirs_based_dl_bf: int = 2
    """Compatibility beamforming selector: 1 for SRS, 2 for CSI-RS."""

    include_ce_error_model: int = 0
    """Whether to perturb channels with the configured estimation-error model."""

    ue_speed_kmh: float = 3.0
    """UE speed in kilometers per hour."""

    phy_abs_method: int = 2
    """PHY-abstraction selector; only method 2 (EESM) is supported."""

    fixed_seed: int = 1
    """Retained seed-enable flag; unused by runtime random-stream initialization."""

    fixed_seed_value: int = 1000
    """Retained seed value; runtime random streams use the simulation seed instead."""

    num_slots: int = 1000
    """Number of wall-clock slots to simulate."""

    scenario: str = "UMa"
    """Resolved propagation scenario used by geometry and channel generation."""

    wrap_around: bool = True
    """Whether to use wrap-around site images for geometry and propagation."""

    carrier_frequency_ghz: float = 3.5
    """Carrier center frequency in GHz."""

    num_ues_cell: int = 10
    """UEs placed per cell sector."""

    scheduler_allocation_size_rbs: int = 16
    """Physical PRBs per fixed scheduler allocation."""

    scheduler_num_threads: int = 0
    """Scheduler worker count; zero selects the runtime default."""

    receiver_num_threads: int = 0
    """Receiver worker count; zero selects the runtime default."""

    csi_availability_rate_ms: float = 10.0
    """CSI refresh interval in milliseconds for the compatibility feedback process."""

    channel_backend: str = "auto"
    """Resolved channel backend name."""

    channel_model: str = "UMa"
    """Configured propagation-model name."""

    channel_release: int = 19
    """3GPP release used by the channel backend."""

    freq_granularity: str = "subcarrier"
    """Channel sampling granularity: subcarrier, PRB, or PRBG."""

    bs_polarization_type: str = "cross"
    """BS antenna polarization arrangement."""

    channel_coherence_slots: int = 1
    """Slots between small-scale channel regenerations."""

    bw_dl_mhz: int = 100
    """Configured downlink carrier bandwidth in MHz."""

    tx_power_dl: float = 44.0
    """Total conducted downlink cell power in dBm across ports and usable carrier tones;
    unused tones do not boost others."""

    spacing_vert_bs: float = 0.5
    """Vertical BS element spacing in wavelengths."""

    downtilt_deg: float = 6.0
    """BS antenna mechanical downtilt from the horizon, in degrees."""

    max_ue_rank: int = 2
    """Maximum spatial rank requested by configured CSI processes."""

    num_bs_antenna_elements_m: int = 12
    """Vertical BS antenna elements before subarray virtualization."""

    num_bs_antenna_elements_n: int = 8
    """Horizontal BS antenna elements before subarray virtualization."""

    num_ue_antenna_elements_m: int = 1
    """Vertical UE antenna elements per polarization."""

    num_ue_antenna_elements_n: int = 2
    """Horizontal UE antenna elements per polarization."""

    pc_mode: int = 1
    """Uplink power-control mode: 1 for open-loop initialization, 2 for closed-loop updates."""

    pc_p0: float = -90.0
    """Open-loop UE power-control baseline P0 in dBm."""

    pc_alpha: float = 0.9
    """Dimensionless fraction of path loss compensated in uplink power control."""

    target_sinr: float = 5.0
    """Receive-SINR target for closed-loop uplink power control, in dB."""

    pc_p0_srs: float = -90.0
    """Reserved SRS power-control baseline in dBm; currently unused."""

    pc_alpha_srs: float = 0.9
    """Reserved dimensionless SRS path-loss compensation factor; currently unused."""

    combs_srs: int = 4
    """Reserved SRS frequency-comb spacing in subcarriers; currently unused."""

    prbs_srs: int = 16
    """Reserved SRS bandwidth in physical PRBs; currently unused."""

    traffic_model: int = 0
    """Traffic selector: 0 for full buffer, 1 for non-full buffer."""

    traffic_lambda: float = 50.0
    """NFB packet-arrival rate in packets per second per UE."""

    # TDD slot structure (empty for FDD)
    tdd_slot_struct: list[int] = field(default_factory=list)
    """Expanded TDD slot types: 1=DL, 2=UL, 3=guard; empty for FDD."""

    # uplink link budget
    bw_ul_mhz: float = 10.0
    """Reserved uplink bandwidth in MHz; runtime frequency sampling uses the shared carrier
    grid."""

    noise_figure_ul: float = 5.0
    """Base-station uplink receiver noise figure in dB."""

    noise_floor_sc_ul: float = 0.0
    """Uplink receiver noise power per physical subcarrier, in linear mW."""

    num_antenna_ports_report_ul: int = 0
    """UE antenna ports represented in uplink reports."""

    sched_alloc_size: int = 0
    """Physical PRBs per uplink scheduler allocation."""

    max_power_ul: float = 0.0
    """Legacy maximum UE uplink transmit power in dBm."""

    sinr_gap_cqi_db: float = 0.5
    """SINR offset applied during CQI calculation, in dB."""

    nmse_vs_sinr: torch.Tensor | None = None
    """CSI-RS/DMRS error table shaped ``(2, 41)``: SINR axis from -10 to 30 dB and NMSE in dB;
    ``None`` when disabled."""

    nmse_vs_sinr_srs: torch.Tensor | None = None
    """SRS error table shaped ``(2, 51)``: SINR axis from -40 to 10 dB and NMSE in dB;
    ``None`` when unused."""

    # traffic
    traffic_size_file: int = 5_120 * 8
    """NFB packet payload size in bits."""

    downlink_fronthaul_ports: int | None = None
    """Explicit DL data-interface count exported to LLS; not a simulated fronthaul."""

    uplink_fronthaul_ports: int | None = None
    """Explicit projected UL data-interface count exported to LLS."""

    srs_fronthaul_ports: int | None = None
    """Explicit unprojected SRS receive-interface count exported to LLS."""

    @property
    def needs_ul_measurements(self) -> bool:
        """Whether UL payload or configured TDD SRS requires measurement inputs."""
        has_ul_payload = self.direction in {"ul", "both"}
        has_tdd_srs = self.simulation_mode in {3, 4, 5} and any(
            process.source == "srs" for process in self.feedback_processes
        )
        return has_ul_payload or has_tdd_srs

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

"""Physical SRS sounding projections and paired drop observations."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, replace
from typing import Any

import torch

from aerial_lls.common.antenna_arrays import canonical_bs_panel
from aerial_lls.phy_abstraction.uma import UMA_REFERENCE
from aerial_lls.srs.config_catalog import (
    SrsAlgorithmConfig,
    SrsCarrierConfig,
    SrsCaseConfig,
    SrsChannelConfig,
    SrsPduConfig,
)
from aerial_lls.srs.cuphy_receiver import detect_srs_cuphy
from aerial_lls.srs.receiver_tables import derive_srs_receiver_tables
from aerial_lls.srs.tables import SRS_BANDWIDTH_TABLE
from aerial_lls.srs.transmitter import transmit_srs

from .channels import prepare_srs_links, srs_frequency_response, srs_link_config
from .config import CampaignConfig
from .measurement import curve_key

SRS_ESTIMATORS = {"mmse": 0, "dft": 2, "rkhs": 1}
SRS_SHIFTS = {1: (0,), 2: (0, 6), 4: (0, 3, 6, 9)}


def study_seed(
    config: CampaignConfig, namespace: str, *, drop: int, ue: int = 0, slot: int = 0
) -> int:
    """Own streams; SNR/estimator/subset choices never change random coordinates."""
    encoded = json.dumps(
        ["lls-srs-chest-v2", config.seed, namespace, drop, ue, slot],
        separators=(",", ":"),
    ).encode()
    return int.from_bytes(
        hashlib.blake2b(encoded, digest_size=8).digest(), "little"
    ) & (2**63 - 1)


def make_srs_case(
    config: CampaignConfig,
    *,
    rx_antennas: int,
    cyclic_shifts: int,
    estimator: str,
    slot: int,
) -> SrsCaseConfig:
    """Construct a 272-PRB comb4/PRG4 single-symbol SRS allocation."""
    if (
        rx_antennas not in config.bs_rx
        or cyclic_shifts not in config.cyclic_shifts
        or estimator not in config.srs_estimators
    ):
        raise ValueError("SRS coordinate is outside the configured study")
    carrier = SrsCarrierConfig(
        gnb_antennas=rx_antennas,
        gnb_srs_antennas=rx_antennas,
        ue_antennas=1,
        downlink_fronthaul_ports=rx_antennas,
        uplink_fronthaul_ports=rx_antennas,
    )
    pdus = tuple(
        SrsPduConfig(
            ue_index=ue,
            rnti=100 + ue,
            antenna_ports=1,
            start_symbol=13,
            sequence_id=3,
            comb_offset=0,
            cyclic_shift=shift,
            frequency_position=0,
            frequency_shift=0,
            frequency_hopping=0,
            prg_size=4,
            total_ue_antennas=1,
            resource_set_ue_antennas=1,
            sampled_ue_antennas=1,
            estimate_buffer_index=ue,
        )
        for ue, shift in enumerate(SRS_SHIFTS[cyclic_shifts])
    )
    channels = tuple(
        SrsChannelConfig(
            snr_db=0.0,
            delay_seconds=0.0,
            cfo_hz=0.0,
            gain=1.0,
            rng_seed=0,
            matrix_rng_offset=0,
            input_antennas=1,
            output_antennas=rx_antennas,
        )
        for _ in pdus
    )
    return SrsCaseConfig(
        case_id=0,
        carrier=carrier,
        pdus=pdus,
        channels=channels,
        slot_index=slot,
        algorithm=SrsAlgorithmConfig(
            estimator=SRS_ESTIMATORS[estimator],
            report_physical_phase=estimator == "mmse",
            report_prg_mean=estimator != "mmse",
        ),
    )


def srs_profile(
    config: CampaignConfig, rx: int, shifts: int, *, case: SrsCaseConfig | None = None
) -> tuple[str, dict[str, Any]]:
    """Content-address resolved execution settings in the portable profile."""
    if case is None:
        case = make_srs_case(
            config,
            rx_antennas=rx,
            cyclic_shifts=shifts,
            estimator=config.srs_estimators[0],
            slot=0,
        )
    carrier, pdu = case.carrier, case.pdus[0]
    uma = srs_link_config(config, carrier.gnb_srs_antennas)
    physical = asdict(uma)
    profile: dict[str, Any] = dict(
        carrier_frequency_hz=uma.carrier_frequency_hz,
        scs_hz=carrier.subcarrier_spacing_hz,
        sample_rate_hz=carrier.sample_rate_hz,
        fft_size=carrier.fft_size,
        grid_prbs=carrier.grid_resource_blocks,
        sounding_prbs=SRS_BANDWIDTH_TABLE[pdu.configuration_index][
            2 * pdu.bandwidth_index
        ],
        prg_size=pdu.prg_size,
        comb_size=pdu.comb_size,
        comb_offset=pdu.comb_offset,
        srs_symbols=list(range(pdu.start_symbol, pdu.start_symbol + pdu.symbols)),
        repetitions=pdu.repetitions,
        cyclic_shift_assignments=[p.cyclic_shift for p in case.pdus],
        ue_count=case.ue_count,
        tx_antennas_per_ue=pdu.antenna_ports,
        rx_array={k: v for k, v in asdict(uma.bs_array).items() if k != "pattern"},
        port_order="vertical,horizontal,polarization",
        channel_model=config.channel_model,
        channel_backend="torch",
        geometry_policy=(
            "independent serving-link placements rotated to sector0; indoor O2I-NLOS height1.5m; no spatially correlated multi-UE LSPs"
            if config.channel_model == "uma-o2i"
            else "independent serving-link placements rotated to sector0; outdoor height1.5m; no spatially correlated multi-UE LSPs"
        ),
        bs_orientation_deg=uma.bs_orientation_deg,
        speed_kmph=config.speed_kmph,
        gain_policy=(
            "remove common pathloss/SF; normalize each UE sounding power over Rx ports and sounding REs to one, retaining relative frequency/spatial structure"
            if config.snr_reference == "received"
            else "remove common pathloss/SF amplitude; retain directional array and fading"
        ),
        snr_reference=(
            "received desired sounding RE Es/N0 per UE, averaged over Rx ports; each UE has unit received sounding power; circular complex Gaussian noise variance=10**(-input_snr_db/10)"
            if config.snr_reference == "received"
            else "unit transmit sounding RE Es/N0 per UE; complex noise variance=10**(-input_snr_db/10)"
        ),
        measured_rx_snr_reference="mean desired per-UE signal power / noise power on sounding REs",
        metric_projection="physical CFR at SRS symbol/comb complex-averaged over each PRG; all estimators report reconstructed sounding-tone means before measuring error",
        dft_rkhs_output="HestPhysical: complex mean of reconstructed sounding tones, preserving native center-tone Hest",
        estimator_backend=config.estimator_backend,
        mmse_output="HestPhysical: restore phase before PRG averaging",
        normalization=case.algorithm.normalization,
        constant_scaler=case.algorithm.constant_scaler,
        receiver_input="unquantized frequency grid",
        precision=config.precision,
        exclusions=[
            "ICI",
            "CP overflow",
            "waveform timing/CFO",
            "spatially consistent multi-UE LSPs",
            "BLER",
            "population calibration",
        ],
    )
    profile.update(
        geometry_reference=asdict(UMA_REFERENCE),
        uma_fixed_configuration=dict(
            {
                name: physical[name]
                for name in (
                    "parameter_version",
                    "outdoor",
                    "los",
                    "bs_xyz_m",
                    "ue_orientation_deg",
                    "ue_array",
                    "include_propagation_delay",
                    "building_penetration_loss",
                    "optional_nlos_pathloss",
                    "uplink",
                )
            },
            ue_height_m=uma.ue_xyz_m[2],
            bs_pattern=uma.bs_array.pattern,
        ),
        srs_configuration={
            name: getattr(pdu, name)
            for name in (
                "configuration_index",
                "bandwidth_index",
                "bwp_start",
                "bwp_size",
                "sequence_id",
                "group_or_sequence_hopping",
                "frequency_position",
                "frequency_shift",
                "frequency_hopping",
                "resource_type",
                "periodicity",
                "offset",
                "antenna_ports",
            )
        },
        receiver_policy=dict(
            mmse_wide_delay_seconds={"one_or_two_shifts": 2e-6, "four_shifts": 1.5e-6},
            dft_frequency_kaiser_beta=2.0,
            dft_spatial_oversampling=2,
            dft_spatial_window="hamming",
            dft_noise_threshold=2.0,
            rkhs_spatial_kernel="sinc((i-j)/2**ceil(log2(size)))",
            rkhs_spatial_ranks="min(3,axis_size)",
            rkhs_frequency_grid_size=816,
            rkhs_frequency_fft_size=1024,
            rkhs_maximum_projection_boxes=620,
        ),
    )
    identity = hashlib.sha256(
        json.dumps(
            profile, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()
    return identity, profile


def project_srs_truth(
    channel: torch.Tensor, pdu: SrsPduConfig, output: Any
) -> torch.Tensor:
    """Average actual SRS comb tones within each PRG; return [PRG,Rx,port]."""
    count = int(output.nPrbsPerHop)
    size = int(output.prgSize)
    start = int(output.hopStartPrbs[0])
    if count < 1 or size < 1 or count % size or pdu.comb_size not in (2, 4):
        raise ValueError("invalid SRS sounding/PRG projection")
    prbs = start + torch.arange(count, device=channel.device)
    tones = (
        12 * prbs[:, None]
        + pdu.comb_offset
        + pdu.comb_size * torch.arange(12 // pdu.comb_size, device=channel.device)
    )
    if int(tones.min()) < 0 or int(tones.max()) >= channel.shape[-1]:
        raise ValueError("SRS sounding tones are outside channel coordinates")
    indices = tones.reshape(count // size, size * (12 // pdu.comb_size))
    return channel[:, :, indices].mean(dim=-1).permute(2, 0, 1)


def _physical_estimates(
    case: SrsCaseConfig,
    received: torch.Tensor,
    estimator: str,
    table: Any,
    owner: object | None = None,
) -> tuple[Any, ...]:
    """Adapt the authored 64-port RKHS layout to canonical physical port order."""
    m, n = canonical_bs_panel(received.shape[-1])
    permute = estimator == "rkhs" and received.shape[-1] == 64
    if permute:
        received = (
            received.reshape(*received.shape[:2], m, n, 2)
            .transpose(-3, -2)
            .reshape(*received.shape[:2], received.shape[-1])
        )
    outputs, *_ = detect_srs_cuphy(
        received.clone(), case, table, rkhs_graph_owner=owner
    )
    if permute:
        for output in outputs:
            for field in ("Hest", "HestPhysical"):
                h = getattr(output, field)
                setattr(
                    output,
                    field,
                    (
                        h.reshape(h.shape[0], n, m, 2, h.shape[-1])
                        .transpose(1, 2)
                        .reshape(h.shape)
                    ),
                )
    return tuple(outputs)


def _error_energies(
    case: SrsCaseConfig,
    received: torch.Tensor,
    channels: list[torch.Tensor],
    estimator: str,
    table: Any,
    owner: object | None = None,
) -> tuple[float, float, int]:
    outputs = _physical_estimates(case, received, estimator, table, owner)
    errors = []
    references = []
    samples = 0
    for pdu, output, channel in zip(case.pdus, outputs, channels, strict=True):
        truth = project_srs_truth(channel, pdu, output)
        source = output.HestPhysical
        first = int(output.startValidPrg)
        estimate = source[first : first + truth.shape[0]]
        if estimate.shape != truth.shape:
            raise ValueError("SRS estimate and physical truth shapes disagree")
        errors.append(torch.sum((estimate - truth).abs().square(), dtype=torch.float64))
        references.append(torch.sum(truth.abs().square(), dtype=torch.float64))
        samples += truth.numel()
    error = float(torch.stack(errors).sum().item())
    reference = float(torch.stack(references).sum().item())
    if not math.isfinite(error) or not math.isfinite(reference) or reference <= 0:
        raise ValueError("SRS NMSE requires finite error and nonzero reference energy")
    return error, reference, samples


def _slot_inputs(
    config: CampaignConfig,
    case: SrsCaseConfig,
    states: list[Any],
    drop: int,
    slot: int,
    *,
    records: list[dict[str, Any]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], float]:
    clean = torch.zeros(
        (case.carrier.subcarriers, 14, case.carrier.gnb_srs_antennas),
        dtype=config.complex_dtype,
        device=config.device,
    )
    channels = []
    desired_energy = []
    for ue, (pdu, state) in enumerate(zip(case.pdus, states, strict=True)):
        physical = srs_frequency_response(
            config, case.carrier, state, slot, case.carrier.gnb_srs_antennas
        )
        tx = transmit_srs(
            pdu,
            case.carrier,
            slot_index=slot,
            device=config.device,
            dtype=config.complex_dtype,
        )
        symbol = pdu.start_symbol
        indices = tx.frequencies[0]
        sounding = physical[:, 0, indices].T * tx.grid[indices, symbol, 0, None]
        power = float(sounding.abs().square().mean(dtype=torch.float64).item())
        if not math.isfinite(power) or power <= 0:
            raise ValueError(
                "received SNR control requires positive finite sounding power"
            )
        scale = power**-0.5 if config.snr_reference == "received" else 1.0
        physical = physical * scale
        if records is not None:
            records[ue].setdefault("power_control", []).append(
                dict(
                    slot=slot,
                    sounding_power_before=power,
                    channel_scale=scale,
                    sounding_power_after=power * scale * scale,
                )
            )
        contribution = physical[:, 0, :].T * tx.grid[:, symbol, 0, None]
        clean[:, symbol, :] += contribution
        desired_energy.append(contribution.abs().square().sum(dtype=torch.float64))
        channels.append(physical)
    generator = torch.Generator(device=config.device).manual_seed(
        study_seed(config, "noise", drop=drop, slot=slot)
    )
    noise = torch.randn(
        clean.shape,
        dtype=config.complex_dtype,
        device=config.device,
        generator=generator,
    )
    return clean, noise, channels, float(torch.stack(desired_energy).mean().item())


def prepare(config, group):
    cases = {
        estimator: make_srs_case(
            config,
            rx_antennas=group.rx,
            cyclic_shifts=group.parameter,
            estimator=estimator,
            slot=0,
        )
        for estimator in config.srs_estimators
    }
    return config, derive_srs_receiver_tables(), cases


def evaluate(owner, cache, group, drop):
    config, table, cases = cache
    states, records = prepare_srs_links(config, group.rx, group.parameter, drop)
    totals = {
        (est, snr): dict(
            error_energy=0.0,
            reference_energy=0.0,
            clean_error_energy=0.0,
            signal_energy=0.0,
            noise_energy=0.0,
            measurement_sample_count=0,
            pilot_sample_count=0,
        )
        for est in config.srs_estimators
        for snr in config.snr_db
    }
    for slot in range(config.slots_per_drop):
        base = replace(cases[config.srs_estimators[0]], slot_index=slot)
        clean, noise, channels, signal = _slot_inputs(
            config, base, states, drop, slot, records=records
        )
        tx = transmit_srs(
            base.pdus[0],
            base.carrier,
            slot_index=slot,
            device=config.device,
            dtype=config.complex_dtype,
        )
        frequencies = tx.frequencies[0]
        for estimator in config.srs_estimators:
            case = replace(cases[estimator], slot_index=slot)
            clean_error, reference, count = _error_energies(
                case, clean, channels, estimator, table, owner
            )
            for snr in config.snr_db:
                added = noise * 10 ** (-snr / 20)
                error, actual_reference, samples = _error_energies(
                    case, clean + added, channels, estimator, table, owner
                )
                if (
                    not math.isclose(reference, actual_reference, rel_tol=1e-10)
                    or samples != count
                ):
                    raise ValueError("SRS clean/noisy physical coordinates disagree")
                values = dict(
                    error_energy=error,
                    reference_energy=reference,
                    clean_error_energy=clean_error,
                    signal_energy=signal,
                    noise_energy=float(
                        added[frequencies, 13].abs().square().sum(dtype=torch.float64)
                    ),
                    measurement_sample_count=count,
                    pilot_sample_count=frequencies.numel() * group.rx,
                )
                for key, value in values.items():
                    totals[estimator, snr][key] += value
    rows = []
    for (estimator, snr), point in totals.items():
        count = point["pilot_sample_count"]
        rows.append(
            dict(
                key=curve_key(
                    "srs",
                    bs_rx=group.rx,
                    ue_tx=1,
                    cyclic_shifts=group.parameter,
                    estimator=estimator,
                    symbols=(13,),
                ),
                drop=drop,
                snr_db=snr,
                error_energy=point["error_energy"],
                reference_energy=point["reference_energy"],
                clean_nmse_linear=point["clean_error_energy"]
                / point["reference_energy"],
                received_pilot_power=point["signal_energy"] / count,
                pilot_sample_count=count,
                measurement_sample_count=point["measurement_sample_count"],
                measured_noise_power=point["noise_energy"] / count,
            )
        )
    return rows, dict(drop=drop, links=records)


def profiles(cache, group):
    return [
        srs_profile(
            cache[0], group.rx, group.parameter, case=next(iter(cache[2].values()))
        )[1]
    ]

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

"""Uplink DMRS physical-truth measurements, also used as the downlink proxy."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import torch

from aerial_lls.channel import draw_awgn_standard
from aerial_lls.channel.uma import UmaArray, sample_uma, uma_frequency_response
from aerial_lls.common.antenna_arrays import canonical_bs_panel, canonical_ue_panel
from aerial_lls.common.pxsch.dmrs_positions import findDmrsSymbPos
from aerial_lls.pusch.channel_estimator import (
    PuschChannelEstimate,
    PuschChannelEstimator,
)
from aerial_lls.pusch.config import PuschCaseConfig
from aerial_lls.pusch.performance_config import performance_manifest
from aerial_lls.pusch.receiver_performance import (
    _estimate_channels,
    _measure_pusch_performance_channel_estimation_error,
    prepare_performance_channel_estimators,
)
from aerial_lls.pusch.transmitter import PuschTxResult, transmit_eager
from aerial_lls.runtime import ThreefryStream

from .channels import (
    _base_metadata,
    _record_link,
    _uma_configuration,
    occupied_frequencies_hz,
    ofdm_symbol_times_seconds,
    prepare_channel_drop,
)
from .config import DMRS_ESTIMATORS, DMRS_PATTERNS, CampaignConfig, seed_for
from .measurement import curve_key, data_energies, energies, gaussian


@dataclass(frozen=True)
class SlotInputs:
    """One transmit grid and unit-noise tensor shared by every estimator/SNR."""

    transmit: PuschTxResult
    clean_grid: torch.Tensor
    standard_noise: torch.Tensor
    genie_channel_symbols: torch.Tensor
    seeds: dict[str, int]


def prepare_slot_inputs(
    config: CampaignConfig,
    case: PuschCaseConfig,
    physical_cfr: torch.Tensor,
    *,
    channel: str,
    drop: int,
    slot_index: int,
) -> SlotInputs:
    """Apply physical H once; estimator truth retains transmit layer scaling."""
    expected = (
        case.channel.output_antennas,
        case.carrier.tx_antennas,
        case.carrier.subcarriers,
        case.carrier.symbols_per_slot,
    )
    if (
        physical_cfr.shape != expected
        or physical_cfr.dtype != config.complex_dtype
        or physical_cfr.device != torch.device(config.device)
    ):
        raise ValueError(
            "physical CFR dimensions, dtype and device must match the allocation"
        )
    if not bool(torch.isfinite(physical_cfr).all()):
        raise ValueError("physical CFR must be finite")
    seeds = {
        name: seed_for(config, name, channel=channel, drop=drop, slot=slot_index)
        for name in ("payload", "noise")
    }
    payload = ThreefryStream(seeds["payload"], device=config.device).payload_bits(
        case.coding.transport_block_size
    )
    transmit = transmit_eager(
        case, payload, device=config.device, complex_dtype=config.complex_dtype
    )
    clean = torch.einsum("rtks,kst->ksr", physical_cfr, transmit.resource_grid)
    scale = case.allocation.layers**0.5 if case.normalize_power_over_layers else 1.0
    truth = physical_cfr / scale
    noise = draw_awgn_standard(
        clean,
        stream=ThreefryStream(seeds["noise"], device=config.device),
        draw_site="chest_model.noise",
    )
    return SlotInputs(transmit, clean, noise, truth, seeds)


def measure_pusch_channel_estimation(
    case: PuschCaseConfig,
    receive_grid: torch.Tensor,
    dmrs_sequence: torch.Tensor,
    genie_channel_symbols: torch.Tensor,
    *,
    channel_estimators: tuple[PuschChannelEstimator, ...],
) -> tuple[tuple[PuschChannelEstimate, ...], torch.Tensor, torch.Tensor]:
    """Reuse production estimation, shared moments and DMRS truth projection.

    The explicitly frequency-grid study measures at the estimator input, before
    the full receiver's FP16/BFP projection, equalization and decoding.
    """
    estimates = _estimate_channels(
        config=case,
        receive_grid=receive_grid,
        dmrs_sequence=dmrs_sequence,
        estimators=channel_estimators,
    )
    _, error, reference, _ = _measure_pusch_performance_channel_estimation_error(
        config=case,
        receive_grid=receive_grid,
        estimated_values=tuple(value.estimate for value in estimates),
        genie_channel_symbols=genie_channel_symbols,
    )
    if error is None or reference is None:
        raise ValueError("channel estimation measurements require explicit genie truth")
    return estimates, error, reference


def ul_case(layers, pattern, estimator, rb):
    manifest = performance_manifest(7911 if layers == 1 else 7915, frame_count=1)
    conf = manifest["configuration"]
    mask = findDmrsSymbPos(0, 14, 2, 1, DMRS_PATTERNS.index(pattern), "UL", "typeA")
    assert tuple(i for i, x in enumerate(mask) if x) == pattern
    conf["carrier"]["N_grid_size_mu"] = 273
    conf["pusch"].update(
        rbSize=rb,
        StartSymbolIndex=0,
        NrOfSymbols=14,
        DmrsSymbPos=mask,
        maxLength=1,
        TransformPrecoding=1,
        DmrsMappingType=0,
    )
    conf["case_table_row"].update(maxLen=1, addPos=DMRS_PATTERNS.index(pattern))
    conf["simulation"]["alg"]["ChEst_alg_selector"] = DMRS_ESTIMATORS[estimator]
    return PuschCaseConfig.from_semantic_manifest(manifest)


def physical(config, bs, ue, drop):
    """Reuse the initial geometry/cluster seeds; enlarge real physical panels."""
    if bs == 4 and ue in (1, 2):
        p = prepare_channel_drop(
            config, channel=config.channel_model, layers=ue, drop=drop, full_grid=True
        )
        return p.frequency_response(0), p.metadata
    donor_layers = min(ue, 2)
    metadata = _base_metadata(config, config.channel_model, donor_layers, drop)
    uma, carrier = _uma_configuration(
        config, config.channel_model, donor_layers, metadata, full_grid=True
    )
    m, n = canonical_bs_panel(bs)
    um, un, pol = canonical_ue_panel(ue)
    uma = replace(
        uma,
        bs_array=replace(uma.bs_array, m=m, n=n),
        ue_array=UmaArray(
            m=um, n=un, polarization_deg=(0.0,) if pol == 1 else (0.0, 90.0)
        ),
    )
    state = sample_uma(
        uma,
        seed=metadata["seeds"]["channel"],
        device=config.device,
        dtype=config.real_dtype,
    )
    _record_link(metadata, state)
    metadata.update(
        bs_array=asdict(uma.bs_array),
        ue_array=asdict(uma.ue_array),
        physical_config=asdict(uma),
        bs_ports=bs,
        ue_ports=ue,
    )
    h = uma_frequency_response(
        state,
        frequencies_hz=occupied_frequencies_hz(
            carrier, device=config.device, dtype=config.real_dtype
        ),
        times_seconds=ofdm_symbol_times_seconds(
            carrier, slot_index=0, device=config.device, dtype=config.real_dtype
        ),
        remove_large_scale_gain=True,
    )
    return h, metadata


def _prepare(campaign, device, rx, layers, rb):
    cfg = replace(campaign, device=device)
    entries = []
    flat = torch.ones((rx, layers, 3276, 14), dtype=cfg.complex_dtype, device=device)
    for pattern in campaign.dmrs_patterns:
        cases = {}
        for estimator in campaign.dmrs_estimators:
            c = ul_case(layers, pattern, estimator, rb)
            cases[estimator] = replace(
                c,
                channel=replace(c.channel, output_antennas=rx),
                carrier=replace(c.carrier, fronthaul_uplink_ports=rx),
            )
        inputs = prepare_slot_inputs(
            cfg,
            next(iter(cases.values())),
            flat,
            channel=cfg.channel_model,
            drop=0,
            slot_index=0,
        )
        prepared = {
            e: prepare_performance_channel_estimators(
                c, device=device, complex_dtype=cfg.complex_dtype, fast=True
            )
            for e, c in cases.items()
        }
        coordinates = inputs.transmit.trace["data_resource_indices"]
        mask = torch.zeros((12 * rb, 14), dtype=torch.bool, device=device)
        mask[coordinates[:, 0], coordinates[:, 1]] = True
        entries.append((pattern, cases, inputs.transmit, prepared, mask))
    return cfg, entries


def _evaluate(owner, cache, rx, layers, drop, snrs, rb):
    cfg, entries = cache
    h, metadata = physical(cfg, rx, layers, drop)
    noise = gaussian((3276, 14, rx), cfg, drop, "ul-noise")
    rows = []
    controls = []
    indices = torch.arange(0, 12 * rb, 2, device=cfg.device)
    for pattern, cases, tx, prepared, mask in entries:
        clean = torch.einsum("rtks,kst->ksr", h, tx.resource_grid)
        symbols = torch.tensor(pattern, device=cfg.device)
        power = (
            clean[indices[:, None], symbols[None, :]]
            .abs()
            .square()
            .mean(dtype=torch.float64)
        )
        scale = power.rsqrt().to(cfg.real_dtype)
        clean = clean * scale
        truth = (
            h
            * scale
            / (
                layers**0.5
                if next(iter(cases.values())).normalize_power_over_layers
                else 1.0
            )
        )
        for estimator, case in cases.items():
            native, ce, cr = owner.measure(
                case, clean, tx.trace["dmrs_sequence"], truth, prepared[estimator]
            )
            clean_ratio = float(ce / cr)
            samples = torch.stack([x.estimate[..., : 12 * rb] for x in native])
            cde, cdr = data_energies(samples, pattern, truth[..., : 12 * rb, :], mask)
            controls.append(
                dict(
                    pattern=pattern,
                    estimator=estimator,
                    clean_nmse_linear=clean_ratio,
                    data_clean_nmse_linear=float(cde / cdr),
                    received_power_before=float(power),
                )
            )
            for snr in snrs:
                added = noise * 10 ** (-snr / 20)
                native, e, r = owner.measure(
                    case,
                    clean + added,
                    tx.trace["dmrs_sequence"],
                    truth,
                    prepared[estimator],
                )
                ev, rv = energies(e, r)
                samples = torch.stack([x.estimate[..., : 12 * rb] for x in native])
                de, dr = data_energies(samples, pattern, truth[..., : 12 * rb, :], mask)
                dev, drv = energies(de, dr)
                rows.append(
                    dict(
                        key=curve_key(
                            "dmrs",
                            bs_rx=rx,
                            ue_tx=layers,
                            layers=layers,
                            symbols=pattern,
                            estimator=estimator,
                        ),
                        drop=drop,
                        snr_db=snr,
                        received_pilot_power=float(power * scale.double().square()),
                        pilot_sample_count=int(indices.numel() * len(pattern) * rx),
                        error_energy=ev,
                        reference_energy=rv,
                        data_error_energy=dev,
                        data_reference_energy=drv,
                        data_sample_count=int(mask.sum()) * rx * layers,
                        clean_nmse_linear=clean_ratio,
                        data_clean_nmse_linear=float(cde / cdr),
                        measured_noise_power=float(
                            added[indices[:, None], symbols[None, :]]
                            .abs()
                            .square()
                            .mean(dtype=torch.float64)
                        ),
                    )
                )
    return rows, dict(drop=drop, channel=metadata, controls=controls)


def prepare(config, group):
    return _prepare(
        config, config.device, group.rx, group.parameter, config.resource_blocks
    )


def evaluate(owner, cache, group, drop):
    return _evaluate(
        owner,
        cache,
        group.rx,
        group.parameter,
        drop,
        cache[0].snr_db,
        cache[0].resource_blocks,
    )


def profiles(cache, group):
    return [
        dict(
            estimator=e,
            symbols_zero_based=pattern,
            native_dmrs_parameters=asdict(case.dmrs),
            native_dmrs_symbol_indices="one-based",
            carrier=asdict(case.carrier),
            allocation=asdict(case.allocation),
            receiver=asdict(case.receiver),
            normalize_power_over_layers=case.normalize_power_over_layers,
            data_RE_count=int(mask.sum()),
        )
        for pattern, cases, _tx, _prepared, mask in cache[1]
        for e, case in cases.items()
    ]

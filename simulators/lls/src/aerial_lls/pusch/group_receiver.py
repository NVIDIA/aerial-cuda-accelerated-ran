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

"""GPU-native same-user-group PUSCH receive composition."""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Callable as _Callable

import torch

from aerial_lls.common import scramble
from aerial_lls.fec.crc import add_crc
from aerial_lls.fec.ldpc import (
    LdpcDecoderState,
    derate_match,
    prepare_ldpc_decoder,
)

from .channel_estimator import PuschChannelEstimate, PuschChannelEstimator
from .config import PuschCaseConfig
from .demapper import soft_demap_pusch
from .equalizer import (
    PuschEqualizerResult,
    estimate_noise_covariance_pusch,
    run_equalizer_pusch,
)
from .receiver import (
    PuschRxResult,
    _decode_pusch_ldpc,
    _ldpc_iteration_limit,
    _reconstruct_pusch_ulsch_llrs,
    prepare_harq_decoder_llrs,
    project_receive_grid,
)
from .uci import (
    PuschUciRoute,
    decode_uci,
    effective_harq_ack_bit_length,
    prepare_uci_route,
    receiver_csi2_bit_length,
)


@dataclass(frozen=True, slots=True)
class PuschGroupRxFrontend:
    """Joint channel-estimation/equalization state for one UE group."""

    config: PuschCaseConfig
    receive_grid: torch.Tensor
    references: torch.Tensor
    initial_estimates: tuple[PuschChannelEstimate, ...]
    channel_estimates: tuple[PuschChannelEstimate, ...]
    equalizer: PuschEqualizerResult
    early_noise_variance: torch.Tensor
    user_indices: tuple[int, ...]


def joint_group_config(configs: tuple[PuschCaseConfig, ...]) -> PuschCaseConfig:
    """Resolve the synthetic joint-layer frontend configuration used by LLS."""

    if not configs:
        raise ValueError("a PUSCH UE group cannot be empty")
    first = configs[0]
    geometry = (
        first.carrier,
        first.allocation.bwp_start,
        first.allocation.bwp_size,
        first.allocation.rb_start,
        first.allocation.rb_size,
        first.allocation.start_symbol_one_based,
        first.allocation.symbol_count,
        first.dmrs.symbols,
        first.dmrs.max_length,
        first.dmrs.additional_position,
        first.dmrs.scrambling_identity,
        first.dmrs.scid,
        first.dmrs.configuration_type,
        first.dmrs.mapping_type,
        first.dmrs.cdm_groups_without_data,
    )
    for config in configs[1:]:
        current = (
            config.carrier,
            config.allocation.bwp_start,
            config.allocation.bwp_size,
            config.allocation.rb_start,
            config.allocation.rb_size,
            config.allocation.start_symbol_one_based,
            config.allocation.symbol_count,
            config.dmrs.symbols,
            config.dmrs.max_length,
            config.dmrs.additional_position,
            config.dmrs.scrambling_identity,
            config.dmrs.scid,
            config.dmrs.configuration_type,
            config.dmrs.mapping_type,
            config.dmrs.cdm_groups_without_data,
        )
        if current != geometry:
            raise ValueError(
                "same-group PUSCH PDUs must share allocation and DMRS geometry"
            )
    layers = sum(config.allocation.layers for config in configs)
    ports = tuple(port for config in configs for port in config.dmrs.port_indices)
    if len(ports) != layers:
        raise ValueError("same-group PUSCH DMRS ports do not match total layers")
    channel = first.channel
    if first.static_dynamic_beamforming_enabled:
        detector_streams = (
            first.digital_beamforming_interfaces
            if first.digital_beamforming_interfaces
            else layers
        )
        channel = replace(channel, output_antennas=detector_streams)
    elif first.ul_receive_beamforming_enabled:
        channel = replace(channel, output_antennas=first.cell_config_ports)
    return replace(
        first,
        allocation=replace(first.allocation, layers=layers),
        dmrs=replace(first.dmrs, port_indices=ports),
        channel=channel,
    )


def _slice_channel_estimate(
    estimate: PuschChannelEstimate, layers: slice
) -> PuschChannelEstimate:
    return replace(
        estimate,
        estimate=estimate.estimate[:, layers, :],
        ls_estimate=estimate.ls_estimate[:, layers, :],
    )


def _slice_equalizer(
    equalizer: PuschEqualizerResult, layers: slice, user_position: int
) -> PuschEqualizerResult:
    return replace(
        equalizer,
        weights=equalizer.weights[:, layers, :, :],
        residual_error=equalizer.residual_error[layers, ...],
        symbols=equalizer.symbols[:, :, layers],
        cfo_angle=equalizer.cfo_angle[:, layers],
        cfo_hz=equalizer.cfo_hz[:, layers],
        cfo_rotation=equalizer.cfo_rotation[:, :, layers],
        fo_compensation_buffer_output=(
            equalizer.fo_compensation_buffer_output[user_position : user_position + 1]
        ),
        timing_offset=equalizer.timing_offset[:, layers],
        timing_microseconds=equalizer.timing_microseconds[:, layers],
        residual_error_tv=(
            None
            if equalizer.residual_error_tv is None
            else equalizer.residual_error_tv[layers, ...]
        ),
    )


def _decode_group_user_csi_part2_llrs(
    config: PuschCaseConfig,
    uci_route: PuschUciRoute,
    effective_csi2_bits: int,
    gather: _Callable[[torch.Tensor, int], torch.Tensor],
    decoded_csi2: torch.Tensor,
    csi2_confidence: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather, puncture and decode the routed CSI-part-2 LLR sequence."""
    csi2_llrs = gather(uci_route.csi2_indices, effective_csi2_bits)
    if uci_route.csi2_puncture_indices.numel():
        csi2_llrs = csi2_llrs.clone()
        csi2_llrs.index_fill_(0, uci_route.csi2_puncture_indices, 0.0)
    if effective_csi2_bits:
        (decoded_csi2, csi2_confidence) = decode_uci(
            csi2_llrs,
            effective_csi2_bits,
            config.coding.modulation_order,
            list_length=config.receiver.uci_list_length,
        )
    return (csi2_llrs, decoded_csi2, csi2_confidence)


def _decode_group_user(
    config: PuschCaseConfig,
    frontend: PuschGroupRxFrontend,
    layers: slice,
    user_position: int,
    harq_llr_buffer: torch.Tensor | None,
    uci_route: PuschUciRoute | None,
    ldpc_decoder: LdpcDecoderState | None,
    fast_decoder: bool,
) -> PuschRxResult:
    """Run one UE's demapper/de-rate/LDPC backend from the joint frontend."""

    if config.transform_precoding:
        raise NotImplementedError("same-group transform-precoded PUSCH is not migrated")
    estimates = tuple(
        _slice_channel_estimate(value, layers) for value in frontend.channel_estimates
    )
    initial = tuple(
        _slice_channel_estimate(value, layers) for value in frontend.initial_estimates
    )
    equalizer = _slice_equalizer(frontend.equalizer, layers, user_position)
    soft_demapper = soft_demap_pusch(
        config, equalizer.symbols, equalizer.residual_error
    )
    equalized = equalizer.symbols.permute(1, 0, 2).reshape(-1)
    scrambled_llrs = soft_demapper.sequence
    sequence, _ = scramble(
        torch.zeros(
            scrambled_llrs.numel(),
            dtype=torch.uint8,
            device=frontend.receive_grid.device,
        ),
        config.data_scrambling_identity,
        config.rnti,
    )
    descrambled_llrs = scrambled_llrs * (
        1 - 2 * sequence.reshape(-1).to(scrambled_llrs.dtype)
    )
    full_descrambled_llrs = descrambled_llrs
    harq_llrs = torch.empty_like(descrambled_llrs[:0])
    csi1_llrs = torch.empty_like(descrambled_llrs[:0])
    csi2_llrs = torch.empty_like(descrambled_llrs[:0])
    decoded_harq = torch.empty(
        0, dtype=torch.uint8, device=frontend.receive_grid.device
    )
    decoded_csi1 = decoded_harq
    decoded_csi2 = decoded_harq
    confidence = torch.ones(
        (), dtype=descrambled_llrs.dtype, device=descrambled_llrs.device
    )
    harq_confidence = confidence
    csi1_confidence = confidence
    csi2_confidence = confidence
    effective_csi2_bits = int(config.csi_part2_bit_length)
    if uci_route is not None:
        effective_harq = effective_harq_ack_bit_length(config)

        def gather(indices: torch.Tensor, payload_length: int) -> torch.Tensor:
            if payload_length != 1 or config.coding.modulation_order == 1:
                return descrambled_llrs[indices]
            qm = config.coding.modulation_order
            lanes = config.allocation.layers * qm
            raw = scrambled_llrs[indices].reshape(-1, lanes)
            gold = sequence.reshape(-1)[indices].reshape(-1, lanes)
            signs = torch.ones_like(raw)
            for layer in range(config.allocation.layers):
                first = layer * qm
                sign = 1 - 2 * gold[:, first].to(raw.dtype)
                signs[:, first] = sign
                signs[:, first + 1] = sign
            return (raw * signs).reshape(-1)

        harq_llrs = gather(uci_route.harq_indices, effective_harq)
        csi1_llrs = gather(uci_route.csi1_indices, config.csi_part1_bit_length)
        if effective_harq:
            decoded_harq, harq_confidence = decode_uci(
                harq_llrs,
                effective_harq,
                config.coding.modulation_order,
                list_length=config.receiver.uci_list_length,
            )
        if config.csi_part1_bit_length:
            decoded_csi1, csi1_confidence = decode_uci(
                csi1_llrs,
                config.csi_part1_bit_length,
                config.coding.modulation_order,
                list_length=config.receiver.uci_list_length,
            )
        effective_csi2_bits = receiver_csi2_bit_length(config, decoded_csi1)
        if effective_csi2_bits != config.csi_part2_bit_length:
            uci_route = prepare_uci_route(
                replace(
                    config,
                    csi_part2_bit_length=effective_csi2_bits,
                ),
                device=descrambled_llrs.device,
            )
            assert uci_route is not None
        csi2_llrs, decoded_csi2, csi2_confidence = _decode_group_user_csi_part2_llrs(
            config=config,
            uci_route=uci_route,
            effective_csi2_bits=effective_csi2_bits,
            gather=gather,
            decoded_csi2=decoded_csi2,
            csi2_confidence=csi2_confidence,
        )
        descrambled_llrs = _reconstruct_pusch_ulsch_llrs(
            uci_route, full_descrambled_llrs, descrambled_llrs
        )
    coding = config.coding
    derated, parity_nodes, derate_indices, derate_sizes = derate_match(
        descrambled_llrs,
        blocks=coding.code_blocks,
        modulation_order=coding.modulation_order,
        layers=config.allocation.layers,
        base_graph=coding.base_graph,
        block_size=coding.code_block_size,
        filler_bits=coding.filler_bits,
        block_payload_size=coding.code_block_payload_size,
        lifting_size=coding.lifting_size,
        redundancy_version=coding.redundancy_version,
        nref=coding.nref,
        output_length=(
            coding.rate_matched_bits
            if uci_route is None
            else uci_route.ulsch_rate_matched_bits
        ),
    )
    derated, decoder_llrs = prepare_harq_decoder_llrs(derated, harq_llr_buffer)
    decoder = ldpc_decoder or prepare_ldpc_decoder(
        base_graph=coding.base_graph,
        lifting_set_index=coding.lifting_set_index,
        lifting_size=coding.lifting_size,
        parity_nodes=parity_nodes,
        device=frontend.receive_grid.device,
    )
    iteration_limit = _ldpc_iteration_limit(config)
    code_blocks, actual_iterations = _decode_pusch_ldpc(
        config,
        decoder_llrs,
        decoder,
        maximum_iterations=iteration_limit,
        fast=fast_decoder,
    )
    iterations = actual_iterations.to(torch.float64)
    block_data_bits = coding.code_block_payload_size - (
        24 if coding.code_blocks > 1 else 0
    )
    transport_with_crc = code_blocks[:block_data_bits].transpose(0, 1).reshape(-1)
    transport_block = transport_with_crc[: coding.transport_block_size]
    expected_with_crc, _ = add_crc(transport_block, coding.transport_crc)
    transport_error = torch.any(
        expected_with_crc != transport_with_crc[: expected_with_crc.numel()]
    ).to(torch.uint8)
    trace = MappingProxyType(
        {
            "receive_grid": frontend.receive_grid,
            "channel_ls_estimate": torch.stack(
                [value.ls_estimate for value in estimates], dim=-1
            ),
            "channel_estimate": torch.stack(
                [value.estimate for value in estimates], dim=-1
            ),
            "channel_early_estimate": initial[0].estimate,
            "early_noise_variance": frontend.early_noise_variance,
            "channel_delay_mean": torch.stack(
                [value.delay_mean for value in estimates]
            ).reshape(-1),
            "channel_delay_mean_microseconds": torch.stack(
                [value.delay_mean_microseconds for value in estimates]
            ).reshape(-1),
            "channel_delay_spread_microseconds": torch.stack(
                [value.delay_spread_microseconds for value in estimates]
            ).reshape(-1),
            "channel_r1": torch.stack([value.r1 for value in estimates]).reshape(-1),
            "noise_covariance": equalizer.covariance,
            "noise_variance": equalizer.noise_variance,
            "noise_variance_per_dmrs": equalizer.noise_variance_per_dmrs,
            "equalizer_weights": equalizer.weights,
            "equalizer_residual_error": equalizer.residual_error,
            "cfo_angle": equalizer.cfo_angle,
            "cfo_hz": equalizer.cfo_hz,
            "cfo_rotation": equalizer.cfo_rotation,
            "timing_offset": equalizer.timing_offset,
            "timing_microseconds": equalizer.timing_microseconds,
            "equalized_dft_symbols": equalizer.symbols,
            "equalized_symbols": equalized,
            "soft_demapper_grid": soft_demapper.grid,
            "scrambled_llrs": scrambled_llrs,
            "descrambled_llrs": descrambled_llrs,
            "harq_llrs": harq_llrs,
            "csi1_llrs": csi1_llrs,
            "csi2_llrs": csi2_llrs,
            "decoded_harq_payload": decoded_harq,
            "decoded_csi1_payload": decoded_csi1,
            "decoded_csi2_payload": decoded_csi2,
            "harq_confidence": harq_confidence,
            "csi1_confidence": csi1_confidence,
            "csi2_confidence": csi2_confidence,
            "derate_matched_llrs": derated,
            "decoder_llrs": decoder_llrs,
            "derate_indices": derate_indices,
            "derate_sizes": derate_sizes,
            "decoded_code_blocks": code_blocks,
            "decoded_transport_with_crc": transport_with_crc,
            "ldpc_iterations": iterations,
            "decoded_transport_block": transport_block,
            "transport_block_error": transport_error,
        }
    )
    return PuschRxResult(
        receive_grid=frontend.receive_grid,
        equalized_symbols=equalized,
        decoded_transport_block=transport_block,
        transport_block_error=transport_error,
        channel_estimate=estimates[0],
        equalizer=equalizer,
        soft_demapper=soft_demapper,
        trace=trace,
        effective_csi_part2_bit_length=effective_csi2_bits,
    )


def receive_pusch_group(
    configs: tuple[PuschCaseConfig, ...],
    raw_receive_grid: torch.Tensor,
    dmrs_sequence: torch.Tensor,
    channel_estimators: tuple[PuschChannelEstimator, ...],
    *,
    user_indices: tuple[int, ...],
    harq_llr_buffers: tuple[torch.Tensor | None, ...] | None = None,
    uci_routes: tuple[PuschUciRoute | None, ...] | None = None,
    ldpc_decoders: tuple[LdpcDecoderState | None, ...] | None = None,
    fast_decoder: bool = False,
    input_projected: bool = False,
) -> tuple[tuple[PuschRxResult, ...], PuschGroupRxFrontend]:
    """Jointly equalize one LLS UE group, then decode each UE on GPU."""

    buffers = harq_llr_buffers or (None,) * len(configs)
    if len(buffers) != len(configs):
        raise ValueError("group HARQ buffer count does not match PDU count")
    routes = uci_routes or (None,) * len(configs)
    if len(routes) != len(configs):
        raise ValueError("group UCI route count does not match PDU count")
    decoders = ldpc_decoders or (None,) * len(configs)
    if len(decoders) != len(configs):
        raise ValueError("group LDPC decoder count does not match PDU count")
    joint = joint_group_config(configs)
    projected_grid = (
        raw_receive_grid
        if input_projected
        else project_receive_grid(joint, raw_receive_grid)
    )
    receive_grid = projected_grid[..., : joint.channel.output_antennas]
    references = dmrs_sequence
    if references.ndim == 1:
        references = references[:, None]
    expected = 6 * joint.allocation.rb_size
    if references.shape[0] != expected:
        first = 6 * (joint.allocation.start_prb_one_based - 1)
        references = references[first : first + expected]
    reference_groups = tuple(
        references[
            :,
            position * joint.dmrs.max_length : (position + 1) * joint.dmrs.max_length,
        ]
        for position in range(len(channel_estimators))
    )
    initial = tuple(
        estimator.run(receive_grid, reference_groups[position])
        for position, estimator in enumerate(channel_estimators)
    )
    shared_r0 = torch.stack([value.r0.reshape(()) for value in initial]).mean()
    shared_r1 = torch.stack([value.r1.reshape(()) for value in initial]).mean()
    estimates = (
        initial
        if joint.receiver.channel_estimator in (2, 4)
        else tuple(
            estimator.run_with_shared_moments(
                receive_grid,
                reference_groups[position],
                initial[position],
                (shared_r0, shared_r1),
            )
            for position, estimator in enumerate(channel_estimators)
        )
    )
    early_config = replace(
        joint,
        dmrs=replace(
            joint.dmrs,
            additional_position=0,
            symbols=joint.dmrs.symbols[: joint.dmrs.max_length],
        ),
    )
    _early_covariance, early_noise, _early_noise_per_dmrs = (
        estimate_noise_covariance_pusch(
            config=early_config,
            receive_grid=receive_grid,
            dmrs_sequence=reference_groups[0],
            channel_estimates=(initial[0].estimate,),
            fast=fast_decoder,
        )
    )
    equalizer = run_equalizer_pusch(
        config=joint,
        receive_grid=receive_grid,
        dmrs_sequence=references,
        channel_estimates=tuple(value.estimate for value in estimates),
        layer_groups=tuple(config.allocation.layers for config in configs),
        cfo_user_configs=configs,
        fast=fast_decoder,
    )
    frontend = PuschGroupRxFrontend(
        config=joint,
        receive_grid=receive_grid,
        references=references,
        initial_estimates=initial,
        channel_estimates=estimates,
        equalizer=equalizer,
        early_noise_variance=early_noise,
        user_indices=user_indices,
    )
    results = []
    offset = 0
    for user_position, (config, buffer, route, decoder) in enumerate(
        zip(configs, buffers, routes, decoders, strict=True)
    ):
        stop = offset + config.allocation.layers
        results.append(
            _decode_group_user(
                config=config,
                frontend=frontend,
                layers=slice(offset, stop),
                user_position=user_position,
                harq_llr_buffer=buffer,
                uci_route=route,
                ldpc_decoder=decoder,
                fast_decoder=fast_decoder,
            )
        )
        offset = stop
    return tuple(results), frontend


__all__ = [
    "PuschGroupRxFrontend",
    "joint_group_config",
    "receive_pusch_group",
]

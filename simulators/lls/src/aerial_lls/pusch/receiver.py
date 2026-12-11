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

"""GPU-native PUSCH receive paths derived from LLS."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Literal, Mapping

import torch

from aerial_lls.channel import bfp_roundtrip, complex_fp16nv, fixed_point_roundtrip
from aerial_lls.common import scramble
from aerial_lls.fec.ldpc import (
    LdpcDecoderState,
    derate_match,
    prepare_ldpc_decoder,
)
from aerial_lls.fec.ldpc.decoder import LdpcDecoderOptions
from aerial_lls.fec.ldpc.typed import _decode_ldpc_with_options
from aerial_lls.fec.uci import PreparedUciPolarDecoderState
from aerial_lls.runtime.device_constants import device_tuple

from .channel_estimator import PuschChannelEstimate, PuschChannelEstimator
from .config import PuschCaseConfig
from .demapper import (
    PuschSoftDemapResult,
    soft_demap_pusch,
)
from .equalizer import (
    PuschEqualizerResult,
    estimate_noise_covariance_pusch,
    run_equalizer_pusch,
)
from .uci import (
    PuschUciRoute,
    decode_uci,
    effective_harq_ack_bit_length,
    prepare_uci_route,
    receiver_csi2_bit_length,
)


def _compact_scramble_indices(
    receiver_symbols: tuple[int, ...],
    dmrs_symbols: tuple[int, ...],
    n_re: int,
    lanes: int,
    device_name: str,
) -> torch.Tensor:
    """Return the fixed compact-to-full scrambling scatter topology."""

    dmrs = frozenset(dmrs_symbols)
    indices = tuple(
        (position * n_re + re_index) * lanes + lane
        for position, symbol in enumerate(receiver_symbols)
        for re_index in range(n_re)
        if symbol not in dmrs or re_index % 2 == 1
        for lane in range(lanes)
    )
    return device_tuple(indices, torch.int64, device_name)


def prepare_harq_decoder_llrs(
    derated: torch.Tensor,
    harq_llr_buffer: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return MATLAB-equivalent persistent HARQ state and decoder input.

    ``detPusch`` stores the accumulated de-rate output in ``llrBuffer`` before
    clipping a local ``derateCbs`` copy to the LDPC decoder's saturation range.
    Keeping these tensors separate is required once retransmissions can drive
    the persistent soft buffer beyond that range.
    """

    accumulated = derated
    if harq_llr_buffer is not None:
        if harq_llr_buffer.shape != derated.shape:
            raise ValueError("HARQ LLR buffer shape does not match de-rate output")
        accumulated = derated + harq_llr_buffer.to(
            device=derated.device, dtype=derated.dtype
        )
    return accumulated, torch.clamp(accumulated, -10000.0, 10000.0)


def _ldpc_iteration_limit(config: PuschCaseConfig) -> int:
    """Return LLS's default ``LDPC_DMI_method='LUT_spef'`` limit."""

    if config.receiver.ldpc_dmi_method == 0:
        return config.receiver.ldpc_max_iterations
    if config.receiver.ldpc_dmi_method == 2:
        return config.receiver.ldpc_max_iterations_per_ue

    spectral_efficiency = (
        config.coding.modulation_order * config.coding.target_code_rate / 1024.0
    )
    if spectral_efficiency > 7.2:
        return 7
    if spectral_efficiency < 0.4:
        return 20
    return 10


def _decode_pusch_ldpc(
    config: PuschCaseConfig,
    llrs: torch.Tensor,
    state: LdpcDecoderState,
    *,
    maximum_iterations: int,
    fast: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select the authored stopping policy and retain actual per-block counts."""
    receiver = config.receiver
    coding = config.coding
    options = LdpcDecoderOptions(
        early_term=int(receiver.ldpc_early_termination_enabled),
        early_algorithm=receiver.ldpc_early_termination_algorithm,
        consecutive_iterations=receiver.ldpc_early_termination_consecutive_iterations,
        safeet_bad_threshold=receiver.ldpc_early_termination_bad_iteration_threshold,
    )
    return _decode_ldpc_with_options(
        llrs,
        state,
        maximum_iterations=maximum_iterations,
        base_graph=coding.base_graph,
        fast=fast,
        decoder_options=options,
        code_block_payload_size=coding.code_block_payload_size,
        crc_name="24B" if coding.code_blocks > 1 else coding.transport_crc,
    )


def project_receive_grid(
    config: PuschCaseConfig, raw_receive_grid: torch.Tensor
) -> torch.Tensor:
    """Apply LLS's FP16 then cuPHY fronthaul projection on the GPU."""

    # UL receive beamforming consumes the already-FP16 physical antenna grid;
    # its reduced output proceeds directly to cuPHY BFP transport. Applying a
    # second FP16 projection here would add a boundary absent from LLS.
    # forceRxVal likewise replaces the grid after LLS's first FP16 boundary,
    # so the forced values proceed directly to BFP/fixed-point transport.
    first_fp16 = (
        raw_receive_grid
        if (config.ul_receive_beamforming_enabled or config.force_receive_value)
        else complex_fp16nv(raw_receive_grid, config.channel.fp16_algorithm)
    )
    # LLS gNBreceiver applies SimCtrl.forceRxZero immediately after this
    # first FP16 boundary, before fixed-point/BFP transport projection.
    if config.force_receive_zero:
        first_fp16 = torch.zeros_like(first_fp16)
    if config.fixed_point_for_cuphy:
        projected = fixed_point_roundtrip(
            first_fp16, iq_width=config.fixed_point_for_cuphy
        )
    elif config.bfp_for_cuphy == 16:
        projected = first_fp16
    else:
        projected = bfp_roundtrip(
            first_fp16,
            iq_width=config.bfp_for_cuphy,
            maximum_resource_elements=config.oran_maximum_resource_elements,
            maximum_uplink_amplitude=config.maximum_uplink_amplitude,
        )
    return complex_fp16nv(projected, config.channel.fp16_algorithm)


def _detector_receive_interfaces(config: PuschCaseConfig) -> int:
    """Resolve the detector-facing stream count after UL beamforming."""

    # Static/dynamic beamforming is the terminal stream-selection boundary.
    # It therefore takes precedence when the authored case also enables the
    # earlier UL receive-beamforming stage.  Keeping this resolution shared by
    # the estimator configuration and grid projection prevents the two sides
    # from observing different antenna counts.
    if config.static_dynamic_beamforming_enabled:
        return (
            config.digital_beamforming_interfaces
            if config.digital_beamforming_interfaces
            else config.allocation.layers
        )
    if config.ul_receive_beamforming_enabled:
        return config.cell_config_ports
    return config.channel.output_antennas


def _detector_receive_grid(
    config: PuschCaseConfig, projected_grid: torch.Tensor
) -> torch.Tensor:
    """Select LLS's detector-facing beamforming interfaces."""

    if not (
        config.static_dynamic_beamforming_enabled
        or config.ul_receive_beamforming_enabled
    ):
        return projected_grid
    return projected_grid[..., : _detector_receive_interfaces(config)]


# Retain the private spelling for callers/tests written before the helper was
# needed by the static/dynamic beamforming HARQ composition.
_project_receive_grid = project_receive_grid


@dataclass(frozen=True, slots=True)
class PuschRxResult:
    receive_grid: torch.Tensor
    equalized_symbols: torch.Tensor
    decoded_transport_block: torch.Tensor
    transport_block_error: torch.Tensor
    channel_estimate: PuschChannelEstimate
    equalizer: PuschEqualizerResult
    soft_demapper: PuschSoftDemapResult
    trace: Mapping[str, torch.Tensor]
    effective_csi_part2_bit_length: int


@dataclass(frozen=True, slots=True)
class _PuschTransportDecodeResult:
    """Transport decode tensors retained for the public receiver result and trace."""

    derate_matched_llrs: torch.Tensor
    decoder_llrs: torch.Tensor
    derate_indices: torch.Tensor
    derate_sizes: torch.Tensor
    decoded_code_blocks: torch.Tensor
    ldpc_iterations: torch.Tensor
    decoded_transport_block: torch.Tensor
    decoded_transport_with_crc: torch.Tensor
    transport_block_error: torch.Tensor


def receive_pusch_exact_tv(
    config: PuschCaseConfig,
    raw_receive_grid: torch.Tensor,
    dmrs_sequence: torch.Tensor,
    channel_estimator: PuschChannelEstimator,
) -> PuschRxResult:
    """Deprecated compatibility wrapper over the general PUSCH receiver."""

    warnings.warn(
        "receive_pusch_exact_tv is deprecated; use receive_pusch",
        DeprecationWarning,
        stacklevel=2,
    )
    general_config = replace(
        config,
        receiver=replace(config.receiver, pipeline="general"),
    )
    return receive_pusch(
        config=general_config,
        raw_receive_grid=raw_receive_grid,
        dmrs_sequence=dmrs_sequence,
        channel_estimators=(channel_estimator,),
    )


def _estimate_and_equalize_pusch(
    dmrs_sequence: torch.Tensor,
    config: PuschCaseConfig,
    channel_estimators: tuple[PuschChannelEstimator, ...],
    positions: int,
    receive_grid: torch.Tensor,
    fast_decoder: bool,
) -> tuple[
    tuple[PuschChannelEstimate, ...],
    torch.Tensor,
    tuple[PuschChannelEstimate, ...],
    PuschEqualizerResult,
]:
    """Normalize DMRS references and retain the ordered initial/shared-moment channel estimates and equalizer."""
    references = dmrs_sequence
    if references.ndim == 1:
        references = references[:, None]
    expected_references = 6 * config.allocation.rb_size
    if references.shape[0] != expected_references:
        first_reference = 6 * (config.allocation.start_prb_one_based - 1)
        references = references[first_reference : first_reference + expected_references]
    reference_groups = tuple(
        (
            references[
                :,
                position * config.dmrs.max_length : (position + 1)
                * config.dmrs.max_length,
            ]
            for position in range(positions)
        )
    )
    initial = tuple(
        (
            estimator.run(receive_grid, reference_groups[position])
            for (position, estimator) in enumerate(channel_estimators)
        )
    )
    early_config = replace(
        config,
        dmrs=replace(
            config.dmrs,
            additional_position=0,
            symbols=config.dmrs.symbols[: config.dmrs.max_length],
        ),
    )
    (_early_covariance, early_noise, _early_noise_per_dmrs) = (
        estimate_noise_covariance_pusch(
            config=early_config,
            receive_grid=receive_grid,
            dmrs_sequence=reference_groups[0],
            channel_estimates=(initial[0].estimate,),
            fast=fast_decoder,
        )
    )
    shared_r0 = torch.stack([value.r0.reshape(()) for value in initial]).mean()
    shared_r1 = torch.stack([value.r1.reshape(()) for value in initial]).mean()
    estimates = tuple(
        estimator.run_with_shared_moments(
            receive_grid,
            reference_groups[position],
            initial[position],
            (shared_r0, shared_r1),
        )
        for position, estimator in enumerate(channel_estimators)
    )
    equalizer = run_equalizer_pusch(
        config=config,
        receive_grid=receive_grid,
        dmrs_sequence=references,
        channel_estimates=tuple((value.estimate for value in estimates)),
        fast=fast_decoder,
    )
    return (initial, early_noise, estimates, equalizer)


def _derive_pusch_descrambling_sequence(
    config: PuschCaseConfig,
    data_present: bool,
    receive_grid: torch.Tensor,
    scrambled_llrs: torch.Tensor,
) -> torch.Tensor:
    """Build the full or compact UCI-only scrambling scatter using the current receiver layout."""
    if config.dmrs.cdm_groups_without_data == 1 and (not data_present):
        (compact_sequence, _) = scramble(
            torch.zeros(
                config.coding.rate_matched_bits,
                dtype=torch.uint8,
                device=receive_grid.device,
            ),
            config.data_scrambling_identity,
            config.rnti,
        )
        n_re = config.allocation.frequency_elements
        lanes = config.allocation.layers * config.coding.modulation_order
        active_indices = _compact_scramble_indices(
            receiver_symbols=tuple(config.receiver_symbols),
            dmrs_symbols=tuple(config.dmrs.symbols),
            n_re=n_re,
            lanes=lanes,
            device_name=str(receive_grid.device),
        )
        sequence = torch.zeros(
            scrambled_llrs.numel(), dtype=torch.uint8, device=receive_grid.device
        )
        sequence.index_copy_(0, active_indices, compact_sequence.reshape(-1))
    else:
        (sequence, _) = scramble(
            torch.zeros(
                scrambled_llrs.numel(), dtype=torch.uint8, device=receive_grid.device
            ),
            config.data_scrambling_identity,
            config.rnti,
        )
    return sequence


def _reconstruct_pusch_ulsch_llrs(
    uci_route: PuschUciRoute,
    full_descrambled_llrs: torch.Tensor,
    descrambled_llrs: torch.Tensor,
    *,
    axis: int = 0,
) -> torch.Tensor:
    """Reconstruct SCH LLRs along the explicit scalar or batched sequence axis."""
    if uci_route.sch_length >= 0:
        shape = list(full_descrambled_llrs.shape)
        shape[axis] = uci_route.sch_length
        descrambled_llrs = full_descrambled_llrs.new_zeros(shape)
        if uci_route.sch_source_indices.numel():
            shape[axis] = 1
            padded = torch.cat(
                (full_descrambled_llrs, full_descrambled_llrs.new_zeros(shape)),
                dim=axis,
            )
            descrambled_llrs.index_copy_(
                axis,
                uci_route.sch_destination_indices,
                padded.index_select(axis, uci_route.sch_source_indices),
            )
    else:
        descrambled_llrs = descrambled_llrs.index_select(axis, uci_route.ulsch_indices)
        if uci_route.ulsch_puncture_indices.numel():
            descrambled_llrs.index_fill_(axis, uci_route.ulsch_puncture_indices, 0.0)
    return descrambled_llrs


def _resolve_pusch_csi2_route(
    config: PuschCaseConfig,
    effective_csi2_bits_override: int | None,
    decoded_csi1: torch.Tensor,
    descrambled_llrs: torch.Tensor,
    uci_route: PuschUciRoute,
) -> tuple[int, PuschUciRoute]:
    """Resolve CSI part-two length and rebuild its route when it differs from the configured length."""
    effective_csi2_bits = (
        receiver_csi2_bit_length(config, decoded_csi1)
        if effective_csi2_bits_override is None
        else int(effective_csi2_bits_override)
    )
    if effective_csi2_bits != config.csi_part2_bit_length:
        uci_route = prepare_uci_route(
            replace(config, csi_part2_bit_length=effective_csi2_bits),
            device=descrambled_llrs.device,
        )
        assert uci_route is not None
    return (effective_csi2_bits, uci_route)


def _decode_pusch_transport(
    config: PuschCaseConfig,
    data_present: bool,
    descrambled_llrs: torch.Tensor,
    uci_route: PuschUciRoute | None,
    harq_llr_buffer: torch.Tensor | None,
    ldpc_decoder: LdpcDecoderState | None,
    receive_grid: torch.Tensor,
    fast_decoder: bool,
    output_boundary: Literal["cb", "tb"],
) -> _PuschTransportDecodeResult:
    """Decode present SCH data to the selected code-block or transport-block boundary, or retain empty UCI-only outputs."""
    coding = config.coding
    if data_present:
        (derated, parity_nodes, derate_indices, derate_sizes) = derate_match(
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
            output_length=coding.rate_matched_bits
            if uci_route is None
            else uci_route.ulsch_rate_matched_bits,
        )
        (derated, decoder_llrs) = prepare_harq_decoder_llrs(derated, harq_llr_buffer)
        decoder = ldpc_decoder or prepare_ldpc_decoder(
            base_graph=coding.base_graph,
            lifting_set_index=coding.lifting_set_index,
            lifting_size=coding.lifting_size,
            parity_nodes=parity_nodes,
            device=receive_grid.device,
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
        if output_boundary == "tb":
            block_data_bits = coding.code_block_payload_size - (
                24 if coding.code_blocks > 1 else 0
            )
            transport_with_crc = (
                code_blocks[:block_data_bits].transpose(0, 1).reshape(-1)
            )
            transport_block = transport_with_crc[: coding.transport_block_size]
            from aerial_lls.fec.crc import add_crc

            (expected_with_crc, _) = add_crc(transport_block, coding.transport_crc)
            transport_error = torch.any(
                expected_with_crc != transport_with_crc[: expected_with_crc.numel()]
            ).to(torch.uint8)
        else:
            transport_with_crc = torch.empty(
                0, dtype=torch.uint8, device=receive_grid.device
            )
            transport_block = torch.empty(
                0, dtype=torch.uint8, device=receive_grid.device
            )
            transport_error = torch.zeros(
                (), dtype=torch.uint8, device=receive_grid.device
            )
    else:
        # LLS retains the dynamically grown residual SCH vector for CSI-only PUSCH.
        # The prepared ordered-overwrite route has already populated that workspace.
        if uci_route is None:
            raise AssertionError("CSI-only PUSCH requires a prepared UCI route")
        if uci_route.sch_length < 0:
            raise AssertionError("CSI-only PUSCH requires an SCH workspace route")
        derated = torch.empty(
            (0, 0), dtype=descrambled_llrs.dtype, device=receive_grid.device
        )
        decoder_llrs = derated
        derate_indices = torch.empty(
            (0, 0), dtype=torch.int64, device=receive_grid.device
        )
        derate_sizes = torch.empty(
            (0, 0), dtype=torch.int64, device=receive_grid.device
        )
        code_blocks = torch.empty((0, 0), dtype=torch.uint8, device=receive_grid.device)
        iterations = torch.zeros(
            (coding.code_blocks, 1), dtype=torch.float64, device=receive_grid.device
        )
        transport_block = torch.empty(0, dtype=torch.uint8, device=receive_grid.device)
        transport_with_crc = torch.empty(
            0, dtype=torch.uint8, device=receive_grid.device
        )
        transport_error = torch.zeros((), dtype=torch.uint8, device=receive_grid.device)
    return _PuschTransportDecodeResult(
        derate_matched_llrs=derated,
        decoder_llrs=decoder_llrs,
        derate_indices=derate_indices,
        derate_sizes=derate_sizes,
        decoded_code_blocks=code_blocks,
        ldpc_iterations=iterations,
        decoded_transport_block=transport_block,
        decoded_transport_with_crc=transport_with_crc,
        transport_block_error=transport_error,
    )


def _fill_pusch_single_bit_uci_signs(
    qm: int,
    gold: torch.Tensor,
    raw: torch.Tensor,
    signs: torch.Tensor,
    config: PuschCaseConfig,
) -> None:
    """Fill both meaningful QAM lane signs from each layer's first scrambling bit."""
    for layer in range(config.allocation.layers):
        first = layer * qm
        sign = 1 - 2 * gold[:, first].to(raw.dtype)
        signs[:, first] = sign
        signs[:, first + 1] = sign


def _undo_pusch_transform_precoding(
    config: PuschCaseConfig, receive_grid: torch.Tensor, demapper_symbols: torch.Tensor
) -> None:
    """Undo transmit DFT spreading within the allocation after retaining its equalized DFT trace."""
    if config.transform_precoding:
        first = 12 * (config.allocation.start_prb_one_based - 1)
        count = 12 * config.allocation.rb_size
        frequency = torch.arange(first, first + count, device=receive_grid.device)
        demapper_symbols[frequency] = count**0.5 * torch.fft.ifft(
            demapper_symbols[frequency], dim=0
        )


def receive_pusch(
    config: PuschCaseConfig,
    raw_receive_grid: torch.Tensor,
    dmrs_sequence: torch.Tensor,
    channel_estimators: tuple[PuschChannelEstimator, ...],
    *,
    harq_llr_buffer: torch.Tensor | None = None,
    uci_route: PuschUciRoute | None = None,
    ldpc_decoder: LdpcDecoderState | None = None,
    fast_decoder: bool = False,
    input_projected: bool = False,
    effective_csi2_bits_override: int | None = None,
    harq_polar_decoder: PreparedUciPolarDecoderState | None = None,
    csi1_polar_decoder: PreparedUciPolarDecoderState | None = None,
    csi2_polar_decoder: PreparedUciPolarDecoderState | None = None,
    output_boundary: Literal["cb", "tb"] = "tb",
) -> PuschRxResult:
    """Detect a migrated single-UE PUSCH case fully on the active GPU."""
    if output_boundary not in ("cb", "tb"):
        raise ValueError("PUSCH output boundary must be 'cb' or 'tb'")
    positions = len(channel_estimators)
    if not positions or positions > config.dmrs.additional_position + 1:
        raise ValueError(
            "one prepared estimator is required per effective DMRS position"
        )
    projected_grid = (
        raw_receive_grid
        if input_projected
        else _project_receive_grid(config, raw_receive_grid)
    )
    receive_grid = _detector_receive_grid(config, projected_grid)
    (initial, early_noise, estimates, equalizer) = _estimate_and_equalize_pusch(
        dmrs_sequence=dmrs_sequence,
        config=config,
        channel_estimators=channel_estimators,
        positions=positions,
        receive_grid=receive_grid,
        fast_decoder=fast_decoder,
    )
    demapper_symbols = equalizer.symbols
    dft_symbols = demapper_symbols.clone()
    _undo_pusch_transform_precoding(config, receive_grid, demapper_symbols)
    soft_demapper = soft_demap_pusch(config, demapper_symbols, equalizer.residual_error)
    equalized = demapper_symbols.permute(1, 0, 2).reshape(-1)
    scrambled_llrs = soft_demapper.sequence
    data_present = bool(int(config.pdu_bitmap) & 1)
    sequence = _derive_pusch_descrambling_sequence(
        config=config,
        data_present=data_present,
        receive_grid=receive_grid,
        scrambled_llrs=scrambled_llrs,
    )
    descrambled_llrs = scrambled_llrs * (
        1 - 2 * sequence.reshape(-1).to(scrambled_llrs.dtype)
    )
    full_descrambled_llrs = descrambled_llrs
    harq_llrs = torch.empty(
        0, dtype=descrambled_llrs.dtype, device=descrambled_llrs.device
    )
    csi1_llrs = torch.empty(
        0, dtype=descrambled_llrs.dtype, device=descrambled_llrs.device
    )
    csi2_llrs = torch.empty(
        0, dtype=descrambled_llrs.dtype, device=descrambled_llrs.device
    )
    decoded_harq = torch.empty(0, dtype=torch.uint8, device=descrambled_llrs.device)
    decoded_csi1 = torch.empty(0, dtype=torch.uint8, device=descrambled_llrs.device)
    decoded_csi2 = torch.empty(0, dtype=torch.uint8, device=descrambled_llrs.device)
    harq_confidence = torch.ones(
        (), dtype=descrambled_llrs.dtype, device=descrambled_llrs.device
    )
    csi1_confidence = harq_confidence.clone()
    csi2_confidence = harq_confidence.clone()
    effective_csi2_bits = int(config.csi_part2_bit_length)
    if uci_route is not None:
        effective_harq_bits = effective_harq_ack_bit_length(config)

        def gather_uci_llrs(indices: torch.Tensor, payload_length: int) -> torch.Tensor:
            if payload_length != 1 or config.coding.modulation_order == 1:
                return descrambled_llrs[indices]
            # LLS's one-bit simplex demux applies the first scrambling bit
            # in each layer to both meaningful QAM lanes. Placeholder lanes
            # above lane one remain unscrambled.
            qm = config.coding.modulation_order
            lanes = config.allocation.layers * qm
            raw = scrambled_llrs[indices].reshape(-1, lanes)
            gold = sequence.reshape(-1)[indices].reshape(-1, lanes)
            signs = torch.ones_like(raw)
            _fill_pusch_single_bit_uci_signs(
                qm=qm, gold=gold, raw=raw, signs=signs, config=config
            )
            return (raw * signs).reshape(-1)

        harq_llrs = gather_uci_llrs(uci_route.harq_indices, effective_harq_bits)
        csi1_llrs = gather_uci_llrs(uci_route.csi1_indices, config.csi_part1_bit_length)
        if effective_harq_bits:
            (decoded_harq, harq_confidence) = decode_uci(
                harq_llrs,
                effective_harq_bits,
                config.coding.modulation_order,
                list_length=config.receiver.uci_list_length,
                prepared_polar=harq_polar_decoder,
            )
        if config.csi_part1_bit_length:
            (decoded_csi1, csi1_confidence) = decode_uci(
                csi1_llrs,
                config.csi_part1_bit_length,
                config.coding.modulation_order,
                list_length=config.receiver.uci_list_length,
                prepared_polar=csi1_polar_decoder,
            )
        (effective_csi2_bits, uci_route) = _resolve_pusch_csi2_route(
            config=config,
            effective_csi2_bits_override=effective_csi2_bits_override,
            decoded_csi1=decoded_csi1,
            descrambled_llrs=descrambled_llrs,
            uci_route=uci_route,
        )
        csi2_llrs = gather_uci_llrs(uci_route.csi2_indices, effective_csi2_bits)
        if uci_route.csi2_puncture_indices.numel():
            csi2_llrs = csi2_llrs.clone()
            csi2_llrs.index_fill_(0, uci_route.csi2_puncture_indices, 0.0)
        if effective_csi2_bits:
            (decoded_csi2, csi2_confidence) = decode_uci(
                csi2_llrs,
                effective_csi2_bits,
                config.coding.modulation_order,
                list_length=config.receiver.uci_list_length,
                prepared_polar=csi2_polar_decoder,
            )
        if config.force_receive_zero:
            decoded_harq = torch.zeros_like(decoded_harq)
            decoded_csi1 = torch.zeros_like(decoded_csi1)
            decoded_csi2 = torch.zeros_like(decoded_csi2)
        descrambled_llrs = _reconstruct_pusch_ulsch_llrs(
            uci_route, full_descrambled_llrs, descrambled_llrs
        )
    transport_decode = _decode_pusch_transport(
        config=config,
        data_present=data_present,
        descrambled_llrs=descrambled_llrs,
        uci_route=uci_route,
        harq_llr_buffer=harq_llr_buffer,
        ldpc_decoder=ldpc_decoder,
        receive_grid=receive_grid,
        fast_decoder=fast_decoder,
        output_boundary=output_boundary,
    )
    trace = MappingProxyType(
        {
            "receive_grid": receive_grid,
            "channel_ls_estimate": torch.stack(
                [value.ls_estimate for value in estimates], dim=-1
            ),
            "channel_estimate": torch.stack(
                [value.estimate for value in estimates], dim=-1
            ),
            "channel_early_estimate": initial[0].estimate,
            "early_noise_variance": early_noise,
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
            "equalized_dft_symbols": dft_symbols,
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
            "derate_matched_llrs": transport_decode.derate_matched_llrs,
            "decoder_llrs": transport_decode.decoder_llrs,
            "derate_indices": transport_decode.derate_indices,
            "derate_sizes": transport_decode.derate_sizes,
            "decoded_code_blocks": transport_decode.decoded_code_blocks,
            "decoded_transport_with_crc": transport_decode.decoded_transport_with_crc,
            "ldpc_iterations": transport_decode.ldpc_iterations,
            "decoded_transport_block": transport_decode.decoded_transport_block,
            "transport_block_error": transport_decode.transport_block_error,
        }
    )
    return PuschRxResult(
        receive_grid=receive_grid,
        equalized_symbols=equalized,
        decoded_transport_block=transport_decode.decoded_transport_block,
        transport_block_error=transport_decode.transport_block_error,
        channel_estimate=estimates[0],
        equalizer=equalizer,
        soft_demapper=soft_demapper,
        trace=trace,
        effective_csi_part2_bit_length=effective_csi2_bits,
    )

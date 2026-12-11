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

"""Repeated-slot PUSCH performance receiver translated from LLS."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from aerial_lls.channel import bfp_roundtrip, complex_fp16nv
from aerial_lls.common import scramble
from aerial_lls.fec.crc import add_crc, add_crc_batch
from aerial_lls.fec.ldpc import (
    LdpcDecoderState,
    decode_ldpc,
    derate_match,
    prepare_ldpc_decoder,
)
from aerial_lls.fec.uci.polar_decoder import PreparedUciPolarDecoderState
from aerial_lls.runtime import RuntimeTelemetry

from ._performance_decode_result import _PuschPerformanceDecodeResult
from .channel_estimator import PuschChannelEstimate, PuschChannelEstimator
from .config import PuschCaseConfig
from .demapper import soft_demap_pusch
from .equalizer import _shrink_covariance, equalize_pusch_mmse, run_equalizer_pusch
from .receiver import (
    _ldpc_iteration_limit,
    _reconstruct_pusch_ulsch_llrs,
    prepare_harq_decoder_llrs,
)
from .uci import PuschUciRoute, decode_uci, decode_uci_batch


@dataclass(frozen=True, slots=True)
class PuschPerformanceRxResult:
    receive_grid: torch.Tensor
    channel_estimates: tuple[PuschChannelEstimate, ...]
    covariance: torch.Tensor
    equalizer_weights: tuple[torch.Tensor, ...]
    residual_errors: torch.Tensor
    equalized_symbols: torch.Tensor
    scrambled_llrs: torch.Tensor
    derate_matched_llrs: torch.Tensor
    decoded_transport_block: torch.Tensor
    transport_block_error: torch.Tensor
    code_block_errors: torch.Tensor
    cfo_angle: torch.Tensor
    cfo_hz: torch.Tensor
    timing_offset: torch.Tensor
    timing_microseconds: torch.Tensor
    noise_variance: torch.Tensor
    sinr_db: torch.Tensor
    post_eq_sinr_db: torch.Tensor
    genie_sinr_db: torch.Tensor | None
    genie_post_eq_sinr_db: torch.Tensor | None
    dmrs_evm_signal_energy: torch.Tensor | None
    dmrs_evm_error_energy: torch.Tensor | None
    data_evm_signal_energy: torch.Tensor | None
    data_evm_error_energy: torch.Tensor | None
    channel_estimation_error_power: torch.Tensor | None
    channel_estimation_reference_power: torch.Tensor | None
    channel_estimation_nmse_db: torch.Tensor | None
    csi1_bit_errors: torch.Tensor
    csi2_bit_errors: torch.Tensor


@dataclass(frozen=True, slots=True)
class PuschPerformanceFrontendResult:
    """Fixed-shape PUSCH receive frontend output before UCI/LDPC decoding."""

    receive_grid: torch.Tensor
    channel_estimates: tuple[PuschChannelEstimate, ...]
    covariance: torch.Tensor
    equalizer_weights: tuple[torch.Tensor, ...]
    residual_errors: torch.Tensor
    equalized_symbols: torch.Tensor
    scrambled_llrs: torch.Tensor
    cfo_angle: torch.Tensor
    cfo_hz: torch.Tensor
    timing_offset: torch.Tensor
    timing_microseconds: torch.Tensor
    noise_variance: torch.Tensor
    sinr_db: torch.Tensor
    post_eq_sinr_db: torch.Tensor
    genie_sinr_db: torch.Tensor | None
    genie_post_eq_sinr_db: torch.Tensor | None
    dmrs_evm_signal_energy: torch.Tensor | None
    dmrs_evm_error_energy: torch.Tensor | None
    data_evm_signal_energy: torch.Tensor | None
    data_evm_error_energy: torch.Tensor | None
    channel_estimation_error_power: torch.Tensor | None
    channel_estimation_reference_power: torch.Tensor | None
    channel_estimation_nmse_db: torch.Tensor | None


@dataclass(frozen=True, slots=True)
class PuschPerformanceDecodeInput:
    """Small per-opportunity state retained until a batched decoder replay."""

    descrambled_llrs: torch.Tensor
    csi1_payload: torch.Tensor
    csi2_payload: torch.Tensor


def _single_dmrs_config(config: PuschCaseConfig, symbol: int) -> PuschCaseConfig:
    return replace(config, dmrs=replace(config.dmrs, symbols=(int(symbol),)))


def prepare_performance_channel_estimators(
    config: PuschCaseConfig,
    *,
    device: torch.device | str,
    complex_dtype: torch.dtype,
    fast: bool = False,
) -> tuple[PuschChannelEstimator, ...]:
    """Prepare slot-invariant estimator coefficients outside the hot loop."""

    if config.receiver.channel_estimator == 4:
        length = config.dmrs.max_length
        return tuple(
            PuschChannelEstimator(
                replace(
                    config,
                    dmrs=replace(
                        config.dmrs, symbols=config.dmrs.symbols[start : start + length]
                    ),
                ),
                device=device,
                complex_dtype=complex_dtype,
                fast=fast,
            )
            for start in range(0, len(config.dmrs.symbols), length)
        )
    return tuple(
        PuschChannelEstimator(
            _single_dmrs_config(config, symbol),
            device=device,
            complex_dtype=complex_dtype,
            fast=fast,
        )
        for symbol in config.dmrs.symbols
    )


def _estimate_channels(
    config: PuschCaseConfig,
    receive_grid: torch.Tensor,
    dmrs_sequence: torch.Tensor,
    estimators: tuple[PuschChannelEstimator, ...] | None = None,
) -> tuple[PuschChannelEstimate, ...]:
    expected_references = 6 * config.allocation.rb_size
    references = dmrs_sequence
    if references.shape[0] != expected_references:
        first_reference = 6 * (config.allocation.start_prb_one_based - 1)
        references = references[first_reference : first_reference + expected_references]
    if estimators is None:
        estimators = prepare_performance_channel_estimators(
            config,
            device=receive_grid.device,
            complex_dtype=receive_grid.dtype,
        )
    length = config.dmrs.max_length if config.receiver.channel_estimator == 4 else 1
    if len(estimators) != len(config.dmrs.symbols) // length:
        raise ValueError("prepared estimator count does not match DMRS positions")
    preliminary = tuple(
        estimator.run(
            receive_grid, references[:, index * length : (index + 1) * length]
        )
        for index, estimator in enumerate(estimators)
    )
    if config.receiver.channel_estimator in (2, 4):
        return preliminary
    shared_r0 = torch.stack([result.r0[0] for result in preliminary]).mean()
    shared_r1 = torch.stack([result.r1[0] for result in preliminary]).mean()
    return tuple(
        estimator.run(
            receive_grid,
            references[:, index : index + 1],
            shared_moments=(shared_r0, shared_r1),
        )
        for index, estimator in enumerate(estimators)
    )


def _tracking(
    config: PuschCaseConfig,
    estimates: tuple[PuschChannelEstimate, ...],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    first = 12 * (config.allocation.start_prb_one_based - 1)
    frequency = torch.arange(
        first,
        first + 12 * config.allocation.rb_size,
        dtype=torch.int64,
        device=estimates[0].estimate.device,
    )
    symbol_stride = (
        config.dmrs.max_length if config.receiver.channel_estimator == 4 else 1
    )
    distance = config.dmrs.symbols[symbol_stride] - config.dmrs.symbols[0]
    accumulated = torch.sum(
        estimates[1].estimate[:, :, frequency]
        * torch.conj(estimates[0].estimate[:, :, frequency]),
        dim=(0, 2),
    )
    cfo_angle = torch.angle(accumulated) / (2 * torch.pi * distance)
    # LLS estimates per layer and then applies the single-UE layer slice:
    # every layer receives the mean CFO for that UE.
    cfo_angle = cfo_angle.mean().repeat(config.allocation.layers)
    spacing = 15e3 * 2**config.carrier.numerology
    # LLS reports CFO through the normal-CP useful-symbol conversion used
    # by cuPHY rather than by multiplying the normalized angle by delta_f.
    cfo_hz = cfo_angle * (spacing / 15e3) / 71.35e-6

    # Eleven adjacent pairs belong to each PRB.  Express this fixed geometry
    # without boolean compaction, whose data-dependent output-size primitive
    # is unsupported during CUDA graph capture.
    adjacent = frequency.reshape(config.allocation.rb_size, 12)[:, :11].reshape(-1)
    timing_positions = []
    for estimate in estimates:
        product = estimate.estimate[:, :, adjacent + 1] * torch.conj(
            estimate.estimate[:, :, adjacent]
        )
        timing_positions.append(-torch.angle(product.sum(dim=(0, 2))) / (2 * torch.pi))
    timing = torch.stack(timing_positions).mean(dim=0, keepdim=True).repeat(2, 1)
    timing = timing.mean(dim=1, keepdim=True).repeat(1, config.allocation.layers)
    timing_microseconds = timing / spacing * 1e6
    return cfo_angle, cfo_hz, timing, timing_microseconds


def _correct_cfo_estimates(
    config: PuschCaseConfig,
    estimates: tuple[PuschChannelEstimate, ...],
    cfo_angle: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    corrected = [estimates[0].estimate]
    symbol_stride = (
        config.dmrs.max_length if config.receiver.channel_estimator == 4 else 1
    )
    for index in range(1, len(estimates)):
        distance = config.dmrs.symbols[index * symbol_stride] - config.dmrs.symbols[0]
        rotation = torch.exp(
            -1j * 2 * torch.pi * cfo_angle.reshape(1, -1, 1) * distance
        )
        corrected.append(estimates[index].estimate * rotation)
    return tuple(corrected)


def _estimate_covariance(
    config: PuschCaseConfig,
    receive_grid: torch.Tensor,
    dmrs_sequence: torch.Tensor,
    estimates: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    dtype = receive_grid.dtype
    values = receive_grid.to(dtype)
    n_prb = config.allocation.rb_size
    n_rx = config.channel.output_antennas
    first = 12 * (config.allocation.start_prb_one_based - 1)
    frequency = torch.arange(
        first, first + 12 * n_prb, dtype=torch.int64, device=values.device
    )
    identity = torch.eye(n_rx, dtype=dtype, device=values.device)
    references = dmrs_sequence
    expected_references = 6 * n_prb
    if references.shape[0] != expected_references:
        first_reference = 6 * (config.allocation.start_prb_one_based - 1)
        references = references[first_reference : first_reference + expected_references]
    focc_table = (0, 1, 0, 1, 0, 1, 0, 1)
    tocc_table = (0, 0, 0, 0, 1, 1, 1, 1)
    grid_table = (0, 0, 1, 1, 0, 0, 1, 1)
    layer_references: list[torch.Tensor] = []
    for port in config.dmrs.port_indices:
        values_for_port = references
        if not config.transform_precoding and focc_table[port - 1]:
            focc = torch.ones_like(values_for_port)
            focc[1::2] = -1
            values_for_port = values_for_port * focc
        if not config.transform_precoding and tocc_table[port - 1]:
            tocc = torch.ones_like(values_for_port)
            tocc[:, 1::2] = -1
            values_for_port = values_for_port * tocc
        reference = torch.zeros(
            (12 * n_prb, len(config.dmrs.symbols)),
            dtype=dtype,
            device=values.device,
        )
        reference[grid_table[port - 1] :: 2] = values_for_port
        contribution = reference * config.dmrs.energy**0.5
        # The LS estimate already contains the transmit power normalization.
        # LLS therefore denormalizes its reconstructed DMRS grid by
        # sqrt(nLayers) before multiplying by H_est; the two factors cancel.
        layer_references.append(contribution)
    pages_by_position = []
    noise_by_position = []
    for position, symbol in enumerate(config.dmrs.symbols):
        residual = values[frequency, symbol - 1, :].clone()
        for layer, reference in enumerate(layer_references):
            estimate_index = (
                position // config.dmrs.max_length
                if config.receiver.channel_estimator == 4
                else position
            )
            response = estimates[estimate_index][:, layer, frequency].transpose(0, 1)
            residual -= reference[:, position, None] * response
        selected = residual.reshape(n_prb, 12, n_rx)
        if config.dmrs.cdm_groups_without_data == 1:
            selected = selected[:, ::2]
        pages = 1e-10 * identity[None].repeat(n_prb, 1, 1)
        for sample in range(selected.shape[1]):
            vector = selected[:, sample]
            pages += vector[:, :, None] * torch.conj(vector[:, None, :])
        pages = pages / selected.shape[1] + 1e-8 * identity[None]
        pages_by_position.append(pages)
        noise_by_position.append(
            torch.real(torch.diagonal(pages, dim1=1, dim2=2)).abs().sum(1) / n_rx
        )
    averaged = torch.stack(pages_by_position).mean(dim=0)
    covariance_pages = _shrink_covariance(averaged, 24)
    covariance = covariance_pages.permute(1, 2, 0).unsqueeze(-1)
    noise_per_dmrs = torch.stack(noise_by_position).mean(dim=1).reshape(-1, 1)
    noise = noise_per_dmrs.mean().repeat(len(estimates)).reshape(-1, 1)
    return covariance, noise


def _genie_noise_covariance(
    config: PuschCaseConfig,
    receive_grid: torch.Tensor,
    clean_receive_grid: torch.Tensor,
) -> torch.Tensor:
    """Build MATLAB's ``genie_interfNoise_based`` covariance estimate."""

    n_prb = config.allocation.rb_size
    n_rx = config.channel.output_antennas
    first = 12 * (config.allocation.start_prb_one_based - 1)
    frequency = torch.arange(
        first,
        first + 12 * n_prb,
        dtype=torch.int64,
        device=receive_grid.device,
    )
    allocated_residual = (receive_grid - clean_receive_grid).index_select(0, frequency)
    # Avoid constructing a CPU index tensor during CUDA graph capture.
    residual = torch.stack(
        tuple(allocated_residual[:, symbol - 1, :] for symbol in config.dmrs.symbols),
        dim=1,
    )
    residual = residual.reshape(n_prb, 12, len(config.dmrs.symbols), n_rx)
    if config.dmrs.cdm_groups_without_data == 1:
        residual = residual[:, ::2]
    samples = residual.reshape(n_prb, -1, n_rx)
    identity = torch.eye(n_rx, dtype=receive_grid.dtype, device=receive_grid.device)
    covariance = (
        torch.einsum("psa,psb->pab", samples, torch.conj(samples))
        + 1e-10 * identity[None]
    ) / samples.shape[1]
    return covariance.permute(1, 2, 0).unsqueeze(-1)


def _genie_sinr_measurements(
    config: PuschCaseConfig,
    genie_dmrs: tuple[torch.Tensor, ...],
    covariance: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Calculate MATLAB-equivalent genie pre- and post-equalizer SINR."""

    first = 12 * (config.allocation.start_prb_one_based - 1)
    frequency = torch.arange(
        first,
        first + 12 * config.allocation.rb_size,
        dtype=torch.int64,
        device=covariance.device,
    )
    genie_rsrp = torch.stack(
        [
            torch.sum(torch.abs(value.index_select(2, frequency)) ** 2)
            / (config.allocation.rb_size * 12 * config.channel.output_antennas)
            for value in genie_dmrs
        ]
    ).mean()
    covariance_pages = covariance[:, :, :, 0].permute(2, 0, 1)
    genie_noise = torch.real(torch.diagonal(covariance_pages, dim1=1, dim2=2)).mean()
    genie_sinr_db = (
        10 * torch.log10(genie_rsrp) - 10 * torch.log10(genie_noise)
    ).reshape(1)

    covariance_per_re = covariance_pages.repeat_interleave(12, dim=0)
    inverse_covariance, _info = torch.linalg.inv_ex(
        covariance_per_re, check_errors=False
    )
    identity = torch.eye(
        config.allocation.layers,
        dtype=covariance.dtype,
        device=covariance.device,
    )[None]
    post_errors = []
    for value in genie_dmrs:
        channel = value.index_select(2, frequency).permute(2, 0, 1)
        gram = (
            torch.bmm(
                channel.conj().transpose(1, 2),
                torch.bmm(inverse_covariance, channel),
            )
            + identity
        )
        error_covariance, _info = torch.linalg.inv_ex(gram, check_errors=False)
        post_errors.append(torch.real(torch.diagonal(error_covariance, dim1=1, dim2=2)))
    post_error = torch.stack(post_errors)
    genie_post_eq_sinr_db = 10 * torch.log10(torch.mean(1 / post_error - 1)).reshape(1)
    return (
        genie_sinr_db.to(torch.float32),
        genie_post_eq_sinr_db.to(torch.float32),
    )


def _expand_pusch_dmrs_cfo_per_symbol(
    config: PuschCaseConfig, cfo_angle: torch.Tensor, dmrs_symbols: tuple[int, ...]
) -> torch.Tensor:
    """Expand DMRS CFO estimates over the existing per-symbol correction intervals."""
    cfo_per_symbol = cfo_angle[-1].reshape(1, -1).repeat(14, 1)
    if (
        config.receiver.instant_equalizer_cfo_correction_enabled
        and cfo_angle.shape[0] > 1
    ):
        start_symbol = 1
        for position in range(1, cfo_angle.shape[0] + 1):
            end_symbol = dmrs_symbols[
                min((position + 1) * config.dmrs.max_length - 1, len(dmrs_symbols) - 1)
            ]
            cfo_per_symbol[start_symbol - 1 : end_symbol] = cfo_angle[position - 1]
            start_symbol = end_symbol + 1
    return cfo_per_symbol


def _dmrs_post_eq_evm_energies(
    config: PuschCaseConfig,
    receive_grid: torch.Tensor,
    dmrs_sequence: torch.Tensor,
    weights: tuple[torch.Tensor, ...],
    cfo_angle: torch.Tensor,
    timing_offset: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return aggregate reference/error energy on occupied PUSCH DMRS REs."""

    n_prb = config.allocation.rb_size
    n_layers = config.allocation.layers
    dmrs_symbols = config.dmrs.symbols
    references = dmrs_sequence
    expected_references = 6 * n_prb
    if references.shape[0] != expected_references:
        first_reference = 6 * (config.allocation.start_prb_one_based - 1)
        references = references[first_reference : first_reference + expected_references]
    if references.shape[0] != expected_references:
        raise ValueError("DMRS sequence does not cover the allocated PRBs")

    dtype = receive_grid.dtype
    device = receive_grid.device
    allocation_start = 12 * (config.allocation.start_prb_one_based - 1)
    allocation = torch.arange(
        allocation_start,
        allocation_start + 12 * n_prb,
        dtype=torch.int64,
        device=device,
    )
    reference_grid = torch.zeros(
        (12 * n_prb, len(dmrs_symbols), n_layers),
        dtype=dtype,
        device=device,
    )
    focc_table = (0, 1, 0, 1, 0, 1, 0, 1)
    tocc_table = (0, 0, 0, 0, 1, 1, 1, 1)
    grid_table = (0, 0, 1, 1, 0, 0, 1, 1)
    amplitude = config.dmrs.energy**0.5
    # Layer-power normalization is already embedded in the LS channel
    # estimate. The MMSE equalizer therefore reconstructs the original,
    # unscaled layer symbol, which is the EVM reference at this boundary.
    for layer, port_one_based in enumerate(config.dmrs.port_indices):
        port = port_one_based - 1
        local = references
        if not config.transform_precoding and focc_table[port]:
            signs = torch.ones_like(local)
            signs[1::2] = -1
            local = local * signs
        if not config.transform_precoding and tocc_table[port]:
            signs = torch.ones_like(local)
            signs[:, 1::2] = -1
            local = local * signs
        reference_grid[grid_table[port] :: 2, :, layer] = amplitude * local

    signal_energy = torch.zeros((), dtype=receive_grid.real.dtype, device=device)
    error_energy = torch.zeros_like(signal_energy)
    full_frequency = torch.arange(
        -config.carrier.subcarriers / 2 + 1,
        config.carrier.subcarriers / 2 + 1,
        dtype=receive_grid.real.dtype,
        device=device,
    )
    timing_rotation = (
        torch.exp(-2j * torch.pi * timing_offset[0, :, None] * full_frequency[None, :])
        .transpose(0, 1)
        .index_select(0, allocation)
    )

    cfo_per_symbol = _expand_pusch_dmrs_cfo_per_symbol(config, cfo_angle, dmrs_symbols)

    for symbol_position, symbol in enumerate(dmrs_symbols):
        weight_position = (
            0
            if len(weights) == 1
            else min(symbol_position // config.dmrs.max_length, len(weights) - 1)
        )
        weight = weights[weight_position].index_select(2, allocation)
        # The accepted cuPHY receive grid may retain its complex64 boundary
        # representation while an fp64 performance run forms complex128
        # equalizer weights. ``einsum`` requires identical input dtypes, so
        # project this diagnostic input to the equalizer dtype.
        received = receive_grid.index_select(0, allocation)[:, symbol - 1, :].to(
            dtype=weight.dtype
        )
        estimate = torch.einsum("fla,fa->fl", weight.permute(2, 0, 1), received)
        if config.receiver.cfo_correction_enabled and cfo_angle.shape[0] > 0:
            estimate = (
                estimate
                * torch.exp(
                    -2j
                    * torch.pi
                    * cfo_per_symbol[symbol - 1]
                    * (symbol - dmrs_symbols[0])
                )[None, :]
            )
        if config.receiver.timing_correction_enabled:
            estimate = estimate * timing_rotation
        reference = reference_grid[:, symbol_position, :]
        occupied = torch.abs(reference) > 0
        signal_energy = (
            signal_energy
            + torch.sum(torch.where(occupied, torch.abs(reference) ** 2, 0.0)).real
        )
        error_energy = (
            error_energy
            + torch.sum(
                torch.where(
                    occupied,
                    torch.abs(estimate - reference) ** 2,
                    0.0,
                )
            ).real
        )
    return signal_energy, error_energy


def _data_post_eq_evm_energies(
    config: PuschCaseConfig,
    equalized_symbols: torch.Tensor,
    reference_symbols: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return aggregate reference/error energy on occupied PUSCH data REs."""

    values = equalized_symbols
    first = 12 * (config.allocation.start_prb_one_based - 1)
    count = 12 * config.allocation.rb_size
    frequency = torch.arange(
        first,
        first + count,
        dtype=torch.int64,
        device=values.device,
    )
    if config.transform_precoding:
        values = values.clone()
        values[frequency] = count**0.5 * torch.fft.ifft(values[frequency], dim=0)

    dmrs_symbols = set(config.dmrs.symbols)
    occupied: list[torch.Tensor] = []
    for position, symbol in enumerate(config.receiver_symbols):
        if symbol in dmrs_symbols:
            if config.dmrs.cdm_groups_without_data == 1:
                occupied.append(values[frequency[1::2], position, :])
        else:
            occupied.append(values[frequency, position, :])
    estimates = torch.cat(occupied, dim=0)
    references = reference_symbols.to(dtype=estimates.dtype)
    if estimates.shape != references.shape:
        raise ValueError("equalized data REs do not match transmitted PUSCH symbols")
    signal_energy = torch.sum(torch.abs(references) ** 2).real
    error_energy = torch.sum(torch.abs(estimates - references) ** 2).real
    return signal_energy, error_energy


def _equalize(
    config: PuschCaseConfig,
    receive_grid: torch.Tensor,
    corrected_estimates: tuple[torch.Tensor, ...],
    covariance: torch.Tensor,
    cfo_angle: torch.Tensor,
    genie_all_symbols: torch.Tensor | None = None,
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor, torch.Tensor]:
    if config.receiver.tdi_mode == 2:
        if genie_all_symbols is None:
            raise ValueError("TDI mode 2 requires per-symbol channel estimates")
        weights = []
        residuals = []
        equalized = []
        first_dmrs = config.dmrs.symbols[0]
        for symbol in config.allocation.data_symbols:
            estimate = genie_all_symbols[..., symbol - 1]
            local = _single_dmrs_config(config, symbol)
            weight, residual, _unused = equalize_pusch_mmse(
                config=local,
                receive_grid=receive_grid,
                channel_estimate=estimate,
                covariance=covariance,
            )
            weights.append(weight)
            residuals.append(residual)
            received = receive_grid[:, symbol - 1, :]
            value = torch.einsum("fla,fa->fl", weight.permute(2, 0, 1), received)
            if config.receiver.cfo_correction_enabled:
                rotation = torch.exp(
                    -1j * 2 * torch.pi * cfo_angle * (symbol - first_dmrs)
                )
                value *= rotation.reshape(1, -1)
            equalized.append(value)
        return (
            tuple(weights),
            torch.stack(residuals, dim=-1),
            torch.stack(equalized, dim=1),
        )

    weights = []
    residuals = []
    for symbol, estimate in zip(config.dmrs.symbols, corrected_estimates, strict=True):
        local = _single_dmrs_config(config, symbol)
        weight, residual, _unused = equalize_pusch_mmse(
            config=local,
            receive_grid=receive_grid,
            channel_estimate=estimate,
            covariance=covariance,
        )
        weights.append(weight)
        residuals.append(residual)

    interpolated = []
    first_dmrs, second_dmrs = config.dmrs.symbols
    distance = second_dmrs - first_dmrs
    for symbol in config.allocation.data_symbols:
        interpolated.append(
            ((second_dmrs - symbol) / distance) * weights[0]
            + ((symbol - first_dmrs) / distance) * weights[1]
        )
    weight_grid = torch.stack(interpolated).permute(0, 3, 1, 2)
    symbols = torch.as_tensor(
        config.allocation.data_symbols, dtype=torch.int64, device=receive_grid.device
    )
    received = receive_grid[:, symbols - 1, :].permute(1, 0, 2)
    equalized = torch.einsum("tfla,tfa->tfl", weight_grid, received)
    if config.receiver.cfo_correction_enabled:
        for position, symbol in enumerate(config.allocation.data_symbols):
            rotation = torch.exp(-1j * 2 * torch.pi * cfo_angle * (symbol - first_dmrs))
            equalized[position] *= rotation.reshape(1, -1)
    return tuple(weights), torch.stack(residuals, dim=-1), equalized.permute(1, 0, 2)


def _soft_demap(
    config: PuschCaseConfig,
    equalized: torch.Tensor,
    residuals: torch.Tensor,
) -> torch.Tensor:
    values = equalized.clone()
    if config.transform_precoding:
        first = 12 * (config.allocation.start_prb_one_based - 1)
        count = 12 * config.allocation.rb_size
        frequency = torch.arange(first, first + count, device=equalized.device)
        values[frequency] = count**0.5 * torch.fft.ifft(values[frequency], dim=0)
    return soft_demap_pusch(config, values, residuals).sequence


def _count_pusch_performance_csi2_bit_errors(
    config: PuschCaseConfig,
    csi2_payload: torch.Tensor | None,
    descrambled: torch.Tensor,
    uci_route: PuschUciRoute,
    csi2_polar_decoder: PreparedUciPolarDecoderState | None,
) -> torch.Tensor:
    """Decode routed CSI-part-2 LLRs and count payload bit errors."""
    if csi2_payload is None:
        raise ValueError("CSI-Part-2 payload is required for performance UCI")
    csi2_llrs = descrambled[uci_route.csi2_indices]
    if uci_route.csi2_puncture_indices.numel():
        csi2_llrs = csi2_llrs.clone()
        csi2_llrs.index_fill_(0, uci_route.csi2_puncture_indices, 0.0)
    (decoded_csi2, _csi2_confidence) = decode_uci(
        csi2_llrs,
        config.csi_part2_bit_length,
        config.coding.modulation_order,
        prepared_polar=csi2_polar_decoder,
    )
    csi2_errors = torch.count_nonzero(decoded_csi2 != csi2_payload.reshape(-1))
    return csi2_errors


def _decode_pusch_performance_result(
    *,
    config: PuschCaseConfig,
    scrambled_llrs: torch.Tensor,
    uci_route: PuschUciRoute | None = None,
    csi1_payload: torch.Tensor | None = None,
    csi2_payload: torch.Tensor | None = None,
    harq_llr_buffer: torch.Tensor | None = None,
    ldpc_decoder: LdpcDecoderState | None = None,
    fast_decoder: bool = False,
    csi1_polar_decoder: PreparedUciPolarDecoderState | None = None,
    csi2_polar_decoder: PreparedUciPolarDecoderState | None = None,
) -> _PuschPerformanceDecodeResult:
    """Keep legacy tuple unpacking at one boundary and borrow its returned storage."""
    (
        transport,
        error,
        code_block_errors,
        csi1_errors,
        csi2_errors,
        derated,
    ) = _decode(
        config=config,
        scrambled_llrs=scrambled_llrs,
        uci_route=uci_route,
        csi1_payload=csi1_payload,
        csi2_payload=csi2_payload,
        harq_llr_buffer=harq_llr_buffer,
        ldpc_decoder=ldpc_decoder,
        fast_decoder=fast_decoder,
        csi1_polar_decoder=csi1_polar_decoder,
        csi2_polar_decoder=csi2_polar_decoder,
    )
    return _PuschPerformanceDecodeResult(
        transport_bits=transport,
        transport_error=error,
        code_block_errors=code_block_errors,
        csi1_bit_errors=csi1_errors,
        csi2_bit_errors=csi2_errors,
        derate_matched_llrs=derated,
    )


def _decode(
    config: PuschCaseConfig,
    scrambled_llrs: torch.Tensor,
    uci_route: PuschUciRoute | None = None,
    csi1_payload: torch.Tensor | None = None,
    csi2_payload: torch.Tensor | None = None,
    harq_llr_buffer: torch.Tensor | None = None,
    ldpc_decoder: LdpcDecoderState | None = None,
    fast_decoder: bool = False,
    csi1_polar_decoder: PreparedUciPolarDecoderState | None = None,
    csi2_polar_decoder: PreparedUciPolarDecoderState | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    sequence, _ = scramble(
        torch.zeros(
            scrambled_llrs.numel(), dtype=torch.uint8, device=scrambled_llrs.device
        ),
        config.data_scrambling_identity,
        config.rnti,
    )
    descrambled = scrambled_llrs * (
        1 - 2 * sequence.reshape(-1).to(scrambled_llrs.dtype)
    )
    csi1_errors = torch.zeros((), dtype=torch.int64, device=scrambled_llrs.device)
    csi2_errors = torch.zeros((), dtype=torch.int64, device=scrambled_llrs.device)
    if uci_route is not None:
        if config.csi_part1_bit_length:
            if csi1_payload is None:
                raise ValueError("CSI-Part-1 payload is required for performance UCI")
            decoded_csi1, _csi1_confidence = decode_uci(
                descrambled[uci_route.csi1_indices],
                config.csi_part1_bit_length,
                config.coding.modulation_order,
                prepared_polar=csi1_polar_decoder,
            )
            csi1_errors = torch.count_nonzero(decoded_csi1 != csi1_payload.reshape(-1))
        if config.csi_part2_bit_length:
            csi2_errors = _count_pusch_performance_csi2_bit_errors(
                config=config,
                csi2_payload=csi2_payload,
                descrambled=descrambled,
                uci_route=uci_route,
                csi2_polar_decoder=csi2_polar_decoder,
            )
        descrambled = _reconstruct_pusch_ulsch_llrs(uci_route, descrambled, descrambled)
    coding = config.coding
    derated, parity_nodes, _indices, _sizes = derate_match(
        descrambled,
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
        device=scrambled_llrs.device,
    )
    if decoder.check_count != parity_nodes:
        raise ValueError("prepared LDPC decoder parity-node count does not match")
    blocks, _iterations = decode_ldpc(
        decoder_llrs,
        decoder,
        maximum_iterations=_ldpc_iteration_limit(config),
        base_graph=coding.base_graph,
        fast=fast_decoder,
    )
    if coding.code_blocks == 1:
        code_block_errors = torch.zeros((), dtype=torch.int64, device=blocks.device)
    else:
        code_block_errors = torch.zeros((), dtype=torch.int64, device=blocks.device)
        for block in range(coding.code_blocks):
            code_block = blocks[: coding.code_block_payload_size, block]
            payload = code_block[:-24]
            expected_block, _crc = add_crc(payload, "24B")
            code_block_errors += torch.any(
                expected_block != code_block[: expected_block.numel()]
            ).to(torch.int64)
    data_bits = coding.code_block_payload_size - (24 if coding.code_blocks > 1 else 0)
    transport_with_crc = blocks[:data_bits].transpose(0, 1).reshape(-1)
    transport = transport_with_crc[: coding.transport_block_size]
    expected, _crc = add_crc(transport, coding.transport_crc)
    error = torch.any(expected != transport_with_crc[: expected.numel()]).to(
        torch.uint8
    )
    if coding.code_blocks == 1:
        code_block_errors = error.to(torch.int64)
    return (
        transport,
        error,
        code_block_errors,
        csi1_errors,
        csi2_errors,
        derated,
    )


def _project_pusch_performance_receive_grids(
    config: PuschCaseConfig,
    raw_receive_grid: torch.Tensor,
    clean_receive_grid: torch.Tensor | None,
    complex_dtype: torch.dtype,
    telemetry: RuntimeTelemetry | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Project noisy and optional clean receive grids across their FP16 boundaries."""
    quantization_timing = (
        None
        if telemetry is None
        else telemetry.begin_device_timing(
            "pusch.quantization_seconds", raw_receive_grid.device
        )
    )
    first_fp16 = complex_fp16nv(raw_receive_grid, config.channel.fp16_algorithm)
    receive_grid = complex_fp16nv(
        bfp_roundtrip(first_fp16), config.channel.fp16_algorithm
    ).to(complex_dtype)
    clean_grid = None
    if clean_receive_grid is not None:
        # MATLAB applies the cuPHY BFP projection only to Xtf. Its
        # Xtf_noNoise reference crosses the final FP16 boundary directly.
        clean_grid = complex_fp16nv(
            clean_receive_grid, config.channel.fp16_algorithm
        ).to(complex_dtype)
    if telemetry is not None:
        telemetry.end_device_timing(quantization_timing)
    return (receive_grid, clean_grid)


def _measure_pusch_performance_channel_estimation_error(
    config: PuschCaseConfig,
    receive_grid: torch.Tensor,
    estimated_values: tuple[torch.Tensor, ...],
    genie_channel_symbols: torch.Tensor | None,
) -> tuple[
    tuple[torch.Tensor, ...] | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Project genie DMRS estimates and measure channel-estimation error power."""
    genie_dmrs: tuple[torch.Tensor, ...] | None = None
    error_power = None
    reference_power = None
    nmse_db = None
    if genie_channel_symbols is not None:
        position_length = (
            config.dmrs.max_length if config.receiver.channel_estimator == 4 else 1
        )
        genie_dmrs = tuple(
            torch.stack(
                [
                    genie_channel_symbols[..., symbol - 1]
                    for symbol in config.dmrs.symbols[start : start + position_length]
                ]
            ).mean(dim=0)
            for start in range(0, len(config.dmrs.symbols), position_length)
        )
        first = 12 * (config.allocation.start_prb_one_based - 1)
        frequency = torch.arange(
            first,
            first + 12 * config.allocation.rb_size,
            dtype=torch.int64,
            device=receive_grid.device,
        )
        error_power = torch.stack(
            [
                torch.sum(
                    torch.abs(
                        estimated.index_select(2, frequency)
                        - genie.index_select(2, frequency)
                    )
                    ** 2
                )
                for (estimated, genie) in zip(estimated_values, genie_dmrs, strict=True)
            ]
        ).sum()
        reference_power = torch.stack(
            [
                torch.sum(torch.abs(genie.index_select(2, frequency)) ** 2)
                for genie in genie_dmrs
            ]
        ).sum()
        nmse_db = 10 * torch.log10(
            error_power
            / reference_power.clamp(min=torch.finfo(receive_grid.real.dtype).tiny)
        )
    return (genie_dmrs, error_power, reference_power, nmse_db)


@dataclass(frozen=True, slots=True)
class _GenieMeasurements:
    """Optional genie SINR and post-equalization reference/error energies."""

    genie_sinr_db: torch.Tensor | None
    genie_post_eq_sinr_db: torch.Tensor | None
    dmrs_evm_signal_energy: torch.Tensor | None
    dmrs_evm_error_energy: torch.Tensor | None
    data_evm_signal_energy: torch.Tensor | None
    data_evm_error_energy: torch.Tensor | None


def _measure_pusch_performance_genie_sinr_and_evm(
    config: PuschCaseConfig,
    genie_dmrs: tuple[torch.Tensor, ...] | None,
    receive_grid: torch.Tensor,
    clean_grid: torch.Tensor | None,
    dmrs_sequence: torch.Tensor,
    weights: tuple[torch.Tensor, ...],
    cfo_angle: torch.Tensor,
    timing: torch.Tensor,
    equalized: torch.Tensor,
    data_reference_symbols: torch.Tensor | None,
) -> _GenieMeasurements:
    """Measure optional genie SINR and reference/error energies for DMRS and data."""
    genie_sinr_db = None
    genie_post_eq_sinr_db = None
    dmrs_evm_signal_energy = None
    dmrs_evm_error_energy = None
    data_evm_signal_energy = None
    data_evm_error_energy = None
    if config.receiver.genie_measurements_enabled and genie_dmrs is not None:
        if clean_grid is None:
            raise ValueError(
                "clean receive grid is required for genie SINR measurements"
            )
        genie_covariance = _genie_noise_covariance(config, receive_grid, clean_grid)
        (genie_sinr_db, genie_post_eq_sinr_db) = _genie_sinr_measurements(
            config, genie_dmrs, genie_covariance
        )
        (dmrs_evm_signal_energy, dmrs_evm_error_energy) = _dmrs_post_eq_evm_energies(
            config=config,
            receive_grid=receive_grid,
            dmrs_sequence=dmrs_sequence,
            weights=weights,
            cfo_angle=cfo_angle,
            timing_offset=timing,
        )
        if data_reference_symbols is not None:
            (data_evm_signal_energy, data_evm_error_energy) = (
                _data_post_eq_evm_energies(config, equalized, data_reference_symbols)
            )
    return _GenieMeasurements(
        genie_sinr_db=genie_sinr_db,
        genie_post_eq_sinr_db=genie_post_eq_sinr_db,
        dmrs_evm_signal_energy=dmrs_evm_signal_energy,
        dmrs_evm_error_energy=dmrs_evm_error_energy,
        data_evm_signal_energy=data_evm_signal_energy,
        data_evm_error_energy=data_evm_error_energy,
    )


def receive_pusch_performance_frontend(
    config: PuschCaseConfig,
    raw_receive_grid: torch.Tensor,
    dmrs_sequence: torch.Tensor,
    data_reference_symbols: torch.Tensor | None = None,
    genie_channel_symbols: torch.Tensor | None = None,
    clean_receive_grid: torch.Tensor | None = None,
    complex_dtype: torch.dtype = torch.complex128,
    channel_estimators: tuple[PuschChannelEstimator, ...] | None = None,
    fast_decoder: bool = False,
    telemetry: RuntimeTelemetry | None = None,
) -> PuschPerformanceFrontendResult:
    """Run fixed-shape estimation, equalization, and soft demapping on CUDA."""

    receive_grid, clean_grid = _project_pusch_performance_receive_grids(
        config=config,
        raw_receive_grid=raw_receive_grid,
        clean_receive_grid=clean_receive_grid,
        complex_dtype=complex_dtype,
        telemetry=telemetry,
    )
    estimation_timing = (
        None
        if telemetry is None
        else telemetry.begin_device_timing(
            "pusch.channel_estimation_seconds", raw_receive_grid.device
        )
    )
    estimates = _estimate_channels(
        config=config,
        receive_grid=receive_grid,
        dmrs_sequence=dmrs_sequence,
        estimators=channel_estimators,
    )
    estimated_values = tuple(estimate.estimate for estimate in estimates)
    genie_dmrs, error_power, reference_power, nmse_db = (
        _measure_pusch_performance_channel_estimation_error(
            config=config,
            receive_grid=receive_grid,
            estimated_values=estimated_values,
            genie_channel_symbols=genie_channel_symbols,
        )
    )
    if telemetry is not None:
        telemetry.end_device_timing(estimation_timing)

    equalizer_timing = (
        None
        if telemetry is None
        else telemetry.begin_device_timing(
            "pusch.equalization_seconds", raw_receive_grid.device
        )
    )
    detector_estimates = (
        genie_dmrs
        if config.receiver.genie_equalizer_enabled and genie_dmrs is not None
        else estimated_values
    )
    tracking_estimates = tuple(
        replace(estimates[index], estimate=value)
        for index, value in enumerate(detector_estimates)
    )
    if config.receiver.tdi_mode in (0, 1):
        equalizer = run_equalizer_pusch(
            config=config,
            receive_grid=receive_grid,
            dmrs_sequence=dmrs_sequence,
            channel_estimates=detector_estimates,
            fast=fast_decoder,
        )
        cfo_angle = equalizer.cfo_angle[-1]
        cfo_hz = equalizer.cfo_hz[-1]
        timing = equalizer.timing_offset
        timing_us = equalizer.timing_microseconds
        covariance = equalizer.covariance
        noise = equalizer.noise_variance
        corrected = _correct_cfo_estimates(config, tracking_estimates, cfo_angle)
        weights = tuple(equalizer.weights.unbind(0))
        residuals = equalizer.residual_error
        equalized = equalizer.symbols
    else:
        cfo_angle, cfo_hz, timing, timing_us = _tracking(config, tracking_estimates)
        covariance, noise = _estimate_covariance(
            config=config,
            receive_grid=receive_grid,
            dmrs_sequence=dmrs_sequence,
            estimates=detector_estimates,
        )
        corrected = _correct_cfo_estimates(config, tracking_estimates, cfo_angle)
        weights, residuals, equalized = _equalize(
            config=config,
            receive_grid=receive_grid,
            corrected_estimates=corrected,
            covariance=covariance,
            cfo_angle=cfo_angle,
            genie_all_symbols=genie_channel_symbols
            if config.receiver.genie_equalizer_enabled
            else None,
        )
    if telemetry is not None:
        telemetry.end_device_timing(equalizer_timing)
    demap_timing = (
        None
        if telemetry is None
        else telemetry.begin_device_timing(
            "pusch.soft_demapping_seconds", raw_receive_grid.device
        )
    )
    llrs = _soft_demap(config, equalized, residuals)
    if telemetry is not None:
        telemetry.end_device_timing(demap_timing)
    measurement_timing = (
        None
        if telemetry is None
        else telemetry.begin_device_timing(
            "pusch.measurement_seconds", raw_receive_grid.device
        )
    )
    first = 12 * (config.allocation.start_prb_one_based - 1)
    frequency = torch.arange(
        first,
        first + 12 * config.allocation.rb_size,
        dtype=torch.int64,
        device=receive_grid.device,
    )
    rsrp_positions = torch.stack(
        [
            torch.sum(torch.abs(estimate[:, :, frequency]) ** 2)
            / (config.allocation.rb_size * 12 * config.channel.output_antennas)
            for estimate in corrected
        ]
    )
    rsrp = rsrp_positions.mean().repeat(len(corrected))
    noise_db = 10 * torch.log10(torch.mean(noise, dim=1)) + 0.5
    sinr_db = 10 * torch.log10(rsrp) - noise_db
    inverse_residual = torch.real(
        torch.mean(1 / residuals.index_select(1, frequency), dim=(0, 1))
    ).clamp(min=1e-20)
    post_eq_sinr_db = (10 * torch.log10(inverse_residual)).to(torch.float32)
    genie_measurements = _measure_pusch_performance_genie_sinr_and_evm(
        config=config,
        genie_dmrs=genie_dmrs,
        receive_grid=receive_grid,
        clean_grid=clean_grid,
        dmrs_sequence=dmrs_sequence,
        weights=weights,
        cfo_angle=cfo_angle,
        timing=timing,
        equalized=equalized,
        data_reference_symbols=data_reference_symbols,
    )
    if telemetry is not None:
        telemetry.end_device_timing(measurement_timing)
    return PuschPerformanceFrontendResult(
        receive_grid=receive_grid,
        channel_estimates=estimates,
        covariance=covariance,
        equalizer_weights=weights,
        residual_errors=residuals,
        equalized_symbols=equalized,
        scrambled_llrs=llrs,
        cfo_angle=cfo_angle,
        cfo_hz=cfo_hz,
        timing_offset=timing,
        timing_microseconds=timing_us,
        noise_variance=noise,
        sinr_db=sinr_db,
        post_eq_sinr_db=post_eq_sinr_db,
        genie_sinr_db=genie_measurements.genie_sinr_db,
        genie_post_eq_sinr_db=genie_measurements.genie_post_eq_sinr_db,
        dmrs_evm_signal_energy=genie_measurements.dmrs_evm_signal_energy,
        dmrs_evm_error_energy=genie_measurements.dmrs_evm_error_energy,
        data_evm_signal_energy=genie_measurements.data_evm_signal_energy,
        data_evm_error_energy=genie_measurements.data_evm_error_energy,
        channel_estimation_error_power=error_power,
        channel_estimation_reference_power=reference_power,
        channel_estimation_nmse_db=nmse_db,
    )


def prepare_pusch_performance_decode_input(
    config: PuschCaseConfig,
    scrambled_llrs: torch.Tensor,
    *,
    csi1_payload: torch.Tensor | None = None,
    csi2_payload: torch.Tensor | None = None,
) -> PuschPerformanceDecodeInput:
    """Prepare one no-HARQ opportunity for fixed-shape batched decoding."""

    sequence, _ = scramble(
        torch.zeros(
            scrambled_llrs.numel(),
            dtype=torch.uint8,
            device=scrambled_llrs.device,
        ),
        config.data_scrambling_identity,
        config.rnti,
    )
    descrambled = scrambled_llrs * (
        1 - 2 * sequence.reshape(-1).to(scrambled_llrs.dtype)
    )
    empty = torch.empty(0, dtype=torch.uint8, device=scrambled_llrs.device)
    return PuschPerformanceDecodeInput(
        descrambled,
        empty if csi1_payload is None else csi1_payload.reshape(-1),
        empty if csi2_payload is None else csi2_payload.reshape(-1),
    )


def _count_batched_pusch_performance_csi2_bit_errors(
    config: PuschCaseConfig,
    inputs: tuple[PuschPerformanceDecodeInput, ...],
    descrambled: torch.Tensor,
    uci_route: PuschUciRoute,
    csi2_polar_decoder: PreparedUciPolarDecoderState | None,
) -> torch.Tensor:
    """Decode routed CSI-part-2 LLRs and count payload bit errors."""
    csi2_payloads = torch.stack(tuple((item.csi2_payload for item in inputs)), dim=0)
    csi2_llrs = descrambled.index_select(1, uci_route.csi2_indices)
    if uci_route.csi2_puncture_indices.numel():
        csi2_llrs = csi2_llrs.clone()
        csi2_llrs.index_fill_(1, uci_route.csi2_puncture_indices, 0.0)
    (decoded_csi2, _confidence) = decode_uci_batch(
        csi2_llrs,
        config.csi_part2_bit_length,
        config.coding.modulation_order,
        prepared_polar=csi2_polar_decoder,
    )
    csi2_errors = torch.count_nonzero(decoded_csi2 != csi2_payloads, dim=1)
    return csi2_errors


def decode_pusch_performance_batch(
    config: PuschCaseConfig,
    inputs: tuple[PuschPerformanceDecodeInput, ...],
    *,
    ldpc_decoder: LdpcDecoderState,
    fast_decoder: bool,
    uci_route: PuschUciRoute | None = None,
    csi1_polar_decoder: PreparedUciPolarDecoderState | None = None,
    csi2_polar_decoder: PreparedUciPolarDecoderState | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Decode independent UCI and multi-code-block opportunities in one batch."""

    if not inputs:
        raise ValueError("PUSCH decode batch must not be empty")
    descrambled = torch.stack(tuple(item.descrambled_llrs for item in inputs), dim=0)
    batch_size = descrambled.shape[0]
    csi1_errors = torch.zeros(batch_size, dtype=torch.int64, device=descrambled.device)
    csi2_errors = torch.zeros_like(csi1_errors)
    if uci_route is not None:
        if config.csi_part1_bit_length:
            csi1_payloads = torch.stack(
                tuple(item.csi1_payload for item in inputs), dim=0
            )
            decoded_csi1, _confidence = decode_uci_batch(
                descrambled.index_select(1, uci_route.csi1_indices),
                config.csi_part1_bit_length,
                config.coding.modulation_order,
                prepared_polar=csi1_polar_decoder,
            )
            csi1_errors = torch.count_nonzero(decoded_csi1 != csi1_payloads, dim=1)
        if config.csi_part2_bit_length:
            csi2_errors = _count_batched_pusch_performance_csi2_bit_errors(
                config=config,
                inputs=inputs,
                descrambled=descrambled,
                uci_route=uci_route,
                csi2_polar_decoder=csi2_polar_decoder,
            )
        descrambled = _reconstruct_pusch_ulsch_llrs(
            uci_route, descrambled, descrambled, axis=1
        )
    coding = config.coding
    prepared = []
    for row in descrambled:
        derated, _parity_nodes, _indices, _sizes = derate_match(
            row,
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
        accumulated, decoder_llrs = prepare_harq_decoder_llrs(derated, None)
        prepared.append((accumulated, decoder_llrs))
    decoder_llrs = torch.cat(tuple(value[1] for value in prepared), dim=1)
    blocks, _iterations = decode_ldpc(
        decoder_llrs,
        ldpc_decoder,
        maximum_iterations=_ldpc_iteration_limit(config),
        base_graph=coding.base_graph,
        fast=fast_decoder,
    )
    if coding.code_blocks == 1:
        code_block_errors = None
        data_bits = coding.code_block_payload_size
    else:
        block_with_crc = blocks[: coding.code_block_payload_size]
        expected_blocks = add_crc_batch(block_with_crc[:-24], "24B")
        code_block_errors = (
            torch.any(
                expected_blocks != block_with_crc[: expected_blocks.shape[0]],
                dim=0,
            )
            .reshape(batch_size, coding.code_blocks)
            .sum(dim=1)
        )
        data_bits = coding.code_block_payload_size - 24
    transport_with_crc = (
        blocks[:data_bits]
        .reshape(data_bits, batch_size, coding.code_blocks)
        .permute(1, 2, 0)
        .reshape(batch_size, -1)
    )
    transport = transport_with_crc[:, : coding.transport_block_size].transpose(0, 1)
    expected = add_crc_batch(transport, coding.transport_crc)
    errors = torch.any(
        expected.transpose(0, 1) != transport_with_crc[:, : expected.shape[0]],
        dim=1,
    ).to(torch.uint8)
    if code_block_errors is None:
        code_block_errors = errors.to(torch.int64)
    return (
        transport,
        errors,
        code_block_errors,
        csi1_errors,
        csi2_errors,
        prepared[-1][0],
    )


def assemble_pusch_performance_receive(
    frontend: PuschPerformanceFrontendResult,
    *,
    derated: torch.Tensor,
    transport: torch.Tensor,
    error: torch.Tensor,
    code_block_errors: torch.Tensor,
    csi1_errors: torch.Tensor | None = None,
    csi2_errors: torch.Tensor | None = None,
) -> PuschPerformanceRxResult:
    """Combine frontend measurements with already-decoded SCH outputs."""

    zero = torch.zeros((), dtype=torch.int64, device=transport.device)
    return PuschPerformanceRxResult(
        receive_grid=frontend.receive_grid,
        channel_estimates=frontend.channel_estimates,
        covariance=frontend.covariance,
        equalizer_weights=frontend.equalizer_weights,
        residual_errors=frontend.residual_errors,
        equalized_symbols=frontend.equalized_symbols,
        scrambled_llrs=frontend.scrambled_llrs,
        derate_matched_llrs=derated,
        decoded_transport_block=transport,
        transport_block_error=error,
        code_block_errors=code_block_errors,
        cfo_angle=frontend.cfo_angle,
        cfo_hz=frontend.cfo_hz,
        timing_offset=frontend.timing_offset,
        timing_microseconds=frontend.timing_microseconds,
        noise_variance=frontend.noise_variance,
        sinr_db=frontend.sinr_db,
        post_eq_sinr_db=frontend.post_eq_sinr_db,
        genie_sinr_db=frontend.genie_sinr_db,
        genie_post_eq_sinr_db=frontend.genie_post_eq_sinr_db,
        dmrs_evm_signal_energy=frontend.dmrs_evm_signal_energy,
        dmrs_evm_error_energy=frontend.dmrs_evm_error_energy,
        data_evm_signal_energy=frontend.data_evm_signal_energy,
        data_evm_error_energy=frontend.data_evm_error_energy,
        channel_estimation_error_power=frontend.channel_estimation_error_power,
        channel_estimation_reference_power=(
            frontend.channel_estimation_reference_power
        ),
        channel_estimation_nmse_db=frontend.channel_estimation_nmse_db,
        csi1_bit_errors=zero if csi1_errors is None else csi1_errors,
        csi2_bit_errors=zero if csi2_errors is None else csi2_errors,
    )


def complete_pusch_performance_receive(
    config: PuschCaseConfig,
    frontend: PuschPerformanceFrontendResult,
    *,
    uci_route: PuschUciRoute | None = None,
    csi1_payload: torch.Tensor | None = None,
    csi2_payload: torch.Tensor | None = None,
    harq_llr_buffer: torch.Tensor | None = None,
    ldpc_decoder: LdpcDecoderState | None = None,
    fast_decoder: bool = False,
    csi1_polar_decoder: PreparedUciPolarDecoderState | None = None,
    csi2_polar_decoder: PreparedUciPolarDecoderState | None = None,
) -> PuschPerformanceRxResult:
    """Decode one graphable frontend result through eager UCI and LDPC."""

    decode = _decode_pusch_performance_result(
        config=config,
        scrambled_llrs=frontend.scrambled_llrs,
        uci_route=uci_route,
        csi1_payload=csi1_payload,
        csi2_payload=csi2_payload,
        harq_llr_buffer=harq_llr_buffer,
        ldpc_decoder=ldpc_decoder,
        fast_decoder=fast_decoder,
        csi1_polar_decoder=csi1_polar_decoder,
        csi2_polar_decoder=csi2_polar_decoder,
    )
    return assemble_pusch_performance_receive(
        frontend,
        derated=decode.derate_matched_llrs,
        transport=decode.transport_bits,
        error=decode.transport_error,
        code_block_errors=decode.code_block_errors,
        csi1_errors=decode.csi1_bit_errors,
        csi2_errors=decode.csi2_bit_errors,
    )


def receive_pusch_performance_slot(
    config: PuschCaseConfig,
    raw_receive_grid: torch.Tensor,
    dmrs_sequence: torch.Tensor,
    genie_channel_symbols: torch.Tensor | None = None,
    clean_receive_grid: torch.Tensor | None = None,
    uci_route: PuschUciRoute | None = None,
    csi1_payload: torch.Tensor | None = None,
    csi2_payload: torch.Tensor | None = None,
    harq_llr_buffer: torch.Tensor | None = None,
    complex_dtype: torch.dtype = torch.complex128,
    channel_estimators: tuple[PuschChannelEstimator, ...] | None = None,
    ldpc_decoder: LdpcDecoderState | None = None,
    fast_decoder: bool = False,
    csi1_polar_decoder: PreparedUciPolarDecoderState | None = None,
    csi2_polar_decoder: PreparedUciPolarDecoderState | None = None,
) -> PuschPerformanceRxResult:
    """Detect one PUSCH performance slot fully on the selected CUDA device."""

    frontend = receive_pusch_performance_frontend(
        config,
        raw_receive_grid,
        dmrs_sequence,
        genie_channel_symbols=genie_channel_symbols,
        clean_receive_grid=clean_receive_grid,
        complex_dtype=complex_dtype,
        channel_estimators=channel_estimators,
        fast_decoder=fast_decoder,
    )
    return complete_pusch_performance_receive(
        config,
        frontend,
        uci_route=uci_route,
        csi1_payload=csi1_payload,
        csi2_payload=csi2_payload,
        harq_llr_buffer=harq_llr_buffer,
        ldpc_decoder=ldpc_decoder,
        fast_decoder=fast_decoder,
        csi1_polar_decoder=csi1_polar_decoder,
        csi2_polar_decoder=csi2_polar_decoder,
    )


__all__ = [
    "PuschPerformanceDecodeInput",
    "PuschPerformanceFrontendResult",
    "PuschPerformanceRxResult",
    "assemble_pusch_performance_receive",
    "complete_pusch_performance_receive",
    "decode_pusch_performance_batch",
    "prepare_performance_channel_estimators",
    "prepare_pusch_performance_decode_input",
    "receive_pusch_performance_frontend",
    "receive_pusch_performance_slot",
]

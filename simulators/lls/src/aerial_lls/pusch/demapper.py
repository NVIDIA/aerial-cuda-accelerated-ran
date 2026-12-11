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

"""GPU-native PUSCH cuPHY simplified soft demappers derived from LLS."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import torch

from aerial_lls.runtime.device_constants import device_resource, device_tuple

from .config import PuschCaseConfig


def _device_indices(values: tuple[int, ...], device: str) -> torch.Tensor:
    return device_tuple(values, torch.int64, device)


def _device_scalar(value: float, dtype: torch.dtype, device: str) -> torch.Tensor:
    return device_tuple((float(value),), dtype, device)[0]


def _pi_over_four_phases(count: int, dtype: torch.dtype, device: str) -> torch.Tensor:
    key = (int(count), dtype, str(device))
    return device_resource(
        "pusch:pi-over-four-phases",
        key,
        lambda: _build_pi_over_four_phases(*key),
        family="pusch",
        estimated_peak_bytes=int(count) * torch.empty((), dtype=dtype).element_size(),
    )


def _build_pi_over_four_phases(
    count: int, dtype: torch.dtype, device: str
) -> torch.Tensor:
    target = torch.device(device)
    positions = torch.arange(count, device=target)
    return torch.where(
        positions % 2 == 1,
        torch.full((count,), -3 * torch.pi / 4, dtype=dtype, device=target),
        torch.full((count,), -torch.pi / 4, dtype=dtype, device=target),
    )


def _resource_indices(
    receiver_symbols: tuple[int, ...],
    frequency_count: int,
    dmrs_symbols: tuple[int, ...],
    device: str,
) -> torch.Tensor:
    dmrs = set(dmrs_symbols)
    values = tuple(
        symbol_position * frequency_count + frequency_position
        for symbol_position, symbol in enumerate(receiver_symbols)
        for frequency_position in range(frequency_count)
        if symbol not in dmrs or frequency_position % 2 == 1
    )
    return _device_indices(values, device)


@dataclass(frozen=True, slots=True)
class PuschSoftDemapResult:
    sequence: torch.Tensor
    grid: torch.Tensor


def _residual_noise(
    config: PuschCaseConfig,
    values: torch.Tensor,
    residual_error: torch.Tensor,
    frequency: torch.Tensor,
) -> torch.Tensor:
    """Select residual noise in the receiver mode's symbol order."""

    device = values.device
    ree = torch.real(residual_error)
    if config.receiver.tdi_mode == 2:
        if ree.ndim == 2:
            ree = ree.unsqueeze(-1)
        if ree.ndim != 3 or ree.shape[-1] < values.shape[1]:
            raise ValueError("TDI mode 2 requires one residual-error page per symbol")
        noise = ree[:, frequency, : values.shape[1]].permute(1, 2, 0)
    elif ree.ndim == 2:
        noise = ree[:, frequency].transpose(0, 1)[:, None, :].expand_as(values.real)
    elif ree.ndim == 3:
        dmrs_ends = _device_indices(
            tuple(
                config.dmrs.symbols[
                    config.dmrs.max_length - 1 :: config.dmrs.max_length
                ]
            ),
            str(device),
        )
        data = _device_indices(tuple(config.receiver_symbols), str(device))
        positions = torch.searchsorted(dmrs_ends, data).clamp(max=dmrs_ends.numel() - 1)
        selected_noise = ree[:, frequency][:, :, positions]
        noise = selected_noise.permute(1, 2, 0)
    else:
        raise ValueError("residual error must have two or three dimensions")

    return noise


def soft_demap_pusch(
    config: PuschCaseConfig,
    equalized_symbols: torch.Tensor,
    residual_error: torch.Tensor,
) -> PuschSoftDemapResult:
    """Run LLS's cuPHY simplified QAM demapper on the active device.

    The output keeps the fixed eight-metric TV grid while the returned sequence
    contains only the configured modulation order, in MATLAB column-major
    traversal order.
    """

    qam = config.coding.modulation_order
    if qam not in (1, 2, 4, 6, 8):
        raise NotImplementedError(f"PUSCH modulation order {qam} is not migrated")
    device = equalized_symbols.device
    dtype = equalized_symbols.real.dtype
    first = 12 * (config.allocation.start_prb_one_based - 1)
    frequency = _device_indices(
        tuple(range(first, first + 12 * config.allocation.rb_size)), str(device)
    )
    values = equalized_symbols[frequency]
    noise = _residual_noise(config, values, residual_error, frequency)

    if qam == 1:
        phases = _pi_over_four_phases(frequency.numel(), dtype, str(device))
        values = values * torch.exp(1j * phases)[:, None, None]
    amplitude = _device_scalar(
        {
            1: 1.0,
            2: 1 / 2**0.5,
            4: 1 / 10**0.5,
            6: 1 / 42**0.5,
            8: 1 / 170**0.5,
        }[qam],
        dtype,
        str(device),
    )
    if qam == 1:
        ordered = [values.real]
    else:
        metrics: list[torch.Tensor] = []
        for component in (values.real, values.imag):
            soft = component
            component_metrics = [soft]
            for level in range(qam // 2 - 1):
                soft = -(torch.abs(soft)) + (2 ** (qam // 2 - level - 1)) * amplitude
                component_metrics.append(soft)
            metrics.extend(component_metrics)
        # Interleave I/Q metrics: I0,Q0,I1,Q1,... .
        ordered = [
            metrics[index + axis * (qam // 2)]
            for index in range(qam // 2)
            for axis in range(2)
        ]
    inverse_pam_noise = 1.0 / (noise / 2.0)
    active = torch.stack(ordered) * (2.0 * amplitude) * inverse_pam_noise[None]
    grid = torch.zeros(
        (8, config.allocation.layers, frequency.numel(), values.shape[1]),
        dtype=dtype,
        device=device,
    )
    grid[:qam] = active.permute(0, 3, 1, 2)
    ordered_grid = grid[:qam].permute(3, 2, 1, 0)
    if config.dmrs.cdm_groups_without_data == 1 and config.pdu_bitmap & 1:
        resource_indices = _resource_indices(
            receiver_symbols=tuple(config.receiver_symbols),
            frequency_count=frequency.numel(),
            dmrs_symbols=tuple(config.dmrs.symbols),
            device=str(device),
        )
        sequence = (
            ordered_grid.reshape(-1, config.allocation.layers, qam)
            .index_select(0, resource_indices)
            .reshape(-1)
        )
    else:
        sequence = ordered_grid.reshape(-1)
    return PuschSoftDemapResult(sequence, grid)


def soft_demap_pusch_qpsk_exact_tv(
    config: PuschCaseConfig,
    equalized_symbols: torch.Tensor,
    residual_error: torch.Tensor,
) -> PuschSoftDemapResult:
    """Deprecated compatibility wrapper over the general PUSCH demapper."""

    warnings.warn(
        "soft_demap_pusch_qpsk_exact_tv is deprecated; use soft_demap_pusch",
        DeprecationWarning,
        stacklevel=2,
    )
    return soft_demap_pusch(config, equalized_symbols, residual_error)


__all__ = [
    "PuschSoftDemapResult",
    "soft_demap_pusch",
    "soft_demap_pusch_qpsk_exact_tv",
]

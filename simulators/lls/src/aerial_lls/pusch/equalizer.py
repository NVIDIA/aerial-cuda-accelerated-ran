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

"""GPU-native PUSCH noise covariance and IRC/MMSE equalizer.

The core operation order was first validated through TC7201 against LLS's
``estimate_noise_covariance_torch``, ``derive_equalizer_mmse_irc_torch``, and
``apply_equalizer_tdi_torch``.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import torch

from aerial_lls.runtime.device_constants import device_resource, device_tuple
from aerial_lls.runtime.graph_completion import _defer_graph_result
from aerial_lls.runtime.numerical_policy import active_optimization_backend

from .config import PuschCaseConfig


def _device_indices(values: tuple[int, ...], device: str) -> torch.Tensor:
    return device_tuple(values, torch.int64, device)


def _device_values(
    values: tuple[complex | float, ...], dtype: torch.dtype, device: str
) -> torch.Tensor:
    key = (values, dtype, str(device))
    return device_resource(
        "pusch:equalizer-values",
        key,
        lambda: torch.as_tensor(values, dtype=dtype, device=torch.device(device)),
        family="pusch",
        estimated_peak_bytes=len(values) * torch.empty((), dtype=dtype).element_size(),
    )


@dataclass(frozen=True, slots=True)
class PuschEqualizerResult:
    covariance: torch.Tensor
    noise_variance: torch.Tensor
    noise_variance_per_dmrs: torch.Tensor
    weights: torch.Tensor
    residual_error: torch.Tensor
    symbols: torch.Tensor
    cfo_angle: torch.Tensor
    cfo_hz: torch.Tensor
    cfo_rotation: torch.Tensor
    fo_compensation_buffer_output: torch.Tensor
    timing_offset: torch.Tensor
    timing_microseconds: torch.Tensor
    residual_error_tv: torch.Tensor | None = None


def _shrink_pusch_covariance_batched(matrices, antennas, count, method, identity):
    """Apply the existing batched tensor shrinkage formulas and validity policy."""
    products = matrices @ matrices
    trace_squared = torch.diagonal(products, dim1=-2, dim2=-1).sum(dim=-1)
    trace = torch.diagonal(matrices, dim1=-2, dim2=-1).sum(dim=-1)
    denominator = trace_squared - trace**2 / antennas
    valid = (torch.abs(denominator) != 0) & (count > 0)
    if method == 0:
        candidate = torch.real(
            ((count - 2) / count * trace_squared + trace**2)
            / ((count + 2) * denominator)
        )
    elif method == 1:
        candidate = torch.real(
            ((1 - 2 / antennas) * trace_squared + trace**2)
            / ((count + 1 - 2 / antennas) * denominator)
        )
    else:
        raise ValueError("covariance shrinkage method is not supported")
    rho = torch.where(valid, candidate, torch.ones_like(candidate))
    rho = torch.minimum(rho, torch.ones_like(rho))
    return (1 - rho)[:, None, None] * matrices + rho[:, None, None] * torch.real(trace)[
        :, None, None
    ] / antennas * identity


def _build_pusch_covariance_dmrs_grid(
    config, n_prb, dmrs_count, n_layers, complex_dtype, values, references
):
    """Build the allocated multi-layer DMRS reference grid with the existing cover codes and energy normalization."""
    dmrs_grid = torch.zeros(
        (12 * n_prb, dmrs_count, n_layers), dtype=complex_dtype, device=values.device
    )
    focc_table = (0, 1, 0, 1, 0, 1, 0, 1)
    tocc_table = (0, 0, 0, 0, 1, 1, 1, 1)
    grid_table = (0, 0, 1, 1, 0, 0, 1, 1)
    root_energy = config.dmrs.energy**0.5
    if config.normalize_power_over_layers:
        root_energy /= n_layers**0.5
    for layer, port_one_based in enumerate(config.dmrs.port_indices):
        port = port_one_based - 1
        local = references
        if focc_table[port]:
            signs = torch.ones_like(local)
            signs[1::2] = -1
            local = local * signs
        if tocc_table[port]:
            signs = torch.ones_like(local)
            signs[:, 1::2] = -1
            local = local * signs
        dmrs_grid[grid_table[port] :: 2, :, layer] = root_energy * local
    return dmrs_grid


def _average_pusch_covariance_frequency_windows(
    config, raw, noise_per_prb, positions, n_prb, real_dtype, counts
) -> None:
    """Average enabled PRB covariance windows with the existing noise mask and sample-count updates."""
    if config.receiver.covariance_frequency_average_enabled:
        window_size = config.receiver.covariance_frequency_window
        one_side = (window_size - 1) // 2
        source = raw.clone()
        noise_db = 10 * torch.log10(noise_per_prb)
        max_positions = (
            positions
            if config.receiver.subslot_processing_option == 0
            else positions - 1
        )
        for prb in range(n_prb):
            index = prb + 1
            window_start = max(1, index - one_side)
            window_end = min(n_prb, index + one_side)
            first_window = min(max(window_end - window_size + 1, 1), window_start)
            last_window = max(min(window_start + window_size - 1, n_prb), window_end)
            neighbours = slice(first_window - 1, last_window)
            for position in range(max_positions):
                include = (
                    torch.abs(noise_db[neighbours, position] - noise_db[prb, position])
                    <= config.receiver.covariance_frequency_threshold_db
                )
                # Boolean indexing invokes a data-dependent nonzero operation,
                # which CUDA graphs cannot capture.  The center PRB always
                # satisfies the threshold, so a masked reduction is equivalent
                # and has a fixed launch topology.
                selected = source[:, :, neighbours, position]
                weights = include.to(real_dtype)
                included = include.sum()
                raw[:, :, prb, position] = (selected * weights[None, None, :]).sum(
                    dim=2
                ) / included
                counts[prb, position] *= included


def _resolve_pusch_covariance_shrinkage(
    config, n_prb, counts, fast, raw, n_rx, positions
):
    """Apply configured shrinkage and subslot averaging while preserving exact PRB reduction order."""
    if config.receiver.covariance_shrinkage_enabled:
        if config.receiver.subslot_processing_option == 0:
            # LLS averages one PRB slice at a time in exact mode.  A single
            # batched mean changes only the complex round-off in Ree, but that
            # diagnostic is serialized without discarding its imaginary part.
            averaged = torch.stack(
                [raw[:, :, prb, :].mean(dim=2) for prb in range(n_prb)]
            )
            shrunk = _shrink_covariance(
                averaged,
                counts.sum(dim=1),
                method=config.receiver.covariance_shrinkage_method,
                fast=fast,
            )
            covariance = raw.clone()
            for prb in range(n_prb):
                covariance[:, :, prb, :] = shrunk[prb, :, :, None]
        else:
            pages = raw.permute(2, 3, 0, 1).reshape(-1, n_rx, n_rx)
            shrunk = _shrink_covariance(
                pages,
                counts.reshape(-1),
                method=config.receiver.covariance_shrinkage_method,
                fast=fast,
            )
            covariance = shrunk.reshape(n_prb, positions, n_rx, n_rx).permute(
                2, 3, 0, 1
            )
    elif config.receiver.subslot_processing_option == 0:
        covariance = raw.mean(dim=-1, keepdim=True).expand_as(raw).clone()
    else:
        covariance = raw
    return covariance


def _estimate_pusch_layer_group_cfo(
    config, receive_grid, estimates, real_dtype, layer_groups, dmrs_first_symbols
):
    """Estimate and share CFO across each UE layer group using the existing subslot policy."""
    cfo = torch.zeros(
        (max(len(estimates) - 1, 1), config.allocation.layers),
        dtype=real_dtype,
        device=receive_grid.device,
    )
    if config.receiver.cfo_estimation_enabled and len(estimates) > 1:
        first = 12 * (config.allocation.start_prb_one_based - 1)
        frequency = torch.arange(
            first, first + 12 * config.allocation.rb_size, device=receive_grid.device
        )
        accum = torch.stack(
            [
                torch.sum(
                    estimates[position + 1][:, :, frequency]
                    * torch.conj(estimates[position][:, :, frequency]),
                    dim=(0, 2),
                )
                for position in range(len(estimates) - 1)
            ]
        )
        distances = _device_values(
            tuple(
                (
                    dmrs_first_symbols[position + 1] - dmrs_first_symbols[position]
                    for position in range(len(estimates) - 1)
                )
            ),
            real_dtype,
            str(receive_grid.device),
        )
        raw_cfo = torch.angle(accum) / (2 * math.pi * distances[:, None])
        if (
            config.receiver.subslot_processing_option == 0
            or not config.receiver.instant_equalizer_cfo_correction_enabled
        ):
            cfo = raw_cfo.mean(dim=0, keepdim=True).repeat(len(estimates) - 1, 1)
        else:
            cfo = (
                torch.cumsum(raw_cfo, dim=0)
                / torch.arange(
                    1, len(estimates), dtype=real_dtype, device=receive_grid.device
                )[:, None]
            )
        # LLS reports and applies one CFO estimate per UE, shared by all of
        # that UE's layers. Same-group MU-MIMO keeps one layer range per UE.
        groups = layer_groups or (config.allocation.layers,)
        if sum(groups) != config.allocation.layers:
            raise ValueError("PUSCH CFO layer groups do not cover all layers")
        offset = 0
        for count in groups:
            layer_slice = slice(offset, offset + count)
            cfo[:, layer_slice] = cfo[:, layer_slice].mean(dim=1, keepdim=True)
            offset += count
    return cfo


def _estimate_pusch_layer_group_timing(
    channel_estimates, config, receive_grid, real_dtype, layer_groups
):
    """Estimate and share timing across each UE layer group using the existing subslot policy."""
    timing = torch.zeros(
        (len(channel_estimates), config.allocation.layers),
        dtype=real_dtype,
        device=receive_grid.device,
    )
    if config.receiver.timing_estimation_enabled:
        first = 12 * (config.allocation.start_prb_one_based - 1)
        adjacent = (
            first
            + 12
            * torch.arange(config.allocation.rb_size, device=receive_grid.device)[
                :, None
            ]
            + torch.arange(11, device=receive_grid.device)[None, :]
        ).reshape(-1)
        timing_rows = []
        for estimate in channel_estimates:
            product = estimate[:, :, adjacent + 1] * torch.conj(
                estimate[:, :, adjacent]
            )
            timing_rows.append(-torch.angle(product.sum(dim=(0, 2))) / (2 * torch.pi))
        raw_timing = torch.stack(timing_rows)
        if config.receiver.subslot_processing_option == 0:
            mean_timing = raw_timing.mean(dim=0, keepdim=True).repeat(
                len(channel_estimates), 1
            )
        else:
            mean_timing = (
                torch.cumsum(raw_timing, dim=0)
                / torch.arange(
                    1,
                    len(channel_estimates) + 1,
                    dtype=real_dtype,
                    device=receive_grid.device,
                )[:, None]
            )
        groups = layer_groups or (config.allocation.layers,)
        if sum(groups) != config.allocation.layers:
            raise ValueError("PUSCH timing layer groups do not cover all layers")
        shared_timing = []
        offset = 0
        for count in groups:
            value = mean_timing[:, offset : offset + count].mean(dim=1, keepdim=True)
            shared_timing.append(value.repeat(1, count))
            offset += count
        mean_timing = torch.cat(shared_timing, dim=1)
        timing = mean_timing
    return timing


def _apply_pusch_weighted_cfo_history(
    config,
    receive_grid,
    channel_estimates,
    cfo_user_configs,
    layer_groups,
    complex_dtype,
    noise,
    real_dtype,
    cfo,
):
    """Validate UE history inputs and update CFO estimates and compensation buffers using the existing weights."""
    users = cfo_user_configs or (config,)
    groups = layer_groups or (config.allocation.layers,)
    if len(users) != len(groups):
        raise ValueError("one weighted-CFO configuration is required per UE")
    # Returned history is mutable; authored values in the constant cache are not.
    buffers = _device_values(
        tuple((value.fo_compensation_buffer for value in users)),
        complex_dtype,
        str(receive_grid.device),
    ).clone()
    if (
        config.receiver.weighted_average_cfo_enabled
        and config.receiver.cfo_estimation_enabled
        and (len(channel_estimates) > 1)
    ):
        noise_db = 10 * torch.log10(torch.clamp(noise.real.mean(), min=1e-20)) + 0.5
        first = 12 * (config.allocation.start_prb_one_based - 1)
        frequency = torch.arange(
            first, first + 12 * config.allocation.rb_size, device=receive_grid.device
        )
        rsrp_columns = []
        offset = 0
        for count in groups:
            layer_slice = slice(offset, offset + count)
            rsrp = torch.stack(
                [
                    torch.sum(
                        torch.abs(estimate[:, layer_slice, :][:, :, frequency]) ** 2
                    )
                    / (config.allocation.rb_size * 12 * estimate.shape[0])
                    for estimate in channel_estimates
                ]
            )
            if config.receiver.subslot_processing_option == 0:
                rsrp = rsrp.mean().repeat(rsrp.numel())
            else:
                rsrp = torch.cumsum(rsrp, dim=0) / torch.arange(
                    1, rsrp.numel() + 1, dtype=real_dtype, device=receive_grid.device
                )
            rsrp_columns.append(rsrp)
            offset += count
        sinr_linear = (
            10 * torch.log10(torch.clamp(torch.stack(rsrp_columns, dim=1), min=1e-20))
            - noise_db
        ).T.reshape(-1)
        offset = 0
        for user_index, (count, user) in enumerate(zip(groups, users, strict=True)):
            layer_slice = slice(offset, offset + count)
            buffers[user_index] = user.fo_forget_coefficient * buffers[user_index] + (
                1 - user.fo_forget_coefficient
            ) * config.allocation.rb_size * torch.pow(
                torch.full((), 10.0, dtype=real_dtype, device=receive_grid.device),
                sinr_linear[user_index] / 10,
            ) * torch.exp(1j * 2 * math.pi * cfo[0, layer_slice.start])
            cfo[:, layer_slice] = torch.angle(buffers[user_index]) / (2 * math.pi)
            offset += count
    return cfo, buffers


def _correct_pusch_channel_estimates(
    config, receive_grid, estimates, dmrs_first_symbols, cfo, real_dtype, timing
) -> None:
    """Apply enabled CFO and timing corrections to the existing channel-estimate buffers."""
    if config.receiver.cfo_correction_enabled and len(estimates) > 1:
        for position in range(1, len(estimates)):
            distance = dmrs_first_symbols[position] - dmrs_first_symbols[0]
            local_cfo = (
                cfo[position - 1]
                if config.receiver.instant_equalizer_cfo_correction_enabled
                else cfo[-1]
            )
            estimates[position] = estimates[position] * torch.exp(
                -2j * torch.pi * local_cfo.reshape(1, -1, 1) * distance
            )
    if config.receiver.timing_correction_enabled:
        n_sc = estimates[0].shape[2]
        timing_grid = torch.cat(
            (
                torch.arange(
                    -n_sc / 2, 0, dtype=real_dtype, device=receive_grid.device
                ),
                torch.arange(
                    1, n_sc / 2 + 1, dtype=real_dtype, device=receive_grid.device
                ),
            )
        )
        timing_vector = timing.reshape(-1)
        for position in range(len(estimates)):
            for layer in range(config.allocation.layers):
                estimates[position][:, layer, :] *= torch.exp(
                    -2j * torch.pi * timing_vector[layer] * timing_grid
                ).reshape(1, -1)


def _correct_pusch_equalized_symbols(
    config, receive_grid, estimates, cfo, data_symbols, real_dtype, timing, symbols
):
    """Apply enabled symbol CFO and timing corrections and restore the existing output axis order."""
    if config.receiver.cfo_correction_enabled and len(estimates) > 1:
        cfo_per_symbol = cfo[-1].reshape(1, -1).repeat(14, 1)
        if config.receiver.instant_equalizer_cfo_correction_enabled:
            start_symbol = 1
            for position in range(1, len(estimates)):
                end_symbol = config.dmrs.symbols[
                    (position + 1) * config.dmrs.max_length - 1
                ]
                cfo_per_symbol[start_symbol - 1 : end_symbol] = cfo[position - 1]
                start_symbol = end_symbol + 1
        for position, symbol in enumerate(data_symbols):
            rotation = torch.exp(
                -2j
                * torch.pi
                * cfo_per_symbol[symbol - 1]
                * (symbol - config.dmrs.symbols[0])
            )
            symbols[position] *= rotation.reshape(1, -1)
    if config.receiver.timing_correction_enabled:
        frequency = torch.arange(
            -config.carrier.subcarriers / 2 + 1,
            config.carrier.subcarriers / 2 + 1,
            dtype=real_dtype,
            device=receive_grid.device,
        )
        symbols *= torch.exp(
            -2j * torch.pi * timing[0, :, None] * frequency[None, :]
        ).transpose(0, 1)[None]
    symbols = symbols.permute(1, 0, 2)
    return symbols


def _shrink_covariance(
    matrices: torch.Tensor,
    sample_count: int | torch.Tensor,
    *,
    method: int = 0,
    fast: bool = False,
) -> torch.Tensor:
    """Apply an LLS covariance shrinkage method per matrix page."""

    antennas = matrices.shape[-1]
    count = (
        sample_count.to(dtype=matrices.real.dtype, device=matrices.device).reshape(-1)
        if isinstance(sample_count, torch.Tensor)
        else torch.full(
            (1,), sample_count, dtype=matrices.real.dtype, device=matrices.device
        )
    )
    if count.numel() == 1:
        count = count.expand(matrices.shape[0])
    if count.numel() != matrices.shape[0]:
        raise ValueError("one covariance sample count is required per matrix")
    identity = torch.eye(antennas, dtype=matrices.dtype, device=matrices.device)
    if fast:
        return _shrink_pusch_covariance_batched(
            matrices=matrices,
            antennas=antennas,
            count=count,
            method=method,
            identity=identity,
        )
    if active_optimization_backend() in ("graph", "auto"):
        output = []
        for matrix, local_count in zip(matrices, count, strict=True):
            trace_squared = torch.trace(matrix @ matrix)
            trace = torch.trace(matrix)
            denominator = trace_squared - trace**2 / antennas
            if method == 0:
                candidate = torch.real(
                    (((local_count - 2) / local_count) * trace_squared + trace**2)
                    / ((local_count + 2) * denominator)
                )
            elif method == 1:
                candidate = torch.real(
                    ((1 - 2 / antennas) * trace_squared + trace**2)
                    / ((local_count + 1 - 2 / antennas) * denominator)
                )
            else:
                raise ValueError("covariance shrinkage method is not supported")
            valid = (torch.abs(denominator) != 0) & (local_count > 0)
            rho = torch.where(valid, candidate, torch.ones_like(candidate))
            rho = torch.minimum(rho, torch.ones_like(rho))
            output.append(
                (1 - rho) * matrix + rho * torch.real(trace) / antennas * identity
            )
        return torch.stack(output)
    output = []
    for matrix, local_count in zip(matrices, count, strict=True):
        trace_squared = torch.trace(matrix @ matrix)
        trace = torch.trace(matrix)
        denominator = trace_squared - trace**2 / antennas
        if float(torch.abs(denominator).item()) == 0 or float(local_count.item()) <= 0:
            rho = 1.0
        elif method == 0:
            rho = torch.real(
                (((local_count - 2) / local_count) * trace_squared + trace**2)
                / ((local_count + 2) * denominator)
            ).item()
        elif method == 1:
            rho = torch.real(
                ((1 - 2 / antennas) * trace_squared + trace**2)
                / ((local_count + 1 - 2 / antennas) * denominator)
            ).item()
        else:
            raise ValueError("covariance shrinkage method is not supported")
        rho = min(float(rho), 1.0)
        output.append(
            (1 - rho) * matrix + rho * torch.real(trace) / antennas * identity
        )
    return torch.stack(output)


def estimate_noise_covariance_pusch_exact_tv(
    config: PuschCaseConfig,
    receive_grid: torch.Tensor,
    dmrs_sequence: torch.Tensor,
    channel_estimate: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deprecated compatibility wrapper over the general covariance path."""

    warnings.warn(
        "estimate_noise_covariance_pusch_exact_tv is deprecated; use "
        "estimate_noise_covariance_pusch",
        DeprecationWarning,
        stacklevel=2,
    )
    return estimate_noise_covariance_pusch(
        config=config,
        receive_grid=receive_grid,
        dmrs_sequence=dmrs_sequence,
        channel_estimates=(channel_estimate,),
    )


def _bias_correction(residual_error: torch.Tensor) -> torch.Tensor:
    denominator = 1 - residual_error
    zero = torch.abs(denominator) == 0
    safe = torch.where(zero, torch.ones_like(denominator), denominator)
    correction = torch.clamp(torch.abs(1 / safe), max=10.0)
    return torch.where(zero, torch.full_like(correction, 10.0), correction)


class _PuschEqualizerChecks:
    """Own per-call status buffers; captured writes reset them on every replay."""

    def __init__(self):
        self._entries = []

    def _record(self, kind, operation, status):
        # zeros_like and copy_ are captured device operations, with stable
        # storage retained by this execution's completion closure. Every replay
        # resets and overwrites each buffer, including after failed executions.
        buffer = torch.zeros_like(status, dtype=torch.int32)
        buffer.copy_(status)
        self._entries.append((kind, operation, buffer))

    def record_status(self, operation, info):
        self._record("linalg", operation, info)

    def require_finite(self, name, value, *, output=False):
        self._record(
            "output" if output else "input",
            f"{name} nonfinite",
            ~torch.isfinite(value).all(),
        )

    def require_positive_noise(self, value):
        self._record(
            "input",
            "noise_variance must be finite and positive",
            ~torch.isfinite(value) | (value <= 0),
        )

    def validate(self):
        # One transfer at the completion boundary, never an error check after
        # each individual factorization/solve. A zero LAPACK info value alone
        # does not establish a finite-input or finite-output contract.
        values = (
            torch.cat([entry[2].reshape(-1) for entry in self._entries]).cpu().tolist()
        )
        failures = _pusch_equalizer_failure_details(self._entries, values)
        if not failures:
            return
        message = "PUSCH equalizer: " + "; ".join(detail for _kind, detail in failures)
        kind = failures[0][0]
        if kind == "input":
            raise ValueError(message)
        if kind == "linalg":
            raise torch.linalg.LinAlgError(message)
        raise FloatingPointError(message)


def _pusch_equalizer_failure_details(entries, values):
    failures = []
    offset = 0
    for kind, operation, buffer in entries:
        count = buffer.numel()
        bad = [
            (index, info)
            for index, info in enumerate(values[offset : offset + count])
            if info
        ]
        offset += count
        if bad:
            failures.append(
                (
                    kind,
                    f"{operation} page_shape={tuple(buffer.shape)} failures={bad[:8]} count={len(bad)}",
                )
            )
    return failures


def _checked_pusch_inverse(matrix, checks, operation):
    inverse, info = torch.linalg.inv_ex(matrix, check_errors=False)
    checks.record_status(operation, info)
    return inverse


def _checked_pusch_cholesky(matrix, checks, operation):
    factor, info = torch.linalg.cholesky_ex(matrix, check_errors=False)
    checks.record_status(operation, info)
    return factor


def _checked_pusch_solve(matrix, rhs, checks, operation):
    solution, info = torch.linalg.solve_ex(matrix, rhs, check_errors=False)
    checks.record_status(operation, info)
    return solution


def _complete_pusch_equalizer_result(result, checks):
    checks.validate()
    return result


def _derive_pusch_nonirc_mmse_weights(
    noise_variance, channel_estimate, real_dtype, device, n_layers, dtype, checks
):
    """Derive non-IRC MMSE weights and residuals using the existing inverse and noise scaling."""
    if noise_variance is None:
        raise ValueError("non-IRC equalization requires the noise variance")
    channel = channel_estimate.permute(2, 0, 1)
    noise_value = torch.as_tensor(
        noise_variance, dtype=real_dtype, device=device
    ).reshape(-1)[0]
    checks.require_positive_noise(noise_value)
    gram = torch.bmm(channel.conj().transpose(1, 2), channel) / noise_value
    gram += torch.eye(n_layers, dtype=dtype, device=device)[None]
    # ``gram`` is Hermitian positive definite after the identity loading.
    # ``inv_ex(check_errors=False)`` avoids the host error check performed
    # by ``pinv`` and is therefore safe inside CUDA graph capture.
    ree_matrix = _checked_pusch_inverse(gram, checks, "nonirc.inverse")
    local_weights = torch.bmm(ree_matrix, channel.conj().transpose(1, 2)) / noise_value
    residual_error = torch.diagonal(ree_matrix, dim1=1, dim2=2).transpose(0, 1)
    weights = local_weights.permute(1, 2, 0)
    return (weights, residual_error)


def _derive_pusch_irc_whitening_pages(
    covariance,
    fast,
    diagonal,
    real_dtype,
    device,
    subslot,
    covariance_position,
    dtype,
    scale_pages,
    checks,
):
    """Derive per-PRB whitening pages with the existing fidelity, graph, and covariance-position policies."""
    if fast:
        scale = _pusch_covariance_tensor_whitening_scale(diagonal, real_dtype, device)
        if subslot in (0, 1):
            pages = (
                covariance[:, :, :, covariance_position - 1].permute(2, 0, 1) * scale
            )
            diagonal_pages = torch.diagonal(pages, dim1=-2, dim2=-1)
            pages = (
                pages
                - torch.diag_embed(diagonal_pages)
                + torch.diag_embed(torch.real(diagonal_pages)).to(dtype)
            )
            factor = _checked_pusch_cholesky(pages, checks, "irc.cholesky PRB")
            whitening_prb = _checked_pusch_inverse(
                factor, checks, "irc.whitening_inverse PRB"
            )
        else:
            pages = (
                covariance[:, :, :, :covariance_position].permute(2, 3, 0, 1) * scale
            )
            diagonal_pages = torch.diagonal(pages, dim1=-2, dim2=-1)
            pages = (
                pages
                - torch.diag_embed(diagonal_pages)
                + torch.diag_embed(torch.real(diagonal_pages)).to(dtype)
            )
            factor = _checked_pusch_cholesky(pages, checks, "irc.cholesky PRB/position")
            whitening_prb = _checked_pusch_inverse(
                factor, checks, "irc.whitening_inverse PRB/position"
            ).mean(dim=1)
    elif active_optimization_backend() in ("graph", "auto"):
        scale = _pusch_covariance_tensor_whitening_scale(diagonal, real_dtype, device)
        whitening_prb = _derive_pusch_graph_irc_whitening_pages(
            scale_pages, subslot, covariance_position, covariance, dtype, scale, checks
        )
    else:
        nonzero = diagonal[diagonal != 0]
        scale = (
            1.0
            if nonzero.numel() == 0
            else float(
                2
                ** (
                    -round(
                        float(torch.ceil(torch.log2(torch.abs(nonzero))).mean().item())
                    )
                )
            )
        )
        # Exact TV parity factors each PRB page in donor order.
        whitening_pages: list[torch.Tensor] = []
        for page_index in range(scale_pages.shape[0]):
            positions = (
                range(covariance_position)
                if subslot == 2
                else (covariance_position - 1,)
            )
            local_whitening = []
            for position in positions:
                page = covariance[:, :, page_index, position] * scale
                diagonal_page = torch.diagonal(page)
                page = (
                    page
                    - torch.diag(diagonal_page)
                    + torch.diag(torch.real(diagonal_page)).to(dtype)
                )
                local_whitening.append(torch.linalg.inv(torch.linalg.cholesky(page)))
            whitening_pages.append(torch.stack(local_whitening).mean(dim=0))
        whitening_prb = torch.stack(whitening_pages)
    return (whitening_prb, scale)


def _pusch_covariance_tensor_whitening_scale(diagonal, real_dtype, device):
    """Compute the existing graph-compatible tensor scale from nonzero covariance diagonals."""
    nonzero_mask = diagonal != 0
    count = nonzero_mask.sum().clamp(min=1)
    exponent = (
        torch.where(
            nonzero_mask,
            torch.ceil(torch.log2(torch.abs(diagonal))),
            torch.zeros_like(diagonal),
        ).sum()
        / count
    )
    scale = torch.where(
        nonzero_mask.any(),
        torch.pow(
            torch.full((), 2.0, dtype=real_dtype, device=device), -torch.round(exponent)
        ),
        torch.ones((), dtype=real_dtype, device=device),
    )
    return scale


def _derive_pusch_graph_irc_whitening_pages(
    scale_pages, subslot, covariance_position, covariance, dtype, scale, checks
):
    """Factor each covariance page in its existing order using graph-safe Cholesky and inverse operations."""
    whitening_pages: list[torch.Tensor] = []
    for page_index in range(scale_pages.shape[0]):
        positions = (
            range(covariance_position) if subslot == 2 else (covariance_position - 1,)
        )
        local_whitening = []
        for position in positions:
            page = covariance[:, :, page_index, position] * scale
            diagonal_page = torch.diagonal(page)
            page = (
                page
                - torch.diag(diagonal_page)
                + torch.diag(torch.real(diagonal_page)).to(dtype)
            )
            factor = _checked_pusch_cholesky(
                page, checks, f"irc.cholesky PRB {page_index} position {position}"
            )
            inverse = _checked_pusch_inverse(
                factor,
                checks,
                f"irc.whitening_inverse PRB {page_index} position {position}",
            )
            local_whitening.append(inverse)
        whitening_pages.append(torch.stack(local_whitening).mean(dim=0))
    whitening_prb = torch.stack(whitening_pages)
    return whitening_prb


def equalize_pusch_mmse(
    config: PuschCaseConfig,
    receive_grid: torch.Tensor,
    channel_estimate: torch.Tensor,
    covariance: torch.Tensor,
    noise_variance: torch.Tensor | None = None,
    *,
    include_tv_residual: bool = False,
    covariance_position: int = 1,
    fast: bool = False,
) -> (
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
):
    """Derive weights, rejecting invalid inputs and failed numerical operations.

    At completion, input violations raise ValueError, failed linear algebra
    raises LinAlgError, and nonfinite outputs raise FloatingPointError. The
    effective non-IRC noise variance must be finite and positive. Existing
    checked eager factorizations may raise their native LinAlgError earlier.
    Captured execution defers checks to CudaGraphRunner completion, before
    publishing the tuple.
    """

    checks = _PuschEqualizerChecks()
    checks.require_finite("receive_grid", receive_grid)
    checks.require_finite("channel_estimate", channel_estimate)
    device = receive_grid.device
    dtype = channel_estimate.dtype
    real_dtype = channel_estimate.real.dtype
    covariance = covariance.to(dtype)
    if config.receiver.irc_enabled:
        checks.require_finite("covariance", covariance)
    n_prb = config.allocation.rb_size
    n_f = config.carrier.subcarriers
    n_layers = config.allocation.layers
    first = 12 * (config.allocation.start_prb_one_based - 1)
    re_indices = torch.arange(first, first + 12 * n_prb, device=device)
    if not config.receiver.irc_enabled:
        weights, residual_error = _derive_pusch_nonirc_mmse_weights(
            noise_variance=noise_variance,
            channel_estimate=channel_estimate,
            real_dtype=real_dtype,
            device=device,
            n_layers=n_layers,
            dtype=dtype,
            checks=checks,
        )
    else:
        subslot = config.receiver.subslot_processing_option
        if subslot not in (0, 1, 2):
            raise ValueError("PUSCH sub-slot processing option is unsupported")
        first_position = covariance_position - 1 if subslot in (0, 1) else 0
        scale_pages = covariance[:, :, :, first_position].permute(2, 0, 1)
        diagonal = torch.real(torch.diagonal(scale_pages, dim1=1, dim2=2)).reshape(-1)
        whitening_prb, scale = _derive_pusch_irc_whitening_pages(
            covariance=covariance,
            fast=fast,
            diagonal=diagonal,
            real_dtype=real_dtype,
            device=device,
            subslot=subslot,
            covariance_position=covariance_position,
            dtype=dtype,
            scale_pages=scale_pages,
            checks=checks,
        )
        whitening = whitening_prb.repeat_interleave(12, dim=0)
        channel = channel_estimate[:, :, re_indices].permute(2, 0, 1)
        whitened = torch.bmm(whitening, channel)
        gram = torch.bmm(whitened.conj().transpose(1, 2), whitened)
        gram += (1 / scale) * torch.eye(n_layers, dtype=dtype, device=device)[None]
        measurement = torch.bmm(whitened.conj().transpose(1, 2), whitening)
        identity = torch.eye(n_layers, dtype=dtype, device=device).expand(
            gram.shape[0], -1, -1
        )
        solution = _checked_pusch_solve(
            gram, torch.cat((identity, measurement), dim=2), checks, "irc.solve RE"
        )
        local_ree = torch.diagonal(solution[:, :, :n_layers], dim1=1, dim2=2) / scale
        local_weights = solution[:, :, n_layers:]
        weights = torch.zeros(
            (n_layers, channel_estimate.shape[0], n_f), dtype=dtype, device=device
        )
        residual_error = torch.zeros((n_layers, n_f), dtype=dtype, device=device)
        weights[:, :, re_indices] = local_weights.permute(1, 2, 0)
        residual_error[:, re_indices] = local_ree.transpose(0, 1)
    correction = _bias_correction(residual_error)
    weights = correction[:, None, :].to(dtype) * weights
    residual_error = correction.to(dtype) * residual_error
    residual_error = torch.where(
        torch.abs(residual_error) >= 1e-4,
        residual_error,
        torch.full_like(residual_error, 1e-4),
    )
    residual_error_tv = residual_error
    residual_error = residual_error.real

    data_symbols = _device_indices(tuple(config.allocation.data_symbols), str(device))
    received = receive_grid.index_select(1, data_symbols - 1).permute(1, 0, 2).to(dtype)
    weights_by_symbol = weights.permute(2, 0, 1)[None].expand(
        data_symbols.numel(), -1, -1, -1
    )
    symbols = torch.einsum("tfla,tfa->tfl", weights_by_symbol, received).permute(
        1, 0, 2
    )
    result = (
        (weights, residual_error, symbols, residual_error_tv)
        if include_tv_residual
        else (weights, residual_error, symbols)
    )
    for index, value in enumerate(result):
        checks.require_finite(f"output[{index}]", value, output=True)
    if _defer_graph_result(
        result, lambda: _complete_pusch_equalizer_result(result, checks)
    ):
        return result
    if receive_grid.is_cuda and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "PUSCH status validation requires CudaGraphRunner completion"
        )
    return _complete_pusch_equalizer_result(result, checks)


def run_equalizer_pusch_exact_tv(
    config: PuschCaseConfig,
    receive_grid: torch.Tensor,
    dmrs_sequence: torch.Tensor,
    channel_estimate: torch.Tensor,
) -> PuschEqualizerResult:
    """Deprecated compatibility wrapper over the general equalizer path."""

    warnings.warn(
        "run_equalizer_pusch_exact_tv is deprecated; use run_equalizer_pusch",
        DeprecationWarning,
        stacklevel=2,
    )
    return run_equalizer_pusch(
        config=config,
        receive_grid=receive_grid,
        dmrs_sequence=dmrs_sequence,
        channel_estimates=(channel_estimate,),
    )


def estimate_noise_covariance_pusch(
    config: PuschCaseConfig,
    receive_grid: torch.Tensor,
    dmrs_sequence: torch.Tensor,
    channel_estimates: tuple[torch.Tensor, ...],
    *,
    fast: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Estimate per-DMRS-position covariance in LLS's exact sample order."""

    if not channel_estimates:
        raise ValueError("at least one channel estimate is required")
    complex_dtype = channel_estimates[0].dtype
    real_dtype = channel_estimates[0].real.dtype
    values = receive_grid.to(complex_dtype)
    references = dmrs_sequence.to(device=values.device, dtype=complex_dtype)
    if references.ndim == 1:
        references = references[:, None]
    n_prb = config.allocation.rb_size
    n_rx = config.channel.output_antennas
    first = 12 * (config.allocation.start_prb_one_based - 1)
    allocation = torch.arange(
        first, first + 12 * n_prb, dtype=torch.int64, device=values.device
    )
    n_layers = config.allocation.layers
    dmrs_count = len(config.dmrs.symbols)
    positions = len(channel_estimates)
    if len(channel_estimates) != positions:
        raise ValueError("channel estimate count does not match DMRS positions")
    if references.shape[1] != dmrs_count:
        raise ValueError("DMRS reference count does not match configured symbols")
    expected_references = 6 * n_prb
    if references.shape[0] != expected_references:
        first_reference = 6 * (config.allocation.start_prb_one_based - 1)
        references = references[first_reference : first_reference + expected_references]
    if references.shape[0] != expected_references:
        raise ValueError("DMRS sequence does not cover the allocated PRBs")

    dmrs_grid = _build_pusch_covariance_dmrs_grid(
        config=config,
        n_prb=n_prb,
        dmrs_count=dmrs_count,
        n_layers=n_layers,
        complex_dtype=complex_dtype,
        values=values,
        references=references,
    )

    dmrs_symbols = _device_indices(
        tuple(s - 1 for s in config.dmrs.symbols), str(values.device)
    )
    residual = values[allocation].index_select(1, dmrs_symbols).clone()
    denormalization = n_layers**0.5 if config.normalize_power_over_layers else 1.0
    for layer in range(n_layers):
        for symbol_position in range(dmrs_count):
            position = symbol_position // config.dmrs.max_length
            response = channel_estimates[position][:, layer, allocation].transpose(0, 1)
            residual[:, symbol_position] -= (
                denormalization * dmrs_grid[:, symbol_position, layer, None] * response
            )
    residual = residual.reshape(n_prb, 12, dmrs_count, n_rx)
    identity = torch.eye(n_rx, dtype=complex_dtype, device=values.device)
    raw_pages: list[torch.Tensor] = []
    sample_counts: list[int] = []
    noise_per_prb_values: list[torch.Tensor] = []
    noise_values: list[torch.Tensor] = []
    for position in range(positions):
        symbol_start = position * config.dmrs.max_length
        symbol_stop = symbol_start + config.dmrs.max_length
        selected = (
            residual[:, 0::2, symbol_start:symbol_stop, :]
            if config.dmrs.cdm_groups_without_data == 1
            else residual[:, :, symbol_start:symbol_stop, :]
        ).reshape(n_prb, -1, n_rx)
        pages = 1e-10 * identity[None].repeat(n_prb, 1, 1)
        for sample in range(selected.shape[1]):
            vector = selected[:, sample]
            pages = pages + vector[:, :, None] * torch.conj(vector[:, None, :])
        pages = (
            pages / selected.shape[1]
            + config.receiver.covariance_regularizer * identity[None]
        )
        raw_pages.append(pages)
        sample_counts.append(selected.shape[1])
        noise_per_prb = (
            torch.real(torch.diagonal(pages, dim1=1, dim2=2)).abs().sum(1) / n_rx
        )
        noise_per_prb_values.append(noise_per_prb)
        noise_values.append(noise_per_prb.mean())

    raw = torch.stack(raw_pages, dim=-1).permute(1, 2, 0, 3)
    counts = (
        _device_indices(tuple(sample_counts), str(values.device))
        .to(real_dtype)[None]
        .expand(n_prb, -1)
        .clone()
    )
    noise_per_prb = torch.stack(noise_per_prb_values, dim=1)
    _average_pusch_covariance_frequency_windows(
        config=config,
        raw=raw,
        noise_per_prb=noise_per_prb,
        positions=positions,
        n_prb=n_prb,
        real_dtype=real_dtype,
        counts=counts,
    )

    covariance = _resolve_pusch_covariance_shrinkage(
        config=config,
        n_prb=n_prb,
        counts=counts,
        fast=fast,
        raw=raw,
        n_rx=n_rx,
        positions=positions,
    )
    per_dmrs = torch.stack(noise_values).reshape(-1, 1)
    if config.receiver.subslot_processing_option == 0:
        noise = per_dmrs.mean().repeat(positions).reshape(-1, 1)
    else:
        noise = (
            torch.cumsum(per_dmrs, dim=0)
            / torch.arange(1, positions + 1, dtype=real_dtype, device=values.device)[
                :, None
            ]
        )
    return covariance, noise, per_dmrs


def _linear_interpolate_weights(
    weights: tuple[torch.Tensor, ...],
    data_symbols: tuple[int, ...],
    dmrs_symbols: tuple[int, ...],
) -> list[torch.Tensor]:
    if len(weights) == 1:
        return [weights[0] for _ in data_symbols]
    if len(dmrs_symbols) > 1 and dmrs_symbols[1] - dmrs_symbols[0] == 1:
        dmrs_symbols = dmrs_symbols[::2]
    output: list[torch.Tensor] = []
    for symbol in data_symbols:
        if symbol <= dmrs_symbols[0]:
            first, second = 0, 1
        elif symbol >= dmrs_symbols[-1]:
            first, second = len(dmrs_symbols) - 2, len(dmrs_symbols) - 1
        else:
            second = next(i for i, value in enumerate(dmrs_symbols) if value > symbol)
            first = second - 1
        span = dmrs_symbols[second] - dmrs_symbols[first]
        output.append(
            ((dmrs_symbols[second] - symbol) / span) * weights[first]
            + ((symbol - dmrs_symbols[first]) / span) * weights[second]
        )
    return output


def run_equalizer_pusch(
    config: PuschCaseConfig,
    receive_grid: torch.Tensor,
    dmrs_sequence: torch.Tensor,
    channel_estimates: tuple[torch.Tensor, ...],
    *,
    layer_groups: tuple[int, ...] | None = None,
    cfo_user_configs: tuple[PuschCaseConfig, ...] | None = None,
    fast: bool = False,
) -> PuschEqualizerResult:
    """Run multi-DMRS TDI-1 IRC/MMSE equalization on GPU."""

    if not channel_estimates:
        raise ValueError("at least one channel estimate is required")
    complex_dtype = channel_estimates[0].dtype
    real_dtype = channel_estimates[0].real.dtype
    # LLS materializes channel estimates contiguously as
    # [receive antenna, layer, frequency].  aerial_lls's estimator naturally
    # exposes the same values as a transposed view; matching the donor layout
    # preserves the CUDA reduction order used by CFO estimation.
    channel_estimates = tuple(value.contiguous() for value in channel_estimates)
    # LLS estimates covariance from the uncorrected channel estimates.  The
    # saved estimates and measurements therefore remain independent of the
    # later CFO/TO corrections applied to the equalizer path.
    covariance, noise, noise_per_dmrs = estimate_noise_covariance_pusch(
        config=config,
        receive_grid=receive_grid,
        dmrs_sequence=dmrs_sequence,
        channel_estimates=channel_estimates,
        fast=fast,
    )
    estimates = list(channel_estimates)
    data_symbols = config.receiver_symbols
    dmrs_first_symbols = tuple(
        config.dmrs.symbols[position * config.dmrs.max_length]
        for position in range(len(channel_estimates))
    )
    cfo = _estimate_pusch_layer_group_cfo(
        config=config,
        receive_grid=receive_grid,
        estimates=estimates,
        real_dtype=real_dtype,
        layer_groups=layer_groups,
        dmrs_first_symbols=dmrs_first_symbols,
    )
    timing = _estimate_pusch_layer_group_timing(
        channel_estimates=channel_estimates,
        config=config,
        receive_grid=receive_grid,
        real_dtype=real_dtype,
        layer_groups=layer_groups,
    )

    cfo, buffers = _apply_pusch_weighted_cfo_history(
        config,
        receive_grid,
        channel_estimates,
        cfo_user_configs,
        layer_groups,
        complex_dtype,
        noise,
        real_dtype,
        cfo,
    )

    _correct_pusch_channel_estimates(
        config=config,
        receive_grid=receive_grid,
        estimates=estimates,
        dmrs_first_symbols=dmrs_first_symbols,
        cfo=cfo,
        real_dtype=real_dtype,
        timing=timing,
    )

    spacing = 15e3 * 2**config.carrier.numerology
    cfo_hz = cfo * (spacing / 15e3) / 71.35e-6
    timing_microseconds = timing / spacing * 1e6
    symbol_offsets = (
        torch.arange(1, 15, dtype=real_dtype, device=receive_grid.device)
        - dmrs_first_symbols[0]
    )
    cfo_rotation = torch.exp(
        -2j * torch.pi * cfo[:, :, None] * symbol_offsets[None, None, :]
    ).permute(2, 0, 1)

    estimate_tuple = tuple(estimates)
    weights: list[torch.Tensor] = []
    residuals: list[torch.Tensor] = []
    residuals_tv: list[torch.Tensor] = []
    for position, estimate in enumerate(estimate_tuple):
        local_weights, local_residual, _, local_residual_tv = equalize_pusch_mmse(
            config=config,
            receive_grid=receive_grid,
            channel_estimate=estimate,
            covariance=covariance,
            noise_variance=noise[position : position + 1],
            include_tv_residual=True,
            covariance_position=position + 1,
            fast=fast,
        )
        weights.append(local_weights)
        residuals.append(local_residual)
        residuals_tv.append(local_residual_tv)
    if config.receiver.tdi_mode not in (0, 1):
        raise NotImplementedError(
            f"PUSCH TDI mode {config.receiver.tdi_mode} is not migrated"
        )
    interpolated = (
        _linear_interpolate_weights(tuple(weights), data_symbols, config.dmrs.symbols)
        if config.receiver.tdi_mode == 1
        else [weights[0] for _ in data_symbols]
    )
    data_index = _device_indices(
        tuple(symbol - 1 for symbol in data_symbols), str(receive_grid.device)
    )
    received = (
        receive_grid.index_select(1, data_index).permute(1, 0, 2).to(complex_dtype)
    )
    weight_grid = torch.stack(interpolated).permute(0, 3, 1, 2)
    symbols = torch.einsum("tfla,tfa->tfl", weight_grid, received)
    symbols = _correct_pusch_equalized_symbols(
        config=config,
        receive_grid=receive_grid,
        estimates=estimates,
        cfo=cfo,
        data_symbols=data_symbols,
        real_dtype=real_dtype,
        timing=timing,
        symbols=symbols,
    )
    if config.receiver.tdi_mode == 0:
        output_weights = torch.stack(weights[:1])
        residual_error = residuals[0]
        residual_error_tv = residuals_tv[0]
    else:
        output_weights = torch.stack(weights)
        residual_error = torch.stack(residuals, dim=-1)
        residual_error_tv = torch.stack(residuals_tv, dim=-1)
    # LLS accumulates residuals only when TDI produces one Ree page per
    # DMRS position.  TDI0 has a two-dimensional (layer, frequency) Ree even
    # when subslot processing is enabled; broadcasting it against a synthetic
    # time divisor corrupts the frequency dimension.
    if config.receiver.subslot_processing_option != 0 and residual_error.ndim == 3:
        divisor = torch.arange(
            1,
            residual_error.shape[-1] + 1,
            dtype=residual_error.dtype,
            device=residual_error.device,
        ).reshape(1, 1, -1)
        residual_error = torch.cumsum(residual_error, dim=-1) / divisor
        residual_error_tv = torch.cumsum(residual_error_tv, dim=-1) / divisor
    return PuschEqualizerResult(
        covariance=covariance,
        noise_variance=noise,
        noise_variance_per_dmrs=noise_per_dmrs,
        weights=output_weights,
        residual_error=residual_error,
        symbols=symbols,
        cfo_angle=cfo,
        cfo_hz=cfo_hz,
        cfo_rotation=cfo_rotation,
        fo_compensation_buffer_output=buffers,
        timing_offset=timing,
        timing_microseconds=timing_microseconds,
        residual_error_tv=residual_error_tv,
    )


__all__ = [
    "PuschEqualizerResult",
    "equalize_pusch_mmse",
    "estimate_noise_covariance_pusch_exact_tv",
    "estimate_noise_covariance_pusch",
    "run_equalizer_pusch",
    "run_equalizer_pusch_exact_tv",
]
